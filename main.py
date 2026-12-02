"""
Nine-Tank Crude Storage Optimizer — Full Operational Tool
Run:  streamlit run main.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import minimize
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from io import BytesIO
from docx import Document
from docx.shared import Pt, RGBColor, Inches

st.set_page_config(page_title="Nine-Tank Crude Optimizer",
                   page_icon="🛢️", layout="wide")

# ============================================================
# CORE DATABASE (default crudes; overwritten by uploaded assays)
# ============================================================
DEFAULT_CRUDES = {
    "Kirkuk": {
        "api": 34.2, "sg": 0.8539, "visc_20": 8.684,
        "asphaltenes": 2.7, "sulphur": 2.24, "pour_point": -57,
        "sara": {"S": 60.0, "A": 25.0, "R": 12.3, "As": 2.7},
        "settle_h": 24.0,
    },
    "Basrah Medium": {
        "api": 28.2, "sg": 0.8860, "visc_20": 25.84,
        "asphaltenes": 3.4, "sulphur": 3.54, "pour_point": -51,
        "sara": {"S": 50.0, "A": 28.0, "R": 18.6, "As": 3.4},
        "settle_h": 72.0,
    },
    "Turkish Blend (15 API)": {
        "api": 15.0, "sg": 0.9659, "visc_20": 200.0,
        "asphaltenes": 7.0, "sulphur": 4.5, "pour_point": -20,
        "sara": {"S": 35.0, "A": 30.0, "R": 28.0, "As": 7.0},
        "settle_h": 120.0,  # assumes heating to ~70°C
    },
}

# Session-state crude database (so uploads persist)
if "crudes" not in st.session_state:
    st.session_state.crudes = DEFAULT_CRUDES.copy()

if "assay_log" not in st.session_state:
    st.session_state.assay_log = []

# ============================================================
# PHYSICS HELPERS
# ============================================================
def api_to_sg(api): return 141.5 / (api + 131.5)
def sg_to_api(sg):  return 141.5 / sg - 131.5

def viscosity_at(crude, T_C):
    mu20 = crude["visc_20"]
    return mu20 * np.exp(-0.025 * (T_C - 20.0))

def settling_time_hours(api, visc_20, depth_m=15.0, d_um=100.0, T_C=20.0):
    sg = api_to_sg(api)
    rho = sg * 1000.0
    mu = visc_20 * (rho / 1000.0) * np.exp(-0.025 * (T_C - 20.0))  # cP
    mu *= 1e-3  # Pa·s
    d = d_um * 1e-6
    delta = 1000.0 - rho
    v = delta * d**2 * 9.81 / (18.0 * mu)
    return (depth_m / v) / 3600.0 if v > 0 else 1e9

def blend_cii(names, fracs, db):
    S  = sum(fracs[i] * db[names[i]]["sara"]["S"]  for i in range(len(names)))
    A  = sum(fracs[i] * db[names[i]]["sara"]["A"]  for i in range(len(names)))
    R  = sum(fracs[i] * db[names[i]]["sara"]["R"]  for i in range(len(names)))
    As = sum(fracs[i] * db[names[i]]["sara"]["As"] for i in range(len(names)))
    return (S + As) / (R + A)

def cii_status(cii):
    if cii < 0.70: return "Stable", "🟢"
    if cii < 0.90: return "Borderline", "🟡"
    return "Unstable — asphaltene precipitation risk", "🔴"

# ============================================================
# ASSAY FILE PARSER
# ============================================================
def parse_assay(file) -> dict:
    """Parse a BP-style crude assay .xls/.xlsx file and return a dict."""
    try:
        xls = pd.ExcelFile(file)
        engine = "openpyxl" if file.name.endswith("xlsx") else "xlrd"
        df = pd.read_excel(xls, sheet_name="Summary", header=None,
                           engine=engine)
    except Exception as e:
        raise RuntimeError(f"Could not open file: {e}")

    result = {"source": file.name}

    def grab(label, row_iter):
        for _, row in row_iter:
            for j, v in enumerate(row):
                if isinstance(v, str) and label.lower() in v.lower():
                    for k in range(j + 1, min(j + 6, len(row))):
                        if isinstance(row[k], (int, float)) and not pd.isna(row[k]):
                            return float(row[k])
        return None

    # Find the label rows
    result["api"] = grab("Gravity (°API)", df.iterrows())
    result["sulphur"] = grab("Sulphur (%wt)", df.iterrows())
    result["visc_20"] = grab("Viscosity at 20", df.iterrows())
    if result["visc_20"] is None:
        result["visc_20"] = grab("Viscosity at 30", df.iterrows())

    # Asphaltenes — the crude-column value is in column B (index 1)
    for _, row in df.iterrows():
        vals = list(row)
        for j, v in enumerate(vals):
            if isinstance(v, str) and "Asphaltenes" in v:
                # Walk forward until a number
                for k in range(j + 1, len(vals)):
                    if isinstance(vals[k], (int, float)) and not pd.isna(vals[k]):
                        result["asphaltenes"] = float(vals[k])
                        break
                break
        if "asphaltenes" in result:
            break

    # Pour point
    result["pour_point"] = grab("Pour Point", df.iterrows())

    # Fill missing SG from API
    if result.get("api"):
        result["sg"] = api_to_sg(result["api"])
    else:
        raise ValueError("Could not find API gravity in the assay.")

    # Missing defaults
    result.setdefault("sulphur", 2.0)
    result.setdefault("visc_20", 10.0)
    result.setdefault("asphaltenes", 3.0)
    result.setdefault("pour_point", -30.0)

    # Estimate SARA (heuristic — real assay does not report SARA directly)
    ash = result["asphaltenes"]
    api = result["api"]
    # Saturates decrease with heavier crude
    sats = max(30.0, min(65.0, 75.0 - 0.9 * (api - 15)))
    resins = max(8.0, min(30.0, 25.0 - 0.4 * (api - 15)))
    arom = max(15.0, min(35.0, 100.0 - sats - resins - ash))
    result["sara"] = {"S": sats, "A": arom, "R": resins, "As": ash}

    # Settling time (24h baseline at 150 μm target)
    result["settle_h"] = round(
        settling_time_hours(api, result["visc_20"], depth_m=15, d_um=150), 1
    )
    result["settle_h"] = max(12.0, min(result["settle_h"], 240.0))

    return result

# ============================================================
# TANK SCHEDULER (the core engine)
# ============================================================
def schedule_cargoes(cargoes, db, config, tank_dedication=None):
    """
    Greedy scheduler. Each cargo gets:
      - tank assignment (with mismatch penalty)
      - fill start/end, fill rate
      - settle end (based on crude settling time)
      - discharge start/end
      - tank availability for next cargo
    """
    NUM_TANKS = 9
    WORKING_CAP = 90_000.0

    tank_avail = {i: datetime(2024, 1, 1) for i in range(NUM_TANKS)}
    tank_last = {i: None for i in range(NUM_TANKS)}
    ops = []

    # Optional dedication (dict: tank_id -> crude name)
    dedication = tank_dedication or {}

    def pick_tank(crude, vol, eta):
        best = None
        best_score = float("inf")
        for tid in range(NUM_TANKS):
            # Dedicated tanks only for their crude
            if dedication:
                if tid in dedication and dedication[tid] != crude and dedication[tid] != "Any":
                    continue
            avail = tank_avail[tid]
            last = tank_last[tid]

            if last == crude or last is None:
                # Compatible — no cleaning
                ready = max(avail, eta)
                if vol <= WORKING_CAP:
                    score = ready
                else:
                    score = ready + timedelta(hours=72)  # split penalty
            else:
                # Mismatch — needs 48h cleaning
                ready = max(avail + timedelta(hours=48), eta)
                score = ready + timedelta(hours=100)  # mismatch penalty

            if score < best_score:
                best_score = score
                best = tid
        return best

    # Sort cargoes by ETA
    cargoes = sorted(cargoes, key=lambda c: c["eta"])

    for cargo in cargoes:
        crude = cargo["crude"]
        vol = float(cargo["volume"])
        eta = cargo["eta"]

        tid = pick_tank(crude, vol, eta)
        if tid is None:
            st.warning(f"No tank available for {crude} at {eta}")
            continue

        start_fill = max(tank_avail[tid], eta)

        # Fill rate
        pipe_A = np.pi * (config["pipe_dia"] / 2.0) ** 2
        Q1 = config["v1"] * pipe_A * 3600.0  # m³/h at v1
        Q2 = config["v2"] * pipe_A * 3600.0  # m³/h at v2

        sub_vol = min(vol * 0.10, WORKING_CAP * 0.10)
        rest_vol = vol - sub_vol
        t_sub = sub_vol / Q1 if Q1 > 0 else 0
        t_rest = rest_vol / Q2 if Q2 > 0 else 0
        fill_h = t_sub + t_rest
        end_fill = start_fill + timedelta(hours=fill_h)

        # Settling
        settle_h = db[crude]["settle_h"]
        end_settle = end_fill + timedelta(hours=settle_h)

        # Discharge
        discharge_h = vol / config["Q_dis"]
        end_dis = end_settle + timedelta(hours=discharge_h)

        # Cleaning
        end_clean = end_dis + timedelta(hours=48)

        ops.append({
            "tank": tid + 1,
            "crude": crude,
            "volume_m3": vol,
            "fill_start": start_fill,
            "fill_end": end_fill,
            "fill_hours": round(fill_h, 1),
            "fill_rate_high": round(Q2, 0),
            "fill_rate_low": round(Q1, 0),
            "settle_hours": settle_h,
            "settle_end": end_settle,
            "discharge_hours": round(discharge_h, 1),
            "discharge_end": end_dis,
            "tank_ready": end_clean,
        })

        tank_avail[tid] = end_clean
        tank_last[tid] = crude

    return ops

def schedule_gantt(ops):
    fig = go.Figure()
    colors = {
        "fill":   "#3498db",
        "settle": "#f39c12",
        "dis":    "#2ecc71",
        "clean":  "#95a5a6",
    }
    for op in ops:
        y = f"Tank-{op['tank']}"
        fig.add_trace(go.Bar(
            x=[(op["fill_end"] - op["fill_start"]).total_seconds()/3600],
            y=[y], base=[op["fill_start"]], orientation="h",
            marker_color=colors["fill"], name="Fill",
            hovertext=f"{op['crude']} — fill {op['fill_hours']} h",
            showlegend=(op is ops[0]),
        ))
        fig.add_trace(go.Bar(
            x=[(op["settle_end"] - op["fill_end"]).total_seconds()/3600],
            y=[y], base=[op["fill_end"]], orientation="h",
            marker_color=colors["settle"], name="Settle",
            hovertext=f"Settle {op['settle_hours']} h",
            showlegend=(op is ops[0]),
        ))
        fig.add_trace(go.Bar(
            x=[(op["discharge_end"] - op["settle_end"]).total_seconds()/3600],
            y=[y], base=[op["settle_end"]], orientation="h",
            marker_color=colors["dis"], name="Discharge",
            hovertext=f"Discharge {op['discharge_hours']} h",
            showlegend=(op is ops[0]),
        ))
        fig.add_trace(go.Bar(
            x=[(op["tank_ready"] - op["discharge_end"]).total_seconds()/3600],
            y=[y], base=[op["discharge_end"]], orientation="h",
            marker_color=colors["clean"], name="Cleaning",
            hovertext="Clean 48 h",
            showlegend=(op is ops[0]),
        ))
    fig.update_layout(
        barmode="overlay",
        xaxis_title="Time (relative hours from 2024-01-01)",
        yaxis_title="",
        height=max(300, 60 * (max(o["tank"] for o in ops) + 1)),
        margin=dict(l=0, r=0, t=20, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig

# ============================================================
# COMPATIBILITY CHECKER
# ============================================================
def compatibility_report(c1, c2, db, fracs=(0.5, 0.5)):
    names = [c1, c2]
    pure1 = blend_cii([c1], [1.0], db)
    pure2 = blend_cii([c2], [1.0], db)
    blended = blend_cii(names, list(fracs), db)

    # Precipitation: if blend is more unstable than the worse parent
    worse_parent = max(pure1, pure2)
    if blended > worse_parent + 0.05:
        precip = "SEVERE — blending creates instability"
        precip_color = "🔴"
    elif blended > 0.90:
        precip = "HIGH — blend is unstable"
        precip_color = "🔴"
    elif blended > 0.70:
        precip = "MODERATE — monitor closely"
        precip_color = "🟡"
    else:
        precip = "LOW — blend is stable"
        precip_color = "🟢"

    # Sulphur mismatch
    s_diff = abs(db[c1]["sulphur"] - db[c2]["sulphur"])
    if s_diff > 1.0:
        sulphur_note = f"Large sulphur mismatch ({s_diff:.2f} wt%) — quality downgrade likely."
    else:
        sulphur_note = f"Sulphur difference manageable ({s_diff:.2f} wt%)."

    # Viscosity mismatch
    v_ratio = max(db[c1]["visc_20"], db[c2]["visc_20"]) / max(1e-6, min(db[c1]["visc_20"], db[c2]["visc_20"]))
    if v_ratio > 10:
        visc_note = f"Huge viscosity mismatch ({v_ratio:.1f}×) — mixing energy will create fine droplets."
    else:
        visc_note = f"Viscosity ratio {v_ratio:.1f}× — manageable."

    return {
        "cii_pure1": pure1, "cii_pure2": pure2, "cii_blend": blended,
        "precip": precip, "precip_icon": precip_color,
        "sulphur_note": sulphur_note, "visc_note": visc_note,
        "fracs": fracs,
    }

# ============================================================
# 3D TANK VIEW (with precipitation indicators)
# ============================================================
def build_3d(state, db):
    colors = {
        "Kirkuk":                 "rgba(200,110, 50,0.75)",
        "Basrah Medium":          "rgba( 70,140,200,0.75)",
        "Turkish Blend (15 API)": "rgba( 90, 40, 40,0.85)",
        "Empty":                  "rgba(200,200,200,0.10)",
    }
    water_color = "rgba(40,110,220,0.75)"
    precip_color = "rgba(20,10,5,0.95)"  # dark sediment

    fig = go.Figure()
    D = 80.0; H = 20.0
    for i, t in enumerate(state):
        r, c = divmod(i, 3)
        xc = c * D * 1.6 + D
        yc = r * D * 1.6 + D
        theta = np.linspace(0, 2*np.pi, 60)

        # Shell
        z = np.linspace(0, H, 6)
        T, Z = np.meshgrid(theta, z)
        fig.add_trace(go.Surface(
            x=xc + (D/2)*np.cos(T), y=yc + (D/2)*np.sin(T), z=Z,
            opacity=0.08, showscale=False,
            colorscale=[[0, "#aaa"],[1, "#aaa"]],
            name=f"Tank-{i+1} shell", showlegend=False,
        ))

        # Water
        wl = t.get("water", 0.0)
        if wl > 0.1:
            zw = np.linspace(0, wl, 4)
            Tw, Zw = np.meshgrid(theta, zw)
            fig.add_trace(go.Surface(
                x=xc + (D/2-0.4)*np.cos(Tw),
                y=yc + (D/2-0.4)*np.sin(Tw), z=Zw,
                opacity=0.9, showscale=False,
                colorscale=[[0, water_color],[1, water_color]],
                name=f"Tank-{i+1} water", showlegend=False,
            ))

        # Crude
        lvl = t["level"]; crude = t["crude"]
        if lvl > wl + 0.1 and crude != "Empty":
            zc = np.linspace(wl, lvl, 8)
            Tc, Zc = np.meshgrid(theta, zc)
            fig.add_trace(go.Surface(
                x=xc + (D/2-0.4)*np.cos(Tc),
                y=yc + (D/2-0.4)*np.sin(Tc), z=Zc,
                opacity=0.85, showscale=False,
                colorscale=[[0, colors[crude]],[1, colors[crude]]],
                name=f"Tank-{i+1} {crude}", showlegend=False,
            ))

        # Precipitation / sediment layer
        if t.get("precip", False) and wl > 0.1:
            zp = np.linspace(0, wl * 0.6, 3)
            Tp, Zp = np.meshgrid(theta, zp)
            fig.add_trace(go.Surface(
                x=xc + (D/2-0.5)*np.cos(Tp),
                y=yc + (D/2-0.5)*np.sin(Tp), z=Zp,
                opacity=0.95, showscale=False,
                colorscale=[[0, precip_color],[1, precip_color]],
                name=f"Tank-{i+1} sediment", showlegend=False,
            ))

        # Label + status emoji
        status = "⚠️" if t.get("precip") else ""
        fig.add_trace(go.Scatter3d(
            x=[xc], y=[yc], z=[H + 2.5], mode="text",
            text=[f"Tank-{i+1}<br>{crude} {status}"],
            textfont=dict(size=11, color="black"), showlegend=False,
        ))

    fig.update_layout(
        title="Nine-Tank Terminal — live state with precipitation indicators",
        scene=dict(
            xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Height (m)",
            aspectmode="data",
            camera=dict(eye=dict(x=1.6, y=1.6, z=0.9)),
        ),
        height=650, margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig

# ============================================================
# WORD MANUAL GENERATOR
# ============================================================
def generate_manual(db):
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    def h(txt, lvl=1):
        doc.add_heading(txt, level=lvl)

    def p(txt, bold=False):
        para = doc.add_paragraph()
        run = para.add_run(txt)
        run.bold = bold

    title = doc.add_heading("Nine-Tank Crude Storage Optimizer — User Manual", 0)
    p("Version 1.0 — Built for EuroMaTech Oil Movement, Storage and Troubleshooting.")

    h("1. What This Tool Does", 1)
    p("The tool solves three operational problems at once: (1) how fast to fill each tank, "
      "(2) which tank should receive which crude and when, and (3) whether mixing two crudes "
      "will cause asphaltene precipitation or off-spec cargo. It accepts a real BP-style assay "
      "(.xls or .xlsx) and immediately updates all calculations, the tank schedule, and the "
      "3D visualization.")

    h("2. The Physics Behind It", 1)
    p("Everything in this tool is derived from three equations.", bold=True)
    p("Stokes' Law for droplet settling: v_t = (Δρ · d² · g) / (18 μ). "
      "Halving droplet size quarters the settling velocity, so a tank that settles in 24 h "
      "will take 96 h if the droplets are half as large. This is why inlet velocity matters.")
    p("Kolmogorov scaling: maximum stable droplet diameter scales with the turbulent "
      "energy dissipation rate raised to the -1/4 power. Doubling the inlet velocity from "
      "1 m/s to 2 m/s increases the energy dissipation 8× and shrinks the maximum stable "
      "droplet by about 40%. The energy budget of roughly 50 J/kg of crude is the "
      "practical ceiling before over-emulsification dominates.")
    p("Colloidal Instability Index (CII) = (Saturates + Asphaltenes) / (Resins + Aromatics). "
      "Below 0.7 is stable, 0.7 to 0.9 is borderline, above 0.9 is unstable and will "
      "precipitate asphaltenes.")

    h("3. The Nine Tanks and the Recommended Dedication", 1)
    p("With nine tanks of 100,000 m³ each (90,000 m³ working capacity), the recommended "
      "dedication is three tanks per crude: one receiving, one settling, one discharging / "
      "cleaning. This removes cross-contamination and eliminates the mismatch penalty that "
      "the scheduler applies when a tank previously held a different crude.")
    p("Tanks 1-3: Kirkuk. Tanks 4-6: Basrah Medium. Tanks 7-9: Turkish Blend. "
      "If the user must reassign a tank, the tool warns and adds 48 h of cleaning.")

    h("4. How to Use the App", 1)
    p("Step 1 — Upload assay. In the sidebar, drop a .xls or .xlsx crude assay. The parser "
      "reads API, sulphur, viscosity, asphaltenes and pour point from the Summary sheet. "
      "Missing SARA fractions are estimated from the API and asphaltene content.")
    p("Step 2 — Define cargoes. In the Scheduling tab, add each incoming cargo: crude, "
      "volume (m³), and ETA (date). The scheduler picks the best tank and computes the "
      "fill rate, fill duration, settling duration, discharge duration, and tank-ready date.")
    p("Step 3 — Review the Gantt chart. Blue bars are filling, amber are settling, green "
      "are discharging, grey are cleaning. Any overlap is a conflict — the scheduler "
      "prevents most but not all.")
    p("Step 4 — Check compatibility. In the Blend Compatibility tab, select two crudes. "
      "The tool shows the CII of each pure crude and the blend, flags precipitation risk, "
      "and warns about sulphur and viscosity mismatch.")
    p("Step 5 — View 3D. The 3D tab shows each tank's water layer, crude layer and — "
      "if precipitation is detected — a dark sediment layer at the bottom. Tanks with "
      "precipitation carry a warning icon.")

    h("5. How Different Assays Affect the Tool", 1)
    p("Light, low-viscosity crudes like Kirkuk (34.2 API, 8.7 cSt) settle quickly, need "
      "shorter residence times, and are paraffinic — they act as asphaltene precipitants "
      "if blended with heavy asphaltenic crudes. Heavy, high-viscosity crudes like the "
      "Turkish Blend (15 API, ~200 cSt) settle slowly and often require heating to reach "
      "practical settling times; they are the asphaltene source, not the precipitant.")
    p("A high sulphur crude (e.g., Basrah Medium at 3.54 wt%) blended with a low-sulphur "
      "crude (e.g., Kirkuk at 2.24 wt%) will produce a cargo with an intermediate sulphur "
      "content, but the receiving refinery may have a tight sulphur spec. The tool warns "
      "when the difference exceeds 1 wt%.")
    p("A high pour-point crude (e.g., a waxy crude) will cause wax deposition if the tank "
      "is not heated. The tool records pour point but does not currently calculate wax "
      "thickness — this is a future enhancement.")

    h("6. Known Limitations", 1)
    p("The SARA estimation from API and asphaltenes is approximate. Real SARA requires "
      "a laboratory analysis. The settling time uses a 150 μm target droplet; smaller "
      "droplets will settle more slowly. The scheduler is greedy — it does not solve a "
      "global optimum across the whole cargo list, only per-cargo.")

    h("7. Default Crude Properties Used", 1)
    table = doc.add_table(rows=1, cols=6)
    hdr = table.rows[0].cells
    for i, h_txt in enumerate(["Crude", "API", "Visc 20°C", "Asphaltenes", "Sulphur", "Settle (h)"]):
        hdr[i].text = h_txt
    for name, c in db.items():
        row = table.add_row().cells
        row[0].text = name
        row[1].text = f"{c['api']:.1f}"
        row[2].text = f"{c['visc_20']:.1f} cSt"
        row[3].text = f"{c['asphaltenes']:.2f} wt%"
        row[4].text = f"{c['sulphur']:.2f} wt%"
        row[5].text = f"{c['settle_h']:.1f}"

    buf = BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf

# ============================================================
# CASE STUDIES
# ============================================================
CASE_STUDIES = [
    {
        "title": "Kirkuk + Turkish Blend — Asphaltene Precipitation (calculated)",
        "scenario": (
            "A terminal blends 20,000 m³ of Kirkuk (34.2 API, high paraffins) with "
            "40,000 m³ of Turkish Blend (15 API, 7 wt% asphaltenes). CII of pure Kirkuk "
            "is 1.68; pure Turkish is 0.72. The 33/67 blend has a CII of about 0.95 — "
            "unstable. Asphaltenes flocculate within hours, form a rigid interfacial film, "
            "and the emulsion can no longer be broken by the treater. The cargo fails "
            "BS&W and is downgraded by $8/bbl on 380,000 bbl — a $3.0M loss."
        ),
        "lesson": (
            "Never mix a high-paraffin light crude with a heavy asphaltenic crude without "
            "a compatibility test. Add the asphaltenic crude slowly into the paraffinic "
            "one, not the reverse. Keep the CII of the blend below 0.9."
        ),
    },
    {
        "title": "Basrah Medium — Premature Discharge (calculated)",
        "scenario": (
            "A tank of 90,000 m³ Basrah Medium (25.8 cSt at 20°C) is given only 24 h to "
            "settle. Stokes' law predicts 154 h for a 100 μm droplet to fall 15 m. At 24 h "
            "only about 15% of the water has settled. Initial water cut is 2%, so 1,530 m³ "
            "of water remains in the oil. BS&W reads 1.7% against a 0.5% spec. The cargo "
            "is rejected and re-processed at the receiving refinery, costing the seller "
            "roughly $2.3M in delays and penalties."
        ),
        "lesson": (
            "Basrah Medium needs at least 72 h of settling at 20°C, and 96 h is safer. "
            "Cold weather lengthens this. Never dispatch a heavy crude on the same clock "
            "as a light crude."
        ),
    },
    {
        "title": "Buncefield, UK (2005) — Tank Overfill from Gauge Failure",
        "scenario": (
            "At the Buncefield oil terminal in December 2005, a storage tank receiving "
            "gasoline overfilled because the automatic tank gauge stuck and the independent "
            "high-level switch did not stop the inflow. About 300 m³ overflowed, forming "
            "a large vapour cloud that ignited. 43 people were injured and the terminal "
            "was destroyed. The total economic loss exceeded £1 billion."
        ),
        "lesson": (
            "Every tank must have two independent overfill protections. Gauges must be "
            "tested before every filling. The fill rate should be reduced as the tank "
            "approaches its high-level alarm, not held constant."
        ),
    },
    {
        "title": "Over-mixing — Energy Dissipation Exceeds the 50 J/kg Window (calculated)",
        "scenario": (
            "A 90,000 m³ tank is mixed with a 500 kW jet mixer for 8 hours to homogenise "
            "a blend. Total energy input = 14.4 GJ, which is about 4× the 50 J/kg "
            "emulsion-stability ceiling. Droplet size falls from 150 μm to 75 μm, "
            "settling time quadruples, and demulsifier dosage must increase from 10 to "
            "25 ppm. The extra chemical cost alone is $18,000 per tank, plus 6 extra days "
            "of tank time."
        ),
        "lesson": (
            "Mix at the lowest power and shortest duration that achieve homogeneity. "
            "Target around 2 h at 200 kW for a 90,000 m³ tank. The 50 J/kg ceiling is "
            "not optional."
        ),
    },
]

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.title("🛢️ Nine-Tank Optimizer")
    st.caption("EuroMaTech — Oil Movement, Storage and Troubleshooting")

    st.header("1. Upload crude assay")
    uploaded = st.file_uploader("BP-style .xls or .xlsx", type=["xls", "xlsx"])
    assay_name = st.text_input("Give it a name", value="Uploaded Crude")

    if uploaded is not None and st.button("Parse and add to database"):
        try:
            parsed = parse_assay(uploaded)
            parsed["sara"] = parsed.get("sara", {})
            st.session_state.crudes[assay_name] = parsed
            st.session_state.assay_log.append({"name": assay_name, **parsed})
            st.success(f"Added {assay_name} (API {parsed['api']:.1f})")
        except Exception as e:
            st.error(f"Parse failed: {e}")

    st.divider()
    st.header("2. Operating parameters")
    pipe_dia = st.number_input("Inlet pipe diameter (m)", 0.2, 1.5, 0.5, 0.05)
    v1 = st.number_input("Low rate (m/s, until submerged)", 0.2, 3.0, 1.0, 0.1)
    v2 = st.number_input("High rate (m/s, after submerged)", 0.5, 5.0, 2.0, 0.1)
    Q_dis = st.number_input("Discharge rate (m³/h)", 200.0, 3000.0, 1500.0, 100.0)

    st.caption(f"Fill rates: {v1*3.1416*(pipe_dia/2)**2*3600:.0f} m³/h (low), "
               f"{v2*3.1416*(pipe_dia/2)**2*3600:.0f} m³/h (high)")

    st.divider()
    st.header("3. Crude database")
    st.write(", ".join(st.session_state.crudes.keys()))

# ============================================================
# TABS
# ============================================================
tab_sched, tab_comp, tab_3d, tab_cases, tab_manual = st.tabs([
    "📅 Tank Scheduling",
    "🧪 Blend Compatibility",
    "🧊 3D Tank View",
    "📚 Case Studies",
    "📄 Download Manual",
])

config = {"pipe_dia": pipe_dia, "v1": v1, "v2": v2, "Q_dis": Q_dis}

# ------------------------------------------------------------
# TAB: SCHEDULING
# ------------------------------------------------------------
with tab_sched:
    st.subheader("Incoming cargoes — schedule them into the nine tanks")
    st.caption(
        "Add one row per cargo. The scheduler picks the best tank, computes fill rate "
        "and duration, and blocks out the settling and discharge window automatically."
    )

    default_cargoes = pd.DataFrame({
        "crude": ["Kirkuk", "Basrah Medium", "Turkish Blend (15 API)", "Kirkuk"],
        "volume_m3": [60000, 90000, 40000, 55000],
        "eta": pd.to_datetime(["2024-01-15", "2024-01-18", "2024-01-22", "2024-01-25"]),
    })

    cargo_df = st.data_editor(
        default_cargoes,
        num_rows="dynamic",
        column_config={
            "crude": st.column_config.SelectboxColumn(
                options=list(st.session_state.crudes.keys()), required=True),
            "volume_m3": st.column_config.NumberColumn(
                min_value=1000, max_value=90000, step=1000, format="%d m³"),
            "eta": st.column_config.DateColumn(format="YYYY-MM-DD"),
        },
        use_container_width=True,
        key="cargo_editor",
    )

    # Optional dedication
    st.markdown("#### Tank dedication (optional)")
    st.write("Leave empty to let the scheduler decide. Fill in to force which tank belongs to which crude.")
    all_crudes = list(st.session_state.crudes.keys()) + ["Any"]
    dedication = {}
    cols = st.columns(3)
    for i in range(9):
        with cols[i % 3]:
            choice = st.selectbox(
                f"Tank-{i+1}", ["(auto)"] + all_crudes,
                key=f"dedic_{i}", label_visibility="collapsed",
            )
            if choice != "(auto)":
                dedication[i] = choice

    if st.button("▶ Run scheduler", type="primary"):
        cargoes = [
            {"crude": row["crude"], "volume": row["volume_m3"],
             "eta": pd.to_datetime(row["eta"]).to_pydatetime()}
            for _, row in cargo_df.iterrows()
        ]
        ops = schedule_cargoes(cargoes, st.session_state.crudes, config, dedication or None)
        st.session_state.ops = ops
        st.success(f"Scheduled {len(ops)} cargoes into {len(set(o['tank'] for o in ops))} tanks")

    if "ops" in st.session_state and st.session_state.ops:
        ops = st.session_state.ops

        # ---- Gantt
        st.markdown("#### Gantt chart — every tank, every hour")
        gantt = schedule_gantt(ops)
        st.plotly_chart(gantt, use_container_width=True)

        # ---- Operation table
        st.markdown("#### Per-tank operations detail")
        table_rows = []
        for op in ops:
            table_rows.append({
                "Tank": op["tank"],
                "Crude": op["crude"],
                "Volume (m³)": f"{op['volume_m3']:,.0f}",
                "Fill start": op["fill_start"].strftime("%Y-%m-%d %H:%M"),
                "Fill rate (m³/h)": f"{op['fill_rate_high']:,.0f}",
                "Fill duration (h)": op["fill_hours"],
                "Settle (h)": op["settle_hours"],
                "Discharge start": op["settle_end"].strftime("%Y-%m-%d %H:%M"),
                "Discharge (h)": op["discharge_hours"],
                "Tank ready": op["tank_ready"].strftime("%Y-%m-%d %H:%M"),
            })
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        # ---- Recommended actions
        st.markdown("#### Recommended immediate actions")
        first = ops[0]
        st.info(
            f"**Fill Tank-{first['tank']} with {first['crude']}.** "
            f"Volume {first['volume_m3']:,.0f} m³. "
            f"Start {first['fill_start']:%Y-%m-%d %H:%M}. "
            f"Hold the inlet at **{first['fill_rate_low']:,.0f} m³/h** (≈{v1} m/s) "
            f"until the inlet is submerged (first 10%), then ramp to "
            f"**{first['fill_rate_high']:,.0f} m³/h** (≈{v2} m/s). "
            f"Total fill duration: **{first['fill_hours']} hours**. "
            f"Settling period: **{first['settle_hours']} hours** — do not disturb. "
            f"Discharge on **{first['settle_end']:%Y-%m-%d %H:%M}** at "
            f"**{Q_dis:,.0f} m³/h** for **{first['discharge_hours']} hours**. "
            f"Tank will be ready for cleaning at **{first['tank_ready']:%Y-%m-%d %H:%M}**."
        )

        # ---- Where to dedicate
        st.markdown("#### Recommended tank dedication (based on this schedule)")
        by_crude = {}
        for op in ops:
            by_crude.setdefault(op["crude"], []).append(op["tank"])
        for crude, tanks in by_crude.items():
            st.write(f"- **{crude}** → Tanks {sorted(set(tanks))}")

# ------------------------------------------------------------
# TAB: COMPATIBILITY
# ------------------------------------------------------------
with tab_comp:
    st.subheader("Will mixing two crudes cause precipitation?")
    names = list(st.session_state.crudes.keys())
    if len(names) < 2:
        st.warning("Add at least two crudes to the database.")
    else:
        c1 = st.selectbox("Crude A", names, index=0)
        c2 = st.selectbox("Crude B", names, index=min(1, len(names)-1))
        frac_a = st.slider("Fraction of A (%)", 5, 95, 50, 5)
        fracs = (frac_a / 100.0, 1.0 - frac_a / 100.0)

        rep = compatibility_report(c1, c2, st.session_state.crudes, fracs)

        c1s, c2s, bs = st.columns(3)
        s1, i1 = cii_status(rep["cii_pure1"])
        s2, i2 = cii_status(rep["cii_pure2"])
        sb, ib = cii_status(rep["cii_blend"])
        c1s.metric(f"{c1} CII", f"{rep['cii_pure1']:.3f}", s1)
        c2s.metric(f"{c2} CII", f"{rep['cii_pure2']:.3f}", s2)
        bs.metric(f"Blend CII ({frac_a}/{100-frac_a})", f"{rep['cii_blend']:.3f}", sb)

        st.markdown(f"### {rep['precip_icon']} {rep['precip']}")
        if rep["cii_blend"] > 0.9:
            st.error(
                "Asphaltenes will flocculate. The blend's resin-to-asphaltene ratio "
                "has fallen below the stability threshold. Do NOT put these two crudes "
                "in the same tank without a compatibility test on a sample."
            )
        elif rep["cii_blend"] > 0.7:
            st.warning(
                "Borderline. The blend may hold together, but any shear or temperature "
                "swing could trigger precipitation. Blend slowly, in small increments, "
                "with continuous sampling."
            )
        else:
            st.success("Blend is stable. Still verify with a laboratory compatibility test.")

        st.markdown(f"**Sulphur note:** {rep['sulphur_note']}")
        st.markdown(f"**Viscosity note:** {rep['visc_note']}")

        # Simple stacked bar of SARA components
        db = st.session_state.crudes
        components = ["S", "A", "R", "As"]
        labels = {"S": "Saturates", "A": "Aromatics", "R": "Resins", "As": "Asphaltenes"}
        colors = {"S": "#3498db", "A": "#9b59b6", "R": "#f39c12", "As": "#2c3e50"}

        fig = go.Figure()
        for comp in components:
            vals = [
                db[c1]["sara"][comp],
                db[c2]["sara"][comp],
                fracs[0]*db[c1]["sara"][comp] + fracs[1]*db[c2]["sara"][comp],
            ]
            fig.add_trace(go.Bar(
                x=[c1, c2, "Blend"],
                y=vals, name=labels[comp], marker_color=colors[comp],
            ))
        fig.update_layout(
            barmode="stack", yaxis_title="wt%",
            title="SARA comparison (estimated if not from assay)",
            height=380, margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------
# TAB: 3D
# ------------------------------------------------------------
with tab_3d:
    st.subheader("Live 3D tank state — with precipitation indicators")
    st.caption(
        "Each tank shows a water layer (blue), a crude layer (coloured), and — if precipitation "
        "is predicted — a dark sediment layer at the bottom plus a ⚠️ label."
    )

    db = st.session_state.crudes
    crude_names = list(db.keys())

    tank_state = []
    cols = st.columns(3)
    for i in range(9):
        with cols[i % 3]:
            st.markdown(f"**Tank-{i+1}**")
            crude = st.selectbox(
                f"Crude-{i}", ["Empty"] + crude_names,
                index=((i % len(crude_names)) + 1) if i < 6 else 0,
                key=f"c3d_{i}", label_visibility="collapsed",
            )
            level = st.slider(
                f"Level-{i}", 0.0, 20.0, float(12 + (i % 4)),
                0.5, key=f"l3d_{i}", label_visibility="collapsed",
            )
            water = st.slider(
                f"Water-{i}", 0.0, 3.0, float(0.3 + (i % 3) * 0.4),
                0.1, key=f"w3d_{i}", label_visibility="collapsed",
            )
            if crude == "Empty":
                level, water = 0.0, 0.0

            # Precipitation flag: if this crude's CII > 0.9 OR if water > 0 and crude is heavy
            cii = blend_cii([crude], [1.0], db) if crude != "Empty" else 0.0
            precip = cii > 0.9 or (crude != "Empty" and db[crude]["asphaltenes"] > 5 and water > 0.5)

            tank_state.append({
                "crude": crude, "level": level, "water": water, "precip": precip,
            })

    fig = build_3d(tank_state, db)
    st.plotly_chart(fig, use_container_width=True)

    st.caption("Rotate with drag, zoom with scroll. Dark sediment = asphaltene precipitation predicted by CII.")

# ------------------------------------------------------------
# TAB: CASE STUDIES
# ------------------------------------------------------------
with tab_cases:
    st.subheader("Real and calculated case studies")
    st.caption(
        "Each case is based either on a documented industry incident or on a numerical "
        "calculation using the crude properties in the sidebar. They exist to show what "
        "goes wrong when the physics is ignored."
    )
    for case in CASE_STUDIES:
        with st.expander(case["title"]):
            st.markdown("**Scenario**")
            st.write(case["scenario"])
            st.markdown("**Lesson**")
            st.info(case["lesson"])

# ------------------------------------------------------------
# TAB: MANUAL
# ------------------------------------------------------------
with tab_manual:
    st.subheader("Download the user manual")
    st.caption(
        "The manual explains the physics, how to use the tool, how different assays change "
        "the answers, and the known limitations. It is generated live from the current "
        "crude database."
    )
    buf = generate_manual(st.session_state.crudes)
    st.download_button(
        "📄 Download user manual (.docx)",
        data=buf,
        file_name="nine_tank_optimizer_manual.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    st.markdown("### What's inside")
    st.write("- Section 1: What the tool does")
    st.write("- Section 2: The physics (Stokes, Kolmogorov, CII)")
    st.write("- Section 3: Recommended nine-tank dedication")
    st.write("- Section 4: Step-by-step usage")
    st.write("- Section 5: How different crude assays change the answers")
    st.write("- Section 6: Known limitations")
    st.write("- Section 7: Current crude property table")
