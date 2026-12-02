"""Nine-Tank Crude Tank Farm Scheduler and Blender.

Run with: streamlit run main.py
Install dependencies with: pip install -r requirements.txt
"""
from __future__ import annotations

from copy import deepcopy
from datetime import date
from io import BytesIO
import math
import re
from typing import Any, Dict, Mapping, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor
    DOCX_AVAILABLE = True
except Exception:  # Word manual is optional if python-docx is not installed.
    DOCX_AVAILABLE = False

from tank_farm_engine import (
    DEFAULT_CRUDES,
    STATUS_ORDER,
    api_to_sg,
    blend_properties,
    cii_status,
    generate_arrival_plan,
    mixing_energy_j_kg,
    required_settling_hours,
    simulate,
    stokes_settling_hours,
    target_batch_volumes,
)


st.set_page_config(
    page_title="Nine-Tank Farm Scheduler & Blender",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# SESSION STATE
# -----------------------------------------------------------------------------
if "crudes" not in st.session_state:
    st.session_state.crudes = deepcopy(DEFAULT_CRUDES)
if "demand" not in st.session_state:
    st.session_state.demand = {
        "rate": 50_000.0,
        "composition": {
            "Kirkuk": 0.10,
            "Basrah Medium": 0.10,
            "Turkish Blend (15 API)": 0.80,
        },
        "horizon": 120.0,
    }
if "arrival_plan_version" not in st.session_state:
    st.session_state.arrival_plan_version = 0
if "arrivals_df" not in st.session_state:
    st.session_state.arrivals_df = pd.DataFrame(
        generate_arrival_plan(
            st.session_state.demand,
            st.session_state.crudes,
            st.session_state.demand["horizon"],
            90_000.0,
        )
    )

# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------
def safe_key(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()


def read_number(value: Any) -> Optional[float]:
    if isinstance(value, (int, float, np.integer, np.floating)) and not pd.isna(value):
        return float(value)
    if value is None or pd.isna(value):
        return None
    match = re.search(r"[-+]?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", str(value).replace(",", ""))
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def parse_assay(uploaded_file) -> Dict[str, Any]:
    """Read a BP-style Excel assay and use laboratory SARA when it is present.

    If the workbook does not contain all four SARA components, the app creates
    a clearly labelled approximate SARA estimate from API and asphaltenes.
    """
    name = uploaded_file.name.lower()
    if name.endswith(".xlsx"):
        engine = "openpyxl"
    elif name.endswith(".xls"):
        engine = "xlrd"
    else:
        raise ValueError("Please upload an .xls or .xlsx assay workbook.")

    try:
        uploaded_file.seek(0)
        workbook = pd.read_excel(uploaded_file, sheet_name=None, header=None, engine=engine)
    except ImportError as exc:
        if engine == "xlrd":
            raise RuntimeError("Reading .xls files requires xlrd. Install it with: pip install xlrd>=2.0.1") from exc
        raise RuntimeError(f"Could not read the assay workbook: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"Could not open assay workbook: {exc}") from exc

    if not workbook:
        raise ValueError("The workbook contains no readable worksheets.")
    df = workbook.get("Summary")
    if df is None:
        df = next(iter(workbook.values()))

    def grab_number(labels) -> Optional[float]:
        if isinstance(labels, str):
            labels = [labels]
        labels_norm = [str(x).lower() for x in labels]
        for _, row in df.iterrows():
            values = list(row)
            for j, value in enumerate(values):
                if isinstance(value, str) and any(label in value.lower() for label in labels_norm):
                    # Only parse a number embedded after an explicit separator.
                    # Otherwise labels such as "Viscosity at 20" would be misread as 20 cSt.
                    if ":" in value or "=" in value:
                        embedded_text = re.split(r"[:=]", value, maxsplit=1)[1]
                        embedded = read_number(embedded_text)
                        if embedded is not None:
                            return embedded
                    for candidate in values[j + 1 : min(j + 7, len(values))]:
                        number = read_number(candidate)
                        if number is not None:
                            return number
        return None

    api = grab_number(["gravity (°api)", "gravity (api)", "api gravity", "°api"])
    viscosity = grab_number(["viscosity at 20", "kinematic viscosity at 20"])
    viscosity_temp = 20.0
    if viscosity is None:
        viscosity = grab_number(["viscosity at 30", "kinematic viscosity at 30"])
        viscosity_temp = 30.0
    if api is None:
        raise ValueError("Could not find API gravity in the Summary sheet (or first worksheet).")
    if viscosity is None or viscosity <= 0:
        raise ValueError("Could not find a positive viscosity at 20°C or 30°C. A viscosity value is required for Stokes settling.")

    sulphur = grab_number(["sulphur (%wt)", "sulfur (%wt)", "sulphur", "sulfur"])
    asphaltenes = grab_number(["asphaltenes"])
    pour_point = grab_number(["pour point"])

    sara_values = {
        "S": grab_number(["saturates", "saturated hydrocarbons"]),
        "A": grab_number(["aromatics", "aromatic hydrocarbons"]),
        "R": grab_number(["resins"]),
        "As": asphaltenes,
    }
    has_lab_sara = all(v is not None for v in sara_values.values())
    data_quality = []
    if asphaltenes is None and sara_values["As"] is not None:
        asphaltenes = sara_values["As"]
    if asphaltenes is None:
        raise ValueError("Could not find asphaltenes or a complete SARA analysis in the assay.")

    if has_lab_sara:
        sara = {k: float(v) for k, v in sara_values.items()}
        sara_total = sum(sara.values())
        if sara_total <= 0 or not 70.0 <= sara_total <= 130.0:
            raise ValueError(f"Lab SARA values sum to {sara_total:.1f}%; expected approximately 100%. Check the assay units/labels.")
        if abs(sara_total - 100.0) > 0.5:
            sara = {k: v * 100.0 / sara_total for k, v in sara.items()}
            data_quality.append("Laboratory SARA total was normalised to 100% because of rounding / reporting differences.")
        sara_source = "Laboratory SARA values read from workbook"
    else:
        # Screening estimate only. It is not represented as a laboratory assay.
        sats = max(30.0, min(65.0, 75.0 - 0.9 * (float(api) - 15.0)))
        resins = max(8.0, min(30.0, 25.0 - 0.4 * (float(api) - 15.0)))
        aromatics = 100.0 - sats - resins - float(asphaltenes)
        if aromatics < 0:
            raise ValueError("API/asphaltenes estimate produces an invalid negative aromatic fraction. Enter laboratory SARA values.")
        sara = {"S": sats, "A": aromatics, "R": resins, "As": float(asphaltenes)}
        sara_source = "Estimated from API and asphaltenes — not laboratory SARA"
        data_quality.append("SARA was estimated because the workbook did not contain all four SARA components. Confirm with laboratory data before operational use.")

    crude_name = uploaded_file.name.rsplit(".", 1)[0]
    return {
        "source": uploaded_file.name,
        "api": float(api),
        "sg": api_to_sg(float(api)),
        "visc_20": float(viscosity),
        "visc_temp_c": viscosity_temp,
        "asphaltenes": float(asphaltenes),
        "sulphur": float(sulphur) if sulphur is not None else 2.0,
        "pour_point": float(pour_point) if pour_point is not None else -30.0,
        "sara": sara,
        "sara_source": sara_source,
        "data_quality": data_quality,
        "settle_override_h": None,
    }


def events_to_bars(events, n_tanks: int = 9):
    bars = []
    if not events:
        return bars
    for tank_id in range(1, n_tanks + 1):
        tank_events = sorted([e for e in events if e["tank"] == tank_id], key=lambda e: e["t"])
        if len(tank_events) < 2:
            continue
        start = tank_events[0]["t"]
        current_status = tank_events[0]["status"]
        for event in tank_events[1:]:
            if event["status"] != current_status:
                if event["t"] > start:
                    bars.append({"tank": tank_id, "start": start, "end": event["t"], "status": current_status})
                current_status = event["status"]
                start = event["t"]
        last_time = tank_events[-1]["t"]
        if last_time > start:
            bars.append({"tank": tank_id, "start": start, "end": last_time, "status": current_status})
    return bars


STATUS_COLORS = {
    "empty": "#e8edf2",
    "receiving": "#2f80ed",
    "settling": "#f2a541",
    "ready": "#219653",
    "blending": "#8e44ad",
    "discharging": "#e67e22",
    "cleaning": "#95a5a6",
}


def gantt_figure(events, n_tanks=9):
    bars = events_to_bars(events, n_tanks)
    fig = go.Figure()
    seen = set()
    for bar in bars:
        status = bar["status"]
        fig.add_trace(go.Bar(
            x=[bar["end"] - bar["start"]],
            y=[f"Tank {bar['tank']:02d}"],
            base=[bar["start"]],
            orientation="h",
            marker_color=STATUS_COLORS.get(status, "#bdc3c7"),
            name=status.title(),
            showlegend=status not in seen,
            hovertemplate=(f"Tank {bar['tank']}<br>{status.title()}<br>"
                           f"Duration: {bar['end'] - bar['start']:.1f} h<extra></extra>"),
        ))
        seen.add(status)
    fig.update_layout(
        barmode="overlay",
        xaxis_title="Hours from simulation start",
        yaxis=dict(categoryorder="array", categoryarray=[f"Tank {i:02d}" for i in range(n_tanks, 0, -1)]),
        height=500,
        margin=dict(l=10, r=10, t=25, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def tank_3d_figure(snapshot, working_cap_m3: float, water_bottom_pct: float = 0.5):
    """Illustrative 3D tank display; water / sediment bands are visual indicators."""
    color_map = {
        "Kirkuk": "rgba(217,119,69,0.86)",
        "Basrah Medium": "rgba(58,134,190,0.86)",
        "Turkish Blend (15 API)": "rgba(132,78,55,0.90)",
        "blend": "rgba(142,68,173,0.88)",
        "empty": "rgba(220,225,230,0.18)",
    }
    diameter = 80.0
    radius = diameter / 2.0
    height = working_cap_m3 / (math.pi * radius**2)
    theta = np.linspace(0, 2 * np.pi, 48)
    fig = go.Figure()

    for index, tank in enumerate(snapshot):
        row, col = divmod(index, 3)
        x0 = col * diameter * 1.55 + diameter
        y0 = row * diameter * 1.55 + diameter
        theta_grid, z_grid = np.meshgrid(theta, np.linspace(0, height, 5))
        fig.add_trace(go.Surface(
            x=x0 + radius * np.cos(theta_grid),
            y=y0 + radius * np.sin(theta_grid),
            z=z_grid,
            opacity=0.10,
            colorscale=[[0, "#7f8c8d"], [1, "#7f8c8d"]],
            showscale=False,
            hoverinfo="skip",
            showlegend=False,
        ))

        volume = max(0.0, float(tank.get("volume", 0.0)))
        level = min(height, height * volume / working_cap_m3)
        status = tank.get("status", "empty")
        crude = tank.get("crude")
        is_blend = status in ("blending", "discharging") or bool(tank.get("composition"))
        color_key = "blend" if is_blend else (crude or "empty")
        fill_color = color_map.get(color_key, "rgba(80,130,160,0.82)" if volume > 0 else color_map["empty"])

        water_h = min(height * max(0.0, water_bottom_pct) / 100.0, height * 0.05) if volume > 0 else 0.0
        if level > water_h + 0.03:
            z_fill = np.linspace(water_h, level, 5)
            tf, zf = np.meshgrid(theta, z_fill)
            fig.add_trace(go.Surface(
                x=x0 + (radius - 0.6) * np.cos(tf),
                y=y0 + (radius - 0.6) * np.sin(tf),
                z=zf,
                opacity=0.88,
                colorscale=[[0, fill_color], [1, fill_color]],
                showscale=False,
                hoverinfo="skip",
                showlegend=False,
            ))

        # The water-bottom band is an operator-set visual assumption, not a measured water volume.
        if water_h > 0.03:
            tw, zw = np.meshgrid(theta, np.linspace(0.01, water_h, 2))
            fig.add_trace(go.Surface(
                x=x0 + (radius - 0.9) * np.cos(tw),
                y=y0 + (radius - 0.9) * np.sin(tw),
                z=zw,
                opacity=0.9,
                colorscale=[[0, "rgba(35,120,220,0.95)"], [1, "rgba(35,120,220,0.95)"]],
                showscale=False,
                hoverinfo="skip",
                showlegend=False,
            ))

        # Dark sediment band is only an instability-risk flag, not a deposition prediction.
        if tank.get("sediment_flag") or (tank.get("cii") is not None and tank.get("cii", 0) >= 0.90):
            sediment_h = height * 0.018
            ts, zs = np.meshgrid(theta, np.linspace(water_h + 0.02, water_h + sediment_h, 2))
            fig.add_trace(go.Surface(
                x=x0 + (radius - 1.2) * np.cos(ts),
                y=y0 + (radius - 1.2) * np.sin(ts),
                z=zs,
                opacity=0.98,
                colorscale=[[0, "rgba(25,18,14,1)"], [1, "rgba(25,18,14,1)"]],
                showscale=False,
                hoverinfo="skip",
                showlegend=False,
            ))

        cii = tank.get("cii")
        cii_text = f"<br>CII {cii:.2f}" if cii is not None else ""
        crude_text = "Blend" if is_blend else (crude or "No crude")
        label = f"Tank {tank['tank']}<br>{status.title()}<br>{crude_text}<br>{volume:,.0f} m³{cii_text}"
        fig.add_trace(go.Scatter3d(
            x=[x0], y=[y0], z=[height + 2.5],
            mode="text", text=[label],
            textfont=dict(size=9, color="#17202a"),
            showlegend=False,
            hoverinfo="skip",
        ))

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(title="Tank height (m)", range=[0, height * 1.35]),
            aspectmode="data",
            camera=dict(eye=dict(x=1.55, y=1.55, z=1.1)),
        ),
        height=700,
        margin=dict(l=0, r=0, t=10, b=0),
        showlegend=False,
    )
    return fig


def make_manual(db, settings):
    if not DOCX_AVAILABLE:
        raise RuntimeError("python-docx is not installed. Install it with: pip install python-docx")
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)
    normal = doc.styles["Normal"]
    normal.font.name = "Aptos"
    normal.font.size = Pt(10)
    normal.font.color.rgb = RGBColor(48, 60, 72)

    title = doc.add_heading("Nine-Tank Crude Tank Farm Scheduler and Blender", 0)
    title.runs[0].font.color.rgb = RGBColor(26, 74, 138)
    p = doc.add_paragraph("User guide and calculation basis")
    p.runs[0].italic = True

    doc.add_heading("1. Purpose and operating basis", level=1)
    doc.add_paragraph(
        "The scheduler starts from refinery throughput and the refinery's target crude composition. "
        "It assigns the nine fungible tanks to receiving, settling, ready crude storage, blending, "
        "discharging, cleaning and empty service as inventory and demand change. No tank is permanently "
        "dedicated to a crude or operating function."
    )
    doc.add_heading("2. Refinery demand and blend calculation", level=1)
    doc.add_paragraph(
        "The refinery rate is entered in m³/day. The recipe is entered as crude mass fractions and must "
        "sum to 1.000. The tool converts each mass fraction to a required component volume using the "
        "assay specific gravity and the selected blend-tank working capacity. Blend SG is calculated "
        "from total component mass divided by total blend volume; API is then calculated from blend SG."
    )
    doc.add_paragraph(
        "SARA components are combined on a mass-weighted basis. The displayed Colloidal Instability "
        "Index is CII = (Saturates + Asphaltenes) / (Resins + Aromatics). The 0.70 and 0.90 bands are "
        "screening thresholds configured for this application; the index is not a kinetic model and "
        "does not by itself predict precipitation rate, deposit mass or desalter performance."
    )
    doc.add_heading("3. Tank state machine and scheduling", level=1)
    doc.add_paragraph(
        "At each simulation interval, due cargoes are allocated to empty tanks. A cargo larger than one "
        "tank is split across multiple available tanks; any balance remains queued and is not discarded. "
        "A receiving tank handles one crude only. When its assigned volume has been received, it enters "
        "settling. It becomes ready only after the required settling dwell has elapsed."
    )
    doc.add_paragraph(
        "When refinery buffer inventory falls below its trigger, the scheduler looks for one empty tank "
        "to act as the blend tank and checks that all component volumes are available in ready source tanks. "
        "The blend tank draws each component in the refinery's target mass proportions, subject to one "
        "aggregate blend-draw-rate limit. The source tanks remain ready until their contents are consumed; "
        "empty source tanks then enter cleaning. The charged blend tank undergoes its configured mixing "
        "period, then discharges into the refinery buffer."
    )
    doc.add_heading("4. Stokes settling calculation", level=1)
    doc.add_paragraph(
        "The ideal droplet settling velocity is calculated from Stokes' law: v = Δρ·g·d²/(18μ). "
        "The settling time is tank settling depth divided by velocity. Kinematic viscosity in cSt is "
        "converted to dynamic viscosity using crude SG. The calculation uses the entered viscosity at "
        "its stated measurement / operating temperature, water density and droplet diameter. Dwell is "
        "rounded upward to the selected interval. A validated operator dwell override can be entered "
        "per crude; the source of the dwell value is shown in the app."
    )
    doc.add_paragraph(
        "Stokes' law assumes isolated spherical droplets, laminar settling and a Newtonian continuous "
        "phase. It does not model coalescence, hindered settling, tank internals, temperature gradients, "
        "sludge, interfacial films or non-Newtonian behaviour. Turkish Blend's supplied 200 cSt viscosity "
        "at 20°C gives a much longer ideal 150 μm droplet settling estimate than a 120-hour operating "
        "target; a shorter validated dwell requires representative operating-temperature viscosity "
        "and/or validated settling-test data."
    )
    doc.add_heading("5. Mixing energy", level=1)
    doc.add_paragraph(
        "Specific mixing energy is calculated as mixer power multiplied by mixing duration, divided "
        "by total batch mass: E = P·t/m (J/kg). The model uses the mass of the scheduled batch calculated "
        "from the blend SG. The configured ceiling is 50 J/kg by default. A batch can be blocked when "
        "its forecast energy exceeds the ceiling, or the operator can allow it with a critical alert. "
        "The energy result is an input-energy estimate and does not resolve local shear, impeller design, "
        "mixing uniformity or droplet-size distribution."
    )
    doc.add_heading("6. Alerts and outputs", level=1)
    doc.add_paragraph(
        "Alerts cover refinery feed shortfall, incoming cargo waiting for tank capacity, unavailable "
        "ready crude, CII above the instability threshold, and mixing energy above the ceiling. The Gantt "
        "chart shows dynamic tank states. The 3D tank view shows status, crude / blend identity and volume. "
        "The water-bottom band is a user-set visual assumption; the dark sediment band is an instability "
        "risk indicator, not a predicted sediment quantity."
    )
    doc.add_heading("7. Assay data and limitations", level=1)
    doc.add_paragraph(
        "Laboratory SARA values are preferred. If the uploaded workbook does not contain all SARA "
        "components, the app may estimate them from API and asphaltenes and labels them as estimated. "
        "Estimated SARA must not be treated as laboratory data. Viscosity is required for settling; "
        "the app does not automatically correct viscosity for temperature. Enter a measured viscosity "
        "at the intended storage condition or use a validated operating override."
    )
    doc.add_paragraph(
        "The scheduler is a deterministic, step-based heuristic, not a mixed-integer optimisation model, "
        "a validated refinery planning system or a safety instrumented system. Results depend on tank "
        "capacities, process rates, cargo timing, initial buffer, settling assumptions and assay quality. "
        "Use the outputs for planning studies and review them against operating procedures and laboratory data."
    )
    doc.add_heading("8. Current crude data", level=1)
    table = doc.add_table(rows=1, cols=7)
    table.style = "Light Shading Accent 1"
    headers = ["Crude", "API", "SG", "Viscosity (cSt)", "SARA source", "Asph. wt%", "Sulphur wt%"]
    for cell, value in zip(table.rows[0].cells, headers):
        cell.text = value
    for name, crude in db.items():
        cells = table.add_row().cells
        vals = [
            name,
            f"{crude['api']:.1f}",
            f"{crude['sg']:.4f}",
            f"{crude['visc_20']:.2f} @ {crude.get('visc_temp_c', 20):g}°C",
            crude.get("sara_source", "Not specified"),
            f"{crude['asphaltenes']:.2f}",
            f"{crude['sulphur']:.2f}",
        ]
        for cell, value in zip(cells, vals):
            cell.text = str(value)
    doc.add_heading("9. Active simulation settings", level=1)
    for key, value in settings.items():
        doc.add_paragraph(f"{key}: {value}", style="List Bullet")

    out = BytesIO()
    doc.save(out)
    out.seek(0)
    return out


# -----------------------------------------------------------------------------
# SIDEBAR — ASSAYS AND OPERATING PARAMETERS
# -----------------------------------------------------------------------------
st.sidebar.title("🛢️ Tank Farm Scheduler")
st.sidebar.caption("Refinery demand → dynamic tank roles → blend → refinery feed")

with st.sidebar.expander("Crude database and assay", expanded=False):
    upload = st.file_uploader("Upload crude assay (.xlsx / .xls)", type=["xlsx", "xls"], key="assay_uploader")
    new_crude_name = st.text_input("Crude name", value="Uploaded Crude", key="assay_crude_name")
    if upload is not None and st.button("Parse and add crude", key="parse_assay_button"):
        try:
            parsed = parse_assay(upload)
            clean_name = new_crude_name.strip() or upload.name.rsplit(".", 1)[0]
            st.session_state.crudes[clean_name] = parsed
            st.success(f"Added {clean_name}: {parsed['api']:.1f} API, {parsed['visc_20']:.2f} cSt.")
            if parsed.get("data_quality"):
                for note in parsed["data_quality"]:
                    st.warning(note)
        except Exception as exc:
            st.error(f"Assay import failed: {exc}")

    st.caption("The viscosity entered here is used directly in Stokes' law. Enter a measured value at the intended storage condition; temperature correction is not inferred.")
    for crude_name, crude in list(st.session_state.crudes.items()):
        with st.expander(crude_name, expanded=False):
            crude_key = safe_key(crude_name)
            crude["visc_20"] = st.number_input(
                f"Viscosity used for settling (cSt) — {crude_name}",
                min_value=0.01,
                max_value=10000.0,
                value=float(crude["visc_20"]),
                step=0.5,
                key=f"visc_{crude_key}",
            )
            crude["visc_temp_c"] = st.number_input(
                f"Viscosity measurement temperature (°C) — {crude_name}",
                min_value=-20.0,
                max_value=200.0,
                value=float(crude.get("visc_temp_c", 20.0)),
                step=1.0,
                key=f"visc_temp_{crude_key}",
            )
            override_value = float(crude.get("settle_override_h") or 0.0)
            override_input = st.number_input(
                f"Validated dwell override (h; 0 = use Stokes) — {crude_name}",
                min_value=0.0,
                max_value=10000.0,
                value=override_value,
                step=6.0,
                key=f"settle_override_{crude_key}",
            )
            crude["settle_override_h"] = override_input if override_input > 0 else None
            sara = crude["sara"]
            cii_crude = (sara["S"] + sara["As"]) / max(1e-9, sara["R"] + sara["A"])
            st.write(f"**{crude['api']:.1f} API · SG {crude['sg']:.4f} · single-crude CII {cii_crude:.3f}**")
            st.caption(crude.get("sara_source", "SARA source not specified"))
            if crude.get("data_quality"):
                for note in crude["data_quality"]:
                    st.warning(note)

st.sidebar.divider()
st.sidebar.subheader("Tank and process settings")
working_cap = st.sidebar.number_input("Working capacity per tank (m³)", 1000, 150000, 90000, 1000)
fill_rate = st.sidebar.number_input("Receiving rate per active tank (m³/h)", 100, 10000, 1800, 100)
blend_rate = st.sidebar.number_input("Aggregate blend draw rate (m³/h)", 100, 10000, 1200, 100)
discharge_rate = st.sidebar.number_input("Discharge rate per tank (m³/h)", 100, 10000, 2200, 100)
clean_h = st.sidebar.number_input("Cleaning duration (h)", 0, 240, 48, 6)

st.sidebar.subheader("Settling model — Stokes' law")
settling_depth = st.sidebar.number_input("Effective settling depth (m)", 1.0, 40.0, 15.0, 1.0)
droplet_um = st.sidebar.number_input("Water droplet diameter (µm)", 20.0, 2000.0, 150.0, 10.0)
water_density = st.sidebar.number_input("Water density (kg/m³)", 950.0, 1200.0, 1000.0, 1.0)
settling_rounding = st.sidebar.number_input("Conservative dwell rounding interval (h)", 1.0, 24.0, 6.0, 1.0)

st.sidebar.subheader("Blend mixing")
mixer_power = st.sidebar.number_input("Mixer power (kW)", 0.0, 5000.0, 200.0, 25.0)
mixer_duration = st.sidebar.number_input("Mixing duration after charging (h)", 0.0, 48.0, 2.0, 0.5)
energy_ceiling = st.sidebar.number_input("Mixing energy ceiling (J/kg)", 1.0, 500.0, 50.0, 1.0)
block_unstable = st.sidebar.checkbox("Block blends at / above CII instability threshold", value=True)
block_energy = st.sidebar.checkbox("Block blends above mixing-energy ceiling", value=True)
reserve_empty = st.sidebar.checkbox("Reserve tank slots for missing recipe crudes and a blend vessel", value=True)

st.sidebar.subheader("Refinery buffer and simulation")
buffer_capacity_h = st.sidebar.number_input("Refinery buffer capacity (hours of feed)", 1.0, 72.0, 24.0, 1.0)
buffer_target_h = st.sidebar.number_input("Start a new blend below (hours of feed)", 0.0, 48.0, 12.0, 1.0)
initial_buffer_h = st.sidebar.number_input("Opening refinery buffer (hours of feed)", 0.0, 72.0, 8.0, 1.0)
step_hours = st.selectbox("Simulation time step", options=[1, 2, 3, 6, 12], index=0)
water_bottom_pct = st.sidebar.number_input("Illustrative water-bottom layer (%)", 0.0, 5.0, 0.5, 0.1)

config = {
    "n_tanks": 9,
    "working_cap_m3": float(working_cap),
    "fill_rate_m3_h": float(fill_rate),
    "blend_rate_m3_h": float(blend_rate),
    "discharge_rate_m3_h": float(discharge_rate),
    "clean_h": float(clean_h),
    "settling_depth_m": float(settling_depth),
    "droplet_diameter_um": float(droplet_um),
    "water_density_kg_m3": float(water_density),
    "settling_rounding_h": float(settling_rounding),
    "mixing_power_kw": float(mixer_power),
    "mixing_duration_h": float(mixer_duration),
    "mixing_energy_ceiling_j_kg": float(energy_ceiling),
    "block_unstable_blends": bool(block_unstable),
    "block_energy_overrun": bool(block_energy),
    "reserve_empty_for_blend": bool(reserve_empty),
    "unstable_cii_threshold": 0.90,
    "refinery_buffer_capacity_h": float(buffer_capacity_h),
    "refinery_buffer_target_h": float(buffer_target_h),
    "initial_refinery_buffer_h": float(initial_buffer_h),
    "step_hours": float(step_hours),
}

# -----------------------------------------------------------------------------
# TABS
# -----------------------------------------------------------------------------
tab_demand, tab_arrivals, tab_schedule, tab_blend, tab_3d, tab_cases, tab_manual = st.tabs([
    "🏭 Refinery Demand",
    "🚢 Tanker Arrivals",
    "📅 Schedule",
    "🧪 Blend Analysis",
    "🧊 3D Tank Farm",
    "📚 Case Studies",
    "📄 User Manual",
])

# --- DEMAND TAB: demand is the primary operating input.
with tab_demand:
    st.subheader("Refinery feed requirement")
    st.write("Start with the refinery's required throughput and target crude recipe. The tank farm schedule is calculated to serve this demand.")
    c1, c2, c3 = st.columns(3)
    with c1:
        refinery_rate = st.number_input("Refinery demand (m³/day)", 1000, 250000, int(st.session_state.demand.get("rate", 50000)), 1000)
    with c2:
        planning_horizon = st.number_input("Planning horizon (days)", 1, 365, int(st.session_state.demand.get("horizon", 120)), 1)
    with c3:
        st.metric("Tank farm", "9 fungible tanks", "Roles assigned dynamically")

    st.markdown("**Refinery recipe — mass fractions (%)**")
    crude_names = list(st.session_state.crudes.keys())
    saved_mix = st.session_state.demand.get("composition", {})
    mix_cols = st.columns(min(4, max(1, len(crude_names))))
    composition_percent: Dict[str, float] = {}
    for i, crude_name in enumerate(crude_names):
        with mix_cols[i % len(mix_cols)]:
            default_pct = float(saved_mix.get(crude_name, 0.0)) * 100.0
            composition_percent[crude_name] = st.number_input(
                f"{crude_name} (%)",
                min_value=0.0,
                max_value=100.0,
                value=max(0.0, min(100.0, default_pct)),
                step=1.0,
                key=f"recipe_{safe_key(crude_name)}",
            )
    composition_total = sum(composition_percent.values())
    st.write(f"**Recipe total: {composition_total:.1f}%**")
    recipe_valid = abs(composition_total - 100.0) <= 0.05
    if not recipe_valid:
        st.error("The refinery recipe must total exactly 100% before the scheduler can run. Adjust the mass fractions; values are not silently normalised.")
        demand_composition = {}
    else:
        demand_composition = {c: p / 100.0 for c, p in composition_percent.items() if p > 0}
        st.session_state.demand = {
            "rate": float(refinery_rate),
            "composition": demand_composition,
            "horizon": float(planning_horizon),
        }

    if recipe_valid:
        try:
            batch_volumes = target_batch_volumes(float(working_cap), demand_composition, st.session_state.crudes)
            blend_preview = blend_properties(batch_volumes, st.session_state.crudes)
            assert blend_preview is not None
            cii_label, cii_icon = cii_status(blend_preview["cii"])
            energy_preview = mixing_energy_j_kg(mixer_power, mixer_duration, blend_preview["mass_kg"])
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Blend API", f"{blend_preview['api']:.2f}")
            m2.metric("Blend SG", f"{blend_preview['sg']:.4f}")
            m3.metric("Blend CII", f"{blend_preview['cii']:.3f}", f"{cii_icon} {cii_label}")
            m4.metric("Mixing energy", f"{energy_preview:.1f} J/kg", f"Ceiling {energy_ceiling:.0f} J/kg")
            vdf = pd.DataFrame([
                {
                    "Crude": crude,
                    "Recipe mass fraction": f"{demand_composition[crude] * 100:.1f}%",
                    "Required volume per batch (m³)": f"{volume:,.0f}",
                    "Assay SG": f"{st.session_state.crudes[crude]['sg']:.4f}",
                    "Stokes dwell (h)": f"{required_settling_hours(st.session_state.crudes[crude], settling_depth, droplet_um, water_density, settling_rounding):,.0f}",
                }
                for crude, volume in batch_volumes.items()
            ])
            st.dataframe(vdf, hide_index=True, use_container_width=True)
            if blend_preview["cii"] >= 0.90:
                st.error("The selected recipe is above the configured CII instability threshold. The scheduler will block the blend unless the block control is turned off.")
            elif blend_preview["cii"] >= 0.70:
                st.warning("The selected recipe is in the application's borderline CII screening band.")
            if energy_preview > energy_ceiling:
                st.error("Forecast mixing energy exceeds the configured ceiling. The scheduler will block the blend unless the block control is turned off.")
        except Exception as exc:
            st.error(f"Could not calculate refinery blend: {exc}")
    st.caption("Mass fractions are converted to volume requirements using crude SG. Blend viscosity is an approximate log-blending estimate. CII bands are screening criteria, not a guaranteed precipitation prediction.")

# --- ARRIVALS TAB: all tanks are interchangeable; cargo may be split across tanks.
with tab_arrivals:
    st.subheader("Tanker arrival nominations")
    st.write("Enter cargoes by crude, volume and ETA day relative to the start of the simulation. The allocator uses any available empty tanks and can split an oversized cargo across multiple tanks.")

    if st.button("Generate demand-based arrival template", key="generate_arrivals"):
        if recipe_valid:
            try:
                rows = generate_arrival_plan(st.session_state.demand, st.session_state.crudes, planning_horizon, float(working_cap))
                st.session_state.arrivals_df = pd.DataFrame(rows)
                st.session_state.arrival_plan_version += 1
                st.success(f"Generated {len(rows)} starter cargo nominations from refinery demand. Review and adjust ETAs before running the schedule.")
            except Exception as exc:
                st.error(f"Could not generate arrival plan: {exc}")
        else:
            st.error("Correct the refinery recipe to 100% first.")

    editor_key = f"arrivals_editor_{st.session_state.arrival_plan_version}"
    initial_arrivals_df = st.session_state.arrivals_df.copy()
    if "cargo_id" not in initial_arrivals_df.columns:
        initial_arrivals_df["cargo_id"] = [f"CARGO-{i+1:03d}" for i in range(len(initial_arrivals_df))]
    arrivals_df = st.data_editor(
        initial_arrivals_df,
        num_rows="dynamic",
        key=editor_key,
        column_config={
            "cargo_id": st.column_config.TextColumn("Cargo ID", disabled=True),
            "crude": st.column_config.SelectboxColumn("Crude", options=crude_names, required=True),
            "volume_m3": st.column_config.NumberColumn("Cargo volume (m³)", min_value=1.0, max_value=5_000_000.0, step=1000.0, format="%.0f"),
            "eta_day": st.column_config.NumberColumn("ETA day", min_value=0.0, max_value=float(planning_horizon), step=0.5, format="%.2f"),
        },
        use_container_width=True,
        hide_index=True,
    )
    st.session_state.arrivals_df = arrivals_df.copy()
    st.caption("The generated arrival template covers the refinery's calculated crude-volume requirement over the selected horizon. It is not a vessel scheduling optimisation and does not guarantee that the tank farm has sufficient early ready inventory.")

    if not arrivals_df.empty and {"crude", "volume_m3", "eta_day"}.issubset(arrivals_df.columns):
        valid_arrivals = arrivals_df.dropna(subset=["crude", "volume_m3", "eta_day"])
        supply = valid_arrivals.groupby("crude")["volume_m3"].sum().reset_index(name="Nominated volume (m³)")
        st.markdown("**Nominated crude supply**")
        st.dataframe(supply, hide_index=True, use_container_width=True)
        if recipe_valid:
            required_per_batch = target_batch_volumes(float(working_cap), st.session_state.demand["composition"], st.session_state.crudes)
            required_over_horizon = {c: v * (float(refinery_rate) * float(planning_horizon) / float(working_cap)) for c, v in required_per_batch.items()}
            nominated_over_horizon = valid_arrivals[(valid_arrivals["eta_day"] >= 0) & (valid_arrivals["eta_day"] <= float(planning_horizon))].groupby("crude")["volume_m3"].sum().to_dict()
            comparison_rows = []
            for crude_name, required_volume in required_over_horizon.items():
                nominated_volume = float(nominated_over_horizon.get(crude_name, 0.0))
                comparison_rows.append({
                    "Crude": crude_name,
                    "Required over horizon (m³)": required_volume,
                    "Nominated by ETA within horizon (m³)": nominated_volume,
                    "Surplus / (deficit) (m³)": nominated_volume - required_volume,
                    "Coverage (%)": 100.0 * nominated_volume / required_volume if required_volume > 0 else 0.0,
                })
            comparison_df = pd.DataFrame(comparison_rows)
            st.markdown("**Nominated supply versus refinery requirement**")
            st.dataframe(comparison_df, hide_index=True, use_container_width=True)
            comparison_chart = go.Figure()
            comparison_chart.add_trace(go.Bar(name="Required", x=comparison_df["Crude"], y=comparison_df["Required over horizon (m³)"]))
            comparison_chart.add_trace(go.Bar(name="Nominated", x=comparison_df["Crude"], y=comparison_df["Nominated by ETA within horizon (m³)"]))
            comparison_chart.update_layout(barmode="group", yaxis_title="Volume (m³)", height=350, margin=dict(l=10, r=10, t=25, b=25))
            st.plotly_chart(comparison_chart, use_container_width=True)
    else:
        st.info("No cargoes have been nominated yet.")

# -----------------------------------------------------------------------------
# RUN SCHEDULER ON CURRENT INPUTS
# -----------------------------------------------------------------------------
simulation_result = None
simulation_error = None
try:
    if not recipe_valid:
        raise ValueError("Refinery recipe must total 100%.")
    cleaned_arrivals = []
    if not arrivals_df.empty:
        for row_idx, row in arrivals_df.iterrows():
            if pd.isna(row.get("crude")) or pd.isna(row.get("volume_m3")) or pd.isna(row.get("eta_day")):
                continue
            cargo_id_value = row.get("cargo_id")
            cargo_id = f"CARGO-{row_idx + 1:03d}" if pd.isna(cargo_id_value) or not str(cargo_id_value).strip() else str(cargo_id_value)
            cleaned_arrivals.append({
                "id": cargo_id,
                "crude": str(row["crude"]),
                "volume_m3": float(row["volume_m3"]),
                "eta_day": float(row["eta_day"]),
            })
    simulation_result = simulate(
        cleaned_arrivals,
        st.session_state.demand,
        st.session_state.crudes,
        config,
        horizon_days=float(planning_horizon),
        step_hours=float(step_hours),
    )
except Exception as exc:
    simulation_error = str(exc)

# --- SCHEDULE TAB
with tab_schedule:
    st.subheader("Dynamic tank schedule")
    if simulation_error:
        st.error(f"Scheduler could not run: {simulation_error}")
    elif simulation_result:
        metrics = simulation_result["metrics"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Refinery service level", f"{metrics['service_level_pct']:.1f}%")
        k2.metric("Feed shortfall", f"{metrics['shortfall_m3']:,.0f} m³")
        k3.metric("Batches mixed", f"{metrics['batches_charged_and_mixed']}", f"{metrics['batches_started']} started")
        k4.metric("Alerts", f"{len(simulation_result['alerts'])}")
        st.plotly_chart(gantt_figure(simulation_result["events"], 9), use_container_width=True)

        st.markdown("**Alert register**")
        if simulation_result["alerts"]:
            alert_df = pd.DataFrame(simulation_result["alerts"])
            alert_df["time"] = alert_df["day"].map(lambda d: f"Day {d:.2f}")
            st.dataframe(alert_df[["time", "severity", "category", "message"]], hide_index=True, use_container_width=True)
        else:
            st.success("No alerts were raised for this simulation run.")

        st.markdown("**Blend batch register**")
        if simulation_result["batches"]:
            batch_df = pd.DataFrame(simulation_result["batches"])
            batch_view = batch_df[["batch_id", "start_h", "tank", "volume_m3", "api", "cii", "cii_status", "mixing_energy_j_kg", "charge_complete_h", "mix_complete_h", "discharge_complete_h"]].copy()
            batch_view["start_day"] = batch_view["start_h"] / 24.0
            st.dataframe(batch_view, hide_index=True, use_container_width=True)
            st.download_button(
                "Download batch register (CSV)",
                data=batch_df.to_csv(index=False).encode("utf-8"),
                file_name="tank_farm_batches.csv",
                mime="text/csv",
            )
        else:
            st.info("No blend batch was started. Check ready inventory, CII / energy blocks, tank availability and arrival ETAs.")

        event_df = pd.DataFrame(simulation_result["events"])
        if not event_df.empty:
            st.download_button(
                "Download tank-state history (CSV)",
                data=event_df.to_csv(index=False).encode("utf-8"),
                file_name="tank_farm_state_history.csv",
                mime="text/csv",
            )
    else:
        st.info("Set a valid refinery recipe and arrival plan to run the scheduler.")

# --- BLEND ANALYSIS TAB
with tab_blend:
    st.subheader("Blend quality and energy analysis")
    if simulation_result:
        preview = simulation_result["planned_blend_properties"]
        energy = simulation_result["planned_mixing_energy_j_kg"]
        cii_label, cii_icon = cii_status(preview["cii"])
        a, b, c, d = st.columns(4)
        a.metric("Predicted blend API", f"{preview['api']:.2f}")
        b.metric("Predicted blend CII", f"{preview['cii']:.3f}", f"{cii_icon} {cii_label}")
        c.metric("Specific mixing energy", f"{energy:.1f} J/kg")
        d.metric("Energy margin", f"{energy_ceiling - energy:.1f} J/kg", "Positive = below ceiling")

        volume_df = pd.DataFrame([
            {"Crude": crude, "Required batch volume (m³)": volume, "Target mass fraction (%)": st.session_state.demand["composition"][crude] * 100.0}
            for crude, volume in simulation_result["planned_batch_volumes"].items()
        ])
        fig = go.Figure(go.Bar(x=volume_df["Crude"], y=volume_df["Required batch volume (m³)"], text=volume_df["Required batch volume (m³)"].map(lambda x: f"{x:,.0f}"), textposition="auto"))
        fig.update_layout(title="Component volumes required for one blend batch", yaxis_title="Volume (m³)", height=360, margin=dict(l=10, r=10, t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(volume_df, hide_index=True, use_container_width=True)

        if preview["cii"] >= 0.90:
            st.error("Compatibility screen: blend is above the configured instability threshold.")
        elif preview["cii"] >= 0.70:
            st.warning("Compatibility screen: blend is in the borderline CII band.")
        if energy > energy_ceiling:
            st.error("Mixing energy screen: predicted specific energy exceeds the configured ceiling.")

        st.caption("The blend-property estimate uses assay SG and mass-weighted SARA. Viscosity uses a log-blending approximation. Actual compatibility and mixing performance require laboratory testing and equipment-specific validation.")
    else:
        st.info("A blend analysis will appear after a valid scheduler run.")

# --- 3D TANK VIEW TAB
with tab_3d:
    st.subheader("Tank farm — 3D operating snapshot")
    if simulation_result:
        days = float(planning_horizon)
        selected_day = st.slider("Snapshot day", min_value=0.0, max_value=days, value=days, step=1.0)
        target_h = selected_day * 24.0
        event_times = [e["t"] for e in simulation_result["events"] if e["t"] <= target_h + 1e-9]
        selected_time = max(event_times) if event_times else 0.0
        selected_events = [e for e in simulation_result["events"] if abs(e["t"] - selected_time) < 1e-9]
        selected_events = sorted(selected_events, key=lambda e: e["tank"])
        st.plotly_chart(tank_3d_figure(selected_events, float(working_cap), water_bottom_pct=float(water_bottom_pct)), use_container_width=True)
        st.caption(f"Snapshot at Day {selected_time / 24.0:.2f}. Water-bottom band is a configurable visual assumption ({water_bottom_pct:.1f}% here), not measured BS&W. Dark sediment band indicates CII risk only; it does not predict sediment volume.")
        st.dataframe(pd.DataFrame([
            {"Tank": f"Tank {e['tank']}", "Role": e["status"].title(), "Crude / material": "Blend" if e.get("composition") else (e.get("crude") or "—"), "Volume (m³)": e["volume"], "CII": e.get("cii")}
            for e in selected_events
        ]), hide_index=True, use_container_width=True)
    else:
        st.info("Run a valid simulation to inspect the tank farm in 3D.")

# --- CALCULATED CASE STUDIES
with tab_cases:
    st.subheader("Operational case studies — calculated from the active assay and schedule")
    if simulation_result:
        preview = simulation_result["planned_blend_properties"]
        metrics = simulation_result["metrics"]
        st.markdown("**1. Blend compatibility and asphaltene risk**")
        st.write(
            f"For the current refinery recipe, the calculated blend is {preview['api']:.2f} API with "
            f"CII {preview['cii']:.3f}. The application classifies this as {cii_status(preview['cii'])[0].lower()} "
            "under its configured screening bands. An unstable result is flagged / blocked according "
            "to the control selected in the sidebar. This is a compatibility screen, not a prediction "
            "of precipitation kinetics or deposit mass."
        )
        st.markdown("**2. Refinery starvation caused by scheduling and readiness**")
        first_gap = "No feed shortfall occurred." if metrics["first_shortfall_h"] is None else f"First shortfall occurred at Day {metrics['first_shortfall_h'] / 24.0:.2f}."
        st.write(
            f"The simulated refinery demand was {metrics['demand_m3']:,.0f} m³ and the calculated "
            f"unmet feed was {metrics['shortfall_m3']:,.0f} m³ (service level {metrics['service_level_pct']:.2f}%). "
            f"{first_gap} Review the Gantt chart for receiving / settling congestion and gaps in ready crude inventory."
        )
        st.markdown("**3. Over-mixing — 500 kW for 8 hours**")
        overmix_energy = mixing_energy_j_kg(500.0, 8.0, preview["mass_kg"])
        st.write(
            f"Using the active blend's calculated batch mass ({preview['mass_kg']:,.0f} kg), a 500 kW mixer "
            f"operating for 8 hours would introduce {overmix_energy:.1f} J/kg. The configured ceiling is "
            f"{energy_ceiling:.1f} J/kg, so this reference case is "
            f"{'above' if overmix_energy > energy_ceiling else 'below'} the ceiling. The energy balance is "
            "P × time divided by batch mass; local shear and droplet-size response are not resolved."
        )
        st.markdown("**4. Settling-time violation — premature use of unsettled crude**")
        settling_rows = []
        for crude_name, crude in st.session_state.crudes.items():
            required_h = required_settling_hours(crude, settling_depth, droplet_um, water_density, settling_rounding)
            early_h = min(24.0, required_h)
            remaining_h = max(0.0, required_h - early_h)
            settling_rows.append({
                "Crude": crude_name,
                "Required dwell (h)": required_h,
                "Illustrative early draw at (h)": early_h,
                "Dwell still outstanding (h)": remaining_h,
                "Basis": "Validated override" if crude.get("settle_override_h") else "Stokes estimate",
            })
        st.dataframe(pd.DataFrame(settling_rows), hide_index=True, use_container_width=True)
        st.write("The scheduler only draws from tanks in the READY state. It does not bypass the dwell timer to meet refinery demand; any resulting shortage is recorded as a refinery shortfall instead.")
    else:
        st.info("Case-study calculations will appear after a valid simulation.")

# --- USER MANUAL TAB
with tab_manual:
    st.subheader("User manual")
    st.write("Download a Word guide describing the model basis, dynamic tank states, assay inputs, settling calculation, CII screen and mixing-energy check.")
    if DOCX_AVAILABLE:
        settings_summary = {
            "Tank working capacity": f"{working_cap:,.0f} m³ per tank",
            "Receiving rate": f"{fill_rate:,.0f} m³/h per active tank",
            "Blend draw rate": f"{blend_rate:,.0f} m³/h aggregate",
            "Discharge rate": f"{discharge_rate:,.0f} m³/h per active tank",
            "Settling depth / droplet diameter": f"{settling_depth:g} m / {droplet_um:g} µm",
            "Mixer power / duration": f"{mixer_power:g} kW / {mixer_duration:g} h",
            "Mixing energy ceiling": f"{energy_ceiling:g} J/kg",
            "Refinery demand": f"{refinery_rate:,.0f} m³/day",
        }
        manual_buffer = make_manual(st.session_state.crudes, settings_summary)
        st.download_button(
            "Download user manual (.docx)",
            data=manual_buffer.getvalue(),
            file_name="Nine_Tank_Farm_Scheduler_User_Manual.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
    else:
        st.warning("Install python-docx to enable the Word manual download.")
    st.markdown("**Important model limitations**")
    st.write(
        "This is a deterministic, step-based planning aid. It is not a global MILP optimiser, a "
        "real-time control system, an overfill protection system or a substitute for a validated "
        "tank-farm operating procedure. CII, Stokes settling and mixing-energy calculations rely "
        "on simplified assumptions and the quality of the supplied assay / operating data."
    )
