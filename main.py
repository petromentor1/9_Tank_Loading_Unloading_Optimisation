That `SyntaxError` happened because stray plain text from the earlier console output (`9x100k bbl simulation solved successfully. Total 7-day draw (kbbl): 385.0`) ended up pasted around line 303 of `/mount/src/9_tank_loading_unloading_optimisation/main.py` outside a comment or string.

Delete any non-Python log/print lines around line 303 (and anywhere else in `main.py`), or replace `main.py` with the clean version below:

```python
import io
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.optimize import milp, LinearConstraint, Bounds

st.set_page_config(
    page_title="Refinery 9-Tank (100k bbl Each) OM&S Simulator",
    page_icon="🛢️",
    layout="wide",
)

# ==============================================================================
# 1. STANDARD REFINERY EQUIPMENT, ASSAYS & 9 x 100,000 BBL TANK FARM
# ==============================================================================
DEFAULT_ASSAYS = {
    "Basrah_Heavy": {
        "api": 24.7, "sulfur": 3.50, "tan": 0.45, "cetane": 44.0, "dist_yield": 0.56,
        "visc_50c": 115.0, "temp_f": 118.0, "s_bn": 92.0, "i_n": 38.0,
        "sat": 0.34, "aro": 0.36, "res": 0.18, "asp": 0.12, "cost": 71.50,
    },
    "Basrah_Medium": {
        "api": 29.8, "sulfur": 2.95, "tan": 0.30, "cetane": 48.5, "dist_yield": 0.61,
        "visc_50c": 28.0, "temp_f": 106.0, "s_bn": 85.0, "i_n": 32.0,
        "sat": 0.40, "aro": 0.35, "res": 0.16, "asp": 0.09, "cost": 74.20,
    },
    "Kirkuk": {
        "api": 33.8, "sulfur": 2.15, "tan": 0.18, "cetane": 51.0, "dist_yield": 0.63,
        "visc_50c": 11.0, "temp_f": 96.0, "s_bn": 78.0, "i_n": 26.0,
        "sat": 0.46, "aro": 0.34, "res": 0.14, "asp": 0.06, "cost": 76.10,
    },
    "Urals": {
        "api": 31.2, "sulfur": 1.45, "tan": 0.15, "cetane": 50.5, "dist_yield": 0.62,
        "visc_50c": 18.0, "temp_f": 98.0, "s_bn": 76.0, "i_n": 24.0,
        "sat": 0.45, "aro": 0.35, "res": 0.14, "asp": 0.06, "cost": 73.80,
    },
    "Azeri_Light": {
        "api": 34.8, "sulfur": 0.16, "tan": 0.08, "cetane": 55.5, "dist_yield": 0.66,
        "visc_50c": 6.5, "temp_f": 88.0, "s_bn": 64.0, "i_n": 16.0,
        "sat": 0.54, "aro": 0.32, "res": 0.10, "asp": 0.04, "cost": 80.50,
    },
}

TANKS_9_100K = [
    {"id": "TK-101", "equip": "EFRT + Side Mixer + Steam Coil + ATG", "crude": "Basrah_Heavy",  "vol_bbl": 72_000, "settled_hr": 24.0, "water_bbl": 420.0, "temp_f": 118.0},
    {"id": "TK-102", "equip": "EFRT + Side Mixer + Steam Coil + ATG", "crude": "Basrah_Heavy",  "vol_bbl": 28_000, "settled_hr": 24.0, "water_bbl": 180.0, "temp_f": 115.0},
    {"id": "TK-103", "equip": "EFRT + Jet Mixer + Steam Coil + ATG",  "crude": "Basrah_Medium", "vol_bbl": 76_000, "settled_hr": 24.0, "water_bbl": 310.0, "temp_f": 106.0},
    {"id": "TK-104", "equip": "EFRT + Jet Mixer + Steam Coil + ATG",  "crude": "Basrah_Medium", "vol_bbl": 34_000, "settled_hr": 6.0,  "water_bbl": 540.0, "temp_f": 105.0},
    {"id": "TK-105", "equip": "EFRT + Side Mixer + ATG",              "crude": "Kirkuk",        "vol_bbl": 70_000, "settled_hr": 24.0, "water_bbl": 160.0, "temp_f": 96.0},
    {"id": "TK-106", "equip": "EFRT + Side Mixer + ATG",              "crude": "Kirkuk",        "vol_bbl": 26_000, "settled_hr": 24.0, "water_bbl": 110.0, "temp_f": 95.0},
    {"id": "TK-107", "equip": "EFRT + Side Mixer + ATG",              "crude": "Urals",         "vol_bbl": 62_000, "settled_hr": 24.0, "water_bbl": 150.0, "temp_f": 98.0},
    {"id": "TK-108", "equip": "IFRT + Recirculation Mixer + ATG",     "crude": "Azeri_Light",   "vol_bbl": 58_000, "settled_hr": 24.0, "water_bbl": 80.0,  "temp_f": 88.0},
    {"id": "TK-109", "equip": "EFRT + Mixer + Steam Coil + ATG",      "crude": "Basrah_Heavy",  "vol_bbl": 42_000, "settled_hr": 24.0, "water_bbl": 240.0, "temp_f": 116.0},
]

VESSELS_9TANK = [
    {"id": "MT_Parcel_1", "crude": "Basrah_Heavy",  "parcel_bbl": 110_000, "arr_p": 1, "lay_p": 3, "dwt": 115_000, "dist_nm": 310.0, "fuel_t": 28.0, "cf": 3.114},
    {"id": "MT_Parcel_2", "crude": "Kirkuk",        "parcel_bbl": 105_000, "arr_p": 5, "lay_p": 3, "dwt": 110_000, "dist_nm": 285.0, "fuel_t": 25.0, "cf": 3.114},
    {"id": "MT_Parcel_3", "crude": "Basrah_Medium", "parcel_bbl": 95_000,  "arr_p": 9, "lay_p": 3, "dwt": 105_000, "dist_nm": 295.0, "fuel_t": 26.0, "cf": 3.114},
]

# ==============================================================================
# 2. PHYSICS KERNEL & ASSAY UPLOAD
# ==============================================================================
def api_to_sg(api: float) -> float:
    return 141.5 / (api + 131.5)

def vcf_60f(temp_f: float, alpha_60: float = 0.00048) -> float:
    dt = temp_f - 60.0
    return float(np.exp(-alpha_60 * dt - 0.5 * (alpha_60 ** 2) * (dt ** 2)))

def refutas_vbi(cst: float) -> float:
    return float(14.534 * np.log(np.log(max(cst, 0.5) + 0.8)) + 10.975)

def cst_from_vbi(vbi: float) -> float:
    inner = float(np.clip(np.exp((vbi - 10.975) / 14.534), 0.0, 18.0))
    return float(np.exp(inner) - 0.8)

def stokes_settling_m_hr(rho_oil: float, visc_cp: float, droplet_um: float = 140.0) -> float:
    d_m = droplet_um * 1e-6
    mu_pa_s = max(visc_cp, 0.2) * 1e-3
    delta_rho = max(1025.0 - rho_oil, 1.0)
    return float((9.81 * delta_rho * (d_m ** 2)) / (18.0 * mu_pa_s) * 3600.0)

def sara_cii_from_row(a: dict) -> float:
    denom = max(a["aro"] + a["res"], 1e-6)
    return float((a["sat"] + a["asp"]) / denom)

def vessel_aer_cii(fuel_t: float, cf: float, dwt: float, dist_nm: float) -> float:
    return float((fuel_t * 1e6 * cf) / max(dwt * dist_nm, 1e-6))

def parse_uploaded_assays(uploaded_file) -> tuple[dict, list[str]]:
    assays = {k: dict(v) for k, v in DEFAULT_ASSAYS.items()}
    msgs = []
    if uploaded_file is None:
        return assays, msgs
    try:
        raw = uploaded_file.getvalue()
        if uploaded_file.name.lower().endswith(".json"):
            data = json.loads(raw.decode("utf-8"))
            df = pd.DataFrame.from_dict(data, orient="index") if isinstance(data, dict) else pd.DataFrame(data)
            if "crude" in df.columns and df.index.name != "crude":
                df = df.set_index("crude")
        else:
            df = pd.read_csv(io.BytesIO(raw))
            df = df.set_index("crude") if "crude" in df.columns else df.set_index(df.columns[0])
        for cname_raw, row in df.iterrows():
            cname = str(cname_raw).strip().replace(" ", "_")
            base = dict(assays.get(cname, DEFAULT_ASSAYS["Basrah_Medium"]))
            for col in ["api", "sulfur", "tan", "cetane", "dist_yield", "visc_50c", "temp_f", "s_bn", "i_n", "sat", "aro", "res", "asp", "cost"]:
                if col in df.columns and pd.notna(row[col]):
                    base[col] = float(row[col])
            assays[cname] = base
            msgs.append(f"Loaded assay: {cname}")
    except Exception as e:
        msgs.append(f"Assay upload notice: {e}")
    return assays, msgs

def template_csv_bytes() -> bytes:
    df = pd.DataFrame.from_dict(DEFAULT_ASSAYS, orient="index")
    df.index.name = "crude"
    return df.to_csv().encode("utf-8")

# ==============================================================================
# 3. 9-TANK (100K BBL EACH) MILP + GUARANTEED SUBOPTIMAL FALLBACK
# ==============================================================================
def fallback_9tank_schedule(assays, tanks, vessels, cdu_bpd, nom_bbl, max_unload_12h, T=14):
    K, V = len(tanks), len(vessels)
    cdu_req = cdu_bpd * 0.5
    tank_min = nom_bbl * 0.10
    tank_max = nom_bbl * 0.90

    inv = np.zeros((K, T))
    f_out = np.zeros((K, T))
    u_in = np.zeros((V, K, T))
    shortfall = np.zeros(T)
    s_slack = np.zeros(T)
    cet_slack = np.zeros(T)
    cii_slack = np.zeros(T)

    cur_vol = np.array([float(tk["vol_bbl"]) for tk in tanks])
    lock_rem = np.array([max(0.0, 18.0 - float(tk["settled_hr"])) for tk in tanks])
    parcel_rem = np.array([float(vv["parcel_bbl"]) for vv in vessels])

    for t in range(T):
        for v in range(V):
            if t >= vessels[v]["arr_p"] and parcel_rem[v] > 1.0:
                compat = [k for k in range(K) if tanks[k]["crude"] == vessels[v]["crude"]]
                compat.sort(key=lambda k: (tank_max - cur_vol[k]), reverse=True)
                rem_cap = min(max_unload_12h, parcel_rem[v])
                for k in compat:
                    ull = max(0.0, tank_max - cur_vol[k])
                    amt = min(rem_cap, ull)
                    if amt > 1.0:
                        u_in[v, k, t] = amt
                        cur_vol[k] += amt
                        parcel_rem[v] -= amt
                        rem_cap -= amt
                        lock_rem[k] = 24.0
                    if rem_cap <= 1.0:
                        break
                break

        avail = [(k, max(0.0, cur_vol[k] - tank_min)) for k in range(K) if lock_rem[k] <= 0.0 and u_in[:, k, t].sum() <= 1.0]
        avail.sort(key=lambda p: p[1], reverse=True)
        need = cdu_req
        for k, av in avail:
            take = min(need, av, cdu_req * 0.65)
            if take > 1.0:
                f_out[k, t] = take
                cur_vol[k] -= take
                need -= take
            if need <= 1.0:
                break
        shortfall[t] = max(0.0, need)
        inv[:, t] = cur_vol
        lock_rem = np.maximum(0.0, lock_rem - 12.0)

    return {
        "mode": "Fallback Schedule (Constraint-Stressed)",
        "f_out": f_out, "u_in": u_in, "inv": inv, "shortfall": shortfall,
        "s_slack": s_slack, "cet_slack": cet_slack, "cii_slack": cii_slack,
    }

def solve_9tank_schedule(assays, tanks, vessels, cdu_bpd, nom_bbl, max_unload_12h,
                         s_max, tan_max, cet_min, dist_min, cii_max, demurrage_12h, switch_cost, T=14):
    t0 = time.time()
    K, V = len(tanks), len(vessels)
    cdu_req = cdu_bpd * 0.5
    tank_min = nom_bbl * 0.10
    tank_max = nom_bbl * 0.90
    heel_band = nom_bbl * 0.22
    high_band = nom_bbl * 0.78

    idx, ptr = {}, 0
    def add_b(name, shape):
        nonlocal ptr
        sz = int(np.prod(shape))
        idx[name] = (ptr, ptr + sz, shape)
        ptr += sz

    for bname, bshape in [
        ("f_out", (K, T)), ("u_in", (V, K, T)), ("inv", (K, T)), ("shortfall", (T,)),
        ("y_draw", (K, T)), ("y_fill", (K, T)), ("y_berth", (V, T)), ("y_wait", (V, T)),
        ("sw", (K, T)), ("heel_dev", (K, T)), ("high_dev", (K, T)),
        ("s_slack", (T,)), ("cet_slack", (T,)), ("cii_slack", (T,)),
    ]:
        add_b(bname, bshape)

    n = ptr
    c = np.zeros(n)
    lb = np.zeros(n)
    ub = np.full(n, np.inf)
    integ = np.zeros(n)

    def gi(name, *coords):
        s, _, sh = idx[name]
        return s + int(np.ravel_multi_index(coords, sh))

    for b in ["y_draw", "y_fill", "y_berth", "y_wait", "sw"]:
        s, e, _ = idx[b]
        ub[s:e] = 1.0
        integ[s:e] = 1.0

    for k in range(K):
        for t in range(T):
            lb[gi("inv", k, t)] = tank_min
            ub[gi("inv", k, t)] = tank_max
            ub[gi("f_out", k, t)] = cdu_req * 0.65
            ub[gi("heel_dev", k, t)] = nom_bbl * 0.25
            ub[gi("high_dev", k, t)] = nom_bbl * 0.25
            for v in range(V):
                ub[gi("u_in", v, k, t)] = max_unload_12h

    for t in range(T):
        ub[gi("shortfall", t)] = cdu_req * 0.60
        ub[gi("s_slack", t)] = 8.0 * cdu_req
        ub[gi("cet_slack", t)] = 30.0 * cdu_req
        ub[gi("cii_slack", t)] = 3.0 * cdu_req

    for k in range(K):
        cr = assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])
        margin = cr["dist_yield"] * 18.5 + (1.0 - cr["dist_yield"] - 0.12) * 4.2 - 0.12 * 2.5
        for t in range(T):
            c[gi("f_out", k, t)] = -margin
            c[gi("inv", k, t)] = 0.015
            c[gi("heel_dev", k, t)] = 0.14
            c[gi("high_dev", k, t)] = 0.12
            c[gi("sw", k, t)] = switch_cost

    for t in range(T):
        c[gi("shortfall", t)] = 18.0
        c[gi("s_slack", t)] = 9.0
        c[gi("cet_slack", t)] = 5.0
        c[gi("cii_slack", t)] = 6.0

    for v in range(V):
        arr_p, lay_p = vessels[v]["arr_p"], vessels[v]["lay_p"]
        for t in range(T):
            if t >= arr_p + lay_p:
                c[gi("y_wait", v, t)] = demurrage_12h

    rows, r_l, r_u = [], [], []
    def add_c(ents, l, u):
        r = np.zeros(n)
        for col, coef in ents:
            r[col] += coef
        rows.append(r)
        r_l.append(l)
        r_u.append(u)

    for k in range(K):
        init_v = float(tanks[k]["vol_bbl"])
        lock_p = int(np.ceil(max(0.0, 18.0 - float(tanks[k]["settled_hr"])) / 12.0))
        for t in range(T):
            mb = [(gi("inv", k, t), 1.0), (gi("f_out", k, t), 1.0)] + [(gi("u_in", v, k, t), -1.0) for v in range(V)]
            if t == 0:
                add_c(mb, init_v, init_v)
            else:
                mb.append((gi("inv", k, t - 1), -1.0))
                add_c(mb, 0.0, 0.0)

            add_c([(gi("heel_dev", k, t), 1.0), (gi("inv", k, t), 1.0)], heel_band, np.inf)
            add_c([(gi("high_dev", k, t), 1.0), (gi("inv", k, t), -1.0)], -high_band, np.inf)
            add_c([(gi("y_draw", k, t), 1.0), (gi("y_fill", k, t), 1.0)], -np.inf, 1.0)
            add_c([(gi("f_out", k, t), 1.0), (gi("y_draw", k, t), -cdu_req * 0.65)], -np.inf, 0.0)
            add_c([(gi("y_fill", k, t), -max_unload_12h)] + [(gi("u_in", v, k, t), 1.0) for v in range(V)], -np.inf, 0.0)

            if t < lock_p:
                add_c([(gi("y_draw", k, t), 1.0)], 0.0, 0.0)
            if t >= 1:
                add_c([(gi("y_draw", k, t), 1.0), (gi("y_fill", k, t - 1), 1.0)], -np.inf, 1.0)
                add_c([(gi("sw", k, t), 1.0), (gi("y_draw", k, t), -1.0), (gi("y_draw", k, t - 1), 1.0)], 0.0, np.inf)
            if t >= 2:
                add_c([(gi("y_draw", k, t), 1.0), (gi("y_fill", k, t - 2), 1.0)], -np.inf, 1.0)

    for v in range(V):
        ves = vessels[v]
        tot_e = []
        for k in range(K):
            for t in range(T):
                if t >= ves["arr_p"] and tanks[k]["crude"] == ves["crude"]:
                    tot_e.append((gi("u_in", v, k, t), 1.0))
                else:
                    ub[gi("u_in", v, k, t)] = 0.0
        add_c(tot_e, 0.0, ves["parcel_bbl"])

        for t in range(T):
            if t < ves["arr_p"]:
                ub[gi("y_berth", v, t)] = 0.0
                ub[gi("y_wait", v, t)] = 0.0
            else:
                add_c([(gi("y_berth", v, t), -max_unload_12h)] + [(gi("u_in", v, k, t), 1.0) for k in range(K)], -np.inf, 0.0)
                add_c([(gi("y_wait", v, t), 1.0), (gi("y_berth", v, t), -1.0)], 0.0, np.inf)
                if t + 1 < T:
                    add_c([(gi("y_wait", v, t), 1.0), (gi("y_wait", v, t + 1), -1.0)], 0.0, np.inf)

    for t in range(T):
        add_c([(gi("y_berth", v, t), 1.0) for v in range(V)], -np.inf, 1.0)
        add_c([(gi("f_out", k, t), 1.0) for k in range(K)] + [(gi("shortfall", t), 1.0)], cdu_req, cdu_req)
        add_c([(gi("y_draw", k, t), 1.0) for k in range(K)], 1.0, 5.0)

        s_e = [(gi("f_out", k, t), assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["sulfur"] - s_max) for k in range(K)] + [(gi("s_slack", t), -1.0)]
        add_c(s_e, -np.inf, 0.0)

        c_e = [(gi("f_out", k, t), assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["cetane"] - cet_min) for k in range(K)] + [(gi("cet_slack", t), 1.0)]
        add_c(c_e, 0.0, np.inf)

        cii_e = []
        for k in range(K):
            a = assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])
            cii_e.append((gi("f_out", k, t), (a["sat"] + a["asp"]) - cii_max * (a["aro"] + a["res"])))
        cii_e.append((gi("cii_slack", t), -1.0))
        add_c(cii_e, -np.inf, 0.0)

    try:
        res = milp(c=c, integrality=integ, bounds=Bounds(lb, ub), constraints=LinearConstraint(np.array(rows), r_l, r_u))
        ms = (time.time() - t0) * 1000.0
        if res.success and res.x is not None:
            x = res.x
            def gv(name, *coords):
                s, _, sh = idx[name]
                return float(x[s + int(np.ravel_multi_index(coords, sh))])

            f_out = np.array([[gv("f_out", k, t) for t in range(T)] for k in range(K)])
            u_in = np.array([[[gv("u_in", v, k, t) for t in range(T)] for k in range(K)] for v in range(V)])
            inv = np.array([[gv("inv", k, t) for t in range(T)] for k in range(K)])
            shortfall = np.array([gv("shortfall", t) for t in range(T)])
            s_slack = np.array([gv("s_slack", t) for t in range(T)])
            cet_slack = np.array([gv("cet_slack", t) for t in range(T)])
            cii_slack = np.array([gv("cii_slack", t) for t in range(T)])
            has_slack = (shortfall.sum() + s_slack.sum() + cet_slack.sum() + cii_slack.sum()) > 10.0
            return {
                "mode": "MILP Suboptimal / Slack-Adjusted" if has_slack else "MILP Optimal",
                "solve_ms": ms, "f_out": f_out, "u_in": u_in, "inv": inv,
                "shortfall": shortfall, "s_slack": s_slack, "cet_slack": cet_slack, "cii_slack": cii_slack,
            }
    except Exception:
        pass

    fb = fallback_9tank_schedule(assays, tanks, vessels, cdu_bpd, nom_bbl, max_unload_12h, T=T)
    fb["solve_ms"] = (time.time() - t0) * 1000.0
    return fb

# ==============================================================================
# 4. SIDEBAR & MAIN APPLICATION
# ==============================================================================
st.title("🛢️ Refinery Tank Farm OM&S Simulator (9 × 100,000 bbl Tanks)")
st.caption("Standardized refinery tank farm hardware, nonlinear physics (API/VCF, Stokes settling, Refutas viscosity, SARA CII & Vessel CII), step-by-step sequence, and crude assay upload.")

with st.sidebar:
    st.header("1. Crude Assay Upload")
    uploaded_assay = st.file_uploader("Upload Crude Assay (CSV / JSON)", type=["csv", "json"])
    st.download_button("Download Assay CSV Template", data=template_csv_bytes(), file_name="crude_assays_template.csv", mime="text/csv")
    assays, assay_msgs = parse_uploaded_assays(uploaded_assay)
    for m in assay_msgs:
        st.caption(m)

    st.header("2. Tank Farm & CDU Inputs")
    nom_bbl = 100_000.0
    st.caption("Tank Farm: 9 tanks × 100,000 bbl nominal (10k heel / 90k safe fill)")
    cdu_bpd = st.number_input("CDU Feed Rate (bpd)", value=55_000, step=5_000)
    max_unload_12h = st.number_input("Jetty Unload Cap / 12h (bbl)", value=65_000, step=5_000)
    ambient_f = st.slider("Ambient Temperature (°F)", 25.0, 115.0, 68.0, 1.0)

    st.header("3. Blend Specifications")
    s_max = st.slider("Max Blend Sulfur (wt%)", 0.50, 4.00, 2.45, 0.05)
    cet_min = st.slider("Min Cetane Index", 42.0, 56.0, 49.0, 0.5)
    cii_max = st.slider("Max Blend SARA CII", 0.70, 1.40, 1.15, 0.05)

tanks = [dict(tk) for tk in TANKS_9_100K]
vessels = [dict(vv) for vv in VESSELS_9TANK]
T, K, V = 14, len(tanks), len(vessels)

out = solve_9tank_schedule(
    assays=assays, tanks=tanks, vessels=vessels, cdu_bpd=cdu_bpd, nom_bbl=nom_bbl,
    max_unload_12h=max_unload_12h, s_max=s_max, tan_max=0.35, cet_min=cet_min,
    dist_min=0.605, cii_max=cii_max, demurrage_12h=18_000, switch_cost=6_000, T=T,
)

seq_rows = []
shift_rows = []
step_idx = 1

for t in range(T):
    shift_lbl = f"D{t//2+1}-{'AM' if t%2==0 else 'PM'}"
    f_vec = out["f_out"][:, t]
    tot_f = float(f_vec.sum())
    sf = float(out["shortfall"][t])

    for v in range(V):
        u_vec = out["u_in"][v, :, t]
        if u_vec.sum() > 50.0:
            splits = [f"{tanks[k]['id']} (+{u_vec[k]/1000:.1f}k bbl)" for k in range(K) if u_vec[k] > 50.0]
            seq_rows.append({
                "Step": step_idx, "Shift": shift_lbl, "Operation": "Marine Unload",
                "Equipment": f"{vessels[v]['id']} -> Jetty Manifold",
                "Detail": f"Transfer {vessels[v]['crude']} to {', '.join(splits)}",
                "Volume_kbbl": round(float(u_vec.sum()) / 1000.0, 2),
            })
            step_idx += 1

    settling_tks = []
    for k in range(K):
        recent_fill = (t > 0 and out["u_in"][:, k, t - 1].sum() > 50.0) or (t > 1 and out["u_in"][:, k, t - 2].sum() > 50.0)
        if recent_fill and f_vec[k] <= 5.0:
            settling_tks.append(tanks[k]["id"])
    if settling_tks:
        seq_rows.append({
            "Step": step_idx, "Shift": shift_lbl, "Operation": "Settling & Dewatering Hold",
            "Equipment": ", ".join(settling_tks),
            "Detail": "Hold tank for Stokes water settling, sump drain-down, and lab check",
            "Volume_kbbl": 0.0,
        })
        step_idx += 1

    active_draws = [(k, f_vec[k]) for k in range(K) if f_vec[k] > 50.0]
    denom = max(tot_f, 1.0)
    sul_b = sum(f_vec[k] * assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["sulfur"] for k in range(K)) / denom
    cet_b = sum(f_vec[k] * assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["cetane"] for k in range(K)) / denom
    vbi_b = sum(f_vec[k] * refutas_vbi(assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["visc_50c"]) for k in range(K)) / denom
    visc_b = cst_from_vbi(vbi_b)

    sat_b = sum(f_vec[k] * assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["sat"] for k in range(K)) / denom
    aro_b = sum(f_vec[k] * assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["aro"] for k in range(K)) / denom
    res_b = sum(f_vec[k] * assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["res"] for k in range(K)) / denom
    asp_b = sum(f_vec[k] * assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["asp"] for k in range(K)) / denom
    cii_b = (sat_b + asp_b) / max(aro_b + res_b, 1e-6)

    blend_str = " + ".join([f"{tanks[k]['id']}({vol/1000:.1f}k)" for k, vol in active_draws])
    seq_rows.append({
        "Step": step_idx, "Shift": shift_lbl, "Operation": "CDU Header Blend",
        "Equipment": "Charge Pumps -> CDU Blending Header",
        "Detail": f"Feed {tot_f/1000:.1f}k bbl from {blend_str if blend_str else 'NONE'}",
        "Volume_kbbl": round(tot_f / 1000.0, 2),
    })
    step_idx += 1

    flagged = (sf > 0.5) or (sul_b > s_max + 0.02) or (cet_b < cet_min - 0.2) or (cii_b > cii_max + 0.02)
    shift_rows.append({
        "Shift": shift_lbl,
        "Feed_kbbl": round(tot_f / 1000.0, 2),
        "Shortfall_kbbl": round(sf / 1000.0, 2),
        "Sulfur%": round(sul_b, 2),
        "Cetane": round(cet_b, 1),
        "Visc_50C_cSt": round(visc_b, 1),
        "Blend_CII": round(cii_b, 3),
        "Suboptimal": "YES" if flagged else "NO",
    })

df_seq = pd.DataFrame(seq_rows)
df_shifts = pd.DataFrame(shift_rows)
df_inv = pd.DataFrame(
    np.round(out["inv"] / 1000.0, 1),
    index=[f"{tk['id']} ({tk['crude'][:6]})" for tk in tanks],
    columns=[f"D{t//2+1}-{'AM' if t%2==0 else 'PM'}" for t in range(T)],
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Solution Mode", out["mode"])
m2.metric("Total CDU Shortfall", f"{df_shifts['Shortfall_kbbl'].sum():.1f} kbbl")
m3.metric("Suboptimal Shifts", f"{(df_shifts['Suboptimal'] == 'YES').sum()} / {T}")
m4.metric("Vessel AER CII Range", f"{min(vessel_aer_cii(v['fuel_t'], v['cf'], v['dwt'], v['dist_nm']) for v in vessels):.2f}–{max(vessel_aer_cii(v['fuel_t'], v['cf'], v['dwt'], v['dist_nm']) for v in vessels):.2f}")

tab1, tab2, tab3, tab4 = st.tabs([
    "🧭 Operational Sequence",
    "🛢️ 9 Tanks (100k bbl) & Physics",
    "⚠️ Suboptimality Diagnostics",
    "🧪 Crude Assays & Equipment",
])

with tab1:
    st.subheader("Step-by-Step Operational Sequence")
    st.dataframe(df_seq, use_container_width=True, hide_index=True)
    st.subheader("Shift Blend & Throughput Summary")
    st.dataframe(df_shifts, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("End-of-Shift Inventory Across All 9 Tanks (100,000 bbl Nominal Each)")
    st.dataframe(df_inv, use_container_width=True)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for k in range(K):
        ax.plot(df_inv.columns, out["inv"][k] / 1000.0, marker=".", label=tanks[k]["id"])
    ax.axhline(10.0, color="red", linestyle="--", linewidth=1, label="Min Heel (10 kbbl)")
    ax.axhline(90.0, color="orange", linestyle="--", linewidth=1, label="Safe Fill (90 kbbl)")
    ax.set_ylabel("Volume (kbbl)")
    ax.set_title("9 × 100,000 bbl Tank Farm Inventory Profile")
    ax.legend(ncol=5, fontsize=8, loc="upper right")
    plt.xticks(rotation=30)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tab3:
    st.subheader("Suboptimality & Limit Deviation Breakdown")
    diag_list = []
    for r in shift_rows:
        issues = []
        if r["Shortfall_kbbl"] > 0.1:
            issues.append(f"Shortfall {r['Shortfall_kbbl']} kbbl")
        if r["Sulfur%"] > s_max + 0.02:
            issues.append(f"Sulfur {r['Sulfur%']}% > {s_max}%")
        if r["Cetane"] < cet_min - 0.2:
            issues.append(f"Cetane {r['Cetane']} < {cet_min}")
        if r["Blend_CII"] > cii_max + 0.02:
            issues.append(f"CII {r['Blend_CII']} > {cii_max}")
        diag_list.append({
            "Shift": r["Shift"],
            "Suboptimal": r["Suboptimal"],
            "Constraint / Deficit Details": "; ".join(issues) if issues else "All limits satisfied",
        })
    st.dataframe(pd.DataFrame(diag_list), use_container_width=True, hide_index=True)

with tab4:
    st.subheader("9-Tank Hardware Inventory & Stokes Settling Parameters")
    eq_rows = []
    for tk in tanks:
        cr = assays.get(tk["crude"], DEFAULT_ASSAYS["Basrah_Medium"])
        rho_o = api_to_sg(cr["api"]) * vcf_60f(tk["temp_f"]) * 999.016
        visc_t = cst_from_vbi(refutas_vbi(cr["visc_50c"]) + 0.025 * (122.0 - tk["temp_f"]))
        eq_rows.append({
            "Tank": tk["id"], "Nominal_kbbl": 100.0, "Equipment": tk["equip"],
            "Crude": tk["crude"], "Water_bbl": tk["water_bbl"], "Temp_F": tk["temp_f"],
            "Visc_cSt": round(visc_t, 1), "Stokes_m_hr": round(stokes_settling_m_hr(rho_o, visc_t), 3),
        })
    st.dataframe(pd.DataFrame(eq_rows), use_container_width=True, hide_index=True)
    st.subheader("Active Crude Assay Table")
    df_a = pd.DataFrame.from_dict(assays, orient="index")
    df_a["sara_cii"] = [round(sara_cii_from_row(v), 3) for v in assays.values()]
    st.dataframe(df_a, use_container_width=True)

```
