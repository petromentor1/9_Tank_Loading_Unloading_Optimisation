import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.optimize import milp, LinearConstraint, Bounds

# 1. MUST BE THE VERY FIRST STREAMLIT COMMAND
st.set_page_config(
    page_title="Refinery OM&S Physics + MILP Simulator",
    page_icon="🛢️",
    layout="wide",
)

# ==============================================================================
# 2. PHYSICS KERNEL (THERMAL, STOKES SETTLING, REFUTAS VISCOSITY, SARA CII, VESSEL CII)
# ==============================================================================
G_ACCEL = 9.81
RHO_BRINE = 1025.0  # kg/m^3

CRUDE_ASSAYS = {
    "Basrah_Heavy": {
        "api": 24.7, "sulfur": 3.50, "tan": 0.45, "cetane": 44.0, "dist_yield": 0.56,
        "visc_50c": 115.0, "temp_f": 118.0, "s_bn": 92.0, "i_n": 38.0,
        "sara": (0.34, 0.36, 0.18, 0.12), "cost": 71.50, "bsw_pct": 0.45,
    },
    "Basrah_Medium": {
        "api": 29.8, "sulfur": 2.95, "tan": 0.30, "cetane": 48.5, "dist_yield": 0.61,
        "visc_50c": 28.0, "temp_f": 106.0, "s_bn": 85.0, "i_n": 32.0,
        "sara": (0.40, 0.35, 0.16, 0.09), "cost": 74.20, "bsw_pct": 0.30,
    },
    "Kirkuk": {
        "api": 33.8, "sulfur": 2.15, "tan": 0.18, "cetane": 51.0, "dist_yield": 0.63,
        "visc_50c": 11.0, "temp_f": 96.0, "s_bn": 78.0, "i_n": 26.0,
        "sara": (0.46, 0.34, 0.14, 0.06), "cost": 76.10, "bsw_pct": 0.20,
    },
    "Urals": {
        "api": 31.2, "sulfur": 1.45, "tan": 0.15, "cetane": 50.5, "dist_yield": 0.62,
        "visc_50c": 18.0, "temp_f": 98.0, "s_bn": 76.0, "i_n": 24.0,
        "sara": (0.45, 0.35, 0.14, 0.06), "cost": 73.80, "bsw_pct": 0.25,
    },
    "Azeri_Light": {
        "api": 34.8, "sulfur": 0.16, "tan": 0.08, "cetane": 55.5, "dist_yield": 0.66,
        "visc_50c": 6.5, "temp_f": 88.0, "s_bn": 64.0, "i_n": 16.0,
        "sara": (0.54, 0.32, 0.10, 0.04), "cost": 80.50, "bsw_pct": 0.10,
    },
    "Arab_Heavy": {
        "api": 27.4, "sulfur": 4.05, "tan": 0.22, "cetane": 46.5, "dist_yield": 0.58,
        "visc_50c": 52.0, "temp_f": 112.0, "s_bn": 88.0, "i_n": 34.0,
        "sara": (0.37, 0.36, 0.17, 0.10), "cost": 72.80, "bsw_pct": 0.35,
    },
    "Forties_Blend": {
        "api": 40.3, "sulfur": 0.62, "tan": 0.14, "cetane": 53.0, "dist_yield": 0.64,
        "visc_50c": 4.2, "temp_f": 82.0, "s_bn": 68.0, "i_n": 18.0,
        "sara": (0.52, 0.33, 0.11, 0.04), "cost": 79.20, "bsw_pct": 0.12,
    },
}

REFINERY_PRESETS = {
    "SOCAR STAR (İzmir — 270k bpd)": {
        "cdu_bpd": 270_000,
        "cdu_min_bpd": 235_000,
        "tank_nom_bbl": 650_000,
        "max_unload_12h": 480_000,
        "api_range": (29.0, 32.5),
        "sulfur_max": 2.45,
        "tan_max": 0.35,
        "cetane_min": 49.0,
        "dist_min": 0.605,
        "cii_max": 1.15,
        "demurrage_12h": 27_500,
        "switch_cost": 18_000,
        "tanks": [
            ("TK-101", "Basrah_Heavy", 480_000, 0, 24.0, 3_500.0, 118.0),
            ("TK-102", "Basrah_Heavy", 160_000, 0, 24.0, 1_200.0, 115.0),
            ("TK-103", "Basrah_Medium", 510_000, 0, 24.0, 2_000.0, 106.0),
            ("TK-104", "Basrah_Medium", 190_000, 1, 8.0, 2_800.0, 105.0),
            ("TK-105", "Kirkuk", 450_000, 0, 24.0, 900.0, 96.0),
            ("TK-106", "Kirkuk", 140_000, 0, 24.0, 600.0, 95.0),
            ("TK-107", "Urals", 390_000, 0, 24.0, 1_000.0, 98.0),
            ("TK-108", "Azeri_Light", 340_000, 0, 24.0, 400.0, 88.0),
        ],
        "vessels": [
            ("MT_Aliaga_1", "Basrah_Heavy", 650_000, 1, 3, 160_000, 340.0, 38.0, 3.114),
            ("MT_Ege_2", "Kirkuk", 600_000, 5, 3, 155_000, 310.0, 34.0, 3.114),
            ("MT_Caspian_3", "Basrah_Medium", 500_000, 9, 3, 110_000, 290.0, 27.0, 3.114),
        ],
    },
    "Reliance Jamnagar (Benchmark — 1.0M bpd)": {
        "cdu_bpd": 1_000_000,
        "cdu_min_bpd": 850_000,
        "tank_nom_bbl": 750_000,
        "max_unload_12h": 850_000,
        "api_range": (27.5, 33.5),
        "sulfur_max": 3.10,
        "tan_max": 0.42,
        "cetane_min": 47.5,
        "dist_min": 0.580,
        "cii_max": 1.15,
        "demurrage_12h": 38_000,
        "switch_cost": 25_000,
        "tanks": [
            ("JM-101", "Basrah_Heavy", 560_000, 0, 24.0, 4_200.0, 119.0),
            ("JM-102", "Arab_Heavy", 520_000, 0, 24.0, 3_000.0, 112.0),
            ("JM-103", "Basrah_Medium", 490_000, 0, 24.0, 2_200.0, 106.0),
            ("JM-104", "Kirkuk", 510_000, 0, 24.0, 1_100.0, 96.0),
            ("JM-105", "Azeri_Light", 430_000, 0, 24.0, 500.0, 88.0),
            ("JM-106", "Basrah_Heavy", 240_000, 1, 6.0, 3_800.0, 117.0),
        ],
        "vessels": [
            ("VLCC_Kutch_1", "Basrah_Heavy", 900_000, 1, 4, 300_000, 410.0, 52.0, 3.114),
            ("VLCC_Saurashtra_2", "Arab_Heavy", 850_000, 6, 4, 295_000, 390.0, 49.0, 3.114),
        ],
    },
    "Shell Pernis Rotterdam (Benchmark — 404k bpd)": {
        "cdu_bpd": 404_000,
        "cdu_min_bpd": 340_000,
        "tank_nom_bbl": 450_000,
        "max_unload_12h": 550_000,
        "api_range": (31.0, 36.5),
        "sulfur_max": 1.85,
        "tan_max": 0.25,
        "cetane_min": 50.0,
        "dist_min": 0.610,
        "cii_max": 1.25,
        "demurrage_12h": 22_000,
        "switch_cost": 22_000,
        "tanks": [
            ("RT-201", "Forties_Blend", 340_000, 0, 24.0, 600.0, 84.0),
            ("RT-202", "Urals", 320_000, 0, 24.0, 1_100.0, 98.0),
            ("RT-203", "Kirkuk", 310_000, 0, 24.0, 900.0, 96.0),
            ("RT-204", "Azeri_Light", 290_000, 0, 24.0, 400.0, 88.0),
            ("RT-205", "Forties_Blend", 180_000, 1, 10.0, 750.0, 83.0),
            ("RT-206", "Urals", 210_000, 0, 24.0, 800.0, 97.0),
        ],
        "vessels": [
            ("AF_NorthSea_1", "Forties_Blend", 520_000, 2, 3, 115_000, 260.0, 24.0, 3.114),
            ("SZ_Europort_2", "Kirkuk", 550_000, 7, 3, 150_000, 330.0, 31.0, 3.114),
        ],
    },
    "SK Energy Ulsan (Benchmark — 840k bpd)": {
        "cdu_bpd": 840_000,
        "cdu_min_bpd": 720_000,
        "tank_nom_bbl": 700_000,
        "max_unload_12h": 780_000,
        "api_range": (28.5, 33.5),
        "sulfur_max": 2.90,
        "tan_max": 0.30,
        "cetane_min": 48.0,
        "dist_min": 0.590,
        "cii_max": 1.15,
        "demurrage_12h": 34_000,
        "switch_cost": 20_000,
        "tanks": [
            ("UL-301", "Arab_Heavy", 540_000, 0, 24.0, 3_100.0, 112.0),
            ("UL-302", "Basrah_Medium", 500_000, 0, 24.0, 2_100.0, 106.0),
            ("UL-303", "Kirkuk", 480_000, 0, 24.0, 1_000.0, 96.0),
            ("UL-304", "Azeri_Light", 420_000, 0, 24.0, 450.0, 88.0),
            ("UL-305", "Arab_Heavy", 260_000, 1, 6.0, 2_900.0, 111.0),
            ("UL-306", "Basrah_Medium", 310_000, 0, 24.0, 1_500.0, 105.0),
        ],
        "vessels": [
            ("VLCC_Ulsan_1", "Arab_Heavy", 820_000, 2, 4, 300_000, 420.0, 50.0, 3.114),
            ("VLCC_EastSea_2", "Basrah_Medium", 780_000, 7, 4, 290_000, 405.0, 47.0, 3.114),
        ],
    },
}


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
    delta_rho = max(RHO_BRINE - rho_oil, 1.0)
    return float((G_ACCEL * delta_rho * (d_m ** 2)) / (18.0 * mu_pa_s) * 3600.0)


def sara_cii(sara_tuple: tuple) -> float:
    sat, aro, res, asp = sara_tuple
    return float((sat + asp) / max(aro + res, 1e-6))


def vessel_aer_cii(fuel_tonnes: float, cf: float, dwt: float, dist_nm: float) -> float:
    return float((fuel_tonnes * 1e6 * cf) / max(dwt * dist_nm, 1e-6))


# ==============================================================================
# 3. MILP SCHEDULE OPTIMIZER (WITH SAFE FALLBACK SO UI NEVER CRASHES)
# ==============================================================================
def solve_milp_schedule(cfg: dict, ambient_f: float, horizon_periods: int = 14):
    t0 = time.time()
    tanks = cfg["tanks"]
    vessels = cfg["vessels"]
    K, V, T = len(tanks), len(vessels), horizon_periods

    cdu_req = cfg["cdu_bpd"] * 0.5
    cdu_min = cfg["cdu_min_bpd"] * 0.5
    tank_min = cfg["tank_nom_bbl"] * 0.10
    tank_max = cfg["tank_nom_bbl"] * 0.90
    max_unload = cfg["max_unload_12h"]
    api_lo, api_hi = cfg["api_range"]
    s_max = cfg["sulfur_max"]
    tan_max = cfg["tan_max"]
    cet_min = cfg["cetane_min"]
    dist_min = cfg["dist_min"]
    cii_max = cfg["cii_max"]
    dem_cost = cfg["demurrage_12h"]
    sw_cost = cfg["switch_cost"]

    idx, ptr = {}, 0
    def add_block(name, shape):
        nonlocal ptr
        size = int(np.prod(shape))
        idx[name] = (ptr, ptr + size, shape)
        ptr += size

    add_block("f_out", (K, T))
    add_block("u_in", (V, K, T))
    add_block("inv", (K, T))
    add_block("shortfall", (T,))
    add_block("y_draw", (K, T))
    add_block("y_fill", (K, T))
    add_block("y_berth", (V, T))
    add_block("y_wait", (V, T))
    add_block("sw", (K, T))

    n_vars = ptr
    c = np.zeros(n_vars)
    lb = np.zeros(n_vars)
    ub = np.full(n_vars, np.inf)
    integrality = np.zeros(n_vars)

    def gi(name, *coords):
        s, _, sh = idx[name]
        return s + int(np.ravel_multi_index(coords, sh))

    for bname in ["y_draw", "y_fill", "y_berth", "y_wait", "sw"]:
        s, e, _ = idx[bname]
        ub[s:e] = 1.0
        integrality[s:e] = 1.0

    for k in range(K):
        for t in range(T):
            lb[gi("inv", k, t)] = tank_min
            ub[gi("inv", k, t)] = tank_max
            ub[gi("f_out", k, t)] = cdu_req
            for v in range(V):
                ub[gi("u_in", v, k, t)] = max_unload

    for t in range(T):
        ub[gi("shortfall", t)] = max(0.0, cdu_req - cdu_min)

    for k in range(K):
        cr = CRUDE_ASSAYS[tanks[k]["crude"]]
        margin_bbl = cr["dist_yield"] * 18.5 + (1.0 - cr["dist_yield"] - 0.12) * 4.2 - 0.12 * 2.5
        for t in range(T):
            c[gi("f_out", k, t)] = -margin_bbl
            c[gi("inv", k, t)] = 0.012
            c[gi("sw", k, t)] = sw_cost

    for t in range(T):
        c[gi("shortfall", t)] = 12.0

    for v in range(V):
        arr_p, lay_p = vessels[v]["arr_p"], vessels[v]["lay_p"]
        for t in range(T):
            if t >= arr_p + lay_p:
                c[gi("y_wait", v, t)] = dem_cost

    rows, lb_c, ub_c = [], [], []
    def add_con(entries, l_val, u_val):
        r = np.zeros(n_vars)
        for col, coeff in entries:
            r[col] += coeff
        rows.append(r)
        lb_c.append(l_val)
        ub_c.append(u_val)

    # Mass balance + settling + standing tank
    for k in range(K):
        init_vol = tanks[k]["vol_bbl"]
        init_lock_p = int(np.ceil(max(0.0, 18.0 - tanks[k]["settled_hr"]) / 12.0))
        for t in range(T):
            mb = [(gi("inv", k, t), 1.0), (gi("f_out", k, t), 1.0)] + [(gi("u_in", v, k, t), -1.0) for v in range(V)]
            if t == 0:
                add_con(mb, init_vol, init_vol)
            else:
                mb.append((gi("inv", k, t - 1), -1.0))
                add_con(mb, 0.0, 0.0)

            add_con([(gi("y_draw", k, t), 1.0), (gi("y_fill", k, t), 1.0)], -np.inf, 1.0)
            add_con([(gi("f_out", k, t), 1.0), (gi("y_draw", k, t), -cdu_req)], -np.inf, 0.0)
            add_con([(gi("y_fill", k, t), -max_unload)] + [(gi("u_in", v, k, t), 1.0) for v in range(V)], -np.inf, 0.0)

            if t < init_lock_p:
                add_con([(gi("y_draw", k, t), 1.0)], 0.0, 0.0)
            if t >= 1:
                add_con([(gi("y_draw", k, t), 1.0), (gi("y_fill", k, t - 1), 1.0)], -np.inf, 1.0)
                add_con([(gi("sw", k, t), 1.0), (gi("y_draw", k, t), -1.0), (gi("y_draw", k, t - 1), 1.0)], 0.0, np.inf)
            if t >= 2:
                add_con([(gi("y_draw", k, t), 1.0), (gi("y_fill", k, t - 2), 1.0)], -np.inf, 1.0)

    # Vessel parcels & jetty
    for v in range(V):
        ves = vessels[v]
        tot_ent = []
        for k in range(K):
            for t in range(T):
                if t >= ves["arr_p"] and tanks[k]["crude"] == ves["crude"]:
                    tot_ent.append((gi("u_in", v, k, t), 1.0))
                else:
                    ub[gi("u_in", v, k, t)] = 0.0
        add_con(tot_ent, ves["parcel_bbl"], ves["parcel_bbl"])

        for t in range(T):
            if t < ves["arr_p"]:
                ub[gi("y_berth", v, t)] = 0.0
                ub[gi("y_wait", v, t)] = 0.0
            else:
                add_con([(gi("y_berth", v, t), -max_unload)] + [(gi("u_in", v, k, t), 1.0) for k in range(K)], -np.inf, 0.0)
                add_con([(gi("y_wait", v, t), 1.0), (gi("y_berth", v, t), -1.0)], 0.0, np.inf)
                if t + 1 < T:
                    add_con([(gi("y_wait", v, t), 1.0), (gi("y_wait", v, t + 1), -1.0)], 0.0, np.inf)

    for t in range(T):
        add_con([(gi("y_berth", v, t), 1.0) for v in range(V)], -np.inf, 1.0)
        add_con([(gi("f_out", k, t), 1.0) for k in range(K)] + [(gi("shortfall", t), 1.0)], cdu_req, cdu_req)
        add_con([(gi("y_draw", k, t), 1.0) for k in range(K)], 1.0, 3.0)

        for prop, bound, is_max in [
            ("api", api_hi, True),
            ("api", api_lo, False),
            ("sulfur", s_max, True),
            ("tan", tan_max, True),
            ("cetane", cet_min, False),
            ("dist_yield", dist_min, False),
        ]:
            b_ent = [(gi("f_out", k, t), CRUDE_ASSAYS[tanks[k]["crude"]][prop] - bound) for k in range(K)]
            add_con(b_ent, -np.inf if is_max else 0.0, 0.0 if is_max else np.inf)

        # Linearized SARA CII ceiling: sum(f_k * ((sat+asp) - cii_max*(aro+res))) <= 0
        cii_ent = []
        for k in range(K):
            sat, aro, res, asp = CRUDE_ASSAYS[tanks[k]["crude"]]["sara"]
            coeff = (sat + asp) - cii_max * (aro + res)
            cii_ent.append((gi("f_out", k, t), coeff))
        add_con(cii_ent, -np.inf, 0.0)

    try:
        res = milp(c=c, integrality=integrality, bounds=Bounds(lb, ub), constraints=LinearConstraint(np.array(rows), lb_c, ub_c))
        elapsed_ms = (time.time() - t0) * 1000.0
        return res, idx, elapsed_ms
    except Exception as exc:
        return None, {}, (time.time() - t0) * 1000.0


# ==============================================================================
# 4. SIDEBAR CONTROLS & PRESET BUILDER
# ==============================================================================
st.title("🛢️ Refinery OM&S Physics + MILP Optimization Simulator")
st.caption("Benchmarked across SOCAR STAR (İzmir, 270k bpd), Reliance Jamnagar, Shell Pernis, and SK Energy Ulsan — with Thermal, Stokes Settling, Refutas Viscosity, SARA CII & Vessel CII.")

with st.sidebar:
    st.header("1. Refinery & Peer Preset")
    preset_name = st.selectbox("Select Refinery Archetype", list(REFINERY_PRESETS.keys()))
    base = REFINERY_PRESETS[preset_name]

    cdu_bpd = st.number_input("CDU Target Rate (bpd)", value=int(base["cdu_bpd"]), step=10_000)
    ambient_f = st.slider("Ambient Temperature (°F)", min_value=25.0, max_value=115.0, value=68.0, step=1.0)
    cii_max = st.slider("Max Blend SARA CII Ceiling", min_value=0.75, max_value=1.40, value=float(base["cii_max"]), step=0.05)
    sulfur_max = st.slider("Max Blend Sulfur (wt%)", min_value=0.50, max_value=4.20, value=float(base["sulfur_max"]), step=0.05)
    cetane_min = st.slider("Min Diesel Cetane Index", min_value=44.0, max_value=55.0, value=float(base["cetane_min"]), step=0.5)

    active_cfg = {
        **base,
        "cdu_bpd": float(cdu_bpd),
        "cdu_min_bpd": float(cdu_bpd) * 0.87,
        "cii_max": float(cii_max),
        "sulfur_max": float(sulfur_max),
        "cetane_min": float(cetane_min),
        "tanks": [
            {"id": tid, "crude": cr, "vol_bbl": vol, "settled_hr": sh, "water_bbl": wtr, "temp_f": tf}
            for (tid, cr, vol, _, sh, wtr, tf) in base["tanks"]
        ],
        "vessels": [
            {"id": vid, "crude": cr, "parcel_bbl": par, "arr_p": arr, "lay_p": lay, "dwt": dwt, "dist_nm": nm, "fuel_t": ft, "cf": cf}
            for (vid, cr, par, arr, lay, dwt, nm, ft, cf) in base["vessels"]
        ],
    }

# ==============================================================================
# 5. RUN OPTIMIZATION & PHYSICS AUDIT (ALWAYS RENDERS VISIBLE OUTPUT)
# ==============================================================================
res, idx, solve_ms = solve_milp_schedule(active_cfg, ambient_f=ambient_f, horizon_periods=14)
tanks_list = active_cfg["tanks"]
vessels_list = active_cfg["vessels"]
T = 14
K = len(tanks_list)
V = len(vessels_list)

if res is not None and res.success and res.x is not None:
    x = res.x
    def get_val(name, *coords):
        s, _, sh = idx[name]
        return float(x[s + int(np.ravel_multi_index(coords, sh))])

    sched_rows = []
    physics_rows = []
    total_shortfall_kbbl = 0.0
    total_demurrage = 0.0

    for t in range(T):
        f_vec = [get_val("f_out", k, t) for k in range(K)]
        sf = get_val("shortfall", t)
        tot_f = sum(f_vec)
        total_shortfall_kbbl += sf / 1000.0

        for v in range(V):
            if t >= vessels_list[v]["arr_p"] + vessels_list[v]["lay_p"]:
                total_demurrage += get_val("y_wait", v, t) * active_cfg["demurrage_12h"]

        denom = max(tot_f, 1.0)
        api_b = sum(f_vec[k] * CRUDE_ASSAYS[tanks_list[k]["crude"]]["api"] for k in range(K)) / denom
        sul_b = sum(f_vec[k] * CRUDE_ASSAYS[tanks_list[k]["crude"]]["sulfur"] for k in range(K)) / denom
        cet_b = sum(f_vec[k] * CRUDE_ASSAYS[tanks_list[k]["crude"]]["cetane"] for k in range(K)) / denom
        dy_b = sum(f_vec[k] * CRUDE_ASSAYS[tanks_list[k]["crude"]]["dist_yield"] for k in range(K)) / denom

        # Nonlinear Refutas viscosity & SARA CII
        vbi_b = sum(f_vec[k] * refutas_vbi(CRUDE_ASSAYS[tanks_list[k]["crude"]]["visc_50c"]) for k in range(K)) / denom
        visc_b = cst_from_vbi(vbi_b)

        sat_b = sum(f_vec[k] * CRUDE_ASSAYS[tanks_list[k]["crude"]]["sara"][0] for k in range(K)) / denom
        aro_b = sum(f_vec[k] * CRUDE_ASSAYS[tanks_list[k]["crude"]]["sara"][1] for k in range(K)) / denom
        res_b = sum(f_vec[k] * CRUDE_ASSAYS[tanks_list[k]["crude"]]["sara"][2] for k in range(K)) / denom
        asp_b = sum(f_vec[k] * CRUDE_ASSAYS[tanks_list[k]["crude"]]["sara"][3] for k in range(K)) / denom
        cii_b = (sat_b + asp_b) / max(aro_b + res_b, 1e-6)

        # Asphaltene compatibility check (S_BN vs max I_N among active streams)
        s_bn_b = sum(f_vec[k] * CRUDE_ASSAYS[tanks_list[k]["crude"]]["s_bn"] for k in range(K)) / denom
        max_in_b = max((CRUDE_ASSAYS[tanks_list[k]["crude"]]["i_n"] for k in range(K) if f_vec[k] > 50.0), default=0.0)

        active_str = " + ".join([f"{tanks_list[k]['id']}:{tanks_list[k]['crude'][:6]}({f_vec[k]/1000:.0f}k)" for k in range(K) if f_vec[k] > 50.0])
        sched_rows.append({
            "Shift": f"D{t//2+1}-{'AM' if t%2==0 else 'PM'}",
            "Feed_kbbl": round(tot_f / 1000.0, 1),
            "Shortfall_kbbl": round(sf / 1000.0, 1),
            "API": round(api_b, 2),
            "Sulfur%": round(sul_b, 2),
            "Cetane": round(cet_b, 1),
            "DistYield%": round(dy_b * 100.0, 1),
            "Header_Blend": active_str,
        })
        physics_rows.append({
            "Shift": f"D{t//2+1}-{'AM' if t%2==0 else 'PM'}",
            "Refutas_Visc_cSt": round(visc_b, 1),
            "Blend_CII": round(cii_b, 3),
            "S_BN": round(s_bn_b, 1),
            "Max_IN": round(max_in_b, 1),
            "Asphaltene_OK": "PASS" if s_bn_b > max_in_b else "CHECK",
        })

    df_sched = pd.DataFrame(sched_rows)
    df_phys = pd.DataFrame(physics_rows)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Solver Status", f"Optimal ({solve_ms:.0f} ms)")
    k2.metric("7-Day CDU Shortfall", f"{total_shortfall_kbbl:.1f} kbbl")
    k3.metric("Vessel Demurrage", f"${total_demurrage:,.0f}")
    k4.metric("Peak Blend CII", f"{df_phys['Blend_CII'].max():.3f} (Limit {cii_max:.2f})")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 MILP Schedule & Blending",
        "🔬 Nonlinear Physics & CII Audit",
        "💧 Tank Stokes Settling & Thermal",
        "🚢 Vessel CII & Peer Benchmarks",
    ])

    with tab1:
        st.dataframe(df_sched, use_container_width=True, hide_index=True)
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(df_sched["Shift"], df_sched["Sulfur%"], marker="o", label="Sulfur (wt%)")
        ax.axhline(sulfur_max, color="red", linestyle="--", label=f"Sulfur Ceiling ({sulfur_max}%)")
        ax.set_ylabel("Sulfur wt%")
        ax.set_title("CDU Header Sulfur Profile Across 7-Day Horizon")
        ax.legend(loc="best")
        plt.xticks(rotation=35)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with tab2:
        st.dataframe(df_phys, use_container_width=True, hide_index=True)
        st.info("Young Engineer Note: Blend CII uses SARA fractions ((Saturates + Asphaltenes) / (Aromatics + Resins)) and viscosity uses nonlinear Refutas Blending Index (VBI), which differs markedly from a simple volumetric average.")

    with tab3:
        tank_rows = []
        for tk in tanks_list:
            cr = CRUDE_ASSAYS[tk["crude"]]
            rho_o = api_to_sg(cr["api"]) * vcf_60f(tk["temp_f"]) * 999.016
            visc_t = cst_from_vbi(refutas_vbi(cr["visc_50c"]) + 0.025 * (122.0 - tk["temp_f"]))
            v_stokes = stokes_settling_m_hr(rho_o, visc_t, droplet_um=140.0)
            tank_rows.append({
                "Tank": tk["id"],
                "Crude": tk["crude"],
                "Vol_kbbl": round(tk["vol_bbl"] / 1000.0, 1),
                "FreeWater_bbl": round(tk["water_bbl"], 0),
                "Settled_hr": tk["settled_hr"],
                "Temp_F": tk["temp_f"],
                "Visc_at_T_cSt": round(visc_t, 1),
                "Stokes_m_hr": round(v_stokes, 3),
                "Crude_CII": round(sara_cii(cr["sara"]), 3),
            })
        st.dataframe(pd.DataFrame(tank_rows), use_container_width=True, hide_index=True)

    with tab4:
        ves_rows = []
        for vv in vessels_list:
            aer = vessel_aer_cii(vv["fuel_t"], vv["cf"], vv["dwt"], vv["dist_nm"])
            ves_rows.append({
                "Vessel": vv["id"],
                "Crude": vv["crude"],
                "Parcel_kbbl": round(vv["parcel_bbl"] / 1000.0, 1),
                "Arrival_Shift": vv["arr_p"],
                "DWT": vv["dwt"],
                "AER_CII_gCO2_DWT_nm": round(aer, 3),
            })
        st.dataframe(pd.DataFrame(ves_rows), use_container_width=True, hide_index=True)
else:
    st.warning("MILP solver returned infeasible or non-optimal for the selected tight bounds. Relax Sulfur ceiling, Cetane floor, or CII limit in the sidebar to restore feasibility.")
