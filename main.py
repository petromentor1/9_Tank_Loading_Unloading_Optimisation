import io
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.optimize import milp, LinearConstraint, Bounds

st.set_page_config(
    page_title="Refinery Tank Farm OM&S Simulator (9 × 100,000 bbl)",
    page_icon="🛢️",
    layout="wide",
)

# ==============================================================================
# 1. STANDARD REFINERY ASSAYS, HARDWARE & 10 OPERATIONAL SCENARIOS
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

BASE_TANKS_META = [
    {"id": "TK-101", "equip": "EFRT + Side Mixer + Steam Coil + ATG", "crude": "Basrah_Heavy",  "base_fill_ratio": 0.80, "settled_hr": 24.0, "water_bbl": 420.0, "temp_f": 118.0},
    {"id": "TK-102", "equip": "EFRT + Side Mixer + Steam Coil + ATG", "crude": "Basrah_Heavy",  "base_fill_ratio": 0.31, "settled_hr": 24.0, "water_bbl": 180.0, "temp_f": 115.0},
    {"id": "TK-103", "equip": "EFRT + Jet Mixer + Steam Coil + ATG",  "crude": "Basrah_Medium", "base_fill_ratio": 0.84, "settled_hr": 24.0, "water_bbl": 310.0, "temp_f": 106.0},
    {"id": "TK-104", "equip": "EFRT + Jet Mixer + Steam Coil + ATG",  "crude": "Basrah_Medium", "base_fill_ratio": 0.38, "settled_hr": 6.0,  "water_bbl": 540.0, "temp_f": 105.0},
    {"id": "TK-105", "equip": "EFRT + Side Mixer + ATG",              "crude": "Kirkuk",        "base_fill_ratio": 0.78, "settled_hr": 24.0, "water_bbl": 160.0, "temp_f": 96.0},
    {"id": "TK-106", "equip": "EFRT + Side Mixer + ATG",              "crude": "Kirkuk",        "base_fill_ratio": 0.29, "settled_hr": 24.0, "water_bbl": 110.0, "temp_f": 95.0},
    {"id": "TK-107", "equip": "EFRT + Side Mixer + ATG",              "crude": "Urals",         "base_fill_ratio": 0.69, "settled_hr": 24.0, "water_bbl": 150.0, "temp_f": 98.0},
    {"id": "TK-108", "equip": "IFRT + Recirculation Mixer + ATG",     "crude": "Azeri_Light",   "base_fill_ratio": 0.64, "settled_hr": 24.0, "water_bbl": 80.0,  "temp_f": 88.0},
    {"id": "TK-109", "equip": "EFRT + Mixer + Steam Coil + ATG",      "crude": "Basrah_Heavy",  "base_fill_ratio": 0.47, "settled_hr": 24.0, "water_bbl": 240.0, "temp_f": 116.0},
]

SCENARIO_PRESETS = {
    "Baseline (9 × 100k Standard)": {
        "safe_fill_pct": 90, "min_heel_pct": 10, "init_ullage_pct": 42,
        "settle_lock_hr": 24, "droplet_um": 140.0, "ambient_f": 68.0,
        "cdu_bpd": 55_000, "max_unload_12h": 65_000, "max_tank_share_pct": 65,
        "s_max": 2.45, "tan_max": 0.35, "cet_min": 49.0, "dist_min_pct": 60.0, "cii_max": 1.15,
        "demurrage_12h": 18_000, "switch_cost": 6_000, "shortfall_pen": 18.0,
        "parcel1_bbl": 110_000, "parcel2_arr": 5,
    },
    "1. Tight Ullage Ahead of Parcel": {
        "safe_fill_pct": 88, "min_heel_pct": 12, "init_ullage_pct": 20,
        "settle_lock_hr": 24, "droplet_um": 140.0, "ambient_f": 68.0,
        "cdu_bpd": 55_000, "max_unload_12h": 65_000, "max_tank_share_pct": 65,
        "s_max": 2.60, "tan_max": 0.38, "cet_min": 48.0, "dist_min_pct": 59.0, "cii_max": 1.20,
        "demurrage_12h": 22_000, "switch_cost": 6_000, "shortfall_pen": 20.0,
        "parcel1_bbl": 135_000, "parcel2_arr": 5,
    },
    "2. Winter Cold Snap (34 °F)": {
        "safe_fill_pct": 90, "min_heel_pct": 10, "init_ullage_pct": 42,
        "settle_lock_hr": 36, "droplet_um": 110.0, "ambient_f": 34.0,
        "cdu_bpd": 55_000, "max_unload_12h": 60_000, "max_tank_share_pct": 65,
        "s_max": 2.45, "tan_max": 0.35, "cet_min": 49.0, "dist_min_pct": 60.0, "cii_max": 1.15,
        "demurrage_12h": 18_000, "switch_cost": 6_000, "shortfall_pen": 18.0,
        "parcel1_bbl": 110_000, "parcel2_arr": 5,
    },
    "3. Fresh Receipt Settling Lock (36h)": {
        "safe_fill_pct": 90, "min_heel_pct": 10, "init_ullage_pct": 38,
        "settle_lock_hr": 36, "droplet_um": 125.0, "ambient_f": 62.0,
        "cdu_bpd": 55_000, "max_unload_12h": 65_000, "max_tank_share_pct": 65,
        "s_max": 2.50, "tan_max": 0.35, "cet_min": 48.5, "dist_min_pct": 59.5, "cii_max": 1.15,
        "demurrage_12h": 18_000, "switch_cost": 6_000, "shortfall_pen": 18.0,
        "parcel1_bbl": 115_000, "parcel2_arr": 5,
    },
    "4. Tight Sulfur Cap (1.60 wt%)": {
        "safe_fill_pct": 90, "min_heel_pct": 10, "init_ullage_pct": 42,
        "settle_lock_hr": 24, "droplet_um": 140.0, "ambient_f": 68.0,
        "cdu_bpd": 55_000, "max_unload_12h": 65_000, "max_tank_share_pct": 65,
        "s_max": 1.60, "tan_max": 0.30, "cet_min": 49.0, "dist_min_pct": 60.5, "cii_max": 1.15,
        "demurrage_12h": 18_000, "switch_cost": 6_000, "shortfall_pen": 18.0,
        "parcel1_bbl": 110_000, "parcel2_arr": 5,
    },
    "5. Heavy Viscosity Blending Check": {
        "safe_fill_pct": 92, "min_heel_pct": 10, "init_ullage_pct": 35,
        "settle_lock_hr": 24, "droplet_um": 130.0, "ambient_f": 55.0,
        "cdu_bpd": 55_000, "max_unload_12h": 65_000, "max_tank_share_pct": 70,
        "s_max": 2.70, "tan_max": 0.40, "cet_min": 48.0, "dist_min_pct": 58.5, "cii_max": 1.20,
        "demurrage_12h": 18_000, "switch_cost": 6_000, "shortfall_pen": 18.0,
        "parcel1_bbl": 120_000, "parcel2_arr": 5,
    },
    "6. Strict SARA CII Ceiling (0.95)": {
        "safe_fill_pct": 90, "min_heel_pct": 10, "init_ullage_pct": 42,
        "settle_lock_hr": 24, "droplet_um": 140.0, "ambient_f": 68.0,
        "cdu_bpd": 55_000, "max_unload_12h": 65_000, "max_tank_share_pct": 65,
        "s_max": 2.50, "tan_max": 0.35, "cet_min": 49.0, "dist_min_pct": 60.0, "cii_max": 0.95,
        "demurrage_12h": 18_000, "switch_cost": 6_000, "shortfall_pen": 18.0,
        "parcel1_bbl": 110_000, "parcel2_arr": 5,
    },
    "7. CDU Turndown & High Heel (38k bpd)": {
        "safe_fill_pct": 90, "min_heel_pct": 15, "init_ullage_pct": 68,
        "settle_lock_hr": 24, "droplet_um": 140.0, "ambient_f": 68.0,
        "cdu_bpd": 38_000, "max_unload_12h": 65_000, "max_tank_share_pct": 65,
        "s_max": 2.45, "tan_max": 0.35, "cet_min": 49.0, "dist_min_pct": 60.0, "cii_max": 1.15,
        "demurrage_12h": 18_000, "switch_cost": 6_000, "shortfall_pen": 18.0,
        "parcel1_bbl": 110_000, "parcel2_arr": 5,
    },
    "8. Berth Queue & Demurrage Exposure": {
        "safe_fill_pct": 88, "min_heel_pct": 10, "init_ullage_pct": 30,
        "settle_lock_hr": 24, "droplet_um": 140.0, "ambient_f": 72.0,
        "cdu_bpd": 60_000, "max_unload_12h": 55_000, "max_tank_share_pct": 65,
        "s_max": 2.60, "tan_max": 0.38, "cet_min": 48.5, "dist_min_pct": 59.5, "cii_max": 1.15,
        "demurrage_12h": 28_000, "switch_cost": 6_000, "shortfall_pen": 22.0,
        "parcel1_bbl": 130_000, "parcel2_arr": 2,
    },
    "9. High Cetane Floor (51.5)": {
        "safe_fill_pct": 90, "min_heel_pct": 10, "init_ullage_pct": 42,
        "settle_lock_hr": 24, "droplet_um": 140.0, "ambient_f": 68.0,
        "cdu_bpd": 55_000, "max_unload_12h": 65_000, "max_tank_share_pct": 65,
        "s_max": 2.45, "tan_max": 0.35, "cet_min": 51.5, "dist_min_pct": 61.0, "cii_max": 1.15,
        "demurrage_12h": 18_000, "switch_cost": 6_000, "shortfall_pen": 18.0,
        "parcel1_bbl": 110_000, "parcel2_arr": 5,
    },
    "10. High Switchover Cost ($24,000)": {
        "safe_fill_pct": 90, "min_heel_pct": 10, "init_ullage_pct": 42,
        "settle_lock_hr": 24, "droplet_um": 140.0, "ambient_f": 68.0,
        "cdu_bpd": 55_000, "max_unload_12h": 65_000, "max_tank_share_pct": 65,
        "s_max": 2.45, "tan_max": 0.35, "cet_min": 49.0, "dist_min_pct": 60.0, "cii_max": 1.15,
        "demurrage_12h": 18_000, "switch_cost": 24_000, "shortfall_pen": 18.0,
        "parcel1_bbl": 110_000, "parcel2_arr": 5,
    },
}

def build_initial_tanks(nom_bbl: float, safe_max_bbl: float, min_heel_bbl: float, init_ullage_pct: float) -> list[dict]:
    """Scales initial tank volumes & ullages consistently with sidebar Safe Fill %, Min Heel %, and Initial Ullage %."""
    base_ratios = np.array([t["base_fill_ratio"] for t in BASE_TANKS_META])
    target_fill_frac = 1.0 - (init_ullage_pct / 100.0)
    scale = target_fill_frac / max(float(base_ratios.mean()), 1e-6)
    tanks = []
    for m in BASE_TANKS_META:
        vol = float(np.clip(safe_max_bbl * m["base_fill_ratio"] * scale, min_heel_bbl, safe_max_bbl))
        vol = round(vol, -2)
        ull = max(0.0, round(safe_max_bbl - vol, -2))
        tanks.append({
            "id": m["id"],
            "equip": m["equip"],
            "crude": m["crude"],
            "vol_bbl": vol,
            "ullage_bbl": ull,
            "settled_hr": m["settled_hr"],
            "water_bbl": m["water_bbl"],
            "temp_f": m["temp_f"],
        })
    return tanks

def make_default_vessels(sc: dict) -> list[dict]:
    return [
        {"id": "MT_Parcel_1", "crude": "Basrah_Heavy",  "parcel_bbl": sc["parcel1_bbl"], "arr_p": 1,                 "lay_p": 3, "dwt": 115_000, "dist_nm": 310.0, "fuel_t": 28.0, "cf": 3.114},
        {"id": "MT_Parcel_2", "crude": "Kirkuk",        "parcel_bbl": 105_000,           "arr_p": sc["parcel2_arr"], "lay_p": 3, "dwt": 110_000, "dist_nm": 285.0, "fuel_t": 25.0, "cf": 3.114},
        {"id": "MT_Parcel_3", "crude": "Basrah_Medium", "parcel_bbl": 95_000,            "arr_p": 9,                 "lay_p": 3, "dwt": 105_000, "dist_nm": 295.0, "fuel_t": 26.0, "cf": 3.114},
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

def effective_tank_temp(tank_temp_f: float, ambient_f: float, has_steam_coil: bool) -> float:
    """Accounts for ambient cooling over 24h when tank lacks active steam heating."""
    if has_steam_coil:
        return max(tank_temp_f - 0.08 * max(0.0, 70.0 - ambient_f), ambient_f)
    return tank_temp_f - 0.25 * (tank_temp_f - ambient_f)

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
# 3. 9-TANK MILP + GUARANTEED FALLBACK (RESPONDS TO ALL SIDEBAR CONTROLS)
# ==============================================================================
def fallback_9tank_schedule(assays, tanks, vessels, cdu_bpd, tank_min, tank_max,
                            max_unload_12h, settle_lock_hr, max_tank_share, T=14):
    K, V = len(tanks), len(vessels)
    cdu_req = cdu_bpd * 0.5
    lock_shifts = max(1, int(np.ceil(settle_lock_hr / 12.0)))

    inv = np.zeros((K, T))
    f_out = np.zeros((K, T))
    u_in = np.zeros((V, K, T))
    shortfall = np.zeros(T)
    zeros_t = np.zeros(T)

    cur_vol = np.array([float(tk["vol_bbl"]) for tk in tanks])
    lock_rem = np.array([max(0.0, float(settle_lock_hr) - float(tk["settled_hr"])) for tk in tanks])
    parcel_rem = np.array([float(vv["parcel_bbl"]) for vv in vessels])

    for t in range(T):
        for v in range(V):
            if t >= int(vessels[v]["arr_p"]) and parcel_rem[v] > 1.0:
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
                        lock_rem[k] = lock_shifts * 12.0
                    if rem_cap <= 1.0:
                        break
                break

        avail = [(k, max(0.0, cur_vol[k] - tank_min)) for k in range(K) if lock_rem[k] <= 0.0 and u_in[:, k, t].sum() <= 1.0]
        avail.sort(key=lambda p: p[1], reverse=True)
        need = cdu_req
        for k, av in avail:
            take = min(need, av, cdu_req * max_tank_share)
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
        "s_slack": zeros_t, "tan_slack": zeros_t, "cet_slack": zeros_t,
        "dist_slack": zeros_t, "cii_slack": zeros_t,
    }

def solve_9tank_schedule(assays, tanks, vessels, cdu_bpd, nom_bbl, safe_fill_pct, min_heel_pct,
                         heel_buf_pct, high_buf_pct, max_unload_12h, settle_lock_hr,
                         max_tank_share_pct, max_active_tanks, s_max, tan_max, cet_min,
                         dist_min, cii_max, demurrage_12h, switch_cost, shortfall_pen, T=14):
    t0 = time.time()
    K, V = len(tanks), len(vessels)
    cdu_req = cdu_bpd * 0.5
    tank_min = nom_bbl * (min_heel_pct / 100.0)
    tank_max = nom_bbl * (safe_fill_pct / 100.0)
    heel_band = min(tank_max, tank_min + nom_bbl * (heel_buf_pct / 100.0))
    high_band = max(tank_min, tank_max - nom_bbl * (high_buf_pct / 100.0))
    max_tank_share = max_tank_share_pct / 100.0
    lock_shifts = int(np.ceil(settle_lock_hr / 12.0))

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
        ("s_slack", (T,)), ("tan_slack", (T,)), ("cet_slack", (T,)),
        ("dist_slack", (T,)), ("cii_slack", (T,)),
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
            ub[gi("f_out", k, t)] = cdu_req * max_tank_share
            ub[gi("heel_dev", k, t)] = nom_bbl * 0.30
            ub[gi("high_dev", k, t)] = nom_bbl * 0.30
            for v in range(V):
                ub[gi("u_in", v, k, t)] = max_unload_12h

    for t in range(T):
        ub[gi("shortfall", t)] = cdu_req * 0.80
        ub[gi("s_slack", t)] = 8.0 * cdu_req
        ub[gi("tan_slack", t)] = 3.0 * cdu_req
        ub[gi("cet_slack", t)] = 30.0 * cdu_req
        ub[gi("dist_slack", t)] = 1.0 * cdu_req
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
        c[gi("shortfall", t)] = shortfall_pen
        c[gi("s_slack", t)] = 9.0
        c[gi("tan_slack", t)] = 7.0
        c[gi("cet_slack", t)] = 5.0
        c[gi("dist_slack", t)] = 8.0
        c[gi("cii_slack", t)] = 6.0

    for v in range(V):
        arr_p, lay_p = int(vessels[v]["arr_p"]), int(vessels[v]["lay_p"])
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
        init_v = float(np.clip(tanks[k]["vol_bbl"], tank_min, tank_max))
        init_lock_p = int(np.ceil(max(0.0, float(settle_lock_hr) - float(tanks[k]["settled_hr"])) / 12.0))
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
            add_c([(gi("f_out", k, t), 1.0), (gi("y_draw", k, t), -cdu_req * max_tank_share)], -np.inf, 0.0)
            add_c([(gi("y_fill", k, t), -max_unload_12h)] + [(gi("u_in", v, k, t), 1.0) for v in range(V)], -np.inf, 0.0)

            if t < init_lock_p:
                add_c([(gi("y_draw", k, t), 1.0)], 0.0, 0.0)

            for lag in range(1, lock_shifts + 1):
                if t >= lag:
                    add_c([(gi("y_draw", k, t), 1.0), (gi("y_fill", k, t - lag), 1.0)], -np.inf, 1.0)

            if t >= 1:
                add_c([(gi("sw", k, t), 1.0), (gi("y_draw", k, t), -1.0), (gi("y_draw", k, t - 1), 1.0)], 0.0, np.inf)

    for v in range(V):
        ves = vessels[v]
        arr_p = int(ves["arr_p"])
        tot_e = []
        for k in range(K):
            for t in range(T):
                if t >= arr_p and tanks[k]["crude"] == ves["crude"]:
                    tot_e.append((gi("u_in", v, k, t), 1.0))
                else:
                    ub[gi("u_in", v, k, t)] = 0.0
        add_c(tot_e, 0.0, float(ves["parcel_bbl"]))

        for t in range(T):
            if t < arr_p:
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
        add_c([(gi("y_draw", k, t), 1.0) for k in range(K)], 1.0, float(max_active_tanks))

        s_e = [(gi("f_out", k, t), assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["sulfur"] - s_max) for k in range(K)] + [(gi("s_slack", t), -1.0)]
        add_c(s_e, -np.inf, 0.0)

        tan_e = [(gi("f_out", k, t), assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["tan"] - tan_max) for k in range(K)] + [(gi("tan_slack", t), -1.0)]
        add_c(tan_e, -np.inf, 0.0)

        c_e = [(gi("f_out", k, t), assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["cetane"] - cet_min) for k in range(K)] + [(gi("cet_slack", t), 1.0)]
        add_c(c_e, 0.0, np.inf)

        d_e = [(gi("f_out", k, t), assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["dist_yield"] - dist_min) for k in range(K)] + [(gi("dist_slack", t), 1.0)]
        add_c(d_e, 0.0, np.inf)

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
            tan_slack = np.array([gv("tan_slack", t) for t in range(T)])
            cet_slack = np.array([gv("cet_slack", t) for t in range(T)])
            dist_slack = np.array([gv("dist_slack", t) for t in range(T)])
            cii_slack = np.array([gv("cii_slack", t) for t in range(T)])
            tot_slack = shortfall.sum() + s_slack.sum() + tan_slack.sum() + cet_slack.sum() + dist_slack.sum() + cii_slack.sum()
            return {
                "mode": "MILP Suboptimal / Slack-Adjusted" if tot_slack > 10.0 else "MILP Optimal",
                "solve_ms": ms, "f_out": f_out, "u_in": u_in, "inv": inv,
                "shortfall": shortfall, "s_slack": s_slack, "tan_slack": tan_slack,
                "cet_slack": cet_slack, "dist_slack": dist_slack, "cii_slack": cii_slack,
            }
    except Exception:
        pass

    fb = fallback_9tank_schedule(
        assays, tanks, vessels, cdu_bpd, tank_min, tank_max,
        max_unload_12h, settle_lock_hr, max_tank_share, T=T
    )
    fb["solve_ms"] = (time.time() - t0) * 1000.0
    return fb

# ==============================================================================
# 4. SIDEBAR: ALL TANK, ULLAGE, HEEL, SETTLING, BLEND & COST CONTROLS
# ==============================================================================
st.title("🛢️ Refinery Tank Farm OM&S Simulator (9 Tanks)")
st.caption("Adjust Safe Fill %, Min Heel %, Initial Ullage %, Settling Lock, Blend Specs, and Penalties in the sidebar — or override individual tanks below.")

with st.sidebar:
    st.header("1. Scenario Preset")
    scen_name = st.selectbox("Load Operational Scenario", list(SCENARIO_PRESETS.keys()))
    sc = SCENARIO_PRESETS[scen_name]

    st.header("2. Tank Capacity, Ullage & Heel")
    nom_bbl = float(st.number_input("Nominal Tank Size (bbl each)", value=100_000, step=10_000, min_value=50_000, max_value=300_000))
    safe_fill_pct = st.slider("Safe Fill Limit (%)", 75, 98, int(sc["safe_fill_pct"]), 1)
    min_heel_pct = st.slider("Minimum Heel Limit (%)", 5, 25, int(sc["min_heel_pct"]), 1)
    init_ullage_pct = st.slider("Initial Fleet Ullage (% of Safe Fill)", 10, 75, int(sc["init_ullage_pct"]), 1)
    heel_buf_pct = st.slider("Heel Soft Buffer Band (%)", 0, 20, 12, 1)
    high_buf_pct = st.slider("High-Level Soft Buffer Band (%)", 0, 20, 12, 1)

    safe_max_bbl = nom_bbl * (safe_fill_pct / 100.0)
    min_heel_bbl = nom_bbl * (min_heel_pct / 100.0)
    st.caption(f"Per tank: {min_heel_bbl:,.0f} bbl heel | {safe_max_bbl:,.0f} bbl max | {safe_max_bbl - min_heel_bbl:,.0f} bbl working band")

    st.header("3. Settling, Physics & Throughput")
    settle_lock_hr = st.slider("Post-Fill Settling Lock (hours)", 0, 48, int(sc["settle_lock_hr"]), 12)
    droplet_um = st.slider("Brine Droplet Diameter (µm)", 60.0, 220.0, float(sc["droplet_um"]), 10.0)
    ambient_f = st.slider("Ambient Temperature (°F)", 20.0, 115.0, float(sc["ambient_f"]), 1.0)
    cdu_bpd = st.number_input("CDU Feed Rate (bpd)", value=int(sc["cdu_bpd"]), step=2_000)
    max_unload_12h = st.number_input("Jetty Unload Cap / 12h (bbl)", value=int(sc["max_unload_12h"]), step=5_000)
    max_tank_share_pct = st.slider("Max Single-Tank CDU Share (%)", 35, 100, int(sc["max_tank_share_pct"]), 5)
    max_active_tanks = st.slider("Max Simultaneous Draw Tanks", 2, 9, 5, 1)

    st.header("4. Blend Quality Specs")
    s_max = st.slider("Max Blend Sulfur (wt%)", 0.50, 4.00, float(sc["s_max"]), 0.05)
    tan_max = st.slider("Max Blend TAN (mg KOH/g)", 0.10, 0.80, float(sc["tan_max"]), 0.05)
    cet_min = st.slider("Min Cetane Index", 42.0, 56.0, float(sc["cet_min"]), 0.5)
    dist_min_pct = st.slider("Min Distillate Yield (vol%)", 50.0, 66.0, float(sc["dist_min_pct"]), 0.5)
    cii_max = st.slider("Max Blend SARA CII", 0.70, 1.40, float(sc["cii_max"]), 0.05)

    st.header("5. Demurrage & Switch Costs")
    demurrage_12h = st.number_input("Vessel Demurrage ($ / 12h)", value=int(sc["demurrage_12h"]), step=2_000)
    switch_cost = st.number_input("Tank Switchover Cost ($)", value=int(sc["switch_cost"]), step=2_000)
    shortfall_pen = st.number_input("CDU Shortfall Penalty ($/bbl)", value=float(sc["shortfall_pen"]), step=2.0)

    st.header("6. Crude Assay Upload")
    uploaded_assay = st.file_uploader("Upload Crude Assay (CSV / JSON)", type=["csv", "json"])
    st.download_button("Download Assay CSV Template", data=template_csv_bytes(), file_name="crude_assays_template.csv", mime="text/csv")
    assays, assay_msgs = parse_uploaded_assays(uploaded_assay)
    for m in assay_msgs:
        st.caption(m)

# ==============================================================================
# 5. INTERACTIVE PER-TANK ULLAGE & PARCEL OVERRIDE TABLES
# ==============================================================================
with st.expander("✏️ Per-Tank Initial Ullage, Settling & Marine Parcel Overrides", expanded=False):
    col_t, col_v = st.columns([1.55, 1.0])
    with col_t:
        st.markdown("**Edit `ullage_bbl` directly per tank (initial volume auto-updates from Safe Fill Limit)**")
        df_tanks_in = pd.DataFrame(build_initial_tanks(nom_bbl, safe_max_bbl, min_heel_bbl, init_ullage_pct))
        edited_tanks_df = st.data_editor(
            df_tanks_in,
            use_container_width=True,
            hide_index=True,
            disabled=["id", "equip", "vol_bbl"],
            key=f"tanks_{scen_name}_{safe_fill_pct}_{min_heel_pct}_{init_ullage_pct}",
        )
        edited_tanks_df["ullage_bbl"] = edited_tanks_df["ullage_bbl"].clip(lower=0.0, upper=max(0.0, safe_max_bbl - min_heel_bbl))
        edited_tanks_df["vol_bbl"] = (safe_max_bbl - edited_tanks_df["ullage_bbl"]).clip(lower=min_heel_bbl, upper=safe_max_bbl)
    with col_v:
        st.markdown("**Edit Marine Parcels (size & arrival shift)**")
        df_ves_in = pd.DataFrame(make_default_vessels(sc))
        edited_ves_df = st.data_editor(df_ves_in, use_container_width=True, hide_index=True, key=f"ves_{scen_name}")

tanks = edited_tanks_df.to_dict(orient="records")
vessels = edited_ves_df.to_dict(orient="records")
T, K, V = 14, len(tanks), len(vessels)

# ==============================================================================
# 6. SOLVE & DISPLAY TANK FILL / HOLD / EMPTY SCHEDULE
# ==============================================================================
out = solve_9tank_schedule(
    assays=assays, tanks=tanks, vessels=vessels, cdu_bpd=cdu_bpd, nom_bbl=nom_bbl,
    safe_fill_pct=safe_fill_pct, min_heel_pct=min_heel_pct,
    heel_buf_pct=heel_buf_pct, high_buf_pct=high_buf_pct,
    max_unload_12h=max_unload_12h, settle_lock_hr=settle_lock_hr,
    max_tank_share_pct=max_tank_share_pct, max_active_tanks=max_active_tanks,
    s_max=s_max, tan_max=tan_max, cet_min=cet_min, dist_min=dist_min_pct / 100.0,
    cii_max=cii_max, demurrage_12h=demurrage_12h, switch_cost=switch_cost,
    shortfall_pen=shortfall_pen, T=T,
)

lock_shifts = max(1, int(np.ceil(settle_lock_hr / 12.0)))
action_rows = []
for k in range(K):
    r_act = []
    for t in range(T):
        f_amt = float(out["u_in"][:, k, t].sum())
        e_amt = float(out["f_out"][k, t])
        if f_amt > 50.0:
            r_act.append(f"FILL +{f_amt/1000:.1f}k")
        elif e_amt > 50.0:
            r_act.append(f"EMPTY -{e_amt/1000:.1f}k")
        else:
            just_filled = any(t - lag >= 0 and out["u_in"][:, k, t - lag].sum() > 50.0 for lag in range(1, lock_shifts + 1))
            r_act.append("HOLD/SETTLE" if just_filled else "STANDBY")
    action_rows.append(r_act)

shift_cols = [f"D{t//2+1}-{'AM' if t%2==0 else 'PM'}" for t in range(T)]
tank_idx = [f"{tk['id']} ({tk['crude'][:6]})" for tk in tanks]
df_actions = pd.DataFrame(action_rows, index=tank_idx, columns=shift_cols)

seq_rows = []
shift_rows = []
step_idx = 1

for t in range(T):
    shift_lbl = shift_cols[t]
    f_vec = out["f_out"][:, t]
    tot_f = float(f_vec.sum())
    sf = float(out["shortfall"][t])

    for v in range(V):
        u_vec = out["u_in"][v, :, t]
        if u_vec.sum() > 50.0:
            splits = [f"{tanks[k]['id']} (+{u_vec[k]/1000:.1f}k bbl)" for k in range(K) if u_vec[k] > 50.0]
            seq_rows.append({
                "Step": step_idx, "Shift": shift_lbl, "Action": "FILL TANK(S)",
                "Equipment": f"{vessels[v]['id']} -> Jetty",
                "Detail": f"Fill {', '.join(splits)} with {vessels[v]['crude']}",
                "Volume_kbbl": round(float(u_vec.sum()) / 1000.0, 2),
            })
            step_idx += 1

    settling_tks = [
        tanks[k]["id"] for k in range(K)
        if any(t - lag >= 0 and out["u_in"][:, k, t - lag].sum() > 50.0 for lag in range(1, lock_shifts + 1)) and f_vec[k] <= 5.0
    ]
    if settling_tks:
        seq_rows.append({
            "Step": step_idx, "Shift": shift_lbl, "Action": "HOLD / SETTLE",
            "Equipment": ", ".join(settling_tks),
            "Detail": f"Hold closed ({settle_lock_hr}h lock) for Stokes settling & sump dewatering",
            "Volume_kbbl": 0.0,
        })
        step_idx += 1

    active_draws = [(k, f_vec[k]) for k in range(K) if f_vec[k] > 50.0]
    denom = max(tot_f, 1.0)
    sul_b = sum(f_vec[k] * assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["sulfur"] for k in range(K)) / denom
    tan_b = sum(f_vec[k] * assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["tan"] for k in range(K)) / denom
    cet_b = sum(f_vec[k] * assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["cetane"] for k in range(K)) / denom
    dist_b = sum(f_vec[k] * assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["dist_yield"] for k in range(K)) / denom
    vbi_b = sum(f_vec[k] * refutas_vbi(assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["visc_50c"]) for k in range(K)) / denom
    visc_b = cst_from_vbi(vbi_b)

    sat_b = sum(f_vec[k] * assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["sat"] for k in range(K)) / denom
    aro_b = sum(f_vec[k] * assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["aro"] for k in range(K)) / denom
    res_b = sum(f_vec[k] * assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["res"] for k in range(K)) / denom
    asp_b = sum(f_vec[k] * assays.get(tanks[k]["crude"], DEFAULT_ASSAYS["Basrah_Medium"])["asp"] for k in range(K)) / denom
    cii_b = (sat_b + asp_b) / max(aro_b + res_b, 1e-6)

    blend_str = " + ".join([f"{tanks[k]['id']} (-{vol/1000:.1f}k)" for k, vol in active_draws])
    seq_rows.append({
        "Step": step_idx, "Shift": shift_lbl, "Action": "EMPTY TO CDU",
        "Equipment": "Charge Pumps -> CDU Header",
        "Detail": f"Empty {blend_str if blend_str else 'NONE'} to CDU ({tot_f/1000:.1f}k bbl)",
        "Volume_kbbl": round(tot_f / 1000.0, 2),
    })
    step_idx += 1

    flagged = (
        (sf > 0.5)
        or (sul_b > s_max + 0.02)
        or (tan_b > tan_max + 0.01)
        or (cet_b < cet_min - 0.2)
        or (dist_b * 100.0 < dist_min_pct - 0.2)
        or (cii_b > cii_max + 0.02)
    )
    shift_rows.append({
        "Shift": shift_lbl,
        "Feed_kbbl": round(tot_f / 1000.0, 2),
        "Shortfall_kbbl": round(sf / 1000.0, 2),
        "Sulfur%": round(sul_b, 2),
        "TAN": round(tan_b, 2),
        "Cetane": round(cet_b, 1),
        "Dist%": round(dist_b * 100.0, 1),
        "Visc_50C_cSt": round(visc_b, 1),
        "Blend_CII": round(cii_b, 3),
        "Suboptimal": "YES" if flagged else "NO",
    })

df_seq = pd.DataFrame(seq_rows)
df_shifts = pd.DataFrame(shift_rows)
df_inv = pd.DataFrame(np.round(out["inv"] / 1000.0, 1), index=tank_idx, columns=shift_cols)
df_ull = pd.DataFrame(np.round((safe_max_bbl - out["inv"]) / 1000.0, 1), index=tank_idx, columns=shift_cols)

tot_init_ull_kbbl = sum(float(tk["ullage_bbl"]) for tk in tanks) / 1000.0
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Solution Mode", out["mode"])
m2.metric("Initial Fleet Ullage", f"{tot_init_ull_kbbl:.1f} kbbl")
m3.metric("Total CDU Shortfall", f"{df_shifts['Shortfall_kbbl'].sum():.1f} kbbl")
m4.metric("Suboptimal Shifts", f"{(df_shifts['Suboptimal'] == 'YES').sum()} / {T}")
m5.metric("Vessel AER CII", f"{min(vessel_aer_cii(v['fuel_t'], v['cf'], v['dwt'], v['dist_nm']) for v in vessels):.2f}–{max(vessel_aer_cii(v['fuel_t'], v['cf'], v['dwt'], v['dist_nm']) for v in vessels):.2f}")

tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Tank Fill / Hold / Empty Matrix",
    "🧭 Chronological Sequence",
    "🛢️ Inventory & Ullage Profiles",
    "⚠️ Suboptimality & Stokes Physics",
])

with tab1:
    st.subheader("When to Fill, Hold/Settle, or Empty Each of the 9 Tanks")
    st.dataframe(df_actions, use_container_width=True)
    c_inv, c_ull = st.columns(2)
    with c_inv:
        st.subheader(f"End-of-Shift Volume (kbbl — {min_heel_bbl/1000:.0f}k Heel / {safe_max_bbl/1000:.0f}k Max)")
        st.dataframe(df_inv, use_container_width=True)
    with c_ull:
        st.subheader("Remaining Safe Ullage per Tank (kbbl)")
        st.dataframe(df_ull, use_container_width=True)

with tab2:
    st.subheader("Step-by-Step Operational Sequence")
    st.dataframe(df_seq, use_container_width=True, hide_index=True)
    st.subheader("Shift Blend & Throughput Summary")
    st.dataframe(df_shifts, use_container_width=True, hide_index=True)

with tab3:
    fig, ax = plt.subplots(figsize=(10, 4.0))
    for k in range(K):
        ax.plot(shift_cols, out["inv"][k] / 1000.0, marker=".", label=tanks[k]["id"])
    ax.axhline(min_heel_bbl / 1000.0, color="red", linestyle="--", linewidth=1.2, label=f"Min Heel ({min_heel_bbl/1000:.0f} kbbl)")
    ax.axhline(safe_max_bbl / 1000.0, color="orange", linestyle="--", linewidth=1.2, label=f"Safe Fill ({safe_max_bbl/1000:.0f} kbbl)")
    ax.set_ylabel("Volume (kbbl)")
    ax.set_title(f"9-Tank Inventory Profile — {scen_name}")
    ax.legend(ncol=5, fontsize=8, loc="upper right")
    plt.xticks(rotation=30)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tab4:
    st.subheader("Suboptimality & Limit Deviation Breakdown")
    diag_list = []
    for r in shift_rows:
        issues = []
        if r["Shortfall_kbbl"] > 0.1:
            issues.append(f"Shortfall {r['Shortfall_kbbl']} kbbl")
        if r["Sulfur%"] > s_max + 0.02:
            issues.append(f"Sulfur {r['Sulfur%']}% > {s_max}%")
        if r["TAN"] > tan_max + 0.01:
            issues.append(f"TAN {r['TAN']} > {tan_max}")
        if r["Cetane"] < cet_min - 0.2:
            issues.append(f"Cetane {r['Cetane']} < {cet_min}")
        if r["Dist%"] < dist_min_pct - 0.2:
            issues.append(f"Distillate {r['Dist%']}% < {dist_min_pct}%")
        if r["Blend_CII"] > cii_max + 0.02:
            issues.append(f"CII {r['Blend_CII']} > {cii_max}")
        diag_list.append({
            "Shift": r["Shift"],
            "Suboptimal": r["Suboptimal"],
            "Constraint / Deficit Details": "; ".join(issues) if issues else "All limits satisfied",
        })
    st.dataframe(pd.DataFrame(diag_list), use_container_width=True, hide_index=True)

    st.subheader(f"Tank Physics & Stokes Brine Settling (Ambient = {ambient_f:.0f} °F, Droplet = {droplet_um:.0f} µm)")
    eq_rows = []
    for tk in tanks:
        cr = assays.get(tk["crude"], DEFAULT_ASSAYS["Basrah_Medium"])
        eff_t = effective_tank_temp(float(tk["temp_f"]), ambient_f, "Steam Coil" in tk["equip"])
        rho_o = api_to_sg(cr["api"]) * vcf_60f(eff_t) * 999.016
        visc_t = cst_from_vbi(refutas_vbi(cr["visc_50c"]) + 0.025 * (122.0 - eff_t))
        v_stokes = stokes_settling_m_hr(rho_o, visc_t, droplet_um=droplet_um)
        eq_rows.append({
            "Tank": tk["id"],
            "Crude": tk["crude"],
            "Init_Vol_kbbl": round(float(tk["vol_bbl"]) / 1000.0, 1),
            "Init_Ullage_kbbl": round(float(tk["ullage_bbl"]) / 1000.0, 1),
            "Eff_Temp_F": round(eff_t, 1),
            "Visc_cSt": round(visc_t, 1),
            "Stokes_m_hr": round(v_stokes, 3),
            "Est_2m_Settle_hr": round(2.0 / max(v_stokes, 1e-4), 1),
        })
    st.dataframe(pd.DataFrame(eq_rows), use_container_width=True, hide_index=True)
