"""
Nine-Tank Crude Storage Optimizer
=================================
Physics-based optimization of crude storage, blending, settling, and energy
input for a nine-tank terminal handling Kirkuk, Basrah Medium, and Turkish Blend.

Run:  python main.py
Output: nine_tank_3d_visualization.html (in the same folder)
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import plotly.graph_objects as go

# ============================================================
# 1. CRUDE DATABASE
# ============================================================
CRUDES = {
    "Kirkuk": {
        "api": 34.2, "sg": 0.8539,
        "visc_20": 8.684, "asphaltenes": 2.7, "sulphur": 2.24,
        "sara": {"S": 60.0, "A": 25.0, "R": 12.3, "As": 2.7},
    },
    "Basrah Medium": {
        "api": 28.2, "sg": 0.8860,
        "visc_20": 25.84, "asphaltenes": 3.4, "sulphur": 3.54,
        "sara": {"S": 50.0, "A": 28.0, "R": 18.6, "As": 3.4},
    },
    "Turkish Blend": {
        "api": 15.0, "sg": 0.9659,
        "visc_20": 200.0, "asphaltenes": 7.0, "sulphur": 4.5,
        "sara": {"S": 35.0, "A": 30.0, "R": 28.0, "As": 7.0},
    },
}

TANK_CAPACITY = 100_000.0     # m3
TANK_HEEL     =   5_000.0
TANK_ULLAGE   =   3_000.0
TANK_SEDIMENT =   2_000.0
WORKING_CAP   = TANK_CAPACITY - TANK_HEEL - TANK_ULLAGE - TANK_SEDIMENT
NUM_TANKS     = 9
TANK_DIAMETER = 80.0
TANK_HEIGHT   = 20.0

# ============================================================
# 2. PHYSICS
# ============================================================
def api_to_sg(api): return 141.5 / (api + 131.5)
def sg_to_api(sg):  return 141.5 / sg - 131.5

def settling_velocity(d_m, rho_oil, rho_water=1000.0, mu_pas=0.01):
    return (rho_water - rho_oil) * d_m**2 * 9.81 / (18 * mu_pas)

def settling_time(depth_m, d_m, rho_oil, mu_pas):
    v = settling_velocity(d_m, rho_oil, mu_pas=mu_pas)
    return depth_m / v if v > 0 else float("inf")

def energy_dissipation(v_ms, D_m, f=0.02):
    return f * v_ms**3 / (2 * D_m)

def kolmogorov_length(nu_m2s, eps_wkg):
    return (nu_m2s**3 / eps_wkg) ** 0.25

def crude_viscosity_Pas(name, temp_C=20.0):
    c = CRUDES[name]
    rho = c["sg"] * 1000.0
    return c["visc_20"] * 1e-3 * (rho / 1000.0) if temp_C == 20 else \
           c["visc_20"] * 1e-3 * (rho / 1000.0) * (1 - 0.02 * (temp_C - 20))

def blend_cii(fractions, names):
    S  = sum(fractions[i] * CRUDES[n]["sara"]["S"]  for i, n in enumerate(names))
    A  = sum(fractions[i] * CRUDES[n]["sara"]["A"]  for i, n in enumerate(names))
    R  = sum(fractions[i] * CRUDES[n]["sara"]["R"]  for i, n in enumerate(names))
    As = sum(fractions[i] * CRUDES[n]["sara"]["As"] for i, n in enumerate(names))
    return (S + As) / (R + A)

# ============================================================
# 3. BLEND OPTIMIZER
# ============================================================
def optimize_blend(target_api, names, cii_target=0.7):
    target_sg = api_to_sg(target_api)
    sgs = np.array([CRUDES[n]["sg"] for n in names])
    n = len(names)

    def objective(x):
        return abs(blend_cii(x, names) - cii_target)

    cons = (
        {"type": "eq", "fun": lambda x: np.sum(x) - 1.0},
        {"type": "eq", "fun": lambda x: np.dot(x, sgs) - target_sg},
    )
    bounds = [(0.0, 1.0)] * n
    x0 = np.ones(n) / n
    res = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=cons)
    if not res.success:
        return None
    x = res.x
    return x, np.dot(x, sgs), sg_to_api(np.dot(x, sgs)), blend_cii(x, names)

# ============================================================
# 4. TANK SCHEDULER
# ============================================================
def allocate_tanks(crude_loads, num_tanks=NUM_TANKS):
    """
    Role-based allocation.
    crude_loads: dict {crude_name: volume_m3}
    Returns dict with allocated tank roles.
    """
    roles = ["receiving", "receiving", "settling", "settling",
             "blending", "blending", "dispatch", "cleaning", "standby"]
    schedule = {f"Tank-{i+1}": roles[i] for i in range(num_tanks)}

    assign = []
    for crude, vol in crude_loads.items():
        n_tanks_needed = int(np.ceil(vol / WORKING_CAP))
        for _ in range(n_tanks_needed):
            assign.append(crude)
    return schedule, assign

# ============================================================
# 5. SCENARIO COMPARISON
# ============================================================
def scenario_compare():
    print("=" * 68)
    print(" NINE-TANK CRUDE STORAGE — SCENARIO COMPARISON")
    print("=" * 68)

    # --- 5.1 settling time per crude at various droplet sizes ---
    print("\n[1] SETTLING TIME (15 m product depth, 20 °C)\n")
    print(f"{'Crude':<16}{'50 μm':>10}{'100 μm':>10}{'150 μm':>10}{'200 μm':>10}")
    for name in CRUDES:
        rho = CRUDES[name]["sg"] * 1000.0
        mu  = crude_viscosity_Pas(name)
        row = []
        for d_um in (50, 100, 150, 200):
            t = settling_time(15.0, d_um * 1e-6, rho, mu)
            row.append(f"{t/3600:>8.1f}h")
        print(f"{name:<16}" + "".join(f"{v:>10}" for v in row))

    # --- 5.2 energy dissipation ---
    print("\n[2] INLET ENERGY DISSIPATION (0.5 m pipe)\n")
    eps_A = energy_dissipation(3.0, 0.5)
    eps_B = energy_dissipation(1.0, 0.5)
    print(f"  Scenario A (3.0 m/s): {eps_A:.4f} W/kg")
    print(f"  Scenario B (1.0 m/s): {eps_B:.4f} W/kg")
    print(f"  Reduction:            {(1 - eps_B/eps_A)*100:.1f}%")

    # --- 5.3 energy budget per tank ---
    mass = WORKING_CAP * 850.0 * 0.9  # approximate
    E_A_recv = eps_A * mass * 60 * 3600
    E_B_recv = eps_B * mass * 60 * 3600
    E_A_mix  = 500_000 * 8 * 3600
    E_B_mix  = 200_000 * 2 * 3600
    tot_A = (E_A_recv + E_A_mix) / 1e9
    tot_B = (E_B_recv + E_B_mix) / 1e9
    print(f"\n[3] ENERGY PER TANK PER CYCLE\n")
    print(f"  Scenario A: {tot_A:.2f} GJ")
    print(f"  Scenario B: {tot_B:.2f} GJ")
    print(f"  Savings:    {(1 - tot_B/tot_A)*100:.1f}%")

    # --- 5.4 blending optimization ---
    print("\n[4] BLEND OPTIMIZATION (minimum CII, target API)\n")
    names = list(CRUDES.keys())
    for api in (30, 28, 26, 24):
        res = optimize_blend(api, names)
        if res is None:
            print(f"  Target {api} API: no feasible blend")
            continue
        x, sg, actual_api, cii = res
        tag = "Stable" if cii < 0.7 else "Borderline" if cii < 0.9 else "Unstable"
        print(f"  Target {api} API → achieved {actual_api:.2f} API | CII={cii:.3f} ({tag})")
        for i, n in enumerate(names):
            print(f"      {n:<16}: {x[i]*100:5.1f} %")

    # --- 5.5 tank roles ---
    print("\n[5] ROLE-BASED TANK ALLOCATION\n")
    loads = {"Kirkuk": 60_000, "Basrah Medium": 120_000, "Turkish Blend": 40_000}
    schedule, assign = allocate_tanks(loads)
    for tank, role in schedule.items():
        print(f"  {tank:<10} → {role}")
    print(f"\n  Crude assignments: {assign}")

    return tot_A, tot_B

# ============================================================
# 6. 3D VISUALIZATION
# ============================================================
def make_3d(tank_state, filename="nine_tank_3d_visualization.html"):
    colors = {
        "Kirkuk":        "rgba(200,110, 50,0.75)",
        "Basrah Medium": "rgba( 70,140,200,0.75)",
        "Turkish Blend": "rgba( 90, 40, 40,0.85)",
        "Water":         "rgba( 40,110,220,0.70)",
        "Empty":         "rgba(220,220,220,0.15)",
    }
    fig = go.Figure()
    for i, t in enumerate(tank_state):
        r, c = divmod(i, 3)
        xc = c * TANK_DIAMETER * 1.6 + TANK_DIAMETER
        yc = r * TANK_DIAMETER * 1.6 + TANK_DIAMETER
        theta = np.linspace(0, 2*np.pi, 60)

        # shell
        z = np.linspace(0, TANK_HEIGHT, 8)
        T, Z = np.meshgrid(theta, z)
        fig.add_trace(go.Surface(
            x=xc + TANK_DIAMETER/2*np.cos(T),
            y=yc + TANK_DIAMETER/2*np.sin(T),
            z=Z, opacity=0.08, showscale=False,
            colorscale=[[0,"#999"],[1,"#999"]],
            name=f"Tank-{i+1} shell"))

        # water
        wl = t.get("water", 0.0)
        if wl > 0.1:
            zw = np.linspace(0, wl, 4)
            Tw, Zw = np.meshgrid(theta, zw)
            fig.add_trace(go.Surface(
                x=xc + (TANK_DIAMETER/2-0.4)*np.cos(Tw),
                y=yc + (TANK_DIAMETER/2-0.4)*np.sin(Tw),
                z=Zw, opacity=0.9, showscale=False,
                colorscale=[[0, colors["Water"]],[1, colors["Water"]]],
                name=f"Tank-{i+1} water"))

        # crude
        lvl = t["level"]
        crude = t["crude"]
        if lvl > wl + 0.1:
            zc = np.linspace(wl, lvl, 8)
            Tc, Zc = np.meshgrid(theta, zc)
            fig.add_trace(go.Surface(
                x=xc + (TANK_DIAMETER/2-0.4)*np.cos(Tc),
                y=yc + (TANK_DIAMETER/2-0.4)*np.sin(Tc),
                z=Zc, opacity=0.85, showscale=False,
                colorscale=[[0, colors[crude]],[1, colors[crude]]],
                name=f"Tank-{i+1} {crude}"))

        # label
        fig.add_trace(go.Scatter3d(
            x=[xc], y=[yc], z=[TANK_HEIGHT + 2.5],
            mode="text",
            text=[f"Tank-{i+1}<br>{crude}"],
            textfont=dict(size=11, color="black"),
            showlegend=False))

    fig.update_layout(
        title="Nine-Tank Crude Terminal — 3D State View",
        scene=dict(
            xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Height (m)",
            aspectmode="data",
            camera=dict(eye=dict(x=1.6, y=1.6, z=0.9))),
        width=1250, height=800, showlegend=True)
    fig.write_html(filename)
    print(f"\n3D visualization saved → {filename}")

# ============================================================
# 7. MAIN
# ============================================================
if __name__ == "__main__":
    scenario_compare()

    # Example live tank state (level m, water m)
    tank_state = [
        {"crude": "Kirkuk",         "level": 18.0, "water": 0.5},
        {"crude": "Basrah Medium",  "level": 15.0, "water": 1.2},
        {"crude": "Turkish Blend",  "level": 12.0, "water": 0.3},
        {"crude": "Kirkuk",         "level": 10.0, "water": 0.8},
        {"crude": "Basrah Medium",  "level": 19.0, "water": 2.0},
        {"crude": "Turkish Blend",  "level":  8.0, "water": 0.2},
        {"crude": "Empty",          "level":  0.0, "water": 0.0},
        {"crude": "Kirkuk",         "level": 14.0, "water": 1.5},
        {"crude": "Basrah Medium",  "level": 11.0, "water": 0.4},
    ]
    make_3d(tank_state)
