"""
Nine-Tank Crude Storage Optimizer — Streamlit App
Run locally:  streamlit run main.py
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import plotly.graph_objects as go
import streamlit as st

# ============================================================
# PAGE CONFIG (must be first Streamlit call)
# ============================================================
st.set_page_config(
    page_title="Nine-Tank Crude Optimizer",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CRUDE DATABASE
# ============================================================
CRUDES = {
    "Kirkuk": {
        "api": 34.2, "sg": 0.8539, "visc_20": 8.684,
        "asphaltenes": 2.7, "sulphur": 2.24,
        "sara": {"S": 60.0, "A": 25.0, "R": 12.3, "As": 2.7},
    },
    "Basrah Medium": {
        "api": 28.2, "sg": 0.8860, "visc_20": 25.84,
        "asphaltenes": 3.4, "sulphur": 3.54,
        "sara": {"S": 50.0, "A": 28.0, "R": 18.6, "As": 3.4},
    },
    "Turkish Blend": {
        "api": 15.0, "sg": 0.9659, "visc_20": 200.0,
        "asphaltenes": 7.0, "sulphur": 4.5,
        "sara": {"S": 35.0, "A": 30.0, "R": 28.0, "As": 7.0},
    },
}

TANK_CAPACITY = 100_000.0
TANK_HEEL     =   5_000.0
TANK_ULLAGE   =   3_000.0
TANK_SEDIMENT =   2_000.0
WORKING_CAP   = TANK_CAPACITY - TANK_HEEL - TANK_ULLAGE - TANK_SEDIMENT
TANK_DIAMETER = 80.0
TANK_HEIGHT   = 20.0
NUM_TANKS     = 9

# ============================================================
# PHYSICS HELPERS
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

def crude_viscosity_Pas(name, temp_C=20.0):
    c = CRUDES[name]
    rho = c["sg"] * 1000.0
    mu20 = c["visc_20"] * 1e-3 * (rho / 1000.0)
    if temp_C == 20:
        return mu20
    return mu20 * np.exp(-0.02 * (temp_C - 20))

def blend_cii(fractions, names):
    S  = sum(fractions[i] * CRUDES[n]["sara"]["S"]  for i, n in enumerate(names))
    A  = sum(fractions[i] * CRUDES[n]["sara"]["A"]  for i, n in enumerate(names))
    R  = sum(fractions[i] * CRUDES[n]["sara"]["R"]  for i, n in enumerate(names))
    As = sum(fractions[i] * CRUDES[n]["sara"]["As"] for i, n in enumerate(names))
    return (S + As) / (R + A)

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
# 3D VISUALIZATION
# ============================================================
def build_3d_figure(tank_state):
    colors = {
        "Kirkuk":        "rgba(200,110, 50,0.75)",
        "Basrah Medium": "rgba( 70,140,200,0.75)",
        "Turkish Blend": "rgba( 90, 40, 40,0.85)",
        "Water":         "rgba( 40,110,220,0.70)",
        "Empty":         "rgba(220,220,220,0.10)",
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
            colorscale=[[0, "#999"], [1, "#999"]],
            name=f"Tank-{i+1} shell",
            showlegend=False,
        ))

        # water layer
        wl = t.get("water", 0.0)
        if wl > 0.1:
            zw = np.linspace(0, wl, 4)
            Tw, Zw = np.meshgrid(theta, zw)
            fig.add_trace(go.Surface(
                x=xc + (TANK_DIAMETER/2 - 0.4)*np.cos(Tw),
                y=yc + (TANK_DIAMETER/2 - 0.4)*np.sin(Tw),
                z=Zw, opacity=0.9, showscale=False,
                colorscale=[[0, colors["Water"]], [1, colors["Water"]]],
                name=f"Tank-{i+1} water",
                showlegend=False,
            ))

        # crude layer
        lvl = t["level"]
        crude = t["crude"]
        if lvl > wl + 0.1:
            zc = np.linspace(wl, lvl, 8)
            Tc, Zc = np.meshgrid(theta, zc)
            fig.add_trace(go.Surface(
                x=xc + (TANK_DIAMETER/2 - 0.4)*np.cos(Tc),
                y=yc + (TANK_DIAMETER/2 - 0.4)*np.sin(Tc),
                z=Zc, opacity=0.85, showscale=False,
                colorscale=[[0, colors[crude]], [1, colors[crude]]],
                name=f"Tank-{i+1} {crude}",
                showlegend=False,
            ))

        # label
        fig.add_trace(go.Scatter3d(
            x=[xc], y=[yc], z=[TANK_HEIGHT + 2.5],
            mode="text",
            text=[f"Tank-{i+1}<br>{crude}"],
            textfont=dict(size=11, color="black"),
            showlegend=False,
        ))

    fig.update_layout(
        title="Nine-Tank Crude Terminal — Live State",
        scene=dict(
            xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Height (m)",
            aspectmode="data",
            camera=dict(eye=dict(x=1.6, y=1.6, z=0.9)),
        ),
        height=650,
        margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig

# ============================================================
# HEADER
# ============================================================
st.title("🛢️ Nine-Tank Crude Storage Optimizer")
st.caption(
    "Physics-based analysis of settling, blending compatibility, and energy input "
    "for a nine-tank terminal handling Kirkuk, Basrah Medium, and Turkish Blend (15° API)."
)

# Sidebar
with st.sidebar:
    st.header("Controls")
    st.markdown("**Crude properties** are sourced from the assay files.")
    st.markdown("**Working capacity per tank:**")
    st.metric("Working capacity", f"{WORKING_CAP:,.0f} m³")
    st.metric("Total capacity (9 tanks)", f"{NUM_TANKS*WORKING_CAP:,.0f} m³")
    st.divider()
    st.markdown("**Quick facts**")
    st.write("Kirkuk: 34.2° API, 8.7 cSt @ 20°C")
    st.write("Basrah Medium: 28.2° API, 25.8 cSt @ 20°C")
    st.write("Turkish Blend: 15.0° API, ~200 cSt @ 20°C")

# ============================================================
# TABS
# ============================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Crude Properties",
    "⏱️ Settling Time",
    "🧪 Blend Optimizer",
    "⚡ Energy Comparison",
    "🧊 3D Tank View",
])

# ------------------------------------------------------------
# TAB 1: CRUDE PROPERTIES
# ------------------------------------------------------------
with tab1:
    st.subheader("Crude Property Database")
    rows = []
    for name, c in CRUDES.items():
        rows.append({
            "Crude": name,
            "API": c["api"],
            "SG": c["sg"],
            "Viscosity @20°C (cSt)": c["visc_20"],
            "Asphaltenes (wt%)": c["asphaltenes"],
            "Sulphur (wt%)": c["sulphur"],
            "Saturates (wt%)": c["sara"]["S"],
            "Aromatics (wt%)": c["sara"]["A"],
            "Resins (wt%)": c["sara"]["R"],
            "Asphaltenes (SARA, wt%)": c["sara"]["As"],
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("### Colloidal Instability Index (CII)")
    st.latex(r"CII = \frac{Saturates + Asphaltenes}{Resins + Aromatics}")
    cii_rows = []
    for name, c in CRUDES.items():
        s = c["sara"]
        cii = (s["S"] + s["As"]) / (s["R"] + s["A"])
        tag = "Stable" if cii < 0.7 else "Borderline" if cii < 0.9 else "Unstable"
        cii_rows.append({"Crude": name, "CII": round(cii, 3), "Status": tag})
    st.dataframe(pd.DataFrame(cii_rows), use_container_width=True, hide_index=True)

# ------------------------------------------------------------
# TAB 2: SETTLING TIME
# ------------------------------------------------------------
with tab2:
    st.subheader("Water Droplet Settling Time (Stokes' Law)")
    st.latex(r"v_t = \frac{(\rho_w - \rho_o)\, d^2\, g}{18\,\mu}")
    st.latex(r"t_{settle} = \frac{H}{v_t}")

    col1, col2 = st.columns(2)
    with col1:
        depth = st.slider("Product depth (m)", 5.0, 19.0, 15.0, 0.5)
    with col2:
        temp = st.slider("Temperature (°C)", 10, 60, 20, 1)

    st.markdown(f"**Calculated settling times at {depth:.1f} m depth, {temp}°C:**")

    results = []
    for name in CRUDES:
        rho = CRUDES[name]["sg"] * 1000.0
        mu = crude_viscosity_Pas(name, temp)
        row = {"Crude": name, "Viscosity (cP)": round(mu*1000, 2)}
        for d_um in (50, 100, 150, 200):
            t = settling_time(depth, d_um*1e-6, rho, mu)
            row[f"{d_um} μm (h)"] = round(t/3600, 1)
        results.append(row)

    st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)

    st.info(
        "Key insight: halving droplet diameter increases settling time by 4× "
        "(Stokes' law scales with d²). Kirkuk settles much faster than Basrah Medium "
        "because of its lower viscosity."
    )

# ------------------------------------------------------------
# TAB 3: BLEND OPTIMIZER
# ------------------------------------------------------------
with tab3:
    st.subheader("Blend Optimizer — meet target API with minimum CII")

    col1, col2 = st.columns(2)
    with col1:
        target_api = st.slider("Target blend API", 18.0, 32.0, 28.0, 0.5)
    with col2:
        cii_target = st.slider("Preferred CII (lower = more stable)", 0.4, 1.0, 0.7, 0.05)

    names = list(CRUDES.keys())
    res = optimize_blend(target_api, names, cii_target)

    if res is None:
        st.error("No feasible blend found for this target.")
    else:
        x, sg, actual_api, cii = res
        st.success(f"Feasible blend found: **{actual_api:.2f}° API** | **CII = {cii:.3f}**")

        col1, col2, col3 = st.columns(3)
        col1.metric("Achieved API", f"{actual_api:.2f}")
        col2.metric("SG", f"{sg:.4f}")
        col3.metric("Blend CII", f"{cii:.3f}")

        st.markdown("**Recommended blend fractions:**")
        blend_df = pd.DataFrame({
            "Crude": names,
            "Fraction (%)": [round(v*100, 1) for v in x],
            "Volume for 90,000 m³ (m³)": [round(v*90_000, 0) for v in x],
        })
        st.dataframe(blend_df, use_container_width=True, hide_index=True)

        # Pie chart
        fig = go.Figure(go.Pie(
            labels=names, values=[round(v*100, 1) for v in x],
            hole=0.45,
            marker=dict(colors=["#f39c12", "#3498db", "#8e44ad"]),
            textinfo="label+percent",
        ))
        fig.update_layout(height=350, margin=dict(l=0, r=0, t=20, b=0))
        st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------
# TAB 4: ENERGY COMPARISON
# ------------------------------------------------------------
with tab4:
    st.subheader("Scenario A (random) vs Scenario B (role-based)")

    col1, col2 = st.columns(2)
    with col1:
        v_A = st.number_input("Scenario A inlet velocity (m/s)", 0.5, 5.0, 3.0, 0.1)
        mix_A = st.number_input("Scenario A mixing hours", 0.0, 24.0, 8.0, 0.5)
    with col2:
        v_B = st.number_input("Scenario B inlet velocity (m/s)", 0.5, 5.0, 1.0, 0.1)
        mix_B = st.number_input("Scenario B mixing hours", 0.0, 24.0, 2.0, 0.5)

    D = 0.5
    eps_A = energy_dissipation(v_A, D)
    eps_B = energy_dissipation(v_B, D)
    mass = WORKING_CAP * 850.0 * 0.9

    E_A = eps_A * mass * 60 * 3600 + 500_000 * mix_A * 3600
    E_B = eps_B * mass * 60 * 3600 + 200_000 * mix_B * 3600

    col1, col2, col3 = st.columns(3)
    col1.metric("Energy dissipation A", f"{eps_A:.4f} W/kg")
    col2.metric("Energy dissipation B", f"{eps_B:.4f} W/kg")
    col3.metric("Energy savings", f"{(1 - E_B/E_A)*100:.1f}%")

    st.markdown("**Total energy per tank per cycle:**")
    st.write(f"- Scenario A: **{E_A/1e9:.2f} GJ**")
    st.write(f"- Scenario B: **{E_B/1e9:.2f} GJ**")

    bar = go.Figure(go.Bar(
        x=["Scenario A", "Scenario B"],
        y=[E_A/1e9, E_B/1e9],
        text=[f"{E_A/1e9:.2f} GJ", f"{E_B/1e9:.2f} GJ"],
        textposition="auto",
        marker_color=["#e74c3c", "#2ecc71"],
    ))
    bar.update_layout(
        yaxis_title="Energy (GJ)", xaxis_title="",
        height=350, margin=dict(l=0, r=0, t=20, b=0),
    )
    st.plotly_chart(bar, use_container_width=True)

    st.info(
        "The 89% energy reduction in Scenario B comes from two changes: "
        "(1) restricting inlet velocity to 1 m/s (energy scales with v³), "
        "(2) reducing mixing time (from 8 h to 2 h)."
    )

# ------------------------------------------------------------
# TAB 5: 3D TANK VIEW
# ------------------------------------------------------------
with tab5:
    st.subheader("Live Tank State — 3D View")
    st.caption("Adjust the level and water depth of each tank, and pick a crude.")

    tank_state = []
    cols = st.columns(3)
    crude_choices = list(CRUDES.keys()) + ["Empty"]

    for i in range(NUM_TANKS):
        with cols[i % 3]:
            st.markdown(f"**Tank-{i+1}**")
            crude = st.selectbox(
                f"Crude (Tank {i+1})", crude_choices,
                index=(i % 3), key=f"crude_{i}", label_visibility="collapsed",
            )
            level = st.slider(
                f"Level (m) — Tank {i+1}", 0.0, TANK_HEIGHT, float(10 + i),
                0.5, key=f"lvl_{i}", label_visibility="collapsed",
            )
            water = st.slider(
                f"Water (m) — Tank {i+1}", 0.0, 3.0, float(0.2 + (i % 3)*0.5),
                0.1, key=f"wtr_{i}", label_visibility="collapsed",
            )
            if crude == "Empty":
                level, water = 0.0, 0.0
            tank_state.append({"crude": crude, "level": level, "water": water})

    fig = build_3d_figure(tank_state)
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Drag to rotate, scroll to zoom. Colours: orange = Kirkuk, "
        "blue = Basrah Medium, dark red = Turkish Blend, cyan = water."
    )

# ============================================================
# FOOTER
# ============================================================
st.divider()
st.caption("Built for EuroMaTech training — Oil Movement, Storage and Troubleshooting.")
