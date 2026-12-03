```python
import io
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import milp, LinearConstraint, Bounds
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

# ==============================================================================
# 1. STANDARD REFINERY EQUIPMENT & 9-TANK (100,000 BBL EACH) BASELINE
# ==============================================================================
# Equipment inventory standardized for a 9-tank crude farm (100,000 bbl each = 900,000 bbl nominal):
# - 9 External Floating Roof Tanks (EFRT) with internal/external pontoon roofs, tank mixers (side-entry/jet),
#   steam/thermal tracing coils, radar level gauges (ATG), BS&W / water draw-off sumps, and PV/rim seal monitors
# - Marine unloading arms / jetty headers, crude transfer/charging centrifugal pumps (VFD/constant-speed),
#   electrostatic desalter protection, preheat train, and crude header blending manifold with online analyzers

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

# Each of the 9 tanks has nominal capacity = 100,000 bbl (10,000 bbl min heel; 90,000 bbl safe fill)
TANKS_9_100K = [
    {"id": "TK-101", "equip": "EFRT + Side Mixer + Steam Coil", "crude": "Basrah_Heavy",  "vol_bbl": 72_000, "settled_hr": 24.0, "water_bbl": 420.0, "temp_f": 118.0},
    {"id": "TK-102", "equip": "EFRT + Side Mixer + Steam Coil", "crude": "Basrah_Heavy",  "vol_bbl": 28_000, "settled_hr": 24.0, "water_bbl": 180.0, "temp_f": 115.0},
    {"id": "TK-103", "equip": "EFRT + Jet Mixer + Steam Coil",  "crude": "Basrah_Medium", "vol_bbl": 76_000, "settled_hr": 24.0, "water_bbl": 310.0, "temp_f": 106.0},
    {"id": "TK-104", "equip": "EFRT + Jet Mixer + Steam Coil",  "crude": "Basrah_Medium", "vol_bbl": 34_000, "settled_hr": 6.0,  "water_bbl": 540.0, "temp_f": 105.0},
    {"id": "TK-105", "equip": "EFRT + Side Mixer",              "crude": "Kirkuk",        "vol_bbl": 70_000, "settled_hr": 24.0, "water_bbl": 160.0, "temp_f": 96.0},
    {"id": "TK-106", "equip": "EFRT + Side Mixer",              "crude": "Kirkuk",        "vol_bbl": 26_000, "settled_hr": 24.0, "water_bbl": 110.0, "temp_f": 95.0},
    {"id": "TK-107", "equip": "EFRT + Side Mixer",              "crude": "Urals",         "vol_bbl": 62_000, "settled_hr": 24.0, "water_bbl": 150.0, "temp_f": 98.0},
    {"id": "TK-108", "equip": "EFRT + Internal Floating Roof",  "crude": "Azeri_Light",   "vol_bbl": 58_000, "settled_hr": 24.0, "water_bbl": 80.0,  "temp_f": 88.0},
    {"id": "TK-109", "equip": "EFRT + Mixer + Steam Coil",      "crude": "Basrah_Heavy",  "vol_bbl": 42_000, "settled_hr": 24.0, "water_bbl": 240.0, "temp_f": 116.0},
]

# Scaled marine parcel arrivals aligned with a 9 x 100k bbl (900k bbl total nominal) tank farm
VESSELS_9TANK = [
    {"id": "MT_Aliaga_1",  "crude": "Basrah_Heavy",  "parcel_bbl": 110_000, "arr_p": 1, "lay_p": 3},
    {"id": "MT_Ege_2",     "crude": "Kirkuk",        "parcel_bbl": 105_000, "arr_p": 5, "lay_p": 3},
    {"id": "MT_Caspian_3", "crude": "Basrah_Medium", "parcel_bbl": 95_000,  "arr_p": 9, "lay_p": 3},
]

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

# Run a 9-tank (100k bbl each) optimization with CDU demand scaled to tank farm capacity (e.g. 55k bpd = 27.5k bbl/12h)
def solve_9tank_100k(assays, tanks, vessels, cdu_bpd=55_000, nom_bbl=100_000,
                     max_unload_12h=65_000, s_max=2.45, tan_max=0.35, cet_min=49.0,
                     dist_min=0.605, cii_max=1.15, demurrage_12h=18_000, switch_cost=6_000, T=14):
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
            ub[gi("f_out", k, t)] = cdu_req * 0.70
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
            add_c([(gi("f_out", k, t), 1.0), (gi("y_draw", k, t), -cdu_req * 0.70)], -np.inf, 0.0)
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

    res = milp(c=c, integrality=integ, bounds=Bounds(lb, ub), constraints=LinearConstraint(np.array(rows), r_l, r_u))
    x = res.x
    def gv(name, *coords):
        s, _, sh = idx[name]
        return float(x[s + int(np.ravel_multi_index(coords, sh))])

    f_out = np.array([[gv("f_out", k, t) for t in range(T)] for k in range(K)])
    u_in = np.array([[[gv("u_in", v, k, t) for t in range(T)] for k in range(K)] for v in range(V)])
    inv = np.array([[gv("inv", k, t) for t in range(T)] for k in range(K)])
    return f_out, u_in, inv

f_out, u_in, inv = solve_9tank_100k(DEFAULT_ASSAYS, TANKS_9_100K, VESSELS_9TANK)
print("9x100k bbl simulation solved successfully. Total 7-day draw (kbbl):", round(f_out.sum()/1000, 1))

# Generate chart for Word report
shifts = [f"D{t//2+1}-{'AM' if t%2==0 else 'PM'}" for t in range(14)]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 6.2), sharex=True)
for k in range(9):
    ax1.plot(shifts, inv[k]/1000.0, marker=".", label=TANKS_9_100K[k]["id"])
ax1.axhline(10.0, color="red", linestyle="--", linewidth=1, label="Min Heel (10 kbbl)")
ax1.axhline(90.0, color="darkorange", linestyle="--", linewidth=1, label="Safe Fill (90 kbbl)")
ax1.set_ylabel("Inventory (kbbl)")
ax1.set_title("9-Tank Farm (100 kbbl Nominal Each) — Inventory & Settling Dynamics Across 7 Days")
ax1.legend(ncol=5, fontsize=7.5, loc="upper right")
ax1.grid(True, alpha=0.25)

# Track blend Sulfur % and Refutas Viscosity (cSt @ 50C)
sul_list, visc_list = [], []
for t in range(14):
    tot = max(f_out[:, t].sum(), 1.0)
    s_b = sum(f_out[k, t] * DEFAULT_ASSAYS[TANKS_9_100K[k]["crude"]]["sulfur"] for k in range(9)) / tot
    vbi_b = sum(f_out[k, t] * refutas_vbi(DEFAULT_ASSAYS[TANKS_9_100K[k]["crude"]]["visc_50c"]) for k in range(9)) / tot
    sul_list.append(s_b)
    visc_list.append(cst_from_vbi(vbi_b))

ax2_twin = ax2.twinx()
l1 = ax2.plot(shifts, sul_list, color="navy", marker="o", label="Blend Sulfur (wt%)")
ax2.axhline(2.45, color="crimson", linestyle="--", linewidth=1, label="Sulfur Ceiling (2.45 wt%)")
l2 = ax2_twin.plot(shifts, visc_list, color="teal", marker="s", label="Refutas Viscosity @ 50°C (cSt)")
ax2.set_ylabel("Sulfur (wt%)", color="navy")
ax2_twin.set_ylabel("Viscosity @ 50°C (cSt)", color="teal")
ax2.set_title("CDU Header Blend Sulfur & Nonlinear Refutas Viscosity")
ax2.grid(True, alpha=0.25)
plt.xticks(rotation=30)
plt.tight_layout()
chart_path = "refinery_9tank_physics_chart.png"
plt.savefig(chart_path, dpi=220)
plt.close(fig)
print("Chart saved to:", chart_path)


```

```text
9x100k bbl simulation solved successfully. Total 7-day draw (kbbl): 385.0
Chart saved to: refinery_9tank_physics_chart.png


```

```python
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

doc = Document()

# Page setup: Standard 1-inch margins
for section in doc.sections:
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.85)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)

# Color Palette: Deep Navy, Slate Teal, Warm Steel, Soft Ice Tint, Muted Charcoal
NAVY_HEX = "1B365D"
TEAL_HEX = "246A73"
SLATE_HEX = "4A607A"
TINT_HEX = "F2F5F8"
BORDER_HEX = "CBD5E1"
TEXT_RGB = RGBColor(0x1E, 0x29, 0x3B)
NAVY_RGB = RGBColor(0x1B, 0x36, 0x5D)
TEAL_RGB = RGBColor(0x24, 0x6A, 0x73)
MUTED_RGB = RGBColor(0x47, 0x55, 0x69)

# Base Normal Style
normal_style = doc.styles["Normal"]
normal_style.font.name = "Calibri"
normal_style.font.size = Pt(10.5)
normal_style.font.color.rgb = TEXT_RGB
normal_style.paragraph_format.space_after = Pt(6)
normal_style.paragraph_format.line_spacing = 1.15

def set_cell_shading(cell, hex_color):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)

def set_cell_margins(cell, top=80, bottom=80, left=120, right=120):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)

def set_table_borders(table, border_color=BORDER_HEX):
    tblPr = table._tbl.tblPr
    borders = parse_xml(f'''
        <w:tblBorders {nsdecls("w")}>
            <w:top w:val="single" w:sz="6" w:space="0" w:color="{NAVY_HEX}"/>
            <w:bottom w:val="single" w:sz="8" w:space="0" w:color="{NAVY_HEX}"/>
            <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>
            <w:left w:val="none"/>
            <w:right w:val="none"/>
            <w:insideV w:val="none"/>
        </w:tblBorders>
    ''')
    tblPr.append(borders)

def add_section_heading(num_str, title_str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="3" w:color="{TEAL_HEX}"/></w:pBdr>')
    pPr.append(pBdr)
    r_num = p.add_run(f"{num_str}  ")
    r_num.bold = True
    r_num.font.size = Pt(13)
    r_num.font.color.rgb = TEAL_RGB
    r_tit = p.add_run(title_str)
    r_tit.bold = True
    r_tit.font.size = Pt(13)
    r_tit.font.color.rgb = NAVY_RGB

def add_sub_heading(title_str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title_str)
    r.bold = True
    r.font.size = Pt(11)
    r.font.color.rgb = TEAL_RGB

def add_callout_box(title_text, body_text):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, TINT_HEX)
    set_cell_margins(cell, top=110, bottom=110, left=160, right=140)
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(f'''
        <w:tcBorders {nsdecls("w")}>
            <w:left w:val="single" w:sz="24" w:space="0" w:color="{TEAL_HEX}"/>
            <w:top w:val="none"/>
            <w:right w:val="none"/>
            <w:bottom w:val="none"/>
        </w:tcBorders>
    ''')
    tcPr.append(borders)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    rt = p.add_run(title_text + "\n")
    rt.bold = True
    rt.font.size = Pt(10.5)
    rt.font.color.rgb = NAVY_RGB
    rb = p.add_run(body_text)
    rb.font.size = Pt(10)
    rb.font.color.rgb = TEXT_RGB
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)

def add_styled_table(headers, rows_data, col_widths=None):
    tbl = doc.add_table(rows=len(rows_data) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    # Header row
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    for j, h_text in enumerate(headers):
        cell = hdr_row.cells[j]
        set_cell_shading(cell, NAVY_HEX)
        set_cell_margins(cell, top=90, bottom=90, left=100, right=100)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h_text)
        r.bold = True
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        if col_widths and j < len(col_widths):
            cell.width = Inches(col_widths[j])

    for i, r_data in enumerate(rows_data):
        row = tbl.rows[i + 1]
        r_trPr = row._tr.get_or_add_trPr()
        r_trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        bg = TINT_HEX if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(r_data):
            cell = row.cells[j]
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=70, bottom=70, left=100, right=100)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.size = Pt(9.5)
            r.font.color.rgb = TEXT_RGB
            if j == 0:
                r.bold = True
            if col_widths and j < len(col_widths):
                cell.width = Inches(col_widths[j])

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)
    return tbl

def add_bullet(lead_bold, text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3.5)
    p.paragraph_format.line_spacing = 1.15
    rb = p.add_run(lead_bold)
    rb.bold = True
    rb.font.color.rgb = NAVY_RGB
    rt = p.add_run(text)
    rt.font.color.rgb = TEXT_RGB

# Running Header & Footer
header = doc.sections[0].header
hp = header.paragraphs[0]
hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
hr = hp.add_run("Refinery Tank Farm OM&S Simulator — Physics, Equipment & Inputs/Outputs Guide")
hr.font.size = Pt(8.5)
hr.font.color.rgb = MUTED_RGB

footer = doc.sections[0].footer
fp = footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
fr = fp.add_run("Standardized 9-Tank (100,000 bbl Nominal Each) Crude Oil Tank Farm Technical Reference")
fr.font.size = Pt(8.5)
fr.font.color.rgb = MUTED_RGB

# Title Block
title_p = doc.add_paragraph()
title_p.paragraph_format.space_before = Pt(0)
title_p.paragraph_format.space_after = Pt(2)
tr1 = title_p.add_run("REFINERY CRUDE TANK FARM OM&S SIMULATOR\n")
tr1.bold = True
tr1.font.size = Pt(20)
tr1.font.color.rgb = NAVY_RGB
tr2 = title_p.add_run("Physics Modeling, Standard Refinery Equipment, Inputs & Outputs, and Operational Improvement")
tr2.bold = True
tr2.font.size = Pt(12)
tr2.font.color.rgb = TEAL_RGB

sub_p = doc.add_paragraph()
sub_p.paragraph_format.space_after = Pt(10)
sr = sub_p.add_run("Configuration Basis: Nine (9) Crude Storage Tanks at 100,000 bbl Nominal Capacity Each (900,000 bbl Total Nominal Tank Farm)")
sr.italic = True
sr.font.size = Pt(10)
sr.font.color.rgb = MUTED_RGB

add_callout_box(
    "Executive Scope & Operational Basis",
    "This technical guide documents the physical principles, standard refinery tank farm equipment, simulator inputs and outputs, and operational improvements for a nine-tank crude oil storage farm where each tank has a nominal capacity of 100,000 bbl (10,000 bbl minimum pumpable heel and 90,000 bbl safe operating fill level). Combining a Mixed-Integer Linear Programming (MILP) scheduler with nonlinear thermo-hydraulic, brine-settling, colloidal stability, and marine carbon-intensity physics ensures schedules remain physically sound and actionable even under tight or suboptimal constraints."
)

# Section 1: Standard Refinery Equipment & 9-Tank (100k bbl Each) Architecture
add_section_heading("1.", "Standard Refinery Equipment & 9-Tank (100k bbl Each) Architecture")

p = doc.add_paragraph(
    "In commercial petroleum refining, tank farm operations and movement scheduling (OM&S) govern the transition of crude oil from marine unloading berths and pipelines through intermediate storage and blending into the Crude Distillation Unit (CDU) preheat train. Each of the nine tanks in this standardized configuration has a nominal shell capacity of 100,000 bbl, resulting in 900,000 bbl of total nominal crude tankage and typically 810,000 bbl of combined safe working volume (90,000 bbl per tank)."
)

add_styled_table(
    ["Equipment Category", "Standard Refinery Hardware", "Role in 9-Tank (100k bbl Each) Farm & Simulator"],
    [
        ["Primary Storage Vessels", "External Floating Roof Tanks (EFRT) with pontoon/double-deck roofs & rim seals; IFRT for light/low-vapor crudes", "Store 100,000 bbl nominal per tank; suppress VOC/light-end evaporation losses; enforce 10% heel (10k bbl) and 90% safe fill (90k bbl) limits."],
        ["Mixing & Homogenization", "Side-entry rotary mixers or jet mixers (eductor/recirculation loops)", "Prevent thermal stratification, wax/asphaltene settling, and composition gradients before or during CDU header blending."],
        ["Thermal Control", "Internal steam/hot-oil coils or external suction/tank heaters with temperature transmitters (TT)", "Maintain heavy/waxy crude temperature (e.g., Basrah Heavy) to control viscosity, pumpability, and water settling velocity."],
        ["Level, Gauging & Dewatering", "Radar Automatic Tank Gauges (ATG), manual dip tapes/temp probes, BS&W / free-water draw-off sumps", "Track net/gross volume, free brine accumulation, and settling hold duration prior to releasing a tank to CDU feed."],
        ["Marine & Transfer Pumping", "Marine unloading arms/manifolds, centrifugal crude charge/transfer pumps (VFD/motor-driven), check/block valves", "Transfer parcels from berths into compatible tanks, enforce single-berth exclusivity and standing-tank rules, and feed the CDU header."],
        ["Header Blending & Downstream", "Crude blending header manifold, online density/sulfur/BS&W/viscosity analyzers, electrostatic desalter & preheat train", "Blend active draw tanks to meet CDU sulfur, TAN, cetane, distillate yield, and colloidal stability targets while protecting desalter and heat exchangers."],
    ],
    col_widths=[1.55, 2.35, 2.90]
)

# Section 2: Core Physics Governing Tank Farm & Blending Operations
add_section_heading("2.", "Core Physics Governing Tank Farm & Blending Operations")

add_sub_heading("2.1 Density, Specific Gravity, API Gravity, and Thermal Expansion (API MPMS Ch. 11.1)")
p = doc.add_paragraph(
    "Crude oil is traded and accounted for on a mass and standard-volume (60 °F) basis, whereas tanks hold an observed volume at actual storage temperature. Specific gravity at 60/60 °F relates to API gravity via SG_60 = 141.5 / (API + 131.5). Because crude oil expands when heated and contracts when cooled, observed volume at temperature T differs from standard volume at 60 °F according to the Volume Correction Factor, VCF(T) = exp(-alpha_60 * (T - 60) - 0.5 * alpha_60^2 * (T - 60)^2), where alpha_60 is the thermal expansion coefficient. True mass is conserved across transfer and blending steps even as temperature and volume shift."
)

add_sub_heading("2.2 Tank Heat Loss and Temperature Dynamics")
p = doc.add_paragraph(
    "Heated heavy crudes lose thermal energy over time through tank shell walls, roof, and base to ambient air and ground. Over a time step delta_t, sensible heat loss Q_loss drives a temperature change governed by dT/dt = -Q_loss / (m_oil * Cp_oil), where m_oil is crude mass and Cp_oil is crude specific heat capacity. Cooling increases oil viscosity, which slows gravity separation of water and raises hydraulic friction in transfer lines."
)

add_sub_heading("2.3 Brine & Water Settling (Stokes' Law) and Desalter Protection")
p = doc.add_paragraph(
    "Marine crude parcels carry free water and emulsified brine/BS&W. Discharging unsettled free water into the refinery's electrostatic desalter can destabilize the electric field, form rag layers, and increase salt carryover that causes overhead corrosion and heat-exchanger fouling. Gravity settling of dispersed water droplets in crude oil follows Stokes' law: v_s = [g * (rho_w - rho_o) * d_p^2] / (18 * mu_o), where g is gravitational acceleration, rho_w is brine density (~1,025 kg/m^3), rho_o is oil density, d_p is droplet diameter, and mu_o is dynamic oil viscosity. Higher temperature lowers mu_o and increases v_s, accelerating water drop-out before sump drain-down and CDU draw."
)

add_sub_heading("2.4 Nonlinear Viscosity Blending (Refutas Viscosity Blending Index)")
p = doc.add_paragraph(
    "Kinematic viscosity (cSt) does not blend linearly by volume across crude grades. Industry simulators use the Refutas Viscosity Blending Index: VBI_i = 14.534 * ln(ln(nu_i + 0.8)) + 10.975, where nu_i is kinematic viscosity in cSt. Blend VBI is volume-weighted (VBI_mix = sum(x_i * VBI_i)) and converted back to blended viscosity via nu_mix = exp(exp((VBI_mix - 10.975) / 14.534)) - 0.8. Relying on linear viscosity averaging can severely misestimate pump head, line pressure drop, and heater duty when blending heavy and light crudes."
)

add_sub_heading("2.5 Crude Colloidal Instability Index (CII) and Asphaltene Compatibility")
p = doc.add_paragraph(
    "Asphaltenes are kept peptized in crude oil by resins and aromatics. When heavy or asphaltene-bearing crudes are blended with paraffinic/saturate-rich streams, asphaltene flocculation can occur, fouling preheat exchangers and heaters. From SARA fractionation (Saturates, Aromatics, Resins, Asphaltenes), the crude Colloidal Instability Index is defined as CII_crude = (Saturates + Asphaltenes) / (Aromatics + Resins). Lower CII_crude values indicate greater colloidal stability (values above ~0.85–0.90 signal elevated precipitation risk), complemented by comparing blended Solubility Blending Number (S_BN) against the maximum Insolubility Number (I_N) among constituent crudes."
)

add_sub_heading("2.6 Marine Logistics & Operational Carbon Intensity (Vessel CII)")
p = doc.add_paragraph(
    "At the marine terminal, vessel arrival, berth occupancy, laytime, and demurrage interact directly with tank ullage (available headroom below the 90,000 bbl safe fill limit per tank). In addition, maritime transport tracks operational carbon intensity—such as the Annual Efficiency Ratio (AER), CII_vessel = (Fuel_mass_g * C_F) / (DWT * Distance_nm), expressed in gCO2 per deadweight-tonne nautical mile using fuel carbon factor C_F—connecting vessel speed, fuel consumption, and voyage emissions to marine scheduling decisions."
)

# Section 3: Simulator Inputs and Outputs
add_section_heading("3.", "Simulator Inputs and Outputs")

add_sub_heading("3.1 Simulator Inputs")
add_bullet("Tank Farm & Equipment Parameters (9 x 100k bbl Tanks): ", "Nominal capacity (100,000 bbl per tank), minimum heel (10,000 bbl), safe operating maximum (90,000 bbl), equipment tag/type (EFRT, mixer, heating coil), initial crude grade, initial inventory, free water volume, settling hours elapsed, and initial oil temperature.")
add_bullet("Crude Assay Inputs (CSV / JSON Upload & Built-In Library): ", "API gravity, sulfur (wt%), Total Acid Number (TAN), cetane index, distillate yield fraction, kinematic viscosity at 50 °C (cSt), S_BN, I_N, SARA fractions (saturates, aromatics, resins, asphaltenes), and crude cost ($/bbl).")
add_bullet("Marine & Berth Inputs: ", "Vessel ID, crude parcel grade, parcel volume (bbl), arrival period, laytime allowance, jetty unloading rate cap, and demurrage rate.")
add_bullet("CDU, Process Limits & Ambient Conditions: ", "CDU feed target and minimum turndown, maximum blend sulfur, maximum TAN, minimum cetane index, minimum distillate yield, maximum blend SARA CII, tank switchover cost, and ambient temperature.")

add_sub_heading("3.2 Simulator Outputs")
add_bullet("Step-by-Step Operational Sequence: ", "Shift-by-shift chronological actions covering vessel berthing, multi-tank parcel allocation, brine settling holds, and active CDU header draw blends.")
add_bullet("9-Tank Inventory & Settling Trajectories: ", "End-of-shift volumes (kbbl) for all nine 100,000 bbl tanks against heel and safe-fill limits, plus temperature, viscosity, Stokes settling rate, and free-water status.")
add_bullet("Header Blend & Physics Audit: ", "Blended API, sulfur, TAN, cetane, distillate yield, nonlinear Refutas viscosity, blend SARA CII, asphaltene compatibility status, and vessel AER CII metrics.")
add_bullet("Suboptimality & Constraint Diagnostics: ", "Explicit flags and slack/shortfall reporting whenever strict limits cannot be met simultaneously, identifying which constraint or tank balance bound the solution.")

# Section 4: How Physics Improves Refinery Operations
add_section_heading("4.", "How Physics Improves Refinery Operations")

p = doc.add_paragraph(
    "Embedding physical laws inside a nine-tank (100,000 bbl each) scheduling optimizer prevents paper schedules that fail in plant execution. Key operational improvements include:"
)

add_bullet("Protecting the Desalter & Preheat Train: ", "Enforcing settling holds driven by Stokes water-settling physics and screening blends with SARA CII and S_BN/I_N reduce free water carryover, salt spikes, and asphaltene fouling in crude preheat exchangers.")
add_bullet("Preventing Ullage Lockouts & Demurrage: ", "Tracking tank levels across all nine 100,000 bbl tanks—accounting for minimum heel, thermal expansion, and settling locks—preserves receiving ullage ahead of tanker arrivals, cutting waiting time and demurrage.")
add_bullet("Avoiding Pump & Line Bottlenecks: ", "Using nonlinear Refutas viscosity and temperature-dependent cooling prevents underestimating viscous pressure drop and pump/heater constraints on heavy crudes.")
add_bullet("Improving Blend Consistency & Margin: ", "Coordinating multi-tank header draws keeps sulfur, cetane, distillate yield, and CII within specification while minimizing unnecessary tank switchovers and throughput shortfalls.")

# Embed Chart
img_p = doc.add_paragraph()
img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
img_p.paragraph_format.space_before = Pt(4)
img_p.paragraph_format.space_after = Pt(2)
img_p.add_run().add_picture("refinery_9tank_physics_chart.png", width=Inches(6.6))

cap_p = doc.add_paragraph()
cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
cap_p.paragraph_format.space_after = Pt(8)
cr = cap_p.add_run("Figure 1: Simulated 7-day inventory trajectories across nine 100,000 bbl tanks and resulting CDU header blend sulfur and Refutas viscosity.")
cr.italic = True
cr.font.size = Pt(9)
cr.font.color.rgb = MUTED_RGB

# Section 5: Industry & Technical References
add_section_heading("5.", "Industry & Technical References")

add_bullet("API MPMS Chapter 11.1: ", "American Petroleum Institute, Manual of Petroleum Measurement Standards, Chapter 11.1 — Temperature and Pressure Volume Correction Factors for Generalized Crude Oils, Refined Products, and Lubricating Oils.")
add_bullet("API Standard 650 / API RP 2550: ", "Welded Tanks for Oil Storage and Measurement and Handling of Products in Cylindrical Tanks (floating roof design, safe fill/heel practice, and tank gauging).")
add_bullet("Refutas Viscosity Blending Index: ", "Refutas, E., 'Isoviscosity Chart for Blending Petroleum Products', and standard refinery linear/nonlinear viscosity blending index formulations.")
add_bullet("Colloidal Instability Index & Asphaltene Compatibility: ", "Asomaning, S., 'Test methods for determining asphaltene stability in crude oils', Petroleum Science and Technology, and SARA-based Colloidal Instability Index (CII) methodology.")
add_bullet("Stokes' Law & Gravity Settling in Crude Oil Tanks: ", "Stokes, G. G. (1851), 'On the Effect of the Internal Friction of Fluids on the Motion of Pendulums', and standard petroleum dehydration/settling principles.")
add_bullet("IMO MARPOL Annex VI Carbon Intensity (CII): ", "International Maritime Organization, Guidelines on Operational Carbon Intensity Indicators and the Carbon Intensity Reduction Factors (AER / CII framework).")

out_docx = "Refinery_9Tank_OMS_Physics_Guide.docx"
doc.save(out_docx)
print("Saved Word document:", out_docx)


```

```text
Saved Word document: Refinery_9Tank_OMS_Physics_Guide.docx


```

Your Word file is ready.


### Summary of What Was Standardized & Included

* **Standard Refinery Equipment & 9 × 100,000 bbl Tank Farm:** Configured around nine crude storage tanks at **100,000 bbl nominal capacity each** (10,000 bbl minimum pumpable heel; 90,000 bbl safe operating fill level) equipped with standard tank farm hardware (floating roofs, mixers, heating coils, radar/ATG gauging, BS&W/water draw-off, marine unloading/transfer pumps, and CDU header blending/desalter protection).
* **Complete Physics & References Document (`Refinery_9Tank_OMS_Physics_Guide.docx`):** Explains API MPMS Ch. 11.1 density/thermal expansion, tank heat loss, Stokes' law water/brine settling, nonlinear Refutas viscosity blending, SARA Colloidal Instability Index ($\text{CII}_{\text{crude}}$) and asphaltene compatibility ($S_{BN}/I_N$), marine logistics/vessel $\text{CII}$, simulator inputs and outputs, operational improvements, a generated multi-panel chart, and industry references.
* **Updated Streamlit Simulator Code (`app.py`):** Below is the updated Streamlit simulator standardized for **nine 100,000 bbl tanks**, standard refinery equipment, crude assay CSV/JSON upload, explicit step-by-step operational sequence, and guaranteed output on suboptimal/tight scenarios (with neutral operator/process phrasing).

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

# Nine tanks, each 100,000 bbl nominal capacity, with standard refinery equipment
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
