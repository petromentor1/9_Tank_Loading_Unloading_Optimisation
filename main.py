"""Nine-Tank Crude Farm Assay Optimizer & Scheduler.

Run with: streamlit run main.py
Install dependencies with: pip install -r requirements.txt
"""
from __future__ import annotations

from copy import deepcopy
from io import BytesIO
import math
from math import ceil, exp, isfinite, log
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.optimize import Bounds, LinearConstraint, milp
import streamlit as st

try:
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor
    DOCX_AVAILABLE = True
except Exception:
    DOCX_AVAILABLE = False

EPS = 1e-6

# -----------------------------------------------------------------------------
# DEFAULT CRUDE DATABASE (CALIBRATED DIRECTLY TO REAL BP ASSAYS + SWEET TRIM)
# -----------------------------------------------------------------------------
DEFAULT_CRUDES: Dict[str, Dict[str, Any]] = {
    "Kirkuk": {
        "api": 34.2,
        "sg": 0.8534,
        "visc_20": 8.684,
        "visc_temp_c": 20.0,
        "asphaltenes": 2.7,
        "sulphur": 2.24,
        "tan": 0.08,
        "pour_point": -57.0,
        "vanadium": 31.0,
        "nickel": 11.0,
        "crude_price_usd_t": 545.0,
        "yields_wt": {
            "naphtha": 19.50,   # Gas + Light Distillate to 149C (1.4 + 18.1)
            "kero": 15.25,      # Kerosene 149 - 232C
            "gasoil": 23.50,    # Gas Oil 232 - 369C
            "vgo": 24.35,       # VGO 369 - 550C
            "resid": 17.40,     # Residue > 550C
        },
        "sara": {"S": 58.0, "A": 26.0, "R": 13.3, "As": 2.7},
        "sara_source": "BP Assay M15KIR1m2 (Kirkuk)",
        "settle_override_h": None,
    },
    "Basrah Medium": {
        "api": 28.2,
        "sg": 0.8855,
        "visc_20": 25.84,
        "visc_temp_c": 20.0,
        "asphaltenes": 3.4,
        "sulphur": 3.54,
        "tan": 0.16,
        "pour_point": -51.0,
        "vanadium": 53.0,
        "nickel": 16.0,
        "crude_price_usd_t": 512.0,
        "yields_wt": {
            "naphtha": 14.70,   # Gas + Light Distillate to 149C (1.75 + 12.95)
            "kero": 11.70,      # Kerosene 149 - 232C
            "gasoil": 20.95,    # Gas Oil 232 - 369C
            "vgo": 27.05,       # VGO 369 - 550C
            "resid": 25.60,     # Residue > 550C
        },
        "sara": {"S": 48.0, "A": 28.0, "R": 20.6, "As": 3.4},
        "sara_source": "BP Assay MM24BME1 (Basrah Medium)",
        "settle_override_h": None,
    },
    "Saharan Blend (Sweet Trim)": {
        "api": 44.5,
        "sg": 0.8040,
        "visc_20": 3.40,
        "visc_temp_c": 20.0,
        "asphaltenes": 0.25,
        "sulphur": 0.12,
        "tan": 0.04,
        "pour_point": -39.0,
        "vanadium": 2.0,
        "nickel": 1.5,
        "crude_price_usd_t": 595.0,
        "yields_wt": {
            "naphtha": 31.00,
            "kero": 21.00,
            "gasoil": 26.50,
            "vgo": 15.50,
            "resid": 6.00,
        },
        "sara": {"S": 66.0, "A": 23.0, "R": 10.75, "As": 0.25},
        "sara_source": "Reference Light Sweet Crude Assay",
        "settle_override_h": None,
    },
    "Arab Heavy (Optional 4th Crude)": {
        "api": 27.4,
        "sg": 0.8905,
        "visc_20": 38.5,
        "visc_temp_c": 20.0,
        "asphaltenes": 4.8,
        "sulphur": 2.85,
        "tan": 0.12,
        "pour_point": -36.0,
        "vanadium": 68.0,
        "nickel": 21.0,
        "crude_price_usd_t": 498.0,
        "yields_wt": {
            "naphtha": 13.50,
            "kero": 10.80,
            "gasoil": 19.20,
            "vgo": 26.50,
            "resid": 30.00,
        },
        "sara": {"S": 44.0, "A": 29.0, "R": 22.2, "As": 4.8},
        "sara_source": "Reference Heavy Sour Crude Assay",
        "settle_override_h": None,
    },
}

STATUS_ORDER = ["empty", "receiving", "settling", "ready", "blending", "discharging", "cleaning"]


# -----------------------------------------------------------------------------
# PHYSICAL & ASSAY CALCULATIONS
# -----------------------------------------------------------------------------
def api_to_sg(api: float) -> float:
    api = float(api)
    if api <= -131.5:
        raise ValueError("API gravity must be greater than -131.5.")
    return 141.5 / (api + 131.5)


def sg_to_api(sg: float) -> float:
    sg = float(sg)
    if sg <= 0:
        raise ValueError("Specific gravity must be positive.")
    return 141.5 / sg - 131.5


def validate_crude_database(db: Mapping[str, Mapping[str, Any]]) -> None:
    if not db:
        raise ValueError("At least one crude must be defined.")
    for name, crude in db.items():
        if not name or not isinstance(name, str):
            raise ValueError("Every crude must have a non-empty name.")
        api = float(crude.get("api", 0))
        sg = float(crude.get("sg", api_to_sg(api)))
        visc = float(crude.get("visc_20", 0))
        if api <= -131.5 or sg <= 0 or visc <= 0:
            raise ValueError(f"{name}: API, SG and viscosity must be physically valid; viscosity must be > 0 cSt.")
        sara = crude.get("sara", {})
        missing = {"S", "A", "R", "As"} - set(sara)
        if missing:
            raise ValueError(f"{name}: SARA values are missing {', '.join(sorted(missing))}.")
        values = [float(sara[k]) for k in ("S", "A", "R", "As")]
        if any(v < 0 for v in values) or sum(values) <= 0:
            raise ValueError(f"{name}: SARA fractions must be non-negative and have a positive sum.")


def stokes_settling_hours(
    crude: Mapping[str, Any],
    depth_m: float = 15.0,
    droplet_diameter_um: float = 150.0,
    water_density_kg_m3: float = 1000.0,
) -> float:
    if depth_m <= 0 or droplet_diameter_um <= 0 or water_density_kg_m3 <= 0:
        raise ValueError("Settling depth, droplet diameter and water density must be positive.")
    sg = float(crude.get("sg", api_to_sg(float(crude["api"]))))
    visc_cst = float(crude.get("visc_20", 0.0))
    if visc_cst <= 0 or sg <= 0:
        raise ValueError("Crude viscosity and SG must be positive to calculate settling time.")
    oil_density = sg * 1000.0
    density_difference = water_density_kg_m3 - oil_density
    if density_difference <= 0:
        return float("inf")
    dynamic_viscosity_pa_s = visc_cst * sg * 1e-3
    diameter_m = droplet_diameter_um * 1e-6
    velocity_m_s = (density_difference * diameter_m**2 * 9.81) / (18.0 * dynamic_viscosity_pa_s)
    if velocity_m_s <= 0:
        return float("inf")
    return (depth_m / velocity_m_s) / 3600.0


def required_settling_hours(
    crude: Mapping[str, Any],
    depth_m: float = 15.0,
    droplet_diameter_um: float = 150.0,
    water_density_kg_m3: float = 1000.0,
    rounding_hours: float = 6.0,
) -> float:
    override = crude.get("settle_override_h")
    raw = float(override) if override not in (None, "", 0, 0.0) else stokes_settling_hours(
        crude, depth_m, droplet_diameter_um, water_density_kg_m3
    )
    if not isfinite(raw):
        return float("inf")
    if raw < 0:
        raise ValueError("Settling time cannot be negative.")
    if rounding_hours <= 0:
        return raw
    return ceil(max(raw, EPS) / rounding_hours) * rounding_hours


def blend_properties(volumes_m3: Mapping[str, float], db: Mapping[str, Mapping[str, Any]]) -> Optional[Dict[str, float]]:
    """Calculate comprehensive blend properties: API, SG, SARA/CII, Viscosity, Sulphur, TAN, Metals & Cut Yields."""
    clean_volumes = {c: max(0.0, float(v)) for c, v in volumes_m3.items() if float(v) > EPS}
    total_volume = sum(clean_volumes.values())
    if total_volume <= EPS:
        return None

    masses = {c: clean_volumes[c] * float(db[c]["sg"]) for c in clean_volumes}
    total_mass = sum(masses.values())
    if total_mass <= EPS:
        return None
    blend_sg = total_mass / total_volume
    blend_api = sg_to_api(blend_sg)
    mass_fractions = {c: masses[c] / total_mass for c in masses}

    sara_mix: Dict[str, float] = {}
    for component in ("S", "A", "R", "As"):
        sara_mix[component] = sum(
            mass_fractions[c] * float(db[c]["sara"][component]) for c in mass_fractions
        )

    denominator = sara_mix["R"] + sara_mix["A"]
    cii = (sara_mix["S"] + sara_mix["As"]) / denominator if denominator > EPS else float("inf")
    log_visc = sum(
        mass_fractions[c] * log(max(0.01, float(db[c]["visc_20"]))) for c in mass_fractions
    )

    sulphur = sum(mass_fractions[c] * float(db[c].get("sulphur", 2.0)) for c in mass_fractions)
    tan = sum(mass_fractions[c] * float(db[c].get("tan", 0.1)) for c in mass_fractions)
    vanadium = sum(mass_fractions[c] * float(db[c].get("vanadium", 30.0)) for c in mass_fractions)
    nickel = sum(mass_fractions[c] * float(db[c].get("nickel", 10.0)) for c in mass_fractions)

    yields_blend = {}
    for cut in ("naphtha", "kero", "gasoil", "vgo", "resid"):
        yields_blend[cut] = sum(
            mass_fractions[c] * float(db[c].get("yields_wt", {}).get(cut, 20.0))
            for c in mass_fractions
        )

    return {
        "volume_m3": total_volume,
        "mass_kg": total_mass * 1000.0,
        "mass_t": total_mass,
        "sg": blend_sg,
        "api": blend_api,
        "cii": cii,
        "S": sara_mix["S"],
        "A": sara_mix["A"],
        "R": sara_mix["R"],
        "As": sara_mix["As"],
        "visc_20": exp(log_visc),
        "sulphur": sulphur,
        "tan": tan,
        "vanadium": vanadium,
        "nickel": nickel,
        "metals_ppm": vanadium + nickel,
        "yields_wt": yields_blend,
    }


def cii_status(cii: float, stable_limit: float = 0.70, unstable_limit: float = 0.90) -> Tuple[str, str]:
    if cii < stable_limit:
        return "Stable", "🟢"
    if cii < unstable_limit:
        return "Borderline", "🟡"
    return "Unstable", "🔴"


def normalize_composition(composition: Mapping[str, float], db: Mapping[str, Any], tolerance: float = 1e-4) -> Dict[str, float]:
    unknown = set(composition) - set(db)
    if unknown:
        raise ValueError(f"Unknown crude(s) in refinery composition: {', '.join(sorted(unknown))}.")
    vals = {c: float(v) for c, v in composition.items()}
    if any(v < -EPS for v in vals.values()):
        raise ValueError("Refinery mass fractions cannot be negative.")
    vals = {c: max(0.0, v) for c, v in vals.items()}
    total = sum(vals.values())
    if total <= EPS:
        raise ValueError("At least one refinery crude mass fraction must be greater than zero.")
    if abs(total - 1.0) > tolerance:
        raise ValueError(f"Refinery mass fractions must sum to 1.000; current total is {total:.4f}.")
    return {c: v / total for c, v in vals.items() if v > EPS}


def target_batch_volumes(batch_capacity_m3: float, composition: Mapping[str, float], db: Mapping[str, Any]) -> Dict[str, float]:
    if batch_capacity_m3 <= 0:
        raise ValueError("Blend batch capacity must be positive.")
    mf = normalize_composition(composition, db)
    denominator = sum(mf[c] / float(db[c]["sg"]) for c in mf)
    total_mass_t = batch_capacity_m3 / denominator
    volumes = {c: mf[c] * total_mass_t / float(db[c]["sg"]) for c in mf}
    last = next(reversed(volumes))
    volumes[last] += batch_capacity_m3 - sum(volumes.values())
    return volumes


def mixing_energy_j_kg(power_kw: float, duration_h: float, batch_mass_kg: float) -> float:
    if power_kw < 0 or duration_h < 0 or batch_mass_kg <= 0:
        raise ValueError("Mixer power and duration must be non-negative and batch mass must be positive.")
    return (float(power_kw) * 1000.0 * float(duration_h) * 3600.0) / float(batch_mass_kg)


# -----------------------------------------------------------------------------
# STAGE 1: MILP >= 3-CRUDE ASSAY BLEND OPTIMIZER
# -----------------------------------------------------------------------------
def optimize_blend_recipe(
    db: Mapping[str, Mapping[str, Any]],
    available_tonnes: Mapping[str, float],
    cdu_total_tonnes: float,
    specs: Mapping[str, Any],
    objective_mode: str = "max_margin",
    min_crudes: int = 3,
    min_share_per_crude: float = 0.10,
) -> Dict[str, Any]:
    """
    Solves a Mixed-Integer Linear Program (MILP) to determine the optimal crude blend
    recipe using AT LEAST `min_crudes` (default 3) crudes, subject to real assay constraints:
    - Sulphur (%wt) <= max_sulphur
    - Acidity / TAN (mgKOH/g) <= max_tan
    - Viscosity @ 20C (log-blended cSt) <= max_visc_20
    - Heavy Metals (V + Ni ppm) <= max_metals_ppm
    - Atmospheric/Vacuum Residue > 550C (%wt) <= max_resid_pct
    - Colloidal Instability Index (CII) <= max_cii
    - Available crude inventory + scheduled marine arrivals over the horizon
    """
    crudes = [c for c in db if float(available_tonnes.get(c, 0.0)) > EPS]
    n = len(crudes)
    if n < min_crudes:
        return {
            "status": "Infeasible",
            "reason": f"At least {min_crudes} distinct crudes with positive stock/arrivals are required; only {n} available.",
        }
    if min_crudes * min_share_per_crude > 1.0 + EPS:
        return {
            "status": "Infeasible",
            "reason": f"Minimum share ({min_share_per_crude*100:.0f}%) × {min_crudes} crudes exceeds 100%.",
        }

    cut_prices = specs.get(
        "cut_prices",
        {"naphtha": 680.0, "kero": 745.0, "gasoil": 725.0, "vgo": 565.0, "resid": 370.0},
    )

    # Decision vector x = [w_0, ..., w_{n-1}, y_0, ..., y_{n-1}]
    # w_i in [0, 1] = mass fraction of crude i
    # y_i in {0, 1} = binary indicator whether crude i is selected in the blend
    obj = np.zeros(2 * n)
    for i, c in enumerate(crudes):
        y_wt = db[c].get("yields_wt", {"naphtha": 15.0, "kero": 13.0, "gasoil": 22.0, "vgo": 25.0, "resid": 25.0})
        gross_product_val = sum((float(y_wt.get(k, 0.0)) / 100.0) * float(cut_prices[k]) for k in cut_prices)
        crude_cost = float(db[c].get("crude_price_usd_t", 530.0))
        net_margin = gross_product_val - crude_cost

        if objective_mode == "min_sulphur":
            # Minimize blend sulphur while preserving positive margin
            obj[i] = float(db[c].get("sulphur", 2.5)) * 100.0 - 0.05 * net_margin
        elif objective_mode == "max_distillate":
            # Maximize Naphtha + Kerosene + Gas Oil yield
            distillate_pct = float(y_wt.get("naphtha", 0.0)) + float(y_wt.get("kero", 0.0)) + float(y_wt.get("gasoil", 0.0))
            obj[i] = -distillate_pct
        else:
            # Default ("max_margin" or "min_demurrage"): Maximize CDU Net Margin ($/t)
            obj[i] = -net_margin

    A_rows, b_l, b_u = [], [], []

    # 1. Mass balance: sum(w_i) == 1.0
    r_sum = np.zeros(2 * n)
    r_sum[:n] = 1.0
    A_rows.append(r_sum)
    b_l.append(1.0)
    b_u.append(1.0)

    # 2. Minimum number of crudes: sum(y_i) >= min_crudes
    r_cnt = np.zeros(2 * n)
    r_cnt[n:] = 1.0
    A_rows.append(r_cnt)
    b_l.append(float(min_crudes))
    b_u.append(float(n))

    # 3. Linking & Supply Availability bounds:
    #    min_share * y_i <= w_i <= max_supply_share_i * y_i
    for i, c in enumerate(crudes):
        max_supply_share = min(1.0, float(available_tonnes[c]) / max(float(cdu_total_tonnes), 1.0))
        r_lb = np.zeros(2 * n)
        r_lb[i] = 1.0
        r_lb[n + i] = -float(min_share_per_crude)
        A_rows.append(r_lb)
        b_l.append(0.0)
        b_u.append(np.inf)

        r_ub = np.zeros(2 * n)
        r_ub[i] = 1.0
        r_ub[n + i] = -max_supply_share
        A_rows.append(r_ub)
        b_l.append(-np.inf)
        b_u.append(0.0)

    # 4. Refinery CDU Spec Constraints
    def add_upper_bound(coeffs: List[float], limit: float) -> None:
        r = np.zeros(2 * n)
        r[:n] = coeffs
        A_rows.append(r)
        b_l.append(-np.inf)
        b_u.append(float(limit))

    add_upper_bound([float(db[c].get("sulphur", 2.0)) for c in crudes], float(specs.get("max_sulphur", 2.80)))
    add_upper_bound([float(db[c].get("tan", 0.10)) for c in crudes], float(specs.get("max_tan", 0.20)))
    add_upper_bound(
        [log(max(0.05, float(db[c]["visc_20"]))) for c in crudes],
        log(max(0.1, float(specs.get("max_visc_20", 25.0)))),
    )
    add_upper_bound(
        [float(db[c].get("vanadium", 30.0)) + float(db[c].get("nickel", 10.0)) for c in crudes],
        float(specs.get("max_metals_ppm", 85.0)),
    )
    add_upper_bound(
        [float(db[c].get("yields_wt", {}).get("resid", 25.0)) for c in crudes],
        float(specs.get("max_resid_pct", 24.0)),
    )

    # 5. Linearized Colloidal Instability Index: (S + As) - cii_max * (R + A) <= 0
    cii_max = float(specs.get("max_cii", 0.70))
    cii_coeffs = [
        (float(db[c]["sara"]["S"]) + float(db[c]["sara"]["As"]))
        - cii_max * (float(db[c]["sara"]["R"]) + float(db[c]["sara"]["A"]))
        for c in crudes
    ]
    add_upper_bound(cii_coeffs, 0.0)

    integrality = np.array([0] * n + [1] * n)
    bounds = Bounds(lb=np.zeros(2 * n), ub=np.ones(2 * n))
    res = milp(
        c=obj,
        integrality=integrality,
        bounds=bounds,
        constraints=LinearConstraint(np.array(A_rows), b_l, b_u),
    )

    if not res.success or res.x is None:
        return {
            "status": "Infeasible",
            "reason": (
                "No >=3-crude blend satisfies all CDU quality limits and stock availability simultaneously. "
                "Relax max Sulphur/Residue/Viscosity limits or add light sweet cargo nominations."
            ),
        }

    raw_weights = {crudes[i]: float(res.x[i]) for i in range(n) if res.x[i] > 1e-4}
    w_sum = sum(raw_weights.values())
    recipe = {c: w / w_sum for c, w in raw_weights.items()}

    # Compute exact economic & quality metrics for the optimal blend
    gross_val_t = 0.0
    crude_cost_t = 0.0
    for c, w in recipe.items():
        y_wt = db[c].get("yields_wt", {"naphtha": 15.0, "kero": 13.0, "gasoil": 22.0, "vgo": 25.0, "resid": 25.0})
        gross_val_t += w * sum((float(y_wt.get(k, 0.0)) / 100.0) * float(cut_prices[k]) for k in cut_prices)
        crude_cost_t += w * float(db[c].get("crude_price_usd_t", 530.0))

    unit_vols = target_batch_volumes(1000.0, recipe, db)
    props = blend_properties(unit_vols, db)
    assert props is not None

    return {
        "status": "Optimal",
        "recipe": recipe,
        "active_crude_count": len(recipe),
        "gross_product_value_usd_t": gross_val_t,
        "crude_cost_usd_t": crude_cost_t,
        "net_margin_usd_t": gross_val_t - crude_cost_t,
        "blend_props": props,
    }


# -----------------------------------------------------------------------------
# STAGE 2: DYNAMIC 9-TANK OPERATIONS & MARINE UNLOADING ENGINE
# -----------------------------------------------------------------------------
def _new_tank(tank_id: int) -> Dict[str, Any]:
    return {
        "id": tank_id,
        "status": "empty",
        "volume": 0.0,
        "crude": None,
        "timer_h": 0.0,
        "settle_required_h": 0.0,
        "ready_since_h": None,
        "receiving_remaining": 0.0,
        "shipment_id": None,
        "composition": None,
        "blend_target": None,
        "blend_drawn": None,
        "blend_props": None,
        "batch_id": None,
        "mix_started": False,
        "mix_remaining_h": 0.0,
        "mix_energy_j_kg": None,
        "cii": None,
        "sediment_flag": False,
    }


def _copy_tank_snapshot(tank: Mapping[str, Any], t_h: float) -> Dict[str, Any]:
    return {
        "t": float(t_h),
        "tank": int(tank["id"]),
        "status": tank["status"],
        "volume": float(tank["volume"]),
        "crude": tank["crude"],
        "composition": dict(tank["composition"]) if tank["composition"] else None,
        "cii": tank["cii"],
        "timer_h": float(tank["timer_h"]),
        "settle_required_h": float(tank["settle_required_h"]),
        "receiving_remaining_m3": float(tank["receiving_remaining"]),
        "mix_energy_j_kg": tank["mix_energy_j_kg"],
        "sediment_flag": bool(tank["sediment_flag"]),
        "batch_id": tank["batch_id"],
        "shipment_id": tank["shipment_id"],
    }


def _clear_tank(tank: Dict[str, Any]) -> None:
    tank.update({
        "status": "empty",
        "volume": 0.0,
        "crude": None,
        "timer_h": 0.0,
        "settle_required_h": 0.0,
        "ready_since_h": None,
        "receiving_remaining": 0.0,
        "shipment_id": None,
        "composition": None,
        "blend_target": None,
        "blend_drawn": None,
        "blend_props": None,
        "batch_id": None,
        "mix_started": False,
        "mix_remaining_h": 0.0,
        "mix_energy_j_kg": None,
        "cii": None,
        "sediment_flag": False,
    })


def _normalise_arrivals(arrivals: Iterable[Mapping[str, Any]], db: Mapping[str, Any]) -> List[Dict[str, Any]]:
    clean: List[Dict[str, Any]] = []
    for i, item in enumerate(arrivals):
        crude = str(item.get("crude", "")).strip()
        if crude not in db:
            raise ValueError(f"Arrival {i + 1}: unknown crude '{crude}'.")
        volume = float(item.get("volume_m3", item.get("volume", 0.0)))
        if volume <= 0:
            raise ValueError(f"Arrival {i + 1}: cargo volume must be greater than zero.")
        eta_h = float(item["eta_hours"]) if "eta_hours" in item else float(item.get("eta_day", item.get("eta", 0.0))) * 24.0
        if eta_h < 0:
            raise ValueError(f"Arrival {i + 1}: arrival time cannot be negative.")
        clean.append({
            "id": str(item.get("id", f"CARGO-{i + 1:03d}")),
            "crude": crude,
            "volume_m3": volume,
            "remaining_to_allocate": volume,
            "eta_hours": eta_h,
            "berth_wait_h": 0.0,
            "wait_alerted": False,
        })
    return sorted(clean, key=lambda x: (x["eta_hours"], x["id"]))


def simulate(
    arrivals: Iterable[Mapping[str, Any]],
    demand: Mapping[str, Any],
    db: Mapping[str, Mapping[str, Any]],
    config: Mapping[str, Any],
    horizon_days: Optional[float] = None,
    step_hours: Optional[float] = None,
) -> Dict[str, Any]:
    """Execute the 9-tank dynamic operations schedule and log actionable operator steps."""
    validate_crude_database(db)
    rate_m3_day = float(demand.get("rate_m3_day", demand.get("rate", 0.0)))
    horizon_days = float(horizon_days if horizon_days is not None else demand.get("horizon", 60.0))
    step_hours = float(step_hours if step_hours is not None else config.get("step_hours", 1.0))
    if rate_m3_day <= 0 or horizon_days <= 0 or step_hours <= 0:
        raise ValueError("Refinery rate, planning horizon and simulation time step must be positive.")

    working_cap = float(config.get("working_cap_m3", 90000.0))
    fill_rate = float(config.get("fill_rate_m3_h", 2500.0))
    blend_rate = float(config.get("blend_rate_m3_h", 5000.0))
    discharge_rate = float(config.get("discharge_rate_m3_h", 5000.0))
    clean_h = float(config.get("clean_h", 24.0))
    mixing_power_kw = float(config.get("mixing_power_kw", 200.0))
    mixing_duration_h = float(config.get("mixing_duration_h", 2.0))
    mixing_ceiling = float(config.get("mixing_energy_ceiling_j_kg", 50.0))
    block_unstable = bool(config.get("block_unstable_blends", True))
    block_energy = bool(config.get("block_energy_overrun", True))
    unstable_threshold = float(config.get("unstable_cii_threshold", 0.90))
    depth_m = float(config.get("settling_depth_m", 15.0))
    droplet_um = float(config.get("droplet_diameter_um", 150.0))
    water_density = float(config.get("water_density_kg_m3", 1000.0))
    settling_rounding_h = float(config.get("settling_rounding_h", 6.0))
    buffer_capacity_h = float(config.get("refinery_buffer_capacity_h", 24.0))
    buffer_target_h = float(config.get("refinery_buffer_target_h", 14.0))
    initial_buffer_h = float(config.get("initial_refinery_buffer_h", 10.0))
    n_tanks = int(config.get("n_tanks", 9))

    composition = normalize_composition(demand.get("composition", {}), db)
    batch_volumes = target_batch_volumes(working_cap, composition, db)
    planned_blend_props = blend_properties(batch_volumes, db)
    assert planned_blend_props is not None
    batch_mass_kg = planned_blend_props["mass_kg"]
    planned_energy = mixing_energy_j_kg(mixing_power_kw, mixing_duration_h, batch_mass_kg)

    shipments = _normalise_arrivals(arrivals, db)
    tanks = [_new_tank(i + 1) for i in range(n_tanks)]

    opening_fraction = float(config.get("opening_inventory_fraction", 0.65))
    if bool(config.get("seed_opening_inventory", True)) and opening_fraction > EPS:
        crude_order = list(composition.keys())
        available_slots = max(0, n_tanks - 2)  # Keep 2 swing/blend/receipt vessels open initially
        slot_crudes = []
        while len(slot_crudes) < available_slots:
            for c in crude_order:
                if len(slot_crudes) < available_slots:
                    slot_crudes.append(c)
        for tank, crude_name in zip(tanks, slot_crudes):
            tank.update({
                "status": "ready",
                "volume": working_cap * opening_fraction,
                "crude": crude_name,
                "timer_h": 0.0,
                "settle_required_h": 0.0,
                "ready_since_h": 0.0,
                "shipment_id": "OPENING SETTLED STOCK",
            })

    rate_m3_h = rate_m3_day / 24.0
    buffer_capacity = buffer_capacity_h * rate_m3_h
    refinery_buffer = min(buffer_capacity, max(0.0, initial_buffer_h * rate_m3_h))
    reorder_level = min(buffer_capacity, max(0.0, buffer_target_h * rate_m3_h))

    events: List[Dict[str, Any]] = []
    batches: List[Dict[str, Any]] = []
    alerts: List[Dict[str, Any]] = []
    action_log: List[Dict[str, Any]] = []
    seen_alert_keys: set = set()

    total_demand = 0.0
    total_delivered = 0.0
    total_shortfall = 0.0
    peak_buffer = refinery_buffer
    shortfall_steps = 0
    first_shortfall_h: Optional[float] = None
    shortfall_active = False
    no_ready_wait_seen = False
    no_blend_tank_wait_seen = False
    batch_counter = 0

    def log_action(t_h: float, tank_id: int, operation: str, crude_or_blend: str, volume_m3: float, instruction: str) -> None:
        action_log.append({
            "Time (h)": round(t_h, 1),
            "Day": round(t_h / 24.0, 2),
            "Tank": f"Tank {tank_id:02d}",
            "Operation": operation,
            "Material": crude_or_blend,
            "Volume (m³)": round(volume_m3, 0),
            "Operator Action": instruction,
        })

    def add_alert(t_h: float, severity: str, category: str, message: str, key: Optional[str] = None) -> None:
        if key is not None:
            if key in seen_alert_keys:
                return
            seen_alert_keys.add(key)
        alerts.append({
            "t": float(t_h),
            "day": float(t_h) / 24.0,
            "severity": severity,
            "category": category,
            "message": message,
        })

    def assign_due_shipments(t_h: float, dt: float) -> None:
        for shipment in shipments:
            if shipment["eta_hours"] > t_h + EPS or shipment["remaining_to_allocate"] <= EPS:
                continue
            while shipment["remaining_to_allocate"] > EPS:
                empty_tanks = [tk for tk in tanks if tk["status"] == "empty"]
                blend_vessel_active = any(tk["status"] in ("blending", "discharging") for tk in tanks)
                reserve_count = (0 if blend_vessel_active else 1) if bool(config.get("reserve_empty_for_blend", True)) else 0
                allocatable = empty_tanks[: max(0, len(empty_tanks) - reserve_count)]
                if not allocatable:
                    shipment["berth_wait_h"] += dt
                    if not shipment["wait_alerted"]:
                        add_alert(
                            t_h,
                            "warning",
                            "berth_demurrage_wait",
                            f"{shipment['id']} ({shipment['crude']}, {shipment['remaining_to_allocate']:,.0f} m³) waiting at jetty for an empty tank.",
                            key=f"arrival_wait_{shipment['id']}",
                        )
                        shipment["wait_alerted"] = True
                    break
                tank = allocatable[0]
                allocated = min(working_cap, shipment["remaining_to_allocate"])
                tank.update({
                    "status": "receiving",
                    "volume": 0.0,
                    "crude": shipment["crude"],
                    "timer_h": 0.0,
                    "settle_required_h": 0.0,
                    "ready_since_h": None,
                    "receiving_remaining": allocated,
                    "shipment_id": shipment["id"],
                })
                shipment["remaining_to_allocate"] -= allocated
                log_action(
                    t_h,
                    tank["id"],
                    "1. Marine Unloading",
                    shipment["crude"],
                    allocated,
                    f"Line up jetty manifold from {shipment['id']} into Tank {tank['id']:02d} at {fill_rate:,.0f} m³/h.",
                )

    def try_start_blend(t_h: float) -> None:
        nonlocal batch_counter, no_ready_wait_seen, no_blend_tank_wait_seen
        if refinery_buffer > reorder_level + EPS:
            return
        if any(tk["status"] == "blending" for tk in tanks):
            return

        empty_tanks = [tk for tk in tanks if tk["status"] == "empty"]
        if not empty_tanks:
            if not no_blend_tank_wait_seen:
                add_alert(
                    t_h,
                    "warning",
                    "blend_capacity",
                    "Refinery buffer below trigger, waiting for an empty tank to start >=3-crude blend batch.",
                    key="no_empty_blend_tank",
                )
                no_blend_tank_wait_seen = True
            return

        ready_inventory: Dict[str, float] = {c: 0.0 for c in composition}
        for tk in tanks:
            if tk["status"] == "ready" and tk["crude"] in ready_inventory:
                ready_inventory[tk["crude"]] += float(tk["volume"])
        missing = {
            c: max(0.0, batch_volumes[c] - ready_inventory.get(c, 0.0))
            for c in batch_volumes
            if ready_inventory.get(c, 0.0) + EPS < batch_volumes[c]
        }
        if missing:
            if not no_ready_wait_seen:
                details = "; ".join(f"{c}: short {v:,.0f} m³" for c, v in missing.items())
                add_alert(
                    t_h,
                    "warning",
                    "blend_readiness",
                    "Blend held until all settled component tanks reach target volume: " + details,
                    key="insufficient_ready_inventory",
                )
                no_ready_wait_seen = True
            return
        no_ready_wait_seen = False
        no_blend_tank_wait_seen = False

        cii = planned_blend_props["cii"]
        energy = planned_energy
        if cii >= unstable_threshold and block_unstable:
            add_alert(t_h, "critical", "unstable_blend", f"Blend blocked: CII {cii:.3f} >= {unstable_threshold:.2f}.", key="blocked_unstable_blend")
            return
        if energy > mixing_ceiling + EPS and block_energy:
            add_alert(t_h, "critical", "mixing_energy", f"Blend blocked: mixing energy {energy:.1f} J/kg > {mixing_ceiling:.1f} J/kg.", key="blocked_mixing_energy")
            return

        batch_counter += 1
        tank = empty_tanks[0]
        tank.update({
            "status": "blending",
            "volume": 0.0,
            "crude": None,
            "timer_h": 0.0,
            "composition": dict(composition),
            "blend_target": dict(batch_volumes),
            "blend_drawn": {c: 0.0 for c in batch_volumes},
            "blend_props": dict(planned_blend_props),
            "batch_id": batch_counter,
            "mix_started": False,
            "mix_remaining_h": 0.0,
            "mix_energy_j_kg": energy,
            "cii": cii,
            "sediment_flag": cii >= unstable_threshold,
        })

        # Identify which source tanks will feed this blend
        draw_plan_parts = []
        for c, req_vol in batch_volumes.items():
            srcs = [f"T{s['id']:02d}" for s in tanks if s["status"] == "ready" and s["crude"] == c]
            draw_plan_parts.append(f"{req_vol:,.0f} m³ {c} ({'/'.join(srcs)})")

        log_action(
            t_h,
            tank["id"],
            "3. Multi-Crude Blending",
            f"{len(batch_volumes)}-Crude CDU Blend (Batch #{batch_counter})",
            working_cap,
            f"Charge Tank {tank['id']:02d} with " + " + ".join(draw_plan_parts) + f"; mix {mixing_duration_h:g} h.",
        )

        batches.append({
            "batch_id": batch_counter,
            "start_h": float(t_h),
            "tank": int(tank["id"]),
            "volume_m3": working_cap,
            "crude_count": len(batch_volumes),
            "composition_mass_fraction": dict(composition),
            "required_volumes_m3": dict(batch_volumes),
            "api": planned_blend_props["api"],
            "sulphur_wt_pct": planned_blend_props["sulphur"],
            "visc_20_cst": planned_blend_props["visc_20"],
            "cii": cii,
            "cii_status": cii_status(cii, unstable_limit=unstable_threshold)[0],
            "mass_kg": batch_mass_kg,
            "mixing_energy_j_kg": energy,
            "charge_complete_h": None,
            "mix_complete_h": None,
            "discharge_complete_h": None,
        })

    horizon_h = horizon_days * 24.0
    t_h = 0.0
    while t_h < horizon_h - EPS:
        dt = min(step_hours, horizon_h - t_h)
        assign_due_shipments(t_h, dt)
        try_start_blend(t_h)

        status_at_start = {int(tk["id"]): tk["status"] for tk in tanks}
        for tk in tanks:
            events.append(_copy_tank_snapshot(tk, t_h))

        # 1) Receiving -> Settling
        for tk in tanks:
            if status_at_start[tk["id"]] != "receiving":
                continue
            available_space = max(0.0, working_cap - tk["volume"])
            add = min(fill_rate * dt, available_space, tk["receiving_remaining"])
            tk["volume"] += add
            tk["receiving_remaining"] -= add
            if tk["receiving_remaining"] <= EPS or tk["volume"] >= working_cap - EPS:
                settle_h = required_settling_hours(db[tk["crude"]], depth_m, droplet_um, water_density, settling_rounding_h)
                tk["status"] = "settling"
                tk["timer_h"] = 0.0
                tk["settle_required_h"] = settle_h
                log_action(
                    t_h + dt,
                    tk["id"],
                    "2. Gravity Settling",
                    tk["crude"],
                    tk["volume"],
                    f"Isolate Tank {tk['id']:02d} for {settle_h:.0f} h BS&W settling before blend draw.",
                )
                tk["shipment_id"] = None

        # 2) Settling -> Ready
        for tk in tanks:
            if status_at_start[tk["id"]] != "settling":
                continue
            tk["timer_h"] += dt
            if tk["timer_h"] + EPS >= tk["settle_required_h"]:
                tk["status"] = "ready"
                tk["ready_since_h"] = t_h + dt
                tk["timer_h"] = tk["settle_required_h"]

        # 3) Blending -> Discharging to CDU
        for blend_tank in tanks:
            if status_at_start[blend_tank["id"]] != "blending":
                continue
            if blend_tank["mix_started"]:
                blend_tank["mix_remaining_h"] = max(0.0, blend_tank["mix_remaining_h"] - dt)
                blend_tank["timer_h"] += dt
                if blend_tank["mix_remaining_h"] <= EPS:
                    blend_tank["status"] = "discharging"
                    for batch in batches:
                        if batch["batch_id"] == blend_tank["batch_id"]:
                            batch["mix_complete_h"] = t_h + dt
                            break
                    log_action(
                        t_h + dt,
                        blend_tank["id"],
                        "4. CDU Feed Discharge",
                        f"Certified Blend #{blend_tank['batch_id']}",
                        blend_tank["volume"],
                        f"Open Tank {blend_tank['id']:02d} discharge valve to CDU charge header at {rate_m3_h:,.0f} m³/h.",
                    )
                continue

            targets = blend_tank["blend_target"] or {}
            drawn = blend_tank["blend_drawn"] or {}
            remaining_by_crude = {c: max(0.0, targets[c] - drawn.get(c, 0.0)) for c in targets}
            total_remaining = sum(remaining_by_crude.values())
            total_to_draw = min(blend_rate * dt, total_remaining)
            if total_to_draw > EPS and total_remaining > EPS:
                for crude, remaining in remaining_by_crude.items():
                    quota = total_to_draw * remaining / total_remaining
                    if quota <= EPS:
                        continue
                    source_tanks = sorted(
                        [
                            src
                            for src in tanks
                            if src["status"] == "ready"
                            and status_at_start[src["id"]] == "ready"
                            and src["crude"] == crude
                            and src["volume"] > EPS
                        ],
                        key=lambda src: (src["ready_since_h"] if src["ready_since_h"] is not None else 0.0, src["id"]),
                    )
                    for src in source_tanks:
                        take = min(float(src["volume"]), quota)
                        src["volume"] -= take
                        drawn[crude] = drawn.get(crude, 0.0) + take
                        quota -= take
                        if src["volume"] <= EPS:
                            src["volume"] = 0.0
                            src["status"] = "cleaning"
                            src["timer_h"] = 0.0
                            src["crude"] = None
                            src["ready_since_h"] = None
                            log_action(
                                t_h + dt,
                                src["id"],
                                "5. Strip & Clean",
                                "Empty Heel",
                                0.0,
                                f"Drain water bottom & clean Tank {src['id']:02d} ({clean_h:.0f} h) for next vessel arrival.",
                            )
                        if quota <= EPS:
                            break
            blend_tank["volume"] = sum(drawn.values())
            blend_tank["blend_drawn"] = drawn
            if all(drawn.get(c, 0.0) + 1e-3 >= targets[c] for c in targets):
                blend_tank["volume"] = sum(targets.values())
                blend_tank["mix_started"] = True
                blend_tank["mix_remaining_h"] = mixing_duration_h
                blend_tank["timer_h"] = 0.0
                for batch in batches:
                    if batch["batch_id"] == blend_tank["batch_id"]:
                        batch["charge_complete_h"] = t_h + dt
                        break
                if mixing_duration_h <= EPS:
                    blend_tank["status"] = "discharging"
                    for batch in batches:
                        if batch["batch_id"] == blend_tank["batch_id"]:
                            batch["mix_complete_h"] = t_h + dt
                            break

        # 4) Discharge blend tank into CDU buffer
        for tk in tanks:
            if status_at_start[tk["id"]] != "discharging" or tk["status"] != "discharging":
                continue
            free_buffer = max(0.0, buffer_capacity - refinery_buffer)
            take = min(float(tk["volume"]), discharge_rate * dt, free_buffer)
            if take > EPS:
                tk["volume"] -= take
                refinery_buffer += take
                total_delivered += take
            if tk["volume"] <= EPS:
                finished_batch_id = tk.get("batch_id")
                _clear_tank(tk)
                tk["status"] = "cleaning"
                log_action(
                    t_h + dt,
                    tk["id"],
                    "5. Strip & Clean",
                    "Post-Blend Heel",
                    0.0,
                    f"Blend Batch #{finished_batch_id} complete; clean Tank {tk['id']:02d} ({clean_h:.0f} h).",
                )
                for batch in batches:
                    if batch["batch_id"] == finished_batch_id:
                        batch["discharge_complete_h"] = t_h + dt
                        break

        # 5) Cleaning -> Available / Swing
        for tk in tanks:
            if status_at_start[tk["id"]] != "cleaning":
                continue
            tk["timer_h"] += dt
            if tk["timer_h"] + EPS >= clean_h:
                _clear_tank(tk)

        # 6) CDU Consumption
        requested = rate_m3_h * dt
        total_demand += requested
        consumed = min(refinery_buffer, requested)
        refinery_buffer -= consumed
        shortfall = requested - consumed
        total_shortfall += shortfall
        if shortfall > 1e-3:
            shortfall_steps += 1
            if first_shortfall_h is None:
                first_shortfall_h = t_h + dt
            if not shortfall_active:
                add_alert(
                    t_h + dt,
                    "critical",
                    "refinery_shortfall",
                    f"CDU feed shortfall: {shortfall:,.0f} m³ unmet.",
                    key=f"shortfall_episode_{len([a for a in alerts if a['category']=='refinery_shortfall']) + 1}",
                )
            shortfall_active = True
        else:
            shortfall_active = False

        peak_buffer = max(peak_buffer, refinery_buffer)
        t_h += dt

    for tk in tanks:
        events.append(_copy_tank_snapshot(tk, horizon_h))

    total_berth_wait_h = sum(float(s["berth_wait_h"]) for s in shipments)
    service_level = 100.0 * (1.0 - total_shortfall / total_demand) if total_demand > EPS else 100.0
    completed_batches = [b for b in batches if b["mix_complete_h"] is not None]
    final_snapshot = [_copy_tank_snapshot(tk, horizon_h) for tk in tanks]

    metrics = {
        "horizon_days": horizon_days,
        "demand_m3": total_demand,
        "delivered_to_refinery_buffer_m3": total_delivered,
        "shortfall_m3": total_shortfall,
        "service_level_pct": max(0.0, min(100.0, service_level)),
        "total_berth_wait_h": total_berth_wait_h,
        "batches_started": len(batches),
        "batches_charged_and_mixed": len(completed_batches),
        "batch_capacity_m3": working_cap,
        "required_volume_per_batch_m3": dict(batch_volumes),
        "blend_preview": dict(planned_blend_props),
        "mixing_energy_preview_j_kg": planned_energy,
    }
    return {
        "events": events,
        "batches": batches,
        "alerts": alerts,
        "action_log": action_log,
        "shipments": shipments,
        "metrics": metrics,
        "final_snapshot": final_snapshot,
        "planned_batch_volumes": batch_volumes,
        "planned_blend_properties": planned_blend_props,
        "planned_mixing_energy_j_kg": planned_energy,
    }


def generate_arrival_plan(
    demand: Mapping[str, Any],
    db: Mapping[str, Mapping[str, Any]],
    horizon_days: float,
    working_cap_m3: float,
) -> List[Dict[str, Any]]:
    rate = float(demand.get("rate_m3_day", demand.get("rate", 0.0)))
    composition = normalize_composition(demand.get("composition", {}), db)
    batch_vols = target_batch_volumes(working_cap_m3, composition, db)
    required_total = {c: v * (rate * horizon_days / working_cap_m3) for c, v in batch_vols.items()}

    rows: List[Dict[str, Any]] = []
    for crude, total_volume in required_total.items():
        count = max(1, int(ceil(total_volume / working_cap_m3)))
        remaining = total_volume
        for i in range(count):
            parcel = min(working_cap_m3, remaining)
            if parcel <= EPS:
                continue
            eta_day = 0.5 if count == 1 else round(0.5 + i * (horizon_days / count), 2)
            rows.append({"crude": crude, "volume_m3": round(parcel, 1), "eta_day": eta_day})
            remaining -= parcel
    rows.sort(key=lambda r: (r["eta_day"], r["crude"]))
    for i, row in enumerate(rows, 1):
        row["cargo_id"] = f"CARGO-{i:03d}"
    return rows


# -----------------------------------------------------------------------------
# MULTI-SHEET BP ASSAY IMPORTER (.XLS / .XLSX / .CSV)
# -----------------------------------------------------------------------------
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
    """Parses real multi-sheet BP Excel assays (Summary + TBP Data) as well as flat CSV templates."""
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        uploaded_file.seek(0)
        workbook = {"Summary": pd.read_csv(uploaded_file, header=None)}
    else:
        engine = "openpyxl" if name.endswith(".xlsx") else "xlrd"
        uploaded_file.seek(0)
        workbook = pd.read_excel(uploaded_file, sheet_name=None, header=None, engine=engine)

    df = workbook.get("Summary", next(iter(workbook.values())))

    def grab_number(labels) -> Optional[float]:
        if isinstance(labels, str):
            labels = [labels]
        labels_norm = [str(x).lower() for x in labels]
        for _, row in df.iterrows():
            values = list(row)
            for j, value in enumerate(values):
                if isinstance(value, str) and any(label in value.lower() for label in labels_norm):
                    if ":" in value or "=" in value:
                        embedded = read_number(re.split(r"[:=]", value, maxsplit=1)[1])
                        if embedded is not None:
                            return embedded
                    for candidate in values[j + 1 : min(j + 7, len(values))]:
                        number = read_number(candidate)
                        if number is not None:
                            return number
        return None

    api = grab_number(["gravity (°api)", "gravity (api)", "api gravity", "°api"])
    if api is None:
        raise ValueError("Could not find API gravity in the assay file.")
    sg = grab_number(["density at 15°c", "specific gravity"]) or api_to_sg(float(api))

    viscosity = grab_number(["viscosity at 20", "kinematic viscosity at 20"])
    visc_temp = 20.0
    if viscosity is None:
        viscosity = grab_number(["viscosity at 30", "kinematic viscosity at 30"])
        visc_temp = 30.0
    if viscosity is None:
        viscosity = grab_number(["viscosity at 40", "kinematic viscosity at 40"])
        visc_temp = 40.0
    if viscosity is None or viscosity <= 0:
        raise ValueError("Could not find positive kinematic viscosity in the assay.")

    sulphur = grab_number(["total sulphur (% wt)", "sulphur (%wt)", "sulfur (%wt)", "sulphur"]) or 2.0
    tan = grab_number(["acidity (mgkoh/g)", "acidity", "tan"]) or 0.10
    asphaltenes = grab_number(["asphaltenes (%wt)", "asphaltenes"])
    pour_point = grab_number(["pour point (°c)", "pour point"]) or -30.0
    vanadium = grab_number(["vanadium (ppm wt)", "vanadium"]) or 35.0
    nickel = grab_number(["nickel (ppm wt)", "nickel"]) or 12.0

    # Distillation Cut Yields (%wt)
    gas_c4 = grab_number(["gas to c4"]) or 0.0
    light_dist = grab_number(["light distillate to 149°c", "light distillate"])
    if light_dist is None:
        ln = grab_number(["light naphtha"]) or 7.5
        hn = grab_number(["heavy naphtha"]) or 8.5
        naphtha_wt = gas_c4 + ln + hn
    else:
        naphtha_wt = gas_c4 + light_dist

    kero_wt = grab_number(["kerosene 149 - 232°c", "kerosene"]) or 13.5
    gasoil_wt = grab_number(["gas oil 232 - 369°c", "gas oil"]) or 22.0
    vgo_wt = grab_number(["vacuum gas oil 369°c - 550°c", "vacuum gas oil"]) or 25.0
    resid_wt = grab_number(["residue above 550°c", "vacres"]) or max(5.0, 100.0 - (naphtha_wt + kero_wt + gasoil_wt + vgo_wt))

    yield_sum = naphtha_wt + kero_wt + gasoil_wt + vgo_wt + resid_wt
    if yield_sum > 0:
        naphtha_wt = round(naphtha_wt * 100.0 / yield_sum, 2)
        kero_wt = round(kero_wt * 100.0 / yield_sum, 2)
        gasoil_wt = round(gasoil_wt * 100.0 / yield_sum, 2)
        vgo_wt = round(vgo_wt * 100.0 / yield_sum, 2)
        resid_wt = round(100.0 - (naphtha_wt + kero_wt + gasoil_wt + vgo_wt), 2)

    sara_values = {
        "S": grab_number(["saturates"]),
        "A": grab_number(["aromatics"]),
        "R": grab_number(["resins"]),
        "As": asphaltenes,
    }
    if asphaltenes is None:
        asphaltenes = sara_values["As"] if sara_values["As"] is not None else 2.5

    if all(v is not None for v in sara_values.values()):
        sara = {k: float(v) for k, v in sara_values.items()}
        sara_source = "Laboratory SARA read from assay"
    else:
        sats = max(32.0, min(68.0, 74.0 - 0.85 * (float(api) - 15.0)))
        resins = max(8.0, min(28.0, 24.0 - 0.35 * (float(api) - 15.0)))
        aromatics = max(5.0, 100.0 - sats - resins - float(asphaltenes))
        tot = sats + aromatics + resins + float(asphaltenes)
        sara = {
            "S": round(sats * 100.0 / tot, 2),
            "A": round(aromatics * 100.0 / tot, 2),
            "R": round(resins * 100.0 / tot, 2),
            "As": round(float(asphaltenes) * 100.0 / tot, 2),
        }
        sara_source = "Derived from BP Assay API & Asphaltenes"

    # Estimate market price differential from API & Sulphur
    est_price = round(540.0 + (float(api) - 32.0) * 3.2 - float(sulphur) * 11.0, 1)

    return {
        "source": uploaded_file.name,
        "api": float(api),
        "sg": float(sg),
        "visc_20": float(viscosity),
        "visc_temp_c": visc_temp,
        "asphaltenes": float(asphaltenes),
        "sulphur": float(sulphur),
        "tan": float(tan),
        "pour_point": float(pour_point),
        "vanadium": float(vanadium),
        "nickel": float(nickel),
        "crude_price_usd_t": est_price,
        "yields_wt": {
            "naphtha": naphtha_wt,
            "kero": kero_wt,
            "gasoil": gasoil_wt,
            "vgo": vgo_wt,
            "resid": resid_wt,
        },
        "sara": sara,
        "sara_source": sara_source,
        "settle_override_h": None,
    }


# -----------------------------------------------------------------------------
# VISUALIZATION HELPERS
# -----------------------------------------------------------------------------
STATUS_COLORS = {
    "empty": "#e8edf2",
    "receiving": "#2f80ed",
    "settling": "#f2a541",
    "ready": "#219653",
    "blending": "#8e44ad",
    "discharging": "#e67e22",
    "cleaning": "#95a5a6",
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


def gantt_figure(events, n_tanks=9):
    bars = events_to_bars(events, n_tanks)
    fig = go.Figure()
    seen = set()
    for bar in bars:
        status = bar["status"]
        display_status = "Swing / Available" if status == "empty" else status.title()
        fig.add_trace(go.Bar(
            x=[bar["end"] - bar["start"]],
            y=[f"Tank {bar['tank']:02d}"],
            base=[bar["start"]],
            orientation="h",
            marker_color=STATUS_COLORS.get(status, "#bdc3c7"),
            name=display_status,
            showlegend=status not in seen,
            hovertemplate=f"Tank {bar['tank']:02d}<br>{display_status}<br>Duration: {bar['end'] - bar['start']:.1f} h<extra></extra>",
        ))
        seen.add(status)
    fig.update_layout(
        barmode="overlay",
        xaxis_title="Simulation Time (Hours)",
        yaxis=dict(categoryorder="array", categoryarray=[f"Tank {i:02d}" for i in range(n_tanks, 0, -1)]),
        height=480,
        margin=dict(l=10, r=10, t=25, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def tank_3d_figure(snapshot, working_cap_m3: float, water_bottom_pct: float = 0.5):
    color_map = {
        "Kirkuk": "rgba(217,119,69,0.86)",
        "Basrah Medium": "rgba(58,134,190,0.86)",
        "Saharan Blend (Sweet Trim)": "rgba(46,204,113,0.86)",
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

        crude_text = "3-Crude Blend" if is_blend else (crude or "Swing / Empty")
        display_status = "Swing / Available" if status == "empty" else status.title()
        label = f"Tank {tank['tank']:02d}<br>{display_status}<br>{crude_text}<br>{volume:,.0f} m³"
        fig.add_trace(go.Scatter3d(
            x=[x0],
            y=[y0],
            z=[height + 2.5],
            mode="text",
            text=[label],
            textfont=dict(size=9, color="#17202a"),
            showlegend=False,
            hoverinfo="skip",
        ))

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(title="Height (m)", range=[0, height * 1.35]),
            aspectmode="data",
            camera=dict(eye=dict(x=1.55, y=1.55, z=1.1)),
        ),
        height=640,
        margin=dict(l=0, r=0, t=10, b=0),
        showlegend=False,
    )
    return fig


def safe_key(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()


# -----------------------------------------------------------------------------
# STREAMLIT APP INITIALIZATION & SIDEBAR
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Nine-Tank Crude Assay Optimizer",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "crudes" not in st.session_state:
    st.session_state.crudes = deepcopy(DEFAULT_CRUDES)
if "demand" not in st.session_state:
    st.session_state.demand = {
        "rate": 50_000.0,
        "composition": {
            "Kirkuk": 0.45,
            "Basrah Medium": 0.40,
            "Saharan Blend (Sweet Trim)": 0.15,
        },
        "horizon": 30.0,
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

st.sidebar.title("🛢️ 9-Tank Crude Optimizer")
st.sidebar.caption("Real Assays → MILP >=3-Crude Blend → 9-Tank Operations")

# 1. Real-World Optimization Objective (Replaces confusing 10 scenarios)
objective_options = {
    "Maximize CDU Gross Margin (Assay Cut Yields - Crude Cost)": "max_margin",
    "Minimize Marine Demurrage & Berth Congestion (Jetty Priority)": "min_demurrage",
    "Strict Low-Sulphur & Metals Compliance Campaign": "min_sulphur",
    "Maximize Light & Middle Distillate Yield (Naphtha + Kero + Gas Oil)": "max_distillate",
}
selected_obj_label = st.sidebar.selectbox("Optimization Objective", list(objective_options.keys()), index=0)
selected_objective = objective_options[selected_obj_label]

# 2. Crude Assay Importer & Inspector
with st.sidebar.expander("1. Crude Assays (.xls / .xlsx / .csv)", expanded=True):
    upload = st.file_uploader("Upload BP Assay (.xls / .xlsx) or CSV", type=["xlsx", "xls", "csv"])
    new_crude_name = st.text_input("Crude label on import", value="")
    if upload is not None and st.button("Import Assay into Optimizer"):
        try:
            parsed = parse_assay(upload)
            clean_name = new_crude_name.strip() or upload.name.rsplit(".", 1)[0]
            st.session_state.crudes[clean_name] = parsed
            st.success(f"Imported {clean_name}: {parsed['api']:.1f}°API, {parsed['sulphur']:.2f}% S, {parsed['visc_20']:.2f} cSt")
        except Exception as exc:
            st.error(f"Assay import failed: {exc}")

    for c_name, c_data in list(st.session_state.crudes.items()):
        with st.expander(f"{c_name} ({c_data['api']:.1f}°API | {c_data['sulphur']:.2f}% S)", expanded=False):
            ck = safe_key(c_name)
            c_data["crude_price_usd_t"] = st.number_input(
                f"Delivered Crude Cost ($/t) — {c_name}",
                min_value=100.0,
                max_value=1500.0,
                value=float(c_data.get("crude_price_usd_t", 530.0)),
                step=5.0,
                key=f"price_{ck}",
            )
            c_data["visc_20"] = st.number_input(
                f"Viscosity @ 20°C (cSt) — {c_name}",
                min_value=0.1,
                max_value=5000.0,
                value=float(c_data["visc_20"]),
                step=0.5,
                key=f"visc_{ck}",
            )
            y_wt = c_data.get("yields_wt", {})
            st.caption(
                f"Assay Yields (%wt): Naphtha {y_wt.get('naphtha', 0):.1f}% | "
                f"Kero {y_wt.get('kero', 0):.1f}% | Gas Oil {y_wt.get('gasoil', 0):.1f}% | "
                f"VGO {y_wt.get('vgo', 0):.1f}% | Resid >550°C {y_wt.get('resid', 0):.1f}%"
            )
            st.caption(
                f"TAN: {c_data.get('tan', 0.1):.2f} mgKOH/g | V+Ni: {c_data.get('vanadium', 0) + c_data.get('nickel', 0):.0f} ppm | Asph: {c_data['asphaltenes']:.2f}%"
            )

# 3. CDU Quality Envelope & >=3-Crude Blending Constraints
with st.sidebar.expander("2. CDU Specs & >=3-Crude Rules", expanded=False):
    min_crudes_req = st.number_input("Minimum distinct crudes per blend", min_value=3, max_value=6, value=3, step=1)
    min_crude_share_pct = st.slider("Minimum share per active crude (%)", min_value=5, max_value=25, value=10, step=1)
    max_sulphur_spec = st.number_input("Max CDU Feed Sulphur (%wt)", 0.50, 4.50, 2.65, 0.05)
    max_tan_spec = st.number_input("Max CDU Feed TAN (mgKOH/g)", 0.05, 1.00, 0.15, 0.01)
    max_visc_spec = st.number_input("Max Blend Viscosity @ 20°C (cSt)", 5.0, 100.0, 20.0, 1.0)
    max_metals_spec = st.number_input("Max Vanadium + Nickel (ppm)", 10.0, 250.0, 75.0, 5.0)
    max_resid_spec = st.number_input("Max Vacuum Residue >550°C (%wt)", 5.0, 40.0, 22.0, 1.0)
    max_cii_spec = st.number_input("Max Colloidal Instability Index (CII)", 0.50, 0.95, 0.70, 0.02)

# 4. Tank Farm & Jetty Hydraulics
with st.sidebar.expander("3. 9-Tank Farm & Jetty Hydraulics", expanded=False):
    working_cap = st.number_input("Working capacity per tank (m³)", 10000, 150000, 90000, 5000)
    fill_rate = st.number_input("Ship unloading rate per tank (m³/h)", 500, 10000, 2500, 250)
    blend_rate = st.number_input("Blend transfer header rate (m³/h)", 500, 10000, 5000, 250)
    discharge_rate = st.number_input("CDU charge rundown rate (m³/h)", 500, 10000, 5000, 250)
    clean_h = st.number_input("Tank stripping & cleaning time (h)", 0, 120, 24, 6)
    settling_depth = st.number_input("Tank settling height (m)", 5.0, 30.0, 15.0, 1.0)
    droplet_um = st.number_input("Water droplet size (µm)", 50.0, 500.0, 150.0, 10.0)
    settling_rounding = st.number_input("Settling dwell rounding (h)", 1.0, 24.0, 6.0, 1.0)
    seed_opening_stock = st.checkbox("Start with opening settled stock in 7 tanks", value=True)
    opening_fill_pct = st.slider("Opening tank fill (%)", 20, 90, 65, 5)

# 5. Refinery Cut Crack Values ($/tonne)
with st.sidebar.expander("4. Product Cut Values ($/tonne)", expanded=False):
    p_naphtha = st.number_input("Naphtha (<149°C) $/t", 200.0, 1500.0, 680.0, 10.0)
    p_kero = st.number_input("Kerosene (149-232°C) $/t", 200.0, 1500.0, 745.0, 10.0)
    p_gasoil = st.number_input("Gas Oil (232-369°C) $/t", 200.0, 1500.0, 725.0, 10.0)
    p_vgo = st.number_input("VGO (369-550°C) $/t", 200.0, 1500.0, 565.0, 10.0)
    p_resid = st.number_input("Vacuum Residue (>550°C) $/t", 100.0, 1000.0, 370.0, 10.0)

# -----------------------------------------------------------------------------
# MAIN WORKSPACE TABS
# -----------------------------------------------------------------------------
st.title("🛢️ Nine-Tank Crude Assay Optimizer & Refinery Scheduler")
st.caption(f"Active Objective: **{selected_obj_label}** | Enforcing **≥ {min_crudes_req}-Crude Blending** from Marine Unloading to CDU Feed")

tab_opt, tab_arrivals, tab_action, tab_gantt, tab_3d = st.tabs([
    "🎯 1. Assay & >=3-Crude Blend Optimizer",
    "🚢 2. Ship Arrivals & Inventory",
    "📋 3. Actionable 9-Tank Plan",
    "📅 4. 9-Tank Gantt Schedule",
    "🧊 5. 3D Tank Farm View",
])

# --- TAB 1: ASSAY & >=3-CRUDE OPTIMIZER
with tab_opt:
    c1, c2, c3 = st.columns(3)
    with c1:
        refinery_rate = st.number_input("Target CDU Feed Rate (m³/day)", 5000, 250000, int(st.session_state.demand.get("rate", 50000)), 1000)
    with c2:
        planning_horizon = st.number_input("Campaign Horizon (days)", 5, 180, int(st.session_state.demand.get("horizon", 30)), 1)
    with c3:
        auto_optimize = st.checkbox("Auto-apply MILP Optimal >=3-Crude Recipe to 9-Tank Farm", value=True)

    # Calculate total available stock + nominated arrivals per crude
    crude_names = list(st.session_state.crudes.keys())
    avail_tonnes: Dict[str, float] = {}
    for c_name in crude_names:
        c_sg = float(st.session_state.crudes[c_name]["sg"])
        # Opening stock estimate
        init_vol = (float(working_cap) * (float(opening_fill_pct) / 100.0) * 2.0) if seed_opening_stock else 0.0
        arr_vol = 0.0
        if not st.session_state.arrivals_df.empty and "crude" in st.session_state.arrivals_df.columns:
            sub = st.session_state.arrivals_df[st.session_state.arrivals_df["crude"] == c_name]
            arr_vol = float(sub["volume_m3"].sum()) if not sub.empty else 0.0
        avail_tonnes[c_name] = (init_vol + arr_vol) * c_sg

    cdu_total_m3 = float(refinery_rate) * float(planning_horizon)
    cdu_total_tonnes = cdu_total_m3 * 0.865

    specs_dict = {
        "max_sulphur": max_sulphur_spec,
        "max_tan": max_tan_spec,
        "max_visc_20": max_visc_spec,
        "max_metals_ppm": max_metals_spec,
        "max_resid_pct": max_resid_spec,
        "max_cii": max_cii_spec,
        "cut_prices": {
            "naphtha": p_naphtha,
            "kero": p_kero,
            "gasoil": p_gasoil,
            "vgo": p_vgo,
            "resid": p_resid,
        },
    }

    opt_result = optimize_blend_recipe(
        st.session_state.crudes,
        avail_tonnes,
        cdu_total_tonnes,
        specs_dict,
        objective_mode=selected_objective,
        min_crudes=int(min_crudes_req),
        min_share_per_crude=float(min_crude_share_pct) / 100.0,
    )

    st.subheader("Stage 1 Output: Optimal >=3-Crude Blend Recipe")
    if opt_result["status"] == "Optimal":
        opt_recipe = opt_result["recipe"]
        b_props = opt_result["blend_props"]
        cii_lbl, cii_ico = cii_status(b_props["cii"])

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Active Crudes", f"{opt_result['active_crude_count']} Crudes", f"Min {min_crudes_req} enforced")
        m2.metric("Net CDU Margin", f"${opt_result['net_margin_usd_t']:.2f}/t", f"Rev ${opt_result['gross_product_value_usd_t']:.1f}/t")
        m3.metric("Blend Gravity & Visc", f"{b_props['api']:.2f}°API", f"{b_props['visc_20']:.2f} cSt @ 20°C")
        m4.metric("Blend Sulphur & TAN", f"{b_props['sulphur']:.2f}% wt", f"TAN {b_props['tan']:.3f} mgKOH/g")
        m5.metric("Stability (CII)", f"{b_props['cii']:.3f}", f"{cii_ico} {cii_lbl}")

        if auto_optimize:
            st.session_state.demand = {
                "rate": float(refinery_rate),
                "composition": opt_recipe,
                "horizon": float(planning_horizon),
            }

        recipe_rows = []
        batch_vols_preview = target_batch_volumes(float(working_cap), opt_recipe, st.session_state.crudes)
        for c_name, mass_frac in opt_recipe.items():
            c_info = st.session_state.crudes[c_name]
            recipe_rows.append({
                "Crude Grade": c_name,
                "Optimal Mass Share (%)": round(mass_frac * 100.0, 2),
                "Volume per 90k m³ Blend Batch (m³)": round(batch_vols_preview[c_name], 0),
                "Assay API (°API)": c_info["api"],
                "Sulphur (%wt)": c_info["sulphur"],
                "Viscosity @ 20°C (cSt)": c_info["visc_20"],
                "Required Settling Dwell (h)": required_settling_hours(c_info, settling_depth, droplet_um, 1000.0, settling_rounding),
                "Crude Cost ($/t)": c_info.get("crude_price_usd_t", 530.0),
            })
        st.dataframe(pd.DataFrame(recipe_rows), hide_index=True, use_container_width=True)

        # Assay Cut Yield Breakdown of Optimal Blend
        y_blend = b_props["yields_wt"]
        cut_df = pd.DataFrame([
            {"Distillation Cut": "Gas & Naphtha (<149°C)", "Blend Yield (%wt)": round(y_blend["naphtha"], 2), "Value ($/t)": p_naphtha},
            {"Distillation Cut": "Kerosene (149–232°C)", "Blend Yield (%wt)": round(y_blend["kero"], 2), "Value ($/t)": p_kero},
            {"Distillation Cut": "Gas Oil (232–369°C)", "Blend Yield (%wt)": round(y_blend["gasoil"], 2), "Value ($/t)": p_gasoil},
            {"Distillation Cut": "Vacuum Gas Oil (369–550°C)", "Blend Yield (%wt)": round(y_blend["vgo"], 2), "Value ($/t)": p_vgo},
            {"Distillation Cut": "Vacuum Residue (>550°C)", "Blend Yield (%wt)": round(y_blend["resid"], 2), "Value ($/t)": p_resid},
        ])
        col_left, col_right = st.columns([1.2, 1])
        with col_left:
            st.markdown("**Optimized CDU Distillation Yield Profile**")
            st.dataframe(cut_df, hide_index=True, use_container_width=True)
        with col_right:
            fig_cuts = go.Figure(go.Bar(
                x=cut_df["Distillation Cut"],
                y=cut_df["Blend Yield (%wt)"],
                text=cut_df["Blend Yield (%wt)"].map(lambda x: f"{x:.1f}%"),
                textposition="auto",
                marker_color="#2f80ed",
            ))
            fig_cuts.update_layout(title="Blend Cut Yields (%wt)", height=290, margin=dict(l=10, r=10, t=40, b=20))
            st.plotly_chart(fig_cuts, use_container_width=True)
    else:
        st.error(opt_result["reason"])

    if not auto_optimize:
        st.markdown("**Manual Override Recipe (Mass % — must sum to 100%)**")
        manual_pct = {}
        cols = st.columns(len(crude_names))
        for idx, c_name in enumerate(crude_names):
            with cols[idx]:
                default_v = float(st.session_state.demand.get("composition", {}).get(c_name, 0.0)) * 100.0
                manual_pct[c_name] = st.number_input(f"{c_name} (%)", 0.0, 100.0, default_v, 1.0, key=f"man_{safe_key(c_name)}")
        if abs(sum(manual_pct.values()) - 100.0) <= 0.1:
            st.session_state.demand = {
                "rate": float(refinery_rate),
                "composition": {c: v / 100.0 for c, v in manual_pct.items() if v > 0},
                "horizon": float(planning_horizon),
            }
        else:
            st.warning(f"Manual recipe sums to {sum(manual_pct.values()):.1f}% (must equal 100%).")

# --- TAB 2: SHIP ARRIVALS & INVENTORY
with tab_arrivals:
    st.subheader("Marine Parcel Arrivals (Ship Unloading Schedule)")
    st.write("Manage incoming crude tankers. The 9-tank allocator assigns empty tanks to unload ships upon arrival and splits large parcels across multiple tanks automatically.")

    if st.button("Auto-Generate Optimal Marine Cargo Schedule for Current Recipe"):
        try:
            rows = generate_arrival_plan(st.session_state.demand, st.session_state.crudes, planning_horizon, float(working_cap))
            st.session_state.arrivals_df = pd.DataFrame(rows)
            st.session_state.arrival_plan_version += 1
            st.success(f"Generated {len(rows)} staggered marine parcels matched to CDU demand.")
        except Exception as exc:
            st.error(f"Could not generate arrival schedule: {exc}")

    editor_key = f"arrivals_ed_{st.session_state.arrival_plan_version}"
    arr_df = st.data_editor(
        st.session_state.arrivals_df,
        num_rows="dynamic",
        key=editor_key,
        column_config={
            "cargo_id": st.column_config.TextColumn("Cargo / Vessel ID"),
            "crude": st.column_config.SelectboxColumn("Crude Assay", options=crude_names, required=True),
            "volume_m3": st.column_config.NumberColumn("Parcel Volume (m³)", min_value=1000.0, max_value=2_000_000.0, step=5000.0),
            "eta_day": st.column_config.NumberColumn("Arrival ETA (Day)", min_value=0.0, max_value=float(planning_horizon), step=0.5),
        },
        use_container_width=True,
        hide_index=True,
    )
    st.session_state.arrivals_df = arr_df.copy()

# -----------------------------------------------------------------------------
# RUN STAGE 2: 9-TANK DYNAMIC SCHEDULER
# -----------------------------------------------------------------------------
config = {
    "n_tanks": 9,
    "working_cap_m3": float(working_cap),
    "seed_opening_inventory": bool(seed_opening_stock),
    "opening_inventory_fraction": float(opening_fill_pct) / 100.0,
    "fill_rate_m3_h": float(fill_rate) * (1.25 if selected_objective == "min_demurrage" else 1.0),
    "blend_rate_m3_h": float(blend_rate),
    "discharge_rate_m3_h": float(discharge_rate),
    "clean_h": float(clean_h),
    "settling_depth_m": float(settling_depth),
    "droplet_diameter_um": float(droplet_um),
    "water_density_kg_m3": 1000.0,
    "settling_rounding_h": float(settling_rounding),
    "mixing_power_kw": 200.0,
    "mixing_duration_h": 2.0,
    "mixing_energy_ceiling_j_kg": 50.0,
    "block_unstable_blends": True,
    "block_energy_overrun": True,
    "reserve_empty_for_blend": True,
    "unstable_cii_threshold": 0.90,
    "refinery_buffer_capacity_h": 24.0,
    "refinery_buffer_target_h": 14.0,
    "initial_refinery_buffer_h": 10.0,
    "step_hours": 1.0,
}

sim_result = None
sim_error = None
try:
    cleaned_arrivals = []
    if not arr_df.empty:
        for idx, row in arr_df.iterrows():
            if pd.isna(row.get("crude")) or pd.isna(row.get("volume_m3")) or pd.isna(row.get("eta_day")):
                continue
            cid = str(row["cargo_id"]) if pd.notna(row.get("cargo_id")) and str(row["cargo_id"]).strip() else f"CARGO-{idx+1:03d}"
            cleaned_arrivals.append({
                "id": cid,
                "crude": str(row["crude"]),
                "volume_m3": float(row["volume_m3"]),
                "eta_day": float(row["eta_day"]),
            })
    sim_result = simulate(
        cleaned_arrivals,
        st.session_state.demand,
        st.session_state.crudes,
        config,
        horizon_days=float(planning_horizon),
        step_hours=1.0,
    )
except Exception as exc:
    sim_error = str(exc)

# --- TAB 3: ACTIONABLE 9-TANK PLAN
with tab_action:
    st.subheader("Stage 2 Output: Actionable 9-Tank Operations Directives")
    if sim_error:
        st.error(f"Simulation error: {sim_error}")
    elif sim_result:
        m = sim_result["metrics"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("CDU Service Level", f"{m['service_level_pct']:.1f}%", f"Shortfall {m['shortfall_m3']:,.0f} m³")
        k2.metric("Certified >=3-Crude Batches", f"{m['batches_charged_and_mixed']} Batches", f"{m['batch_capacity_m3']:,.0f} m³ each")
        k3.metric("Jetty Demurrage Wait", f"{m['total_berth_wait_h']:.1f} h", "Total vessel berth delay")
        k4.metric("Total CDU Feed Delivered", f"{m['delivered_to_refinery_buffer_m3']:,.0f} m³")

        # Current / Final Status of all 9 Tanks
        st.markdown("### Current 9-Tank Role Allocation Matrix")
        tank_cards = []
        for snap in sim_result["final_snapshot"]:
            role_label = "Swing / Ready for Vessel" if snap["status"] == "empty" else snap["status"].title()
            mat_label = f"{len(snap['composition'])}-Crude CDU Blend" if snap.get("composition") else (snap.get("crude") or "Empty / Clean")
            tank_cards.append({
                "Tank": f"Tank {snap['tank']:02d}",
                "Current Role": role_label,
                "Crude / Blend Service": mat_label,
                "Inventory (m³)": round(snap["volume"], 0),
                "Fill (%)": round(100.0 * snap["volume"] / float(working_cap), 1),
                "Batch / Cargo Ref": f"Batch #{snap['batch_id']}" if snap.get("batch_id") else (snap.get("shipment_id") or "—"),
            })
        st.dataframe(pd.DataFrame(tank_cards), hide_index=True, use_container_width=True)

        # Chronological Operator Execution Schedule
        st.markdown("### Chronological Operator Action Log (Ship Unloading → Settling → >=3-Crude Blending → CDU Rundown)")
        action_df = pd.DataFrame(sim_result["action_log"])
        if not action_df.empty:
            op_filter = st.multiselect(
                "Filter by Operation Stage",
                options=sorted(action_df["Operation"].unique()),
                default=sorted(action_df["Operation"].unique()),
            )
            filtered_actions = action_df[action_df["Operation"].isin(op_filter)]
            st.dataframe(filtered_actions, hide_index=True, use_container_width=True)
            st.download_button(
                "Download Actionable 9-Tank Execution Plan (CSV)",
                data=filtered_actions.to_csv(index=False).encode("utf-8"),
                file_name="9_tank_actionable_plan.csv",
                mime="text/csv",
            )

        if sim_result["alerts"]:
            st.markdown("### Operational Alerts & Bottlenecks")
            st.dataframe(pd.DataFrame(sim_result["alerts"])[["day", "severity", "category", "message"]], hide_index=True, use_container_width=True)

# --- TAB 4: GANTT SCHEDULE
with tab_gantt:
    st.subheader("9-Tank Dynamic State Gantt Chart")
    if sim_result:
        st.plotly_chart(gantt_figure(sim_result["events"], 9), use_container_width=True)
        if sim_result["batches"]:
            st.markdown("### Certified Blend Batch Register")
            bdf = pd.DataFrame(sim_result["batches"])
            st.dataframe(
                bdf[["batch_id", "start_h", "tank", "crude_count", "volume_m3", "api", "sulphur_wt_pct", "visc_20_cst", "cii", "cii_status"]],
                hide_index=True,
                use_container_width=True,
            )

# --- TAB 5: 3D TANK FARM VIEW
with tab_3d:
    st.subheader("3D Tank Farm Live Snapshot")
    if sim_result:
        max_h = float(planning_horizon) * 24.0
        sel_h = st.slider("Inspect Tank Farm at Simulation Hour:", 0.0, max_h, min(48.0, max_h), 1.0)
        ev_times = [e["t"] for e in sim_result["events"] if e["t"] <= sel_h + 1e-9]
        t_snap = max(ev_times) if ev_times else 0.0
        snap_list = sorted([e for e in sim_result["events"] if abs(e["t"] - t_snap) < 1e-9], key=lambda x: x["tank"])
        st.plotly_chart(tank_3d_figure(snap_list, float(working_cap)), use_container_width=True)
