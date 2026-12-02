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

# -----------------------------------------------------------------------------
# EMBEDDED SCHEDULING ENGINE
# This standalone build contains the calculation engine so no local module
# import is required in Streamlit Cloud.
# -----------------------------------------------------------------------------
from dataclasses import dataclass, field
from math import ceil, exp, isfinite, log
from typing import Iterable, List, Sequence, Tuple

from dataclasses import dataclass, field
from math import ceil, exp, isfinite, log
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

EPS = 1e-6

DEFAULT_CRUDES: Dict[str, Dict[str, Any]] = {
    "Kirkuk": {
        "api": 34.2,
        "sg": 0.8539,
        "visc_20": 8.684,
        "visc_temp_c": 20.0,
        "asphaltenes": 2.7,
        "sulphur": 2.24,
        "pour_point": -57.0,
        "sara": {"S": 58.0, "A": 26.0, "R": 13.3, "As": 2.7},
        "sara_source": "Provided default assay values",
        "settle_override_h": None,
    },
    "Basrah Medium": {
        "api": 28.2,
        "sg": 0.8860,
        "visc_20": 25.84,
        "visc_temp_c": 20.0,
        "asphaltenes": 3.4,
        "sulphur": 3.54,
        "pour_point": -51.0,
        "sara": {"S": 48.0, "A": 28.0, "R": 20.6, "As": 3.4},
        "sara_source": "Provided default assay values",
        "settle_override_h": None,
    },
    "Turkish Blend (15 API)": {
        "api": 15.0,
        "sg": 0.9659,
        "visc_20": 200.0,
        "visc_temp_c": 20.0,
        "asphaltenes": 7.0,
        "sulphur": 4.5,
        "pour_point": -20.0,
        "sara": {"S": 35.0, "A": 29.0, "R": 29.0, "As": 7.0},
        "sara_source": "Provided default assay values",
        "settle_override_h": None,
    },
}

STATUS_ORDER = ["empty", "receiving", "settling", "ready", "blending", "discharging", "cleaning"]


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
    """Ideal Stokes settling time for a water droplet through crude, in hours.

    The viscosity field is kinematic viscosity in cSt at its stated measurement /
    operating temperature. It is converted to dynamic viscosity using the crude SG.
    This is an ideal single-droplet estimate, not a substitute for a settling test.
    """
    if depth_m <= 0 or droplet_diameter_um <= 0 or water_density_kg_m3 <= 0:
        raise ValueError("Settling depth, droplet diameter and water density must be positive.")

    sg = float(crude.get("sg", api_to_sg(float(crude["api"]))))
    visc_cst = float(crude.get("visc_20", 0.0))
    if visc_cst <= 0 or sg <= 0:
        raise ValueError("Crude viscosity and SG must be positive to calculate settling time.")

    oil_density = sg * 1000.0
    density_difference = water_density_kg_m3 - oil_density
    if density_difference <= 0:
        # A water droplet will not settle downward under this density assumption.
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
    """Return the scheduler dwell time, rounded conservatively to a time interval.

    A non-null `settle_override_h` is an explicit operator-entered, validated
    operating override. Otherwise the Stokes estimate is used.
    """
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
    """Calculate blend SG/API, mass-weighted SARA/CII and log-blended viscosity."""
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
    return {
        "volume_m3": total_volume,
        "mass_kg": total_mass * 1000.0,
        "sg": blend_sg,
        "api": blend_api,
        "cii": cii,
        "S": sara_mix["S"],
        "A": sara_mix["A"],
        "R": sara_mix["R"],
        "As": sara_mix["As"],
        "visc_20": exp(log_visc),
    }


def cii_status(cii: float, stable_limit: float = 0.70, unstable_limit: float = 0.90) -> Tuple[str, str]:
    if cii < stable_limit:
        return "Stable", "🟢"
    if cii < unstable_limit:
        return "Borderline", "🟡"
    return "Unstable", "🔴"


def normalize_composition(composition: Mapping[str, float], db: Mapping[str, Any], tolerance: float = 1e-6) -> Dict[str, float]:
    unknown = set(composition) - set(db)
    if unknown:
        raise ValueError(f"Unknown crude(s) in refinery composition: {', '.join(sorted(unknown))}.")
    vals = {c: float(v) for c, v in composition.items()}
    if any(v < 0 for v in vals.values()):
        raise ValueError("Refinery mass fractions cannot be negative.")
    total = sum(vals.values())
    if total <= EPS:
        raise ValueError("At least one refinery crude mass fraction must be greater than zero.")
    if abs(total - 1.0) > tolerance:
        raise ValueError(f"Refinery mass fractions must sum to 1.000; current total is {total:.4f}.")
    return {c: v / total for c, v in vals.items() if v > EPS}


def target_batch_volumes(batch_capacity_m3: float, composition: Mapping[str, float], db: Mapping[str, Any]) -> Dict[str, float]:
    """Convert refinery mass fractions to crude volumes for a fixed blend volume."""
    if batch_capacity_m3 <= 0:
        raise ValueError("Blend batch capacity must be positive.")
    mf = normalize_composition(composition, db)
    denominator = sum(mf[c] / float(db[c]["sg"]) for c in mf)
    total_mass_t = batch_capacity_m3 / denominator
    volumes = {c: mf[c] * total_mass_t / float(db[c]["sg"]) for c in mf}
    # Remove harmless floating-point drift from the last component.
    last = next(reversed(volumes))
    volumes[last] += batch_capacity_m3 - sum(volumes.values())
    return volumes


def mixing_energy_j_kg(power_kw: float, duration_h: float, batch_mass_kg: float) -> float:
    if power_kw < 0 or duration_h < 0 or batch_mass_kg <= 0:
        raise ValueError("Mixer power and duration must be non-negative and batch mass must be positive.")
    return (float(power_kw) * 1000.0 * float(duration_h) * 3600.0) / float(batch_mass_kg)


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
        if "eta_hours" in item:
            eta_h = float(item["eta_hours"])
        else:
            eta_h = float(item.get("eta_day", item.get("eta", 0.0))) * 24.0
        if eta_h < 0:
            raise ValueError(f"Arrival {i + 1}: arrival time cannot be negative.")
        clean.append({
            "id": str(item.get("id", f"CARGO-{i + 1:03d}")),
            "crude": crude,
            "volume_m3": volume,
            "remaining_to_allocate": volume,
            "eta_hours": eta_h,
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
    """Run a discrete-time, nine-tank dynamic-role simulation.

    `demand` expects `rate` (m3/day) and `composition` (mass fractions).
    `arrivals` accepts `{crude, volume_m3, eta_day}` or `{crude, volume, eta_hours}`.
    """
    validate_crude_database(db)
    rate_m3_day = float(demand.get("rate_m3_day", demand.get("rate", 0.0)))
    horizon_days = float(horizon_days if horizon_days is not None else demand.get("horizon", 60.0))
    step_hours = float(step_hours if step_hours is not None else config.get("step_hours", 1.0))
    if rate_m3_day <= 0 or horizon_days <= 0 or step_hours <= 0:
        raise ValueError("Refinery rate, planning horizon and simulation time step must be positive.")

    working_cap = float(config.get("working_cap_m3", config.get("working", 90000.0)))
    fill_rate = float(config.get("fill_rate_m3_h", config.get("fill_rate_high", 1800.0)))
    blend_rate = float(config.get("blend_rate_m3_h", config.get("blend_rate", 1200.0)))
    discharge_rate = float(config.get("discharge_rate_m3_h", config.get("discharge_rate", 2200.0)))
    clean_h = float(config.get("clean_h", 48.0))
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
    buffer_target_h = float(config.get("refinery_buffer_target_h", 12.0))
    initial_buffer_h = float(config.get("initial_refinery_buffer_h", 8.0))
    n_tanks = int(config.get("n_tanks", 9))

    numeric_config = [working_cap, fill_rate, blend_rate, discharge_rate, clean_h, mixing_ceiling,
                      depth_m, droplet_um, water_density, buffer_capacity_h, buffer_target_h]
    if any(v < 0 for v in numeric_config) or working_cap <= 0 or fill_rate <= 0 or blend_rate <= 0 or discharge_rate <= 0 or n_tanks < 1:
        raise ValueError("Tank capacities, process rates, time and buffer parameters must be valid positive values.")
    if mixing_power_kw < 0 or mixing_duration_h < 0 or clean_h < 0:
        raise ValueError("Mixer power, mixer duration and cleaning time cannot be negative.")
    if unstable_threshold <= 0 or mixing_ceiling <= 0:
        raise ValueError("CII and mixing-energy thresholds must be positive.")

    composition = normalize_composition(demand.get("composition", {}), db)
    batch_volumes = target_batch_volumes(working_cap, composition, db)
    planned_blend_props = blend_properties(batch_volumes, db)
    assert planned_blend_props is not None
    batch_mass_kg = planned_blend_props["mass_kg"]
    planned_energy = mixing_energy_j_kg(mixing_power_kw, mixing_duration_h, batch_mass_kg)

    shipments = _normalise_arrivals(arrivals, db)
    tanks = [_new_tank(i + 1) for i in range(n_tanks)]
    # Seed a realistic campaign opening position: eight tanks hold already-settled
    # opening crude stock and one fungible tank is available as the active blend /
    # swing vessel. This avoids a fictitious all-empty cold start. The opening
    # inventory is explicitly an operator assumption, not newly received cargo.
    opening_fraction = float(config.get("opening_inventory_fraction", 0.70))
    if not 0.0 <= opening_fraction <= 0.95:
        raise ValueError("Opening inventory fraction must be between 0 and 0.95.")
    if bool(config.get("seed_opening_inventory", True)) and opening_fraction > EPS:
        crude_order = list(composition.keys())
        available_slots = max(0, n_tanks - 1)  # one working swing/blend vessel
        if available_slots < len(crude_order):
            raise ValueError("There must be at least one opening-stock tank per recipe crude plus one swing/blend tank.")
        slot_crudes = list(crude_order)
        dominant = max(composition, key=composition.get)
        slot_crudes.extend([dominant] * (available_slots - len(slot_crudes)))
        for tank, crude_name in zip(tanks, slot_crudes):
            tank.update({
                "status": "ready",
                "volume": working_cap * opening_fraction,
                "crude": crude_name,
                "timer_h": 0.0,
                "settle_required_h": 0.0,
                "ready_since_h": 0.0,
                "shipment_id": "OPENING STOCK — ASSUMED SETTLED",
            })
    rate_m3_day = rate_m3_day
    rate_m3_h = rate_m3_day / 24.0
    buffer_capacity = buffer_capacity_h * rate_m3_h
    refinery_buffer = min(buffer_capacity, max(0.0, initial_buffer_h * rate_m3_h))
    reorder_level = min(buffer_capacity, max(0.0, buffer_target_h * rate_m3_h))

    events: List[Dict[str, Any]] = []
    batches: List[Dict[str, Any]] = []
    alerts: List[Dict[str, Any]] = []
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
    settling_release_violations = 0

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

    # Forecast alerts are raised at simulation start, even when a lack of ready
    # inventory means the scheduler cannot reach the blending decision yet.
    if planned_blend_props["cii"] >= unstable_threshold:
        add_alert(0.0, "critical", "unstable_blend",
                  f"Refinery recipe forecast CII {planned_blend_props['cii']:.3f} is at/above the {unstable_threshold:.2f} instability threshold.",
                  key="blocked_unstable_blend" if block_unstable else "planned_unstable_blend")
    elif planned_blend_props["cii"] >= 0.70:
        add_alert(0.0, "warning", "borderline_blend",
                  f"Refinery recipe forecast CII {planned_blend_props['cii']:.3f} is in the borderline screening band.",
                  key="planned_borderline_blend")
    if planned_energy > mixing_ceiling + EPS:
        add_alert(0.0, "critical", "mixing_energy",
                  f"Forecast mixing energy {planned_energy:.1f} J/kg exceeds the {mixing_ceiling:.1f} J/kg ceiling.",
                  key="blocked_mixing_energy" if block_energy else "planned_mixing_energy")

    def projected_missing_crudes(t_h: float) -> List[str]:
        """List recipe components still short of one batch of usable / due stock."""
        projected = {c: 0.0 for c in composition}
        for tk in tanks:
            crude = tk.get("crude")
            if crude not in projected:
                continue
            if tk["status"] in ("ready", "settling"):
                projected[crude] += float(tk["volume"])
            elif tk["status"] == "receiving":
                projected[crude] += float(tk["volume"]) + float(tk["receiving_remaining"])
        for shipment in shipments:
            if shipment["eta_hours"] <= t_h + EPS and shipment["remaining_to_allocate"] > EPS:
                if shipment["crude"] in projected:
                    projected[shipment["crude"]] += float(shipment["remaining_to_allocate"])
        # Material already committed to an active blend cannot be counted twice.
        for tk in tanks:
            if tk["status"] == "blending" and tk.get("blend_target"):
                for crude, target in tk["blend_target"].items():
                    projected[crude] = max(0.0, projected.get(crude, 0.0) - max(0.0, target - (tk.get("blend_drawn") or {}).get(crude, 0.0)))
        return [c for c in batch_volumes if projected.get(c, 0.0) + EPS < batch_volumes[c]]

    def assign_due_shipments(t_h: float) -> None:
        # Each shipment can be split across any empty tanks. No tank is reserved
        # permanently for a crude or role. One empty tank is held back only when
        # current / due inventory can already support a blend batch.
        for shipment in shipments:
            if shipment["eta_hours"] > t_h + EPS or shipment["remaining_to_allocate"] <= EPS:
                continue
            while shipment["remaining_to_allocate"] > EPS:
                empty_tanks = [tk for tk in tanks if tk["status"] == "empty"]
                missing_crudes = projected_missing_crudes(t_h)
                # Reserve one fungible vessel for blending / swing duty only.
                # Do not reserve one empty tank per missing crude: that old rule
                # stranded too much capacity and starved receipt scheduling.
                blend_vessel_active = any(tk["status"] in ("blending", "discharging") for tk in tanks)
                reserve_count = (0 if blend_vessel_active else 1) if bool(config.get("reserve_empty_for_blend", True)) else 0
                allocatable = empty_tanks[: max(0, len(empty_tanks) - reserve_count)]
                reserve_for_blend_or_recipe = reserve_count > 0 and len(empty_tanks) <= reserve_count
                if not allocatable:
                    if not shipment["wait_alerted"]:
                        if empty_tanks and reserve_for_blend_or_recipe:
                            reserve_reason = ", ".join(missing_crudes) if missing_crudes else "blend vessel"
                            add_alert(
                                t_h, "warning", "arrival_queued_for_blend_capacity",
                                f"{shipment['id']} ({shipment['crude']}) is queued while the final available vessel is reserved for the blend / swing role. "
                                f"{shipment['remaining_to_allocate']:,.0f} m³ remains unallocated; cargo is not discarded.",
                                key=f"arrival_reserved_{shipment['id']}",
                            )
                        else:
                            add_alert(
                                t_h, "critical", "arrival_capacity",
                                f"No empty tank is available for {shipment['id']} ({shipment['crude']}, "
                                f"{shipment['remaining_to_allocate']:,.0f} m³ still waiting). Cargo remains queued; it is not discarded.",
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
                shipment["remaining_to_allocate"] -= allocated

    def try_start_blend(t_h: float) -> None:
        nonlocal batch_counter, no_ready_wait_seen, no_blend_tank_wait_seen
        if refinery_buffer > reorder_level + EPS:
            return
        if any(tk["status"] == "blending" for tk in tanks):
            return

        empty_tanks = [tk for tk in tanks if tk["status"] == "empty"]
        if not empty_tanks:
            if not no_blend_tank_wait_seen:
                add_alert(t_h, "warning", "blend_capacity",
                          "Refinery buffer is below the blend trigger, but no empty tank is available to act as the blend tank.",
                          key="no_empty_blend_tank")
                no_blend_tank_wait_seen = True
            return

        ready_inventory: Dict[str, float] = {c: 0.0 for c in composition}
        for tk in tanks:
            if tk["status"] == "ready" and tk["crude"] in ready_inventory:
                ready_inventory[tk["crude"]] += float(tk["volume"])
        missing = {c: max(0.0, batch_volumes[c] - ready_inventory.get(c, 0.0))
                   for c in batch_volumes if ready_inventory.get(c, 0.0) + EPS < batch_volumes[c]}
        if missing:
            if not no_ready_wait_seen:
                details = "; ".join(f"{c}: short {v:,.0f} m³ of ready crude" for c, v in missing.items())
                add_alert(t_h, "warning", "blend_readiness",
                          "Blend held until every demanded crude is in a READY tank. " + details,
                          key="insufficient_ready_inventory")
                no_ready_wait_seen = True
            return
        no_ready_wait_seen = False
        no_blend_tank_wait_seen = False

        cii = planned_blend_props["cii"]
        energy = planned_energy
        if cii >= unstable_threshold and block_unstable:
            add_alert(t_h, "critical", "unstable_blend",
                      f"Blend blocked before charging: predicted CII {cii:.3f} is at/above the {unstable_threshold:.2f} instability threshold.",
                      key="blocked_unstable_blend")
            return
        if energy > mixing_ceiling + EPS and block_energy:
            add_alert(t_h, "critical", "mixing_energy",
                      f"Blend blocked before charging: predicted mixing energy {energy:.1f} J/kg exceeds the {mixing_ceiling:.1f} J/kg ceiling.",
                      key="blocked_mixing_energy")
            return

        batch_counter += 1
        tank = empty_tanks[0]
        tank.update({
            "status": "blending",
            "volume": 0.0,
            "crude": None,
            "timer_h": 0.0,
            "settle_required_h": 0.0,
            "ready_since_h": None,
            "receiving_remaining": 0.0,
            "shipment_id": None,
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
        batch = {
            "batch_id": batch_counter,
            "start_h": float(t_h),
            "tank": int(tank["id"]),
            "volume_m3": working_cap,
            "composition_mass_fraction": dict(composition),
            "required_volumes_m3": dict(batch_volumes),
            "api": planned_blend_props["api"],
            "sg": planned_blend_props["sg"],
            "cii": cii,
            "cii_status": cii_status(cii, unstable_limit=unstable_threshold)[0],
            "viscosity_cst_estimate": planned_blend_props["visc_20"],
            "mass_kg": batch_mass_kg,
            "mixing_energy_j_kg": energy,
            "mixing_energy_ceiling_j_kg": mixing_ceiling,
            "charge_complete_h": None,
            "mix_complete_h": None,
            "discharge_complete_h": None,
        }
        batches.append(batch)
        if cii >= unstable_threshold:
            add_alert(t_h, "critical", "unstable_blend",
                      f"Blend batch {batch_counter} started with CII {cii:.3f}; unstable compatibility risk is enabled for this run.",
                      key=f"unstable_batch_{batch_counter}")
        elif cii >= 0.70:
            add_alert(t_h, "warning", "borderline_blend",
                      f"Blend batch {batch_counter} has borderline CII {cii:.3f}.",
                      key=f"borderline_batch_{batch_counter}")
        if energy > mixing_ceiling + EPS:
            add_alert(t_h, "critical", "mixing_energy",
                      f"Blend batch {batch_counter} mixing energy is {energy:.1f} J/kg, above the {mixing_ceiling:.1f} J/kg ceiling.",
                      key=f"energy_batch_{batch_counter}")

    horizon_h = horizon_days * 24.0
    t_h = 0.0
    while t_h < horizon_h - EPS:
        dt = min(step_hours, horizon_h - t_h)
        assign_due_shipments(t_h)
        try_start_blend(t_h)

        # Preserve state-at-start so a tank cannot settle and be drawn from in
        # the same interval, or finish mixing and discharge in that same interval.
        status_at_start = {int(tk["id"]): tk["status"] for tk in tanks}
        for tk in tanks:
            events.append(_copy_tank_snapshot(tk, t_h))

        # 1) Receiving: one crude per tank; oversized cargoes are split across tanks.
        for tk in tanks:
            if status_at_start[tk["id"]] != "receiving":
                continue
            available_space = max(0.0, working_cap - tk["volume"])
            add = min(fill_rate * dt, available_space, tk["receiving_remaining"])
            tk["volume"] += add
            tk["receiving_remaining"] -= add
            if tk["receiving_remaining"] <= EPS or tk["volume"] >= working_cap - EPS:
                tk["status"] = "settling"
                tk["timer_h"] = 0.0
                tk["settle_required_h"] = required_settling_hours(
                    db[tk["crude"]], depth_m, droplet_um, water_density, settling_rounding_h
                )
                tk["shipment_id"] = None

        # 2) Settling: only tanks already settling at the beginning of this step tick.
        for tk in tanks:
            if status_at_start[tk["id"]] != "settling":
                continue
            tk["timer_h"] += dt
            if tk["timer_h"] + EPS >= tk["settle_required_h"]:
                tk["status"] = "ready"
                tk["ready_since_h"] = t_h + dt
                tk["timer_h"] = tk["settle_required_h"]

        # 3) Blending: total source draw rate is capped across all crude components.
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
                continue

            targets = blend_tank["blend_target"] or {}
            drawn = blend_tank["blend_drawn"] or {}
            remaining_by_crude = {c: max(0.0, targets[c] - drawn.get(c, 0.0)) for c in targets}
            total_remaining = sum(remaining_by_crude.values())
            total_to_draw = min(blend_rate * dt, total_remaining)
            if total_to_draw > EPS and total_remaining > EPS:
                # Pro-rata allocation of the tank's total blend draw rate.
                for crude, remaining in remaining_by_crude.items():
                    quota = total_to_draw * remaining / total_remaining
                    if quota <= EPS:
                        continue
                    source_tanks = sorted(
                        [src for src in tanks
                         if src["status"] == "ready"
                         and status_at_start[src["id"]] == "ready"
                         and src["crude"] == crude
                         and src["volume"] > EPS],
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
                        if quota <= EPS:
                            break
            blend_tank["volume"] = sum(drawn.values())
            blend_tank["blend_drawn"] = drawn
            fully_charged = all(drawn.get(c, 0.0) + 1e-3 >= targets[c] for c in targets)
            if fully_charged:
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

        # 4) Discharge blend tanks into the refinery buffer, subject to buffer capacity.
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
                tk["volume"] = 0.0
                tk["status"] = "cleaning"
                tk["timer_h"] = 0.0
                tk["composition"] = None
                tk["blend_target"] = None
                tk["blend_drawn"] = None
                tk["blend_props"] = None
                tk["batch_id"] = None
                tk["mix_started"] = False
                tk["mix_remaining_h"] = 0.0
                tk["cii"] = None
                tk["sediment_flag"] = False
                for batch in batches:
                    if batch["batch_id"] == finished_batch_id:
                        batch["discharge_complete_h"] = t_h + dt
                        break

        # 5) Cleaning after crude drawdown or blend discharge.
        for tk in tanks:
            if status_at_start[tk["id"]] != "cleaning":
                continue
            tk["timer_h"] += dt
            if tk["timer_h"] + EPS >= clean_h:
                _clear_tank(tk)

        # 6) Refinery withdrawal from the buffer. Any deficit is recorded explicitly.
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
                add_alert(t_h + dt, "critical", "refinery_shortfall",
                          f"Refinery feed shortfall begins: {shortfall:,.0f} m³ unmet in this {dt:g}-hour interval.",
                          key=f"shortfall_episode_{len([a for a in alerts if a['category']=='refinery_shortfall']) + 1}")
            shortfall_active = True
        else:
            shortfall_active = False

        peak_buffer = max(peak_buffer, refinery_buffer)
        t_h += dt

    # Final point so Gantt / 3D views represent the end of the horizon.
    for tk in tanks:
        events.append(_copy_tank_snapshot(tk, horizon_h))

    # Identify any shipments that could not be allocated before the horizon ended.
    unallocated_arrivals = [
        {"id": s["id"], "crude": s["crude"], "remaining_m3": s["remaining_to_allocate"], "eta_hours": s["eta_hours"]}
        for s in shipments if s["remaining_to_allocate"] > EPS
    ]
    receiving_remaining = [
        {"tank": int(tk["id"]), "crude": tk["crude"], "remaining_m3": float(tk["receiving_remaining"])}
        for tk in tanks if tk["status"] == "receiving" and tk["receiving_remaining"] > EPS
    ]
    for s in unallocated_arrivals:
        add_alert(horizon_h, "warning", "unreceived_arrival",
                  f"{s['id']} has {s['remaining_m3']:,.0f} m³ still waiting for tank capacity at the end of the horizon.",
                  key=f"unreceived_end_{s['id']}")
    for remaining in receiving_remaining:
        add_alert(horizon_h, "warning", "incomplete_receiving",
                  f"Tank {remaining['tank']} still has {remaining['remaining_m3']:,.0f} m³ of allocated cargo to receive at the end of the horizon.",
                  key=f"incomplete_receiving_end_{remaining['tank']}")

    service_level = 100.0 * (1.0 - total_shortfall / total_demand) if total_demand > EPS else 100.0
    completed_batches = [b for b in batches if b["mix_complete_h"] is not None]
    final_snapshot = [_copy_tank_snapshot(tk, horizon_h) for tk in tanks]
    metrics = {
        "horizon_days": horizon_days,
        "demand_m3": total_demand,
        "delivered_to_refinery_buffer_m3": total_delivered,
        "shortfall_m3": total_shortfall,
        "service_level_pct": max(0.0, min(100.0, service_level)),
        "shortfall_steps": shortfall_steps,
        "first_shortfall_h": first_shortfall_h,
        "peak_refinery_buffer_m3": peak_buffer,
        "ending_refinery_buffer_m3": refinery_buffer,
        "batches_started": len(batches),
        "batches_charged_and_mixed": len(completed_batches),
        "unallocated_arrivals": unallocated_arrivals,
        "receiving_remaining": receiving_remaining,
        "settling_release_violations": settling_release_violations,
        "batch_capacity_m3": working_cap,
        "required_volume_per_batch_m3": dict(batch_volumes),
        "blend_preview": dict(planned_blend_props),
        "mixing_energy_preview_j_kg": planned_energy,
        "mixing_energy_ceiling_j_kg": mixing_ceiling,
        "required_settling_hours_by_crude": {
            c: required_settling_hours(db[c], depth_m, droplet_um, water_density, settling_rounding_h)
            for c in db
        },
    }
    return {
        "events": events,
        "batches": batches,
        "alerts": alerts,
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
    """Create a starter cargo plan from refinery demand, evenly spaced by crude.

    This is a planning template, not an optimised vessel nomination schedule.
    Each shipment is capped at one tank's working capacity so it can be received
    by the dynamic tank allocator without mixing crudes in a tank.
    """
    rate = float(demand.get("rate_m3_day", demand.get("rate", 0.0)))
    composition = normalize_composition(demand.get("composition", {}), db)
    if rate <= 0 or horizon_days <= 0 or working_cap_m3 <= 0:
        raise ValueError("Demand rate, horizon and tank working capacity must be positive.")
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
            eta_day = 0.0 if count == 1 else (i * horizon_days / count)
            rows.append({"crude": crude, "volume_m3": round(parcel, 1), "eta_day": round(eta_day, 2)})
            remaining -= parcel
    rows.sort(key=lambda r: (r["eta_day"], r["crude"]))
    for i, row in enumerate(rows, 1):
        row["cargo_id"] = f"CARGO-{i:03d}"
    return rows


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
    """Read a CSV or BP-style Excel assay and use laboratory SARA when it is present.

    If the workbook does not contain all four SARA components, the app creates
    a clearly labelled approximate SARA estimate from API and asphaltenes.
    """
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        try:
            uploaded_file.seek(0)
            workbook = {"Summary": pd.read_csv(uploaded_file, header=None)}
        except Exception as exc:
            raise RuntimeError(f"Could not open the assay CSV: {exc}") from exc
    else:
        if name.endswith(".xlsx"):
            engine = "openpyxl"
        elif name.endswith(".xls"):
            engine = "xlrd"
        else:
            raise ValueError("Please upload a .csv, .xls or .xlsx assay file.")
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
        display_status = "Available / swing" if status == "empty" else status.title()
        fig.add_trace(go.Bar(
            x=[bar["end"] - bar["start"]],
            y=[f"Tank {bar['tank']:02d}"],
            base=[bar["start"]],
            orientation="h",
            marker_color=STATUS_COLORS.get(status, "#bdc3c7"),
            name=display_status,
            showlegend=status not in seen,
            hovertemplate=(f"Tank {bar['tank']}<br>{display_status}<br>"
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
        display_status = "Available / swing" if status == "empty" else status.title()
        label = f"Tank {tank['tank']}<br>{display_status}<br>{crude_text}<br>{volume:,.0f} m³{cii_text}"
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
    upload = st.file_uploader("Upload crude assay (.csv / .xlsx / .xls)", type=["xlsx", "xls", "csv"], key="assay_uploader")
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
blend_rate = st.sidebar.number_input("Aggregate blend draw rate (m³/h)", 100, 10000, 5000, 100)
discharge_rate = st.sidebar.number_input("Discharge rate per tank (m³/h)", 100, 10000, 5000, 100)
clean_h = st.sidebar.number_input("Cleaning duration (h)", 0, 240, 48, 6)

st.sidebar.subheader("Settling model — Stokes' law")
settling_depth = st.sidebar.number_input("Effective settling depth (m)", 1.0, 40.0, 15.0, 1.0)
droplet_um = st.sidebar.number_input("Water droplet diameter (µm)", 20.0, 2000.0, 150.0, 10.0)
water_density = st.sidebar.number_input("Water density (kg/m³)", 950.0, 1200.0, 1000.0, 1.0)
settling_rounding = st.sidebar.number_input("Conservative dwell rounding interval (h)", 1.0, 24.0, 6.0, 1.0)

st.sidebar.subheader("Campaign opening inventory")
seed_opening_stock = st.sidebar.checkbox("Start with settled opening inventory in 8 tanks", value=True, help="Models an existing operating tank farm rather than an artificial all-empty start. One interchangeable tank remains available for blending / swing duty.")
opening_fill_pct = st.sidebar.slider("Opening tank fill fraction (%)", 10, 95, 70, 5)

st.sidebar.subheader("Blend mixing")
mixer_power = st.sidebar.number_input("Mixer power (kW)", 0.0, 5000.0, 200.0, 25.0)
mixer_duration = st.sidebar.number_input("Mixing duration after charging (h)", 0.0, 48.0, 2.0, 0.5)
energy_ceiling = st.sidebar.number_input("Mixing energy ceiling (J/kg)", 1.0, 500.0, 50.0, 1.0)
block_unstable = st.sidebar.checkbox("Block blends at / above CII instability threshold", value=True)
block_energy = st.sidebar.checkbox("Block blends above mixing-energy ceiling", value=True)
reserve_empty = st.sidebar.checkbox("Reserve one tank for blending when no blend vessel is active", value=True)

st.sidebar.subheader("Refinery buffer and simulation")
buffer_capacity_h = st.sidebar.number_input("Refinery buffer capacity (hours of feed)", 1.0, 72.0, 24.0, 1.0)
buffer_target_h = st.sidebar.number_input("Start a new blend below (hours of feed)", 0.0, 48.0, 12.0, 1.0)
initial_buffer_h = st.sidebar.number_input("Opening refinery buffer (hours of feed)", 0.0, 72.0, 8.0, 1.0)
step_hours = st.selectbox("Simulation time step", options=[1, 2, 3, 6, 12], index=0)
water_bottom_pct = st.sidebar.number_input("Illustrative water-bottom layer (%)", 0.0, 5.0, 0.5, 0.1)

st.sidebar.subheader("Economic screening assumptions")
cdu_margin_gbp_m3 = st.sidebar.number_input("Lost CDU contribution margin (£/m³)", 0.0, 1000.0, 25.0, 1.0)
electricity_gbp_kwh = st.sidebar.number_input("Electricity tariff (£/kWh)", 0.0, 5.0, 0.18, 0.01, format="%.2f")
inventory_value_gbp_m3 = st.sidebar.number_input("Average crude inventory value (£/m³)", 0.0, 5000.0, 450.0, 10.0)
inventory_carry_rate_pct = st.sidebar.number_input("Annual inventory carrying rate (%)", 0.0, 50.0, 8.0, 0.5)

# Scenario switchboard: the selected operating practice changes the live run.
scenario_options = {
    "01 — Balanced campaign (reference / best practice)": "balanced",
    "02 — Cargo bunching (all arrivals at once)": "bunched",
    "03 — Slow receipt (berth / pump constraint)": "slow_receipt",
    "04 — Weak refinery buffer (starvation exposure)": "low_buffer",
    "05 — Over-mixing (high power and long duration)": "overmix",
    "06 — Unstable blend allowed through (CII risk)": "unstable_permitted",
    "07 — Excessively high blend rate (hydraulic stress)": "high_blend_rate",
    "08 — Restricted discharge (CDU feed bottleneck)": "slow_discharge",
    "09 — Conservative settling (longer dwell / inventory tie-up)": "long_settling",
    "10 — Aggressive buffer drawdown (late batch trigger)": "late_trigger",
}
st.sidebar.divider()
st.sidebar.subheader("Operating case switchboard")
selected_scenario_label = st.sidebar.selectbox("Run operating scenario", list(scenario_options.keys()), index=0)
selected_scenario = scenario_options[selected_scenario_label]
st.sidebar.caption("The selected case modifies the live schedule inputs. Assay-derived properties remain active; alerts and dashboard KPIs update from the resulting run.")

config = {
    "n_tanks": 9,
    "working_cap_m3": float(working_cap),
    "seed_opening_inventory": bool(seed_opening_stock),
    "opening_inventory_fraction": float(opening_fill_pct) / 100.0,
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

# Apply selected case to the actual simulation inputs (not just explanatory text).
scenario_arrival_eta_shift = None
if selected_scenario == "slow_receipt":
    config["fill_rate_m3_h"] = max(100.0, float(config["fill_rate_m3_h"]) * 0.30)
elif selected_scenario == "low_buffer":
    config["refinery_buffer_capacity_h"] = 3.0
    config["refinery_buffer_target_h"] = 2.0
    config["initial_refinery_buffer_h"] = 0.0
elif selected_scenario == "overmix":
    config["mixing_power_kw"] = 500.0
    config["mixing_duration_h"] = 8.0
elif selected_scenario == "unstable_permitted":
    config["block_unstable_blends"] = False
elif selected_scenario == "high_blend_rate":
    config["blend_rate_m3_h"] = min(10000.0, float(config["blend_rate_m3_h"]) * 3.0)
elif selected_scenario == "slow_discharge":
    config["discharge_rate_m3_h"] = max(100.0, float(config["discharge_rate_m3_h"]) * 0.20)
elif selected_scenario == "long_settling":
    config["settling_rounding_h"] = max(24.0, float(config["settling_rounding_h"]))
elif selected_scenario == "late_trigger":
    config["refinery_buffer_target_h"] = max(0.5, float(config["refinery_buffer_target_h"]) * 0.15)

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
    if selected_scenario == "bunched":
        for item in cleaned_arrivals:
            item["eta_day"] = 0.0
    elif selected_scenario == "balanced":
        # Keep the nominated ETAs as entered: this is the operator-reviewed baseline.
        pass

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
    st.caption(f"Active operating case: {selected_scenario_label}")
    if simulation_error:
        st.error(f"Scheduler could not run: {simulation_error}")
    elif simulation_result:
        metrics = simulation_result["metrics"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Refinery service level", f"{metrics['service_level_pct']:.1f}%")
        k2.metric("Feed shortfall", f"{metrics['shortfall_m3']:,.0f} m³")
        k3.metric("Batches mixed", f"{metrics['batches_charged_and_mixed']}", f"{metrics['batches_started']} started")
        k4.metric("Alerts", f"{len(simulation_result['alerts'])}")
        final_vol = sum(float(t.get("volume", 0.0)) for t in simulation_result["final_snapshot"])
        total_working = 9.0 * float(working_cap)
        st.metric("Ending tank inventory utilisation", f"{100.0 * final_vol / total_working:.1f}%", f"{final_vol:,.0f} m³ of {total_working:,.0f} m³ working capacity")
        st.caption("Opening stock is seeded as already-settled crude in eight interchangeable tanks; one tank is available as the active blend/swing vessel. This is an explicit starting-inventory assumption. The economic KPI is productive tank-hours and inventory turnover, not forcing every vessel to remain full at every instant.")
        st.plotly_chart(gantt_figure(simulation_result["events"], 9), use_container_width=True)

        # Transparent economic screening: user-supplied assumptions, not quoted market values.
        horizon_days_econ = float(metrics["horizon_days"])
        shortfall_value = float(metrics["shortfall_m3"]) * float(cdu_margin_gbp_m3)
        total_mix_kwh = sum(float(b.get("mass_kg", 0.0)) * float(b.get("mixing_energy_j_kg", 0.0)) / 3_600_000.0 for b in simulation_result["batches"])
        mixing_cost = total_mix_kwh * float(electricity_gbp_kwh)
        ev = pd.DataFrame(simulation_result["events"])
        if not ev.empty:
            inv_by_time = ev.groupby("t")["volume"].sum()
            average_inventory = float(inv_by_time.mean())
        else:
            average_inventory = 0.0
        inventory_carry_cost = average_inventory * float(inventory_value_gbp_m3) * (float(inventory_carry_rate_pct) / 100.0) * horizon_days_econ / 365.0
        st.markdown("**Economic screening — editable user assumptions**")
        econ = pd.DataFrame([
            {"Measure": "Lost CDU contribution (screening)", "Calculated value": shortfall_value, "Basis": f"{metrics['shortfall_m3']:,.0f} m³ shortfall × £{cdu_margin_gbp_m3:,.2f}/m³"},
            {"Measure": "Mixer electricity cost (screening)", "Calculated value": mixing_cost, "Basis": f"{total_mix_kwh:,.0f} kWh × £{electricity_gbp_kwh:.2f}/kWh"},
            {"Measure": "Inventory carrying cost (screening)", "Calculated value": inventory_carry_cost, "Basis": f"{average_inventory:,.0f} m³ average inventory × £{inventory_value_gbp_m3:,.0f}/m³ × {inventory_carry_rate_pct:.1f}%/yr × {horizon_days_econ:.1f}/365"},
        ])
        econ["Calculated value"] = econ["Calculated value"].map(lambda v: f"£{v:,.0f}")
        st.dataframe(econ, hide_index=True, use_container_width=True)
        st.caption("Economic values are screening estimates from the rates entered in the sidebar. They exclude demurrage, quality downgrade, tank maintenance, heating, pumping, losses, tax and working-capital timing unless separately modelled.")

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
        max_h = days * 24.0
        selected_hour = st.slider("Simulation time (hours from start)", min_value=0.0, max_value=float(max_h), value=float(max_h), step=float(max(1, step_hours)))
        target_h = selected_hour
        event_times = [e["t"] for e in simulation_result["events"] if e["t"] <= target_h + 1e-9]
        selected_time = max(event_times) if event_times else 0.0
        selected_events = [e for e in simulation_result["events"] if abs(e["t"] - selected_time) < 1e-9]
        selected_events = sorted(selected_events, key=lambda e: e["tank"])
        st.plotly_chart(tank_3d_figure(selected_events, float(working_cap), water_bottom_pct=float(water_bottom_pct)), use_container_width=True)
        st.caption(f"Snapshot at Day {selected_time / 24.0:.2f} (Hour {selected_time:.1f}). Water-bottom band is a configurable visual assumption ({water_bottom_pct:.1f}% here), not measured BS&W. Dark sediment band indicates CII risk only; it does not predict sediment volume.")
        st.dataframe(pd.DataFrame([
            {"Tank": f"Tank {e['tank']}", "Role": "Available / swing" if e["status"] == "empty" else e["status"].title(), "Crude / material": "Blend" if e.get("composition") else (e.get("crude") or "—"), "Volume (m³)": e["volume"], "CII": e.get("cii")}
            for e in selected_events
        ]), hide_index=True, use_container_width=True)
    else:
        st.info("Run a valid simulation to inspect the tank farm in 3D.")

# --- CALCULATED CASE STUDIES
with tab_cases:
    st.subheader("Ten operating cases — calculated against the active assay database")
    st.write("Each case is a reproducible operating experiment. The active scenario switchboard changes the actual schedule; the table below explains the practice and the expected diagnostic response. Use the same assay and arrival plan when comparing cases.")
    cases = [
        ("01 — Balanced campaign", "OPTIMUM", "Stagger cargo ETAs, maintain a working refinery buffer, respect Stokes dwell, blend to the nominated recipe, and keep a swing/blend vessel available.", "High service level; low queued cargo; no premature draw; CII and energy checks passed."),
        ("02 — Cargo bunching", "TERRIBLE", "Nominate all cargoes for the same arrival time, overwhelming available receiving slots.", "Arrival queue / no-capacity alerts; delayed crude readiness; potential refinery shortfall."),
        ("03 — Slow receipt", "SUB-OPTIMUM", "Reduce active receipt rate to 30% of the configured value.", "Receiving tanks remain occupied longer; cargoes wait; downstream ready inventory can become constrained."),
        ("04 — Weak refinery buffer", "TERRIBLE", "Set buffer capacity to three hours, zero opening buffer and a two-hour reorder trigger.", "Shortfall risk rises because the CDU has little decoupling capacity from tank and blend-cycle delays."),
        ("05 — Over-mixing", "TERRIBLE", "Use 500 kW for eight hours and calculate specific mixing energy from the assay-derived batch mass.", "Energy-ceiling alert when P×t/m exceeds 50 J/kg; unnecessary energy cost and potential shear exposure."),
        ("06 — Unstable blend permitted", "TERRIBLE", "Disable the CII hard block so an at/above-threshold recipe can proceed for consequence demonstration.", "Critical CII alert and sediment-risk flag on the blend tank; this is a demonstration mode, not an operating recommendation."),
        ("07 — Excessive blend rate", "SUB-OPTIMUM", "Triple the aggregate blend draw rate, subject to the configured upper limit.", "Higher simultaneous source withdrawals; rate mismatch / readiness and tank allocation constraints become visible."),
        ("08 — Restricted discharge", "SUB-OPTIMUM", "Reduce blend-tank discharge capacity to 20% of its configured value.", "Blend vessel remains occupied longer; next batch may be delayed and refinery buffer can deplete."),
        ("09 — Conservative settling", "SUB-OPTIMUM", "Round settling dwell to at least 24-hour increments, increasing inventory tie-up.", "More crude remains unavailable in settling; the model reports readiness delays and any resulting shortfall."),
        ("10 — Late batch trigger", "TERRIBLE", "Raise the blend-start buffer trigger to 2.5 times the operator setting.", "Batch initiation is delayed until the buffer is drawn down further; lower trigger timing increases starvation exposure."),
    ]
    for title, grade, practice, response in cases:
        with st.expander(f"{title}  ·  {grade}", expanded=(title.startswith("01") or title.startswith("05") or title.startswith("06"))):
            st.markdown(f"**Practice:** {practice}")
            st.markdown(f"**Expected model response:** {response}")
    if simulation_result:
        st.markdown("### Active run — calculated outcome")
        m = simulation_result["metrics"]
        p = simulation_result["planned_blend_properties"]
        grade = "OPTIMUM" if m["service_level_pct"] >= 99.5 and not simulation_result["alerts"] else ("TERRIBLE" if m["service_level_pct"] < 95 or any(a["severity"] == "critical" for a in simulation_result["alerts"]) else "SUB-OPTIMUM")
        x1, x2, x3, x4 = st.columns(4)
        x1.metric("Run classification", grade)
        x2.metric("Service level", f"{m['service_level_pct']:.2f}%")
        x3.metric("Shortfall", f"{m['shortfall_m3']:,.0f} m³")
        x4.metric("Assay-based CII", f"{p['cii']:.3f}")
        if simulation_result["alerts"]:
            st.dataframe(pd.DataFrame(simulation_result["alerts"])[["day", "severity", "category", "message"]], hide_index=True, use_container_width=True)
        else:
            st.success("No scheduler alerts were raised in this run.")
    st.warning("The case grading is a transparent rule-based teaching classification, not an independently validated economic optimum. CII is a screening index; confirm compatibility with laboratory testing. Settling is an idealised Stokes estimate and should be calibrated to tank tests / operating data.")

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
