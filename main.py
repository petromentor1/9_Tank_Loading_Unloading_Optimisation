from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds

# ==============================================================================
# 1. PHYSICAL CONSTANTS & THERMO-HYDRAULIC CORRELATIONS
# ==============================================================================
G_ACCEL = 9.81          # m/s^2
RHO_BRINE = 1025.0      # kg/m^3 typical free/entrained brine density

def api_to_sg(api: float) -> float:
    return 141.5 / (api + 131.5)

def sg_to_api(sg: float) -> float:
    return (141.5 / max(sg, 1e-6)) - 131.5

def vcf_60f(temp_f: float, alpha_60: float = 0.00048) -> float:
    """Volume Correction Factor (API MPMS Ch. 11.1 style quadratic approximation)."""
    dt = temp_f - 60.0
    return float(np.exp(-alpha_60 * dt - 0.5 * (alpha_60 ** 2) * (dt ** 2)))

def oil_density_kg_m3(api: float, temp_f: float) -> float:
    sg60 = api_to_sg(api)
    return sg60 * vcf_60f(temp_f) * 999.016

def refutas_vbi(cst: float) -> float:
    return float(14.534 * np.log(np.log(max(cst, 0.5) + 0.8)) + 10.975)

def cst_from_vbi(vbi: float) -> float:
    val = np.exp((vbi - 10.975) / 14.534)
    return float(np.exp(np.clip(val, 0.0, 20.0)) - 0.8)

def stokes_settling_m_hr(rho_oil: float, visc_cp: float, droplet_um: float = 150.0, rho_water: float = RHO_BRINE) -> float:
    """Stokes' Law settling rate (m/hr) for dispersed water droplets in crude oil."""
    d_m = droplet_um * 1e-6
    mu_pa_s = max(visc_cp, 0.2) * 1e-3
    delta_rho = max(rho_water - rho_oil, 1.0)
    v_m_s = (G_ACCEL * delta_rho * (d_m ** 2)) / (18.0 * mu_pa_s)
    return float(v_m_s * 3600.0)

def sara_cii(sat: float, aro: float, res: float, asp: float) -> float:
    """Colloidal Instability Index (CII) = (Saturates + Asphaltenes) / (Aromatics + Resins)."""
    denom = max(aro + res, 1e-6)
    return float((sat + asp) / denom)

def vessel_aer_cii(fuel_tonnes: float, cf_gco2_per_g: float, dwt: float, dist_nm: float) -> float:
    """Attained Operational CII (AER) in gCO2 / (DWT * nm)."""
    return float((fuel_tonnes * 1e6 * cf_gco2_per_g) / max(dwt * dist_nm, 1e-6))

# ==============================================================================
# 2. DETAILED CRUDE ASSAY & TANK STATE MODELS
# ==============================================================================
@dataclass
class CrudeAssay:
    name: str
    api: float
    sulfur_wt: float
    tan: float
    cetane_index: float
    distillate_yield: float     # Middle distillate + conversion yield fraction
    visc_50c_cst: float
    temp_f: float
    s_bn: float                 # Solubility Blending Number
    i_n: float                  # Asphaltene Insolubility Number
    sara: dict                  # {"sat", "aro", "res", "asp"}
    cost_bbl: float

    @property
    def cii(self) -> float:
        return sara_cii(**self.sara)

@dataclass
class TankState:
    tank_id: str
    crude: CrudeAssay
    volume_bbl: float           # Current observed volume (bbl)
    nominal_bbl: float = 650_000.0
    heel_pct: float = 0.10
    safe_fill_pct: float = 0.90
    free_water_bbl: float = 0.0
    settled_hours: float = 24.0
    min_settling_hours: float = 18.0
    temp_f: float = 105.0
    is_filling: bool = False
    is_drawing: bool = False
    diagnostics: list = field(default_factory=list)

    @property
    def min_vol_bbl(self) -> float:
        return self.nominal_bbl * self.heel_pct

    @property
    def max_vol_bbl(self) -> float:
        return self.nominal_bbl * self.safe_fill_pct

    @property
    def available_ullage_bbl(self) -> float:
        return max(0.0, self.max_vol_bbl - self.volume_bbl - self.free_water_bbl)

    def step_physics(self, dt_hours: float, ambient_f: float = 68.0, ua_mw_per_f: float = 0.08):
        """Advances thermal cooling, Stokes brine settling, and engineering diagnostics."""
        self.diagnostics.clear()
        rho_o = oil_density_kg_m3(self.crude.api, self.temp_f)

        # 1. Thermal decay toward ambient (simplified lumped heat capacity)
        mass_kg = max(self.volume_bbl * 0.158987 * rho_o, 1e5)
        cp_j_kg_k = 1950.0  # ~0.466 BTU/(lb*F) typical crude heat capacity
        delta_t_f = self.temp_f - ambient_f
        q_btu_hr = ua_mw_per_f * 1e6 * 3.41214 * delta_t_f
        q_j_hr = q_btu_hr * 1055.06
        d_temp_c = -(q_j_hr * dt_hours) / (mass_kg * cp_j_kg_k)
        self.temp_f = float(self.temp_f + d_temp_c * 1.8)

        # 2. Temperature-adjusted viscosity ( Walther / Arrhenius approximation )
        visc_now_cst = cst_from_vbi(
            refutas_vbi(self.crude.visc_50c_cst) + 0.025 * (122.0 - self.temp_f)
        )

        # 3. Stokes settling & brine dewatering progress when not actively filling
        settling_rate_m_hr = stokes_settling_m_hr(rho_o, visc_now_cst, droplet_um=140.0)
        if not self.is_filling:
            self.settled_hours += dt_hours
            if self.free_water_bbl > 0 and self.settled_hours >= 6.0:
                # Drain up to 35% of settled free water per step once settled
                drained = min(self.free_water_bbl, self.free_water_bbl * 0.35)
                self.free_water_bbl -= drained
                self.diagnostics.append(f"Drained {drained:,.0f} bbl settled brine (Stokes rate {settling_rate_m_hr:.2f} m/hr).")
        else:
            self.settled_hours = 0.0
            self.diagnostics.append("Tank actively receiving cargo: settling timer reset to 0h.")

        # 4. Engineering guardrails & educational alerts for young engineers
        if self.volume_bbl < self.min_vol_bbl:
            self.diagnostics.append(f"ALERT: Below minimum heel ({self.min_vol_bbl:,.0f} bbl) — floating roof/pump cavitation risk.")
        if self.volume_bbl + self.free_water_bbl > self.max_vol_bbl:
            self.diagnostics.append(f"ALERT: Exceeds safe fill limit ({self.max_vol_bbl:,.0f} bbl) — HHLA / thermal expansion risk.")
        if self.is_filling and self.is_drawing:
            self.diagnostics.append("VIOLATION: Simultaneous fill & draw — BS&W/blend disturbance risk.")
        if not self.is_filling and self.settled_hours < self.min_settling_hours and self.free_water_bbl > 500:
            self.diagnostics.append(f"HOLD: Settled {self.settled_hours:.1f}h / {self.min_settling_hours:.1f}h required before CDU draw.")
        if visc_now_cst > 60.0:
            self.diagnostics.append(f"VISCOSITY WARNING: {visc_now_cst:.1f} cSt at {self.temp_f:.1f}F — verify line heating & pump head.")
        if self.crude.cii > 0.85:
            self.diagnostics.append(f"CII WARNING: Crude CII={self.crude.cii:.2f} (>0.85) — monitor asphaltene stability in blends.")

        return {
            "tank": self.tank_id,
            "temp_f": round(self.temp_f, 1),
            "visc_cst": round(visc_now_cst, 1),
            "free_water_bbl": round(self.free_water_bbl, 0),
            "settled_hr": round(self.settled_hours, 1),
            "stokes_m_hr": round(settling_rate_m_hr, 3),
            "crude_cii": round(self.crude.cii, 3),
            "notes": " | ".join(self.diagnostics) if self.diagnostics else "Nominal",
        }

# ==============================================================================
# 3. BLEND PHYSICS AUDITOR (HEADER FEED TO CDU + CII + VISCOSITY + ASPHALTENES)
# ==============================================================================
def evaluate_header_blend(streams: list[tuple[CrudeAssay, float]]) -> dict:
    """Evaluates CDU header blend using mass/volume weights, Refutas viscosity, and SARA CII."""
    tot_bbl = sum(vol for _, vol in streams)
    if tot_bbl <= 0:
        return {"error": "Zero CDU feed"}

    api_mix = sum(c.api * v for c, v in streams) / tot_bbl
    s_mix = sum(c.sulfur_wt * v for c, v in streams) / tot_bbl
    tan_mix = sum(c.tan * v for c, v in streams) / tot_bbl
    cetane_mix = sum(c.cetane_index * v for c, v in streams) / tot_bbl
    dist_mix = sum(c.distillate_yield * v for c, v in streams) / tot_bbl
    vbi_mix = sum(refutas_vbi(c.visc_50c_cst) * v for c, v in streams) / tot_bbl
    visc_50c_mix = cst_from_vbi(vbi_mix)

    sat_mix = sum(c.sara["sat"] * v for c, v in streams) / tot_bbl
    aro_mix = sum(c.sara["aro"] * v for c, v in streams) / tot_bbl
    res_mix = sum(c.sara["res"] * v for c, v in streams) / tot_bbl
    asp_mix = sum(c.sara["asp"] * v for c, v in streams) / tot_bbl
    cii_mix = sara_cii(sat_mix, aro_mix, res_mix, asp_mix)

    s_bn_mix = sum(c.s_bn * v for c, v in streams) / tot_bbl
    max_in = max(c.i_n for c, v in streams if v > 0)

    return {
        "total_bbl": round(tot_bbl, 0),
        "api": round(api_mix, 2),
        "sulfur_wt": round(s_mix, 2),
        "tan": round(tan_mix, 2),
        "cetane": round(cetane_mix, 1),
        "distillate_yield": round(dist_mix * 100, 1),
        "visc_50c_cst": round(visc_50c_mix, 1),
        "blend_cii": round(cii_mix, 3),
        "s_bn": round(s_bn_mix, 1),
        "max_i_n": round(max_in, 1),
        "asphaltene_safe": bool(s_bn_mix > max_in and cii_mix <= 0.90),
    }

# Demo run showing physics diagnostics for young engineers
basrah_h = CrudeAssay("Basrah_Heavy", 24.7, 3.50, 0.45, 44.0, 0.56, 115.0, 118.0, 92.0, 38.0,
                      {"sat": 0.34, "aro": 0.36, "res": 0.18, "asp": 0.12}, 71.50)
kirkuk   = CrudeAssay("Kirkuk", 33.8, 2.15, 0.18, 51.0, 0.63, 11.0, 95.0, 78.0, 26.0,
                      {"sat": 0.48, "aro": 0.34, "res": 0.13, "asp": 0.05}, 76.10)

tk1 = TankState("TK-101", basrah_h, volume_bbl=520_000, free_water_bbl=4_500, settled_hours=4.0, min_settling_hours=18.0, temp_f=118.0, is_filling=False, is_drawing=True)
tk2 = TankState("TK-102", kirkuk, volume_bbl=410_000, free_water_bbl=800, settled_hours=24.0, min_settling_hours=12.0, temp_f=95.0, is_filling=False, is_drawing=True)

df_diag = pd.DataFrame([tk1.step_physics(12.0), tk2.step_physics(12.0)])
print(df_diag.to_string(index=False))
print("\nHeader Blend Physics:", evaluate_header_blend([(basrah_h, 44_000), (kirkuk, 91_000)]))
print("Sample Suezmax Voyage AER CII (gCO2/DWT-nm):", round(vessel_aer_cii(38.0, 3.114, 160_000, 340.0), 3))
