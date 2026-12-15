"""Stage 6 [AUTO]: Mechanistic Multi-Compartment Oral PBBM + Two-Compartment PBPK & Virtual Bioequivalence.

Model taxonomy enforced in this repository:
- PBPK (Physiologically Based Pharmacokinetics): bottom-up whole-body mechanistic organs,
  blood flows, tissue partition coefficients, enzymes/transporters (e.g., Simcyp, PK-Sim).
- PBBM (Physiologically Based Biopharmaceutics Modeling): GI-tract & formulation-focused PBPK
  linking particle size (D90), pH/bile-salt solubility, supersaturation/precipitation, and
  in vitro dissolution directly to systemic PK and Dissolution Safe Space (Clinically Relevant
  Specifications, CRS).
- PopPK (Population Pharmacokinetics): top-down empirical nonlinear mixed-effects (NLME)
  modeling of observed clinical plasma data (e.g., Monolix, NONMEM).

Hardware acceleration:
Single-profile reference integration uses SciPy solve_ivp (RK45). Large Monte Carlo Virtual
Bioequivalence (VBE) sweeps automatically use batched PyTorch RK4 on CUDA GPUs (such as an
NVIDIA RTX 3080) when available, and fall back identically to vectorized NumPy RK4 on CPU.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import t as student_t


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


@dataclass(frozen=True)
class PhysiologyState:
    """Gastrointestinal physiological state (Fasted, Fed, or PPI/Acid-Reducing Agent)."""

    name: str
    gastric_volume_ml: float
    intestinal_volume_ml: float
    gastric_emptying_per_h: float
    intestinal_transit_per_h: float
    gastric_ph: float
    intestinal_ph: float
    bile_solubility_multiplier: float  # relative to FaSSIF (=1.0)
    intestinal_radius_cm: float = 1.75


PHYSIOLOGY_PRESETS: Dict[str, PhysiologyState] = {
    "fasted": PhysiologyState(
        name="Fasted",
        gastric_volume_ml=250.0,
        intestinal_volume_ml=500.0,
        gastric_emptying_per_h=4.0,  # t1/2 ~ 10-15 min
        intestinal_transit_per_h=0.30,  # ~3.3 h transit
        gastric_ph=1.6,
        intestinal_ph=6.5,
        bile_solubility_multiplier=1.0,
    ),
    "fed": PhysiologyState(
        name="Fed (FDA High-Fat Meal)",
        gastric_volume_ml=500.0,
        intestinal_volume_ml=700.0,
        gastric_emptying_per_h=1.0,  # slowed gastric emptying
        intestinal_transit_per_h=0.25,
        gastric_ph=4.5,
        intestinal_ph=5.8,
        bile_solubility_multiplier=3.2,  # FeSSIF bile-salt micelle solubilization
    ),
    "ppi": PhysiologyState(
        name="Acid-Reduced (PPI / Elevated Gastric pH)",
        gastric_volume_ml=250.0,
        intestinal_volume_ml=500.0,
        gastric_emptying_per_h=3.6,
        intestinal_transit_per_h=0.30,
        gastric_ph=6.0,
        intestinal_ph=6.5,
        bile_solubility_multiplier=1.0,
    ),
}


@dataclass(frozen=True)
class PBBMParameters:
    """Mechanistic drug + formulation + systemic disposition parameters."""

    drug_name: str
    dose_mg: float
    # Physicochemical & formulation
    solubility_gastric_fasted_mg_ml: float
    solubility_gastric_ppi_mg_ml: float
    solubility_fassif_cryst_mg_ml: float
    supersaturation_ratio: float = 1.0  # >1.0 for ASD amorphous spring
    precipitation_rate_per_h: float = 0.0  # first-order crystallization rate in SI (1/h)
    particle_d90_um: float = 50.0
    diffusivity_cm2_s: float = 5.0e-6
    particle_density_mg_cm3: float = 1200.0
    # Optional controlled-release matrix rate cap (1/h); None = pure Noyes-Whitney particle dissolution
    release_rate_cap_per_h: Optional[float] = None
    # Absorption & First-Pass PBPK
    peff_cm_s: float = 3.0e-4
    fg_gut_availability: float = 0.90
    fu_plasma: float = 0.10
    cl_int_hepatic_l_h: float = 120.0
    qh_hepatic_blood_flow_l_h: float = 90.0
    # Two-compartment systemic disposition
    vc_l: float = 35.0
    vp_l: float = 55.0
    q12_l_h: float = 18.0
    cl_renal_l_h: float = 1.0

    def hepatic_availability_fh(self) -> float:
        """Well-stirred liver model: Fh = 1 - Eh."""
        cl_h = (self.qh_hepatic_blood_flow_l_h * self.fu_plasma * self.cl_int_hepatic_l_h) / (
            self.qh_hepatic_blood_flow_l_h + self.fu_plasma * self.cl_int_hepatic_l_h
        )
        eh = cl_h / self.qh_hepatic_blood_flow_l_h
        return max(0.05, 1.0 - eh)

    def total_clearance_l_h(self) -> float:
        cl_h = (self.qh_hepatic_blood_flow_l_h * self.fu_plasma * self.cl_int_hepatic_l_h) / (
            self.qh_hepatic_blood_flow_l_h + self.fu_plasma * self.cl_int_hepatic_l_h
        )
        return cl_h + self.cl_renal_l_h

    def noyes_whitney_z_ml_per_mg_h(self) -> float:
        """Hintz-Johnson / Noyes-Whitney dissolution coefficient z (mL / (mg * h))."""
        r0_cm = max(self.particle_d90_um * 0.5, 0.5) * 1.0e-4
        h_eff_cm = min(r0_cm, 30.0e-4)  # effective boundary layer capped at 30 um
        # z_s = 3 * D / (rho * r0 * h_eff) [cm^3 / (mg * s)] = [mL / (mg * s)]
        z_per_s = (3.0 * self.diffusivity_cm2_s) / (self.particle_density_mg_cm3 * r0_cm * h_eff_cm)
        return z_per_s * 3600.0


def _gastric_solubility(params: PBBMParameters, phys: PhysiologyState) -> float:
    """Interpolate gastric solubility by gastric pH between fasted (pH 1.6) and PPI (pH 6.0)."""
    frac = np.clip((phys.gastric_ph - 1.6) / (6.0 - 1.6), 0.0, 1.0)
    # Log-linear pH solubility interpolation (Henderson-Hasselbalch behavior)
    s_lo = max(params.solubility_gastric_fasted_mg_ml, 1e-6)
    s_hi = max(params.solubility_gastric_ppi_mg_ml, 1e-6)
    s_base = float(np.exp((1.0 - frac) * np.log(s_lo) + frac * np.log(s_hi)))
    if phys.bile_solubility_multiplier > 1.0:
        # Modest gastric solubilization in fed meal
        s_base *= 1.0 + 0.4 * (phys.bile_solubility_multiplier - 1.0)
    return s_base * params.supersaturation_ratio


def simulate_pbbm_scipy(
    params: PBBMParameters,
    physiology: PhysiologyState = PHYSIOLOGY_PRESETS["fasted"],
    t_end_h: float = 24.0,
    n_points: int = 241,
    rtol: float = 1e-8,
    atol: float = 1e-11,
) -> Dict[str, object]:
    """Reference SciPy RK45 integration of the 7-state oral PBBM + 2-comp PBPK ODE system.

    States (11 total):
      0..6  Reversible drug amounts (mg): [A_solid_st, A_diss_st, A_solid_si, A_diss_si,
            A_prec_si, A_central, A_periph]
      7..9  Irreversible mass-balance sinks (mg): [A_feces_loss, A_first_pass_loss, A_sys_elim]
      10    Continuous exposure integral (ng*h/mL): dAUC/dt = (A_central / Vc) * 1000
    """
    t_eval = np.linspace(0.0, t_end_h, n_points)
    z_nw = params.noyes_whitney_z_ml_per_mg_h()
    s_st = _gastric_solubility(params, physiology)
    s_si_cryst = params.solubility_fassif_cryst_mg_ml * physiology.bile_solubility_multiplier
    s_si_app = s_si_cryst * params.supersaturation_ratio

    ka_per_h = (2.0 * params.peff_cm_s * 3600.0) / physiology.intestinal_radius_cm
    f_first_pass = params.fg_gut_availability * params.hepatic_availability_fh()
    cl_tot = params.total_clearance_l_h()
    k10 = cl_tot / params.vc_l
    k12 = params.q12_l_h / params.vc_l
    k21 = params.q12_l_h / params.vp_l
    k_ge = physiology.gastric_emptying_per_h
    k_si = physiology.intestinal_transit_per_h
    v_st = physiology.gastric_volume_ml
    v_si = physiology.intestinal_volume_ml
    k_prec = params.precipitation_rate_per_h
    k_rel_cap = params.release_rate_cap_per_h

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        a_sol_st, a_dis_st, a_sol_si, a_dis_si, a_prec_si, a_cen, a_per = np.maximum(y[:7], 0.0)
        c_st = a_dis_st / v_st
        c_si = a_dis_si / v_si

        # Gastric dissolution (Noyes-Whitney, optionally capped by ER matrix release rate)
        r_diss_st = z_nw * a_sol_st * max(s_st - c_st, 0.0)
        if k_rel_cap is not None:
            r_diss_st = min(r_diss_st, k_rel_cap * a_sol_st)

        # Intestinal dissolution of original dosage solid
        r_diss_si = z_nw * a_sol_si * max(s_si_app - c_si, 0.0)
        if k_rel_cap is not None:
            r_diss_si = min(r_diss_si, k_rel_cap * a_sol_si)

        # Redissolution of crystalline precipitate (slower, governed by crystalline solubility)
        r_rediss_prec = 0.25 * z_nw * a_prec_si * max(s_si_cryst - c_si, 0.0)

        # Precipitation when dissolved concentration exceeds crystalline solubility (ASD parachute kinetics)
        r_prec_si = k_prec * max(c_si - s_si_cryst, 0.0) * v_si if k_prec > 0.0 else 0.0

        # Intestinal wall absorption
        r_abs = ka_per_h * a_dis_si

        da_sol_st = -r_diss_st - k_ge * a_sol_st
        da_dis_st = r_diss_st - k_ge * a_dis_st
        da_sol_si = k_ge * a_sol_st - r_diss_si - k_si * a_sol_si
        da_dis_si = k_ge * a_dis_st + r_diss_si + r_rediss_prec - r_prec_si - r_abs - k_si * a_dis_si
        da_prec_si = r_prec_si - r_rediss_prec - k_si * a_prec_si
        da_cen = f_first_pass * r_abs - (k10 + k12) * a_cen + k21 * a_per
        da_per = k12 * a_cen - k21 * a_per

        # Irreversible sinks closing exact mass balance: sum(dy[0:10]) == 0 identically
        da_feces = k_si * (a_sol_si + a_dis_si + a_prec_si)
        da_fp_loss = (1.0 - f_first_pass) * r_abs
        da_sys_elim = k10 * a_cen

        # Exact continuous plasma exposure integral (ng*h/mL), excluded from mass balance
        d_auc_ode = (a_cen / params.vc_l) * 1000.0

        return np.array([
            da_sol_st, da_dis_st, da_sol_si, da_dis_si, da_prec_si,
            da_cen, da_per, da_feces, da_fp_loss, da_sys_elim, d_auc_ode,
        ])

    y0 = np.zeros(11, dtype=float)
    y0[0] = params.dose_mg
    sol = solve_ivp(rhs, (0.0, t_end_h), y0, method="RK45", t_eval=t_eval, rtol=rtol, atol=atol)

    conc_ng_ml = (np.maximum(sol.y[5], 0.0) / params.vc_l) * 1000.0
    cmax_idx = int(np.argmax(conc_ng_ml))
    auc_0_t = _trapz(conc_ng_ml, sol.t)
    auc_0_t_ode = float(sol.y[10, -1])

    # Exact mass balance audit across all 10 mass states at every evaluated time point
    total_mass_series = np.sum(sol.y[:10, :], axis=0)
    mass_abs_err = float(np.max(np.abs(total_mass_series - params.dose_mg)))
    mass_rel_err = mass_abs_err / max(params.dose_mg, 1e-12)
    min_state_mg = float(np.min(sol.y[:10, :]))

    # Exact ODE-integrated mass absorbed across gut wall: systemic remaining + eliminated + first-pass loss
    absorbed_mg = float(sol.y[5, -1] + sol.y[6, -1] + sol.y[8, -1] + sol.y[9, -1])
    fa_pct = min(100.0, max(0.0, (absorbed_mg / params.dose_mg) * 100.0))
    precip_peak_pct = (float(np.max(sol.y[4])) / params.dose_mg) * 100.0

    end_gi_pct = float(np.sum(sol.y[:5, -1]) / params.dose_mg * 100.0)
    end_sys_pct = float(np.sum(sol.y[5:7, -1]) / params.dose_mg * 100.0)
    end_feces_pct = float(sol.y[7, -1] / params.dose_mg * 100.0)
    end_fp_pct = float(sol.y[8, -1] / params.dose_mg * 100.0)
    end_elim_pct = float(sol.y[9, -1] / params.dose_mg * 100.0)

    return {
        "drug_name": params.drug_name,
        "physiology": physiology.name,
        "particle_d90_um": params.particle_d90_um,
        "times_h": [round(float(x), 4) for x in sol.t],
        "conc_ng_ml": [round(float(x), 4) for x in conc_ng_ml],
        "cmax_ng_ml": round(float(conc_ng_ml[cmax_idx]), 3),
        "tmax_h": round(float(sol.t[cmax_idx]), 3),
        "auc_0_t_ng_h_ml": round(float(auc_0_t), 3),
        "auc_0_t_ode_ng_h_ml": round(auc_0_t_ode, 3),
        "fa_pct": round(float(fa_pct), 2),
        "fh_pct": round(float(params.hepatic_availability_fh() * 100.0), 2),
        "peak_precipitated_pct": round(float(precip_peak_pct), 2),
        "mass_balance_max_abs_err_mg": float(f"{mass_abs_err:.3e}"),
        "mass_balance_rel_err": float(f"{mass_rel_err:.3e}"),
        "min_state_mg": float(f"{min_state_mg:.3e}"),
        "mass_breakdown_end_pct": {
            "gi_remaining_pct": round(end_gi_pct, 3),
            "systemic_remaining_pct": round(end_sys_pct, 3),
            "feces_unabsorbed_pct": round(end_feces_pct, 3),
            "first_pass_loss_pct": round(end_fp_pct, 3),
            "systemic_eliminated_pct": round(end_elim_pct, 3),
        },
    }


def _simulate_population_rk4_numpy(
    n_subjects: int,
    dose_mg: float,
    z_nw: np.ndarray,
    s_st: np.ndarray,
    s_si_cryst: np.ndarray,
    s_si_app: np.ndarray,
    ka_per_h: np.ndarray,
    f_fp: np.ndarray,
    k10: np.ndarray,
    k12: np.ndarray,
    k21: np.ndarray,
    vc_l: np.ndarray,
    k_ge: np.ndarray,
    k_si: np.ndarray,
    v_st: np.ndarray,
    v_si: np.ndarray,
    k_prec: np.ndarray,
    k_rel_cap: Optional[np.ndarray],
    t_end_h: float,
    dt_h: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized NumPy RK4 integrator across N virtual subjects simultaneously."""
    n_steps = int(round(t_end_h / dt_h))
    y = np.zeros((7, n_subjects), dtype=np.float64)
    y[0, :] = dose_mg

    cmax = np.zeros(n_subjects, dtype=np.float64)
    auc = np.zeros(n_subjects, dtype=np.float64)
    prev_c = np.zeros(n_subjects, dtype=np.float64)

    def _deriv(st: np.ndarray) -> np.ndarray:
        a_sol_st, a_dis_st, a_sol_si, a_dis_si, a_prec_si, a_cen, a_per = np.maximum(st, 0.0)
        c_st = a_dis_st / v_st
        c_si = a_dis_si / v_si

        r_diss_st = z_nw * a_sol_st * np.maximum(s_st - c_st, 0.0)
        r_diss_si = z_nw * a_sol_si * np.maximum(s_si_app - c_si, 0.0)
        if k_rel_cap is not None:
            r_diss_st = np.minimum(r_diss_st, k_rel_cap * a_sol_st)
            r_diss_si = np.minimum(r_diss_si, k_rel_cap * a_sol_si)

        r_rediss_prec = 0.25 * z_nw * a_prec_si * np.maximum(s_si_cryst - c_si, 0.0)
        r_prec_si = k_prec * np.maximum(c_si - s_si_cryst, 0.0) * v_si
        r_abs = ka_per_h * a_dis_si

        return np.vstack(
            [
                -r_diss_st - k_ge * a_sol_st,
                r_diss_st - k_ge * a_dis_st,
                k_ge * a_sol_st - r_diss_si - k_si * a_sol_si,
                k_ge * a_dis_st + r_diss_si + r_rediss_prec - r_prec_si - r_abs - k_si * a_dis_si,
                r_prec_si - r_rediss_prec - k_si * a_prec_si,
                f_fp * r_abs - (k10 + k12) * a_cen + k21 * a_per,
                k12 * a_cen - k21 * a_per,
            ]
        )

    for _ in range(n_steps):
        k1 = _deriv(y)
        k2 = _deriv(y + 0.5 * dt_h * k1)
        k3 = _deriv(y + 0.5 * dt_h * k2)
        k4 = _deriv(y + dt_h * k3)
        y = np.maximum(y + (dt_h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), 0.0)
        c_now = (y[5, :] / vc_l) * 1000.0
        cmax = np.maximum(cmax, c_now)
        auc += 0.5 * (prev_c + c_now) * dt_h
        prev_c = c_now

    return cmax, auc


def _simulate_population_rk4_torch(
    n_subjects: int,
    dose_mg: float,
    z_nw: np.ndarray,
    s_st: np.ndarray,
    s_si_cryst: np.ndarray,
    s_si_app: np.ndarray,
    ka_per_h: np.ndarray,
    f_fp: np.ndarray,
    k10: np.ndarray,
    k12: np.ndarray,
    k21: np.ndarray,
    vc_l: np.ndarray,
    k_ge: np.ndarray,
    k_si: np.ndarray,
    v_st: np.ndarray,
    v_si: np.ndarray,
    k_prec: np.ndarray,
    k_rel_cap: Optional[np.ndarray],
    t_end_h: float,
    dt_h: float,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """GPU-accelerated PyTorch CUDA RK4 integrator across N virtual subjects simultaneously."""
    import torch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_label = f"cuda:{torch.cuda.get_device_name(0)}" if dev.type == "cuda" else "torch:cpu"

    def _t(arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(arr, dtype=torch.float64, device=dev)

    t_z = _t(z_nw)
    t_sst = _t(s_st)
    t_sc = _t(s_si_cryst)
    t_sa = _t(s_si_app)
    t_ka = _t(ka_per_h)
    t_ffp = _t(f_fp)
    t_k10 = _t(k10)
    t_k12 = _t(k12)
    t_k21 = _t(k21)
    t_vc = _t(vc_l)
    t_kge = _t(k_ge)
    t_ksi = _t(k_si)
    t_vst = _t(v_st)
    t_vsi = _t(v_si)
    t_kp = _t(k_prec)
    t_cap = _t(k_rel_cap) if k_rel_cap is not None else None

    y = torch.zeros((7, n_subjects), dtype=torch.float64, device=dev)
    y[0, :] = dose_mg
    cmax = torch.zeros(n_subjects, dtype=torch.float64, device=dev)
    auc = torch.zeros(n_subjects, dtype=torch.float64, device=dev)
    prev_c = torch.zeros(n_subjects, dtype=torch.float64, device=dev)
    zero = torch.tensor(0.0, dtype=torch.float64, device=dev)

    def _deriv(st: torch.Tensor) -> torch.Tensor:
        s = torch.clamp(st, min=0.0)
        a_sol_st, a_dis_st, a_sol_si, a_dis_si, a_prec_si, a_cen, a_per = (
            s[0], s[1], s[2], s[3], s[4], s[5], s[6]
        )
        c_st = a_dis_st / t_vst
        c_si = a_dis_si / t_vsi

        r_diss_st = t_z * a_sol_st * torch.maximum(t_sst - c_st, zero)
        r_diss_si = t_z * a_sol_si * torch.maximum(t_sa - c_si, zero)
        if t_cap is not None:
            r_diss_st = torch.minimum(r_diss_st, t_cap * a_sol_st)
            r_diss_si = torch.minimum(r_diss_si, t_cap * a_sol_si)

        r_rediss_prec = 0.25 * t_z * a_prec_si * torch.maximum(t_sc - c_si, zero)
        r_prec_si = t_kp * torch.maximum(c_si - t_sc, zero) * t_vsi
        r_abs = t_ka * a_dis_si

        return torch.stack(
            [
                -r_diss_st - t_kge * a_sol_st,
                r_diss_st - t_kge * a_dis_st,
                t_kge * a_sol_st - r_diss_si - t_ksi * a_sol_si,
                t_kge * a_dis_st + r_diss_si + r_rediss_prec - r_prec_si - r_abs - t_ksi * a_dis_si,
                r_prec_si - r_rediss_prec - t_ksi * a_prec_si,
                t_ffp * r_abs - (t_k10 + t_k12) * a_cen + t_k21 * a_per,
                t_k12 * a_cen - t_k21 * a_per,
            ],
            dim=0,
        )

    n_steps = int(round(t_end_h / dt_h))
    with torch.no_grad():
        for _ in range(n_steps):
            k1 = _deriv(y)
            k2 = _deriv(y + 0.5 * dt_h * k1)
            k3 = _deriv(y + 0.5 * dt_h * k2)
            k4 = _deriv(y + dt_h * k3)
            y = torch.clamp(y + (dt_h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), min=0.0)
            c_now = (y[5, :] / t_vc) * 1000.0
            cmax = torch.maximum(cmax, c_now)
            auc = auc + 0.5 * (prev_c + c_now) * dt_h
            prev_c = c_now

    return cmax.cpu().numpy(), auc.cpu().numpy(), dev_label


def run_virtual_bioequivalence_sweep(
    ref_params: PBBMParameters,
    sweep_axis: str,  # "particle_d90_um" or "release_rate_cap_per_h"
    sweep_values: Sequence[float],
    physiology: PhysiologyState = PHYSIOLOGY_PRESETS["fasted"],
    n_virtual_subjects: int = 500,
    n_crossover_trial_size: int = 36,
    t_end_h: float = 24.0,
    dt_h: float = 0.025,
    seed: int = 2026,
    device: str = "auto",
) -> Dict[str, object]:
    """Run paired crossover Monte Carlo Virtual Bioequivalence (VBE) to map Dissolution Safe Space.

    Uses matched virtual subjects (crossover design with physiological IIV + intra-subject
    formulation variability) to compute the exact 90% Two-One-Sided Test (TOST) confidence
    interval for Geometric Mean Ratio (Test / Reference) of Cmax and AUC against 80.0-125.0%.
    """
    if sweep_axis not in {"particle_d90_um", "release_rate_cap_per_h"}:
        raise ValueError("sweep_axis must be 'particle_d90_um' or 'release_rate_cap_per_h'.")

    use_torch = False
    backend_used = "numpy:cpu"
    if device in {"auto", "cuda"}:
        try:
            import torch

            if torch.cuda.is_available():
                use_torch = True
        except Exception:
            use_torch = False

    rng = np.random.default_rng(seed)

    def _lognormal_iiv(cv: float) -> np.ndarray:
        sigma = np.sqrt(np.log(1.0 + cv**2))
        return np.exp(rng.normal(-0.5 * sigma**2, sigma, size=n_virtual_subjects))

    # Shared virtual population physiological random effects (crossover design)
    eta_kge = _lognormal_iiv(0.25)
    eta_ksi = _lognormal_iiv(0.20)
    eta_vsi = _lognormal_iiv(0.20)
    eta_peff = _lognormal_iiv(0.22)
    eta_cl = _lognormal_iiv(0.28)
    eta_vc = _lognormal_iiv(0.22)
    eta_sol = _lognormal_iiv(0.18)

    def _run_arm(arm_params: PBBMParameters, intra_seed_offset: int) -> Tuple[np.ndarray, np.ndarray]:
        nonlocal backend_used
        rng_intra = np.random.default_rng(seed + intra_seed_offset)
        # Modest intra-subject residual variability (~8% CV)
        eps_intra_abs = np.exp(rng_intra.normal(0.0, 0.075, size=n_virtual_subjects))
        eps_intra_cl = np.exp(rng_intra.normal(0.0, 0.06, size=n_virtual_subjects))

        z_nw = np.full(n_virtual_subjects, arm_params.noyes_whitney_z_ml_per_mg_h()) * eps_intra_abs
        s_st = np.full(n_virtual_subjects, _gastric_solubility(arm_params, physiology)) * eta_sol
        s_si_c = np.full(
            n_virtual_subjects,
            arm_params.solubility_fassif_cryst_mg_ml * physiology.bile_solubility_multiplier,
        ) * eta_sol
        s_si_a = s_si_c * arm_params.supersaturation_ratio
        ka = np.full(
            n_virtual_subjects,
            (2.0 * arm_params.peff_cm_s * 3600.0) / physiology.intestinal_radius_cm,
        ) * eta_peff
        f_fp = np.full(
            n_virtual_subjects,
            arm_params.fg_gut_availability * arm_params.hepatic_availability_fh(),
        )
        vc = np.full(n_virtual_subjects, arm_params.vc_l) * eta_vc
        cl_tot = np.full(n_virtual_subjects, arm_params.total_clearance_l_h()) * eta_cl * eps_intra_cl
        k10 = cl_tot / vc
        k12 = np.full(n_virtual_subjects, arm_params.q12_l_h) / vc
        k21 = np.full(n_virtual_subjects, arm_params.q12_l_h / arm_params.vp_l)
        k_ge = np.full(n_virtual_subjects, physiology.gastric_emptying_per_h) * eta_kge
        k_si = np.full(n_virtual_subjects, physiology.intestinal_transit_per_h) * eta_ksi
        v_st = np.full(n_virtual_subjects, physiology.gastric_volume_ml)
        v_si = np.full(n_virtual_subjects, physiology.intestinal_volume_ml) * eta_vsi
        k_prec = np.full(n_virtual_subjects, arm_params.precipitation_rate_per_h)
        k_cap = (
            np.full(n_virtual_subjects, arm_params.release_rate_cap_per_h) * eps_intra_abs
            if arm_params.release_rate_cap_per_h is not None
            else None
        )

        # Keep dt small enough for explicit RK4 stability with fast dissolution rates
        max_rate = float(np.max(z_nw * s_st)) if k_cap is None else float(np.max(k_cap))
        dt_eff = min(dt_h, 0.25 / max(max_rate, 10.0))
        dt_eff = max(dt_eff, 0.005)

        if use_torch:
            cm, au, dev_label = _simulate_population_rk4_torch(
                n_virtual_subjects, arm_params.dose_mg, z_nw, s_st, s_si_c, s_si_a,
                ka, f_fp, k10, k12, k21, vc, k_ge, k_si, v_st, v_si, k_prec, k_cap,
                t_end_h, dt_eff,
            )
            backend_used = dev_label
            return cm, au

        cm, au = _simulate_population_rk4_numpy(
            n_virtual_subjects, arm_params.dose_mg, z_nw, s_st, s_si_c, s_si_a,
            ka, f_fp, k10, k12, k21, vc, k_ge, k_si, v_st, v_si, k_prec, k_cap,
            t_end_h, dt_eff,
        )
        backend_used = "numpy:cpu"
        return cm, au

    ref_cmax, ref_auc = _run_arm(ref_params, intra_seed_offset=100)
    t_crit = float(student_t.ppf(0.95, df=max(n_crossover_trial_size - 2, 1)))

    sweep_rows: List[Dict[str, object]] = []
    safe_space_values: List[float] = []

    for idx, val in enumerate(sweep_values):
        kw = asdict(ref_params)
        kw[sweep_axis] = float(val)
        test_params = PBBMParameters(**kw)
        test_cmax, test_auc = _run_arm(test_params, intra_seed_offset=200 + idx)

        log_ratio_cmax = np.log(np.maximum(test_cmax, 1e-9) / np.maximum(ref_cmax, 1e-9))
        log_ratio_auc = np.log(np.maximum(test_auc, 1e-9) / np.maximum(ref_auc, 1e-9))

        def _tost_90_ci(log_ratios: np.ndarray) -> Tuple[float, float, float]:
            mean_lr = float(np.mean(log_ratios))
            sd_lr = float(np.std(log_ratios, ddof=1))
            # Standard error scaled to a realistic pivotal crossover trial size (N = n_crossover_trial_size)
            se = sd_lr / np.sqrt(n_crossover_trial_size)
            gmr = float(np.exp(mean_lr)) * 100.0
            ci_lo = float(np.exp(mean_lr - t_crit * se)) * 100.0
            ci_hi = float(np.exp(mean_lr + t_crit * se)) * 100.0
            return round(gmr, 2), round(ci_lo, 2), round(ci_hi, 2)

        gmr_c, lo_c, hi_c = _tost_90_ci(log_ratio_cmax)
        gmr_a, lo_a, hi_a = _tost_90_ci(log_ratio_auc)
        be_cmax = (lo_c >= 80.0) and (hi_c <= 125.0)
        be_auc = (lo_a >= 80.0) and (hi_a <= 125.0)
        be_pass = be_cmax and be_auc
        if be_pass:
            safe_space_values.append(float(val))

        sweep_rows.append(
            {
                sweep_axis: round(float(val), 4),
                "cmax_gmr_pct": gmr_c,
                "cmax_ci90_lo_pct": lo_c,
                "cmax_ci90_hi_pct": hi_c,
                "auc_gmr_pct": gmr_a,
                "auc_ci90_lo_pct": lo_a,
                "auc_ci90_hi_pct": hi_a,
                "be_pass_cmax": be_cmax,
                "be_pass_auc": be_auc,
                "be_pass_overall": be_pass,
            }
        )

    return {
        "drug_name": ref_params.drug_name,
        "physiology": physiology.name,
        "sweep_axis": sweep_axis,
        "reference_value": getattr(ref_params, sweep_axis),
        "n_virtual_subjects": n_virtual_subjects,
        "pivotal_crossover_n": n_crossover_trial_size,
        "compute_backend": backend_used,
        "be_bounds_pct": [80.0, 125.0],
        "safe_space_min": min(safe_space_values) if safe_space_values else None,
        "safe_space_max": max(safe_space_values) if safe_space_values else None,
        "n_passing_variants": len(safe_space_values),
        "n_total_variants": len(sweep_rows),
        "sweep_results": sweep_rows,
    }
