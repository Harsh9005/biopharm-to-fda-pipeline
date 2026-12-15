"""Stage 6 [AUTO]: Biopharmaceutics Parameter Sensitivity Analysis (PSA) & Risk Assessment.

Quantifies how Critical Material Attributes (CMAs), formulation parameters, and GI
physiological shifts drive clinical exposure (Cmax and AUC) in mechanistic PBBM:
1. Local One-at-a-Time (OAT) Tornado Analysis + central-difference log-log elasticities
   identifying which attributes breach the 80-125% bioequivalence window (-20% / +25%).
2. Global Latin Hypercube Sampling (LHS) multi-parameter sweep computing Spearman rank
   correlations and Partial Rank Correlation Coefficients (PRCC) via batched PyTorch CUDA
   or vectorized NumPy RK4 integration.
3. Automated Biopharmaceutics Risk Tiering (HIGH / MODERATE / LOW) and phase-appropriate
   CMC Control Strategy recommendations.

All logic is implemented cleanly from scratch in Python using SciPy and NumPy/PyTorch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr

from .pbpk_pbbm import (
    PBBMParameters,
    PHYSIOLOGY_PRESETS,
    PhysiologyState,
    _gastric_solubility,
    _simulate_population_rk4_numpy,
    _simulate_population_rk4_torch,
    simulate_pbbm_scipy,
)


@dataclass(frozen=True)
class PSAParameterSpec:
    """Definition of one formulation or physiological parameter in Biopharmaceutics PSA."""

    key: str
    label: str
    short_label: str
    units: str
    domain: str  # "CMA / Formulation" or "GI Physiology"
    target: str  # "params" or "physiology"
    low_value: float
    base_value: float
    high_value: float
    control_strategy: str


def default_solubra_psa_specs(
    params: PBBMParameters,
    physiology: PhysiologyState = PHYSIOLOGY_PRESETS["fasted"],
) -> List[PSAParameterSpec]:
    """Clinically relevant formulation (CMA) and GI physiological risk bounds for a BCS IIb ASD."""
    return [
        PSAParameterSpec(
            key="particle_d90_um",
            label="API / granule particle size (D90)",
            short_label="Particle D90",
            units="um",
            domain="CMA / Formulation",
            target="params",
            low_value=15.0,
            base_value=params.particle_d90_um,
            high_value=110.0,
            control_strategy="Enforce commercial PSD specification D90 <= 55 um (laser diffraction) backed by VBE Safe Space.",
        ),
        PSAParameterSpec(
            key="supersaturation_ratio",
            label="ASD supersaturation spring ratio",
            short_label="ASD spring ratio",
            units="fold",
            domain="CMA / Formulation",
            target="params",
            low_value=2.0,
            base_value=params.supersaturation_ratio,
            high_value=7.5,
            control_strategy="Control amorphous state (XRPD/mDSC) and drug-to-polymer ratio during spray drying and stability.",
        ),
        PSAParameterSpec(
            key="solubility_fassif_cryst_mg_ml",
            label="FaSSIF crystalline solubility",
            short_label="FaSSIF solubility",
            units="mg/mL",
            domain="CMA / Formulation",
            target="params",
            low_value=round(params.solubility_fassif_cryst_mg_ml * 0.5, 5),
            base_value=params.solubility_fassif_cryst_mg_ml,
            high_value=round(params.solubility_fassif_cryst_mg_ml * 2.0, 5),
            control_strategy="Monitor API solid form/polymorph purity and biorelevant FaSSIF dissolution sink margin.",
        ),
        PSAParameterSpec(
            key="precipitation_rate_per_h",
            label="In vivo precipitation rate (k_prec)",
            short_label="Precipitation k_prec",
            units="1/h",
            domain="CMA / Formulation",
            target="params",
            low_value=round(params.precipitation_rate_per_h * 0.35, 4),
            base_value=params.precipitation_rate_per_h,
            high_value=round(params.precipitation_rate_per_h * 2.5, 4),
            control_strategy="Screen HPMCAS/PVPVA polymer grade in two-stage GIS transfer assay to hold parachute stability.",
        ),
        PSAParameterSpec(
            key="gastric_ph",
            label="Gastric pH (fasted to PPI shift)",
            short_label="Gastric pH (PPI)",
            units="pH",
            domain="GI Physiology",
            target="physiology",
            low_value=1.2,
            base_value=physiology.gastric_ph,
            high_value=6.0,
            control_strategy="Assess acid-reducing agent (PPI) interaction risk clinically or justify via two-stage pH-shift PBBM.",
        ),
        PSAParameterSpec(
            key="peff_cm_s",
            label="Jejunal permeability (Peff)",
            short_label="Permeability Peff",
            units="cm/s",
            domain="GI Physiology",
            target="params",
            low_value=round(params.peff_cm_s * 0.5, 7),
            base_value=params.peff_cm_s,
            high_value=round(params.peff_cm_s * 1.6, 7),
            control_strategy="Maintain excipient Q1/Q2 consistency to avoid permeation or transit alteration.",
        ),
        PSAParameterSpec(
            key="gastric_emptying_per_h",
            label="Gastric emptying rate (k_ge)",
            short_label="Gastric emptying",
            units="1/h",
            domain="GI Physiology",
            target="physiology",
            low_value=1.0,
            base_value=physiology.gastric_emptying_per_h,
            high_value=6.0,
            control_strategy="Account for fasting vs. fed emptying variability in crossover clinical PK and VBE design.",
        ),
    ]


def _clone_with_override(
    params: PBBMParameters,
    physiology: PhysiologyState,
    target: str,
    key: str,
    value: float,
) -> Tuple[PBBMParameters, PhysiologyState]:
    if target == "params":
        kw = asdict(params)
        kw[key] = float(value)
        return PBBMParameters(**kw), physiology
    if target == "physiology":
        kw = asdict(physiology)
        kw[key] = float(value)
        return params, PhysiologyState(**kw)
    raise ValueError(f"Unsupported target: {target}")


def _classify_risk_tier(max_abs_swing_pct: float, breaches_be_80_125: bool) -> str:
    if breaches_be_80_125 or max_abs_swing_pct >= 20.0:
        return "HIGH"
    if max_abs_swing_pct >= 10.0:
        return "MODERATE"
    return "LOW"


def run_local_oat_psa(
    base_params: PBBMParameters,
    base_physiology: PhysiologyState = PHYSIOLOGY_PRESETS["fasted"],
    specs: Optional[Sequence[PSAParameterSpec]] = None,
    t_end_h: float = 24.0,
) -> Dict[str, object]:
    """Run One-at-a-Time (OAT) Tornado sensitivity & +/-10% central-difference local elasticities."""
    spec_list = list(specs) if specs is not None else default_solubra_psa_specs(base_params, base_physiology)
    ref = simulate_pbbm_scipy(base_params, base_physiology, t_end_h=t_end_h)
    ref_cmax = float(ref["cmax_ng_ml"])
    ref_auc = float(ref["auc_0_t_ode_ng_h_ml"])

    rows: List[Dict[str, object]] = []
    for sp in spec_list:
        p_lo, ph_lo = _clone_with_override(base_params, base_physiology, sp.target, sp.key, sp.low_value)
        p_hi, ph_hi = _clone_with_override(base_params, base_physiology, sp.target, sp.key, sp.high_value)
        res_lo = simulate_pbbm_scipy(p_lo, ph_lo, t_end_h=t_end_h)
        res_hi = simulate_pbbm_scipy(p_hi, ph_hi, t_end_h=t_end_h)

        cmax_lo_pct = ((float(res_lo["cmax_ng_ml"]) / ref_cmax) - 1.0) * 100.0
        cmax_hi_pct = ((float(res_hi["cmax_ng_ml"]) / ref_cmax) - 1.0) * 100.0
        auc_lo_pct = ((float(res_lo["auc_0_t_ode_ng_h_ml"]) / ref_auc) - 1.0) * 100.0
        auc_hi_pct = ((float(res_hi["auc_0_t_ode_ng_h_ml"]) / ref_auc) - 1.0) * 100.0

        # Central-difference local log-log elasticity at +/-10% around baseline
        delta = 0.10
        v_minus = max(sp.base_value * (1.0 - delta), 1e-9)
        v_plus = sp.base_value * (1.0 + delta)
        pm, phm = _clone_with_override(base_params, base_physiology, sp.target, sp.key, v_minus)
        pp, php = _clone_with_override(base_params, base_physiology, sp.target, sp.key, v_plus)
        rm = simulate_pbbm_scipy(pm, phm, t_end_h=t_end_h)
        rp = simulate_pbbm_scipy(pp, php, t_end_h=t_end_h)
        dlnx = np.log(v_plus / v_minus)
        elast_cmax = float(np.log(max(float(rp["cmax_ng_ml"]), 1e-12) / max(float(rm["cmax_ng_ml"]), 1e-12)) / dlnx)
        elast_auc = float(
            np.log(max(float(rp["auc_0_t_ode_ng_h_ml"]), 1e-12) / max(float(rm["auc_0_t_ode_ng_h_ml"]), 1e-12)) / dlnx
        )

        # Bioequivalence 80-125% window corresponds to [-20%, +25%] relative change
        breach_cmax = (min(cmax_lo_pct, cmax_hi_pct) < -20.0) or (max(cmax_lo_pct, cmax_hi_pct) > 25.0)
        breach_auc = (min(auc_lo_pct, auc_hi_pct) < -20.0) or (max(auc_lo_pct, auc_hi_pct) > 25.0)
        breach_any = breach_cmax or breach_auc
        cmax_span = abs(cmax_hi_pct - cmax_lo_pct)
        auc_span = abs(auc_hi_pct - auc_lo_pct)
        max_abs_swing = max(abs(cmax_lo_pct), abs(cmax_hi_pct), abs(auc_lo_pct), abs(auc_hi_pct))

        rows.append(
            {
                "parameter": sp.key,
                "label": sp.label,
                "short_label": sp.short_label,
                "units": sp.units,
                "domain": sp.domain,
                "low_value": sp.low_value,
                "base_value": sp.base_value,
                "high_value": sp.high_value,
                "cmax_at_low_pct_change": round(cmax_lo_pct, 2),
                "cmax_at_high_pct_change": round(cmax_hi_pct, 2),
                "auc_at_low_pct_change": round(auc_lo_pct, 2),
                "auc_at_high_pct_change": round(auc_hi_pct, 2),
                "cmax_total_span_pct": round(cmax_span, 2),
                "auc_total_span_pct": round(auc_span, 2),
                "elasticity_cmax": round(elast_cmax, 4),
                "elasticity_auc": round(elast_auc, 4),
                "breaches_be_80_125": breach_any,
                "risk_tier": _classify_risk_tier(max_abs_swing, breach_any),
                "control_strategy": sp.control_strategy,
            }
        )

    rows.sort(key=lambda r: float(r["cmax_total_span_pct"]), reverse=True)
    return {
        "drug_name": base_params.drug_name,
        "physiology": base_physiology.name,
        "reference_cmax_ng_ml": round(ref_cmax, 3),
        "reference_auc_ng_h_ml": round(ref_auc, 3),
        "be_change_window_pct": [-20.0, 25.0],
        "tornado_results": rows,
    }


def _latin_hypercube_unit(n_samples: int, n_dims: int, rng: np.random.Generator) -> np.ndarray:
    """Stratified Latin Hypercube samples in (0, 1)^d without external dependencies."""
    u = np.empty((n_samples, n_dims), dtype=np.float64)
    for j in range(n_dims):
        perm = rng.permutation(n_samples)
        u[:, j] = (perm + rng.uniform(0.0, 1.0, size=n_samples)) / float(n_samples)
    return u


def _rank_array(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1, dtype=np.float64)
    return ranks


def _compute_prcc(x_mat: np.ndarray, y_vec: np.ndarray) -> np.ndarray:
    """Partial Rank Correlation Coefficient (PRCC) via rank-transformed linear residualization."""
    n_samples, n_dims = x_mat.shape
    rx = np.column_stack([_rank_array(x_mat[:, j]) for j in range(n_dims)])
    ry = _rank_array(y_vec)
    prcc = np.zeros(n_dims, dtype=np.float64)
    ones = np.ones((n_samples, 1), dtype=np.float64)
    for j in range(n_dims):
        others = [k for k in range(n_dims) if k != j]
        design = np.hstack([ones, rx[:, others]])
        bx, *_ = np.linalg.lstsq(design, rx[:, j], rcond=None)
        by, *_ = np.linalg.lstsq(design, ry, rcond=None)
        res_x = rx[:, j] - design @ bx
        res_y = ry - design @ by
        denom = float(np.linalg.norm(res_x) * np.linalg.norm(res_y))
        prcc[j] = float(np.dot(res_x, res_y) / denom) if denom > 1e-12 else 0.0
    return prcc


def run_global_lhs_psa(
    base_params: PBBMParameters,
    base_physiology: PhysiologyState = PHYSIOLOGY_PRESETS["fasted"],
    specs: Optional[Sequence[PSAParameterSpec]] = None,
    n_samples: int = 1000,
    t_end_h: float = 24.0,
    dt_h: float = 0.025,
    seed: int = 2026,
    device: str = "auto",
) -> Dict[str, object]:
    """Run multi-parameter Latin Hypercube Sampling (LHS) global sensitivity via batched RK4."""
    spec_list = list(specs) if specs is not None else default_solubra_psa_specs(base_params, base_physiology)
    n_dims = len(spec_list)
    rng = np.random.default_rng(seed)
    u = _latin_hypercube_unit(n_samples, n_dims, rng)

    # Sample uniformly on log-scale for strictly positive ratio-scale attributes, linear for pH
    x_samples = np.empty((n_samples, n_dims), dtype=np.float64)
    sample_map: Dict[str, np.ndarray] = {}
    for j, sp in enumerate(spec_list):
        if sp.key == "gastric_ph":
            vals = sp.low_value + u[:, j] * (sp.high_value - sp.low_value)
        else:
            vals = np.exp(np.log(sp.low_value) + u[:, j] * (np.log(sp.high_value) - np.log(sp.low_value)))
        x_samples[:, j] = vals
        sample_map[sp.key] = vals

    d90 = sample_map.get("particle_d90_um", np.full(n_samples, base_params.particle_d90_um))
    sr = sample_map.get("supersaturation_ratio", np.full(n_samples, base_params.supersaturation_ratio))
    s_fassif = sample_map.get("solubility_fassif_cryst_mg_ml", np.full(n_samples, base_params.solubility_fassif_cryst_mg_ml))
    k_prec = sample_map.get("precipitation_rate_per_h", np.full(n_samples, base_params.precipitation_rate_per_h))
    g_ph = sample_map.get("gastric_ph", np.full(n_samples, base_physiology.gastric_ph))
    peff = sample_map.get("peff_cm_s", np.full(n_samples, base_params.peff_cm_s))
    k_ge = sample_map.get("gastric_emptying_per_h", np.full(n_samples, base_physiology.gastric_emptying_per_h))

    # Vectorized Noyes-Whitney z(D90)
    r0_cm = np.maximum(d90 * 0.5, 0.5) * 1.0e-4
    h_eff_cm = np.minimum(r0_cm, 30.0e-4)
    z_nw = (3.0 * base_params.diffusivity_cm2_s) / (base_params.particle_density_mg_cm3 * r0_cm * h_eff_cm) * 3600.0

    # Vectorized gastric solubility across sampled gastric_ph and supersaturation_ratio
    frac_ph = np.clip((g_ph - 1.6) / (6.0 - 1.6), 0.0, 1.0)
    s_lo = max(base_params.solubility_gastric_fasted_mg_ml, 1e-6)
    s_hi = max(base_params.solubility_gastric_ppi_mg_ml, 1e-6)
    s_st_base = np.exp((1.0 - frac_ph) * np.log(s_lo) + frac_ph * np.log(s_hi))
    if base_physiology.bile_solubility_multiplier > 1.0:
        s_st_base = s_st_base * (1.0 + 0.4 * (base_physiology.bile_solubility_multiplier - 1.0))
    s_st = s_st_base * sr

    s_si_cryst = s_fassif * base_physiology.bile_solubility_multiplier
    s_si_app = s_si_cryst * sr
    ka_per_h = (2.0 * peff * 3600.0) / base_physiology.intestinal_radius_cm
    f_fp = np.full(n_samples, base_params.fg_gut_availability * base_params.hepatic_availability_fh())
    vc_l = np.full(n_samples, base_params.vc_l)
    cl_tot = np.full(n_samples, base_params.total_clearance_l_h())
    k10 = cl_tot / vc_l
    k12 = np.full(n_samples, base_params.q12_l_h) / vc_l
    k21 = np.full(n_samples, base_params.q12_l_h / base_params.vp_l)
    k_si = np.full(n_samples, base_physiology.intestinal_transit_per_h)
    v_st = np.full(n_samples, base_physiology.gastric_volume_ml)
    v_si = np.full(n_samples, base_physiology.intestinal_volume_ml)
    k_cap = (
        np.full(n_samples, base_params.release_rate_cap_per_h)
        if base_params.release_rate_cap_per_h is not None
        else None
    )

    max_rate = float(np.max(z_nw * s_st)) if k_cap is None else float(np.max(k_cap))
    dt_eff = max(min(dt_h, 0.25 / max(max_rate, 10.0)), 0.005)

    use_torch = False
    backend_used = "numpy:cpu"
    if device in {"auto", "cuda"}:
        try:
            import torch

            if torch.cuda.is_available():
                use_torch = True
        except Exception:
            use_torch = False

    if use_torch:
        cmax_arr, auc_arr, backend_used = _simulate_population_rk4_torch(
            n_samples, base_params.dose_mg, z_nw, s_st, s_si_cryst, s_si_app,
            ka_per_h, f_fp, k10, k12, k21, vc_l, k_ge, k_si, v_st, v_si,
            k_prec, k_cap, t_end_h, dt_eff,
        )
    else:
        cmax_arr, auc_arr = _simulate_population_rk4_numpy(
            n_samples, base_params.dose_mg, z_nw, s_st, s_si_cryst, s_si_app,
            ka_per_h, f_fp, k10, k12, k21, vc_l, k_ge, k_si, v_st, v_si,
            k_prec, k_cap, t_end_h, dt_eff,
        )

    prcc_cmax = _compute_prcc(x_samples, cmax_arr)
    prcc_auc = _compute_prcc(x_samples, auc_arr)

    ref = simulate_pbbm_scipy(base_params, base_physiology, t_end_h=t_end_h)
    ref_cmax = float(ref["cmax_ng_ml"])
    ref_auc = float(ref["auc_0_t_ode_ng_h_ml"])
    within_be = (
        (cmax_arr >= 0.80 * ref_cmax) & (cmax_arr <= 1.25 * ref_cmax)
        & (auc_arr >= 0.80 * ref_auc) & (auc_arr <= 1.25 * ref_auc)
    )

    rank_rows: List[Dict[str, object]] = []
    for j, sp in enumerate(spec_list):
        rho_c = float(spearmanr(x_samples[:, j], cmax_arr).statistic)
        rho_a = float(spearmanr(x_samples[:, j], auc_arr).statistic)
        rank_rows.append(
            {
                "parameter": sp.key,
                "label": sp.label,
                "short_label": sp.short_label,
                "domain": sp.domain,
                "spearman_cmax": round(rho_c, 4),
                "spearman_auc": round(rho_a, 4),
                "prcc_cmax": round(float(prcc_cmax[j]), 4),
                "prcc_auc": round(float(prcc_auc[j]), 4),
                "abs_prcc_cmax": round(abs(float(prcc_cmax[j])), 4),
            }
        )
    rank_rows.sort(key=lambda r: float(r["abs_prcc_cmax"]), reverse=True)

    return {
        "drug_name": base_params.drug_name,
        "physiology": base_physiology.name,
        "n_lhs_samples": n_samples,
        "compute_backend": backend_used,
        "joint_within_80_125_pct": round(float(np.mean(within_be) * 100.0), 2),
        "cmax_p05_p50_p95_ng_ml": [round(float(x), 2) for x in np.percentile(cmax_arr, [5, 50, 95])],
        "auc_p05_p50_p95_ng_h_ml": [round(float(x), 2) for x in np.percentile(auc_arr, [5, 50, 95])],
        "global_sensitivity": rank_rows,
    }


def run_biopharmaceutics_psa(
    base_params: PBBMParameters,
    base_physiology: PhysiologyState = PHYSIOLOGY_PRESETS["fasted"],
    n_lhs_samples: int = 1000,
    seed: int = 2026,
    device: str = "auto",
) -> Dict[str, object]:
    """Execute combined Local OAT Tornado + Global LHS PRCC Biopharmaceutics Risk Assessment."""
    specs = default_solubra_psa_specs(base_params, base_physiology)
    local_res = run_local_oat_psa(base_params, base_physiology, specs=specs)
    global_res = run_global_lhs_psa(
        base_params, base_physiology, specs=specs,
        n_samples=n_lhs_samples, seed=seed, device=device,
    )
    high_risk = [r["short_label"] for r in local_res["tornado_results"] if r["risk_tier"] == "HIGH"]
    return {
        "local_oat": local_res,
        "global_lhs": global_res,
        "high_risk_attributes": high_risk,
    }
