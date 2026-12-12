"""Stage 5 [AUTO]: IVIVC Level Selector, Wagner-Nelson Deconvolution, Convolution PK, and FDA 1997 %PE Audit.

Implements:
1. Decision-tree router recommending Level A, Multiple Level C, Level C, Level B, or Direct PBBM.
2. Wagner-Nelson deconvolution for one-compartment disposition models.
3. Linear/time-scaled Level A correlation across multiple internal formulation release rates.
4. Direct numerical convolution predicting human plasma concentration-time profiles from in vitro dissolution.
5. Automated FDA (1997) Guidance internal (mean <= 10%, each <= 15%) and external (<= 10%) %PE audit.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    """NumPy 1.x/2.x compatible trapezoidal integration."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def _cumtrapz(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Cumulative trapezoidal integral starting at 0."""
    out = np.zeros_like(y, dtype=float)
    if y.size > 1:
        dx = np.diff(x)
        out[1:] = np.cumsum(0.5 * (y[:-1] + y[1:]) * dx)
    return out


@dataclass(frozen=True)
class IVIVCLevelRecommendation:
    """Output of the automated IVIVC Level selection tree."""

    recommended_level: str  # "Level A", "Multiple Level C", "Level C", "Level B", "Direct PBBM"
    supports_biowaiver: bool
    rationale: str
    required_validation: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def select_ivivc_level(
    dosage_form: str,
    bcs_class: str,
    n_release_rate_formulations: int,
    dissolution_rate_limiting: bool,
    nonlinear_gi_effects: bool = False,
) -> IVIVCLevelRecommendation:
    """Select the scientifically and regulatorily appropriate IVIVC or PBBM strategy."""
    form = dosage_form.upper()
    if nonlinear_gi_effects:
        return IVIVCLevelRecommendation(
            recommended_level="Direct PBBM",
            supports_biowaiver=True,
            rationale=(
                "Nonlinear precipitation, pH-dependent solubility, saturable first-pass metabolism, "
                "or regional absorption windows violate linear superposition required by classical "
                "Wagner-Nelson/Loo-Riegelman deconvolution; mechanistic PBBM is required."
            ),
            required_validation="Model verification across formulation/food/PPI clinical legs + Virtual BE safe space.",
        )

    if form == "ER" and dissolution_rate_limiting and n_release_rate_formulations >= 2:
        return IVIVCLevelRecommendation(
            recommended_level="Level A",
            supports_biowaiver=True,
            rationale=(
                f"Modified-release ({form}) product with dissolution-rate-limited absorption and "
                f"{n_release_rate_formulations} distinct release-rate formulations enables point-to-point "
                "Level A deconvolution/convolution correlation (FDA 1997 gold standard)."
            ),
            required_validation=(
                "Internal validation (mean %PE <= 10%, individual <= 15% for Cmax & AUC) plus "
                "external validation (%PE <= 10% for NTI or when internal approaches limits)."
            ),
        )

    if form == "ER" and n_release_rate_formulations >= 2:
        return IVIVCLevelRecommendation(
            recommended_level="Multiple Level C",
            supports_biowaiver=False,
            rationale=(
                "Multiple dissolution time points (early, middle, late) correlate with Cmax and AUC "
                "to justify clinically relevant ER specification windows; escalate to Level A or PBBM "
                "if full biowaiver is sought."
            ),
            required_validation="Correlate >=3 dissolution time points against Cmax, Tmax, and AUC across batches.",
        )

    if bcs_class == "BCS I" and form == "IR":
        return IVIVCLevelRecommendation(
            recommended_level="Direct PBBM (or ICH M9 BCS Biowaiver)",
            supports_biowaiver=True,
            rationale=(
                "Gastric emptying controls absorption of rapidly dissolving BCS I IR drugs; classical "
                "Level A IVIVC is typically unnecessary because ICH M9 BCS biowaiver applies directly."
            ),
            required_validation="ICH M9 dissolution similarity across pH 1.2, 4.5, and 6.8 + Q1/Q2 excipient check.",
        )

    return IVIVCLevelRecommendation(
        recommended_level="Level C",
        supports_biowaiver=False,
        rationale=(
            f"Single formulation ({n_release_rate_formulations} release rate) or non-dissolution-limited "
            "absorption supports exploratory single-point Level C screening only; not valid for regulatory biowaivers."
        ),
        required_validation="Generate >=2 formulations differing by >=10% release rate before attempting Level A IVIVC.",
    )


def wagner_nelson_deconvolution(
    times_h: Sequence[float],
    conc_ng_ml: Sequence[float],
    ke_per_h: float,
) -> Dict[str, object]:
    """Perform Wagner-Nelson deconvolution for a 1-compartment oral plasma profile.

    Equation:
        F_abs(t) = (C(t) + ke * AUC_0_t) / (ke * AUC_0_inf)
        where AUC_0_inf = AUC_0_last + C_last / ke.
    """
    t = np.asarray(times_h, dtype=float)
    c = np.asarray(conc_ng_ml, dtype=float)
    if ke_per_h <= 0:
        raise ValueError("ke_per_h must be positive.")
    if t.size != c.size or t.size < 4:
        raise ValueError("Need matching time and concentration arrays with >=4 points.")

    auc_cum = _cumtrapz(c, t)
    auc_last = float(auc_cum[-1])
    auc_inf = auc_last + float(c[-1]) / ke_per_h

    numerator = c + ke_per_h * auc_cum
    denom = ke_per_h * auc_inf
    fa_frac = np.clip(numerator / max(denom, 1e-12), 0.0, 1.05)
    # Normalize slight tail noise cleanly to 1.0 max
    fa_pct = np.clip(fa_frac * 100.0, 0.0, 100.0)

    cmax_idx = int(np.argmax(c))
    return {
        "times_h": [round(float(x), 4) for x in t],
        "fa_pct": [round(float(x), 2) for x in fa_pct],
        "cmax_ng_ml": round(float(c[cmax_idx]), 3),
        "tmax_h": round(float(t[cmax_idx]), 3),
        "auc_0_t_ng_h_ml": round(auc_last, 3),
        "auc_0_inf_ng_h_ml": round(auc_inf, 3),
    }


def convolve_1comp_pk(
    times_h: np.ndarray,
    fa_cumulative_frac: np.ndarray,
    dose_mg: float,
    bioavailability_f: float,
    vd_l: float,
    ke_per_h: float,
    dt_h: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict plasma concentration-time profile (ng/mL) via numerical convolution.

    Convolves absorption rate r(t) = dF_a/dt with 1-compartment UIR(t) = (F * Dose / Vd) * exp(-ke * t).
    Unit conversion: (mg / L) * 1000 = ng / mL.
    """
    t_end = float(times_h[-1])
    grid = np.arange(0.0, t_end + dt_h * 0.5, dt_h)
    fa_grid = np.interp(grid, times_h, np.clip(fa_cumulative_frac, 0.0, 1.0))
    # Absorption mass pulse per step (mg)
    dfa = np.diff(fa_grid, prepend=0.0)
    dfa = np.maximum(dfa, 0.0)

    # Exact recursive 1-compartment convolution on uniform grid (zero discretization drift)
    decay = float(np.exp(-ke_per_h * dt_h))
    scale_ng_ml_per_mg = (bioavailability_f / vd_l) * 1000.0
    conc_grid = np.zeros_like(grid)
    amount_central = 0.0
    for i in range(grid.size):
        # Half-step injection midpoint approximation
        dm = dose_mg * dfa[i]
        amount_central = amount_central * decay + dm * np.exp(-0.5 * ke_per_h * dt_h)
        conc_grid[i] = amount_central * scale_ng_ml_per_mg

    conc_at_times = np.interp(times_h, grid, conc_grid)
    return times_h, conc_at_times


@dataclass(frozen=True)
class FormulationIVIVCInput:
    """Paired in vitro dissolution and clinical PK data for one formulation."""

    name: str
    role: str  # "internal" or "external"
    dose_mg: float
    diss_times_h: List[float]
    diss_pct: List[float]
    pk_times_h: List[float]
    pk_conc_ng_ml: List[float]


def fit_and_validate_level_a_ivivc(
    formulations: Sequence[FormulationIVIVCInput],
    ke_per_h: float,
    vd_l: float,
    bioavailability_f: float = 0.85,
) -> Dict[str, object]:
    """Fit Level A IVIVC with optional time-scaling on internal batches and audit FDA %PE.

    Model: F_abs(t) = clip(intercept + slope * F_diss(time_scale * t), 0, 100)
    FDA 1997 Guidance acceptance criteria:
        - Internal validation: Mean %PE <= 10% for Cmax and AUC, and each formulation <= 15%.
        - External validation: %PE <= 10% for Cmax and AUC (10-20% inconclusive, >20% fail).
    """
    internals = [f for f in formulations if f.role == "internal"]
    externals = [f for f in formulations if f.role == "external"]
    if len(internals) < 2:
        raise ValueError("Level A IVIVC requires at least 2 internal formulations with distinct release rates.")

    # Step 1: Deconvolve every internal formulation via Wagner-Nelson
    deconv_pairs: List[Tuple[np.ndarray, np.ndarray, FormulationIVIVCInput]] = []
    for form in internals:
        wn = wagner_nelson_deconvolution(form.pk_times_h, form.pk_conc_ng_ml, ke_per_h)
        t_pk = np.asarray(form.pk_times_h, dtype=float)
        fa_obs = np.asarray(wn["fa_pct"], dtype=float)
        deconv_pairs.append((t_pk, fa_obs, form))

    # Step 2: Fit linear + Levy time-scaling mapping F_abs(t) = a + b * F_diss(alpha * t)
    def _loss(params: np.ndarray) -> float:
        a, b, alpha = params
        if alpha <= 0.2 or alpha >= 5.0 or b <= 0.1 or b >= 2.0:
            return 1e9
        err = 0.0
        for t_pk, fa_obs, form in deconv_pairs:
            t_d = np.asarray(form.diss_times_h, dtype=float)
            y_d = np.asarray(form.diss_pct, dtype=float)
            # Only fit over active absorption window (t <= 16 h where dissolution changes)
            mask = t_pk <= max(float(t_d[-1]) / alpha, 12.0)
            fd_scaled = np.interp(alpha * t_pk[mask], t_d, y_d)
            fa_pred = np.clip(a + b * fd_scaled, 0.0, 100.0)
            err += float(np.sum((fa_obs[mask] - fa_pred) ** 2))
        return err

    res = minimize(_loss, x0=np.array([0.0, 1.0, 1.0]), method="Nelder-Mead", options={"maxiter": 4000})
    intercept, slope, time_scale = [float(x) for x in res.x]

    # Compute correlation R^2 across pooled internal points
    all_fd, all_fa = [], []
    for t_pk, fa_obs, form in deconv_pairs:
        t_d = np.asarray(form.diss_times_h, dtype=float)
        y_d = np.asarray(form.diss_pct, dtype=float)
        mask = (t_pk > 0) & (t_pk <= float(t_d[-1]))
        all_fd.extend(np.interp(time_scale * t_pk[mask], t_d, y_d).tolist())
        all_fa.extend(fa_obs[mask].tolist())
    fd_arr = np.asarray(all_fd, dtype=float)
    fa_arr = np.asarray(all_fa, dtype=float)
    fa_fit = np.clip(intercept + slope * fd_arr, 0.0, 100.0)
    ss_res = float(np.sum((fa_arr - fa_fit) ** 2))
    ss_tot = float(np.sum((fa_arr - np.mean(fa_arr)) ** 2))
    r2_level_a = 1.0 - (ss_res / max(ss_tot, 1e-12))

    # Step 3: Convolve every formulation (internal + external) and compute %PE
    eval_records: List[Dict[str, object]] = []
    for form in list(internals) + list(externals):
        t_pk = np.asarray(form.pk_times_h, dtype=float)
        c_obs = np.asarray(form.pk_conc_ng_ml, dtype=float)
        t_d = np.asarray(form.diss_times_h, dtype=float)
        y_d = np.asarray(form.diss_pct, dtype=float)

        fd_scaled = np.interp(time_scale * t_pk, t_d, y_d)
        fa_pred_frac = np.clip((intercept + slope * fd_scaled) / 100.0, 0.0, 1.0)
        _, c_pred = convolve_1comp_pk(
            t_pk, fa_pred_frac, form.dose_mg, bioavailability_f, vd_l, ke_per_h
        )

        obs_cmax = float(np.max(c_obs))
        pred_cmax = float(np.max(c_pred))
        obs_auc = _trapz(c_obs, t_pk)
        pred_auc = _trapz(c_pred, t_pk)

        pe_cmax = abs(obs_cmax - pred_cmax) / max(obs_cmax, 1e-12) * 100.0
        pe_auc = abs(obs_auc - pred_auc) / max(obs_auc, 1e-12) * 100.0

        wn = wagner_nelson_deconvolution(form.pk_times_h, form.pk_conc_ng_ml, ke_per_h)
        eval_records.append(
            {
                "name": form.name,
                "role": form.role,
                "obs_cmax_ng_ml": round(obs_cmax, 2),
                "pred_cmax_ng_ml": round(pred_cmax, 2),
                "pe_cmax_pct": round(pe_cmax, 2),
                "obs_auc_ng_h_ml": round(obs_auc, 2),
                "pred_auc_ng_h_ml": round(pred_auc, 2),
                "pe_auc_pct": round(pe_auc, 2),
                "pk_times_h": [round(float(x), 3) for x in t_pk],
                "obs_conc_ng_ml": [round(float(x), 3) for x in c_obs],
                "pred_conc_ng_ml": [round(float(x), 3) for x in c_pred],
                "deconvolved_fa_pct": wn["fa_pct"],
                "scaled_dissolved_pct": [round(float(x), 2) for x in fd_scaled],
            }
        )

    int_recs = [r for r in eval_records if r["role"] == "internal"]
    ext_recs = [r for r in eval_records if r["role"] == "external"]

    int_mean_cmax = float(np.mean([r["pe_cmax_pct"] for r in int_recs]))
    int_mean_auc = float(np.mean([r["pe_auc_pct"] for r in int_recs]))
    int_max_cmax = float(np.max([r["pe_cmax_pct"] for r in int_recs]))
    int_max_auc = float(np.max([r["pe_auc_pct"] for r in int_recs]))

    internal_pass = (
        int_mean_cmax <= 10.0
        and int_mean_auc <= 10.0
        and int_max_cmax <= 15.0
        and int_max_auc <= 15.0
    )

    external_pass: bool | None = None
    ext_mean_cmax: float | None = None
    ext_mean_auc: float | None = None
    if ext_recs:
        ext_mean_cmax = float(np.mean([r["pe_cmax_pct"] for r in ext_recs]))
        ext_mean_auc = float(np.mean([r["pe_auc_pct"] for r in ext_recs]))
        external_pass = (
            all(float(r["pe_cmax_pct"]) <= 10.0 for r in ext_recs)
            and all(float(r["pe_auc_pct"]) <= 10.0 for r in ext_recs)
        )

    return {
        "model_parameters": {
            "intercept_pct": round(intercept, 3),
            "slope": round(slope, 4),
            "levy_time_scale": round(time_scale, 4),
            "r_squared": round(r2_level_a, 4),
        },
        "fda_1997_validation": {
            "internal_mean_pe_cmax_pct": round(int_mean_cmax, 2),
            "internal_mean_pe_auc_pct": round(int_mean_auc, 2),
            "internal_max_pe_cmax_pct": round(int_max_cmax, 2),
            "internal_max_pe_auc_pct": round(int_max_auc, 2),
            "internal_pass": internal_pass,
            "external_mean_pe_cmax_pct": round(ext_mean_cmax, 2) if ext_mean_cmax is not None else None,
            "external_mean_pe_auc_pct": round(ext_mean_auc, 2) if ext_mean_auc is not None else None,
            "external_pass": external_pass,
            "biowaiver_eligible": bool(internal_pass and (external_pass in (True, None))),
        },
        "formulations": eval_records,
    }
