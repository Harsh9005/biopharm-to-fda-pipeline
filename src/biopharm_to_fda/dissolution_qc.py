"""Stage 4 [AUTO]: Automated dissolution QC, USP <711>, f1/f2 guardrails, BCa bootstrap f2, and kinetic fits.

Implements regulatory-grade statistical engines:
1. USP <711> Immediate-Release acceptance table (S1 -> S2 -> S3 -> OOS).
2. Moore-Flanner difference factor (f1) and similarity factor (f2) with all five
   FDA/EMA regulatory guardrails enforced explicitly.
3. Bias-Corrected and Accelerated (BCa) bootstrapped f2 (90% CI, Shah et al. 1998)
   triggered automatically when batch %RSD breaches FDA/EMA thresholds.
4. Nonlinear kinetic model fitting (Weibull, First-Order, Higuchi, Korsmeyer-Peppas)
   ranked by AICc for downstream PBBM mechanistic input.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import norm


@dataclass(frozen=True)
class USP711Result:
    """Result of USP <711> Immediate-Release staged acceptance testing."""

    q_value_pct: float
    stage_reached: str  # "S1", "S2", "S3", or "OOS"
    passed: bool
    n_units_tested: int
    mean_pct: float
    min_unit_pct: float
    units_below_q_minus_15: int
    units_below_q_minus_25: int
    trace: List[str]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def evaluate_usp711_ir(
    unit_dissolution_pct: Sequence[float],
    q_value_pct: float = 80.0,
) -> USP711Result:
    """Evaluate unit-level dissolution against USP <711> Immediate-Release criteria.

    Args:
        unit_dissolution_pct: Sequential unit release values (%) tested in order
            (first 6 units = S1, first 12 = S2, first 24 = S3).
        q_value_pct: Compendial Q specification (typically 75% or 80%).

    Returns:
        USP711Result detailing the stage reached, pass/fail status, and audit trace.
    """
    vals = np.asarray(unit_dissolution_pct, dtype=float)
    if vals.size < 6:
        raise ValueError("USP <711> requires at least 6 dosage units for Stage S1.")

    trace: List[str] = []

    # Stage S1 (n = 6): Each unit >= Q + 5%
    s1 = vals[:6]
    if np.all(s1 >= q_value_pct + 5.0):
        trace.append(
            f"S1 PASS (n=6): all units >= Q+5% ({q_value_pct + 5.0:.1f}%); "
            f"min={s1.min():.1f}%, mean={s1.mean():.1f}%."
        )
        return USP711Result(
            q_value_pct=q_value_pct,
            stage_reached="S1",
            passed=True,
            n_units_tested=6,
            mean_pct=round(float(s1.mean()), 2),
            min_unit_pct=round(float(s1.min()), 2),
            units_below_q_minus_15=int(np.sum(s1 < q_value_pct - 15.0)),
            units_below_q_minus_25=int(np.sum(s1 < q_value_pct - 25.0)),
            trace=trace,
        )

    trace.append(
        f"S1 FAIL (n=6): min unit {s1.min():.1f}% < Q+5% ({q_value_pct + 5.0:.1f}%). Escalate to S2."
    )
    if vals.size < 12:
        trace.append("Insufficient units for S2 (need 12 cumulative units); batch pending S2 testing.")
        return USP711Result(
            q_value_pct=q_value_pct,
            stage_reached="S1_FAIL_NEED_S2",
            passed=False,
            n_units_tested=int(vals.size),
            mean_pct=round(float(vals.mean()), 2),
            min_unit_pct=round(float(vals.min()), 2),
            units_below_q_minus_15=int(np.sum(vals < q_value_pct - 15.0)),
            units_below_q_minus_25=int(np.sum(vals < q_value_pct - 25.0)),
            trace=trace,
        )

    # Stage S2 (n = 12): Mean >= Q AND no unit < Q - 15%
    s2 = vals[:12]
    s2_mean = float(s2.mean())
    s2_below_15 = int(np.sum(s2 < q_value_pct - 15.0))
    if s2_mean >= q_value_pct and s2_below_15 == 0:
        trace.append(
            f"S2 PASS (n=12): mean={s2_mean:.1f}% >= Q ({q_value_pct:.1f}%) and "
            f"0 units < Q-15% ({q_value_pct - 15.0:.1f}%)."
        )
        return USP711Result(
            q_value_pct=q_value_pct,
            stage_reached="S2",
            passed=True,
            n_units_tested=12,
            mean_pct=round(s2_mean, 2),
            min_unit_pct=round(float(s2.min()), 2),
            units_below_q_minus_15=0,
            units_below_q_minus_25=int(np.sum(s2 < q_value_pct - 25.0)),
            trace=trace,
        )

    trace.append(
        f"S2 FAIL (n=12): mean={s2_mean:.1f}% (Q={q_value_pct:.1f}%), "
        f"{s2_below_15} unit(s) < Q-15%. Escalate to S3."
    )
    if vals.size < 24:
        trace.append("Insufficient units for S3 (need 24 cumulative units); batch pending S3 testing.")
        return USP711Result(
            q_value_pct=q_value_pct,
            stage_reached="S2_FAIL_NEED_S3",
            passed=False,
            n_units_tested=int(vals.size),
            mean_pct=round(float(vals.mean()), 2),
            min_unit_pct=round(float(vals.min()), 2),
            units_below_q_minus_15=int(np.sum(vals < q_value_pct - 15.0)),
            units_below_q_minus_25=int(np.sum(vals < q_value_pct - 25.0)),
            trace=trace,
        )

    # Stage S3 (n = 24): Mean >= Q, <=2 units < Q-15%, 0 units < Q-25%
    s3 = vals[:24]
    s3_mean = float(s3.mean())
    s3_below_15 = int(np.sum(s3 < q_value_pct - 15.0))
    s3_below_25 = int(np.sum(s3 < q_value_pct - 25.0))
    passed_s3 = (s3_mean >= q_value_pct) and (s3_below_15 <= 2) and (s3_below_25 == 0)
    if passed_s3:
        trace.append(
            f"S3 PASS (n=24): mean={s3_mean:.1f}% >= Q, {s3_below_15} unit(s) < Q-15% (<=2 allowed), "
            f"0 units < Q-25%."
        )
    else:
        trace.append(
            f"S3 FAIL -> OOS (n=24): mean={s3_mean:.1f}%, {s3_below_15} unit(s) < Q-15%, "
            f"{s3_below_25} unit(s) < Q-25%. Initiate formal OOS investigation."
        )

    return USP711Result(
        q_value_pct=q_value_pct,
        stage_reached="S3" if passed_s3 else "OOS",
        passed=passed_s3,
        n_units_tested=24,
        mean_pct=round(s3_mean, 2),
        min_unit_pct=round(float(s3.min()), 2),
        units_below_q_minus_15=s3_below_15,
        units_below_q_minus_25=s3_below_25,
        trace=trace,
    )


def _compute_f1_f2_raw(ref_mean: np.ndarray, test_mean: np.ndarray) -> Tuple[float, float]:
    """Raw Moore-Flanner f1 and f2 calculation on already-selected time points."""
    denom = float(np.sum(ref_mean))
    f1 = (float(np.sum(np.abs(ref_mean - test_mean))) / denom) * 100.0 if denom > 0 else float("nan")
    mse = float(np.mean((ref_mean - test_mean) ** 2))
    f2 = 50.0 * float(np.log10(((1.0 + mse) ** -0.5) * 100.0))
    return f1, f2


@dataclass(frozen=True)
class ProfileComparisonResult:
    """Comprehensive regulatory dissolution profile comparison output."""

    f1: Optional[float]
    f2: Optional[float]
    standard_f2_valid: bool
    rapid_dissolution_waiver: bool
    n_units_ref: int
    n_units_test: int
    times_used: List[float]
    times_excluded_above_85: List[float]
    ref_means_used: List[float]
    test_means_used: List[float]
    ref_rsd_pct: List[float]
    test_rsd_pct: List[float]
    guardrail_checks: Dict[str, bool]
    guardrail_messages: List[str]
    bootstrap_triggered: bool
    bootstrap_n_resamples: int
    bootstrap_f2_mean: Optional[float]
    bootstrap_f2_ci90_percentile: Optional[Tuple[float, float]]
    bootstrap_f2_ci90_bca: Optional[Tuple[float, float]]
    similarity_verdict: str  # "SIMILAR", "NOT_SIMILAR", "INCONCLUSIVE_NEED_PBBM"

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def bootstrap_f2_bca(
    ref_matrix: np.ndarray,
    test_matrix: np.ndarray,
    n_resamples: int = 5000,
    alpha: float = 0.10,
    seed: int = 42,
) -> Tuple[float, Tuple[float, float], Tuple[float, float]]:
    """Compute bootstrapped f2 with both Percentile and BCa 90% confidence intervals.

    Vectorized NumPy implementation (Shah et al. 1998; EMA/FDA bootstrap f2 guidance).
    Each matrix has shape (n_units, n_timepoints).
    """
    rng = np.random.default_rng(seed)
    n_r = ref_matrix.shape[0]
    n_t = test_matrix.shape[0]

    # Point estimate
    ref_mean_0 = ref_matrix.mean(axis=0)
    test_mean_0 = test_matrix.mean(axis=0)
    _, f2_hat = _compute_f1_f2_raw(ref_mean_0, test_mean_0)

    # Vectorized bootstrap draws in chunks to stay memory-light
    boot_f2 = np.empty(n_resamples, dtype=float)
    chunk = 1000
    for start in range(0, n_resamples, chunk):
        end = min(start + chunk, n_resamples)
        b_size = end - start
        idx_r = rng.integers(0, n_r, size=(b_size, n_r))
        idx_t = rng.integers(0, n_t, size=(b_size, n_t))
        r_means = ref_matrix[idx_r].mean(axis=1)  # (b_size, n_tp)
        t_means = test_matrix[idx_t].mean(axis=1)
        mse = np.mean((r_means - t_means) ** 2, axis=1)
        boot_f2[start:end] = 50.0 * np.log10(((1.0 + mse) ** -0.5) * 100.0)

    lo_q = alpha / 2.0
    hi_q = 1.0 - alpha / 2.0
    pct_ci = (
        float(np.quantile(boot_f2, lo_q)),
        float(np.quantile(boot_f2, hi_q)),
    )

    # BCa bias-correction z0
    prop_less = float(np.mean(boot_f2 < f2_hat))
    prop_less = min(max(prop_less, 1.0 / (n_resamples + 1.0)), n_resamples / (n_resamples + 1.0))
    z0 = float(norm.ppf(prop_less))

    # Jackknife leave-one-out across both batches (n_r + n_t points)
    jack_vals = np.empty(n_r + n_t, dtype=float)
    for i in range(n_r):
        rm = np.delete(ref_matrix, i, axis=0).mean(axis=0)
        jack_vals[i] = _compute_f1_f2_raw(rm, test_mean_0)[1]
    for j in range(n_t):
        tm = np.delete(test_matrix, j, axis=0).mean(axis=0)
        jack_vals[n_r + j] = _compute_f1_f2_raw(ref_mean_0, tm)[1]

    jack_mean = float(np.mean(jack_vals))
    diff = jack_mean - jack_vals
    denom = 6.0 * (float(np.sum(diff**2)) ** 1.5)
    acc = float(np.sum(diff**3)) / denom if denom > 1e-12 else 0.0

    z_lo = float(norm.ppf(lo_q))
    z_hi = float(norm.ppf(hi_q))

    def _adj(z_val: float) -> float:
        adj_denom = 1.0 - acc * (z0 + z_val)
        if abs(adj_denom) < 1e-9:
            return lo_q if z_val < 0 else hi_q
        q = float(norm.cdf(z0 + (z0 + z_val) / adj_denom))
        return min(max(q, 1.0 / (n_resamples + 1.0)), n_resamples / (n_resamples + 1.0))

    bca_ci = (
        float(np.quantile(boot_f2, _adj(z_lo))),
        float(np.quantile(boot_f2, _adj(z_hi))),
    )
    return float(np.mean(boot_f2)), pct_ci, bca_ci


def compare_dissolution_profiles(
    times_min: Sequence[float],
    ref_units: Sequence[Sequence[float]],
    test_units: Sequence[Sequence[float]],
    run_bootstrap_always: bool = False,
    n_resamples: int = 5000,
    seed: int = 42,
) -> ProfileComparisonResult:
    """Compare Reference and Test dissolution profiles under FDA/EMA f1/f2 guardrails.

    Enforces all five regulatory rules:
    1. Rapidly dissolving shortcut (>=85% in <=15 min for both batches).
    2. At least 12 dosage units per batch (n >= 12).
    3. At least 3 common time points (excluding t = 0).
    4. At most ONE mean value > 85% dissolved per batch (tail truncation).
    5. %RSD <= 20% at the first time point (<=15 min) and <= 10% at subsequent points.
       If violated, standard f2 is marked invalid and BCa bootstrapped f2 (90% CI)
       is automatically computed (similar if lower 90% BCa CI >= 50).
    """
    times = np.asarray(times_min, dtype=float)
    ref_arr = np.asarray(ref_units, dtype=float)
    test_arr = np.asarray(test_units, dtype=float)

    if ref_arr.ndim != 2 or test_arr.ndim != 2:
        raise ValueError("ref_units and test_units must be 2D arrays of shape (n_units, n_times).")
    if ref_arr.shape[1] != times.size or test_arr.shape[1] != times.size:
        raise ValueError("Column count of unit matrices must match len(times_min).")

    # Exclude t = 0 if present
    nonzero_mask = times > 0
    times = times[nonzero_mask]
    ref_arr = ref_arr[:, nonzero_mask]
    test_arr = test_arr[:, nonzero_mask]

    ref_mean_all = ref_arr.mean(axis=0)
    test_mean_all = test_arr.mean(axis=0)

    messages: List[str] = []

    # Guardrail 1: >=85% at <=15 min shortcut
    le15_idx = np.where(times <= 15.0)[0]
    rapid_waiver = False
    if le15_idx.size > 0:
        last_le15 = int(le15_idx[-1])
        if ref_mean_all[last_le15] >= 85.0 and test_mean_all[last_le15] >= 85.0:
            rapid_waiver = True
            messages.append(
                f"Rapidly dissolving shortcut triggered at t={times[last_le15]:.0f} min "
                f"(Ref={ref_mean_all[last_le15]:.1f}%, Test={test_mean_all[last_le15]:.1f}% >= 85%). "
                "Profiles are similar without requiring f2."
            )

    # Guardrail 4: truncate after at most one point > 85% for each product
    ref_above_count = 0
    test_above_count = 0
    keep_idx: List[int] = []
    excl_times: List[float] = []
    for idx, t in enumerate(times):
        r_gt = ref_mean_all[idx] > 85.0
        t_gt = test_mean_all[idx] > 85.0
        if (r_gt and ref_above_count >= 1) or (t_gt and test_above_count >= 1):
            excl_times.append(float(t))
            continue
        keep_idx.append(idx)
        if r_gt:
            ref_above_count += 1
        if t_gt:
            test_above_count += 1

    if excl_times:
        messages.append(
            f"85% cutoff guardrail truncated {len(excl_times)} plateau time point(s): {excl_times} min."
        )

    sel_times = times[keep_idx]
    ref_sel = ref_arr[:, keep_idx]
    test_sel = test_arr[:, keep_idx]
    ref_mean = ref_sel.mean(axis=0)
    test_mean = test_sel.mean(axis=0)

    # %RSD calculation (ddof=1 sample SD)
    ref_rsd = (ref_sel.std(axis=0, ddof=1) / np.maximum(ref_mean, 1e-9)) * 100.0
    test_rsd = (test_sel.std(axis=0, ddof=1) / np.maximum(test_mean, 1e-9)) * 100.0

    # Guardrail checks
    chk_n12 = (ref_arr.shape[0] >= 12) and (test_arr.shape[0] >= 12)
    chk_pts = sel_times.size >= 3
    chk_85 = True  # enforced cleanly above

    rsd_ok = True
    for i, t in enumerate(sel_times):
        limit = 20.0 if (i == 0 and t <= 15.0) else 10.0
        if ref_rsd[i] > limit or test_rsd[i] > limit:
            rsd_ok = False
            messages.append(
                f"RSD guardrail breached at t={t:.0f} min (limit <= {limit:.0f}%): "
                f"Ref RSD={ref_rsd[i]:.1f}%, Test RSD={test_rsd[i]:.1f}%."
            )

    if not chk_n12:
        messages.append(
            f"Unit count guardrail breached: n_ref={ref_arr.shape[0]}, n_test={test_arr.shape[0]} (need >=12 each)."
        )
    if not chk_pts:
        messages.append(f"Minimum time-point guardrail breached: only {sel_times.size} point(s) kept (need >=3).")

    guardrails = {
        "n_ge_12_per_batch": chk_n12,
        "at_least_3_timepoints": chk_pts,
        "max_one_point_above_85": chk_85,
        "rsd_within_fda_ema_limits": rsd_ok,
    }

    f1_val: Optional[float] = None
    f2_val: Optional[float] = None
    if sel_times.size >= 1:
        f1_raw, f2_raw = _compute_f1_f2_raw(ref_mean, test_mean)
        f1_val = round(f1_raw, 2)
        f2_val = round(f2_raw, 2)

    standard_valid = chk_n12 and chk_pts and rsd_ok and (not rapid_waiver)

    # Trigger BCa bootstrap whenever RSD fails or requested explicitly
    need_bootstrap = (not rapid_waiver) and chk_pts and ((not rsd_ok) or run_bootstrap_always)
    boot_mean: Optional[float] = None
    boot_pct: Optional[Tuple[float, float]] = None
    boot_bca: Optional[Tuple[float, float]] = None

    if need_bootstrap:
        bm, bp, bb = bootstrap_f2_bca(
            ref_sel, test_sel, n_resamples=n_resamples, alpha=0.10, seed=seed
        )
        boot_mean = round(bm, 2)
        boot_pct = (round(bp[0], 2), round(bp[1], 2))
        boot_bca = (round(bb[0], 2), round(bb[1], 2))
        messages.append(
            f"Bootstrapped f2 ({n_resamples} resamples): mean={boot_mean:.2f}, "
            f"90% BCa CI=[{boot_bca[0]:.2f}, {boot_bca[1]:.2f}]."
        )

    # Determine final similarity verdict
    if rapid_waiver:
        verdict = "SIMILAR"
    elif standard_valid and f2_val is not None:
        verdict = "SIMILAR" if f2_val >= 50.0 else "NOT_SIMILAR"
    elif need_bootstrap and boot_bca is not None:
        if boot_bca[0] >= 50.0:
            verdict = "SIMILAR"
        else:
            verdict = "INCONCLUSIVE_NEED_PBBM" if (f2_val is not None and f2_val >= 50.0) else "NOT_SIMILAR"
    else:
        verdict = "INCONCLUSIVE_NEED_PBBM"

    return ProfileComparisonResult(
        f1=f1_val,
        f2=f2_val,
        standard_f2_valid=standard_valid,
        rapid_dissolution_waiver=rapid_waiver,
        n_units_ref=int(ref_arr.shape[0]),
        n_units_test=int(test_arr.shape[0]),
        times_used=[float(t) for t in sel_times],
        times_excluded_above_85=excl_times,
        ref_means_used=[round(float(x), 2) for x in ref_mean],
        test_means_used=[round(float(x), 2) for x in test_mean],
        ref_rsd_pct=[round(float(x), 2) for x in ref_rsd],
        test_rsd_pct=[round(float(x), 2) for x in test_rsd],
        guardrail_checks=guardrails,
        guardrail_messages=messages,
        bootstrap_triggered=need_bootstrap,
        bootstrap_n_resamples=n_resamples if need_bootstrap else 0,
        bootstrap_f2_mean=boot_mean,
        bootstrap_f2_ci90_percentile=boot_pct,
        bootstrap_f2_ci90_bca=boot_bca,
        similarity_verdict=verdict,
    )


@dataclass(frozen=True)
class KineticFitResult:
    """Best-fit parametric dissolution model ranked by AICc."""

    model_name: str
    params: Dict[str, float]
    r_squared: float
    rmse_pct: float
    aicc: float
    predicted_pct: List[float]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def fit_dissolution_kinetics(
    times_min: Sequence[float],
    mean_dissolved_pct: Sequence[float],
) -> Dict[str, object]:
    """Fit Weibull, First-Order, Higuchi, and Korsmeyer-Peppas models to a mean release profile.

    Returns all candidate fits plus the AICc-selected best model (and Weibull td/beta
    for direct mechanistic PBBM coupling).
    """
    t = np.asarray(times_min, dtype=float)
    y = np.asarray(mean_dissolved_pct, dtype=float)
    mask = t > 0
    t_pos = t[mask]
    y_pos = y[mask]
    n = t_pos.size
    if n < 3:
        raise ValueError("Need at least 3 positive time points to fit dissolution kinetics.")

    def _weibull(x: np.ndarray, fmax: float, td: float, beta: float) -> np.ndarray:
        return fmax * (1.0 - np.exp(-((x / td) ** beta)))

    def _first_order(x: np.ndarray, fmax: float, k1: float) -> np.ndarray:
        return fmax * (1.0 - np.exp(-k1 * x))

    def _higuchi(x: np.ndarray, kh: float) -> np.ndarray:
        return np.minimum(100.0, kh * np.sqrt(x))

    def _peppas(x: np.ndarray, kp: float, n_exp: float) -> np.ndarray:
        return np.minimum(100.0, kp * (x**n_exp))

    candidates: List[KineticFitResult] = []
    specs = [
        ("Weibull", _weibull, [100.0, float(np.median(t_pos)), 1.0], ([50.0, 0.5, 0.2], [105.0, 2000.0, 4.0]), ["Fmax", "td_min", "beta"]),
        ("First-Order", _first_order, [100.0, 0.05], ([50.0, 1e-4], [105.0, 5.0]), ["Fmax", "k1_per_min"]),
        ("Higuchi", _higuchi, [10.0], ([0.01], [100.0]), ["kH_pct_per_sqrt_min"]),
        ("Korsmeyer-Peppas", _peppas, [10.0, 0.5], ([0.01, 0.1], [100.0, 1.5]), ["kP", "n_exponent"]),
    ]

    ss_tot = float(np.sum((y_pos - np.mean(y_pos)) ** 2))
    for name, fn, p0, bounds, pnames in specs:
        try:
            popt, _ = curve_fit(fn, t_pos, y_pos, p0=p0, bounds=bounds, maxfev=10000)
            y_pred = fn(t_pos, *popt)
            ss_res = float(np.sum((y_pos - y_pred) ** 2))
            rmse = float(np.sqrt(ss_res / n))
            r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0
            k = len(pnames) + 1  # parameters + variance
            aic = n * float(np.log(max(ss_res / n, 1e-12))) + 2.0 * k
            aicc = aic + (2.0 * k * (k + 1.0)) / max(n - k - 1.0, 1.0)
            candidates.append(
                KineticFitResult(
                    model_name=name,
                    params={pn: round(float(pv), 5) for pn, pv in zip(pnames, popt)},
                    r_squared=round(r2, 5),
                    rmse_pct=round(rmse, 3),
                    aicc=round(aicc, 3),
                    predicted_pct=[round(float(v), 2) for v in y_pred],
                )
            )
        except Exception:
            continue

    candidates.sort(key=lambda c: c.aicc)
    best = candidates[0]
    return {
        "best_model": best.model_name,
        "best_fit": best.to_dict(),
        "all_fits": [c.to_dict() for c in candidates],
    }
