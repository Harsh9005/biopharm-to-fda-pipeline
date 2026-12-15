"""Comprehensive unit and physics verification test suite for biopharm-to-fda-pipeline."""

from __future__ import annotations

from pathlib import Path
import json
import sys

import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from biopharm_to_fda.bcs_dcs import DrugCandidate, classify_drug
from biopharm_to_fda.cmc_regulatory import (
    compare_q1_q2_excipients,
    evaluate_ich_m9_biowaiver,
    route_regulatory_pathway,
)
from biopharm_to_fda.dissolution_qc import (
    compare_dissolution_profiles,
    evaluate_usp711_ir,
    fit_dissolution_kinetics,
)
from biopharm_to_fda.ivivc_engine import (
    FormulationIVIVCInput,
    convolve_1comp_pk,
    fit_and_validate_level_a_ivivc,
    select_ivivc_level,
    wagner_nelson_deconvolution,
)
from biopharm_to_fda.pbpk_pbbm import (
    PBBMParameters,
    PHYSIOLOGY_PRESETS,
    _gastric_solubility,
    _simulate_population_rk4_numpy,
    run_virtual_bioequivalence_sweep,
    simulate_pbbm_scipy,
)
from biopharm_to_fda.sensitivity import (
    run_biopharmaceutics_psa,
    run_global_lhs_psa,
    run_local_oat_psa,
)
from biopharm_to_fda.scenarios import (
    export_pipeline_outputs,
    run_clearol_50_anda,
    run_duramat_100_505b2,
    run_solubra_200_nce,
)


def test_bcs_and_dcs_separates_class_i_iia_iib_iii_iv() -> None:
    c1 = classify_drug(DrugCandidate("ClassI", 50, 5.0, 5.0, 5.0, 5.0, 5.0, 4.0e-4))
    assert c1.bcs_class == "BCS I"
    assert c1.dcs_class == "DCS I"
    assert c1.ich_m9_biowaiver_candidate is True

    # DCS IIa: D/S = 100 / 0.12 = 833 mL (>500), An ~ 5.2, SLAD = 0.12 * 500 * 5.2 = 312 mg >= 100 mg
    c2a = classify_drug(DrugCandidate("ClassIIa", 100, 0.12, 0.12, 0.12, 0.12, 0.15, 3.8e-4))
    assert c2a.bcs_class == "BCS II"
    assert c2a.dcs_class == "DCS IIa"

    # DCS IIb: D/S = 400 / 0.02 = 20000 mL, SLAD << 400 mg
    c2b = classify_drug(DrugCandidate("ClassIIb", 400, 0.02, 0.02, 0.02, 0.02, 0.08, 3.0e-4))
    assert c2b.bcs_class == "BCS II"
    assert c2b.dcs_class == "DCS IIb"
    assert any("Amorphous solid dispersion" in f for f in c2b.recommended_formulations)

    c3 = classify_drug(DrugCandidate("ClassIII", 20, 2.0, 2.0, 2.0, 2.0, 2.0, 0.4e-4))
    assert c3.bcs_class == "BCS III"
    assert c3.dcs_class == "DCS III"

    c4 = classify_drug(DrugCandidate("ClassIV", 200, 0.05, 0.05, 0.05, 0.05, 0.06, 0.4e-4))
    assert c4.bcs_class == "BCS IV"
    assert c4.dcs_class == "DCS IV"


def test_usp711_s1_s2_s3_oos_transitions() -> None:
    # S1 PASS: all 6 >= Q + 5 (85%)
    r_s1 = evaluate_usp711_ir([86, 88, 90, 91, 87, 89], q_value_pct=80.0)
    assert r_s1.stage_reached == "S1" and r_s1.passed is True

    # S2 PASS: unit 3 < 85% fails S1, 12-unit mean >= 80 and none < 65%
    r_s2 = evaluate_usp711_ir([86, 88, 82, 87, 89, 86, 85, 84, 83, 86, 88, 87], q_value_pct=80.0)
    assert r_s2.stage_reached == "S2" and r_s2.passed is True

    # S3 PASS: unit 1 < 85% fails S1, unit 7 < 65% fails S2, 24-unit mean >= 80, <=2 below 65%, 0 below 55%
    units_s3 = [82.0, 86.0, 87.0, 85.0, 88.0, 86.0, 62.0, 85.0, 86.0, 84.0, 87.0, 86.0] + [85.0] * 11 + [63.5]
    r_s3 = evaluate_usp711_ir(units_s3, q_value_pct=80.0)
    assert r_s3.stage_reached == "S3" and r_s3.passed is True

    # OOS: fails S1 (unit 1 < 85%), fails S2 (unit 7 < 65%), fails S3 (unit 24 < 55%)
    units_oos = [82.0, 86.0, 87.0, 85.0, 88.0, 86.0, 62.0, 85.0, 86.0, 84.0, 87.0, 86.0] + [85.0] * 11 + [52.0]
    r_oos = evaluate_usp711_ir(units_oos, q_value_pct=80.0)
    assert r_oos.stage_reached == "OOS" and r_oos.passed is False


def test_f1_f2_exact_identity_and_85pct_truncation_and_bootstrap_trigger() -> None:
    times = [10, 15, 20, 30, 45, 60]
    base = np.array([30.0, 50.0, 70.0, 86.0, 93.0, 97.0])
    # Identical profiles with small low-RSD jitter -> f1 near 0, f2 near 100, tail >85% truncated after 30 min
    rng = np.random.default_rng(7)
    ref = np.clip(base[None, :] + rng.normal(0.0, 1.0, size=(12, 6)), 0.0, 100.0)
    res_same = compare_dissolution_profiles(times, ref, ref.copy())
    assert res_same.f1 == 0.0
    assert res_same.f2 == 100.0
    assert res_same.times_excluded_above_85 == [45.0, 60.0]
    assert res_same.standard_f2_valid is True
    assert res_same.similarity_verdict == "SIMILAR"

    # Exactly 10% constant difference -> analytical f2 = 50 * log10((1 + 100)^-0.5 * 100) ~ 49.89
    ref_const = np.tile([30.0, 50.0, 70.0, 80.0], (12, 1))
    test_const = ref_const + 10.0
    res_10 = compare_dissolution_profiles([10, 20, 30, 45], ref_const, test_const)
    assert abs(res_10.f2 - 49.89) < 0.05

    # High RSD at 20 min (>10%) must invalidate standard f2 and auto-trigger BCa bootstrap
    noisy_test = ref.copy()
    noisy_test[:, 2] += np.linspace(-18.0, 18.0, 12)
    res_noisy = compare_dissolution_profiles(times, ref, noisy_test, n_resamples=1000, seed=11)
    assert res_noisy.standard_f2_valid is False
    assert res_noisy.bootstrap_triggered is True
    assert res_noisy.bootstrap_f2_ci90_bca is not None


def test_dissolution_kinetic_fit_recovers_weibull() -> None:
    t = np.array([5, 10, 15, 20, 30, 45, 60], dtype=float)
    y = 100.0 * (1.0 - np.exp(-((t / 22.0) ** 1.35)))
    fit = fit_dissolution_kinetics(t, y)
    assert fit["best_model"] == "Weibull"
    assert abs(fit["best_fit"]["params"]["td_min"] - 22.0) < 0.2
    assert abs(fit["best_fit"]["params"]["beta"] - 1.35) < 0.05


def test_wagner_nelson_and_level_a_ivivc_fda_1997_pass() -> None:
    ke, vd, f_bio = 0.20, 40.0, 0.85
    t = np.linspace(0.0, 24.0, 49)
    fa_true = 1.0 - np.exp(-0.30 * t)
    _, conc = convolve_1comp_pk(t, fa_true, 100.0, f_bio, vd, ke)
    wn = wagner_nelson_deconvolution(t, conc, ke)
    # Deconvolved Fa should closely recover true 1 - exp(-0.30 t) at t = 4 h (~69.9%)
    idx_4h = int(np.argmin(np.abs(t - 4.0)))
    assert abs(wn["fa_pct"][idx_4h] - fa_true[idx_4h] * 100.0) < 3.0

    rec = select_ivivc_level("ER", "BCS II", 3, dissolution_rate_limiting=True)
    assert rec.recommended_level == "Level A" and rec.supports_biowaiver is True

    # Full Scenario 3 Level A IVIVC must pass FDA 1997 internal & external %PE <= 10%
    sc3 = run_duramat_100_505b2(n_virtual_subjects=120, device="cpu")
    val = sc3["ivivc_results"]["fda_1997_validation"]
    assert val["internal_pass"] is True
    assert val["external_pass"] is True
    assert val["internal_mean_pe_cmax_pct"] <= 10.0
    assert val["internal_mean_pe_auc_pct"] <= 10.0


def test_pbbm_physics_asd_food_ppi_and_vbe_safe_space() -> None:
    # Weak-base ASD vs crystalline & Fasted vs Fed vs PPI physics sanity checks
    base = PBBMParameters(
        drug_name="TestWeakBase",
        dose_mg=200.0,
        solubility_gastric_fasted_mg_ml=0.45,
        solubility_gastric_ppi_mg_ml=0.025,
        solubility_fassif_cryst_mg_ml=0.04,
        supersaturation_ratio=5.0,
        precipitation_rate_per_h=0.45,
        particle_d90_um=35.0,
    )
    cryst = PBBMParameters(
        drug_name="TestCryst",
        dose_mg=200.0,
        solubility_gastric_fasted_mg_ml=0.45,
        solubility_gastric_ppi_mg_ml=0.025,
        solubility_fassif_cryst_mg_ml=0.04,
        supersaturation_ratio=1.0,
        precipitation_rate_per_h=0.0,
        particle_d90_um=35.0,
    )
    pk_asd = simulate_pbbm_scipy(base, PHYSIOLOGY_PRESETS["fasted"])
    pk_cryst = simulate_pbbm_scipy(cryst, PHYSIOLOGY_PRESETS["fasted"])
    pk_fed = simulate_pbbm_scipy(base, PHYSIOLOGY_PRESETS["fed"])
    pk_ppi = simulate_pbbm_scipy(base, PHYSIOLOGY_PRESETS["ppi"])

    # ASD must outperform unenabled crystalline tablet in AUC and fa
    assert pk_asd["auc_0_t_ng_h_ml"] > pk_cryst["auc_0_t_ng_h_ml"]
    assert pk_asd["fa_pct"] > pk_cryst["fa_pct"]
    # High-fat meal bile micelles increase AUC vs fasted for poorly soluble lipophilic API
    assert pk_fed["auc_0_t_ng_h_ml"] > pk_asd["auc_0_t_ng_h_ml"]
    # PPI elevates gastric pH -> lowers weak-base Cmax compared to fasted gastric pH 1.6
    assert pk_ppi["cmax_ng_ml"] < pk_asd["cmax_ng_ml"]

    # Reference D90 against itself must give GMR near 100% and PASS Virtual BE
    vbe = run_virtual_bioequivalence_sweep(
        ref_params=base,
        sweep_axis="particle_d90_um",
        sweep_values=[35.0, 260.0],
        n_virtual_subjects=150,
        device="auto",
    )
    ref_row = vbe["sweep_results"][0]
    assert 95.0 <= ref_row["cmax_gmr_pct"] <= 105.0
    assert ref_row["be_pass_overall"] is True


def test_cmc_q1_q2_ich_m9_and_end_to_end_export(tmp_path: Path) -> None:
    q = compare_q1_q2_excipients({"MCC": 50.0, "Lactose": 50.0}, {"MCC": 52.0, "Lactose": 48.0}, 5.0)
    assert q.q1_pass is True and q.q2_pass is True

    q_fail = compare_q1_q2_excipients({"MCC": 50.0, "Lactose": 50.0}, {"MCC": 60.0, "Lactose": 40.0}, 5.0)
    assert q_fail.q2_pass is False

    w = evaluate_ich_m9_biowaiver(
        "BCS I", "IR", False,
        {"pH 1.2": 92.0, "pH 4.5": 90.0, "pH 6.8": 89.0},
        {"pH 1.2": 98.0, "pH 4.5": 97.0, "pH 6.8": 97.0},
    )
    assert w["ich_m9_biowaiver_eligible"] is True

    reg = route_regulatory_pathway("GENERIC_ANDA", "BCS I", True, False, False)
    assert "ANDA" in reg["fda_pathway"] and "ICH M9" in reg["biopharmaceutics_bridge"]

    # Full 3-scenario smoke + CSV/JSON/CMC export
    res = {
        "solubra_200_nce": run_solubra_200_nce(n_virtual_subjects=100, device="auto"),
        "clearol_50_anda": run_clearol_50_anda(),
        "duramat_100_505b2": run_duramat_100_505b2(n_virtual_subjects=100, device="auto"),
    }
    written = export_pipeline_outputs(res, tmp_path)
    assert Path(written["pipeline_results_json"]).exists()
    assert Path(written["vbe_csv"]).exists()
    assert Path(written["psa_tornado_csv"]).exists()
    assert Path(written["psa_global_csv"]).exists()
    data = json.loads(Path(written["pipeline_results_json"]).read_text(encoding="utf-8"))
    assert set(data.keys()) == {"solubra_200_nce", "clearol_50_anda", "duramat_100_505b2"}


def test_pbbm_exact_mass_conservation_and_ode_auc_agreement() -> None:
    """Qualification-style accounting check: exact mass balance across all 10 states + ODE AUC."""
    asd = PBBMParameters(
        drug_name="MassCheckASD",
        dose_mg=200.0,
        solubility_gastric_fasted_mg_ml=0.45,
        solubility_gastric_ppi_mg_ml=0.025,
        solubility_fassif_cryst_mg_ml=0.04,
        supersaturation_ratio=5.0,
        precipitation_rate_per_h=0.45,
        particle_d90_um=35.0,
    )
    er = PBBMParameters(
        drug_name="MassCheckER",
        dose_mg=100.0,
        solubility_gastric_fasted_mg_ml=0.25,
        solubility_gastric_ppi_mg_ml=0.25,
        solubility_fassif_cryst_mg_ml=0.16,
        release_rate_cap_per_h=0.32,
        particle_d90_um=45.0,
    )
    for params, phys in (
        (asd, PHYSIOLOGY_PRESETS["fasted"]),
        (asd, PHYSIOLOGY_PRESETS["fed"]),
        (asd, PHYSIOLOGY_PRESETS["ppi"]),
        (er, PHYSIOLOGY_PRESETS["fasted"]),
    ):
        out = simulate_pbbm_scipy(params, phys, t_end_h=24.0, n_points=241)
        assert out["mass_balance_max_abs_err_mg"] < 1e-7
        assert out["mass_balance_rel_err"] < 1e-9
        assert out["min_state_mg"] >= -1e-9
        # Sum of end-of-horizon mass fractions must equal 100%
        mb = out["mass_breakdown_end_pct"]
        assert abs(sum(mb.values()) - 100.0) < 0.02
        # Continuous ODE AUC integral and fine-grid trapezoidal NCA AUC must agree tightly
        rel_auc_diff = abs(out["auc_0_t_ode_ng_h_ml"] - out["auc_0_t_ng_h_ml"]) / out["auc_0_t_ode_ng_h_ml"]
        assert rel_auc_diff < 0.005


def test_pbbm_analytical_wilkinson_shand_auc_inf_and_dose_linearity() -> None:
    """Verify exact Wilkinson-Shand well-stirred Fh, analytical AUC_inf, and linear dose scaling."""
    # High-solubility linear-sink BCS I probe with complete rapid absorption (no saturation, no precipitation)
    sink_100 = PBBMParameters(
        drug_name="SinkLinear100",
        dose_mg=100.0,
        solubility_gastric_fasted_mg_ml=200.0,
        solubility_gastric_ppi_mg_ml=200.0,
        solubility_fassif_cryst_mg_ml=200.0,
        supersaturation_ratio=1.0,
        precipitation_rate_per_h=0.0,
        particle_d90_um=10.0,
        peff_cm_s=8.0e-4,
        fg_gut_availability=0.90,
        fu_plasma=0.10,
        cl_int_hepatic_l_h=150.0,
        qh_hepatic_blood_flow_l_h=90.0,
        vc_l=30.0,
        vp_l=40.0,
        q12_l_h=15.0,
        cl_renal_l_h=2.0,
    )
    # 1. Analytical Wilkinson-Shand (1975) hepatic availability Fh = Qh / (Qh + fu * CLint)
    expected_fh = 90.0 / (90.0 + 0.10 * 150.0)
    assert abs(sink_100.hepatic_availability_fh() - expected_fh) < 1e-12

    # 2. Simulate to near-infinity (120 h) and verify AUC_inf = (Dose * Fa * Fg * Fh / CL_tot) * 1000
    phys = PHYSIOLOGY_PRESETS["fasted"]
    out_100 = simulate_pbbm_scipy(sink_100, phys, t_end_h=120.0, n_points=1201)
    fa_sim = out_100["fa_pct"] / 100.0
    analytical_auc_inf = (
        sink_100.dose_mg * fa_sim * sink_100.fg_gut_availability * expected_fh / sink_100.total_clearance_l_h()
    ) * 1000.0
    rel_err = abs(out_100["auc_0_t_ode_ng_h_ml"] - analytical_auc_inf) / analytical_auc_inf
    assert rel_err < 0.01

    # 3. Exact linear dose scaling (2x dose -> 2x Cmax and 2x AUC under sink conditions)
    sink_200 = PBBMParameters(**{**sink_100.__dict__, "drug_name": "SinkLinear200", "dose_mg": 200.0})
    out_200 = simulate_pbbm_scipy(sink_200, phys, t_end_h=120.0, n_points=1201)
    assert abs((out_200["cmax_ng_ml"] / out_100["cmax_ng_ml"]) - 2.0) < 1e-4
    assert abs((out_200["auc_0_t_ode_ng_h_ml"] / out_100["auc_0_t_ode_ng_h_ml"]) - 2.0) < 1e-4


def test_pbbm_rk4_cross_solver_parity_and_step_convergence() -> None:
    """Independent solver check: vectorized NumPy RK4 (and PyTorch if available) matches SciPy RK45."""
    params = PBBMParameters(
        drug_name="SolverParityASD",
        dose_mg=200.0,
        solubility_gastric_fasted_mg_ml=0.45,
        solubility_gastric_ppi_mg_ml=0.025,
        solubility_fassif_cryst_mg_ml=0.04,
        supersaturation_ratio=5.0,
        precipitation_rate_per_h=0.45,
        particle_d90_um=35.0,
        peff_cm_s=3.4e-4,
    )
    phys = PHYSIOLOGY_PRESETS["fasted"]
    ref = simulate_pbbm_scipy(params, phys, t_end_h=24.0, n_points=481)

    n = 1
    z_nw = np.array([params.noyes_whitney_z_ml_per_mg_h()])
    s_st = np.array([_gastric_solubility(params, phys)])
    s_c = np.array([params.solubility_fassif_cryst_mg_ml * phys.bile_solubility_multiplier])
    s_a = s_c * params.supersaturation_ratio
    ka = np.array([(2.0 * params.peff_cm_s * 3600.0) / phys.intestinal_radius_cm])
    f_fp = np.array([params.fg_gut_availability * params.hepatic_availability_fh()])
    vc = np.array([params.vc_l])
    k10 = np.array([params.total_clearance_l_h() / params.vc_l])
    k12 = np.array([params.q12_l_h / params.vc_l])
    k21 = np.array([params.q12_l_h / params.vp_l])
    k_ge = np.array([phys.gastric_emptying_per_h])
    k_si = np.array([phys.intestinal_transit_per_h])
    v_st = np.array([phys.gastric_volume_ml])
    v_si = np.array([phys.intestinal_volume_ml])
    k_prec = np.array([params.precipitation_rate_per_h])

    cm_coarse, auc_coarse = _simulate_population_rk4_numpy(
        n, params.dose_mg, z_nw, s_st, s_c, s_a, ka, f_fp, k10, k12, k21, vc,
        k_ge, k_si, v_st, v_si, k_prec, None, 24.0, 0.02,
    )
    cm_fine, auc_fine = _simulate_population_rk4_numpy(
        n, params.dose_mg, z_nw, s_st, s_c, s_a, ka, f_fp, k10, k12, k21, vc,
        k_ge, k_si, v_st, v_si, k_prec, None, 24.0, 0.005,
    )
    # Fine RK4 must match SciPy RK45 reference within 0.25%
    assert abs(cm_fine[0] - ref["cmax_ng_ml"]) / ref["cmax_ng_ml"] < 0.0025
    assert abs(auc_fine[0] - ref["auc_0_t_ode_ng_h_ml"]) / ref["auc_0_t_ode_ng_h_ml"] < 0.0025
    # Step refinement from dt=0.02 -> 0.005 must converge smoothly
    assert abs(auc_fine[0] - ref["auc_0_t_ode_ng_h_ml"]) <= abs(auc_coarse[0] - ref["auc_0_t_ode_ng_h_ml"]) + 1e-2


def test_biopharmaceutics_psa_local_tornado_and_global_prcc() -> None:
    """Verify directional physics, elasticities, risk tiering, and reproducible LHS PRCC."""
    pbbm_ref = PBBMParameters(
        drug_name="Solubra-200 ASD",
        dose_mg=200.0,
        solubility_gastric_fasted_mg_ml=0.45,
        solubility_gastric_ppi_mg_ml=0.025,
        solubility_fassif_cryst_mg_ml=0.04,
        supersaturation_ratio=5.0,
        precipitation_rate_per_h=0.45,
        particle_d90_um=35.0,
        peff_cm_s=3.4e-4,
        fg_gut_availability=0.92,
        fu_plasma=0.08,
        cl_int_hepatic_l_h=140.0,
        vc_l=32.0,
        vp_l=58.0,
        q12_l_h=16.0,
    )
    oat = run_local_oat_psa(pbbm_ref, PHYSIOLOGY_PRESETS["fasted"])
    by_key = {r["parameter"]: r for r in oat["tornado_results"]}

    # Larger particle D90, faster precipitation, and higher gastric pH (PPI) must reduce Cmax
    assert by_key["particle_d90_um"]["cmax_at_high_pct_change"] < 0.0
    assert by_key["particle_d90_um"]["elasticity_cmax"] < 0.0
    assert by_key["precipitation_rate_per_h"]["cmax_at_high_pct_change"] < 0.0
    assert by_key["gastric_ph"]["cmax_at_high_pct_change"] < 0.0
    # Higher ASD supersaturation, FaSSIF solubility, and Peff must increase Cmax
    assert by_key["supersaturation_ratio"]["cmax_at_high_pct_change"] > 0.0
    assert by_key["solubility_fassif_cryst_mg_ml"]["cmax_at_high_pct_change"] > 0.0
    assert by_key["peff_cm_s"]["cmax_at_high_pct_change"] > 0.0
    assert all(r["risk_tier"] in {"HIGH", "MODERATE", "LOW"} for r in oat["tornado_results"])

    # Global LHS PRCC must be reproducible across identical seeds and bounded in [-1, 1]
    gl1 = run_global_lhs_psa(pbbm_ref, n_samples=160, seed=42, device="cpu")
    gl2 = run_global_lhs_psa(pbbm_ref, n_samples=160, seed=42, device="cpu")
    assert gl1["global_sensitivity"] == gl2["global_sensitivity"]
    prcc_map = {r["parameter"]: r for r in gl1["global_sensitivity"]}
    assert -1.0 <= prcc_map["particle_d90_um"]["prcc_cmax"] < 0.0
    assert 0.0 < prcc_map["supersaturation_ratio"]["prcc_cmax"] <= 1.0
    assert 0.0 <= gl1["joint_within_80_125_pct"] <= 100.0


def test_combined_biopharmaceutics_psa_flags_high_risk_cmas() -> None:
    """Combined PSA wrapper must flag at least one HIGH-risk CMA for a DCS IIb ASD tablet."""
    pbbm_ref = PBBMParameters(
        drug_name="Solubra-200 ASD",
        dose_mg=200.0,
        solubility_gastric_fasted_mg_ml=0.45,
        solubility_gastric_ppi_mg_ml=0.025,
        solubility_fassif_cryst_mg_ml=0.04,
        supersaturation_ratio=5.0,
        precipitation_rate_per_h=0.45,
        particle_d90_um=35.0,
        peff_cm_s=3.4e-4,
    )
    psa = run_biopharmaceutics_psa(pbbm_ref, n_lhs_samples=120, seed=7, device="cpu")
    assert len(psa["high_risk_attributes"]) >= 1
    assert len(psa["local_oat"]["tornado_results"]) == 7
    assert len(psa["global_lhs"]["global_sensitivity"]) == 7
