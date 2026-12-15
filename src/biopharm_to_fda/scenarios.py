"""Three transparent, synthetic end-to-end oral drug benchmark scenarios (zero proprietary IP).

1. solubra_200_nce:
   BCS II / DCS IIb weak-base NCE enabled via Amorphous Solid Dispersion (ASD).
   Demonstrates RSD-triggered BCa bootstrapped f2, fasted/fed/PPI PBBM shifts, and
   PBBM Virtual Bioequivalence Safe Space superseding conservative f2 limits -> FDA NDA 505(b)(1).

2. clearol_50_anda:
   BCS I / DCS I rapidly dissolving IR generic tablet.
   Demonstrates >=85% in <=15 min shortcut, Q1/Q2 +/-5% excipient verification, USP <711> S1 pass,
   and automated ICH M9 BCS Class I Biowaiver -> FDA ANDA 505(j).

3. duramat_100_505b2:
   BCS II / DCS IIa extended-release (ER) matrix hybrid tablet.
   Demonstrates Level A Wagner-Nelson IVIVC across Fast/Medium/Slow internal + external validation
   batches passing FDA 1997 %PE <= 10%, coupled with PBBM release-rate Safe Space -> FDA NDA 505(b)(2).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import csv
import json

import numpy as np

from .bcs_dcs import DrugCandidate, classify_drug
from .cmc_regulatory import (
    assemble_module3_cmc_summary,
    compare_q1_q2_excipients,
    evaluate_ich_m9_biowaiver,
    route_regulatory_pathway,
)
from .dissolution_qc import (
    compare_dissolution_profiles,
    evaluate_usp711_ir,
    fit_dissolution_kinetics,
)
from .ivivc_engine import (
    FormulationIVIVCInput,
    convolve_1comp_pk,
    fit_and_validate_level_a_ivivc,
    select_ivivc_level,
)
from .pbpk_pbbm import (
    PBBMParameters,
    PHYSIOLOGY_PRESETS,
    run_virtual_bioequivalence_sweep,
    simulate_pbbm_scipy,
)
from .sensitivity import run_biopharmaceutics_psa


def _synth_dissolution_units(
    times_min: List[float],
    mean_curve: List[float],
    rsd_profile: List[float],
    n_units: int,
    seed: int,
) -> np.ndarray:
    """Generate reproducible unit-level dissolution curves around a target mean & %RSD."""
    rng = np.random.default_rng(seed)
    means = np.asarray(mean_curve, dtype=float)
    rsds = np.asarray(rsd_profile, dtype=float)
    sd = means * (rsds / 100.0)
    # Correlated unit-level offset + per-timepoint analytical noise (realistic tablet behavior)
    unit_z = rng.normal(0.0, 0.78, size=(n_units, 1))
    point_z = rng.normal(0.0, 0.62, size=(n_units, len(times_min)))
    mat = means[None, :] + sd[None, :] * (unit_z + point_z)
    return np.clip(mat, 0.0, 102.0)


def run_solubra_200_nce(n_virtual_subjects: int = 1000, device: str = "auto") -> Dict[str, object]:
    """Scenario 1: BCS II / DCS IIb Weak-Base ASD NCE -> FDA NDA 505(b)(1)."""
    candidate = DrugCandidate(
        name="Solubra-200 (ASD Tablet)",
        dose_mg=200.0,
        solubility_ph12_mg_ml=0.45,
        solubility_ph45_mg_ml=0.06,
        solubility_ph68_mg_ml=0.015,
        solubility_fassif_mg_ml=0.04,
        solubility_fessif_mg_ml=0.14,
        peff_cm_s=3.4e-4,
        fa_human_pct=91.0,
        particle_d90_um=35.0,
        ionization_type="weak_base",
        pka=5.4,
        logp=3.8,
        mw_g_mol=462.0,
        dosage_form="IR",
    )
    cls = classify_drug(candidate)

    # Dissolution QC: Clinical Ref ASD batch vs Commercial Scale-Up Test batch
    # Slight early-timepoint coning raises RSD > 20% at 10 min -> triggers BCa bootstrapped f2!
    times = [10.0, 15.0, 20.0, 30.0, 45.0, 60.0]
    ref_mean = [34.0, 52.0, 68.0, 82.0, 91.0, 96.0]
    test_mean = [26.0, 43.0, 60.0, 77.0, 89.0, 95.0]
    ref_units = _synth_dissolution_units(times, ref_mean, [22.0, 11.5, 8.5, 6.0, 4.0, 3.0], n_units=12, seed=101)
    test_units = _synth_dissolution_units(times, test_mean, [24.0, 12.0, 9.0, 6.5, 4.5, 3.2], n_units=12, seed=102)

    diss_qc = compare_dissolution_profiles(times, ref_units, test_units, n_resamples=5000, seed=101)
    kinetics = fit_dissolution_kinetics(times, ref_units.mean(axis=0))

    # USP <711> at 45 min (Q = 80%): first 6 fail S1 because one unit is 83.4% (<85%), passes cleanly at S2 (n=12)!
    usp_units = [89.2, 91.5, 83.4, 88.6, 90.1, 87.9, 89.8, 92.0, 86.5, 90.4, 88.1, 91.2]
    usp711 = evaluate_usp711_ir(usp_units, q_value_pct=80.0)

    # IVIVC level router (nonlinear weak-base ASD supersaturation -> Direct PBBM!)
    ivivc_rec = select_ivivc_level(
        dosage_form="IR",
        bcs_class=cls.bcs_class,
        n_release_rate_formulations=2,
        dissolution_rate_limiting=True,
        nonlinear_gi_effects=True,
    )

    # Mechanistic PBBM: Compare Fasted, Fed, PPI, and Crystalline (no ASD) vs ASD (5x spring, HPMCAS parachute)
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
    pbbm_cryst = PBBMParameters(
        drug_name="Solubra-200 Crystalline (Unenabled)",
        dose_mg=200.0,
        solubility_gastric_fasted_mg_ml=0.45,
        solubility_gastric_ppi_mg_ml=0.025,
        solubility_fassif_cryst_mg_ml=0.04,
        supersaturation_ratio=1.0,
        precipitation_rate_per_h=0.0,
        particle_d90_um=35.0,
        peff_cm_s=3.4e-4,
        fg_gut_availability=0.92,
        fu_plasma=0.08,
        cl_int_hepatic_l_h=140.0,
        vc_l=32.0,
        vp_l=58.0,
        q12_l_h=16.0,
    )
    pk_fasted_asd = simulate_pbbm_scipy(pbbm_ref, PHYSIOLOGY_PRESETS["fasted"])
    pk_fed_asd = simulate_pbbm_scipy(pbbm_ref, PHYSIOLOGY_PRESETS["fed"])
    pk_ppi_asd = simulate_pbbm_scipy(pbbm_ref, PHYSIOLOGY_PRESETS["ppi"])
    pk_fasted_cryst = simulate_pbbm_scipy(pbbm_cryst, PHYSIOLOGY_PRESETS["fasted"])

    # Virtual Bioequivalence Safe Space sweep over granule/API particle D90 (um)
    d90_grid = [10.0, 20.0, 35.0, 55.0, 80.0, 110.0, 145.0, 185.0, 230.0]
    vbe_safe_space = run_virtual_bioequivalence_sweep(
        ref_params=pbbm_ref,
        sweep_axis="particle_d90_um",
        sweep_values=d90_grid,
        physiology=PHYSIOLOGY_PRESETS["fasted"],
        n_virtual_subjects=n_virtual_subjects,
        n_crossover_trial_size=36,
        seed=2026,
        device=device,
    )

    # Biopharmaceutics Parameter Sensitivity Analysis (Local OAT Tornado + Global LHS PRCC)
    n_lhs = max(250, min(n_virtual_subjects, 1000))
    psa_risk = run_biopharmaceutics_psa(
        base_params=pbbm_ref,
        base_physiology=PHYSIOLOGY_PRESETS["fasted"],
        n_lhs_samples=n_lhs,
        seed=2026,
        device=device,
    )

    ich_m9 = evaluate_ich_m9_biowaiver(
        bcs_class=cls.bcs_class,
        dosage_form="IR",
        narrow_therapeutic_index=False,
        dissolved_15min_by_ph={"pH 1.2": 62.0, "pH 4.5": 48.0, "pH 6.8": 43.0},
        dissolved_30min_by_ph={"pH 1.2": 88.0, "pH 4.5": 79.0, "pH 6.8": 77.0},
    )
    reg = route_regulatory_pathway(
        submission_type="NCE",
        bcs_class=cls.bcs_class,
        ich_m9_eligible=bool(ich_m9["ich_m9_biowaiver_eligible"]),
        ivivc_validated=False,
        pbbm_safe_space_established=vbe_safe_space["n_passing_variants"] >= 3,
    )
    cmc_md = assemble_module3_cmc_summary(
        scenario_id="solubra_200_nce",
        classification=cls.to_dict(),
        dissolution_qc=diss_qc.to_dict(),
        usp711=usp711.to_dict(),
        ivivc_summary=None,
        pbbm_vbe=vbe_safe_space,
        ich_m9=ich_m9,
        regulatory=reg,
    )

    return {
        "scenario_id": "solubra_200_nce",
        "title": "Solubra-200 (BCS II / DCS IIb Weak-Base ASD NCE -> FDA NDA 505(b)(1))",
        "classification": cls.to_dict(),
        "dissolution_qc": diss_qc.to_dict(),
        "dissolution_kinetics": kinetics,
        "usp711": usp711.to_dict(),
        "ivivc_recommendation": ivivc_rec.to_dict(),
        "pbbm_profiles": {
            "fasted_asd": pk_fasted_asd,
            "fed_asd": pk_fed_asd,
            "ppi_asd": pk_ppi_asd,
            "fasted_crystalline": pk_fasted_cryst,
        },
        "vbe_safe_space": vbe_safe_space,
        "psa_risk_assessment": psa_risk,
        "ich_m9": ich_m9,
        "regulatory": reg,
        "cmc_markdown": cmc_md,
    }


def run_clearol_50_anda() -> Dict[str, object]:
    """Scenario 2: BCS I / DCS I Rapidly Dissolving IR Generic -> FDA ANDA 505(j) + ICH M9 Biowaiver."""
    candidate = DrugCandidate(
        name="Clearol-50 (IR Generic Tablet)",
        dose_mg=50.0,
        solubility_ph12_mg_ml=6.5,
        solubility_ph45_mg_ml=5.2,
        solubility_ph68_mg_ml=4.8,
        solubility_fassif_mg_ml=5.0,
        solubility_fessif_mg_ml=5.4,
        peff_cm_s=4.2e-4,
        fa_human_pct=96.0,
        particle_d90_um=60.0,
        ionization_type="neutral",
        logp=1.2,
        mw_g_mol=295.0,
        dosage_form="IR",
    )
    cls = classify_drug(candidate)

    times = [5.0, 10.0, 15.0, 20.0, 30.0]
    ref_units = _synth_dissolution_units(times, [58.0, 82.0, 93.0, 97.0, 99.0], [9.0, 5.0, 3.0, 2.0, 1.5], 12, 201)
    test_units = _synth_dissolution_units(times, [55.0, 80.0, 91.5, 96.5, 98.5], [8.5, 5.2, 3.2, 2.1, 1.4], 12, 202)
    diss_qc = compare_dissolution_profiles(times, ref_units, test_units, n_resamples=2000, seed=201)
    kinetics = fit_dissolution_kinetics(times, ref_units.mean(axis=0))

    usp_units = [93.4, 94.1, 91.8, 95.0, 92.6, 93.9]
    usp711 = evaluate_usp711_ir(usp_units, q_value_pct=80.0)

    q1q2 = compare_q1_q2_excipients(
        ref_formula_pct_ww={
            "Microcrystalline Cellulose": 52.0,
            "Lactose Monohydrate": 38.0,
            "Croscarmellose Sodium": 5.0,
            "Povidone K30": 4.0,
            "Magnesium Stearate": 1.0,
        },
        test_formula_pct_ww={
            "Microcrystalline Cellulose": 53.2,
            "Lactose Monohydrate": 36.9,
            "Croscarmellose Sodium": 4.9,
            "Povidone K30": 4.0,
            "Magnesium Stearate": 1.0,
        },
        tolerance_rel_pct=5.0,
    )

    ich_m9 = evaluate_ich_m9_biowaiver(
        bcs_class=cls.bcs_class,
        dosage_form="IR",
        narrow_therapeutic_index=False,
        dissolved_15min_by_ph={"pH 1.2": 93.0, "pH 4.5": 91.5, "pH 6.8": 90.2},
        dissolved_30min_by_ph={"pH 1.2": 99.0, "pH 4.5": 98.4, "pH 6.8": 97.9},
        q1q2_result=q1q2,
    )
    ivivc_rec = select_ivivc_level("IR", cls.bcs_class, 1, dissolution_rate_limiting=False)
    reg = route_regulatory_pathway(
        submission_type="GENERIC_ANDA",
        bcs_class=cls.bcs_class,
        ich_m9_eligible=bool(ich_m9["ich_m9_biowaiver_eligible"]),
        ivivc_validated=False,
        pbbm_safe_space_established=False,
    )
    cmc_md = assemble_module3_cmc_summary(
        scenario_id="clearol_50_anda",
        classification=cls.to_dict(),
        dissolution_qc=diss_qc.to_dict(),
        usp711=usp711.to_dict(),
        ivivc_summary=None,
        pbbm_vbe=None,
        ich_m9=ich_m9,
        regulatory=reg,
    )

    return {
        "scenario_id": "clearol_50_anda",
        "title": "Clearol-50 (BCS I / DCS I IR Generic -> FDA ANDA 505(j) + ICH M9 Biowaiver)",
        "classification": cls.to_dict(),
        "dissolution_qc": diss_qc.to_dict(),
        "dissolution_kinetics": kinetics,
        "usp711": usp711.to_dict(),
        "q1_q2_comparison": q1q2.to_dict(),
        "ivivc_recommendation": ivivc_rec.to_dict(),
        "ich_m9": ich_m9,
        "regulatory": reg,
        "cmc_markdown": cmc_md,
    }


def run_duramat_100_505b2(n_virtual_subjects: int = 1000, device: str = "auto") -> Dict[str, object]:
    """Scenario 3: BCS II / DCS IIa Extended-Release Hybrid -> FDA NDA 505(b)(2) + Level A IVIVC + PBBM CRS."""
    candidate = DrugCandidate(
        name="Duramat-100 ER (Matrix Tablet)",
        dose_mg=100.0,
        solubility_ph12_mg_ml=0.18,
        solubility_ph45_mg_ml=0.19,
        solubility_ph68_mg_ml=0.18,
        solubility_fassif_mg_ml=0.16,
        solubility_fessif_mg_ml=0.22,
        peff_cm_s=3.8e-4,
        fa_human_pct=93.0,
        particle_d90_um=40.0,
        ionization_type="neutral",
        logp=2.7,
        mw_g_mol=378.0,
        dosage_form="ER",
    )
    cls = classify_drug(candidate)

    # Synthetic clinical + in vitro ER dataset with realistic Levy time-scaling (1.15x) & assay noise
    ke = 0.22  # 1/h (t1/2 ~ 3.15 h)
    vd = 42.0  # L
    f_bio = 0.85
    diss_t = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 24.0])
    pk_t = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 24.0])
    rng = np.random.default_rng(303)

    er_specs = [
        ("Fast-ER (Internal)", "internal", 0.42, 1.12),
        ("Medium-ER (Internal)", "internal", 0.24, 1.16),
        ("Slow-ER (Internal)", "internal", 0.13, 1.20),
        ("Target-ER (External)", "external", 0.29, 1.15),
    ]
    ivivc_inputs: List[FormulationIVIVCInput] = []
    for name, role, k_rel, beta in er_specs:
        # In vitro release curve (%)
        diss_pct = 100.0 * (1.0 - np.exp(-((k_rel * diss_t) ** beta)))
        # True in vivo cumulative absorption with 1.15x in vivo time scale + slight biological noise
        fa_true_pk = 1.0 - np.exp(-((k_rel * (1.15 * pk_t)) ** beta))
        _, c_clean = convolve_1comp_pk(pk_t, fa_true_pk, 100.0, f_bio, vd, ke)
        noise = 1.0 + rng.normal(0.0, 0.025, size=pk_t.size)
        noise[0] = 1.0
        c_obs = np.maximum(c_clean * noise, 0.0)
        ivivc_inputs.append(
            FormulationIVIVCInput(
                name=name,
                role=role,
                dose_mg=100.0,
                diss_times_h=diss_t.tolist(),
                diss_pct=[round(float(x), 2) for x in diss_pct],
                pk_times_h=pk_t.tolist(),
                pk_conc_ng_ml=[round(float(x), 3) for x in c_obs],
            )
        )

    ivivc_rec = select_ivivc_level("ER", cls.bcs_class, 3, dissolution_rate_limiting=True, nonlinear_gi_effects=False)
    ivivc_res = fit_and_validate_level_a_ivivc(ivivc_inputs, ke_per_h=ke, vd_l=vd, bioavailability_f=f_bio)

    # Dissolution QC comparing Medium-ER Reference vs Target-ER Test (standard f2 valid!)
    qc_times_min = [60.0, 120.0, 240.0, 360.0, 480.0, 720.0]
    med_mean = [float(np.interp(t / 60.0, diss_t, ivivc_inputs[1].diss_pct)) for t in qc_times_min]
    tgt_mean = [float(np.interp(t / 60.0, diss_t, ivivc_inputs[3].diss_pct)) for t in qc_times_min]
    ref_u = _synth_dissolution_units(qc_times_min, med_mean, [6.0, 5.0, 4.2, 3.8, 3.5, 3.0], 12, 301)
    tgt_u = _synth_dissolution_units(qc_times_min, tgt_mean, [6.2, 5.1, 4.4, 3.9, 3.4, 2.9], 12, 302)
    diss_qc = compare_dissolution_profiles(qc_times_min, ref_u, tgt_u, run_bootstrap_always=True, n_resamples=5000, seed=301)
    kinetics = fit_dissolution_kinetics(qc_times_min, tgt_u.mean(axis=0))

    # USP <711> final-point QC check at 12 h (Q = 80%)
    usp_units = [89.5, 91.2, 87.8, 90.4, 88.9, 92.1]
    usp711 = evaluate_usp711_ir(usp_units, q_value_pct=80.0)

    # PBBM Virtual BE Safe Space sweeping ER matrix release rate cap (k_rel_cap in 1/h) around Target-ER (0.29 /h)
    pbbm_er_ref = PBBMParameters(
        drug_name="Duramat-100 ER",
        dose_mg=100.0,
        solubility_gastric_fasted_mg_ml=0.18,
        solubility_gastric_ppi_mg_ml=0.18,
        solubility_fassif_cryst_mg_ml=0.16,
        supersaturation_ratio=1.0,
        precipitation_rate_per_h=0.0,
        particle_d90_um=40.0,
        release_rate_cap_per_h=0.29,
        peff_cm_s=3.8e-4,
        fg_gut_availability=0.95,
        fu_plasma=0.12,
        cl_int_hepatic_l_h=75.0,
        vc_l=34.0,
        vp_l=45.0,
        q12_l_h=14.0,
    )
    k_rel_grid = [0.14, 0.18, 0.22, 0.26, 0.29, 0.33, 0.38, 0.45, 0.55]
    vbe_er = run_virtual_bioequivalence_sweep(
        ref_params=pbbm_er_ref,
        sweep_axis="release_rate_cap_per_h",
        sweep_values=k_rel_grid,
        physiology=PHYSIOLOGY_PRESETS["fasted"],
        n_virtual_subjects=n_virtual_subjects,
        n_crossover_trial_size=36,
        seed=3026,
        device=device,
    )

    ich_m9 = evaluate_ich_m9_biowaiver(
        bcs_class=cls.bcs_class,
        dosage_form="ER",
        narrow_therapeutic_index=False,
        dissolved_15min_by_ph={"pH 1.2": 8.0, "pH 4.5": 8.0, "pH 6.8": 8.0},
        dissolved_30min_by_ph={"pH 1.2": 15.0, "pH 4.5": 15.0, "pH 6.8": 15.0},
    )
    reg = route_regulatory_pathway(
        submission_type="HYBRID_505b2",
        bcs_class=cls.bcs_class,
        ich_m9_eligible=False,
        ivivc_validated=bool(ivivc_res["fda_1997_validation"]["biowaiver_eligible"]),
        pbbm_safe_space_established=vbe_er["n_passing_variants"] >= 3,
    )
    cmc_md = assemble_module3_cmc_summary(
        scenario_id="duramat_100_505b2",
        classification=cls.to_dict(),
        dissolution_qc=diss_qc.to_dict(),
        usp711=usp711.to_dict(),
        ivivc_summary=ivivc_res,
        pbbm_vbe=vbe_er,
        ich_m9=ich_m9,
        regulatory=reg,
    )

    return {
        "scenario_id": "duramat_100_505b2",
        "title": "Duramat-100 ER (BCS II / DCS IIa ER Hybrid -> FDA NDA 505(b)(2) + Level A IVIVC)",
        "classification": cls.to_dict(),
        "dissolution_qc": diss_qc.to_dict(),
        "dissolution_kinetics": kinetics,
        "usp711": usp711.to_dict(),
        "ivivc_recommendation": ivivc_rec.to_dict(),
        "ivivc_results": ivivc_res,
        "vbe_safe_space": vbe_er,
        "ich_m9": ich_m9,
        "regulatory": reg,
        "cmc_markdown": cmc_md,
    }


def export_pipeline_outputs(
    results: Dict[str, Dict[str, object]],
    out_dir: Path,
) -> Dict[str, str]:
    """Write structured JSON, CSV datasets (for figure-pipeline binding), and Module 3 CMC summaries."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmc_dir = out_dir / "cmc_dossiers"
    cmc_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}

    # 1. Master summary JSON (without embedded markdown bloat)
    compact = {}
    for key, val in results.items():
        copy_val = {k: v for k, v in val.items() if k != "cmc_markdown"}
        compact[key] = copy_val
        md_path = cmc_dir / f"{key}_module3_cmc.md"
        md_path.write_text(str(val["cmc_markdown"]), encoding="utf-8", newline="\n")
        written[f"cmc_{key}"] = str(md_path)

    master_json = out_dir / "pipeline_results.json"
    master_json.write_text(json.dumps(compact, indent=2), encoding="utf-8")
    written["pipeline_results_json"] = str(master_json)

    # 2. CSV 1: BCS / DCS classification landscape (plus two literature-anchored reference points for full 4-quadrant visual context)
    dcs_csv = out_dir / "dcs_classification.csv"
    with dcs_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["drug_name", "scenario_id", "bcs_class", "dcs_class", "dose_mg", "solubility_fassif_mg_ml", "d_over_s_ml", "peff_1e4_cm_s", "slad_mg"])
        for key, val in results.items():
            c = val["classification"]
            # Pull Peff from An = 2 * Peff * 11952 / 1.75
            peff_e4 = (float(c["absorption_number_an"]) * 1.75 / (2.0 * 11952.0)) * 1e4
            w.writerow([
                c["drug_name"],
                key,
                c["bcs_class"],
                c["dcs_class"],
                round(float(c["dcs_dose_to_solubility_ml"]) * float(c["slad_mg"]) / max(500.0 * max(1.0, float(c["absorption_number_an"])), 1e-6), 1),
                round(float(c["slad_mg"]) / max(500.0 * max(1.0, float(c["absorption_number_an"])), 1e-6), 5),
                c["dcs_dose_to_solubility_ml"],
                round(peff_e4, 2),
                c["slad_mg"],
            ])
        # Add two transparent synthetic DCS III & DCS IV reference probes so all 5 DCS regions are illustrated cleanly
        for extra_cand in (
            DrugCandidate("Permea-25 (DCS III Probe)", 25.0, 2.5, 2.4, 2.2, 2.2, 2.3, 0.45e-4, 52.0, 50.0),
            DrugCandidate("DualLim-150 (DCS IV Probe)", 150.0, 0.03, 0.03, 0.03, 0.05, 0.09, 0.40e-4, 35.0, 50.0),
        ):
            ec = classify_drug(extra_cand)
            w.writerow([
                ec.drug_name,
                "reference_probe",
                ec.bcs_class,
                ec.dcs_class,
                extra_cand.dose_mg,
                extra_cand.solubility_fassif_mg_ml,
                ec.dcs_dose_to_solubility_ml,
                round(extra_cand.peff_cm_s * 1e4, 2),
                ec.slad_mg,
            ])
    written["dcs_csv"] = str(dcs_csv)

    # 3. CSV 2: Solubra-200 Dissolution Ref vs Test profiles (with mean, SD, and exact lo/hi errorbar bounds) for Figure 2b
    sol_d = results["solubra_200_nce"]["dissolution_qc"]
    diss_csv = out_dir / "dissolution_comparison_solubra.csv"
    with diss_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["time_min", "ref_mean_pct", "ref_sd_pct", "ref_lo_pct", "ref_hi_pct", "ref_rsd_pct", "test_mean_pct", "test_sd_pct", "test_lo_pct", "test_hi_pct", "test_rsd_pct"])
        for t, rm, rr, tm, tr in zip(
            sol_d["times_used"],
            sol_d["ref_means_used"],
            sol_d["ref_rsd_pct"],
            sol_d["test_means_used"],
            sol_d["test_rsd_pct"],
        ):
            rsd_abs = round(rm * rr / 100.0, 2)
            tsd_abs = round(tm * tr / 100.0, 2)
            w.writerow([t, rm, rsd_abs, round(rm - rsd_abs, 2), round(rm + rsd_abs, 2), rr, tm, tsd_abs, round(tm - tsd_abs, 2), round(tm + tsd_abs, 2), tr])
    written["dissolution_csv"] = str(diss_csv)

    # 4. CSV 3: Duramat-100 ER Level A IVIVC deconvolved vs dissolved + %PE audit for Figure 3a
    iv_res = results["duramat_100_505b2"]["ivivc_results"]
    iv_csv = out_dir / "ivivc_level_a_duramat.csv"
    with iv_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["formulation", "role", "time_h", "scaled_dissolved_pct", "deconvolved_fa_pct", "obs_conc_ng_ml", "pred_conc_ng_ml", "pe_cmax_pct", "pe_auc_pct"])
        for rec in iv_res["formulations"]:
            for t, fd, fa, co, cp in zip(
                rec["pk_times_h"],
                rec["scaled_dissolved_pct"],
                rec["deconvolved_fa_pct"],
                rec["obs_conc_ng_ml"],
                rec["pred_conc_ng_ml"],
            ):
                w.writerow([rec["name"], rec["role"], t, fd, fa, co, cp, rec["pe_cmax_pct"], rec["pe_auc_pct"]])
    written["ivivc_csv"] = str(iv_csv)

    # 5. CSV 4: Solubra-200 PBBM plasma profiles (Fasted ASD, Fed ASD, PPI ASD, Fasted Crystalline) for Figure 3b
    pbbm_csv = out_dir / "pbbm_profiles_solubra.csv"
    p_map = results["solubra_200_nce"]["pbbm_profiles"]
    with pbbm_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["time_h", "fasted_asd_ng_ml", "fed_asd_ng_ml", "ppi_asd_ng_ml", "fasted_cryst_ng_ml"])
        t_arr = p_map["fasted_asd"]["times_h"]
        for i in range(len(t_arr)):
            w.writerow([
                t_arr[i],
                p_map["fasted_asd"]["conc_ng_ml"][i],
                p_map["fed_asd"]["conc_ng_ml"][i],
                p_map["ppi_asd"]["conc_ng_ml"][i],
                p_map["fasted_crystalline"]["conc_ng_ml"][i],
            ])
    written["pbbm_csv"] = str(pbbm_csv)

    # 6. CSV 5: Solubra-200 VBE Dissolution Safe Space sweep for Figure 3c
    vbe_csv = out_dir / "vbe_safe_space_solubra.csv"
    with vbe_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["particle_d90_um", "cmax_gmr_pct", "cmax_ci90_lo_pct", "cmax_ci90_hi_pct", "auc_gmr_pct", "auc_ci90_lo_pct", "auc_ci90_hi_pct", "be_pass_overall"])
        for row in results["solubra_200_nce"]["vbe_safe_space"]["sweep_results"]:
            w.writerow([
                row["particle_d90_um"],
                row["cmax_gmr_pct"],
                row["cmax_ci90_lo_pct"],
                row["cmax_ci90_hi_pct"],
                row["auc_gmr_pct"],
                row["auc_ci90_lo_pct"],
                row["auc_ci90_hi_pct"],
                int(bool(row["be_pass_overall"])),
            ])
    written["vbe_csv"] = str(vbe_csv)

    # 7. CSV 6 & 7: Solubra-200 Biopharmaceutics Parameter Sensitivity Analysis (Local Tornado + Global LHS PRCC) for Figure 4
    psa = results["solubra_200_nce"].get("psa_risk_assessment")
    if psa:
        tornado_csv = out_dir / "psa_tornado_solubra.csv"
        with tornado_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow([
                "parameter", "short_label", "domain", "units",
                "low_value", "base_value", "high_value",
                "cmax_at_low_pct_change", "cmax_at_high_pct_change",
                "auc_at_low_pct_change", "auc_at_high_pct_change",
                "cmax_total_span_pct", "auc_total_span_pct",
                "elasticity_cmax", "elasticity_auc",
                "breaches_be_80_125", "risk_tier",
            ])
            for row in psa["local_oat"]["tornado_results"]:
                w.writerow([
                    row["parameter"], row["short_label"], row["domain"], row["units"],
                    row["low_value"], row["base_value"], row["high_value"],
                    row["cmax_at_low_pct_change"], row["cmax_at_high_pct_change"],
                    row["auc_at_low_pct_change"], row["auc_at_high_pct_change"],
                    row["cmax_total_span_pct"], row["auc_total_span_pct"],
                    row["elasticity_cmax"], row["elasticity_auc"],
                    int(bool(row["breaches_be_80_125"])), row["risk_tier"],
                ])
        written["psa_tornado_csv"] = str(tornado_csv)

        global_csv = out_dir / "psa_global_spearman_solubra.csv"
        with global_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow([
                "parameter", "short_label", "domain",
                "spearman_cmax", "spearman_auc",
                "prcc_cmax", "prcc_auc", "abs_prcc_cmax",
            ])
            for row in psa["global_lhs"]["global_sensitivity"]:
                w.writerow([
                    row["parameter"], row["short_label"], row["domain"],
                    row["spearman_cmax"], row["spearman_auc"],
                    row["prcc_cmax"], row["prcc_auc"], row["abs_prcc_cmax"],
                ])
        written["psa_global_csv"] = str(global_csv)

    return written
