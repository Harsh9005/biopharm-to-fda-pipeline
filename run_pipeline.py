#!/usr/bin/env python3
"""Run the complete end-to-end biopharmaceutics-to-FDA pipeline across all three benchmark scenarios.

Usage:
    python3 run_pipeline.py [--n-subjects 1000] [--device auto|cuda|cpu] [--out-dir outputs]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

# Allow running directly without editable pip install
REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from biopharm_to_fda.scenarios import (
    export_pipeline_outputs,
    run_clearol_50_anda,
    run_duramat_100_505b2,
    run_solubra_200_nce,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Execute all three end-to-end oral biopharmaceutics-to-FDA benchmark scenarios."
    )
    parser.add_argument(
        "--n-subjects",
        type=int,
        default=1000,
        help="Number of virtual subjects per PBBM Virtual Bioequivalence (VBE) sweep (default: 1000).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Compute backend for Monte Carlo VBE ('auto' prefers CUDA RTX GPU when available).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "outputs",
        help="Directory for generated CSV, JSON, and Module 3 CMC artifacts.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"Running biopharm-to-fda-pipeline (n_subjects={args.n_subjects}, device={args.device})...")

    res_solubra = run_solubra_200_nce(n_virtual_subjects=args.n_subjects, device=args.device)
    res_clearol = run_clearol_50_anda()
    res_duramat = run_duramat_100_505b2(n_virtual_subjects=args.n_subjects, device=args.device)

    all_results = {
        "solubra_200_nce": res_solubra,
        "clearol_50_anda": res_clearol,
        "duramat_100_505b2": res_duramat,
    }
    written = export_pipeline_outputs(all_results, args.out_dir)
    elapsed = time.perf_counter() - t0

    print("\n=== END-TO-END PIPELINE SUMMARY ===")
    for sid, res in all_results.items():
        c = res["classification"]
        d = res["dissolution_qc"]
        u = res["usp711"]
        reg = res["regulatory"]
        print(f"\n[{sid}] {res['title']}")
        print(f"  BCS/DCS       : {c['bcs_class']} / {c['dcs_class']} (Do={c['bcs_dose_number']}, D/S={c['dcs_dose_to_solubility_ml']} mL, SLAD={c['slad_mg']} mg)")
        print(f"  USP <711>     : {u['stage_reached']} (pass={u['passed']}, mean={u['mean_pct']}%, min={u['min_unit_pct']}%)")
        print(f"  Dissolution   : f1={d['f1']}, f2={d['f2']}, std_valid={d['standard_f2_valid']}, boot_bca90={d['bootstrap_f2_ci90_bca']}, verdict={d['similarity_verdict']}")
        if "ivivc_results" in res:
            iv = res["ivivc_results"]["fda_1997_validation"]
            print(f"  Level A IVIVC : R2={res['ivivc_results']['model_parameters']['r_squared']}, int_PE=({iv['internal_mean_pe_cmax_pct']}%, {iv['internal_mean_pe_auc_pct']}%), ext_PE=({iv['external_mean_pe_cmax_pct']}%, {iv['external_mean_pe_auc_pct']}%), pass={iv['biowaiver_eligible']}")
        if "vbe_safe_space" in res:
            v = res["vbe_safe_space"]
            print(f"  VBE SafeSpace : {v['sweep_axis']} in [{v['safe_space_min']}, {v['safe_space_max']}] ({v['n_passing_variants']}/{v['n_total_variants']} pass, backend={v['compute_backend']})")
        if "psa_risk_assessment" in res:
            psa = res["psa_risk_assessment"]
            top = psa["local_oat"]["tornado_results"][0]
            gl = psa["global_lhs"]
            print(f"  PSA Risk      : top_driver={top['short_label']} (Cmax span={top['cmax_total_span_pct']}%, HIGH={len(psa['high_risk_attributes'])}, LHS={gl['n_lhs_samples']}, joint_BE={gl['joint_within_80_125_pct']}%)")
        if "pbbm_profiles" in res:
            mb = res["pbbm_profiles"]["fasted_asd"]
            print(f"  ODE Audit     : max_mass_err={mb['mass_balance_max_abs_err_mg']} mg, AUC_trapz={mb['auc_0_t_ng_h_ml']} vs AUC_ode={mb['auc_0_t_ode_ng_h_ml']} ng*h/mL")
        print(f"  ICH M9 Waiver : {res['ich_m9']['ich_m9_biowaiver_eligible']}")
        print(f"  Pathway       : {reg['fda_pathway']}")

    print(f"\nExported {len(written)} artifact(s) to {args.out_dir} in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
