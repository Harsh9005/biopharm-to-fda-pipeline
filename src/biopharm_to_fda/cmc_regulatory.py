"""Stages 7 & 8 [AUTO]: ICH M9 Biowaiver Checker, Q1/Q2 Comparator, Regulatory Router, and Module 3 eCTD Assembler.

Connects quantitative outputs from Stages 1-6 directly into structured Module 3 CMC
sections (3.2.P.2, 3.2.P.5.2/5.3, 3.2.P.5.6) and FDA/EMA submission pathway plans.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class Q1Q2Result:
    """Result of Q1 (qualitative) and Q2 (quantitative +/-5%) excipient comparison."""

    q1_pass: bool
    q2_pass: bool
    missing_in_test: List[str]
    extra_in_test: List[str]
    max_relative_diff_pct: float
    per_excipient_diffs: Dict[str, float]
    tolerance_pct: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def compare_q1_q2_excipients(
    ref_formula_pct_ww: Dict[str, float],
    test_formula_pct_ww: Dict[str, float],
    tolerance_rel_pct: float = 5.0,
) -> Q1Q2Result:
    """Audit qualitative (Q1) and quantitative (Q2 within +/-5% relative) excipient sameness."""
    ref_keys = set(ref_formula_pct_ww.keys())
    test_keys = set(test_formula_pct_ww.keys())
    missing = sorted(ref_keys - test_keys)
    extra = sorted(test_keys - ref_keys)
    q1_pass = (len(missing) == 0) and (len(extra) == 0)

    diffs: Dict[str, float] = {}
    max_diff = 0.0
    for k in sorted(ref_keys & test_keys):
        r_val = float(ref_formula_pct_ww[k])
        t_val = float(test_formula_pct_ww[k])
        rel_diff = abs(t_val - r_val) / max(abs(r_val), 1e-9) * 100.0
        diffs[k] = round(rel_diff, 2)
        if rel_diff > max_diff:
            max_diff = rel_diff

    q2_pass = q1_pass and (max_diff <= tolerance_rel_pct)
    return Q1Q2Result(
        q1_pass=q1_pass,
        q2_pass=q2_pass,
        missing_in_test=missing,
        extra_in_test=extra,
        max_relative_diff_pct=round(max_diff, 2),
        per_excipient_diffs=diffs,
        tolerance_pct=tolerance_rel_pct,
    )


def evaluate_ich_m9_biowaiver(
    bcs_class: str,
    dosage_form: str,
    narrow_therapeutic_index: bool,
    dissolved_15min_by_ph: Dict[str, float],
    dissolved_30min_by_ph: Dict[str, float],
    f2_by_ph: Optional[Dict[str, float]] = None,
    q1q2_result: Optional[Q1Q2Result] = None,
) -> Dict[str, object]:
    """Evaluate eligibility for an ICH M9 (2019) BCS-based biowaiver across pH 1.2, 4.5, and 6.8."""
    reasons: List[str] = []
    if dosage_form.upper() != "IR":
        reasons.append("Ineligible: ICH M9 applies only to solid oral immediate-release (IR) dosage forms.")
    if narrow_therapeutic_index:
        reasons.append("Ineligible: Narrow Therapeutic Index (NTI) drugs are excluded from ICH M9 biowaivers.")
    if bcs_class not in {"BCS I", "BCS III"}:
        reasons.append(f"Ineligible: {bcs_class} is outside ICH M9 scope (only BCS I and BCS III qualify).")

    required_phs = ("pH 1.2", "pH 4.5", "pH 6.8")
    very_rapid = all(dissolved_15min_by_ph.get(p, 0.0) >= 85.0 for p in required_phs)
    rapid = all(dissolved_30min_by_ph.get(p, 0.0) >= 85.0 for p in required_phs)
    f2_ok = True if very_rapid else (
        f2_by_ph is not None and all(f2_by_ph.get(p, 0.0) >= 50.0 for p in required_phs)
    )

    eligible = False
    if not reasons:
        if bcs_class == "BCS I":
            if very_rapid:
                eligible = True
                reasons.append("PASS (BCS I): Very rapidly dissolving (>=85% in <=15 min) across pH 1.2, 4.5, 6.8; f2 waived.")
            elif rapid and f2_ok:
                eligible = True
                reasons.append("PASS (BCS I): Rapidly dissolving (>=85% in <=30 min) with f2 >= 50 across pH 1.2, 4.5, 6.8.")
            else:
                reasons.append("FAIL (BCS I): Does not meet rapid dissolution (>=85% <=30 min) and f2 >= 50 across all three pH media.")
        elif bcs_class == "BCS III":
            q1q2_ok = q1q2_result is not None and q1q2_result.q1_pass and q1q2_result.q2_pass
            if very_rapid and q1q2_ok:
                eligible = True
                reasons.append("PASS (BCS III): Very rapidly dissolving (>=85% in <=15 min) across pH 1.2, 4.5, 6.8 with strict Q1/Q2 excipient sameness.")
            else:
                if not very_rapid:
                    reasons.append("FAIL (BCS III): Must achieve >=85% dissolved in <=15 min across all three pH media.")
                if not q1q2_ok:
                    reasons.append("FAIL (BCS III): Strict qualitative (Q1) and quantitative (Q2) excipient similarity is mandatory.")

    return {
        "ich_m9_biowaiver_eligible": eligible,
        "bcs_class": bcs_class,
        "very_rapidly_dissolving_all_ph": very_rapid,
        "rapidly_dissolving_all_ph": rapid,
        "f2_similar_all_ph": f2_ok,
        "decision_reasons": reasons,
    }


def route_regulatory_pathway(
    submission_type: str,  # "NCE", "HYBRID_505b2", or "GENERIC_ANDA"
    bcs_class: str,
    ich_m9_eligible: bool,
    ivivc_validated: bool,
    pbbm_safe_space_established: bool,
) -> Dict[str, object]:
    """Map the product onto FDA, EMA, and post-approval lifecycle (SUPAC / ICH Q12) pathways."""
    st = submission_type.upper()
    if st == "NCE":
        fda_path = "FDA NDA 505(b)(1) (Full New Drug Application)"
        ema_path = "EMA MAA (Centralized Procedure, Art. 8(3) Full Dossier)"
        be_bridge = (
            "Pivotal clinical PK + food-effect / PPI bridging supported by PBBM Safe Space for commercial "
            "CRS justification and post-approval scale-up/site transfers."
            if pbbm_safe_space_established
            else "Full clinical Phase I-III + pivotal relative bioavailability bridging between Phase III and commercial tablets."
        )
    elif st == "HYBRID_505B2":
        fda_path = "FDA NDA 505(b)(2) (Hybrid / Modified Dosage Form Application)"
        ema_path = "EMA MAA (Hybrid Application, Art. 10(3))"
        be_bridge = (
            "Clinical PK bridge to Listed Drug + validated Level A IVIVC and PBBM Safe Space enabling "
            "strength biowaivers and SUPAC-MR Level 2/3 dissolution-only changes."
            if ivivc_validated
            else "Clinical relative bioavailability study bridging modified formulation to Listed Drug."
        )
    elif st == "GENERIC_ANDA":
        fda_path = "FDA ANDA 505(j) (Abbreviated New Drug Application)"
        ema_path = "EMA MAA (Generic Application, Art. 10(1), DCP/MRP)"
        be_bridge = (
            "ICH M9 BCS-Based Biowaiver (in vitro dissolution + Q1/Q2 replaces human BE study)."
            if ich_m9_eligible
            else "Pivotal fasting/fed human BE study (90% CI within 80-125%) against Reference Listed Drug (RLD), "
            "or PBBM-supported risk mitigation for non-Q1/Q2 or f2-borderline batches."
        )
    else:
        raise ValueError(f"Unsupported submission_type: {submission_type}")

    lifecycle_tools = [
        "SUPAC-IR / SUPAC-MR Levels 1-3 (components/composition, site change, batch scale, equipment)",
        "ICH Q12 Established Conditions (ECs) & Post-Approval Change Management Protocol (PACMP)",
    ]
    if pbbm_safe_space_established:
        lifecycle_tools.append("PBBM Dissolution Safe Space supporting regulatory biowaivers when f2 < 50")
    if ivivc_validated:
        lifecycle_tools.append("Validated Level A IVIVC supporting SUPAC-MR Level 3 biowaivers")

    return {
        "fda_pathway": fda_path,
        "ema_pathway": ema_path,
        "biopharmaceutics_bridge": be_bridge,
        "ectd_modules_impacted": [
            "Module 2.3 (Quality Overall Summary - 2.3.P)",
            "Module 2.7.1 (Summary of Biopharmaceutic Studies & Associated Analytical Methods)",
            "Module 3.2.P.2 (Pharmaceutical Development & Biopharmaceutics Risk Assessment)",
            "Module 3.2.P.5.2 / 3.2.P.5.3 (Dissolution Analytical Procedure & ICH Q2(R2) Validation)",
            "Module 3.2.P.5.6 (Justification of Clinically Relevant Specifications - CRS)",
            "Module 5.3.1 (Biopharmaceutic Study Reports, IVIVC & PBBM Modeling Reports)",
        ],
        "post_approval_lifecycle": lifecycle_tools,
        "gmp_csv_scope_note": (
            "This automated report is generated by open-source R&D modeling code. Commercial GMP batch "
            "release and eCTD submission require 21 CFR Part 11 / EU Annex 11 validated software (CSV) "
            "and formal Quality Assurance sign-off."
        ),
    }


def assemble_module3_cmc_summary(
    scenario_id: str,
    classification: Dict[str, object],
    dissolution_qc: Dict[str, object],
    usp711: Dict[str, object],
    ivivc_summary: Optional[Dict[str, object]],
    pbbm_vbe: Optional[Dict[str, object]],
    ich_m9: Dict[str, object],
    regulatory: Dict[str, object],
) -> str:
    """Auto-assemble a Module 3 eCTD CMC biopharmaceutics summary directly from computed outputs."""
    drug = classification["drug_name"]
    lines = [
        f"# Module 3 eCTD Biopharmaceutics & CMC Summary: {drug} (`{scenario_id}`)",
        "",
        "> **Scope Note:** Auto-assembled directly from pipeline outputs for R&D and technical review.",
        f"> {regulatory['gmp_csv_scope_note']}",
        "",
        "## 1. Regulatory Pathway & Biopharmaceutics Bridge (Modules 1 & 2.7.1)",
        f"- **FDA Pathway:** {regulatory['fda_pathway']}",
        f"- **EMA Pathway:** {regulatory['ema_pathway']}",
        f"- **Biopharmaceutics Bridge:** {regulatory['biopharmaceutics_bridge']}",
        f"- **ICH M9 BCS Biowaiver Eligible:** `{ich_m9['ich_m9_biowaiver_eligible']}`",
        "",
        "## 2. Section 3.2.P.2 (Pharmaceutical Development and Risk Assessment)",
        f"- **BCS / DCS Classification:** `{classification['bcs_class']}` / `{classification['dcs_class']}`",
        f"- **BCS Dose Number (Do):** `{classification['bcs_dose_number']}` (min aqueous solubility `{classification['min_aqueous_solubility_mg_ml']}` mg/mL)",
        f"- **DCS Metrics:** `D/S = {classification['dcs_dose_to_solubility_ml']} mL`, `An = {classification['absorption_number_an']}`, `Dn = {classification['dissolution_number_dn']}`, `SLAD = {classification['slad_mg']} mg`",
        f"- **Rate-Limiting Mechanism:** {classification['limiting_mechanism']}",
        f"- **Enabling Formulation Strategy:** {'; '.join(classification['recommended_formulations'][:2])}",
        f"- **Key Biopharmaceutics Risks:** {'; '.join(classification['biopharmaceutics_risks']) if classification['biopharmaceutics_risks'] else 'None flagged'}",
        "",
        "## 3. Section 3.2.P.5.2 / 3.2.P.5.3 (Dissolution Control and Profile Comparison)",
        f"- **USP <711> Batch Audit:** Stage `{usp711['stage_reached']}` (`passed={usp711['passed']}`, Q=`{usp711['q_value_pct']}%`, n=`{usp711['n_units_tested']}`, mean=`{usp711['mean_pct']}%`, min=`{usp711['min_unit_pct']}%`)",
        f"- **Moore-Flanner Metrics:** `f1 = {dissolution_qc['f1']}`, `f2 = {dissolution_qc['f2']}` (standard `f2` valid: `{dissolution_qc['standard_f2_valid']}`; rapid waiver: `{dissolution_qc['rapid_dissolution_waiver']}`)",
        f"- **Similarity Verdict:** `{dissolution_qc['similarity_verdict']}`",
    ]

    if dissolution_qc.get("bootstrap_triggered"):
        bca = dissolution_qc.get("bootstrap_f2_ci90_bca")
        lines.append(
            f"- **Bootstrapped f2 ({dissolution_qc['bootstrap_n_resamples']} resamples):** "
            f"mean=`{dissolution_qc['bootstrap_f2_mean']}`, 90% BCa CI=`{bca}`"
        )

    lines.extend(["", "## 4. Section 3.2.P.5.6 (Justification of Clinically Relevant Specifications, CRS)"])
    if ivivc_summary is not None:
        val = ivivc_summary["fda_1997_validation"]
        mp = ivivc_summary["model_parameters"]
        lines.extend(
            [
                f"- **Level A IVIVC Fit:** `R^2 = {mp['r_squared']}`, slope=`{mp['slope']}`, Levy time-scale=`{mp['levy_time_scale']}`",
                f"- **FDA 1997 Internal %PE:** Mean Cmax=`{val['internal_mean_pe_cmax_pct']}%`, Mean AUC=`{val['internal_mean_pe_auc_pct']}%` (PASS: `{val['internal_pass']}`)",
                f"- **FDA 1997 External %PE:** Mean Cmax=`{val['external_mean_pe_cmax_pct']}%`, Mean AUC=`{val['external_mean_pe_auc_pct']}%` (PASS: `{val['external_pass']}`)",
            ]
        )
    if pbbm_vbe is not None:
        lines.extend(
            [
                f"- **PBBM Virtual Bioequivalence Safe Space (`{pbbm_vbe['sweep_axis']}`):** "
                f"`[{pbbm_vbe['safe_space_min']}, {pbbm_vbe['safe_space_max']}]` "
                f"(`{pbbm_vbe['n_passing_variants']}/{pbbm_vbe['n_total_variants']}` tested variants pass 90% CI within 80-125%; "
                f"N=`{pbbm_vbe['n_virtual_subjects']}` virtual subjects on `{pbbm_vbe['compute_backend']}`)",
            ]
        )
    if ivivc_summary is None and pbbm_vbe is None:
        lines.append(
            "- **Specification Justification:** Supported directly by ICH M9 rapid-dissolution verification across pH 1.2, 4.5, and 6.8."
        )

    lines.extend(
        [
            "",
            "## 5. Post-Approval Lifecycle Management (SUPAC / ICH Q12)",
            *[f"- {item}" for item in regulatory["post_approval_lifecycle"]],
            "",
        ]
    )
    return "\n".join(lines)
