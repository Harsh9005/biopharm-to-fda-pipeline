"""Stage 1 & Stage 2: BCS (ICH M9) and DCS (Butler-Dressman) classification engine.

Implements quantitative solubility-permeability classification and automated routing
for enabling oral formulations, biopredictive dissolution apparatuses, and CMC risk flags.

References (verified via literature-enricher):
- Amidon et al. (1995), Pharm. Res. 12:413-420 (BCS theoretical basis).
- Butler & Dressman (2010), J. Pharm. Sci. 99:4940-4954 (DCS, IIa vs IIb, SLAD).
- Rosenberger et al. (2018), J. Pharm. Sci. 107:2020-2032 (refined DCS).
- ICH M9 (2019), BCS-Based Biowaivers (250 mL pH 1.2-6.8 at 37 C, fa >= 85%).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional


# Standard physiological constants (Amidon 1995; Butler & Dressman 2010; ICH M9)
BCS_VOLUME_ML: float = 250.0
DCS_INTESTINAL_VOLUME_ML: float = 500.0
INTESTINAL_RADIUS_CM: float = 1.75
SMALL_INTESTINAL_TRANSIT_S: float = 3.32 * 3600.0  # 3.32 h = 11,952 s
DEFAULT_DIFFUSIVITY_CM2_S: float = 5.0e-6
DEFAULT_DENSITY_MG_CM3: float = 1200.0  # 1.2 g/cm^3
BCS_PEFF_THRESHOLD_CM_S: float = 2.0e-4  # ~85% human fa cutoff
DCS_PEFF_THRESHOLD_CM_S: float = 1.0e-4  # Butler & Dressman (2010) permeability boundary


@dataclass(frozen=True)
class DrugCandidate:
    """Physicochemical and biopharmaceutical profile of an oral small molecule."""

    name: str
    dose_mg: float
    solubility_ph12_mg_ml: float
    solubility_ph45_mg_ml: float
    solubility_ph68_mg_ml: float
    solubility_fassif_mg_ml: float
    solubility_fessif_mg_ml: float
    peff_cm_s: float  # human jejunal Peff (cm/s)
    fa_human_pct: Optional[float] = None  # optional direct human fraction absorbed (%)
    particle_d90_um: float = 50.0
    ionization_type: str = "neutral"  # "neutral", "weak_acid", "weak_base", "zwitterion"
    pka: Optional[float] = None
    logp: float = 2.5
    mw_g_mol: float = 400.0
    narrow_therapeutic_index: bool = False
    dosage_form: str = "IR"  # "IR" or "ER"


@dataclass(frozen=True)
class ClassificationResult:
    """Combined BCS, DCS, enabling formulation, and dissolution routing output."""

    drug_name: str
    bcs_class: str
    dcs_class: str
    min_aqueous_solubility_mg_ml: float
    bcs_dose_number: float
    dcs_dose_to_solubility_ml: float
    absorption_number_an: float
    dissolution_number_dn: float
    slad_mg: float
    high_solubility_bcs: bool
    high_permeability_bcs: bool
    ich_m9_biowaiver_candidate: bool
    limiting_mechanism: str
    recommended_formulations: List[str]
    recommended_dissolution_tools: List[str]
    biopharmaceutics_risks: List[str]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def classify_drug(candidate: DrugCandidate) -> ClassificationResult:
    """Classify an oral candidate under both BCS (ICH M9) and DCS (Butler-Dressman).

    Args:
        candidate: Physicochemical and dose inputs for the drug candidate.

    Returns:
        ClassificationResult with dimensionless numbers (Do, D/S, An, Dn, SLAD),
        BCS/DCS classes, formulation routing, dissolution strategy, and risk flags.
    """
    if candidate.dose_mg <= 0:
        raise ValueError("dose_mg must be positive.")
    if candidate.particle_d90_um <= 0:
        raise ValueError("particle_d90_um must be positive.")

    aqueous_sols = [
        candidate.solubility_ph12_mg_ml,
        candidate.solubility_ph45_mg_ml,
        candidate.solubility_ph68_mg_ml,
    ]
    if any(s <= 0 for s in aqueous_sols) or candidate.solubility_fassif_mg_ml <= 0:
        raise ValueError("All solubilities must be strictly positive (mg/mL).")

    # --- BCS (ICH M9 / Amidon 1995) ---
    s_min_aq = min(aqueous_sols)
    do_bcs = candidate.dose_mg / (BCS_VOLUME_ML * s_min_aq)
    high_sol_bcs = do_bcs <= 1.0

    if candidate.fa_human_pct is not None:
        high_perm_bcs = candidate.fa_human_pct >= 85.0
    else:
        high_perm_bcs = candidate.peff_cm_s >= BCS_PEFF_THRESHOLD_CM_S

    if high_sol_bcs and high_perm_bcs:
        bcs_class = "BCS I"
    elif (not high_sol_bcs) and high_perm_bcs:
        bcs_class = "BCS II"
    elif high_sol_bcs and (not high_perm_bcs):
        bcs_class = "BCS III"
    else:
        bcs_class = "BCS IV"

    # --- DCS (Butler & Dressman 2010) ---
    d_over_s_ml = candidate.dose_mg / candidate.solubility_fassif_mg_ml
    an = (2.0 * candidate.peff_cm_s * SMALL_INTESTINAL_TRANSIT_S) / INTESTINAL_RADIUS_CM

    # Convert D90 (um) to characteristic radius r0 (cm)
    r0_cm = (candidate.particle_d90_um * 0.5) * 1.0e-4
    dn = (
        3.0
        * DEFAULT_DIFFUSIVITY_CM2_S
        * candidate.solubility_fassif_mg_ml
        * SMALL_INTESTINAL_TRANSIT_S
    ) / (DEFAULT_DENSITY_MG_CM3 * (r0_cm**2))

    # Butler-Dressman SLAD: S_FaSSIF * 500 mL * Mp (where Mp = max(1.0, An) for high perm)
    high_perm_dcs = candidate.peff_cm_s >= DCS_PEFF_THRESHOLD_CM_S
    mp = max(1.0, an) if high_perm_dcs else 1.0
    slad_mg = candidate.solubility_fassif_mg_ml * DCS_INTESTINAL_VOLUME_ML * mp

    if d_over_s_ml <= DCS_INTESTINAL_VOLUME_ML and high_perm_dcs:
        dcs_class = "DCS I"
        limiting = "Gastric emptying controlled; neither solubility nor permeability limits absorption."
    elif d_over_s_ml > DCS_INTESTINAL_VOLUME_ML and high_perm_dcs:
        if candidate.dose_mg <= slad_mg:
            dcs_class = "DCS IIa"
            limiting = (
                "Dissolution-rate limited: particle size reduction increases surface area "
                "and resolves incomplete dissolution within intestinal transit."
            )
        else:
            dcs_class = "DCS IIb"
            limiting = (
                "Solubility limited: dose exceeds SLAD; particle size reduction alone is "
                "insufficient and solubilizing/supersaturating technology is required."
            )
    elif d_over_s_ml <= DCS_INTESTINAL_VOLUME_ML and (not high_perm_dcs):
        dcs_class = "DCS III"
        limiting = "Permeability limited: rapid complete dissolution is required; excipient effects on transit/permeability are critical."
    else:
        dcs_class = "DCS IV"
        limiting = "Dual solubility and permeability limited: requires combined solubilization and permeation/absorption risk management."

    # --- Enabling formulation routing (Stage 2) ---
    formulation_map: Dict[str, List[str]] = {
        "DCS I": [
            "Standard immediate-release (IR) direct compression or wet-granulated tablet",
            "Modified-release (ER) matrix/osmotic tablet if PK half-life or Cmax blunting is required",
        ],
        "DCS IIa": [
            "Particle size reduction (jet milling, micronization, wet bead-milled nanosuspension)",
            "Conventional IR or ER matrix with strict API PSD (D90) control strategy",
            "Surfactant-assisted wetting granulation if hydrophobic agglomeration occurs",
        ],
        "DCS IIb": [
            "Amorphous solid dispersion (ASD) via spray drying (SDD) or hot-melt extrusion (HME) with precipitation inhibitor (HPMCAS, PVPVA)",
            "Lipid-based formulation (SEDDS / SMEDDS) for high-LogP lipophilic APIs",
            "Pharmaceutical salt, cocrystal, or cyclodextrin complex if stable solid state exists",
        ],
        "DCS III": [
            "Rapidly dissolving standard IR tablet with Q1/Q2 excipient discipline",
            "Avoid osmotic/transit-altering excipients (sorbitol, mannitol, high SLS) that reduce absorption window",
        ],
        "DCS IV": [
            "ASD or lipid-based solubilization paired with PBBM-guided regional absorption optimization",
            "Evaluate prodrug or non-oral route if clinical exposure remains sub-therapeutic",
        ],
    }

    # --- Biopredictive dissolution routing (Stage 3) ---
    dissolution_map: Dict[str, List[str]] = {
        "DCS I": [
            "USP Apparatus 1 (basket) or Apparatus 2 (paddle) in compendial buffers (pH 1.2, 4.5, 6.8; 500-900 mL)",
            "Standard QC single-point specification (Q = 80% at 30 min; ICH M9 rapidly dissolving verification at 15/30 min)",
        ],
        "DCS IIa": [
            "USP Apparatus 2 with biorelevant FaSSIF/FeSSIF media and paddle speed discrimination check (50 vs 75 rpm)",
            "USP Apparatus 4 (flow-through cell) for open-loop sink conditions and PSD sensitivity testing",
            "In-line fiber-optic UV or automated HPLC sampling coupled to PBBM particle-size sensitivity",
        ],
        "DCS IIb": [
            "Two-stage gastric-to-intestinal transfer assay (SGF pH 1.6 -> FaSSIF pH 6.5) to capture supersaturation and precipitation",
            "Small-volume dissolution-permeation (D/P) or biphasic dissolution assay to add an absorptive sink",
            "Discriminatory QC method with carefully justified surfactant level paired with PBBM Safe Space",
        ],
        "DCS III": [
            "USP Apparatus 2 across pH 1.2, 4.5, and 6.8 to confirm >=85% release in <=15 min (very rapidly dissolving)",
            "Excipient-sensitive disintegration and compendial QC control",
        ],
        "DCS IV": [
            "Biorelevant D/P flux assay + USP Apparatus 4 coupled with regional intestinal PBBM",
            "Two-stage transfer + precipitation kinetics characterization",
        ],
    }

    # --- Biopharmaceutics risk assessment flags ---
    risks: List[str] = []
    if candidate.ionization_type == "weak_base" and candidate.solubility_ph12_mg_ml > 5.0 * candidate.solubility_ph68_mg_ml:
        risks.append(
            "Weak-base pH precipitation & PPI/ARA interaction risk: gastric-to-intestinal solubility drop >5-fold."
        )
    if candidate.solubility_fessif_mg_ml > 2.5 * candidate.solubility_fassif_mg_ml:
        risks.append(
            f"Positive food-effect risk: FeSSIF/FaSSIF solubility ratio = "
            f"{candidate.solubility_fessif_mg_ml / candidate.solubility_fassif_mg_ml:.1f}x."
        )
    elif candidate.solubility_fessif_mg_ml < 0.7 * candidate.solubility_fassif_mg_ml:
        risks.append("Negative food-effect risk: reduced solubility or micellar entrapment in FeSSIF.")

    if dcs_class == "DCS IIb":
        risks.append("ASD physical stability risk: monitor amorphous-to-crystalline conversion on accelerated ICH Q1A stability.")
    if dcs_class == "DCS IIa":
        risks.append("API PSD criticality: establish clinically relevant D90 specification via PBBM Virtual BE.")
    if candidate.narrow_therapeutic_index:
        risks.append("Narrow Therapeutic Index (NTI) drug: excluded from ICH M9 BCS biowaiver; stricter BE bounds apply.")
    if candidate.dosage_form.upper() == "ER":
        risks.append("Modified-release risk: evaluate alcohol-induced dose dumping (5-40% EtOH) and multipoint USP <711> limits.")

    # ICH M9 eligibility preliminary flag (IR, non-NTI, BCS I or III)
    ich_m9_candidate = (
        candidate.dosage_form.upper() == "IR"
        and (not candidate.narrow_therapeutic_index)
        and bcs_class in {"BCS I", "BCS III"}
    )

    return ClassificationResult(
        drug_name=candidate.name,
        bcs_class=bcs_class,
        dcs_class=dcs_class,
        min_aqueous_solubility_mg_ml=round(s_min_aq, 6),
        bcs_dose_number=round(do_bcs, 4),
        dcs_dose_to_solubility_ml=round(d_over_s_ml, 2),
        absorption_number_an=round(an, 4),
        dissolution_number_dn=round(dn, 4),
        slad_mg=round(slad_mg, 2),
        high_solubility_bcs=high_sol_bcs,
        high_permeability_bcs=high_perm_bcs,
        ich_m9_biowaiver_candidate=ich_m9_candidate,
        limiting_mechanism=limiting,
        recommended_formulations=formulation_map[dcs_class],
        recommended_dissolution_tools=dissolution_map[dcs_class],
        biopharmaceutics_risks=risks,
    )
