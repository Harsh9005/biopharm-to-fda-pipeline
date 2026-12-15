# Biopharmaceutics to FDA Pipeline (`biopharm-to-fda-pipeline`)

[![CI](https://github.com/Harsh9005/biopharm-to-fda-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Harsh9005/biopharm-to-fda-pipeline/actions/workflows/ci.yml)
[![Live Explorer](https://img.shields.io/badge/Live_Explorer-GitHub_Pages-0b5cab)](https://harsh9005.github.io/biopharm-to-fda-pipeline/)

This open-source Python toolset and offline browser explorer map an oral drug from early solubility screening to FDA and EMA market approval. It connects preformulation `BCS` and `DCS` checks, biorelevant dissolution testing, and quality stats. Those automated stats cover `USP <711>`, `f1`/`f2`, and `BCa` bootstrap tests. The code then links lab data to `Level A IVIVC`, GPU `PBPK`/`PBBM` virtual bioequivalence, biopharmaceutics risk sensitivity (`PSA`), and Module 3 eCTD CMC drafts.

Oral drug work involves dozens of handoffs across preformulation, lab chemistry, pharmacometrics, and CMC teams. Those handoffs often live in separate spreadsheets and closed vendor tools. This codebase brings all eight stages into one clear, runnable Python pipeline. All rules and equations rest on 35 verified peer-reviewed studies `[1]`–`[35]` and two live-checked US drug labels `[O1]`, `[O2]`.

Each stage carries one tag that shows how teams run it in practice. **`[AUTO]`** marks steps that run as Python code inside this repository. **`[WET-LAB]`** marks bench tests that feed lab data into the code. **`[REG/HUMAN]`** marks clinical studies, agency review, and GMP Quality Assurance sign-off.

![End-to-end oral biopharmaceutics to FDA and EMA approval architecture](figures/fig1-end-to-end-architecture.png)
*Figure 1. Eight-stage oral biopharmaceutics workflow from early screening to market approval. Each box shows its `AUTO`, `WET-LAB`, or `REG/HUMAN` lane and handoff gates. The right side tracks `NDA 505(b)(1)`, `505(b)(2)`, `ANDA 505(j)`, and `EMA MAA` approval routes. A return arrow links those approvals back to `SUPAC` and `ICH Q12` post-approval checks.*

---

## Explore the eight stages in your browser

Try the [live interactive explorer](https://harsh9005.github.io/biopharm-to-fda-pipeline/) directly in your browser. You can also open [journey-explorer.html](journey-explorer.html) locally with no server or web link needed. This four-tab explorer lets you test every core rule directly.

1. **End-to-End 8-Stage Map.** Click any stage card to inspect inputs, equations, Python files, and regulatory roles.
2. **Live BCS and DCS Classifier.** Move the sliders to plot a drug live on the Butler–Dressman five-region log-log map (`I`, `IIa`, `IIb`, `III`, `IV`) and see `Do`, `D/S`, `An`, and `SLAD` update immediately.
3. **Live `f1`/`f2` and `USP <711>` Simulator.** Test automatic 85% plateau truncation, FDA and EMA `%RSD` checks, and automatic `BCa` bootstrap `f2` fallback.
4. **PBBM Safe Space and Regulatory Explorer.** Inspect the 2,000-subject RTX 3080 CUDA virtual bioequivalence runs and eCTD Module 3 drafts for all three benchmark drugs.

---

## End-to-end flowchart from Step 1 to market

The end-to-end flowchart below traces how data move from early lab triage to market approval. You can view a full-page map with the stage automation table in [docs/end-to-end-flowchart.md](docs/end-to-end-flowchart.md).

```mermaid
flowchart LR
    S1["1. BCS & DCS Triage<br/>[AUTO] bcs_dcs.py<br/>Do, D/S, An, Dn, SLAD"] --> S2["2. Enabling Formulation<br/>[WET-LAB]<br/>IR, PSD (IIa), ASD/SEDDS (IIb)"]
    S2 --> S3["3. Biopredictive Dissolution<br/>[WET-LAB]<br/>USP 1-4, Two-Stage, D/P Flux"]
    S3 --> S4["4. Dissolution QC Stats<br/>[AUTO] dissolution_qc.py<br/>USP &lt;711&gt;, f1/f2, BCa Boot"]
    S4 -->|"Pass or Escalate"| S5["5. Level A IVIVC<br/>[AUTO] ivivc_engine.py<br/>Wagner-Nelson &amp; FDA %PE"]
    S4 -->|"Nonlinear GI / Safe Space"| S6["6. PBPK / PBBM &amp; VBE<br/>[AUTO] pbpk_pbbm.py<br/>7-State GI + 2-Comp + CUDA VBE"]
    S5 --> S6
    S6 --> S7["7. Module 3 eCTD CMC<br/>[AUTO + REG] cmc_regulatory.py<br/>ICH M9, Q1/Q2, 3.2.P.2 / 5.6"]
    S7 --> S8["8. FDA &amp; EMA Approval<br/>[REG/HUMAN]<br/>NDA 505(b)(1)/(2), ANDA, MAA<br/>+ SUPAC / ICH Q12 Lifecycle"]
    S8 -.->|"Post-approval change"| S4
```

---

## What is automated in Python (`src/biopharm_to_fda/`)

Six Python modules inside `src/biopharm_to_fda/` run the math, stats, modeling, risk sensitivity, and CMC drafting steps from the flowchart above.

| Stage | Module | Automated calculations and regulatory checks | Grounded literature |
|---|---|---|---|
| 1 & 2 | [bcs_dcs.py](src/biopharm_to_fda/bcs_dcs.py) | ICH M9 BCS (`Do`, `fa`/`Peff`), Butler–Dressman DCS (`D/S`, `An`, `Dn`, `SLAD`, Class `IIa` vs. `IIb` split), enabling formulation router, apparatus selector, food/PPI/NTI risk flags | `[11]`, `[14]`, `[21]`, `[26]`, `[28]`, `[35]` |
| 4 | [dissolution_qc.py](src/biopharm_to_fda/dissolution_qc.py) | `USP <711>` staged `S1`/`S2`/`S3`/`OOS` evaluator, Moore–Flanner `f1`/`f2` with all five FDA/EMA guardrails, 5,000-resample Bias-Corrected and Accelerated (`BCa`) bootstrapped `f2` (`90% CI`), AICc kinetic fitting (`Weibull`, `First-Order`, `Higuchi`, `Peppas`) | `[6]`, `[7]`, `[18]`, `[29]`, `[31]` |
| 5 | [ivivc_engine.py](src/biopharm_to_fda/ivivc_engine.py) | IVIVC Level decision tree (`Level A`, `Multiple C`, `C`, `Direct PBBM`), Wagner–Nelson deconvolution, Levy time-scaled Level A correlation, numerical 1-compartment convolution, FDA 1997 `%PE` internal (`≤ 10%` mean, `≤ 15%` individual) and external (`≤ 10%`) audit | `[8]`, `[13]`, `[19]`, `[34]` |
| 6 | [pbpk_pbbm.py](src/biopharm_to_fda/pbpk_pbbm.py) | 7-state mechanistic GI PBBM + 2-compartment systemic PBPK with exact 10-state mass-balance audit and ODE `AUC` state, SciPy RK45 reference solver, PyTorch CUDA / NumPy vectorized Monte Carlo Virtual Bioequivalence (`VBE`) mapping `80–125%` Dissolution Safe Space (`CRS`) | `[1]`–`[5]`, `[9]`, `[10]`, `[15]`–`[17]`, `[20]`, `[23]`–`[25]`, `[32]`, `[33]` |
| 6 | [sensitivity.py](src/biopharm_to_fda/sensitivity.py) | Biopharmaceutics Parameter Sensitivity Analysis (`PSA`) with local OAT tornado, central-difference elasticities, 1,000-sample global LHS `PRCC` rank correlation, and automated `HIGH`/`MODERATE`/`LOW` CMA risk tiering | `[1]`, `[4]`, `[9]`, `[20]`, `[24]`, `[33]` |
| 7 & 8 | [cmc_regulatory.py](src/biopharm_to_fda/cmc_regulatory.py) | `ICH M9` BCS biowaiver checker (Class I and III across pH 1.2, 4.5, 6.8), `Q1/Q2 ±5%` excipient comparator, FDA (`NDA 505(b)(1)`, `505(b)(2)`, `ANDA 505(j)`) and EMA `MAA` pathway router, automated Module 3 eCTD (`3.2.P.2`, `3.2.P.5.2/5.3`, `3.2.P.5.6`) dossier writer | `[2]`, `[9]`, `[22]`, `[30]`, `[O1]`, `[O2]` |

### Keeping PBPK, PBBM, and PopPK separate

Inside those six automated Python modules, teams often mix up three different modeling families. This codebase keeps those three modeling tools strictly separate so each answers its own regulatory question.

- **PBPK** models whole-body organs, blood flows, enzymes, and transporters in tools such as Simcyp and PK-Sim to answer drug-drug interaction, organ-impairment, and first-in-human scaling questions `[3]`, `[9]`.
- **PBBM** is a gut-focused form of PBPK that links particle size, solubility, supersaturation, precipitation, and tablet dissolution directly to blood exposure in tools such as GastroPlus, Simcyp, and `pbpk_pbbm.py`, building a Dissolution Safe Space and Clinically Relevant Specifications (`CRS`) that can justify batches when `f2 < 50` `[1]`, `[2]`, `[4]`, `[33]`.
- **PopPK** fits empirical clinical blood data in tools such as Monolix or NONMEM. It measures patient covariate effects during clinical trials and sits outside bottom-up PBPK and PBBM.

---

## Three worked end-to-end benchmark scenarios

To show how all six automated modules work together on real modeling questions, this codebase ships with three open synthetic test drugs. None of these benchmark drugs use proprietary sponsor data. You can run `python3 run_pipeline.py` to build every CSV table, JSON file, and Module 3 eCTD draft in [outputs/](outputs/).

| Scenario | BCS / DCS Class | Dissolution QC & `USP <711>` | Clinical Modeling & Safe Space (`N = 2,000`, RTX 3080) | Regulatory Approval Route |
|---|---|---|---|---|
| **Solubra-200** (Weak-base ASD tablet) | `BCS II` / `DCS IIb` (`Do = 53.3`, `D/S = 5,000 mL`, `SLAD = 92.9 mg`) | `USP <711>` `S2 PASS` (`89.1%`); `10 min` RSD > 20% triggers BCa `f2` `90% CI = [50.86, 76.47]` (`SIMILAR`) | PBBM shows ASD restores fasted AUC above crystalline; VBE maps `D90 ∈ [10, 55] µm` Safe Space (`Cmax` fails at `80 µm`) | **FDA NDA `505(b)(1)`** & **EMA MAA Art. 8(3)** ([CMC dossier](outputs/cmc_dossiers/solubra_200_nce_module3_cmc.md)) |
| **Clearol-50** (Rapidly dissolving IR generic) | `BCS I` / `DCS I` (`Do = 0.042`, `D/S = 10 mL`, `SLAD = 14,342 mg`) | `USP <711>` `S1 PASS` (`93.5%`); `≥ 85%` in `≤ 15 min` triggers rapid waiver; `Q1/Q2` max diff `2.89% ≤ 5%` | **ICH M9 BCS Class I Biowaiver PASS** across pH 1.2, 4.5, and 6.8 (replaces human BE study) | **FDA ANDA `505(j)`** & **EMA Generic** ([CMC dossier](outputs/cmc_dossiers/clearol_50_anda_module3_cmc.md)) |
| **Duramat-100 ER** (Extended-release matrix hybrid) | `BCS II` / `DCS IIa` (`Do = 2.22`, `D/S = 625 mL`, `SLAD = 415.3 mg`) | `USP <711>` `S1 PASS` (`90.0%`); standard `f2 = 55.71`, BCa `90% CI = [51.93, 60.42]` (`SIMILAR`) | **Level A IVIVC PASS** (`R² = 0.9985`, int. `%PE 3.47%/2.08%`, ext. `2.85%/1.30%`); VBE maps `k_rel ∈ [0.26, 0.38] /h` | **FDA NDA `505(b)(2)`** & **EMA Hybrid** ([CMC dossier](outputs/cmc_dossiers/duramat_100_505b2_module3_cmc.md)) |

![Preformulation DCS classification and automated dissolution QC](figures/fig2-bcs-dissolution-qc.png)
*Figure 2. Stage 1 and Stage 4 benchmark plots drawn from `outputs/*.csv` (`figure_qc.py` PASS across F16–F30). Panel (a) plots the Butler–Dressman DCS map splitting rate-limited `Duramat-100` (`IIa`) from solubility-limited `Solubra-200` (`IIb`). Panel (b) compares `Solubra-200` scale-up dissolution where early RSD goes above 20% and starts the BCa `f2` check. Panel (c) tracks `USP <711>` staged testing. `Clearol-50` passes at `S1` (`n = 6`), while `Solubra-200` moves to `S2` (`n = 12`).*

![Level A IVIVC, mechanistic PBBM physiology shifts, and virtual bioequivalence safe space](figures/fig3-ivivc-pbbm-safespace.png)
*Figure 3. Stage 5 and Stage 6 benchmark plots drawn from `outputs/*.csv` (`figure_qc.py` PASS across F16–F30). Panel (a) plots `Duramat-100 ER` Level A Wagner–Nelson IVIVC across three internal batches and one external batch. All prediction errors stay at `%PE ≤ 3.5%` under the FDA `10%` cutoff. Panel (b) compares `Solubra-200` PBBM blood curves for ASD against crystalline drug under fasting, high-fat meal, and PPI states. Panel (c) plots the 2,000-subject CUDA virtual bioequivalence sweep that sets the commercial `D90 ≤ 55 µm` safe limit inside `80–125%` bounds.*

### Biopharmaceutics risk sensitivity and ODE verification

To guide phase-appropriate CMC control strategies, [sensitivity.py](src/biopharm_to_fda/sensitivity.py) runs local one-at-a-time (`OAT`) tornado sweeps and 1,000-sample global Latin Hypercube (`LHS`) rank correlations on `Solubra-200`. Among controllable formulation traits, `Particle D90` and `ASD spring ratio` cross the `80–125%` bioequivalence bounds locally, while `FaSSIF solubility` rises to the third global driver (`PRCC = +0.718` for `Cmax`, `+0.800` for `AUC`) under combined drift. Every ODE run is also checked by [test_pipeline.py](tests/test_pipeline.py) (`12/12` passing in CI) for exact 10-state mass conservation (`max_mass_err = 1.14e-13 mg`), Wilkinson–Shand analytical `Fh` and `AUC_inf` agreement, dose linearity, and cross-solver parity between batched RK4 and SciPy RK45.

![Biopharmaceutics parameter sensitivity analysis tornado and global LHS PRCC](figures/fig4-biopharm-risk-psa.png)
*Figure 4. Stage 6 biopharmaceutics risk assessment bound to `outputs/psa_tornado_solubra.csv` and `outputs/psa_global_spearman_solubra.csv` (`figure_qc.py` PASS across F16–F30). Panel (a) ranks local `Cmax` shifts across seven formulation and physiological inputs against the `80–125%` bioequivalence band (`-20%` to `+25%`). Panel (b) shows 1,000-sample global LHS Partial Rank Correlation Coefficients (`PRCC`) for `Cmax` and `AUC` computed on RTX 3080.*

---

## Quick start and reproducibility

The commands below install the Python packages, run all three benchmark drugs, execute the 12 verification tests, and build all four figures.

```bash
git clone https://github.com/Harsh9005/biopharm-to-fda-pipeline.git
cd biopharm-to-fda-pipeline
pip install -r requirements.txt

# Run all three end-to-end scenarios (automatically uses CUDA GPU if PyTorch CUDA is installed, else CPU)
python3 run_pipeline.py --n-subjects 2000 --device auto

# Run the complete unit, mass-balance, analytical, and PSA verification suite (12 tests)
pytest -v

# Regenerate all four publication figures (PNG, PDF, SVG)
python3 figures/scripts/make_fig1_architecture.py
python3 figures/scripts/make_fig2_bcs_dissolution.py
python3 figures/scripts/make_fig3_ivivc_pbbm.py
python3 figures/scripts/make_fig4_psa_risk.py
```

---

## Repository structure

The folder tree below shows where each script, figure, data table, and citation file sits inside the project.

```text
biopharm-to-fda-pipeline/
├── README.md                          # Overview, Mermaid flowchart, benchmarks, figures
├── index.html                         # GitHub Pages landing redirect to journey-explorer.html
├── journey-explorer.html              # Offline interactive 4-tab browser explorer
├── run_pipeline.py                    # Single-command CLI executing all 3 scenarios
├── src/biopharm_to_fda/
│   ├── bcs_dcs.py                     # Stage 1 & 2: BCS, DCS, SLAD, formulation routing
│   ├── dissolution_qc.py              # Stage 4: USP <711>, f1/f2 guardrails, BCa bootstrap, kinetics
│   ├── ivivc_engine.py                # Stage 5: Level A Wagner-Nelson IVIVC & FDA %PE audit
│   ├── pbpk_pbbm.py                   # Stage 6: 7-state GI PBBM + 2-comp PBPK + mass-balance + CUDA VBE
│   ├── sensitivity.py                 # Stage 6: Biopharmaceutics PSA (local OAT tornado + global LHS PRCC)
│   ├── cmc_regulatory.py              # Stage 7 & 8: ICH M9, Q1/Q2, pathway router, Module 3 draft
│   └── scenarios.py                   # 3 open synthetic benchmark drugs & CSV/JSON exporters
├── tests/test_pipeline.py             # Automated unit, mass-balance, analytical & PSA tests (12/12 passing)
├── .github/workflows/ci.yml           # GitHub Actions CI across Python 3.11 and 3.12
├── docs/
│   ├── 01-end-to-end-guide.md         # Plain-language step-by-step handbook with equations
│   └── end-to-end-flowchart.md        # Full Mermaid architecture and automation matrix
├── figures/                           # Graded 300-DPI PNG, PDF, SVG plates + plotting scripts
├── outputs/                           # Verified CSV datasets, pipeline_results.json, Module 3 MDs
├── references/
│   ├── REFERENCES.md                  # 35 verified peer-reviewed articles + 2 US official labels
│   ├── citations.bib                  # BibTeX library (Crossref-verified metadata)
│   └── citations.json                 # Structured citation audit ledger
├── CITATION.cff                       # Machine-readable software citation metadata
├── LICENSE                            # MIT License
└── requirements.txt                   # Core Python dependencies
```

---

## Regulatory scope and GMP boundary

This open-source codebase supports pharmaceutical R&D, biopharmaceutics modeling, method setup, and teaching. Commercial GMP batch release, QC labs, and agency eCTD filings follow a stricter GMP boundary. Those commercial systems need formal `21 CFR Part 11` and EU Annex 11 software checks (`CSV`), locked audit logs, and Quality Assurance sign-off.

---

## Verified citations and provenance

Every equation, biowaiver rule, and regulatory limit here rests on 35 verified peer-reviewed studies `[1]`–`[35]`. Two live-checked US drug labels `[O1]`, `[O2]` ground the product examples. You can inspect the complete source list in [references/REFERENCES.md](references/REFERENCES.md) and [references/citations.bib](references/citations.bib). Open-access studies downloaded locally via `article-harvester --legal-only` stay inside `.gitignore`-excluded `literature_pdfs/` and remain strictly local.

Read [docs/01-end-to-end-guide.md](docs/01-end-to-end-guide.md) for the full stage-by-stage handbook.
