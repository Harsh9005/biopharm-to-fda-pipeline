# End-to-End Biopharmaceutics to FDA/EMA Approval Flowchart

This page maps the full journey of an oral small-molecule drug from early solubility and permeability screening through commercial approval and post-approval lifecycle management. Every node carries one execution tag.

- **`[AUTO]`** runs directly in Python (`src/biopharm_to_fda/`) using reproducible deterministic algorithms.
- **`[WET-LAB]`** runs as benchtop analytical, formulation, or dissolution testing in the laboratory and feeds structured inputs into `[AUTO]` scripts.
- **`[REG/HUMAN]`** covers clinical studies, regulatory agency review (FDA and EMA), and GMP Quality Assurance sign-off.

## Complete 8-Stage Decision & Integration Map

```mermaid
flowchart TD
    S0(["START: New Oral Drug Candidate or Product Change<br/>API dose, pH solubility, FaSSIF/FeSSIF, Peff, PSD, pKa"]) --> S1

    subgraph ST1["Stage 1: Preformulation & Classification"]
        S1["[AUTO] BCS (ICH M9) & DCS (Butler-Dressman)<br/>Compute Do, D/S, An, Dn, SLAD<br/>Module: bcs_dcs.py"]
        S1 --> D1{"DCS / BCS Class?"}
        D1 -->|"DCS I / BCS I<br/>High Sol, High Perm"| F1["Standard IR Tablet<br/>(or ER Matrix if PK requires)"]
        D1 -->|"DCS IIa (Dose <= SLAD)<br/>Dissolution-Rate Limited"| F2["Particle Size Control<br/>Micronization / Wet Milling / PSD D90"]
        D1 -->|"DCS IIb (Dose > SLAD)<br/>Solubility Limited"| F3["Enabling Solubilization<br/>ASD (SDD/HME) / SEDDS / Salt / Cocrystal"]
        D1 -->|"DCS III / BCS III<br/>High Sol, Low Perm"| F4["Rapid IR + Q1/Q2 Discipline<br/>Avoid transit-altering excipients"]
        D1 -->|"DCS IV / BCS IV<br/>Low Sol, Low Perm"| F5["Dual Enabling + PBBM Regional<br/>Absorption Optimization"]
    end

    subgraph ST2["Stage 2 & Stage 3: Formulation & In Vitro Dissolution Design"]
        F1 & F2 & F3 & F4 & F5 --> L1["[WET-LAB] Biorelevant & Biopredictive Dissolution<br/>USP 1/2 (compendial), USP 3 (pH gradient), USP 4 (flow-through),<br/>Two-Stage SGF->FaSSIF Transfer, Small-Volume D/P Flux"]
        L1 --> L2["[WET-LAB] Discriminatory QC Method &<br/>6-Pillar Troubleshooting (Media, Apparatus, Coning, Sinker, Assay, Sample)"]
    end

    subgraph ST4["Stage 4: Automated Dissolution QC & Statistics"]
        L2 --> A4A["[AUTO] USP &lt;711&gt; Staged Audit<br/>S1 (n=6) -> S2 (n=12) -> S3 (n=24) -> OOS<br/>Module: dissolution_qc.py"]
        L2 --> A4B["[AUTO] Profile Comparison Engine<br/>All 5 FDA/EMA Guardrails + f1/f2 + Kinetic Fits<br/>Module: dissolution_qc.py"]
        A4B --> D4A{"Both >=85%<br/>in <=15 min?"}
        D4A -->|"Yes"| P4A["Rapid Dissolution Waiver<br/>Profiles Similar (No f2 needed)"]
        D4A -->|"No"| D4B{"All Guardrails Met?<br/>n>=12, >=3 pts, 1 pt >85%,<br/>RSD <=20% / 10%"}
        D4B -->|"Yes"| D4C{"Standard f2 >= 50?"}
        D4B -->|"No (RSD Breached)"| A4C["[AUTO] BCa Bootstrapped f2<br/>5,000 Resamples, 90% BCa CI"]
        A4C --> D4D{"Lower 90% BCa CI >= 50?"}
        D4C -->|"Yes"| P4B["In Vitro Similarity Established"]
        D4D -->|"Yes"| P4B
        D4C -->|"No (f2 < 50)"| ESC["Escalate to Mechanistic<br/>IVIVC / PBBM Safe Space"]
        D4D -->|"No"| ESC
    end

    subgraph ST5["Stage 5 & Stage 6: Clinical Bridging, IVIVC & Mechanistic PBPK/PBBM"]
        P4A & P4B & ESC --> D5{"Nonlinear GI Physics?<br/>(ASD precipitation, PPI pH, Food)"}
        D5 -->|"No & ER with >=2 rates"| A5["[AUTO] Level A IVIVC Engine<br/>Wagner-Nelson Deconvolution + Convolution<br/>FDA 1997 %PE <= 10% Internal & External<br/>Module: ivivc_engine.py"]
        D5 -->|"Yes or IR Safe Space"| A6A["[AUTO] Mechanistic PBBM + 2-Comp PBPK<br/>Noyes-Whitney D90 + Fasted/Fed/PPI + ASD<br/>Module: pbpk_pbbm.py"]
        A5 --> A6B["[AUTO] Monte Carlo Virtual BE (RTX GPU / CPU)<br/>90% TOST CI vs 80-125% BE Limits<br/>Maps Dissolution Safe Space (CRS)"]
        A6A --> A6B
        A6B --> H6["[REG/HUMAN] Clinical PK / Food / PPI / Pivotal BE<br/>(or Biowaiver Justification replacing human BE)"]
    end

    subgraph ST7["Stage 7: Automated Module 3 eCTD CMC Data Package"]
        A4A & H6 --> A7A["[AUTO] ICH M9 Biowaiver & Q1/Q2 +/-5% Audit<br/>Module: cmc_regulatory.py"]
        A7A --> A7B["[AUTO] Module 3 eCTD Dossier Assembly<br/>3.2.P.2 Pharm Dev + 3.2.P.5.2/5.3 Validation +<br/>3.2.P.5.6 CRS Safe-Space Justification"]
    end

    subgraph ST8["Stage 8: FDA / EMA Submission, Approval & Lifecycle"]
        A7B --> D8{"Submission Pathway?"}
        D8 -->|"New Chemical Entity"| R1["[REG/HUMAN] FDA NDA 505(b)(1)<br/>& EMA MAA Art. 8(3) Full Dossier"]
        D8 -->|"Modified / Enabling Hybrid"| R2["[REG/HUMAN] FDA NDA 505(b)(2)<br/>& EMA MAA Art. 10(3) Hybrid"]
        D8 -->|"Generic Product"| R3["[REG/HUMAN] FDA ANDA 505(j)<br/>& EMA MAA Art. 10(1) Generic"]
        R1 & R2 & R3 --> R4["[REG/HUMAN] Health Authority Review,<br/>IR Responses & Commercial Approval"]
        R4 --> R5["[AUTO] + [REG/HUMAN] Post-Approval Lifecycle<br/>SUPAC-IR/MR Levels 1-3 & ICH Q12 PACMP<br/>(Re-enter Stage 4/6 for site or scale changes)"]
    end

    style ST1 fill:#f0f6fc,stroke:#1f4e79,stroke-width:1.5px
    style ST2 fill:#f6f8fa,stroke:#57606a,stroke-width:1.5px
    style ST4 fill:#eefaf3,stroke:#1b6e42,stroke-width:1.5px
    style ST5 fill:#f5f0ff,stroke:#5a32a3,stroke-width:1.5px
    style ST7 fill:#fff8eb,stroke:#9a6700,stroke-width:1.5px
    style ST8 fill:#fdf2f2,stroke:#a40e26,stroke-width:1.5px
```

## Automation Coverage Matrix

| Stage | Core Task | Execution Mode | Repository Module | Regulatory / Scientific Anchor |
|---|---|---|---|---|
| 1 | BCS (`Do`, `fa`/`Peff`) & DCS (`D/S`, `An`, `Dn`, `SLAD`) | `[AUTO]` | `bcs_dcs.py` | Amidon `[35]`, Butler & Dressman `[21]`, Rosenberger `[11]`, Bransford `[30]` |
| 2 | Enabling technology & risk routing (ASD vs. PSD vs. IR) | `[AUTO]` + `[WET-LAB]` | `bcs_dcs.py` | Butler & Dressman `[21]`, Tsume `[17]`, Huzjak `[12]`, Venclexta `[O2]` |
| 3 | Biorelevant, two-stage & D/P dissolution execution | `[WET-LAB]` | Protocol spec in docs | Eriksen & Milsmann `[32]`, Carvajal Barbosa `[27]`, Abend `[34]` |
| 4 | USP `<711>` S1/S2/S3, `f1`/`f2` guardrails, BCa bootstrap, kinetics | `[AUTO]` | `dissolution_qc.py` | Shah `[31]`, Abend `[7]`, Liu `[18]`, Shokhin `[6]`, Duan `[29]` |
| 5 | IVIVC Level router, Wagner–Nelson deconvolution, convolution, `%PE` | `[AUTO]` | `ivivc_engine.py` | Kollipara `[8]`, da Silva `[19]`, Heimbach `[13]` |
| 6 | Multi-compartment GI PBBM + 2-comp PBPK + GPU Monte Carlo VBE | `[AUTO]` | `pbpk_pbbm.py` | Anand & Pepin `[9]`, Kourentas `[10]`, Kollipara `[33]`, Morrow `[4]`, Zhao `[23]` |
| 7 | ICH M9 check, `Q1/Q2 ±5%`, Module 3 eCTD CMC drafting | `[AUTO]` + `[REG/HUMAN]` | `cmc_regulatory.py` | Bransford `[30]`, Tsakalozou `[22]`, Bhattiprolu `[2]` |
| 8 | NDA `505(b)(1)` / `505(b)(2)` / ANDA `505(j)` / EMA MAA / SUPAC / Q12 | `[REG/HUMAN]` + `[AUTO]` | `cmc_regulatory.py` | Bhattiprolu `[2]`, Wu `[3]`, Anand `[9]`, Bransford `[30]`, `[O1]`/`[O2]` |
