#!/usr/bin/env python3
"""Figure 1: End-to-End Oral Biopharmaceutics to FDA/EMA Approval Architecture & Automation Map.

Visualizes all eight integrated stages, decision branches (NDA 505(b)(1), 505(b)(2), ANDA 505(j),
EMA MAA, SUPAC/ICH Q12), and execution-mode tags (AUTO, WET-LAB, REG/HUMAN) with zero text overlap.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parents[1]


def _box(ax, x, y, w, h, title, body, fc, ec, tag, tag_fc, tag_tc):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.011,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=1.35, zorder=2,
    )
    ax.add_patch(patch)
    # Full-width title across top of box (never collides with tag!)
    ax.text(
        x + 0.012, y + h - 0.022, title,
        ha="left", va="center", fontsize=8.1, fontweight="bold", color="#0f172a", zorder=4,
    )
    # Body prose cleanly below title
    ax.text(
        x + 0.012, y + h - 0.052, body,
        ha="left", va="top", fontsize=6.7, color="#334155", linespacing=1.30, zorder=4,
    )
    # Tag pill anchored neatly at bottom-right corner inside box
    tw = 0.058 if len(tag) <= 5 else (0.072 if len(tag) <= 8 else 0.088)
    pill = FancyBboxPatch(
        (x + w - tw - 0.008, y + 0.010), tw, 0.025,
        boxstyle="round,pad=0.003,rounding_size=0.008",
        facecolor=tag_fc, edgecolor="none", zorder=3,
    )
    ax.add_patch(pill)
    ax.text(
        x + w - tw / 2 - 0.008, y + 0.0225, tag,
        ha="center", va="center", fontsize=6.2, fontweight="bold", color=tag_tc, zorder=4,
    )


def _arrow(ax, x1, y1, x2, y2, color="#475569", rad=0.0, ls="-"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5,head_width=3.2",
        color=color, linewidth=1.3, linestyle=ls, zorder=1,
    )
    ax.add_patch(arr)


def build_figure() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    fig, ax = plt.subplots(figsize=(11.4, 6.3), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Header band (clean gap before legend pills)
    ax.text(
        0.015, 0.968,
        "End-to-End Oral Biopharmaceutics to FDA / EMA Approval Pipeline",
        fontsize=11.4, fontweight="bold", color="#0f172a", ha="left", va="top",
    )
    ax.text(
        0.015, 0.926,
        "Integrated 8-stage workflow linking preformulation BCS/DCS triage, biorelevant dissolution, automated QC statistics, IVIVC, PBPK/PBBM safe space, and Module 3 CMC",
        fontsize=7.9, color="#475569", ha="left", va="top",
    )

    # Legend pills cleanly anchored at top-right (zero collision with title)
    legend_items = [
        (0.655, 0.105, "AUTO (Python)", "#dcfce7", "#166534"),
        (0.770, 0.088, "WET-LAB", "#e0f2fe", "#075985"),
        (0.868, 0.112, "REG / HUMAN", "#fef3c7", "#92400e"),
    ]
    for lx, lw, lbl, lfc, ltc in legend_items:
        p = FancyBboxPatch(
            (lx, 0.942), lw, 0.030,
            boxstyle="round,pad=0.003,rounding_size=0.01", facecolor=lfc, edgecolor="none",
        )
        ax.add_patch(p)
        ax.text(
            lx + lw / 2, 0.957, lbl,
            ha="center", va="center", fontsize=6.8, fontweight="bold", color=ltc,
        )

    w, h = 0.215, 0.285
    y1 = 0.592
    xs = [0.015, 0.265, 0.515, 0.765]

    _box(
        ax, xs[0], y1, w, h,
        "1. BCS & DCS Triage",
        "Inputs: Dose, pH 1.2–6.8 sol.,\nFaSSIF/FeSSIF, Peff, PSD D90.\nComputes Do, D/S, An, Dn, SLAD.\nSplits DCS IIa (rate) vs IIb (sol.)\n& flags ICH M9 / PPI / food risk.\nModule: bcs_dcs.py",
        "#eff6ff", "#1d4ed8", "AUTO", "#dcfce7", "#166534",
    )
    _box(
        ax, xs[1], y1, w, h,
        "2. Enabling Formulation",
        "DCS I → Standard IR / ER.\nDCS IIa → Micronization / PSD.\nDCS IIb → ASD (SDD/HME),\nSEDDS, salt, or cocrystal.\nDCS III → Rapid IR + Q1/Q2.\nBench + formulation screening",
        "#f0f9ff", "#0284c7", "WET-LAB", "#e0f2fe", "#075985",
    )
    _box(
        ax, xs[2], y1, w, h,
        "3. Biopredictive Dissolution",
        "USP 1/2 (compendial QC),\nUSP 3 (pH gradient), USP 4\n(open-loop sink), two-stage\nSGF→FaSSIF & D/P flux assays.\n6-pillar troubleshooting\n(coning, sinkers, media, HPLC)",
        "#f0f9ff", "#0284c7", "WET-LAB", "#e0f2fe", "#075985",
    )
    _box(
        ax, xs[3], y1, w, h,
        "4. Dissolution QC Stats",
        "USP <711> S1→S2→S3→OOS.\nMoore–Flanner f1/f2 enforcing\nall 5 FDA/EMA guardrails.\nRSD fail → BCa bootstrap f2\n(5,000 resamples, 90% CI).\nModule: dissolution_qc.py",
        "#ecfdf5", "#0f766e", "AUTO", "#dcfce7", "#166534",
    )

    for i in range(3):
        _arrow(ax, xs[i] + w + 0.005, y1 + h / 2, xs[i + 1] - 0.005, y1 + h / 2)

    ax.plot(
        [xs[3] + w / 2, xs[3] + w / 2, xs[0] + w / 2],
        [y1 - 0.008, 0.538, 0.538],
        color="#475569", linewidth=1.3, zorder=1,
    )
    _arrow(ax, xs[0] + w / 2, 0.538, xs[0] + w / 2, 0.498)
    ax.text(
        0.50, 0.548,
        "Pass f2 / Rapid Waiver → Confirm Clinical Bridge   |   f2 < 50 or High Variability → Escalate to Mechanistic IVIVC / PBBM Safe Space",
        ha="center", va="center", fontsize=6.9, fontweight="bold", color="#1e3a5f",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#f1f5f9", edgecolor="#cbd5e1", lw=0.8),
    )

    y2 = 0.205
    _box(
        ax, xs[0], y2, w, h,
        "5. Level A IVIVC Engine",
        "Level selector (A / Mult-C / C).\nWagner–Nelson deconvolution +\nLevy time-scaled correlation +\nconvolution PK predictor.\nFDA 1997 audit: %PE ≤ 10%.\nModule: ivivc_engine.py",
        "#f5f3ff", "#6d28d9", "AUTO", "#dcfce7", "#166534",
    )
    _box(
        ax, xs[1], y2, w, h,
        "6. PBPK / PBBM & VBE",
        "7-state GI PBBM + 2-comp PBPK.\nNoyes–Whitney D90, ASD spring/\nparachute, Fasted/Fed/PPI.\nCUDA Monte Carlo VBE (n=2,000)\nmaps 80–125% Safe Space (CRS).\nModule: pbpk_pbbm.py",
        "#f5f3ff", "#6d28d9", "AUTO", "#dcfce7", "#166534",
    )
    _box(
        ax, xs[2], y2, w, h,
        "7. Module 3 eCTD CMC",
        "ICH M9 BCS biowaiver checker\n& Q1/Q2 ±5% excipient audit.\nAuto-assembles 3.2.P.2 (Dev),\n3.2.P.5.2/5.3 (Methods), and\n3.2.P.5.6 (CRS Justification).\nModule: cmc_regulatory.py",
        "#fffbeb", "#b45309", "AUTO+REG", "#fef3c7", "#92400e",
    )
    _box(
        ax, xs[3], y2, w, h,
        "8. FDA / EMA Approval",
        "NCE: NDA 505(b)(1) / MAA 8(3)\nHybrid: NDA 505(b)(2) / 10(3)\nGeneric: ANDA 505(j) / 10(1)\nHealth authority IR review,\ncommercial launch & GMP CSV\n(21 CFR Part 11 / Annex 11)",
        "#fef2f2", "#b91c1c", "REG/HUMAN", "#fef3c7", "#92400e",
    )

    for i in range(3):
        _arrow(ax, xs[i] + w + 0.005, y2 + h / 2, xs[i + 1] - 0.005, y2 + h / 2)

    life_box = FancyBboxPatch(
        (0.015, 0.028), 0.965, 0.122,
        boxstyle="round,pad=0.01,rounding_size=0.016",
        facecolor="#f8fafc", edgecolor="#64748b", linewidth=1.1, linestyle="--", zorder=2,
    )
    ax.add_patch(life_box)
    ax.text(
        0.028, 0.128,
        "Post-Approval Lifecycle Loop (SUPAC-IR / SUPAC-MR Levels 1–3 & ICH Q12 PACMP) + Three Worked Repository Benchmarks",
        fontsize=7.9, fontweight="bold", color="#0f172a", ha="left", va="center", zorder=3,
    )
    ax.text(
        0.028, 0.094,
        "1) Solubra-200 (BCS II / DCS IIb ASD): BCa boot f2 [50.9, 76.5] + PBBM VBE Safe Space D90 ∈ [10, 55] µm → FDA NDA 505(b)(1) & EMA MAA\n"
        "2) Clearol-50 (BCS I / DCS I Generic): Rapid ≥85% in ≤15 min + Q1/Q2 ±5% PASS → ICH M9 Biowaiver → FDA ANDA 505(j) (no human BE)\n"
        "3) Duramat-100 ER (BCS II / DCS IIa Hybrid): Level A IVIVC R² = 0.9985 (%PE ≤ 3.5%) + PBBM k_rel ∈ [0.26, 0.38] /h → FDA NDA 505(b)(2)",
        fontsize=6.8, color="#334155", ha="left", va="top", linespacing=1.35, zorder=3,
    )

    _arrow(ax, xs[3] + w / 2, y2 - 0.006, xs[3] + w / 2, 0.156, color="#64748b", ls="--")
    _arrow(ax, xs[1] + w / 2, 0.156, xs[1] + w / 2, y2 - 0.006, color="#64748b", ls="--")

    fig.tight_layout(pad=0.3)
    for ext in ("png", "pdf", "svg"):
        out = OUT_DIR / f"fig1-end-to-end-architecture.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved fig1-end-to-end-architecture.{png,pdf,svg}")


if __name__ == "__main__":
    build_figure()
