#!/usr/bin/env python3
# qc-data: ../../outputs/psa_tornado_solubra.csv
# qc-data: ../../outputs/psa_global_spearman_solubra.csv
"""Figure 4 (D-3): Biopharmaceutics Parameter Sensitivity Analysis (Local OAT Tornado & Global LHS PRCC).

Authored at exact 180 mm print width (7.08 in, scale s = 1.0) for F16-F30 PASS.
2-panel layout bound directly to outputs/psa_tornado_solubra.csv and outputs/psa_global_spearman_solubra.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Polygon

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "figures"
DATA_DIR = REPO_ROOT / "outputs"

HALO = [pe.withStroke(linewidth=2.4, foreground="white")]

LABEL_MAP = {
    "peff_cm_s": r"Permeability $P_\mathrm{eff}$",
    "particle_d90_um": r"Particle $D_{90}$ (CMA)",
    "supersaturation_ratio": "ASD spring (CMA)",
    "precipitation_rate_per_h": r"Precip. $k_\mathrm{prec}$ (CMA)",
    "solubility_fassif_cryst_mg_ml": "FaSSIF sol. (CMA)",
    "gastric_emptying_per_h": r"Emptying $k_\mathrm{ge}$",
    "gastric_ph": "Gastric pH (PPI)",
}


def _read_csv(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def build_figure() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.2,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.5,
        "axes.labelpad": 5.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })

    oat_rows = _read_csv(DATA_DIR / "psa_tornado_solubra.csv")
    lhs_rows = _read_csv(DATA_DIR / "psa_global_spearman_solubra.csv")

    fig = plt.figure(figsize=(7.08, 4.15), dpi=300)
    gs = GridSpec(1, 2, figure=fig, wspace=0.52, left=0.19, right=0.98, top=0.80, bottom=0.14)

    # ------------------------------------------------------------------
    # Panel a: Local OAT Tornado (% Cmax change vs 80-125% BE bounds)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    n_oat = len(oat_rows)
    y_oat = np.arange(n_oat)[::-1]
    band_top = n_oat - 0.52

    # Shade bioequivalence window [-20%, +25%] cleanly below annotation text
    ax.add_patch(
        Polygon(
            [(-20.0, -0.6), (25.0, -0.6), (25.0, band_top), (-20.0, band_top)],
            closed=True, facecolor="#dcfce7", edgecolor="none", alpha=0.55, zorder=0,
        )
    )
    ax.plot([-20.0, -20.0], [-0.6, band_top], color="#166534", ls="--", lw=1.0, zorder=1)
    ax.plot([25.0, 25.0], [-0.6, band_top], color="#166534", ls="--", lw=1.0, zorder=1)
    ax.plot([0.0, 0.0], [-0.6, band_top], color="#475569", lw=0.9, zorder=2)

    low_vals = [float(r["cmax_at_low_pct_change"]) for r in oat_rows]
    high_vals = [float(r["cmax_at_high_pct_change"]) for r in oat_rows]
    oat_labels = [LABEL_MAP.get(r["parameter"], r["short_label"]) for r in oat_rows]

    bar_h = 0.34
    ax.barh(y_oat + 0.18, low_vals, height=bar_h, color="#1d4ed8", edgecolor="white", lw=0.5, label="Low bound", zorder=3)
    ax.barh(y_oat - 0.18, high_vals, height=bar_h, color="#d97706", edgecolor="white", lw=0.5, label="High bound", zorder=3)

    ax.set_yticks(y_oat)
    ax.set_yticklabels(oat_labels)
    ax.set_xlim(-42.0, 34.0)
    ax.set_ylim(-0.6, n_oat + 0.25)
    ax.set_xticks([-40, -20, 0, 25])
    ax.set_xlabel(r"$C_\mathrm{max}$ shift vs. reference (%)", labelpad=5.5)
    ax.text(2.5, n_oat - 0.08, "BE (80\u2013125%)", fontsize=8.0, fontweight="bold",
            color="#166534", ha="center", va="center", path_effects=HALO, zorder=5)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              fontsize=7.5, handletextpad=0.35, columnspacing=1.0)
    ax.set_title("Local OAT risk tornado", loc="right", fontsize=8.5, fontweight="bold", pad=22)
    ax.text(-0.46, 1.19, "a", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")

    # ------------------------------------------------------------------
    # Panel b: Global LHS Multi-Parameter PRCC (Cmax & AUC, n = 1,000)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    n_lhs = len(lhs_rows)
    y_lhs = np.arange(n_lhs)[::-1]

    ax.plot([0.0, 0.0], [-0.6, band_top], color="#475569", lw=0.9, zorder=2)
    ax.plot([-0.5, -0.5], [-0.6, band_top], color="#cbd5e1", ls=":", lw=0.8, zorder=1)
    ax.plot([0.5, 0.5], [-0.6, band_top], color="#cbd5e1", ls=":", lw=0.8, zorder=1)

    prcc_c = [float(r["prcc_cmax"]) for r in lhs_rows]
    prcc_a = [float(r["prcc_auc"]) for r in lhs_rows]
    lhs_labels = [LABEL_MAP.get(r["parameter"], r["short_label"]) for r in lhs_rows]

    ax.barh(y_lhs + 0.18, prcc_c, height=bar_h, color="#0f766e", edgecolor="white", lw=0.5, label=r"$C_\mathrm{max}$ PRCC", zorder=3)
    ax.barh(y_lhs - 0.18, prcc_a, height=bar_h, color="#6d28d9", edgecolor="white", lw=0.5, label="AUC PRCC", zorder=3)

    ax.set_yticks(y_lhs)
    ax.set_yticklabels(lhs_labels)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-0.6, n_lhs + 0.25)
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_xlabel("Partial rank correlation (PRCC)", labelpad=5.5)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2,
              fontsize=7.5, handletextpad=0.35, columnspacing=1.0)
    ax.set_title("Global LHS ($n$ = 1,000, RTX 3080)", loc="right", fontsize=8.5, fontweight="bold", pad=22)
    ax.text(-0.46, 1.19, "b", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")

    for ext in ("png", "pdf", "svg"):
        out = OUT_DIR / f"fig4-biopharm-risk-psa.{ext}"
        fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved fig4-biopharm-risk-psa.{png,pdf,svg}")


if __name__ == "__main__":
    build_figure()
