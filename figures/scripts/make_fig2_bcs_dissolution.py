#!/usr/bin/env python3
# qc-data: ../../outputs/dcs_classification.csv
# qc-data: ../../outputs/dissolution_comparison_solubra.csv
# qc-data: ../../outputs/usp711_units.csv
"""Figure 2 (D-1): Preformulation DCS Classification and Automated Dissolution QC.

Authored at exact 180 mm print width (7.08 in, scale s = 1.0) for F17/F26/F27/F29/F30 PASS.
3-panel layout (top row a, b; bottom wide c) bound directly to pipeline CSV outputs.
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

    dcs_rows = _read_csv(DATA_DIR / "dcs_classification.csv")
    diss_rows = _read_csv(DATA_DIR / "dissolution_comparison_solubra.csv")
    usp_rows = _read_csv(DATA_DIR / "usp711_units.csv")

    # Exact 180 mm print width (7.087 in -> scale s = 1.000 at placed_width_mm=180)
    fig = plt.figure(figsize=(7.08, 5.45), dpi=300)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.15, 0.92], hspace=0.40, wspace=0.33,
                  left=0.09, right=0.98, top=0.93, bottom=0.09)

    # ------------------------------------------------------------------
    # Panel a: Butler-Dressman DCS Classification Map
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(4.0, 28000.0)
    ax.set_ylim(0.18, 10.5)

    ax.add_patch(Polygon([(4, 1), (500, 1), (500, 10.5), (4, 10.5)], closed=True, facecolor="#dcfce7", edgecolor="none", alpha=0.50, zorder=0))
    ax.add_patch(Polygon([(500, 1), (28000, 1), (28000, 10.5), (500, 10.5)], closed=True, facecolor="#fef3c7", edgecolor="none", alpha=0.50, zorder=0))
    ax.add_patch(Polygon([(4, 0.18), (500, 0.18), (500, 1), (4, 1)], closed=True, facecolor="#e0f2fe", edgecolor="none", alpha=0.50, zorder=0))
    ax.add_patch(Polygon([(500, 0.18), (28000, 0.18), (28000, 1), (500, 1)], closed=True, facecolor="#fee2e2", edgecolor="none", alpha=0.50, zorder=0))

    ax.axvline(500.0, color="#475569", ls="--", lw=1.0, zorder=1)
    ax.axhline(1.0, color="#475569", ls="--", lw=1.0, zorder=1)

    p_line = np.logspace(0.0, np.log10(10.5), 40)
    ds_line = 500.0 * (2.0 * (p_line * 1e-4) * 11952.0 / 1.75)
    ax.plot(ds_line, p_line, color="#b45309", lw=1.5, zorder=2)

    palette = {
        "DCS I": "#0f766e",
        "DCS IIa": "#d97706",
        "DCS IIb": "#b91c1c",
        "DCS III": "#1d4ed8",
        "DCS IV": "#6d28d9",
    }
    label_pos = {
        "Solubra-200 (ASD Tablet)": (4600.0, 1.55, "center"),
        "Clearol-50 (IR Generic Tablet)": (15.0, 2.15, "left"),
        "Duramat-100 ER (Matrix Tablet)": (240.0, 7.2, "right"),
        "Permea-25 (DCS III Probe)": (24.0, 0.56, "left"),
        "DualLim-150 (DCS IV Probe)": (3200.0, 0.24, "center"),
    }
    short_names = {
        "Solubra-200 (ASD Tablet)": "Solubra-200",
        "Clearol-50 (IR Generic Tablet)": "Clearol-50",
        "Duramat-100 ER (Matrix Tablet)": "Duramat-100",
        "Permea-25 (DCS III Probe)": "Permea-25",
        "DualLim-150 (DCS IV Probe)": "DualLim-150",
    }

    for r in dcs_rows:
        x_val = float(r["d_over_s_ml"])
        y_val = float(r["peff_1e4_cm_s"])
        dcs = r["dcs_class"]
        name = r["drug_name"]
        ax.scatter([x_val], [y_val], s=42, color=palette[dcs], edgecolor="white", linewidth=0.8, zorder=4)
        lx, ly, ha = label_pos[name]
        if name == "Duramat-100 ER (Matrix Tablet)":
            ax.annotate(
                short_names[name], xy=(x_val, y_val), xytext=(lx, ly),
                fontsize=8.1, fontweight="bold", color="#0f172a", ha=ha, va="center",
                path_effects=HALO,
                arrowprops=dict(arrowstyle="->", color="#92400e", lw=0.85, shrinkA=2, shrinkB=4),
                zorder=6,
            )
        else:
            ax.text(
                lx, ly, short_names[name],
                fontsize=8.1, fontweight="bold", color="#0f172a", ha=ha, va="center",
                path_effects=HALO, zorder=6,
            )

    ax.text(6.0, 7.6, "I", fontsize=8.4, fontweight="bold", color="#166534", path_effects=HALO, zorder=5)
    ax.text(850.0, 7.6, "IIa", fontsize=8.4, fontweight="bold", color="#92400e", path_effects=HALO, zorder=5)
    ax.text(17500.0, 6.8, "IIb", fontsize=8.4, fontweight="bold", color="#991b1b", ha="center", path_effects=HALO, zorder=5)
    ax.text(6.0, 0.22, "III", fontsize=8.4, fontweight="bold", color="#075985", path_effects=HALO, zorder=5)
    ax.text(17500.0, 0.22, "IV", fontsize=8.4, fontweight="bold", color="#991b1b", ha="center", path_effects=HALO, zorder=5)

    ax.set_xlabel("Dose / FaSSIF solubility (mL)", labelpad=5.5)
    ax.set_ylabel(r"Human $P_\mathrm{eff}$ ($10^{-4}$ cm/s)", labelpad=5.5)
    ax.set_title("Butler-Dressman DCS map", loc="right", fontsize=8.5, fontweight="bold", pad=6)
    ax.text(-0.20, 1.09, "a", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")

    # ------------------------------------------------------------------
    # Panel b: Solubra-200 Dissolution Ref vs Test + Bootstrapped f2
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    t_min = np.array([float(r["time_min"]) for r in diss_rows])
    ref_m = np.array([float(r["ref_mean_pct"]) for r in diss_rows])
    ref_sd = np.array([float(r["ref_sd_pct"]) for r in diss_rows])
    tst_m = np.array([float(r["test_mean_pct"]) for r in diss_rows])
    tst_sd = np.array([float(r["test_sd_pct"]) for r in diss_rows])

    ax.axhline(85.0, color="#b45309", ls="--", lw=1.0, zorder=1)
    ax.text(9.0, 91.5, "85% cutoff", fontsize=8.1, color="#b45309", ha="left", path_effects=HALO, zorder=5)

    ax.errorbar(
        t_min, ref_m, yerr=ref_sd, fmt="-o", color="#1d4ed8",
        markersize=4.5, lw=1.6, capsize=2.5, elinewidth=1.0, label="Ref ASD ($n$ = 12)", zorder=3,
    )
    ax.errorbar(
        t_min, tst_m, yerr=tst_sd, fmt="--s", color="#0f766e",
        markersize=4.2, lw=1.6, capsize=2.5, elinewidth=1.0, label="Test scale-up ($n$ = 12)", zorder=3,
    )

    ax.set_xlim(6.0, 49.0)
    ax.set_ylim(10.0, 105.0)
    ax.set_xlabel("Dissolution time (min)", labelpad=5.5)
    ax.set_ylabel("Drug dissolved (%)", labelpad=5.5)
    ax.legend(frameon=False, loc="lower right", fontsize=7.5)
    ax.text(
        22.0, 40.5,
        "$t$ = 10 min RSD > 20%\nBCa $f_2$ 90% CI:\n[50.9, 76.5] (SIMILAR)",
        fontsize=8.0, color="#0f172a", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.8),
        zorder=6,
    )
    ax.set_title("Solubra-200 profile and boot $f_2$", loc="right", fontsize=8.5, fontweight="bold", pad=6)
    ax.text(-0.18, 1.09, "b", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")

    # ------------------------------------------------------------------
    # Panel c: USP <711> Unit-Level Staged Audit (full bottom width)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, :])
    clearol_u = [float(r["clearol_50_pct"]) for r in usp_rows if r["clearol_50_pct"]]
    solubra_u = [float(r["solubra_200_pct"]) for r in usp_rows if r["solubra_200_pct"]]
    x_c = np.arange(1, len(clearol_u) + 1)
    x_s = np.arange(1, len(solubra_u) + 1)

    ax.axhline(85.0, color="#166534", ls="--", lw=1.1, zorder=1)
    ax.axhline(80.0, color="#1d4ed8", ls=":", lw=1.1, zorder=1)
    ax.text(12.45, 83.6, "S1 limit: Q + 5% (85%)", fontsize=8.1, color="#166534", ha="right", va="top", path_effects=HALO, zorder=5)
    ax.text(12.45, 78.6, "S2 mean: Q (80%)", fontsize=8.1, color="#1d4ed8", ha="right", va="top", path_effects=HALO, zorder=5)

    ax.scatter(x_c, clearol_u, s=42, marker="o", color="#0f766e", edgecolor="white", lw=0.8, label="Clearol-50 (S1 PASS, $n$ = 6)", zorder=4)
    ax.scatter(x_s, solubra_u, s=42, marker="s", color="#d97706", edgecolor="white", lw=0.8, label="Solubra-200 (S2 PASS, $n$ = 12)", zorder=4)

    ax.annotate(
        "Unit 3 (83.4%) triggers S1 to S2",
        xy=(3.0, 83.4), xytext=(4.8, 76.2),
        fontsize=8.1, color="#9a3412", fontweight="bold",
        path_effects=HALO,
        arrowprops=dict(arrowstyle="->", color="#9a3412", lw=1.0),
        zorder=6,
    )

    ax.set_xlim(0.4, 12.6)
    ax.set_ylim(73.5, 100.5)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Tested tablet unit index", labelpad=5.5)
    ax.set_ylabel("Release at spec time (%)", labelpad=6.0)
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=7.6)
    ax.set_title("USP <711> unit-level staged QC audit", loc="right", fontsize=8.5, fontweight="bold", pad=6)
    ax.text(-0.08, 1.11, "c", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")

    for ext in ("png", "pdf", "svg"):
        out = OUT_DIR / f"fig2-bcs-dissolution-qc.{ext}"
        fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved fig2-bcs-dissolution-qc.{png,pdf,svg}")


if __name__ == "__main__":
    build_figure()
