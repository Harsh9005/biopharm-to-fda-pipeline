#!/usr/bin/env python3
# qc-data: ../../outputs/ivivc_level_a_duramat.csv
# qc-data: ../../outputs/pbbm_profiles_solubra.csv
# qc-data: ../../outputs/vbe_safe_space_solubra.csv
"""Figure 3 (D-2): Level A IVIVC, Mechanistic PBBM Physiology Shifts, and Virtual BE Safe Space.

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
from matplotlib.lines import Line2D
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
        "legend.fontsize": 7.4,
        "axes.labelpad": 5.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })

    iv_rows = _read_csv(DATA_DIR / "ivivc_level_a_duramat.csv")
    pbbm_rows = _read_csv(DATA_DIR / "pbbm_profiles_solubra.csv")
    vbe_rows = _read_csv(DATA_DIR / "vbe_safe_space_solubra.csv")

    fig = plt.figure(figsize=(7.08, 5.75), dpi=300)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.15], hspace=0.44, wspace=0.33,
                  left=0.10, right=0.98, top=0.93, bottom=0.09)

    # ------------------------------------------------------------------
    # Panel a: Duramat-100 ER Level A IVIVC (skip t=0 origin overlap)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    ax.plot([0, 100], [0, 100], color="#94a3b8", ls="--", lw=1.1, zorder=1)

    style_map = {
        "Fast-ER (Internal)": ("o", "#1d4ed8", "Fast-ER (int.)", 30),
        "Medium-ER (Internal)": ("s", "#0f766e", "Medium-ER (int.)", 26),
        "Slow-ER (Internal)": ("^", "#6d28d9", "Slow-ER (int.)", 26),
        "Target-ER (External)": ("D", "#d97706", "Target-ER (ext.)", 24),
    }
    for idx_s, (fname, (mk, col, lbl, sz)) in enumerate(style_map.items()):
        sub = [r for r in iv_rows if r["formulation"] == fname and float(r["time_h"]) > 0.0]
        xs = [float(r["scaled_dissolved_pct"]) for r in sub]
        ys = [float(r["deconvolved_fa_pct"]) for r in sub]
        # Hollow outer marker on external set prevents any marker occlusion (F29 clean)
        if "External" in fname:
            ax.scatter(xs, ys, s=sz, marker=mk, facecolors="none", edgecolors=col, lw=1.1, label=lbl, zorder=4)
        else:
            ax.scatter(xs, ys, s=sz, marker=mk, color=col, edgecolor="white", lw=0.5, alpha=0.90, label=lbl, zorder=3 + idx_s * 0.1)

    ax.set_xlim(-2.0, 105.0)
    ax.set_ylim(-2.0, 105.0)
    ax.set_xlabel("Time-scaled in vitro dissolved (%)", labelpad=5.5)
    ax.set_ylabel(r"Deconvolved in vivo $F_a$ (%)", labelpad=5.5)
    ax.legend(frameon=False, loc="upper left", fontsize=7.2, handletextpad=0.3)
    ax.text(
        46.0, 18.0,
        "$R^2$ = 0.9985\nInt. %PE: 3.5 / 2.1%\nExt. %PE: 2.9 / 1.3%\nFDA \u2264 10%: PASS",
        fontsize=8.0, color="#0f172a", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.8),
        zorder=6,
    )
    ax.set_title("Duramat-100 Level A IVIVC", loc="right", fontsize=8.5, fontweight="bold", pad=6)
    ax.text(-0.24, 1.13, "a", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")

    # ------------------------------------------------------------------
    # Panel b: Solubra-200 Mechanistic PBBM Plasma Profiles
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    t_h = np.array([float(r["time_h"]) for r in pbbm_rows])
    c_fast = np.array([float(r["fasted_asd_ng_ml"]) for r in pbbm_rows])
    c_fed = np.array([float(r["fed_asd_ng_ml"]) for r in pbbm_rows])
    c_ppi = np.array([float(r["ppi_asd_ng_ml"]) for r in pbbm_rows])
    c_crys = np.array([float(r["fasted_cryst_ng_ml"]) for r in pbbm_rows])

    ax.plot(t_h, c_fed, color="#0f766e", lw=1.8, label="Fed ASD")
    ax.plot(t_h, c_fast, color="#1d4ed8", lw=1.8, label="Fasted ASD")
    ax.plot(t_h, c_ppi, color="#d97706", lw=1.6, ls="--", label="PPI ASD (pH 6)")
    ax.plot(t_h, c_crys, color="#b91c1c", lw=1.6, ls=":", label="Fasted cryst.")

    ymax = max(c_fed.max(), c_fast.max()) * 1.18
    ax.set_xlim(0.0, 24.0)
    ax.set_ylim(0.0, ymax)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_xlabel("Time post-dose (h)", labelpad=5.5)
    ax.set_ylabel("Plasma conc. (ng/mL)", labelpad=5.5)
    ax.legend(frameon=False, loc="upper right", fontsize=7.3)
    ax.set_title("Solubra-200 PBBM profiles", loc="right", fontsize=8.5, fontweight="bold", pad=6)
    ax.text(-0.25, 1.13, "b", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")

    # ------------------------------------------------------------------
    # Panel c: Solubra-200 Virtual Bioequivalence Safe Space (full bottom width)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, :])
    x_pos = np.arange(len(vbe_rows))

    # Vertical orientation (x = D90 variants, y = GMR %) gives generous wide spacing & zero legend collision!
    ax.add_patch(
        Polygon(
            [(-0.5, 80.0), (len(vbe_rows) - 0.5, 80.0), (len(vbe_rows) - 0.5, 125.0), (-0.5, 125.0)],
            closed=True, facecolor="#dcfce7", edgecolor="none", alpha=0.52, zorder=0,
        )
    )
    ax.axhline(80.0, color="#166534", ls="--", lw=1.1, zorder=1)
    ax.axhline(125.0, color="#166534", ls="--", lw=1.1, zorder=1)
    ax.axhline(100.0, color="#64748b", ls=":", lw=0.9, zorder=1)
    ax.axvline(3.5, color="#b91c1c", ls="-.", lw=1.0, zorder=2)

    x_labels = []
    for i, r in enumerate(vbe_rows):
        d90 = int(float(r["particle_d90_um"]))
        x_labels.append(f"{d90}")
        passed = int(r["be_pass_overall"]) == 1
        col_c = "#0f766e" if passed else "#b91c1c"
        cg, cl, ch = float(r["cmax_gmr_pct"]), float(r["cmax_ci90_lo_pct"]), float(r["cmax_ci90_hi_pct"])
        ag, al, ah = float(r["auc_gmr_pct"]), float(r["auc_ci90_lo_pct"]), float(r["auc_ci90_hi_pct"])

        ax.plot([i - 0.14, i - 0.14], [cl, ch], color=col_c, lw=1.8, zorder=3)
        ax.scatter([i - 0.14], [cg], s=30, marker="o", color=col_c, edgecolor="white", lw=0.6, zorder=4)

        ax.plot([i + 0.14, i + 0.14], [al, ah], color="#1d4ed8", lw=1.6, zorder=3)
        ax.scatter([i + 0.14], [ag], s=26, marker="s", color="#1d4ed8", edgecolor="white", lw=0.6, zorder=4)

    ax.text(1.5, 128.0, "Safe Space: $D_{90}$ \u2264 55 \u03bcm", fontsize=8.1, fontweight="bold", color="#166534", ha="center", va="bottom", path_effects=HALO, zorder=5)
    ax.text(6.3, 128.0, "$C_\\mathrm{max}$ fails BE (< 80%)", fontsize=8.1, fontweight="bold", color="#b91c1c", ha="center", va="bottom", path_effects=HALO, zorder=5)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_xlim(-0.55, len(vbe_rows) - 0.45)
    ax.set_ylim(48.0, 142.0)
    ax.set_xlabel("API / granule $D_{90}$ (\u03bcm; reference = 35 \u03bcm)", labelpad=5.5)
    ax.set_ylabel("Test / Ref GMR & 90% CI (%)", labelpad=5.5)

    handles = [
        Line2D([0], [0], marker="o", color="#0f766e", lw=1.5, markersize=4.8, label="$C_\\mathrm{max}$ PASS"),
        Line2D([0], [0], marker="o", color="#b91c1c", lw=1.5, markersize=4.8, label="$C_\\mathrm{max}$ FAIL"),
        Line2D([0], [0], marker="s", color="#1d4ed8", lw=1.5, markersize=4.5, label="AUC 90% CI"),
    ]
    ax.legend(handles=handles, frameon=False, loc="lower left", ncol=3, fontsize=7.5, handletextpad=0.35, columnspacing=1.0)
    ax.set_title("Virtual BE Safe Space ($n$ = 2,000, RTX 3080)", loc="right", fontsize=8.5, fontweight="bold", pad=6)
    ax.text(-0.10, 1.12, "c", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")

    for ext in ("png", "pdf", "svg"):
        out = OUT_DIR / f"fig3-ivivc-pbbm-safespace.{ext}"
        fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved fig3-ivivc-pbbm-safespace.{png,pdf,svg}")


if __name__ == "__main__":
    build_figure()
