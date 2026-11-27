"""Rebuild the three grouped-bar figures (Dice, boundary metrics, ablation).

Every number is recomputed from the per-case CSV files, so the figures cannot
drift from the tables.

Usage
-----
python _dev/make_bars.py \
    --results outputs/revision_v1/merged_results_per_case.csv \
    --scalar  outputs/scalar_matched/results_per_case.csv \
    --outdir  paper_figs
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = ["ADMM-K2", "ADMM-K4", "ADMM-K8", "MPADMM-Net", "U-Net", "PottsMGNet"]
COLOR = {"ADMM-K2": "#b3d1e0", "ADMM-K4": "#7fb3d5", "ADMM-K8": "#2171b5",
         "MPADMM-Net": "#e6550d", "U-Net": "#31a354", "PottsMGNet": "#756bb1"}

plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False})


def save(fig, outdir, name):
    out = os.path.join(outdir, name)
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out)


def columns(ax, stats, keys, groups, ylabel, ylim, tick_labels):
    n = len(keys)
    w = 0.8 / n
    x = np.arange(len(groups))
    for i, k in enumerate(keys):
        ax.bar(x + (i - (n - 1) / 2) * w,
               [stats.loc[k, (g, "mean")] for g in groups], w * 0.92,
               yerr=[stats.loc[k, (g, "std")] for g in groups], capsize=2.5,
               color=COLOR[k], edgecolor="black", linewidth=0.6, label=k,
               error_kw={"elinewidth": 1.1, "ecolor": "black"})
    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.yaxis.grid(True, color="0.88", linewidth=0.7)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/revision_v1/merged_results_per_case.csv",
                    help="per-case CSV holding every method (ADMM-K2/4/8, MPADMM-Net, U-Net, PottsMGNet)")
    ap.add_argument("--scalar", default="outputs/scalar_matched/results_per_case.csv",
                    help="per-case CSV of the scalar-only ablation")
    ap.add_argument("--outdir", default="paper_figs")
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    d = pd.read_csv(a.results)
    d["mean_dice"] = d[["dice_CSF", "dice_GM", "dice_WM"]].mean(axis=1)
    stats = d.groupby("method")[["dice_CSF", "dice_GM", "dice_WM", "mean_dice",
                                 "hd95_CSF", "hd95_GM", "hd95_WM",
                                 "assd_CSF", "assd_GM", "assd_WM"]].agg(["mean", "std"])

    # ---- Dice per compartment and mean ----
    fig, ax = plt.subplots(figsize=(13.5, 4.4))
    columns(ax, stats, ORDER, ["dice_CSF", "dice_GM", "dice_WM", "mean_dice"],
            "Dice", (0, 1.02), ["CSF", "GM", "WM", "Mean"])
    ax.legend(ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              fontsize=11, frameon=False, handlelength=1.2, columnspacing=1.4)
    fig.tight_layout()
    save(fig, a.outdir, "fig4_dice_bars.png")

    # ---- boundary metrics ----
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.2))
    columns(axes[0], stats, ORDER, ["hd95_CSF", "hd95_GM", "hd95_WM"],
            "HD95 (mm)", (0, 185), ["CSF", "GM", "WM"])
    columns(axes[1], stats, ORDER, ["assd_CSF", "assd_GM", "assd_WM"],
            "ASSD (mm)", (0, 155), ["CSF", "GM", "WM"])
    axes[0].set_title("HD95", fontsize=12, loc="left")
    axes[1].set_title("ASSD", fontsize=12, loc="left")
    handles, labs = axes[1].get_legend_handles_labels()
    fig.legend(handles, labs, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 0.975),
               fontsize=11, frameon=False, handlelength=1.2, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, a.outdir, "fig5_boundary_bars.png")

    # ---- ablation ----
    s = pd.read_csv(a.scalar)
    rows = [("ADMM $K=2$", d[d.method == "ADMM-K2"], "#b3d1e0"),
            ("ADMM $K=4$", d[d.method == "ADMM-K4"], "#7fb3d5"),
            ("ADMM $K=8$", d[d.method == "ADMM-K8"], "#2171b5"),
            ("scalar-only, $K=8$", s, "#fd8d3c"),
            ("full MPADMM-Net", d[d.method == "MPADMM-Net"], "#e6550d")]

    fig, ax = plt.subplots(figsize=(13.5, 4.6))
    n = len(rows)
    w = 0.8 / n
    x = np.arange(4)
    for i, (lab, df, col) in enumerate(rows):
        m = [df[c].mean() for c in ("dice_CSF", "dice_GM", "dice_WM")]
        m.append(df[["dice_CSF", "dice_GM", "dice_WM"]].mean(axis=1).mean())
        sd = [df[c].std() for c in ("dice_CSF", "dice_GM", "dice_WM")]
        sd.append(df[["dice_CSF", "dice_GM", "dice_WM"]].mean(axis=1).std())
        ax.bar(x + (i - (n - 1) / 2) * w, m, w * 0.92, yerr=sd, capsize=2.5,
               color=col, edgecolor="black", linewidth=0.6, label=lab,
               error_kw={"elinewidth": 1.1, "ecolor": "black"})
    ax.set_xticks(x)
    ax.set_xticklabels(["Dice CSF", "Dice GM", "Dice WM", "Mean Dice"])
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Dice")
    ax.yaxis.grid(True, color="0.88", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              fontsize=11, frameon=False, handlelength=1.2, columnspacing=1.4)
    fig.tight_layout()
    save(fig, a.outdir, "fig7_ablation_bars.png")


if __name__ == "__main__":
    main()
