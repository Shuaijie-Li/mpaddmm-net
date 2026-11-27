"""Generate publication figures for the MPADMM-Net paper.

Figures produced in ./paper_figs :
  fig1_architecture.png  -- unrolled multi-phase ADMM architecture
  fig2_results.png       -- qualitative segmentation (copied from experiment output)
"""
import os
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper_figs")
FIG_DIR = os.path.abspath(FIG_DIR)
os.makedirs(FIG_DIR, exist_ok=True)


def box(ax, x, y, w, h, text, fc, ec="0.25", fs=11, bold=False, tc="black"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.03",
                       linewidth=1.4, edgecolor=ec, facecolor=fc, zorder=3)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, zorder=4, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, p0, p1, color="0.3", lw=1.8, style="-|>", rad=0.0):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=16,
                        lw=lw, color=color, zorder=2,
                        connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(a)


def architecture():
    fig, ax = plt.subplots(figsize=(14.4, 5.2), dpi=130)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")

    # input
    box(ax, 1.0, 12.5, 8.5, 9.5, "Input\n$f$\n(T1 MRI)", "#DCE9F7", fs=11, bold=True)
    arrow(ax, (9.5, 17.25), (12.6, 17.25))

    stage_w = 15.5
    gap = 1.6
    x0 = 12.6
    n_show = 3
    for k in range(n_show):
        x = x0 + k * (stage_w + gap)
        box(ax, x, 4.0, stage_w, 27.0, "", "#F4F6F8", ec="0.55")
        ax.text(x + stage_w / 2, 29.4, f"Stage {k+1}", ha="center", va="center",
                fontsize=12, fontweight="bold")
        box(ax, x + 0.9, 20.6, stage_w - 1.8, 6.0,
            "$u$-update\n(DCT Poisson solve)", "#CFE3F7", fs=10)
        box(ax, x + 0.9, 13.4, stage_w - 1.8, 6.0,
            "$v$-update\n(soft-threshold)", "#D9F0DC", fs=10)
        box(ax, x + 0.9, 6.2, stage_w - 1.8, 6.0,
            "$\\lambda$-update\n(dual ascent)", "#FBE7CE", fs=10)
        arrow(ax, (x + stage_w / 2, 20.6), (x + stage_w / 2, 19.5))
        arrow(ax, (x + stage_w / 2, 13.4), (x + stage_w / 2, 12.3))
        # learnable params under each stage
        ax.text(x + stage_w / 2, 2.6,
                "$\\mu^{(k)},\\beta^{(k)},\\rho^{(k)},\\eta^{(k)},\\alpha_c^{(k)}$",
                ha="center", va="center", fontsize=8.5, color="#7A1F1F")
        if k < n_show - 1:
            arrow(ax, (x + stage_w, 17.25), (x + stage_w + gap, 17.25))

    # ellipsis between stage 3 and stage K
    xe = x0 + n_show * (stage_w + gap) - gap + 0.6
    ax.text(xe - 0.3, 17.25, "$\\cdots$", ha="center", va="center", fontsize=22)
    xk = xe + 0.9
    box(ax, xk, 4.0, stage_w, 27.0, "", "#F4F6F8", ec="0.55")
    ax.text(xk + stage_w / 2, 29.4, "Stage $K$", ha="center", va="center",
            fontsize=12, fontweight="bold")
    box(ax, xk + 0.9, 20.6, stage_w - 1.8, 6.0,
        "$u$-update\n(DCT Poisson solve)", "#CFE3F7", fs=10)
    box(ax, xk + 0.9, 13.4, stage_w - 1.8, 6.0,
        "$v$-update\n(soft-threshold)", "#D9F0DC", fs=10)
    box(ax, xk + 0.9, 6.2, stage_w - 1.8, 6.0,
        "$\\lambda$-update\n(dual ascent)", "#FBE7CE", fs=10)
    arrow(ax, (xk + stage_w / 2, 20.6), (xk + stage_w / 2, 19.5))
    arrow(ax, (xk + stage_w / 2, 13.4), (xk + stage_w / 2, 12.3))
    ax.text(xk + stage_w / 2, 2.6,
            "$\\mu^{(K)},\\beta^{(K)},\\rho^{(K)},\\eta^{(K)},\\alpha_c^{(K)}$",
            ha="center", va="center", fontsize=8.5, color="#7A1F1F")

    xout = xk + stage_w + 1.6
    arrow(ax, (xk + stage_w, 17.25), (xout, 17.25))
    box(ax, xout, 12.5, 10.0, 9.5,
        "Output\n$c$\n(GM / WM /\nCSF / BG)", "#EADCF3", fs=10, bold=True)

    # legend for learnable vs fixed
    ax.text(50, 33.6,
            "Each stage = one ADMM iteration; $\\mu,\\beta,\\rho,\\eta,\\alpha_c$ are "
            "layer-wise learnable ($\\approx$5 parameters/stage)",
            ha="center", va="center", fontsize=11)

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig1_architecture.png")
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out)


def copy_results():
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                       "outputs", "ibsr_all", "predictions.png")
    src = os.path.abspath(src)
    if os.path.exists(src):
        dst = os.path.join(FIG_DIR, "fig2_results.png")
        shutil.copyfile(src, dst)
        print("wrote", dst)
    else:
        print("MISSING", src)


if __name__ == "__main__":
    architecture()
    copy_results()
