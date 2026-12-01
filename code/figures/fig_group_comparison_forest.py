"""
Forest plot: Hedges' g with 95% bootstrap CI, per feature and device.

Input:  outputs/analysis/<device>_group_comparison.csv
Output: outputs/figures/group_comparison_forest_single.{pdf,eps},
        group_comparison_forest_two_panel.{pdf,eps}
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _plot_style as S 
import matplotlib.pyplot as plt  
from matplotlib.lines import Line2D  

REPO_ROOT = Path(__file__).resolve().parents[2]
IN_DIR = REPO_ROOT / "outputs" / "analysis"
OUT_DIR = REPO_ROOT / "outputs" / "figures"
ALPHA = 0.05
DODGE = 0.18   


def load():
    mob = pd.read_csv(IN_DIR / "mobile_group_comparison.csv").set_index("feature")
    des = pd.read_csv(IN_DIR / "desktop_group_comparison.csv").set_index("feature")
    
    order = mob.sort_values(["group", "hedges_g"], ascending=[True, False]).index.tolist()[::-1]
    return mob, des, order


def save(fig, stem):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "eps"]:
        fig.savefig(OUT_DIR / f"{stem}.{ext}")
    plt.close(fig)


def style_axis(ax, n):
    ax.axvline(0, color=S.ZERO_LINE_COLOR, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.set_xlim(*S.XLIM_G)
    ax.set_ylim(-0.7, n - 0.3)
    ax.tick_params(labelsize=S.BASE_PT, length=2)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)


def plot_single(mob, des, order):
    fig, ax = plt.subplots(figsize=(S.SINGLE_COLUMN_CM[0] * S.CM, S.SINGLE_COLUMN_CM[1] * S.CM))
    for i in range(len(order)):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color=S.BAND_COLOR, zorder=0)

    def draw(df, off, marker, ls, filled):
        for i, f in enumerate(order):
            if f not in df.index:
                continue
            g, lo, hi = df.loc[f, ["hedges_g", "g_CI95_lo", "g_CI95_hi"]]
            sig = df.loc[f, "p_welch_fdr"] < ALPHA
            c = S.SIG_COLOR if sig else S.NS_COLOR
            ms = 4.5 if sig else 3.6
            ax.plot([lo, hi], [i + off] * 2, color=c, lw=1.5 if sig else 1.0, ls=ls, zorder=2)
            if filled:
                ax.plot(g, i + off, marker=marker, color=c, ms=ms, zorder=3)
            else:
                ax.plot(g, i + off, marker=marker, mfc="white", mec=c,
                        mew=1.5 if sig else 1.0, ms=ms, zorder=3)

    draw(mob, +DODGE, "o", "-", True)
    draw(des, -DODGE, "s", (0, (3, 2)), False)
    style_axis(ax, len(order))
    ax.set_xlabel("Hedges' g  (moderate-to-severe vs minimal)", fontsize=S.BASE_PT, labelpad=2)
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([S.LABELS.get(f, f) for f in order], fontsize=S.BASE_PT)

    device_h = [
        Line2D([0], [0], marker="o", color="#555", lw=1.2, ls="-", ms=4.2, label="Mobile"),
        Line2D([0], [0], marker="s", color="#555", lw=1.2, ls=(0, (3, 2)),
               mfc="white", mec="#555", mew=1.1, ms=4.0, label="Desktop"),
    ]
    sig_h = [
        Line2D([0], [0], marker="o", color=S.SIG_COLOR, lw=0, ms=5.2, label="FDR $p<0.05$"),
        Line2D([0], [0], marker="o", color=S.NS_COLOR, lw=0, ms=4.0, label="n.s."),
    ]
    fig.subplots_adjust(left=0.28, right=0.98, top=0.99, bottom=0.175)
    fig.legend(handles=device_h, loc="lower left", bbox_to_anchor=(0.03, 0.010), ncol=2,
               frameon=False, fontsize=S.BASE_PT, handletextpad=0.4, columnspacing=1.2)
    fig.legend(handles=sig_h, loc="lower right", bbox_to_anchor=(0.99, 0.010), ncol=2,
               frameon=False, fontsize=S.BASE_PT, handletextpad=0.3, columnspacing=1.2)
    save(fig, "group_comparison_forest_single")


def plot_two_panel(mob, des, order):
    fig, axes = plt.subplots(1, 2, figsize=(S.DOUBLE_COLUMN_CM[0] * S.CM,
                                            S.DOUBLE_COLUMN_CM[1] * S.CM), sharey=True)
    for ax, df, device in zip(axes, [mob, des], ["mobile", "desktop"]):
        for i, f in enumerate(order):
            if f not in df.index:
                continue
            g, lo, hi = df.loc[f, ["hedges_g", "g_CI95_lo", "g_CI95_hi"]]
            sig = bool(df.loc[f, "significant_(NHST)"])
            c = S.SIG_COLOR if sig else S.NS_COLOR
            ax.plot([lo, hi], [i, i], color=c, lw=1.3, zorder=2)
            ax.plot(g, i, "o", color=c, ms=4.5 if sig else 3.5, zorder=3)
        style_axis(ax, len(order))
        ax.set_title(S.DEVICE_TITLES[device], fontsize=S.BASE_PT + 1, fontweight="bold", pad=4)
        ax.set_xlabel("Hedges' g", fontsize=S.BASE_PT)
    axes[0].set_yticks(np.arange(len(order)))
    axes[0].set_yticklabels([S.LABELS.get(f, f) for f in order], fontsize=S.BASE_PT)
    fig.legend(handles=[
        Line2D([0], [0], marker="o", color=S.SIG_COLOR, lw=1.3, ms=4.5,
               label="significant (FDR p<0.05)"),
        Line2D([0], [0], marker="o", color=S.NS_COLOR, lw=1.3, ms=3.5, label="not significant"),
    ], loc="lower center", ncol=2, frameon=False, fontsize=S.BASE_PT, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.28, right=0.98, top=0.92, bottom=0.16, wspace=0.08)
    save(fig, "group_comparison_forest_two_panel")


def main():
    plt.rcParams.update({"font.size": S.BASE_PT})
    mob, des, order = load()
    plot_single(mob, des, order)
    plot_two_panel(mob, des, order)


if __name__ == "__main__":
    main()
