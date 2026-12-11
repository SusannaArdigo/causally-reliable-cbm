"""Generate publication-quality figures for the C2BM Paper Reproduction Report.

Reads saved JSONs in results/reproduction/ and writes 3 high-res figures to figures/:
  - fig_reprod1_bn_intervention_curves.png : Main BN baseline intervention curves (Asia, Sachs, Alarm; noise=0.8 & noise=0.0)
  - fig_reprod2_true_vs_learned_graphs.png : True vs. paper's learned graph comparison (Appendix G.2; C2BM & C2BM-RelMP)
  - fig_reprod3_colormnist_ood.png         : ColorMNIST i.i.d. vs. OOD (repo & fixed blue channel) before/after do(number) + spurious do(color)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
RES_DIR = EXP_DIR / "results"
FIG_DIR = EXP_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})

MODEL_COLORS = {
    "BlackBox": "#666666",
    "CBM-Linear": "#4E79A7",
    "CBM-MLP": "#59A14F",
    "CEM": "#F28E2B",
    "SCBM": "#E15759",
    "C2BM": "#1D5FA7",
    "C2BM-RelMP": "#9C755F",
}
MODEL_STYLES = {
    "BlackBox": ("--", None),
    "CBM-Linear": ("-", "s"),
    "CBM-MLP": ("-", "^"),
    "CEM": ("-.", "D"),
    "SCBM": (":", "v"),
    "C2BM": ("-", "o"),
}


def make_fig1_bn_curves():
    with open(RES_DIR / "bn_baselines_asia_sachs_alarm.json") as f:
        data = json.load(f)
    summary = data["summary"]
    datasets = ["asia", "sachs", "alarm"]
    titles = {"asia": "Asia (dysp, 6 ancestors)", "sachs": "Sachs (Akt, 5 ancestors)", "alarm": "Alarm (BP, 23 ancestors)"}
    models = ["BlackBox", "CBM-Linear", "CBM-MLP", "CEM", "SCBM", "C2BM"]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8), sharex=False)
    for row, (ckey, row_label) in enumerate([
        ("curve_n08", "Paper Protocol (test_interv_noise = 0.8)"),
        ("curve_n00", "Clean Inputs (test_interv_noise = 0.0)"),
    ]):
        for col, ds in enumerate(datasets):
            ax = axes[row, col]
            for m in models:
                s = summary[ds][m]
                lvls = np.array(s["levels"])
                mean = np.array(s[f"{ckey}_mean"]) * 100.0
                std = np.array(s[f"{ckey}_std"]) * 100.0
                ls, mk = MODEL_STYLES[m]
                lw = 2.4 if m == "C2BM" else 1.5
                ms = 4.5 if m == "C2BM" else 3.5
                zorder = 5 if m == "C2BM" else 3
                ax.plot(lvls, mean, label=m, color=MODEL_COLORS[m], linestyle=ls, marker=mk,
                        linewidth=lw, markersize=ms, zorder=zorder)
                if m != "BlackBox":
                    ax.fill_between(lvls, mean - std, mean + std, color=MODEL_COLORS[m], alpha=0.10, zorder=1)
            if row == 0:
                ax.set_title(titles[ds], fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"{row_label}\nTarget Accuracy (%)", fontsize=8.8)
            if row == 1:
                ax.set_xlabel("# Intervened Ancestor Concepts (nodes_true)")
            ax.grid(alpha=0.25, linestyle="--")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = FIG_DIR / "fig_reprod1_bn_intervention_curves.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("Saved", out)


def make_fig2_true_vs_learned():
    with open(RES_DIR / "true_vs_learned_asia_sachs_alarm.json") as f:
        data = json.load(f)
    summary = data["summary"]
    datasets = ["asia", "sachs", "alarm"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    x = np.arange(len(datasets))
    w = 0.19
    series = [
        ("true_graph", "C2BM", "C2BM (True DAG)", "#1D5FA7", ""),
        ("learned_graph", "C2BM", "C2BM (Learned DAG)", "#6BAED6", "//"),
        ("true_graph", "C2BM-RelMP", "RelMP (True DAG)", "#D95F02", ""),
        ("learned_graph", "C2BM-RelMP", "RelMP (Learned DAG)", "#FDAE6B", "//"),
    ]

    for ax, (m_mean, m_std, title) in zip(axes, [
        ("clean_task_mean", "clean_task_std", "Before Interventions (Clean Task Acc %)"),
        ("n08_after_mean", "n08_after_std", "After All Ancestor Interventions (noise=0.8, Acc %)"),
    ]):
        for i, (gtype, mname, label, color, hatch) in enumerate(series):
            vals = [summary[ds]["models"][gtype][mname][m_mean] * 100.0 for ds in datasets]
            errs = [summary[ds]["models"][gtype][mname][m_std] * 100.0 for ds in datasets]
            bars = ax.bar(x + (i - 1.5) * w, vals, width=w, yerr=errs, capsize=3,
                          label=label, color=color, edgecolor="#222222", linewidth=0.6, hatch=hatch)
            for b, v, e in zip(bars, vals, errs):
                ax.text(b.get_x() + b.get_width() / 2, v + e + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.3)
        xlabels = [
            f"{ds.capitalize()}\n(SHD={summary[ds]['graph_stats']['shd_standard']}, "
            f"anc {summary[ds]['graph_stats']['true_task_graph_nodes']-1}→{summary[ds]['graph_stats']['learned_task_graph_nodes']-1})"
            for ds in datasets
        ]
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels)
        ax.set_ylim(50, 96)
        ax.set_ylabel("Target Accuracy (%)")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.25, linestyle="--")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    out = FIG_DIR / "fig_reprod2_true_vs_learned_graphs.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("Saved", out)


def make_fig3_colormnist():
    with open(RES_DIR / "colormnist_6models_05.json") as f:
        data = json.load(f)
    summary = data["summary"]
    models = ["BlackBox", "CBM-Linear", "CBM-MLP", "CEM", "SCBM", "C2BM"]
    x = np.arange(len(models))

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3))

    # Panel A: i.i.d. vs OOD (fixed RGB) before intervention vs after do(number)
    ax = axes[0]
    w = 0.26
    iid_test = [summary["colormnist_iid"]["models"][m]["test_mean"] * 100 for m in models]
    ood_pre = [summary["colormnist_ood_fixed"]["models"][m]["test_mean"] * 100 for m in models]
    ood_do = [summary["colormnist_ood_fixed"]["models"][m]["do_number_mean"] * 100 for m in models]
    ood_do_std = [summary["colormnist_ood_fixed"]["models"][m]["do_number_std"] * 100 for m in models]
    ax.bar(x - w, iid_test, width=w, label="i.i.d. Test", color="#9ECAE1", edgecolor="#222", lw=0.6)
    ax.bar(x, ood_pre, width=w, label="OOD Test (pre-interv)", color="#FCBBA1", edgecolor="#222", lw=0.6)
    bars = ax.bar(x + w, ood_do, width=w, yerr=ood_do_std, capsize=3,
                  label="OOD + do(number)", color="#1D5FA7", edgecolor="#222", lw=0.6)
    for b, v, e in zip(bars, ood_do, ood_do_std):
        ax.text(b.get_x() + b.get_width() / 2, min(v + e + 2.0, 106), f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=22, ha="right")
    ax.set_ylim(0, 124)
    ax.set_ylabel("Parity Accuracy (%)")
    ax.set_title("ColorMNIST-OOD (Fixed Blue Channel)", fontweight="bold")
    ax.legend(loc="upper center", ncol=2, fontsize=7.3, frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: Repo ColorMNIST-OOD (25% blank blue bug) vs Fixed RGB under do(number)
    ax = axes[1]
    w2 = 0.34
    repo_do = [summary["colormnist_ood_repo"]["models"][m]["do_number_mean"] * 100 for m in models]
    repo_std = [summary["colormnist_ood_repo"]["models"][m]["do_number_std"] * 100 for m in models]
    ax.bar(x - w2 / 2, repo_do, width=w2, yerr=repo_std, capsize=3,
           label="Repo OOD (25% blank blue bug)", color="#E15759", edgecolor="#222", lw=0.6)
    ax.bar(x + w2 / 2, ood_do, width=w2, yerr=ood_do_std, capsize=3,
           label="Fixed RGB OOD (0% blank)", color="#1D5FA7", edgecolor="#222", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=22, ha="right")
    ax.set_ylim(0, 112)
    ax.set_ylabel("OOD Parity Acc after do(number) (%)")
    ax.set_title("Repo Bug vs. Fixed RGB: OOD do(number)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C: Spurious Causal Violation under do(color = green vs red) on OOD
    ax = axes[2]
    cm_models = ["CBM-Linear", "CBM-MLP", "CEM", "SCBM", "C2BM"]
    xc = np.arange(len(cm_models))
    sp_repo = [summary["colormnist_ood_repo"]["models"][m]["spurious_do_color_tv_mean"] for m in cm_models]
    sp_fix = [summary["colormnist_ood_fixed"]["models"][m]["spurious_do_color_tv_mean"] for m in cm_models]
    ax.bar(xc - w2 / 2, sp_repo, width=w2, label="Repo OOD", color="#F28E2B", edgecolor="#222", lw=0.6)
    b2 = ax.bar(xc + w2 / 2, sp_fix, width=w2, label="Fixed RGB OOD", color="#4E79A7", edgecolor="#222", lw=0.6)
    for b, v in zip(b2, sp_fix):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xc)
    ax.set_xticklabels(cm_models, rotation=22, ha="right")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Mean TV Shift under do(color) (MUST be 0)")
    ax.set_title("Causal Violation: Spurious do(color) Shift", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    fig.tight_layout()
    out = FIG_DIR / "fig_reprod3_colormnist_ood.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    make_fig1_bn_curves()
    make_fig2_true_vs_learned()
    make_fig3_colormnist()
