"""Generate 5 publication-grade figures for the completed gap-fill, image, and RelFG scaling results.

Outputs:
  reproduction/figures/fig_reprod4_ins_hail_and_reduced.png
  reproduction/figures/fig_reprod5_images_and_fairness.png
  extensions/figures/fig8_5bn_mp_vs_relmp_relfg_08.png
  extensions/figures/fig9_colormnist_ood_gate_ablation.png
  extensions/figures/fig10_relfg_unification_scaling.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
REPRO_RES = REPO_ROOT / "reproduction" / "results"
REPRO_FIG = REPO_ROOT / "reproduction" / "figures"
EXT_RES = REPO_ROOT / "extensions" / "results"
EXT_FIG = REPO_ROOT / "extensions" / "figures"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})


def make_fig_reprod4():
    ih = json.load(open(REPRO_RES / "ins_hail_reprod.json"))
    red = json.load(open(REPRO_RES / "reduced_08.json"))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    colors = {
        "BlackBox": "#555555",
        "CBM-Linear": "#4C72B0",
        "CBM-MLP": "#55A868",
        "CEM": "#DD8452",
        "SCBM": "#8172B3",
        "C2BM": "#C44E52",
    }

    # Panel A: Insurance & Hailfinder intervention curves (noise=0.8)
    for ax, ds, title in [
        (axes[0], "insurance", "Insurance (19 anc, noise=0.8)"),
        (axes[1], "hailfinder", "Hailfinder (43 anc, noise=0.8)"),
    ]:
        recs = [r for r in ih["records"] if r["dataset"] == ds]
        for m in ("BlackBox", "CBM-Linear", "CBM-MLP", "CEM", "SCBM", "C2BM"):
            lvls = recs[0]["models"][m]["curve_noise08"]["levels"]
            arr = np.array([r["models"][m]["curve_noise08"]["task_acc"] for r in recs]) * 100.0
            mean, std = arr.mean(0), arr.std(0)
            lw = 2.5 if m == "C2BM" else 1.5
            ls = "--" if m == "BlackBox" else "-"
            mk = "o" if (m == "SCBM" and len(lvls) < 10) else None
            ax.plot(lvls, mean, label=m, color=colors[m], lw=lw, ls=ls, marker=mk, ms=4)
            ax.fill_between(lvls, mean - std, mean + std, color=colors[m], alpha=0.12)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Intervened concept levels (nodes_true)")
        ax.set_ylabel("Task accuracy (%)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, loc="upper left")

    # Panel C: Asia* & Alarm* repo YAML vs exact paper-text subsets (noise=0.8 after all)
    ax = axes[2]
    specs = ["asia_star_repo", "asia_star_paper", "alarm_star_repo", "alarm_star_paper"]
    labels = ["Asia*\n(repo YAML)", "Asia*\n(paper text)", "Alarm*\n(repo YAML)", "Alarm*\n(paper text)"]
    m_keys = ["C2BM", "MP_shared", "MP_untied", "RelMP"]
    m_cols = ["#C44E52", "#999999", "#DD8452", "#2A7B88"]
    x = np.arange(len(specs))
    w = 0.19
    for i, (mk, mc) in enumerate(zip(m_keys, m_cols)):
        vals = [red["summary"][sp][mk]["noise08"]["after_all_mean"] * 100 for sp in specs]
        errs = [red["summary"][sp][mk]["noise08"]["after_all_std"] * 100 for sp in specs]
        ax.bar(x + (i - 1.5) * w, vals, w, yerr=errs, capsize=2.5, label=mk, color=mc, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(50, 90)
    ax.set_ylabel("Post-interv. task acc (%, noise=0.8)")
    ax.set_title("Reduced BNs: Repo YAML vs. Paper Text", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2, loc="upper right")

    fig.tight_layout()
    fig.savefig(REPRO_FIG / "fig_reprod4_ins_hail_and_reduced.png", bbox_inches="tight")
    plt.close(fig)


def make_fig_reprod5():
    cub = json.load(open(REPRO_RES / "cub_08.json"))
    cel = json.load(open(REPRO_RES / "celeba_08.json"))
    unf = json.load(open(REPRO_RES / "celeba_unfair_08.json"))

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.5))

    # Panel A: CUB_C bug audit (repo exact vs fixed alignment)
    ax = axes[0]
    m_keys = ["C2BM", "MP_shared", "MP_untied", "RelMP", "RelFG_do"]
    x = np.arange(len(m_keys))
    w = 0.35
    v_repo = [cub["variants"]["cub_repo_exact"]["summary"][m]["acc_all_mean"] * 100 for m in m_keys]
    e_repo = [cub["variants"]["cub_repo_exact"]["summary"][m]["acc_all_std"] * 100 for m in m_keys]
    v_fix = [cub["variants"]["cub_fixed_alignment"]["summary"][m]["acc_all_mean"] * 100 for m in m_keys]
    e_fix = [cub["variants"]["cub_fixed_alignment"]["summary"][m]["acc_all_std"] * 100 for m in m_keys]
    ax.bar(x - w / 2, v_repo, w, yerr=e_repo, capsize=3, label="Exact repo cub.py", color="#4C72B0", alpha=0.9)
    ax.bar(x + w / 2, v_fix, w, yerr=e_fix, capsize=3, label="Fixed alignment", color="#2A7B88", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(["C²BM", "MP\nshared", "MP\nuntied", "RelMP", "RelFG\n(do)"])
    ax.set_ylim(55, 112)
    ax.set_ylabel("Post-interv. task accuracy (%)")
    ax.set_title("CUB_C (0.8, bs=512): Repo vs. Fixed Alignment", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper left")

    # Panel B: CelebA pre vs post intervention across all 9 models
    ax = axes[1]
    c_models = ["BlackBox", "CBM-Linear", "CBM-MLP", "CEM", "C2BM", "MP_shared", "MP_untied", "RelMP", "RelFG_do"]
    c_labels = ["BB", "CBM-L", "CBM-M", "CEM", "C²BM", "MP-s", "MP-u", "RelMP", "RelFG"]
    x = np.arange(len(c_models))
    pre = [cel["summary"][m]["acc_pre_mean"] * 100 for m in c_models]
    all_ = [cel["summary"][m]["acc_all_mean"] * 100 for m in c_models]
    ax.bar(x - 0.19, pre, 0.36, label="Pre-intervention", color="#8DA0CB", alpha=0.9)
    ax.bar(x + 0.19, all_, 0.36, label="After all do()", color="#C44E52", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(c_labels, rotation=25)
    ax.set_ylim(68, 85.5)
    ax.set_ylabel("Task accuracy (%)")
    ax.set_title("CelebA (0.8, bs=512): Pre vs. Post-Interv.", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper left", ncol=2)

    # Panel C: CelebA-unfair Section 5.3 Fairness CaCE before vs after do(Qualified=1)
    ax = axes[2]
    f_models = ["CBM-Linear", "CBM-MLP", "CEM", "C2BM", "MP_shared", "MP_untied", "RelMP", "RelFG_do"]
    f_labels = ["CBM-L", "CBM-M", "CEM", "C²BM", "MP-s", "MP-u", "RelMP", "RelFG"]
    x = np.arange(len(f_models))
    cb = [unf["summary"][m]["cace_before_mean"] for m in f_models]
    ca = [unf["summary"][m]["cace_after_mean"] for m in f_models]
    ax.bar(x - 0.19, cb, 0.36, label="CaCE(Att) before do(Q=1)", color="#DD8452", alpha=0.85)
    ax.bar(x + 0.19, ca, 0.36, label="CaCE(Att) after do(Q=1) [ideal=0]", color="#2A7B88", alpha=0.95)
    for idx, val in enumerate(ca):
        if val < 1e-4:
            ax.text(idx + 0.19, 0.006, "0.000", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1A5F6A")
    ax.set_xticks(x)
    ax.set_xticklabels(f_labels, rotation=25)
    ax.set_ylim(0, 0.32)
    ax.set_ylabel("|CaCE(Attractive → Hired)|")
    ax.set_title("CelebA-unfair: Exact Causal Debiasing", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    fig.savefig(REPRO_FIG / "fig_reprod5_images_and_fairness.png", bbox_inches="tight")
    plt.close(fig)


def make_fig8_5bn():
    d = json.load(open(EXT_RES / "new_runs" / "bn_mp_08.json"))
    bns = ["asia", "sachs", "insurance", "alarm", "hailfinder"]
    bn_labels = ["Asia\n(8n)", "Sachs\n(11n)", "Insurance\n(27n)", "Alarm\n(37n)", "Hailfinder\n(56n)"]
    models = ["C2BM", "MP_shared", "MP_untied", "RelMP", "RelFG_do"]
    m_labels = ["C²BM (paper)", "MP shared", "MP untied", "RelMP", "RelFG (do)"]
    cols = ["#C44E52", "#999999", "#DD8452", "#2A7B88", "#1F4E79"]

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=True)
    x = np.arange(len(bns))
    w = 0.16

    # Top: post-intervention accuracy at noise=0.8
    ax = axes[0]
    for i, (m, ml, c) in enumerate(zip(models, m_labels, cols)):
        vals = [d["summary"][b][m]["noise08"]["after_all_mean"] * 100 for b in bns]
        errs = [d["summary"][b][m]["noise08"]["after_all_std"] * 100 for b in bns]
        ax.bar(x + (i - 2) * w, vals, w, yerr=errs, capsize=2.5, label=ml, color=c, alpha=0.92)
    ax.set_ylim(58, 104)
    ax.set_ylabel("Task acc. after all do() (%)\n[noise=0.8, interv_prob=0.8]")
    ax.set_title("All 5 BNs at Exact Paper Sweep (intervention_prob=0.8): Accuracy & Causal Sensitivity", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=5, loc="upper left")

    # Bottom: parent -> child sensitivity
    ax = axes[1]
    for i, (m, ml, c) in enumerate(zip(models, m_labels, cols)):
        vals = [d["summary"][b][m]["sens_edge_mean"] for b in bns]
        ax.bar(x + (i - 2) * w, vals, w, label=ml, color=c, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(bn_labels)
    ax.set_ylim(0, 0.54)
    ax.set_ylabel("Mean parent→child\nintervention sensitivity (TV)")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(EXT_FIG / "fig8_5bn_mp_vs_relmp_relfg_08.png", bbox_inches="tight")
    plt.close(fig)


def make_fig9_cm_ood():
    cm08 = json.load(open(REPRO_RES / "colormnist_08.json"))
    ab = json.load(open(EXT_RES / "new_runs" / "colormnist_ood_ablation.json"))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    entries = [
        ("MP\nshared", cm08["summary"]["colormnist_iid"]["MP_shared"]["test_acc_pre_mean"] * 100,
         cm08["summary"]["colormnist_ood_fixed"]["MP_shared"]["test_do_number_acc_mean"] * 100,
         cm08["summary"]["colormnist_ood_fixed"]["MP_shared"]["test_do_number_acc_std"] * 100, "#999999"),
        ("RelMP\n(gate)", cm08["summary"]["colormnist_iid"]["RelMP"]["test_acc_pre_mean"] * 100,
         cm08["summary"]["colormnist_ood_fixed"]["RelMP"]["test_do_number_acc_mean"] * 100,
         cm08["summary"]["colormnist_ood_fixed"]["RelMP"]["test_do_number_acc_std"] * 100, "#DD8452"),
        ("RelMP\n(exo=0.5)", ab["summary"]["colormnist_iid"]["RelMP_exodrop05"]["test_acc_pre_mean"] * 100,
         ab["summary"]["colormnist_ood_fixed"]["RelMP_exodrop05"]["test_do_number_acc_mean"] * 100,
         ab["summary"]["colormnist_ood_fixed"]["RelMP_exodrop05"]["test_do_number_acc_std"] * 100, "#4C72B0"),
        ("C²BM\n(paper)", cm08["summary"]["colormnist_iid"]["C2BM"]["test_acc_pre_mean"] * 100,
         cm08["summary"]["colormnist_ood_fixed"]["C2BM"]["test_do_number_acc_mean"] * 100,
         cm08["summary"]["colormnist_ood_fixed"]["C2BM"]["test_do_number_acc_std"] * 100, "#C44E52"),
        ("RelMP\n(no gate)", ab["summary"]["colormnist_iid"]["RelMP_nogate"]["test_acc_pre_mean"] * 100,
         ab["summary"]["colormnist_ood_fixed"]["RelMP_nogate"]["test_do_number_acc_mean"] * 100,
         ab["summary"]["colormnist_ood_fixed"]["RelMP_nogate"]["test_do_number_acc_std"] * 100, "#2A7B88"),
        ("RelFG\n(no gate)", ab["summary"]["colormnist_iid"]["RelFG_nogate"]["test_acc_pre_mean"] * 100,
         ab["summary"]["colormnist_ood_fixed"]["RelFG_nogate"]["test_do_number_acc_mean"] * 100,
         ab["summary"]["colormnist_ood_fixed"]["RelFG_nogate"]["test_do_number_acc_std"] * 100, "#1F4E79"),
    ]
    x = np.arange(len(entries))
    labels = [e[0] for e in entries]
    cols = [e[4] for e in entries]

    ax = axes[0]
    ax.bar(x, [e[1] for e in entries], 0.62, color=cols, alpha=0.9)
    ax.axhline(94.18, color="black", ls="--", lw=1.2, label="Paper Table 1 (94.18%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(90, 97.2)
    ax.set_ylabel("Pre-interv. test accuracy (%)")
    ax.set_title("ColorMNIST i.i.d. (Blue Fixed, 0.8)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1]
    vals = [e[2] for e in entries]
    errs = [e[3] for e in entries]
    ax.bar(x, vals, 0.62, yerr=errs, capsize=3.5, color=cols, alpha=0.92)
    for i, v in enumerate(vals):
        ax.text(i, min(v + (errs[i] if errs[i] > 0 else 0) + 1.8, 102), f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 113)
    ax.set_ylabel("OOD test accuracy under do(number) (%)")
    ax.set_title("ColorMNIST-OOD: Exogenous Leakage & Gate Control", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(EXT_FIG / "fig9_colormnist_ood_gate_ablation.png", bbox_inches="tight")
    plt.close(fig)


def make_fig10_relfg_unification():
    gr = json.load(open(EXT_RES / "new_runs" / "relfg_gate_reg.json"))
    sa = json.load(open(EXT_RES / "new_runs" / "relfg_sachs.json"))
    al = json.load(open(EXT_RES / "new_runs" / "relfg_alarm.json"))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

    # Panel A: ctxflip lambda=1 (accuracy after do(A))
    ax = axes[0]
    keys = ["exact_bayes", "RelFG_lg0.0", "RelFG_lg0.05", "RelFG_lg0.2", "FG_nogate"]
    lbls = ["Exact\nBayes", "RelFG\n(λg=0)", "RelFG\n(λg=0.05)", "RelFG\n(λg=0.2)", "FG-nogate\n(Gemini)"]
    cols = ["#333333", "#1F4E79", "#2A7B88", "#4C72B0", "#C44E52"]
    vals = [gr["ctxflip_summary"][k]["acc_B_doA"]["mean"] * 100 for k in keys]
    errs = [gr["ctxflip_summary"][k]["acc_B_doA"]["std"] * 100 for k in keys]
    ax.bar(np.arange(len(keys)), vals, 0.6, yerr=errs, capsize=3, color=cols, alpha=0.92)
    ax.axhline(50.0, color="#C44E52", ls=":", lw=1.2, label="Chance (50%)")
    ax.set_xticks(np.arange(len(keys)))
    ax.set_xticklabels(lbls)
    ax.set_ylim(40, 82)
    ax.set_ylabel("Accuracy on B after do(A) (%)")
    ax.set_title("Context-Flip (λ=1): Gate Required", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper right")

    # Panel B: Asia diagnostic & explaining-away TV vs exact Bayes
    ax = axes[1]
    q_keys = ["tv_obs_xray1", "tv_obs_xray1_do_bronc0", "tv_lung_either1"]
    q_lbls = ["obs(xray=1)", "obs(xray=1)\n+do(bronc=0)", "lung |\nobs(either=1)"]
    x = np.arange(len(q_keys))
    w = 0.25
    # Include forward reference from origin/RelFG tabelle.md (RelFG-forward: 0.179, 0.303, 0.733)
    v_fg = [gr["asia_summary"]["FG_nogate"][k]["mean"] for k in q_keys]
    v_rfg = [gr["asia_summary"]["RelFG_lg0.0"][k]["mean"] for k in q_keys]
    v_fwd = [0.179, 0.303, 0.733]
    ax.bar(x - w, v_fg, w, label="FG-nogate", color="#4C72B0", alpha=0.9)
    ax.bar(x, v_rfg, w, label="RelFG (unified)", color="#1F4E79", alpha=0.95)
    ax.bar(x + w, v_fwd, w, label="Forward (RelMP/C²BM)", color="#C44E52", alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(q_lbls)
    ax.set_ylim(0, 0.82)
    ax.set_ylabel("Mean TV distance to Exact Bayes ↓")
    ax.set_title("Asia (x_roots): Diagnosis & Explaining Away", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper left")

    # Panel C: Scaling RelFG-BP to Sachs (11n) & Alarm (37n) — diagnostic obs(non-ancestors) gain
    ax = axes[2]
    b_lbls = ["Sachs (11n)\n5 non-ancestors", "Alarm (37n)\n13 ICU monitors"]
    x = np.arange(len(b_lbls))
    w = 0.23
    m_list = [
        ("FG_nogate_BP", "FG-nogate-BP", "#4C72B0"),
        ("RelFG_BP_lg005", "RelFG-BP (λg=0.05)", "#1F4E79"),
        ("RelFG_forward", "RelFG-forward (RelMP)", "#C44E52"),
    ]
    for i, (mk, ml, mc) in enumerate(m_list):
        vals = [sa["summary"][mk]["obs_gain"]["mean"] * 100, al["summary"][mk]["obs_gain"]["mean"] * 100]
        errs = [sa["summary"][mk]["obs_gain"]["std"] * 100, al["summary"][mk]["obs_gain"]["std"] * 100]
        ax.bar(x + (i - 1) * w, vals, w, yerr=errs, capsize=3, label=ml, color=mc, alpha=0.92)
        if mk == "RelFG_forward":
            for xi in x:
                ax.text(xi + (i - 1) * w, 0.12, "+0.00", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#A02020")
    ax.set_xticks(x)
    ax.set_xticklabels(b_lbls)
    ax.set_ylim(0, 6.2)
    ax.set_ylabel("Diagnostic obs(non-anc) gain (+pp)")
    ax.set_title("Scaling RelFG-BP: Sachs & 37-Node Alarm\n(spurious do(non-anc) TV = 0.00000)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(EXT_FIG / "fig10_relfg_unification_scaling.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig_reprod4()
    make_fig_reprod5()
    make_fig8_5bn()
    make_fig9_cm_ood()
    make_fig10_relfg_unification()
    print("Generated all 5 new figures cleanly.")
