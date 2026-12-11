"""Generate publication-quality figures from Phase 1 (Asia), Phase 2 (Alarm),
and Phase 3 (Active Observation) results."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

EXT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = EXT_DIR / "models"
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))
RES_DIR = EXT_DIR / "results" / "factor_graph"
FIG_DIR = EXT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 200,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def plot_asia_obs_vs_do():
    p1c = RES_DIR / "asia" / "stage_1c_cbm.json"
    if not p1c.exists():
        return
    seeds = json.load(open(p1c))["per_seed"]

    models = [
        "Exact Bayes",
        "RelFactor + ExactAE",
        "FactorGraph-CBM (Neural Unary)",
        "C2BM",
        "C2BM-RelMP",
        "SCBM",
    ]
    short_labels = [
        "Exact Bayes\n(reference)",
        "RelFactor\n+ ExactAE",
        "FactorGraph\nCBM (ours)",
        "C2BM",
        "C2BM-RelMP",
        "SCBM",
    ]

    obs_shift = [np.mean([s["x_roots_xray_contrast"][m]["self_shift_obs_xray1"] for s in seeds]) for m in models]
    do_shift = [np.mean([s["x_roots_xray_contrast"][m]["self_shift_do_xray1"] for s in seeds]) for m in models]

    q_keys = ["obs_xray1", "do_xray1", "do_bronc0", "obs_xray1_do_bronc0"]
    q_labels = ["obs(xray=1)", "do(xray=1)", "do(bronc=0)", "obs(X=1)+do(B=0)"]
    tv_mat = np.zeros((len(models) - 1, len(q_keys)))
    for i, m in enumerate(models[1:]):
        for j, q in enumerate(q_keys):
            tv_mat[i, j] = np.mean([s["x_roots_queries"][q][m]["mean_tv_to_exact"] for s in seeds])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    x = np.arange(len(models))
    w = 0.36
    ax1.bar(x - w / 2, obs_shift, w, label="obs(xray=1) — SHOULD move", color="#2370cd")
    ax1.bar(x + w / 2, do_shift, w, label="do(xray=1) — MUST be 0", color="#e05a2b")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=8.5)
    ax1.set_ylabel("Mean TV shift in P(dysp | x_roots)")
    ax1.set_title("Asia (x_roots): Diagnostic obs vs. Causal do on X-ray")
    ax1.legend(frameon=False, loc="upper right")
    ax1.grid(axis="y", alpha=0.25)

    x2 = np.arange(len(q_keys))
    colors = ["#1b9e77", "#2370cd", "#e6ab02", "#7570b3", "#d95f02"]
    w2 = 0.15
    for i, m in enumerate(models[1:]):
        offset = (i - 2) * w2
        ax2.bar(x2 + offset, tv_mat[i], w2, label=short_labels[i + 1].replace("\n", " "), color=colors[i])
    ax2.set_xticks(x2)
    ax2.set_xticklabels(q_labels, fontsize=8.8)
    ax2.set_ylabel("Mean TV error to Exact Bayes posterior (lower is better)")
    ax2.set_title("Asia (x_roots): Posterior Error vs. Exact Continuous Bayes")
    ax2.legend(frameon=False, loc="upper left", fontsize=8)
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_asia_obs_vs_do_cbm.png", dpi=200)
    plt.close(fig)


def plot_alarm_low_data():
    p2a = RES_DIR / "alarm" / "part_2a_low_data.json"
    if not p2a.exists():
        return
    recs = json.load(open(p2a))["records"]
    Ns = sorted(set(r["N"] for r in recs))
    models = [
        ("MLE-CPT", "#999999", "--", "o"),
        ("Smoothed-CPT (Unif)", "#e6ab02", "-.", "s"),
        ("Smoothed-CPT (Marg)", "#d95f02", "-", "^"),
        ("UnsharedNeural", "#7570b3", "--", "D"),
        ("RelFactor (8b)", "#2370cd", "-", "o"),
        ("RelFactor-Prior CPT", "#1b9e77", "-", "v"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.5))
    panels = [
        ("local", "row_tv_unseen", "Unseen Parent Configs (count = 0)", "Mean CPT Row TV Error"),
        ("local", "row_tv_rare", "Rare Parent Configs (1 <= count <= 5)", "Mean CPT Row TV Error"),
        ("queries", "do_ancestor", "Exact-VE Query: do(Ancestors -> BP)", "Mean TV Error to True Alarm BN"),
    ]
    for ax, (sec, key, title, ylabel) in zip(axes, panels):
        for m, col, ls, mk in models:
            means, stds = [], []
            for N in Ns:
                vals = [r[sec][m][key] for r in recs if r["N"] == N and not np.isnan(r[sec][m][key])]
                means.append(np.mean(vals) if vals else np.nan)
                stds.append(np.std(vals) if vals else np.nan)
            means = np.array(means)
            stds = np.array(stds)
            ax.plot(Ns, means, label=m, color=col, linestyle=ls, marker=mk, linewidth=1.8, markersize=5)
            ax.fill_between(Ns, means - stds, means + stds, color=col, alpha=0.09)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(mticker.FixedLocator(Ns))
        ax.xaxis.set_major_formatter(mticker.FixedFormatter([str(n) for n in Ns]))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_xlabel("Training samples N (log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.01))
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(FIG_DIR / "fig2_alarm_low_data_mechanisms.png", dpi=200)
    plt.close(fig)


def plot_alarm_inference_and_active():
    p2b = RES_DIR / "alarm" / "part_2b_inference.json"
    p3 = RES_DIR / "alarm" / "part_3_active.json"
    if not (p2b.exists() and p3.exists()):
        return

    inf_seeds = json.load(open(p2b))["per_seed"]
    act = json.load(open(p3))["alarm"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3))

    Ts = [5, 10, 20]
    for qtype, col, label in [
        ("obs_dropped", "#2370cd", "obs(dropped ICU)"),
        ("do_ancestor", "#1b9e77", "do(ancestors)"),
        ("mixed", "#d95f02", "mixed obs+do"),
    ]:
        ord_tv = [np.mean([s["inference"][f"Damped BP (T={T})"]["tv_to_ve"][qtype] for s in inf_seeds]) for T in Ts]
        lrn_tv = [np.mean([s["inference"][f"Learned BPNN (T={T})"]["tv_to_ve"][qtype] for s in inf_seeds]) for T in Ts]
        ax1.plot(Ts, ord_tv, color=col, linestyle="--", marker="o", label=f"Damped BP — {label}")
        ax1.plot(Ts, lrn_tv, color=col, linestyle="-", marker="s", label=f"Learned BPNN — {label}")
    ax1.set_xticks(Ts)
    ax1.set_xlabel("Message-passing iterations T")
    ax1.set_ylabel("Mean TV error vs. Exact VE (same factors)")
    ax1.set_title("Alarm (Loopy, 37 nodes): Damped BP vs. Learned BPNN")
    ax1.legend(frameon=False, fontsize=8.0, loc="upper right")
    ax1.grid(True, alpha=0.25)

    xs = np.arange(act["steps"] + 1)
    pol_styles = [
        ("active_obs_eig", "Active Observation (EIG, full graph)", "#2370cd", "-", "o"),
        ("active_do_sens", "Active do-Sensitivity (ancestors only)", "#d95f02", "--", "s"),
        ("static_topo_anc", "Static Topological (C2BM nodes_true)", "#7570b3", "-.", "^"),
        ("random", "Random concept order", "#999999", ":", "x"),
    ]
    for pol, lbl, col, ls, mk in pol_styles:
        ax2.plot(xs, 100.0 * np.array(act["acc_curves"][pol]), label=lbl, color=col, linestyle=ls, marker=mk, linewidth=1.8)
    ax2.set_xlabel("Number of observed concepts k")
    ax2.set_ylabel("Target BP accuracy (%)")
    ax2.set_title("Alarm: Active Observation vs. do-Sensitivity & Topological")
    ax2.legend(frameon=False, fontsize=8.0, loc="center right")
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_alarm_bp_and_active.png", dpi=200)
    plt.close(fig)


def plot_alarm_cbm_contrast():
    p2c = RES_DIR / "alarm" / "part_2c_cbm_contrast.json"
    if not p2c.exists():
        return
    seeds = json.load(open(p2c))["per_seed"]
    models = ["FactorGraph-CBM (RelFactor)", "C2BM", "C2BM-RelMP", "SCBM"]
    labels = ["FactorGraph-CBM\n(ours)", "C2BM", "C2BM-RelMP", "SCBM"]

    gain_obs = [np.mean([s["models"][m]["gain_obs_dropped_icu"] for s in seeds]) * 100 for m in models]
    spur_do = [np.mean([s["models"][m]["spurious_shift_do_dropped_icu"] for s in seeds]) for m in models]
    acc_pa = [np.mean([s["models"][m]["acc_do_bp_parents"] for s in seeds]) * 100 for m in models]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.0))
    colors = ["#2370cd", "#e6ab02", "#7570b3", "#d95f02"]
    x = np.arange(len(models))

    ax1.bar(x, gain_obs, color=colors, width=0.58)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("BP accuracy gain (percentage points)")
    ax1.set_title("Diagnostic Gain: obs(6 Dropped ICU Sensors)")
    ax1.grid(axis="y", alpha=0.25)
    for i, v in enumerate(gain_obs):
        ax1.text(i, v + 0.18, f"{v:+.2f} pp", ha="center", va="bottom", fontsize=8.5)
    ax1.set_ylim(0, max(gain_obs) + 1.3)

    ax2.bar(x, spur_do, color=colors, width=0.58)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Spurious TV shift (MUST be 0.000)")
    ax2.set_title("Causal Violation: do(CVP=LOW, HRBP=LOW)")
    ax2.grid(axis="y", alpha=0.25)
    for i, v in enumerate(spur_do):
        ax2.text(i, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_ylim(0, max(spur_do) + 0.025)

    ax3.bar(x, acc_pa, color=colors, width=0.58)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8.5)
    ax3.set_ylabel("BP accuracy (%)")
    ax3.set_title("Interventional Accuracy: do(CO, TPR)")
    ax3.grid(axis="y", alpha=0.25)
    for i, v in enumerate(acc_pa):
        ax3.text(i, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax3.set_ylim(0, 95)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_alarm_cbm_contrast.png", dpi=200)
    plt.close(fig)


def plot_matched_alarm_and_sachs():
    pa = RES_DIR / "phase4" / "exp_a_matched_alarm.json"
    pc2 = RES_DIR / "phase4" / "exp_c2_sachs.json"
    if not (pa.exists() and pc2.exists()):
        return

    recs = json.load(open(pa))["records"]
    s_seeds = json.load(open(pc2))["per_seed"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.3))

    # Panel A: Matched Alarm N=500 (Identical Frozen Sensor Encoder) — obsICU vs Mixed vs RareDo
    sub500 = [r for r in recs if r["N"] == 500]
    models_a = ["Smoothed-CPT (Unif)", "Smoothed-CPT (Marg)", "UnsharedNeural", "RelFactor (8b)", "RelFactor-Prior CPT"]
    short_a = ["Sm-Unif", "Sm-Marg", "Unshared", "RelFactor", "RelF-Prior"]
    cols_a = ["#e6ab02", "#d95f02", "#7570b3", "#2370cd", "#1b9e77"]

    metrics = [("tv_obs_icu_to_oracle", "obs(6 ICU)"), ("tv_mixed_to_oracle", "obs(ICU)+do(anc)"), ("tv_rare_do_to_oracle", "rare-config do()")]
    x = np.arange(len(metrics))
    w = 0.15
    for i, (m, sl, col) in enumerate(zip(models_a, short_a, cols_a)):
        vals = [np.nanmean([r["frozen_encoder"][m][k] for r in sub500]) for k, _ in metrics]
        ax1.bar(x + (i - 2) * w, vals, w, label=sl, color=col)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in metrics], fontsize=8.5)
    ax1.set_ylabel("Mean TV error vs. Oracle + same encoder")
    ax1.set_title("Matched Alarm (N=500, Same Sensor Encoder)")
    ax1.legend(frameon=False, fontsize=7.6, loc="upper left")
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Matched Alarm N=7000 — RareDo TV vs Routine obsICU TV
    sub7k = [r for r in recs if r["N"] == 7000]
    metrics2 = [("tv_obs_icu_to_oracle", "obs(6 ICU)"), ("tv_mixed_to_oracle", "obs(ICU)+do(anc)"), ("tv_rare_do_to_oracle", "rare-config do()")]
    x2 = np.arange(len(metrics2))
    for i, (m, sl, col) in enumerate(zip(models_a, short_a, cols_a)):
        vals = [np.nanmean([r["frozen_encoder"][m][k] for r in sub7k]) for k, _ in metrics2]
        ax2.bar(x2 + (i - 2) * w, vals, w, label=sl, color=col)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in metrics2], fontsize=8.5)
    ax2.set_ylabel("Mean TV error vs. Oracle + same encoder")
    ax2.set_title("Matched Alarm (N=7000, Same Sensor Encoder)")
    ax2.grid(axis="y", alpha=0.25)

    # Panel C: Sachs 3rd-BN Validation (obs Jnk,P38 vs spurious do Jnk,P38)
    s_models = ["FactorGraph-CBM (RelFactor)", "FactorGraph-CBM (Smoothed)", "C2BM", "C2BM-RelMP", "SCBM"]
    s_labels = ["FG-CBM\n(RelF)", "FG-CBM\n(Sm)", "C2BM", "C2BM-\nRelMP", "SCBM"]
    tv_obs = [np.mean([s["models"][m]["tv_obs_to_oracle"] for s in s_seeds]) for m in s_models]
    spur_do = [np.mean([s["models"][m]["spurious_shift_do_jnk_p38"] for s in s_seeds]) for m in s_models]
    x3 = np.arange(len(s_models))
    w3 = 0.36
    ax3.bar(x3 - w3 / 2, tv_obs, w3, label="TV err on obs(Jnk, P38)", color="#2370cd")
    ax3.bar(x3 + w3 / 2, spur_do, w3, label="Spurious shift on do(Jnk, P38)", color="#e05a2b")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(s_labels, fontsize=8.3)
    ax3.set_ylabel("TV error / shift (lower is better)")
    ax3.set_title("Sachs (3rd BN, 5 seeds): Dropped Jnk & P38")
    ax3.legend(frameon=False, fontsize=7.8, loc="upper left")
    ax3.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_matched_alarm_and_sachs.png", dpi=200)
    plt.close(fig)


def plot_fair_bp_and_bedside_active():
    pb = RES_DIR / "phase4" / "exp_b_fair_bp.json"
    pc1 = RES_DIR / "phase4" / "exp_c1_bedside_active.json"
    if not (pb.exists() and pc1.exists()):
        return

    b_seeds = json.load(open(pb))["per_seed"]
    c1 = json.load(open(pc1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3))

    # Panel A: Fair Val-Tuned Scalar BP vs Learned BPNN on Fresh Alarm Queries
    Ts = [5, 10, 20]
    engs = [
        ("Damped BP (gamma=0.5)", "#999999", "--", "o"),
        ("Learned BPNN (per-edge)", "#d95f02", "-", "s"),
        ("Scalar BP (val-NLL tuned)", "#2370cd", "-", "^"),
        ("Scalar BP (val-VE tuned)", "#1b9e77", "-.", "D"),
    ]
    for ename, col, ls, mk in engs:
        means = [np.mean([s["by_T"][str(T)]["test_tv"][ename]["mean_all"] for s in b_seeds]) for T in Ts]
        stds = [np.std([s["by_T"][str(T)]["test_tv"][ename]["mean_all"] for s in b_seeds]) for T in Ts]
        means, stds = np.array(means), np.array(stds)
        ax1.plot(Ts, means, label=ename, color=col, linestyle=ls, marker=mk, linewidth=1.9)
        ax1.fill_between(Ts, np.maximum(means - stds, 0), means + stds, color=col, alpha=0.10)
    ax1.set_xticks(Ts)
    ax1.set_xlabel("Message-passing iterations T")
    ax1.set_ylabel("Mean TV error vs. Exact VE (fresh queries)")
    ax1.set_title("Alarm: Val-Tuned Scalar BP vs. Per-Edge Learned BPNN")
    ax1.legend(frameon=False, fontsize=8.2, loc="upper right")
    ax1.grid(True, alpha=0.25)

    # Panel B: Learned-Model Bedside-Sensors-Only Active Observation on Alarm
    xs = np.arange(c1["steps"] + 1)
    pols = [
        ("active_obs_eig", "Active Observation EIG (70% dropped ICU)", "#2370cd", "-", "o"),
        ("active_do_sens", "Active do-Sensitivity (0% dropped ICU)", "#d95f02", "--", "s"),
        ("static_topo_anc_only", "Static Topological (ancestors only)", "#7570b3", "-.", "^"),
        ("random", "Random bedside monitor order", "#999999", ":", "x"),
    ]
    for pol, lbl, col, ls, mk in pols:
        arr = np.array([s["acc_curves"][pol] for s in c1["per_seed"]]) * 100.0
        m, sd = arr.mean(axis=0), arr.std(axis=0)
        ax2.plot(xs, m, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=1.9)
        ax2.fill_between(xs, m - sd, m + sd, color=col, alpha=0.08)
    ax2.set_xlabel("Number of bedside monitors queried k")
    ax2.set_ylabel("Target BP accuracy (%)")
    ax2.set_title("Alarm (Learned Model): Bedside-Sensors-Only Active Querying")
    ax2.legend(frameon=False, fontsize=8.0, loc="lower right")
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_fair_bp_and_bedside_active.png", dpi=200)
    plt.close(fig)


def plot_basis_interpretability():
    pd = RES_DIR / "phase4" / "exp_d_basis_interpretability.json"
    if not pd.exists():
        return
    d = json.load(open(pd))
    edges = d["edges"]
    sens = d["edge_sens"]
    alpha = np.array(d["alpha"])

    # Identify non-ancestors of BP on Alarm
    from bn_exact import load_benchmark_bn
    bn = load_benchmark_bn("alarm")
    non_anc = set(bn.non_ancestors("BP"))

    # Sort top 16 edges by causal sensitivity
    order = sorted(range(len(edges)), key=lambda i: -sens[edges[i]])[:16]
    top_edges = [edges[i] for i in order]
    top_sens = [sens[e] for e in top_edges]
    is_dropped = [e.split(" -> ")[1] in non_anc for e in top_edges]
    top_alpha = alpha[order]
    # Normalize each row for clean visualization
    row_max = np.max(np.abs(top_alpha), axis=1, keepdims=True) + 1e-8
    top_alpha_norm = top_alpha / row_max

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), gridspec_kw={"width_ratios": [1.15, 1.0]})

    y = np.arange(len(top_edges))[::-1]
    bar_cols = ["#e05a2b" if dr else "#2370cd" for dr in is_dropped]
    ax1.barh(y, top_sens, color=bar_cols, height=0.72)
    ax1.set_yticks(y)
    ax1.set_yticklabels(top_edges, fontsize=8.2)
    ax1.set_xlabel("Learned causal sensitivity (mean pairwise TV)")
    ax1.set_title("Top-16 Strongest Alarm Edges (Orange = Dropped by C2BM/RelMP)")
    ax1.grid(axis="x", alpha=0.25)
    ax1.set_xlim(0, 1.06)

    im = ax2.imshow(top_alpha_norm, aspect="auto", cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax2.set_yticks(np.arange(len(top_edges)))
    ax2.set_yticklabels(top_edges, fontsize=8.0)
    ax2.set_xticks(np.arange(top_alpha.shape[1]))
    ax2.set_xticklabels([f"B{b+1}" for b in range(top_alpha.shape[1])], fontsize=8.5)
    ax2.set_xlabel("Shared R-GCN basis index")
    ax2.set_title("Normalized Edge Coefficients in Shared Basis Space")
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Normalized alpha_{ji,b}")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig7_basis_interpretability.png", dpi=200)
    plt.close(fig)


def main():
    plot_asia_obs_vs_do()
    plot_alarm_low_data()
    plot_alarm_inference_and_active()
    plot_alarm_cbm_contrast()
    plot_matched_alarm_and_sachs()
    plot_fair_bp_and_bedside_active()
    plot_basis_interpretability()
    print("Generated all 7 figures cleanly in", FIG_DIR)


if __name__ == "__main__":
    main()
