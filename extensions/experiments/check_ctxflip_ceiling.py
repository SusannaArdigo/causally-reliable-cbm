"""Sanity check on the ctxflip context-dependent mechanism test from docs_claude.

Measures how accurately the hidden binary context C can actually be recovered from
the noisy train-only autoencoder embedding x (noise=0.5) using:
  1. Exact Bayes optimal classifier given x (enumerating all 2^3 = 8 root states!),
  2. Logistic regression and 2-layer MLP probes trained on x_train -> C.

This directly answers whether the ~70% ceiling (vs. 90% oracle) reported for C2BM
and RelMP on ctxflip (lambda=1) is caused by architecture or by noise in x.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_EXT_MODELS = str(_Path(__file__).resolve().parents[1] / "models")
if _EXT_MODELS not in _sys.path:
    _sys.path.insert(0, _EXT_MODELS)

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from bn_exact import CausalBN
from cbm_baselines import TrainOnlyAutoencoderBundle


def build_ctxflip_bn(lam: float = 1.0) -> CausalBN:
    """Exact replica of _ctxflip_model from docs_claude/esperimenti_causalmp/run_causalmp.py."""
    nodes = ["C", "A", "E", "B", "F", "G", "Y"]
    cards = {n: 2 for n in nodes}
    snames = {n: ["0", "1"] for n in nodes}
    parents = {
        "C": [], "A": [], "E": [],
        "B": ["C", "A"],
        "F": ["E"],
        "G": ["B"],
        "Y": ["G", "F"],
    }
    # P(B=1 | C=1, A=1)=0.9, P(B=1 | C=1, A=0)=0.1; C=0 mixes with flip by lam
    p_b1_c1 = np.array([0.1, 0.9])
    p_b1_c0 = (1.0 - lam) * p_b1_c1 + lam * (1.0 - p_b1_c1)
    cpt_B = np.zeros((2, 2, 2))
    for a in (0, 1):
        cpt_B[0, a] = [1.0 - p_b1_c0[a], p_b1_c0[a]]
        cpt_B[1, a] = [1.0 - p_b1_c1[a], p_b1_c1[a]]
    cpt_F = np.array([[0.8, 0.2], [0.2, 0.8]])
    cpt_G = np.array([[0.85, 0.15], [0.15, 0.85]])
    cpt_Y = np.zeros((2, 2, 2))
    cpt_Y[0, 0] = [0.9, 0.1]
    cpt_Y[0, 1] = [0.5, 0.5]
    cpt_Y[1, 0] = [0.5, 0.5]
    cpt_Y[1, 1] = [0.1, 0.9]
    cpts = {
        "C": np.array([0.5, 0.5]),
        "A": np.array([0.5, 0.5]),
        "E": np.array([0.5, 0.5]),
        "B": cpt_B,
        "F": cpt_F,
        "G": cpt_G,
        "Y": cpt_Y,
    }
    return CausalBN("ctxflip", nodes, "Y", cards, snames, parents, cpts)


def main():
    bn = build_ctxflip_bn(lam=1.0)
    states, _ = bn.enumerate_joint()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    idx = bn.node_to_idx

    rows = []
    for seed in (1, 2, 3, 4, 5):
        full = bn.sample(10000, seed=seed * 100 + 3)
        tr, va, te = full[:7000], full[7000:8000], full[8000:]

        # Match run_causalmp.py x_roots (encodes C, A, E with noise=0.5, latent_dim=32)
        ae = TrainOnlyAutoencoderBundle(
            bn, selected_vars=["C", "A", "E"], latent_dim=32, noise_level=0.5,
            epochs=800, seed=seed, device=device
        ).fit(tr)
        x_tr = ae.encode(tr, seed=seed * 10 + 1)
        x_te = ae.encode(te, seed=seed * 10 + 3)

        c_tr, c_te = tr[:, idx["C"]], te[:, idx["C"]]
        a_te, b_te = te[:, idx["A"]], te[:, idx["B"]]

        # Exact Bayes posterior of C given x_te, and exact Bayes of B given (x_te, do(A=true))!
        ll = ae.exact_log_likelihood(x_te, states)
        p_c_exact = bn.query_exact_with_joint_loglik("C", states, ll)
        c_acc_bayes = float((p_c_exact.argmax(1) == c_te).mean())

        # Exact Bayes accuracy of B given (x_te, do(A = true A))
        p_b_given_x_doA = np.zeros((len(te), 2))
        for av in (0, 1):
            m = a_te == av
            p_b_given_x_doA[m] = bn.query_exact_with_joint_loglik("B", states, ll[m], do={"A": av})
        b_acc_bayes = float((p_b_given_x_doA.argmax(1) == b_te).mean())

        # Exact Bayes causal effect of do(A=1) - do(A=0) given x_te, split by true context C
        p_b_do1 = bn.query_exact_with_joint_loglik("B", states, ll, do={"A": 1})[:, 1]
        p_b_do0 = bn.query_exact_with_joint_loglik("B", states, ll, do={"A": 0})[:, 1]
        eff = p_b_do1 - p_b_do0
        eff_c0 = float(eff[c_te == 0].mean())
        eff_c1 = float(eff[c_te == 1].mean())

        # Linear and MLP probes on x -> C
        lr_clf = LogisticRegression(max_iter=1000).fit(x_tr, c_tr)
        mlp_clf = MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=seed).fit(x_tr, c_tr)
        rows.append({
            "seed": seed,
            "C_acc_exact_bayes": c_acc_bayes,
            "C_acc_logreg": float(lr_clf.score(x_te, c_te)),
            "C_acc_mlp": float(mlp_clf.score(x_te, c_te)),
            "B_acc_after_doA_exact_bayes_given_x": b_acc_bayes,
            "B_effect_C0_exact_bayes_given_x": eff_c0,
            "B_effect_C1_exact_bayes_given_x": eff_c1,
        })

    out_dir = Path(__file__).resolve().parents[1] / "results" / "factor_graph"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "ctxflip_ceiling_check.json", "w") as f:
        json.dump(rows, f, indent=2)

    print("=== CTXFLIP (lambda=1, x_roots, noise=0.5) TRUE REACHABLE CEILING GIVEN x (5-seed mean) ===")
    for k in rows[0]:
        if k == "seed":
            continue
        vals = [r[k] for r in rows]
        print(f"  {k:38s}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")


if __name__ == "__main__":
    main()
