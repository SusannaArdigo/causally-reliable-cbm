"""Phase 1 — Asia Correctness, Explaining-Away, Noisy-Sensor, & Continuous-AE CBM Suite.

Tests whether a locally normalized causal factor graph cleanly separates:
  - Diagnostic observation  obs(C_k = v)
  - Causal intervention     do(C_k = v)
  - Mixed queries           obs(X=1) + do(B=0)  vs.  obs(X=1) + obs(B=0)
  - Collider explaining-away P(lung=1 | obs either=1) -> P(lung=1 | obs either=1, obs tub=1)

Stages (all averaged over 5 seeds, scored by exact Total Variation distance to the true BN):
  1A: Clean masked discrete concepts (canonical queries + 150 random (obs, do) masks).
  1B: Known-noise independent measurement channels (flip rate eps in {0.1, 0.2}).
  1C: Continuous-input CBM bridge (train-only autoencoder, exact Bayes posterior via
      2^8 state enumeration): compares Exact Bayes, MLE/RelFactor + ExactAE,
      ContinuousFactorCBM, C2BM, C2BM-RelMP, and SCBM on x_roots and x_all.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_EXT_MODELS = str(_Path(__file__).resolve().parents[1] / "models")
if _EXT_MODELS not in _sys.path:
    _sys.path.insert(0, _EXT_MODELS)

import argparse
import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
from pgmpy.inference import VariableElimination
from pgmpy.utils import get_example_model

from bn_exact import CausalBN, load_benchmark_bn, tv_distance
from cbm_baselines import (
    TrainOnlyAutoencoderBundle,
    predict_repo_cbm,
    train_continuous_factor_cbm,
    train_repo_cbm,
)
from factors import fit_mle_cpts, fit_neural_factor_model, fit_smoothed_cpts
from inference_bp import CausalFactorGraphBP, fit_learned_bpnn


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "factor_graph" / "asia"


def verify_exact_engine_against_pgmpy(bn: CausalBN) -> None:
    """Cross-check our CausalBN.query_exact against pgmpy VariableElimination."""
    pg = get_example_model("asia")
    ve = VariableElimination(pg)
    # In pgmpy asia, state 'yes' is state 1 in our canonical CausalBN
    p_prior_pg = float(ve.query(["dysp"], show_progress=False).get_value(dysp="yes"))
    p_obs_x_pg = float(ve.query(["dysp"], evidence={"xray": "yes"}, show_progress=False).get_value(dysp="yes"))
    p_exp1_pg = float(ve.query(["lung"], evidence={"either": "yes"}, show_progress=False).get_value(lung="yes"))
    p_exp2_pg = float(
        ve.query(["lung"], evidence={"either": "yes", "tub": "yes"}, show_progress=False).get_value(lung="yes")
    )

    checks = [
        ("prior dysp", bn.query_exact("dysp")[1], p_prior_pg),
        ("obs(xray=1) -> dysp", bn.query_exact("dysp", obs={"xray": 1})[1], p_obs_x_pg),
        ("do(xray=1) -> dysp == prior", bn.query_exact("dysp", do={"xray": 1})[1], p_prior_pg),
        ("obs(either=1) -> lung", bn.query_exact("lung", obs={"either": 1})[1], p_exp1_pg),
        ("obs(either=1, tub=1) -> lung", bn.query_exact("lung", obs={"either": 1, "tub": 1})[1], p_exp2_pg),
    ]
    for label, ours, ref in checks:
        assert abs(ours - ref) < 1e-10, f"Mismatch on {label}: {ours} vs {ref}"

    # Verify exact numerical values against Lauritzen & Spiegelhalter (1988)
    assert abs(bn.query_exact("dysp")[1] - 0.4360) < 1e-3
    assert abs(bn.query_exact("dysp", obs={"xray": 1})[1] - 0.6408) < 1e-3
    assert abs(bn.query_exact("dysp", do={"bronc": 0})[1] - 0.1389) < 1e-3
    assert abs(bn.query_exact("dysp", do={"bronc": 1})[1] - 0.8065) < 1e-3
    assert abs(bn.query_exact("dysp", obs={"xray": 1, "bronc": 0})[1] - 0.4129) < 1e-3
    assert abs(bn.query_exact("dysp", obs={"xray": 1}, do={"bronc": 0})[1] - 0.4456) < 1e-3
    print("[OK] Exact Asia BN engine verified against pgmpy VariableElimination (<1e-10).")


def canonical_asia_queries() -> List[Dict]:
    """Canonical Asia queries testing obs, do, mixed obs+do, and explaining-away."""
    return [
        {"name": "prior_dysp", "target": "dysp", "obs": {}, "do": {}},
        {"name": "obs_xray1_dysp", "target": "dysp", "obs": {"xray": 1}, "do": {}},
        {"name": "do_xray1_dysp", "target": "dysp", "obs": {}, "do": {"xray": 1}},
        {"name": "do_bronc0_dysp", "target": "dysp", "obs": {}, "do": {"bronc": 0}},
        {"name": "do_bronc1_dysp", "target": "dysp", "obs": {}, "do": {"bronc": 1}},
        {"name": "obs_xray1_obs_bronc0_dysp", "target": "dysp", "obs": {"xray": 1, "bronc": 0}, "do": {}},
        {"name": "obs_xray1_do_bronc0_dysp", "target": "dysp", "obs": {"xray": 1}, "do": {"bronc": 0}},
        {"name": "explain_away_E1_lung", "target": "lung", "obs": {"either": 1}, "do": {}},
        {"name": "explain_away_E1_T1_lung", "target": "lung", "obs": {"either": 1, "tub": 1}, "do": {}},
        {"name": "explain_away_X1_lung", "target": "lung", "obs": {"xray": 1}, "do": {}},
        {"name": "explain_away_X1_T1_lung", "target": "lung", "obs": {"xray": 1, "tub": 1}, "do": {}},
    ]


def sample_random_queries(
    bn: CausalBN,
    test_data: np.ndarray,
    n_obs: int = 60,
    n_do: int = 60,
    n_mixed: int = 60,
    seed: int = 0,
) -> List[Dict]:
    """Build random valid obs, do, and mixed (obs+do) queries targeting dysp."""
    rng = np.random.default_rng(seed)
    concepts = [n for n in bn.nodes if n != bn.target]
    idx = bn.node_to_idx
    queries: List[Dict] = []

    # Pure observational queries (sampled from real test states so P(obs) > 0)
    for i in range(n_obs):
        row = test_data[rng.integers(0, len(test_data))]
        k = int(rng.integers(1, 4))
        chosen = rng.choice(concepts, size=k, replace=False)
        obs = {str(c): int(row[idx[str(c)]]) for c in chosen}
        queries.append({"kind": "obs", "target": bn.target, "obs": obs, "do": {}})

    # Pure interventional queries (include dropped xray frequently)
    for i in range(n_do):
        k = int(rng.integers(1, 3))
        chosen = rng.choice(concepts, size=k, replace=False)
        do = {str(c): int(rng.integers(0, bn.cardinalities[str(c)])) for c in chosen}
        queries.append({"kind": "do", "target": bn.target, "obs": {}, "do": do})

    # Mixed obs + do queries (sample obs from the mutilated BN so P(obs | do) > 0)
    for i in range(n_mixed):
        do_var = str(rng.choice(concepts))
        do_val = int(rng.integers(0, bn.cardinalities[do_var]))
        do = {do_var: do_val}
        sample_m = bn.sample_interventional(1, do=do, seed=int(rng.integers(0, 1_000_000)))[0]
        rem = [c for c in concepts if c != do_var]
        k = int(rng.integers(1, 3))
        obs_vars = rng.choice(rem, size=k, replace=False)
        obs = {str(c): int(sample_m[idx[str(c)]]) for c in obs_vars}
        queries.append({"kind": "mixed", "target": bn.target, "obs": obs, "do": do})

    return queries


def run_stage_1a_and_1b(
    bn: CausalBN,
    seeds: Sequence[int],
    n_train: int = 7000,
    n_val: int = 1000,
    n_test: int = 2000,
    device: str = "cpu",
) -> Dict:
    """Stage 1A (clean masked discrete) and Stage 1B (known-noise sensor channels)."""
    canon = canonical_asia_queries()
    canon_exact = {
        q["name"]: float(bn.query_exact(q["target"], obs=q["obs"], do=q["do"])[1])
        for q in canon
    }

    per_seed = []
    for seed in seeds:
        print(f"\n--- Asia Stage 1A/1B | seed={seed} ---", flush=True)
        full = bn.sample(n_train + n_val + n_test, seed=seed * 100 + 1)
        train_d = full[:n_train]
        val_d = full[n_train:n_train + n_val]
        test_d = full[n_train + n_val:]

        # Fit factor models strictly on observational data (CPU is fastest for tiny 8-node graphs)
        bn_mle = fit_mle_cpts(bn, train_d)
        bn_sm_u, alpha_u = fit_smoothed_cpts(bn, train_d, val_d, backoff="uniform")
        bn_sm_m, alpha_m = fit_smoothed_cpts(bn, train_d, val_d, backoff="marginal")
        _, bn_unsh, info_unsh = fit_neural_factor_model(
            bn, train_d, val_d, d_hidden=16, shared_bases=False, lr=8e-3,
            weight_decay=5e-4, seed=seed, device="cpu"
        )
        _, bn_rel, info_rel = fit_neural_factor_model(
            bn, train_d, val_d, d_hidden=16, n_bases=4, shared_bases=True, lr=8e-3,
            weight_decay=5e-4, seed=seed, device="cpu"
        )

        # Inference engines on the SAME learned RelFactor model
        bp_damped = CausalFactorGraphBP(bn_rel, n_iters=15, init_damping=0.5, learnable=False, device="cpu")
        bp_learned = fit_learned_bpnn(bn_rel, train_d, val_d, n_iters=15, n_epochs=25, batch_size=512, seed=seed, device="cpu")

        models_exact = {
            "MLE-CPT (Exact)": bn_mle,
            "Smoothed-CPT-Unif (Exact)": bn_sm_u,
            "Smoothed-CPT-Marg (Exact)": bn_sm_m,
            "UnsharedNeural (Exact)": bn_unsh,
            "RelFactor (Exact)": bn_rel,
        }
        models_bp = {
            "RelFactor (Damped BP)": bp_damped,
            "RelFactor (Learned BPNN)": bp_learned,
        }

        def eval_batch(mname: str, qs: List[Dict], soft_evs: Optional[List[Optional[Dict[str, np.ndarray]]]] = None) -> List[np.ndarray]:
            if mname in models_exact:
                est = models_exact[mname]
                if soft_evs is None:
                    return [est.query_exact(q["target"], obs=q["obs"], do=q["do"]) for q in qs]
                return [est.query_exact(q["target"], obs=q["obs"], do=q["do"], soft_evidence=se) for q, se in zip(qs, soft_evs)]
            return models_bp[mname].query_batch(qs, soft_ev_list=soft_evs)

        all_names = list(models_exact.keys()) + list(models_bp.keys())

        # 1A-i: Canonical queries (batched!)
        canon_refs = [bn.query_exact(q["target"], obs=q["obs"], do=q["do"]) for q in canon]
        canon_preds: Dict[str, Dict[str, float]] = {m: {} for m in all_names}
        canon_tv: Dict[str, Dict[str, float]] = {m: {} for m in all_names}
        for m in all_names:
            preds_m = eval_batch(m, canon)
            for q, pred, ref in zip(canon, preds_m, canon_refs):
                canon_preds[m][q["name"]] = float(pred[1])
                canon_tv[m][q["name"]] = float(tv_distance(pred, ref))

        # 1A-ii: Random obs / do / mixed query suite (batched!)
        rand_qs = sample_random_queries(bn, test_d, n_obs=60, n_do=60, n_mixed=60, seed=seed * 100 + 7)
        rand_refs = [bn.query_exact(q["target"], obs=q["obs"], do=q["do"]) for q in rand_qs]
        rand_summary: Dict[str, Dict[str, float]] = {}
        for m in all_names:
            preds_m = eval_batch(m, rand_qs)
            by_k: Dict[str, List[float]] = {"obs": [], "do": [], "mixed": []}
            for q, pred, ref in zip(rand_qs, preds_m, rand_refs):
                by_k[q["kind"]].append(float(tv_distance(pred, ref)))
            rand_summary[m] = {k: float(np.mean(v)) for k, v in by_k.items()}

        # 1B: Known-noise independent binary sensor channels (eps in {0.1, 0.2}, batched!)
        noisy_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
        concepts = [n for n in bn.nodes if n != bn.target]
        idx = bn.node_to_idx
        for eps in (0.1, 0.2):
            rng = np.random.default_rng(seed * 1000 + int(eps * 100))
            qs_obs, sev_obs, refs_obs = [], [], []
            qs_do, sev_do, refs_do = [], [], []
            n_eval = 120
            for i in range(n_eval):
                row = test_d[i]
                sensed = rng.choice(concepts, size=4, replace=False)
                soft_ev = {}
                for c in sensed:
                    c = str(c)
                    true_v = int(row[idx[c]])
                    meas_v = 1 - true_v if rng.random() < eps else true_v
                    soft_ev[c] = np.array([1.0 - eps, eps]) if meas_v == 0 else np.array([eps, 1.0 - eps])

                qs_obs.append({"target": bn.target, "obs": {}, "do": {}})
                sev_obs.append(soft_ev)
                refs_obs.append(bn.query_exact(bn.target, soft_evidence=soft_ev))

                rem = [c for c in concepts if c not in soft_ev]
                do_var = str(rng.choice(rem))
                do_val = int(rng.integers(0, 2))
                desc = _descendants(bn, do_var)
                soft_ev_clean = {k: v for k, v in soft_ev.items() if k not in desc}
                qs_do.append({"target": bn.target, "obs": {}, "do": {do_var: do_val}})
                sev_do.append(soft_ev_clean)
                refs_do.append(bn.query_exact(bn.target, do={do_var: do_val}, soft_evidence=soft_ev_clean))

            noisy_summary[f"eps_{eps:.1f}"] = {}
            for m in all_names:
                p_obs = eval_batch(m, qs_obs, sev_obs)
                p_do = eval_batch(m, qs_do, sev_do)
                noisy_summary[f"eps_{eps:.1f}"][m] = {
                    "noisy_obs": float(np.mean([tv_distance(p, r) for p, r in zip(p_obs, refs_obs)])),
                    "noisy_obs_plus_do": float(np.mean([tv_distance(p, r) for p, r in zip(p_do, refs_do)])),
                }

        per_seed.append({
            "seed": seed,
            "alpha_unif": alpha_u,
            "alpha_marg": alpha_m,
            "rel_info": info_rel,
            "unsh_info": info_unsh,
            "canon_preds": canon_preds,
            "canon_tv": canon_tv,
            "rand_tv": rand_summary,
            "noisy_tv": noisy_summary,
        })

    return {"canon_exact": canon_exact, "per_seed": per_seed}


def _descendants(bn: CausalBN, node: str) -> set[str]:
    ch = bn.children
    out = set()
    stack = list(ch[node])
    while stack:
        u = stack.pop()
        if u not in out:
            out.add(u)
            stack.extend(ch[u])
    return out


def run_stage_1c_continuous_cbm(
    bn: CausalBN,
    seeds: Sequence[int],
    n_train: int = 7000,
    n_val: int = 1000,
    n_test: int = 2000,
    device: str = "cpu",
) -> Dict:
    """Stage 1C: Continuous train-only autoencoder x with exact Bayes reference on Asia.

    Protocol 1C-i (x_roots): x encodes only root concepts ('asia', 'smoke') with Gaussian
      noise 0.5. Because 'xray' and 'bronc' are strictly downstream of roots, x is cleanly
      pre-intervention, so exact Bayes P(dysp | x_roots, obs/do) is unambiguous for all queries!
    Protocol 1C-ii (x_all): repo default concepts ('asia'..'xray') with train-only AE.
      Evaluates observational accuracy, obs(xray=true) refinement, and post-intervention do().
    """
    states_all, _ = bn.enumerate_joint()  # [256, 8]
    per_seed = []

    for seed in seeds:
        print(f"\n--- Asia Stage 1C (Continuous CBM + Exact AE Bayes) | seed={seed} ---", flush=True)
        full = bn.sample(n_train + n_val + n_test, seed=seed * 100 + 1)
        train_d = full[:n_train]
        val_d = full[n_train:n_train + n_val]
        test_d = full[n_train + n_val:]

        # Fit causal factor models on training concepts
        bn_sm, _ = fit_smoothed_cpts(bn, train_d, val_d, backoff="marginal")
        _, bn_rel, _ = fit_neural_factor_model(
            bn, train_d, val_d, d_hidden=16, n_bases=4, shared_bases=True, lr=8e-3,
            weight_decay=5e-4, seed=seed, device="cpu"
        )

        # ---- Protocol 1C-i: x_roots ('asia', 'smoke') ----
        roots = ["asia", "smoke"]
        ae_roots = TrainOnlyAutoencoderBundle(
            bn, selected_vars=roots, latent_dim=32, noise_level=0.5, epochs=600, seed=seed, device=device
        ).fit(train_d)
        x_tr_r = ae_roots.encode(train_d, seed=seed * 10 + 1)
        x_va_r = ae_roots.encode(val_d, seed=seed * 10 + 2)
        x_te_r = ae_roots.encode(test_d, seed=seed * 10 + 3)

        # Exact Gaussian log-likelihood of x_te_r given each of the 256 BN states
        ll_te_r = ae_roots.exact_log_likelihood(x_te_r, states_all)  # [2000, 256]

        # Train repo baselines + ContinuousFactorCBM on identical x_roots
        c2bm_r, lbls = train_repo_cbm(
            "c2bm", bn, x_tr_r, train_d, x_va_r, val_d,
            hidden_size=64, concept_hidden_size=4, lr=4e-4, max_epochs=250, seed=seed, device=device
        )
        relmp_r, _ = train_repo_cbm(
            "relmp", bn, x_tr_r, train_d, x_va_r, val_d,
            hidden_size=64, concept_hidden_size=4, lr=4e-4, max_epochs=250, seed=seed, device=device
        )
        scbm_r, _ = train_repo_cbm(
            "scbm", bn, x_tr_r, train_d, x_va_r, val_d,
            hidden_size=32, lr=7.5e-4, max_epochs=150, seed=seed, device=device
        )
        fg_cbm_r = train_continuous_factor_cbm(
            bn_rel, x_tr_r, train_d, x_va_r, val_d,
            unary_vars=roots, hidden_size=64, n_bp_iters=12, max_epochs=120, batch_size=512, seed=seed, device="cpu"
        )

        # Queries evaluated per test sample on x_roots
        queries_r = [
            ("none", {}, {}),
            ("obs_xray1", {"xray": 1}, {}),
            ("do_xray1", {}, {"xray": 1}),
            ("do_bronc0", {}, {"bronc": 0}),
            ("do_bronc1", {}, {"bronc": 1}),
            ("obs_xray1_do_bronc0", {"xray": 1}, {"bronc": 0}),
        ]

        idx = bn.node_to_idx
        N_nodes = len(bn.nodes)
        B_te = len(x_te_r)
        xt_te = torch.tensor(x_te_r, dtype=torch.float32, device=torch.device("cpu"))

        def eval_fg_cbm(model, obs_d, do_d):
            obs_m = torch.zeros((B_te, N_nodes), dtype=torch.bool, device=xt_te.device)
            do_m = torch.zeros((B_te, N_nodes), dtype=torch.bool, device=xt_te.device)
            vals = torch.zeros((B_te, N_nodes), dtype=torch.long, device=xt_te.device)
            for k, v in do_d.items():
                do_m[:, idx[k]] = True
                vals[:, idx[k]] = v
            for k, v in obs_d.items():
                if k not in do_d:
                    obs_m[:, idx[k]] = True
                    vals[:, idx[k]] = v
            with torch.no_grad():
                b = model(xt_te, obs_mask=obs_m, do_mask=do_m, values=vals)
            return b["dysp"].cpu().numpy().astype(np.float64)

        results_roots: Dict[str, Dict[str, Dict[str, float]]] = {}
        # Precompute baseline (no edit) predictions to measure shifts under obs(X=1) vs do(X=1)
        exact_base = bn.query_exact_with_joint_loglik("dysp", states_all, ll_te_r)
        for qname, obs_d, do_d in queries_r:
            ref = bn.query_exact_with_joint_loglik("dysp", states_all, ll_te_r, obs=obs_d, do=do_d)
            p_sm_ae = bn_sm.query_exact_with_joint_loglik("dysp", states_all, ll_te_r, obs=obs_d, do=do_d)
            p_rel_ae = bn_rel.query_exact_with_joint_loglik("dysp", states_all, ll_te_r, obs=obs_d, do=do_d)
            p_fg = eval_fg_cbm(fg_cbm_r, obs_d, do_d)

            # Repo CBMs have only ONE concept-edit operator (cannot distinguish obs vs do)
            edits = {**obs_d, **do_d}
            p_c2bm, _ = predict_repo_cbm(c2bm_r, lbls, x_te_r, interventions=edits, device=device)
            p_relmp, _ = predict_repo_cbm(relmp_r, lbls, x_te_r, interventions=edits, device=device)
            p_scbm, _ = predict_repo_cbm(scbm_r, lbls, x_te_r, interventions=edits, device=device)

            preds = {
                "Exact Bayes": ref,
                "Smoothed-CPT + ExactAE": p_sm_ae,
                "RelFactor + ExactAE": p_rel_ae,
                "FactorGraph-CBM (Neural Unary)": p_fg,
                "C2BM": p_c2bm,
                "C2BM-RelMP": p_relmp,
                "SCBM": p_scbm,
            }
            results_roots[qname] = {
                m: {
                    "mean_tv_to_exact": float(tv_distance(p, ref).mean()),
                    "mean_p_dysp1": float(p[:, 1].mean()),
                    "mean_shift_from_exact_base": float(tv_distance(p, exact_base).mean()),
                }
                for m, p in preds.items()
            }

        # Explicit diagnostic accuracy gain on x_roots when observing the TRUE xray value of each test patient!
        y_true = test_d[:, idx["dysp"]]
        x_true_vals = test_d[:, idx["xray"]]
        # Compute exact & model predictions conditioned on each patient's true xray observation
        ref_obs_true_x = np.zeros((B_te, 2), dtype=np.float64)
        p_rel_ae_true_x = np.zeros((B_te, 2), dtype=np.float64)
        for xv in (0, 1):
            m_xv = x_true_vals == xv
            ref_obs_true_x[m_xv] = bn.query_exact_with_joint_loglik(
                "dysp", states_all, ll_te_r[m_xv], obs={"xray": xv}
            )
            p_rel_ae_true_x[m_xv] = bn_rel.query_exact_with_joint_loglik(
                "dysp", states_all, ll_te_r[m_xv], obs={"xray": xv}
            )
        obs_m_x = torch.zeros((B_te, N_nodes), dtype=torch.bool, device=xt_te.device)
        obs_m_x[:, idx["xray"]] = True
        vals_x = torch.tensor(test_d, dtype=torch.long, device=xt_te.device)
        with torch.no_grad():
            p_fg_true_x = fg_cbm_r(xt_te, obs_mask=obs_m_x, values=vals_x)["dysp"].cpu().numpy()

        # C2BM / RelMP / SCBM with per-sample true xray supplied
        p_c2bm_true_x = np.zeros((B_te, 2))
        p_relmp_true_x = np.zeros((B_te, 2))
        p_scbm_true_x = np.zeros((B_te, 2))
        for xv in (0, 1):
            m_xv = x_true_vals == xv
            p_c2bm_true_x[m_xv], _ = predict_repo_cbm(c2bm_r, lbls, x_te_r[m_xv], {"xray": xv}, device=device)
            p_relmp_true_x[m_xv], _ = predict_repo_cbm(relmp_r, lbls, x_te_r[m_xv], {"xray": xv}, device=device)
            p_scbm_true_x[m_xv], _ = predict_repo_cbm(scbm_r, lbls, x_te_r[m_xv], {"xray": xv}, device=device)

        p_fg_base = eval_fg_cbm(fg_cbm_r, {}, {})
        p_c2bm_base, _ = predict_repo_cbm(c2bm_r, lbls, x_te_r, {}, device=device)
        p_relmp_base, _ = predict_repo_cbm(relmp_r, lbls, x_te_r, {}, device=device)
        p_scbm_base, _ = predict_repo_cbm(scbm_r, lbls, x_te_r, {}, device=device)

        def acc(p):
            return float((p.argmax(axis=1) == y_true).mean())

        # Also measure shift of each model under obs(xray=1) vs do(xray=1) relative to ITS OWN baseline
        obs_x1_preds = {
            "Exact Bayes": bn.query_exact_with_joint_loglik("dysp", states_all, ll_te_r, obs={"xray": 1}),
            "RelFactor + ExactAE": bn_rel.query_exact_with_joint_loglik("dysp", states_all, ll_te_r, obs={"xray": 1}),
            "FactorGraph-CBM (Neural Unary)": eval_fg_cbm(fg_cbm_r, {"xray": 1}, {}),
            "C2BM": predict_repo_cbm(c2bm_r, lbls, x_te_r, {"xray": 1}, device=device)[0],
            "C2BM-RelMP": predict_repo_cbm(relmp_r, lbls, x_te_r, {"xray": 1}, device=device)[0],
            "SCBM": predict_repo_cbm(scbm_r, lbls, x_te_r, {"xray": 1}, device=device)[0],
        }
        do_x1_preds = {
            "Exact Bayes": bn.query_exact_with_joint_loglik("dysp", states_all, ll_te_r, do={"xray": 1}),
            "RelFactor + ExactAE": bn_rel.query_exact_with_joint_loglik("dysp", states_all, ll_te_r, do={"xray": 1}),
            "FactorGraph-CBM (Neural Unary)": eval_fg_cbm(fg_cbm_r, {}, {"xray": 1}),
            "C2BM": obs_x1_preds["C2BM"],
            "C2BM-RelMP": obs_x1_preds["C2BM-RelMP"],
            "SCBM": obs_x1_preds["SCBM"],
        }
        base_preds = {
            "Exact Bayes": exact_base,
            "RelFactor + ExactAE": bn_rel.query_exact_with_joint_loglik("dysp", states_all, ll_te_r),
            "FactorGraph-CBM (Neural Unary)": p_fg_base,
            "C2BM": p_c2bm_base,
            "C2BM-RelMP": p_relmp_base,
            "SCBM": p_scbm_base,
        }
        xray_true_preds = {
            "Exact Bayes": ref_obs_true_x,
            "RelFactor + ExactAE": p_rel_ae_true_x,
            "FactorGraph-CBM (Neural Unary)": p_fg_true_x,
            "C2BM": p_c2bm_true_x,
            "C2BM-RelMP": p_relmp_true_x,
            "SCBM": p_scbm_true_x,
        }

        xray_contrast = {}
        for m in base_preds:
            xray_contrast[m] = {
                "acc_before_xray": acc(base_preds[m]),
                "acc_after_obs_true_xray": acc(xray_true_preds[m]),
                "tv_to_exact_after_obs_true_xray": float(tv_distance(xray_true_preds[m], ref_obs_true_x).mean()),
                "self_shift_obs_xray1": float(tv_distance(obs_x1_preds[m], base_preds[m]).mean()),
                "self_shift_do_xray1": float(tv_distance(do_x1_preds[m], base_preds[m]).mean()),
            }

        # ---- Protocol 1C-ii: x_all (train-only AE on all 7 concepts) ----
        all_concepts = [n for n in bn.nodes if n != bn.target]
        ae_all = TrainOnlyAutoencoderBundle(
            bn, selected_vars=all_concepts, latent_dim=32, noise_level=0.5, epochs=600, seed=seed, device=device
        ).fit(train_d)
        x_tr_a = ae_all.encode(train_d, seed=seed * 10 + 11)
        x_va_a = ae_all.encode(val_d, seed=seed * 10 + 12)
        x_te_a = ae_all.encode(test_d, seed=seed * 10 + 13)
        ll_te_a = ae_all.exact_log_likelihood(x_te_a, states_all)

        c2bm_a, _ = train_repo_cbm(
            "c2bm", bn, x_tr_a, train_d, x_va_a, val_d,
            hidden_size=64, concept_hidden_size=4, lr=4e-4, max_epochs=250, seed=seed, device=device
        )
        relmp_a, _ = train_repo_cbm(
            "relmp", bn, x_tr_a, train_d, x_va_a, val_d,
            hidden_size=64, concept_hidden_size=4, lr=4e-4, max_epochs=250, seed=seed, device=device
        )
        scbm_a, _ = train_repo_cbm(
            "scbm", bn, x_tr_a, train_d, x_va_a, val_d,
            hidden_size=32, lr=7.5e-4, max_epochs=150, seed=seed, device=device
        )
        fg_cbm_a = train_continuous_factor_cbm(
            bn_rel, x_tr_a, train_d, x_va_a, val_d,
            unary_vars=all_concepts, hidden_size=64, n_bp_iters=12, max_epochs=120, batch_size=512, seed=seed, device="cpu"
        )
        xt_a = torch.tensor(x_te_a, dtype=torch.float32, device=torch.device("cpu"))

        # Exact reference for observational x_all and x_all + obs(xray=true)
        ref_a_base = bn.query_exact_with_joint_loglik("dysp", states_all, ll_te_a)
        ref_a_obs_x = np.zeros((B_te, 2))
        p_rel_ae_a_base = bn_rel.query_exact_with_joint_loglik("dysp", states_all, ll_te_a)
        p_rel_ae_a_obs_x = np.zeros((B_te, 2))
        for xv in (0, 1):
            m_xv = x_true_vals == xv
            ref_a_obs_x[m_xv] = bn.query_exact_with_joint_loglik("dysp", states_all, ll_te_a[m_xv], obs={"xray": xv})
            p_rel_ae_a_obs_x[m_xv] = bn_rel.query_exact_with_joint_loglik("dysp", states_all, ll_te_a[m_xv], obs={"xray": xv})

        # Post-intervention dataset for do(bronc=0) with x_all measured AFTER intervention
        post_b0 = bn.sample_interventional(n_test, do={"bronc": 0}, seed=seed * 100 + 55)
        x_post_b0 = ae_all.encode(post_b0, seed=seed * 10 + 55)
        ll_post_b0 = ae_all.exact_log_likelihood(x_post_b0, states_all)
        ref_a_do_b0 = bn.query_exact_with_joint_loglik("dysp", states_all, ll_post_b0, do={"bronc": 0})
        p_rel_ae_a_do_b0 = bn_rel.query_exact_with_joint_loglik("dysp", states_all, ll_post_b0, do={"bronc": 0})
        y_post_b0 = post_b0[:, idx["dysp"]]

        with torch.no_grad():
            p_fg_a_base = fg_cbm_a(xt_a)["dysp"].cpu().numpy()
            p_fg_a_obs_x = fg_cbm_a(xt_a, obs_mask=obs_m_x, values=vals_x)["dysp"].cpu().numpy()
            xt_b0 = torch.tensor(x_post_b0, dtype=torch.float32, device=xt_a.device)
            do_m_b0 = torch.zeros((B_te, N_nodes), dtype=torch.bool, device=xt_a.device)
            do_m_b0[:, idx["bronc"]] = True
            vals_b0 = torch.zeros((B_te, N_nodes), dtype=torch.long, device=xt_a.device)
            p_fg_a_do_b0 = fg_cbm_a(xt_b0, do_mask=do_m_b0, values=vals_b0)["dysp"].cpu().numpy()

        p_c2bm_a_base, _ = predict_repo_cbm(c2bm_a, lbls, x_te_a, {}, device=device)
        p_relmp_a_base, _ = predict_repo_cbm(relmp_a, lbls, x_te_a, {}, device=device)
        p_scbm_a_base, _ = predict_repo_cbm(scbm_a, lbls, x_te_a, {}, device=device)

        p_c2bm_a_do_b0, _ = predict_repo_cbm(c2bm_a, lbls, x_post_b0, {"bronc": 0}, device=device)
        p_relmp_a_do_b0, _ = predict_repo_cbm(relmp_a, lbls, x_post_b0, {"bronc": 0}, device=device)
        p_scbm_a_do_b0, _ = predict_repo_cbm(scbm_a, lbls, x_post_b0, {"bronc": 0}, device=device)

        results_xall = {}
        for m, pb, pd0 in [
            ("Exact Bayes", ref_a_base, ref_a_do_b0),
            ("RelFactor + ExactAE", p_rel_ae_a_base, p_rel_ae_a_do_b0),
            ("FactorGraph-CBM (Neural Unary)", p_fg_a_base, p_fg_a_do_b0),
            ("C2BM", p_c2bm_a_base, p_c2bm_a_do_b0),
            ("C2BM-RelMP", p_relmp_a_base, p_relmp_a_do_b0),
            ("SCBM", p_scbm_a_base, p_scbm_a_do_b0),
        ]:
            results_xall[m] = {
                "base_tv_to_exact": float(tv_distance(pb, ref_a_base).mean()),
                "base_acc": float((pb.argmax(axis=1) == y_true).mean()),
                "post_do_b0_tv_to_exact": float(tv_distance(pd0, ref_a_do_b0).mean()),
                "post_do_b0_acc": float((pd0.argmax(axis=1) == y_post_b0).mean()),
            }
        # Also record obs(xray=true) refinement on x_all for exact-capable models
        results_xall["Exact Bayes"]["obs_true_xray_acc"] = float((ref_a_obs_x.argmax(1) == y_true).mean())
        results_xall["RelFactor + ExactAE"]["obs_true_xray_tv"] = float(tv_distance(p_rel_ae_a_obs_x, ref_a_obs_x).mean())
        results_xall["FactorGraph-CBM (Neural Unary)"]["obs_true_xray_tv"] = float(tv_distance(p_fg_a_obs_x, ref_a_obs_x).mean())

        per_seed.append({
            "seed": seed,
            "x_roots_queries": results_roots,
            "x_roots_xray_contrast": xray_contrast,
            "x_all": results_xall,
        })

    return {"per_seed": per_seed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip_1ab", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bn = load_benchmark_bn("asia")
    verify_exact_engine_against_pgmpy(bn)

    if args.skip_1ab and (RESULTS_DIR / "stage_1ab.json").exists():
        res_1ab = json.load(open(RESULTS_DIR / "stage_1ab.json"))
        print("[OK] Loaded existing stage_1ab.json", flush=True)
    else:
        res_1ab = run_stage_1a_and_1b(bn, seeds=args.seeds, device=args.device)
        with open(RESULTS_DIR / "stage_1ab.json", "w") as f:
            json.dump(res_1ab, f, indent=2)

    res_1c = run_stage_1c_continuous_cbm(bn, seeds=args.seeds, device=args.device)
    with open(RESULTS_DIR / "stage_1c_cbm.json", "w") as f:
        json.dump(res_1c, f, indent=2)

    # Print concise summary tables
    print("\n=== ASIA STAGE 1A SUMMARY (mean TV to exact BN across 5 seeds) ===")
    mnames = list(res_1ab["per_seed"][0]["rand_tv"].keys())
    print(f"{'Model':28s} | {'obs(X=1)':>9s} | {'do(X=1)':>9s} | {'do(B=0)':>9s} | {'mix X+doB':>9s} | {'exp-away':>9s} | {'rand obs':>9s} | {'rand do':>9s} | {'rand mix':>9s}")
    for m in mnames:
        def avg_c(k):
            return np.mean([s["canon_tv"][m][k] for s in res_1ab["per_seed"]])
        def avg_r(k):
            return np.mean([s["rand_tv"][m][k] for s in res_1ab["per_seed"]])
        print(
            f"{m:28s} | {avg_c('obs_xray1_dysp'):9.4f} | {avg_c('do_xray1_dysp'):9.4f} | "
            f"{avg_c('do_bronc0_dysp'):9.4f} | {avg_c('obs_xray1_do_bronc0_dysp'):9.4f} | "
            f"{avg_c('explain_away_E1_T1_lung'):9.4f} | {avg_r('obs'):9.4f} | "
            f"{avg_r('do'):9.4f} | {avg_r('mixed'):9.4f}"
        )

    print("\n=== ASIA STAGE 1C (x_roots) X-RAY OBS vs DO CONTRAST (mean over 5 seeds) ===")
    cmnames = list(res_1c["per_seed"][0]["x_roots_xray_contrast"].keys())
    print(f"{'Model':30s} | {'Acc base':>8s} | {'Acc+obsX':>8s} | {'Shift obsX':>10s} | {'Shift doX':>10s} | {'TV obsX1':>9s} | {'TV doX1':>9s} | {'TV doB0':>9s}")
    for m in cmnames:
        ab = np.mean([s["x_roots_xray_contrast"][m]["acc_before_xray"] for s in res_1c["per_seed"]]) * 100
        ao = np.mean([s["x_roots_xray_contrast"][m]["acc_after_obs_true_xray"] for s in res_1c["per_seed"]]) * 100
        so = np.mean([s["x_roots_xray_contrast"][m]["self_shift_obs_xray1"] for s in res_1c["per_seed"]])
        sd = np.mean([s["x_roots_xray_contrast"][m]["self_shift_do_xray1"] for s in res_1c["per_seed"]])
        to = np.mean([s["x_roots_queries"]["obs_xray1"][m]["mean_tv_to_exact"] for s in res_1c["per_seed"]])
        td = np.mean([s["x_roots_queries"]["do_xray1"][m]["mean_tv_to_exact"] for s in res_1c["per_seed"]])
        tb = np.mean([s["x_roots_queries"]["do_bronc0"][m]["mean_tv_to_exact"] for s in res_1c["per_seed"]])
        print(f"{m:30s} | {ab:7.2f}% | {ao:7.2f}% | {so:10.4f} | {sd:10.4f} | {to:9.4f} | {td:9.4f} | {tb:9.4f}")

    print(f"\nSaved Phase 1 results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
