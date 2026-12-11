"""Phase 2 — Alarm Low-Data Mechanism Study (Common vs. Rare vs. Unseen Parent Configs),
Separate Approximate-Inference Comparison (Exact VE vs. Damped BP vs. Learned BPNN),
and Phase 3 Add-On (Active Observation vs. Active Intervention on Asia & Alarm).

Core GDL Hypothesis tested on 37-node loopy Alarm BN:
  With limited training data (N in {250, 500, 1000, 2000, 7000}), can a shared-basis
  relational neural causal factor predict a child's response to rarely seen / unseen
  parent combinations better than Dirichlet-smoothed CPTs — and does that translate into
  lower TV error on exact observation and intervention queries?
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_EXT_MODELS = str(_Path(__file__).resolve().parents[1] / "models")
if _EXT_MODELS not in _sys.path:
    _sys.path.insert(0, _EXT_MODELS)

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from pgmpy.inference import VariableElimination
from pgmpy.utils import get_example_model

from bn_exact import CausalBN, entropy_bits, load_benchmark_bn, tv_distance
from cbm_baselines import (
    TrainOnlyAutoencoderBundle,
    predict_repo_cbm,
    train_continuous_factor_cbm,
    train_repo_cbm,
)
from factors import (
    evaluate_cpt_stratified,
    fit_mle_cpts,
    fit_neural_factor_model,
    fit_neural_prior_cpts,
    fit_smoothed_cpts,
)
from inference_bp import CausalFactorGraphBP, fit_learned_bpnn


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "factor_graph" / "alarm"


def verify_alarm_against_pgmpy(bn: CausalBN) -> None:
    """Verify Alarm Variable Elimination matches pgmpy on prior and dropped-sensor obs."""
    pg = get_example_model("alarm")
    ve = VariableElimination(pg)
    for label, ev in [
        ("prior BP", {}),
        ("obs(CVP=LOW) -> BP", {"CVP": "LOW"}),
        ("obs(HRBP=LOW, PCWP=HIGH) -> BP", {"HRBP": "LOW", "PCWP": "HIGH"}),
    ]:
        pg_q = ve.query(["BP"], evidence=ev or None, show_progress=False)
        ref = np.array([float(pg_q.get_value(BP=s)) for s in bn.state_names["BP"]])
        ours = bn.query_exact("BP", obs=ev)
        assert np.max(np.abs(ours - ref)) < 1e-10, f"Alarm VE mismatch on {label}: {ours} vs {ref}"
    # Verify Pearl do() invariance on dropped diagnostic sensor CVP
    p_prior = bn.query_exact("BP")
    p_do_cvp = bn.query_exact("BP", do={"CVP": "LOW"})
    assert np.max(np.abs(p_prior - p_do_cvp)) < 1e-12
    print(f"[OK] Exact Alarm BN verified against pgmpy (37 nodes; {len(bn.non_ancestors())} non-ancestors of BP).")


def build_alarm_query_suite(bn: CausalBN, test_data: np.ndarray, seed: int = 0) -> Dict[str, List[Dict]]:
    """Construct structured Alarm query families targeting BP (blood pressure):
      - obs_dropped: observing 1-3 dropped ICU sensors (nodes omitted by C2BM/RelMP!)
      - do_dropped:  intervening on dropped ICU sensors (exact shift = 0.000)
      - do_ancestor: intervening on true causal ancestors of BP
      - mixed:       observing dropped ICU sensors while intervening on an ancestor
    """
    rng = np.random.default_rng(seed)
    idx = bn.node_to_idx
    dropped = bn.non_ancestors("BP")
    ancestors = sorted(bn.ancestors("BP"))
    key_ancestors = [n for n in ["CO", "TPR", "HR", "LVFAILURE", "HYPOVOLEMIA", "ANAPHYLAXIS", "STROKEVOLUME", "CATECHOL"] if n in ancestors]

    suite: Dict[str, List[Dict]] = {
        "obs_dropped": [],
        "do_dropped": [],
        "do_ancestor": [],
        "mixed": [],
    }

    for _ in range(50):
        row = test_data[rng.integers(0, len(test_data))]
        k = int(rng.integers(1, 4))
        chosen = rng.choice(dropped, size=k, replace=False)
        suite["obs_dropped"].append({
            "target": "BP",
            "obs": {str(c): int(row[idx[str(c)]]) for c in chosen},
            "do": {},
        })

    for _ in range(30):
        c = str(rng.choice(dropped))
        v = int(rng.integers(0, bn.cardinalities[c]))
        suite["do_dropped"].append({"target": "BP", "obs": {}, "do": {c: v}})

    for _ in range(50):
        k = int(rng.integers(1, 3))
        pool = key_ancestors if rng.random() < 0.7 else ancestors
        chosen = rng.choice(pool, size=k, replace=False)
        suite["do_ancestor"].append({
            "target": "BP",
            "obs": {},
            "do": {str(c): int(rng.integers(0, bn.cardinalities[str(c)])) for c in chosen},
        })

    for _ in range(50):
        do_var = str(rng.choice(key_ancestors))
        do_val = int(rng.integers(0, bn.cardinalities[do_var]))
        do = {do_var: do_val}
        sample_m = bn.sample_interventional(1, do=do, seed=int(rng.integers(0, 1_000_000)))[0]
        obs_vars = rng.choice(dropped, size=2, replace=False)
        obs = {str(c): int(sample_m[idx[str(c)]]) for c in obs_vars}
        suite["mixed"].append({"target": "BP", "obs": obs, "do": do})

    return suite


def run_part_2a_low_data_mechanisms(
    bn: CausalBN,
    sample_sizes: Sequence[int],
    seeds: Sequence[int],
    device: str = "cpu",
) -> Dict:
    """Compare MLE-CPT, Dirichlet-Smoothed CPTs, Unshared Neural, and Shared-Basis RelFactor
    across training sizes N under the EXACT same Variable Elimination engine."""
    n_val = 1000
    n_test = 2000
    records = []

    for N in sample_sizes:
        for seed in seeds:
            print(f"\n--- Alarm Part 2A | N={N}, seed={seed} ---", flush=True)
            full = bn.sample(max(sample_sizes) + n_val + n_test, seed=seed * 100 + 13)
            train_d = full[:N]
            val_d = full[max(sample_sizes):max(sample_sizes) + n_val]
            test_d = full[max(sample_sizes) + n_val:]

            bn_mle = fit_mle_cpts(bn, train_d)
            bn_sm_u, a_u = fit_smoothed_cpts(bn, train_d, val_d, backoff="uniform")
            bn_sm_m, a_m = fit_smoothed_cpts(bn, train_d, val_d, backoff="marginal")

            # Compact 1-layer neural factors trained on CPU (fast for 37-node lookup loops!)
            best_rel = None
            best_rel_info = None
            for wd in (1e-3, 1e-2, 5e-2):
                _, cand_bn, info = fit_neural_factor_model(
                    bn, train_d, val_d, d_hidden=16, n_bases=8, shared_bases=True,
                    shared_mlp=False, dropout=0.1 if N <= 1000 else 0.0,
                    lr=8e-3, weight_decay=wd, max_epochs=350, patience=35,
                    batch_size=512, seed=seed, device="cpu",
                )
                if best_rel_info is None or info["best_val_nll"] < best_rel_info["best_val_nll"]:
                    best_rel, best_rel_info = cand_bn, {**info, "wd": wd}

            best_unsh = None
            best_unsh_info = None
            for wd in (1e-3, 1e-2, 5e-2):
                _, cand_bn, info = fit_neural_factor_model(
                    bn, train_d, val_d, d_hidden=16, shared_bases=False,
                    shared_mlp=False, dropout=0.1 if N <= 1000 else 0.0,
                    lr=8e-3, weight_decay=wd, max_epochs=350, patience=35,
                    batch_size=512, seed=seed, device="cpu",
                )
                if best_unsh_info is None or info["best_val_nll"] < best_unsh_info["best_val_nll"]:
                    best_unsh, best_unsh_info = cand_bn, {**info, "wd": wd}

            # Empirical-Bayes Dirichlet CPT backed off to the learned RelFactor prior
            bn_rel_eb, a_eb = fit_neural_prior_cpts(bn, train_d, val_d, best_rel)

            models = {
                "MLE-CPT": bn_mle,
                "Smoothed-CPT (Unif)": bn_sm_u,
                "Smoothed-CPT (Marg)": bn_sm_m,
                "UnsharedNeural": best_unsh,
                "RelFactor (8b)": best_rel,
                "RelFactor-Prior CPT": bn_rel_eb,
            }

            # 1. Stratified local CPT evaluation (unseen / rare / common parent configs)
            local_metrics = {
                m: evaluate_cpt_stratified(bn, est, train_d, test_d, rare_threshold=5)
                for m, est in models.items()
            }

            # 2. Downstream Exact-VE query evaluation
            suite = build_alarm_query_suite(bn, test_d, seed=seed * 1000 + N)
            exact_refs = {
                qtype: [bn.query_exact(q["target"], obs=q["obs"], do=q["do"]) for q in qs]
                for qtype, qs in suite.items()
            }
            query_metrics: Dict[str, Dict[str, float]] = {m: {} for m in models}
            for qtype, qs in suite.items():
                refs = exact_refs[qtype]
                for m, est in models.items():
                    tvs = [
                        float(tv_distance(est.query_exact(q["target"], obs=q["obs"], do=q["do"]), ref))
                        for q, ref in zip(qs, refs)
                    ]
                    query_metrics[m][qtype] = float(np.mean(tvs))

            # Quick diagnostic print
            r_unseen_sm = local_metrics["Smoothed-CPT (Marg)"]["row_tv_unseen"]
            r_unseen_rf = local_metrics["RelFactor (8b)"]["row_tv_unseen"]
            q_obs_sm = query_metrics["Smoothed-CPT (Marg)"]["obs_dropped"]
            q_obs_rf = query_metrics["RelFactor (8b)"]["obs_dropped"]
            q_obs_eb = query_metrics["RelFactor-Prior CPT"]["obs_dropped"]
            print(
                f"  Unseen-row TV: Sm(Marg)={r_unseen_sm:.4f} vs RelF={r_unseen_rf:.4f} | "
                f"obsDrop TV: Sm={q_obs_sm:.4f}, RelF={q_obs_rf:.4f}, RelF-Prior={q_obs_eb:.4f}",
                flush=True,
            )

            records.append({
                "N": N,
                "seed": seed,
                "alpha_unif": a_u,
                "alpha_marg": a_m,
                "alpha_eb": a_eb,
                "rel_info": best_rel_info,
                "unsh_info": best_unsh_info,
                "local": local_metrics,
                "queries": query_metrics,
            })

    return {"records": records}


def run_part_2b_inference_comparison(
    bn: CausalBN,
    seeds: Sequence[int],
    n_train: int = 2000,
    device: str = "cpu",
) -> Dict:
    """Separate approximate inference comparison on FIXED Alarm RelFactor weights:
    Exact VE vs. Ordinary Damped Loopy BP vs. Learned BPNN (T in {5, 10, 20})."""
    per_seed = []
    for seed in seeds:
        print(f"\n--- Alarm Part 2B (Inference Comparison: Exact VE vs BP vs Learned BPNN) | seed={seed} ---", flush=True)
        full = bn.sample(n_train + 1000 + 2000, seed=seed * 100 + 13)
        train_d = full[:n_train]
        val_d = full[n_train:n_train + 1000]
        test_d = full[n_train + 1000:]

        _, bn_rel, _ = fit_neural_factor_model(
            bn, train_d, val_d, d_hidden=16, n_bases=8, shared_bases=True,
            lr=8e-3, weight_decay=1e-2, max_epochs=350, patience=35, seed=seed, device="cpu",
        )
        suite = build_alarm_query_suite(bn, test_d, seed=seed * 1000 + 99)

        # Reference is Exact VE on the SAME learned bn_rel factors (isolating inference error!)
        t0 = time.perf_counter()
        ve_refs = {
            qtype: [bn_rel.query_exact(q["target"], obs=q["obs"], do=q["do"]) for q in qs]
            for qtype, qs in suite.items()
        }
        ve_ms = (time.perf_counter() - t0) * 1000.0 / sum(len(qs) for qs in suite.values())

        bp_results = {"Exact VE": {"ms_per_query": ve_ms, "tv_to_ve": {k: 0.0 for k in suite}}}
        for T in (5, 10, 20):
            bp_ord = CausalFactorGraphBP(bn_rel, n_iters=T, init_damping=0.5, learnable=False, device="cpu")
            bp_lrn = fit_learned_bpnn(bn_rel, train_d, val_d, n_iters=T, n_epochs=20, batch_size=512, seed=seed, device="cpu")

            for name, engine in [(f"Damped BP (T={T})", bp_ord), (f"Learned BPNN (T={T})", bp_lrn)]:
                t_start = time.perf_counter()
                tvs = {}
                for qtype, qs in suite.items():
                    preds = engine.query_batch(qs)
                    tvs[qtype] = float(np.mean([tv_distance(p, r) for p, r in zip(preds, ve_refs[qtype])]))
                ms_q = (time.perf_counter() - t_start) * 1000.0 / sum(len(qs) for qs in suite.values())
                bp_results[name] = {"ms_per_query": ms_q, "tv_to_ve": tvs}

        per_seed.append({"seed": seed, "inference": bp_results})
    return {"per_seed": per_seed}


def _batched_bp_queries(engine: CausalFactorGraphBP, bn: CausalBN, qs: Sequence[Dict]) -> List[np.ndarray]:
    B = len(qs)
    N = len(bn.nodes)
    idx = bn.node_to_idx
    obs_m = torch.zeros((B, N), dtype=torch.bool, device=engine.dev)
    do_m = torch.zeros((B, N), dtype=torch.bool, device=engine.dev)
    vals = torch.zeros((B, N), dtype=torch.long, device=engine.dev)
    for b, q in enumerate(qs):
        for k, v in q["do"].items():
            do_m[b, idx[k]] = True
            vals[b, idx[k]] = bn.state_index(k, v)
        for k, v in q["obs"].items():
            if k not in q["do"]:
                obs_m[b, idx[k]] = True
                vals[b, idx[k]] = bn.state_index(k, v)
    with torch.no_grad():
        beliefs = engine.forward_beliefs(obs_m, do_m, vals)
    out = []
    for b, q in enumerate(qs):
        out.append(beliefs[q["target"]][b].cpu().numpy().astype(np.float64))
    return out


def run_part_2c_alarm_cbm_contrast(
    bn: CausalBN,
    seeds: Sequence[int],
    n_train: int = 7000,
    device: str = "cpu",
) -> Dict:
    """Compare C2BM, C2BM-RelMP, SCBM, and ContinuousFactorCBM on Alarm dropped-sensor obs vs do."""
    roots = [n for n in bn.nodes if not bn.parents[n]]
    dropped = bn.non_ancestors("BP")
    # Key ICU diagnostic sensors dropped by C2BM/RelMP:
    icu_sensors = ["HRBP", "HREKG", "HRSAT", "CVP", "PCWP", "LVEDVOLUME"]
    per_seed = []

    for seed in seeds:
        print(f"\n--- Alarm Part 2C (CBM Contrast on Dropped ICU Sensors) | seed={seed} ---")
        full = bn.sample(n_train + 1000 + 1000, seed=seed * 100 + 29)
        train_d = full[:n_train]
        val_d = full[n_train:n_train + 1000]
        test_d = full[n_train + 1000:]

        ae_r = TrainOnlyAutoencoderBundle(
            bn, selected_vars=roots, latent_dim=64, noise_level=0.5, epochs=600, seed=seed, device=device
        ).fit(train_d)
        x_tr = ae_r.encode(train_d, seed=seed * 10 + 1)
        x_va = ae_r.encode(val_d, seed=seed * 10 + 2)
        x_te = ae_r.encode(test_d, seed=seed * 10 + 3)

        _, bn_rel, _ = fit_neural_factor_model(
            bn, train_d, val_d, d_hidden=16, n_bases=8, shared_bases=True,
            lr=8e-3, weight_decay=5e-3, max_epochs=350, patience=35, seed=seed, device="cpu",
        )
        c2bm, lbls = train_repo_cbm(
            "c2bm", bn, x_tr, train_d, x_va, val_d,
            hidden_size=32, concept_hidden_size=8, lr=4e-4, max_epochs=250, seed=seed, device=device
        )
        relmp, _ = train_repo_cbm(
            "relmp", bn, x_tr, train_d, x_va, val_d,
            hidden_size=32, concept_hidden_size=8, lr=4e-4, max_epochs=250, seed=seed, device=device
        )
        scbm, _ = train_repo_cbm(
            "scbm", bn, x_tr, train_d, x_va, val_d,
            hidden_size=64, lr=4e-4, max_epochs=150, seed=seed, device=device
        )
        fg_cbm = train_continuous_factor_cbm(
            bn_rel, x_tr, train_d, x_va, val_d,
            unary_vars=roots, hidden_size=64, n_bp_iters=10, max_epochs=100, batch_size=512, seed=seed, device="cpu"
        )

        idx = bn.node_to_idx
        y_true = test_d[:, idx["BP"]]
        B = len(x_te)
        N = len(bn.nodes)
        xt = torch.tensor(x_te, dtype=torch.float32, device=torch.device("cpu"))
        vals_true = torch.tensor(test_d, dtype=torch.long, device=torch.device("cpu"))

        # 1. Baseline (roots-only x)
        with torch.no_grad():
            p_fg_base = fg_cbm(xt)["BP"].cpu().numpy()
        p_c2_base, _ = predict_repo_cbm(c2bm, lbls, x_te, {}, device=device)
        p_rm_base, _ = predict_repo_cbm(relmp, lbls, x_te, {}, device=device)
        p_sc_base, _ = predict_repo_cbm(scbm, lbls, x_te, {}, device=device)

        # 2. Observe the 6 dropped ICU sensors (true test values per patient)
        obs_m_icu = torch.zeros((B, N), dtype=torch.bool, device=xt.device)
        for s in icu_sensors:
            obs_m_icu[:, idx[s]] = True
        with torch.no_grad():
            p_fg_obs_icu = fg_cbm(xt, obs_mask=obs_m_icu, values=vals_true)["BP"].cpu().numpy()

        # Also evaluate per-sample interventions on icu_sensors for repo models
        p_c2_icu = _predict_repo_per_sample(c2bm, lbls, x_te, test_d, bn, icu_sensors, device=device)
        p_rm_icu = _predict_repo_per_sample(relmp, lbls, x_te, test_d, bn, icu_sensors, device=device)
        p_sc_icu = _predict_repo_per_sample(scbm, lbls, x_te, test_d, bn, icu_sensors, device=device)

        # 3. Intervene do(CVP=LOW, HRBP=LOW) on dropped ICU sensors -> true shift MUST be 0.000!
        do_icu_fixed = {"CVP": bn.state_index("CVP", "LOW"), "HRBP": bn.state_index("HRBP", "LOW")}
        do_m_fixed = torch.zeros((B, N), dtype=torch.bool, device=xt.device)
        vals_fixed = torch.zeros((B, N), dtype=torch.long, device=xt.device)
        for k, v in do_icu_fixed.items():
            do_m_fixed[:, idx[k]] = True
            vals_fixed[:, idx[k]] = v
        with torch.no_grad():
            p_fg_do_icu = fg_cbm(xt, do_mask=do_m_fixed, values=vals_fixed)["BP"].cpu().numpy()
        p_c2_do_icu, _ = predict_repo_cbm(c2bm, lbls, x_te, do_icu_fixed, device=device)
        p_rm_do_icu, _ = predict_repo_cbm(relmp, lbls, x_te, do_icu_fixed, device=device)
        p_sc_do_icu, _ = predict_repo_cbm(scbm, lbls, x_te, do_icu_fixed, device=device)

        # 4. Intervene do(CO=true, TPR=true) (direct parents of BP!) -> should boost BP strongly
        bp_parents = bn.parents["BP"]
        do_m_pa = torch.zeros((B, N), dtype=torch.bool, device=xt.device)
        for p in bp_parents:
            do_m_pa[:, idx[p]] = True
        with torch.no_grad():
            p_fg_do_pa = fg_cbm(xt, do_mask=do_m_pa, values=vals_true)["BP"].cpu().numpy()
        p_c2_do_pa = _predict_repo_per_sample(c2bm, lbls, x_te, test_d, bn, bp_parents, device=device)
        p_rm_do_pa = _predict_repo_per_sample(relmp, lbls, x_te, test_d, bn, bp_parents, device=device)
        p_sc_do_pa = _predict_repo_per_sample(scbm, lbls, x_te, test_d, bn, bp_parents, device=device)

        def acc(p):
            return float((p.argmax(axis=1) == y_true).mean())

        res_s = {}
        for name, pb, po, pdo, ppa in [
            ("FactorGraph-CBM (RelFactor)", p_fg_base, p_fg_obs_icu, p_fg_do_icu, p_fg_do_pa),
            ("C2BM", p_c2_base, p_c2_icu, p_c2_do_icu, p_c2_do_pa),
            ("C2BM-RelMP", p_rm_base, p_rm_icu, p_rm_do_icu, p_rm_do_pa),
            ("SCBM", p_sc_base, p_sc_icu, p_sc_do_icu, p_sc_do_pa),
        ]:
            res_s[name] = {
                "acc_base": acc(pb),
                "acc_obs_6_dropped_icu": acc(po),
                "gain_obs_dropped_icu": acc(po) - acc(pb),
                "spurious_shift_do_dropped_icu": float(tv_distance(pdo, pb).mean()),
                "acc_do_bp_parents": acc(ppa),
            }
        per_seed.append({"seed": seed, "models": res_s})

    return {"icu_sensors": icu_sensors, "dropped_count": len(dropped), "per_seed": per_seed}


@torch.no_grad()
def _predict_repo_per_sample(
    model: torch.nn.Module,
    labels: Sequence[str],
    x: np.ndarray,
    data_int: np.ndarray,
    bn: CausalBN,
    concept_subset: Sequence[str],
    device: str = "cpu",
) -> np.ndarray:
    dev = torch.device(device)
    model.eval()
    B = x.shape[0]
    c_names = list(labels[:-1])
    idx = bn.node_to_idx
    c_val = torch.zeros((B, len(c_names)), dtype=torch.float32, device=dev)
    i_idx = torch.zeros((B, len(c_names)), dtype=torch.float32, device=dev)
    for cname in concept_subset:
        j = c_names.index(cname)
        c_val[:, j] = torch.tensor(data_int[:, idx[cname]], dtype=torch.float32, device=dev)
        i_idx[:, j] = 1.0
    xt = torch.tensor(x, dtype=torch.float32, device=dev)
    from src.models.scbm import SCBM
    if isinstance(model, SCBM):
        with torch.enable_grad():
            y_out, c_out = model(xt, c_val, i_idx)
    else:
        y_out, c_out = model(xt, c_val, i_idx)
    y_probs, _ = model.filter_output_for_metric(y_out, c_out)
    return y_probs.detach().cpu().numpy().astype(np.float64)


def run_part_3_active_observation(
    bn: CausalBN,
    n_test_patients: int = 200,
    max_steps: int = 12,
    seed: int = 1,
) -> Dict:
    """Phase 3 Add-On: Active Observation (EIG) vs. Active do-Sensitivity vs. Topological vs. Random.

    Uses Exact VE on the full BN to cleanly isolate the value of *observing* concepts
    (including non-ancestor diagnostic sensors like xray / ICU monitors) vs. static
    topological ancestor ordering and do()-based querying.
    """
    print(f"\n--- Phase 3 Active Observation vs. Active Intervention ({bn.name}) ---")
    target = bn.target
    concepts = [n for n in bn.nodes if n != target]
    ancestors = [n for n in bn.nodes if n in bn.ancestors(target)]
    non_anc = set(bn.non_ancestors(target))
    idx = bn.node_to_idx

    test_d = bn.sample(n_test_patients, seed=seed * 1000 + 77)
    steps = min(max_steps, len(concepts))

    # Precompute static marginal MI(target; c) and static do-sensitivity for initial step diagnostics
    p_y0 = bn.query_exact(target)
    h_y0 = float(entropy_bits(p_y0))
    init_obs_eig = {}
    init_do_sens = {}
    for c in concepts:
        pc = bn.query_exact(c)
        h_after = 0.0
        do_tv = 0.0
        for v in range(bn.cardinalities[c]):
            py_obs = bn.query_exact(target, obs={c: v})
            h_after += float(pc[v]) * float(entropy_bits(py_obs))
            py_do = bn.query_exact(target, do={c: v})
            do_tv += float(pc[v]) * float(tv_distance(py_do, p_y0))
        init_obs_eig[c] = h_y0 - h_after
        init_do_sens[c] = do_tv

    policies = ["active_obs_eig", "active_do_sens", "static_topo_anc", "random"]
    rng = np.random.default_rng(seed)
    acc_curves = {pol: np.zeros(steps + 1) for pol in policies}
    nll_curves = {pol: np.zeros(steps + 1) for pol in policies}
    picked_non_anc_frac = {pol: np.zeros(steps) for pol in policies}
    first_picks = {pol: {} for pol in policies}

    # For speed on Alarm, evaluate active greedy selection on 80 patients (exact VE per step)
    n_eval = min(n_test_patients, 80 if bn.name == "alarm" else 200)
    for b in range(n_eval):
        row = test_d[b]
        y_true = int(row[idx[target]])

        for pol in policies:
            obs: Dict[str, int] = {}
            remaining = list(concepts)
            p_cur = p_y0.copy()
            acc_curves[pol][0] += float(int(np.argmax(p_cur)) == y_true)
            nll_curves[pol][0] += float(-np.log(max(p_cur[y_true], 1e-12)))

            topo_queue = list(ancestors) + [c for c in concepts if c not in ancestors]
            rand_queue = list(rng.permutation(concepts))

            for t in range(steps):
                if pol == "static_topo_anc":
                    chosen = topo_queue[t]
                elif pol == "random":
                    chosen = str(rand_queue[t])
                elif pol == "active_obs_eig":
                    # Greedy expected reduction in target entropy from OBSERVING c
                    h_cur = float(entropy_bits(p_cur))
                    best_c, best_score = remaining[0], -1.0
                    for c in remaining:
                        pc = bn.query_exact(c, obs=obs)
                        # Skip already-deterministic concepts
                        if float(np.max(pc)) > 0.9999:
                            score = 0.0
                        else:
                            h_exp = 0.0
                            for v in range(bn.cardinalities[c]):
                                if pc[v] > 1e-9:
                                    py_v = bn.query_exact(target, obs={**obs, c: v})
                                    h_exp += float(pc[v]) * float(entropy_bits(py_v))
                            score = h_cur - h_exp
                        if score > best_score:
                            best_score = score
                            best_c = c
                    chosen = best_c
                elif pol == "active_do_sens":
                    # Greedy score using do-sensitivity * entropy (assigns 0 to non-ancestors!)
                    best_c, best_score = remaining[0], -1.0
                    for c in remaining:
                        if c in non_anc:
                            score = 0.0
                        else:
                            pc = bn.query_exact(c, obs=obs)
                            hc = float(entropy_bits(pc))
                            if hc < 1e-6:
                                score = 0.0
                            else:
                                exp_tv = 0.0
                                for v in range(bn.cardinalities[c]):
                                    if pc[v] > 1e-9:
                                        py_do = bn.query_exact(target, obs=obs, do={c: v})
                                        exp_tv += float(pc[v]) * float(tv_distance(py_do, p_cur))
                                score = hc * exp_tv
                        if score > best_score:
                            best_score = score
                            best_c = c
                    chosen = best_c

                remaining.remove(chosen)
                if t == 0:
                    first_picks[pol][chosen] = first_picks[pol].get(chosen, 0) + 1
                if chosen in non_anc:
                    picked_non_anc_frac[pol][t] += 1.0

                # Reveal the true observed value of the queried concept
                obs[chosen] = int(row[idx[chosen]])
                p_cur = bn.query_exact(target, obs=obs)
                acc_curves[pol][t + 1] += float(int(np.argmax(p_cur)) == y_true)
                nll_curves[pol][t + 1] += float(-np.log(max(p_cur[y_true], 1e-12)))

    return {
        "bn": bn.name,
        "n_eval": n_eval,
        "steps": steps,
        "init_obs_eig": dict(sorted(init_obs_eig.items(), key=lambda kv: -kv[1])),
        "init_do_sens": dict(sorted(init_do_sens.items(), key=lambda kv: -kv[1])),
        "non_ancestors": sorted(non_anc),
        "acc_curves": {pol: (arr / n_eval).tolist() for pol, arr in acc_curves.items()},
        "nll_curves": {pol: (arr / n_eval).tolist() for pol, arr in nll_curves.items()},
        "non_anc_pick_rate": {pol: (arr / n_eval).tolist() for pol, arr in picked_non_anc_frac.items()},
        "first_picks": first_picks,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--sample_sizes", type=int, nargs="+", default=[250, 500, 1000, 2000, 7000])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip_2ab", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bn_alarm = load_benchmark_bn("alarm")
    verify_alarm_against_pgmpy(bn_alarm)

    if args.skip_2ab and (RESULTS_DIR / "part_2a_low_data.json").exists() and (RESULTS_DIR / "part_2b_inference.json").exists():
        res_2a = json.load(open(RESULTS_DIR / "part_2a_low_data.json"))
        res_2b = json.load(open(RESULTS_DIR / "part_2b_inference.json"))
        print("[OK] Loaded existing part_2a_low_data.json and part_2b_inference.json", flush=True)
    else:
        res_2a = run_part_2a_low_data_mechanisms(bn_alarm, args.sample_sizes, args.seeds, device=args.device)
        with open(RESULTS_DIR / "part_2a_low_data.json", "w") as f:
            json.dump(res_2a, f, indent=2)

        res_2b = run_part_2b_inference_comparison(bn_alarm, args.seeds, n_train=2000, device=args.device)
        with open(RESULTS_DIR / "part_2b_inference.json", "w") as f:
            json.dump(res_2b, f, indent=2)

    res_2c = run_part_2c_alarm_cbm_contrast(bn_alarm, args.seeds[:3], n_train=7000, device=args.device)
    with open(RESULTS_DIR / "part_2c_cbm_contrast.json", "w") as f:
        json.dump(res_2c, f, indent=2)

    bn_asia = load_benchmark_bn("asia")
    res_3_asia = run_part_3_active_observation(bn_asia, n_test_patients=200, max_steps=7, seed=1)
    res_3_alarm = run_part_3_active_observation(bn_alarm, n_test_patients=80, max_steps=10, seed=1)
    with open(RESULTS_DIR / "part_3_active.json", "w") as f:
        json.dump({"asia": res_3_asia, "alarm": res_3_alarm}, f, indent=2)

    # Print summary for Part 2A
    print("\n=== ALARM PART 2A: STRATIFIED CPT ROW TV & DOWNSTREAM EXACT-VE QUERY TV (5-seed mean) ===")
    mnames = list(res_2a["records"][0]["local"].keys())
    for N in args.sample_sizes:
        recs = [r for r in res_2a["records"] if r["N"] == N]
        print(f"\nN = {N}:")
        print(f"{'Model':25s} | {'RowUnseen':>9s} | {'RowRare':>8s} | {'RowCommon':>9s} | {'TestNLL':>8s} | {'obsDrop':>8s} | {'doAnc':>8s} | {'mixed':>8s}")
        for m in mnames:
            ru = np.nanmean([r["local"][m]["row_tv_unseen"] for r in recs])
            rr = np.nanmean([r["local"][m]["row_tv_rare"] for r in recs])
            rc = np.nanmean([r["local"][m]["row_tv_common"] for r in recs])
            nl = np.mean([r["local"][m]["joint_test_nll"] for r in recs])
            qo = np.mean([r["queries"][m]["obs_dropped"] for r in recs])
            qd = np.mean([r["queries"][m]["do_ancestor"] for r in recs])
            qm = np.mean([r["queries"][m]["mixed"] for r in recs])
            print(f"{m:25s} | {ru:9.4f} | {rr:8.4f} | {rc:9.4f} | {nl:8.3f} | {qo:8.4f} | {qd:8.4f} | {qm:8.4f}")

    print(f"\nSaved Phase 2 & 3 results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
