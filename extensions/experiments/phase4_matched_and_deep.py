"""Phase 4 — Follow-Up Decisive Experiments:

  A. Matched Alarm Factor-Mechanism Comparison (N=500 scarce data & N=7000 full data, 5 seeds):
     Freezes ONE identical calibrated root-sensor encoder across True BN Oracle,
     Smoothed-CPT (Unif), Smoothed-CPT (Marg), UnsharedNeural, RelFactor (8b), and
     RelFactor-Prior CPT, plus matched end-to-end ContinuousFactorCBM runs.
     Scores all models on base, obs(6 dropped ICU sensors), mixed obs(ICU)+do(anc),
     and rare-parent-config interventional/mixed queries (both accuracy & TV to oracle).

  B. Fair Validation-Tuned Ordinary Damped BP vs. Learned BPNN (Alarm, 5 seeds, T=5,10,20):
     Grid-searches scalar damping gamma in {0.2..1.0} on validation masked NLL (and
     reports oracle-val-VE scalar damping), then compares on a FRESH held-out test query suite.

  C. Learned-Model Bedside-Sensors-Only Active Observation on Alarm (using learned
     RelFactor-Prior CPT, restricting queries to clinically measurable bedside monitors)
     + 3rd-BN Validation on Sachs (obs(Jnk, P38) vs. do(Jnk, P38) vs. do(Erk), 5 seeds).

  D. Basis & Edge-Coefficient Interpretability of RelFactor on 37-node Alarm.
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
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bn_exact import CausalBN, entropy_bits, load_benchmark_bn, tv_distance
from cbm_baselines import (
    TrainOnlyAutoencoderBundle,
    predict_repo_cbm,
    train_continuous_factor_cbm,
    train_repo_cbm,
)
from factors import (
    count_parent_configs,
    fit_mle_cpts,
    fit_neural_factor_model,
    fit_neural_prior_cpts,
    fit_smoothed_cpts,
)
from inference_bp import CausalFactorGraphBP, fit_learned_bpnn
from phase2_alarm import _predict_repo_per_sample, build_alarm_query_suite


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "factor_graph" / "phase4"


# =============================================================================
# Helper: Single Calibrated Root-Sensor Encoder (Shared Identically Across Models)
# =============================================================================
class CalibratedSensorEncoder(nn.Module):
    """Maps continuous input x -> calibrated posterior q_i(C_i | x) for selected vars.

    Converts q_i(C_i | x) into prior-removed unary likelihood ratios:
        phi_i(C_i; x) = q_i(C_i | x) / p_train(C_i)
    so plugging phi_i into ANY CausalBN factor graph avoids double-counting root priors!
    """

    def __init__(self, bn: CausalBN, vars_list: Sequence[str], in_dim: int, hidden: int = 64):
        super().__init__()
        self.bn = bn
        self.vars_list = list(vars_list)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.heads = nn.ModuleDict({v: nn.Linear(hidden, bn.cardinalities[v]) for v in self.vars_list})
        self.train_marginals: Dict[str, np.ndarray] = {}

    def fit_sensor(
        self,
        x_train: np.ndarray,
        data_train: np.ndarray,
        x_val: np.ndarray,
        data_val: np.ndarray,
        seed: int = 0,
        max_epochs: int = 200,
        patience: int = 25,
        lr: float = 2e-3,
    ) -> "CalibratedSensorEncoder":
        torch.manual_seed(seed)
        np.random.seed(seed)
        idx = self.bn.node_to_idx
        for v in self.vars_list:
            K = self.bn.cardinalities[v]
            cnt = np.bincount(data_train[:, idx[v]], minlength=K).astype(np.float64)
            self.train_marginals[v] = (cnt + 0.5) / (cnt.sum() + 0.5 * K)

        xtr = torch.tensor(x_train, dtype=torch.float32)
        dtr = torch.tensor(data_train, dtype=torch.long)
        xva = torch.tensor(x_val, dtype=torch.float32)
        dva = torch.tensor(data_val, dtype=torch.long)

        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-3)
        N = len(xtr)
        bs = min(256, N)
        best_val = float("inf")
        best_state = None
        bad = 0
        for _ in range(max_epochs):
            self.train()
            perm = torch.randperm(N)
            for s in range(0, N, bs):
                ib = perm[s:s + bs]
                h = self.net(xtr[ib])
                loss = sum(F.cross_entropy(self.heads[v](h), dtr[ib, idx[v]]) for v in self.vars_list)
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.eval()
            with torch.no_grad():
                hv = self.net(xva)
                vloss = float(sum(F.cross_entropy(self.heads[v](hv), dva[:, idx[v]]) for v in self.vars_list).item())
            if vloss < best_val - 1e-5:
                best_val = vloss
                best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
        assert best_state is not None
        self.load_state_dict(best_state)
        self.eval()
        return self

    @torch.no_grad()
    def unary_likelihood_ratios(self, x: np.ndarray) -> List[Dict[str, np.ndarray]]:
        """Return per-sample dict {var: q(C_i|x) / p_train(C_i)} clipped and max-normalized."""
        self.eval()
        h = self.net(torch.tensor(x, dtype=torch.float32))
        B = len(x)
        per_var = {}
        for v in self.vars_list:
            q = F.softmax(self.heads[v](h), dim=-1).numpy().astype(np.float64)
            ratio = np.clip(q, 1e-6, 1.0) / np.clip(self.train_marginals[v][None, :], 1e-4, 1.0)
            ratio = ratio / np.maximum(ratio.max(axis=-1, keepdims=True), 1e-12)
            per_var[v] = ratio
        return [{v: per_var[v][b] for v in self.vars_list} for b in range(B)]


# =============================================================================
# Experiment A: Matched Alarm Factor-Mechanism Comparison (N=500 and N=7000)
# =============================================================================
def run_exp_a_matched_alarm(
    bn: CausalBN,
    sample_sizes: Sequence[int] = (500, 7000),
    seeds: Sequence[int] = (1, 2, 3, 4, 5),
) -> Dict:
    """Identical frozen sensor encoder + identical inference settings across all factor families.
    Also runs matched end-to-end ContinuousFactorCBM swapping only the factor family."""
    roots = [n for n in bn.nodes if not bn.parents[n]]
    icu_sensors = ["HRBP", "HREKG", "HRSAT", "CVP", "PCWP", "LVEDVOLUME"]
    key_anc = ["CO", "TPR", "HR", "LVFAILURE", "HYPOVOLEMIA", "ANAPHYLAXIS", "STROKEVOLUME"]
    idx = bn.node_to_idx
    records = []

    for N in sample_sizes:
        for seed in seeds:
            print(f"\n--- Exp A (Matched Alarm) | N={N}, seed={seed} ---", flush=True)
            full = bn.sample(max(sample_sizes) + 1000 + 1000, seed=seed * 100 + 41)
            train_d = full[:N]
            val_d = full[max(sample_sizes):max(sample_sizes) + 1000]
            test_d = full[max(sample_sizes) + 1000:]

            # 1. Fit ONE shared train-only autoencoder & ONE frozen calibrated root-sensor encoder
            ae = TrainOnlyAutoencoderBundle(
                bn, selected_vars=roots, latent_dim=64, noise_level=0.5,
                epochs=500, seed=seed, device="cpu",
            ).fit(train_d)
            x_tr = ae.encode(train_d, seed=seed * 10 + 1)
            x_va = ae.encode(val_d, seed=seed * 10 + 2)
            x_te = ae.encode(test_d, seed=seed * 10 + 3)

            sensor_enc = CalibratedSensorEncoder(bn, roots, in_dim=x_tr.shape[1], hidden=64).fit_sensor(
                x_tr, train_d, x_va, val_d, seed=seed
            )
            n_ev = 250
            soft_te = sensor_enc.unary_likelihood_ratios(x_te[:n_ev])

            # 2. Fit all 5 factor families on the EXACT same observational training data
            bn_sm_u, a_u = fit_smoothed_cpts(bn, train_d, val_d, backoff="uniform")
            bn_sm_m, a_m = fit_smoothed_cpts(bn, train_d, val_d, backoff="marginal")

            best_unsh, u_val = None, float("inf")
            for wd in (1e-3, 1e-2, 5e-2):
                _, cand, info = fit_neural_factor_model(
                    bn, train_d, val_d, d_hidden=16, shared_bases=False,
                    dropout=0.1 if N <= 1000 else 0.0, lr=8e-3, weight_decay=wd,
                    max_epochs=350, patience=35, batch_size=512, seed=seed, device="cpu",
                )
                if info["best_val_nll"] < u_val:
                    best_unsh, u_val = cand, info["best_val_nll"]

            best_rel, r_val = None, float("inf")
            for wd in (1e-3, 1e-2, 5e-2):
                _, cand, info = fit_neural_factor_model(
                    bn, train_d, val_d, d_hidden=16, n_bases=8, shared_bases=True,
                    dropout=0.1 if N <= 1000 else 0.0, lr=8e-3, weight_decay=wd,
                    max_epochs=350, patience=35, batch_size=512, seed=seed, device="cpu",
                )
                if info["best_val_nll"] < r_val:
                    best_rel, r_val = cand, info["best_val_nll"]

            bn_rel_eb, a_eb = fit_neural_prior_cpts(bn, train_d, val_d, best_rel)

            factor_models = {
                "True BN (Oracle)": bn,
                "Smoothed-CPT (Unif)": bn_sm_u,
                "Smoothed-CPT (Marg)": bn_sm_m,
                "UnsharedNeural": best_unsh,
                "RelFactor (8b)": best_rel,
                "RelFactor-Prior CPT": bn_rel_eb,
            }

            # 3. Protocol A: Identical Frozen Sensor Encoder + Exact VE on n_ev=250 test patients
            y_true = test_d[:n_ev, idx["BP"]]
            rng = np.random.default_rng(seed * 1000 + N)

            # Build mixed queries: obs(6 dropped ICU) + do(1 key ancestor) using interventional samples
            n_mix = 100
            mix_do = []
            mix_obs = []
            mix_soft = []
            mix_y = []
            for _ in range(n_mix):
                dv = str(rng.choice(key_anc))
                dval = int(rng.integers(0, bn.cardinalities[dv]))
                do_d = {dv: dval}
                samp = bn.sample_interventional(1, do=do_d, seed=int(rng.integers(0, 1_000_000)))
                x_m = ae.encode(samp, seed=int(rng.integers(0, 1_000_000)))
                se_m = sensor_enc.unary_likelihood_ratios(x_m)[0]
                obs_d = {s: int(samp[0, idx[s]]) for s in icu_sensors}
                mix_do.append(do_d)
                mix_obs.append(obs_d)
                mix_soft.append(se_m)
                mix_y.append(int(samp[0, idx["BP"]]))
            mix_y_arr = np.array(mix_y)

            # Build RARE-regime interventional queries: find rare/unseen parent configs of BP or its parents
            tr_counts = count_parent_configs(bn, train_d)
            rare_qs = []
            for target_node in ["BP", "CO", "STROKEVOLUME", "CATECHOL", "HR", "TPR"]:
                ps = bn.parents[target_node]
                if len(ps) < 2:
                    continue
                pa_cnt = tr_counts[target_node].sum(axis=-1)
                rare_coords = np.argwhere(pa_cnt <= 2)
                if len(rare_coords) == 0:
                    continue
                chosen_idx = rng.choice(len(rare_coords), size=min(15, len(rare_coords)), replace=False)
                for ci in chosen_idx:
                    coord = rare_coords[ci]
                    do_d = {p: int(v) for p, v in zip(ps, coord)}
                    rare_qs.append({"target": "BP", "obs": {}, "do": do_d})

            # Evaluate Oracle reference first
            ref_base = np.array([bn.query_exact("BP", soft_evidence=soft_te[i]) for i in range(n_ev)])
            ref_icu = np.array([
                bn.query_exact("BP", obs={s: int(test_d[i, idx[s]]) for s in icu_sensors}, soft_evidence=soft_te[i])
                for i in range(n_ev)
            ])
            ref_mix = np.array([
                bn.query_exact("BP", obs=mix_obs[i], do=mix_do[i], soft_evidence=mix_soft[i])
                for i in range(n_mix)
            ])
            ref_rare = np.array([bn.query_exact(q["target"], do=q["do"]) for q in rare_qs]) if rare_qs else None

            frozen_res = {}
            for mname, est in factor_models.items():
                p_base = np.array([est.query_exact("BP", soft_evidence=soft_te[i]) for i in range(n_ev)])
                p_icu = np.array([
                    est.query_exact("BP", obs={s: int(test_d[i, idx[s]]) for s in icu_sensors}, soft_evidence=soft_te[i])
                    for i in range(n_ev)
                ])
                p_mix = np.array([
                    est.query_exact("BP", obs=mix_obs[i], do=mix_do[i], soft_evidence=mix_soft[i])
                    for i in range(n_mix)
                ])
                p_do_drop = np.array([
                    est.query_exact(
                        "BP",
                        do={"CVP": bn.state_index("CVP", "LOW"), "HRBP": bn.state_index("HRBP", "LOW")},
                        soft_evidence=soft_te[i],
                    )
                    for i in range(50)
                ])
                rare_tv = float(
                    np.mean([tv_distance(est.query_exact(q["target"], do=q["do"]), r) for q, r in zip(rare_qs, ref_rare)])
                ) if rare_qs else float("nan")

                frozen_res[mname] = {
                    "acc_base": float((p_base.argmax(1) == y_true).mean()),
                    "acc_obs_icu": float((p_icu.argmax(1) == y_true).mean()),
                    "gain_obs_icu": float((p_icu.argmax(1) == y_true).mean() - (p_base.argmax(1) == y_true).mean()),
                    "tv_base_to_oracle": float(tv_distance(p_base, ref_base).mean()),
                    "tv_obs_icu_to_oracle": float(tv_distance(p_icu, ref_icu).mean()),
                    "acc_mixed": float((p_mix.argmax(1) == mix_y_arr).mean()),
                    "tv_mixed_to_oracle": float(tv_distance(p_mix, ref_mix).mean()),
                    "tv_rare_do_to_oracle": rare_tv,
                    "spurious_do_icu_shift": float(tv_distance(p_do_drop, p_base[:50]).mean()),
                }

            # 4. Protocol B: Matched End-to-End ContinuousFactorCBM (identical init, BP T=10, unary_vars=roots)
            e2e_res = {}
            N_nodes = len(bn.nodes)
            xt_ev = torch.tensor(x_te[:n_ev], dtype=torch.float32)
            vals_ev = torch.tensor(test_d[:n_ev], dtype=torch.long)
            obs_m_icu = torch.zeros((n_ev, N_nodes), dtype=torch.bool)
            for s in icu_sensors:
                obs_m_icu[:, idx[s]] = True
            for mname in ["Smoothed-CPT (Marg)", "UnsharedNeural", "RelFactor (8b)", "RelFactor-Prior CPT"]:
                fg = train_continuous_factor_cbm(
                    factor_models[mname], x_tr, train_d, x_va, val_d,
                    unary_vars=roots, hidden_size=64, n_bp_iters=10,
                    max_epochs=60, patience=12, batch_size=1024, seed=seed, device="cpu",
                )
                with torch.no_grad():
                    pb = fg(xt_ev)["BP"].numpy()
                    po = fg(xt_ev, obs_mask=obs_m_icu, values=vals_ev)["BP"].numpy()
                e2e_res[mname] = {
                    "acc_base": float((pb.argmax(1) == y_true).mean()),
                    "acc_obs_icu": float((po.argmax(1) == y_true).mean()),
                    "gain_obs_icu": float((po.argmax(1) == y_true).mean() - (pb.argmax(1) == y_true).mean()),
                    "tv_obs_icu_to_oracle": float(tv_distance(po, ref_icu).mean()),
                }

            print(
                f"  [FrozenEnc N={N}] obsICU TV: Sm(U)={frozen_res['Smoothed-CPT (Unif)']['tv_obs_icu_to_oracle']:.4f}, "
                f"Sm(M)={frozen_res['Smoothed-CPT (Marg)']['tv_obs_icu_to_oracle']:.4f}, "
                f"RelF={frozen_res['RelFactor (8b)']['tv_obs_icu_to_oracle']:.4f}, "
                f"RelF-Prior={frozen_res['RelFactor-Prior CPT']['tv_obs_icu_to_oracle']:.4f} | "
                f"rareDo TV: Sm(M)={frozen_res['Smoothed-CPT (Marg)']['tv_rare_do_to_oracle']:.4f} vs "
                f"RelF-Prior={frozen_res['RelFactor-Prior CPT']['tv_rare_do_to_oracle']:.4f}",
                flush=True,
            )

            records.append({
                "N": N,
                "seed": seed,
                "n_rare_qs": len(rare_qs),
                "frozen_encoder": frozen_res,
                "e2e_factor_cbm": e2e_res,
            })

    return {"records": records}


# =============================================================================
# Experiment B: Fair Val-Tuned Ordinary Damped BP vs. Learned BPNN (Fresh Queries)
# =============================================================================
def run_exp_b_fair_bp(
    bn: CausalBN,
    seeds: Sequence[int] = (1, 2, 3, 4, 5),
    n_train: int = 2000,
) -> Dict:
    """Grid-search scalar damping gamma on validation data, then compare against
    Learned BPNN on completely fresh held-out Alarm queries (T in {5, 10, 20})."""
    gammas = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    per_seed = []

    for seed in seeds:
        print(f"\n--- Exp B (Fair Val-Tuned BP vs Learned BPNN) | seed={seed} ---", flush=True)
        full = bn.sample(n_train + 1000 + 2000, seed=seed * 100 + 61)
        train_d = full[:n_train]
        val_d = full[n_train:n_train + 1000]
        test_d = full[n_train + 1000:]

        _, bn_rel, _ = fit_neural_factor_model(
            bn, train_d, val_d, d_hidden=16, n_bases=8, shared_bases=True,
            lr=8e-3, weight_decay=1e-2, max_epochs=350, patience=35, seed=seed, device="cpu",
        )

        # Validation masked observational data (strictly separate from test queries!)
        val_t = torch.tensor(val_d[:400], dtype=torch.long)
        val_gen = torch.Generator().manual_seed(seed * 999 + 1)
        p_obs = 0.15 + 0.55 * torch.rand((len(val_t), 1), generator=val_gen)
        val_obs_mask = torch.rand(val_t.shape, generator=val_gen) < p_obs
        val_do_mask = torch.zeros_like(val_obs_mask)

        # Separate validation query suite (for oracle-val-VE scalar gamma selection)
        val_suite = build_alarm_query_suite(bn, val_d, seed=seed * 1000 + 111)
        val_ve_refs = {
            qt: [bn_rel.query_exact(q["target"], obs=q["obs"], do=q["do"]) for q in qs]
            for qt, qs in val_suite.items()
        }

        # COMPLETELY FRESH held-out test query suite
        test_suite = build_alarm_query_suite(bn, test_d, seed=seed * 1000 + 777)
        test_ve_refs = {
            qt: [bn_rel.query_exact(q["target"], obs=q["obs"], do=q["do"]) for q in qs]
            for qt, qs in test_suite.items()
        }

        by_T = {}
        for T in (5, 10, 20):
            # 1. Sweep scalar gamma on validation
            best_g_nll, best_val_nll = 0.5, float("inf")
            best_g_ve, best_val_ve = 0.5, float("inf")
            gamma_curve = {}

            for g in gammas:
                bp = CausalFactorGraphBP(bn_rel, n_iters=T, init_damping=min(g, 0.999), learnable=False, device="cpu")
                # Set exact damping = g (bypassing sigmoid(logit) edge at g=1.0)
                if g >= 0.999:
                    bp.damp_logits.fill_(20.0)
                with torch.no_grad():
                    bel = bp.forward_beliefs(val_obs_mask, val_do_mask, val_t)
                    vnll = 0.0
                    cnt = 0
                    for vi, v in enumerate(bn_rel.nodes):
                        unobs = ~val_obs_mask[:, vi]
                        if unobs.any():
                            vnll += float(F.nll_loss(torch.log(bel[v][unobs].clamp(1e-7, 1.0)), val_t[unobs, vi]).item())
                            cnt += 1
                    vnll /= max(cnt, 1)

                v_tvs = []
                for qt, qs in val_suite.items():
                    preds = bp.query_batch(qs)
                    v_tvs.append(float(np.mean([tv_distance(p, r) for p, r in zip(preds, val_ve_refs[qt])])))
                mean_v_tv = float(np.mean(v_tvs))
                gamma_curve[f"{g:.1f}"] = {"val_nll": vnll, "val_tv": mean_v_tv}

                if vnll < best_val_nll:
                    best_val_nll, best_g_nll = vnll, g
                if mean_v_tv < best_val_ve:
                    best_val_ve, best_g_ve = mean_v_tv, g

            # 2. Train Learned BPNN starting from the val-tuned scalar damping!
            bp_def = CausalFactorGraphBP(bn_rel, n_iters=T, init_damping=0.5, learnable=False, device="cpu")
            bp_val_nll = CausalFactorGraphBP(bn_rel, n_iters=T, init_damping=min(best_g_nll, 0.999), learnable=False, device="cpu")
            if best_g_nll >= 0.999:
                bp_val_nll.damp_logits.fill_(20.0)
            bp_val_ve = CausalFactorGraphBP(bn_rel, n_iters=T, init_damping=min(best_g_ve, 0.999), learnable=False, device="cpu")
            if best_g_ve >= 0.999:
                bp_val_ve.damp_logits.fill_(20.0)

            bp_learned = fit_learned_bpnn(
                bn_rel, train_d, val_d, n_iters=T, n_epochs=25, batch_size=512, seed=seed, device="cpu"
            )

            eval_engines = {
                "Damped BP (gamma=0.5)": bp_def,
                "Scalar BP (val-NLL tuned)": bp_val_nll,
                "Scalar BP (val-VE tuned)": bp_val_ve,
                "Learned BPNN (per-edge)": bp_learned,
            }
            res_T = {
                "best_gamma_val_nll": best_g_nll,
                "best_gamma_val_ve": best_g_ve,
                "gamma_curve": gamma_curve,
                "test_tv": {},
            }
            for ename, eng in eval_engines.items():
                t_tvs = {}
                for qt, qs in test_suite.items():
                    preds = eng.query_batch(qs)
                    t_tvs[qt] = float(np.mean([tv_distance(p, r) for p, r in zip(preds, test_ve_refs[qt])]))
                t_tvs["mean_all"] = float(np.mean(list(t_tvs.values())))
                res_T["test_tv"][ename] = t_tvs

            print(
                f"  T={T:2d} (g*_nll={best_g_nll:.1f}, g*_ve={best_g_ve:.1f}) | Fresh Test Mean TV: "
                f"g=0.5:{res_T['test_tv']['Damped BP (gamma=0.5)']['mean_all']:.4f}, "
                f"valNLL:{res_T['test_tv']['Scalar BP (val-NLL tuned)']['mean_all']:.4f}, "
                f"valVE:{res_T['test_tv']['Scalar BP (val-VE tuned)']['mean_all']:.4f}, "
                f"BPNN:{res_T['test_tv']['Learned BPNN (per-edge)']['mean_all']:.4f}",
                flush=True,
            )
            by_T[str(T)] = res_T

        per_seed.append({"seed": seed, "by_T": by_T})

    return {"gammas": gammas, "per_seed": per_seed}


# =============================================================================
# Experiment C1: Learned-Model Bedside-Sensors-Only Active Observation (Alarm)
# =============================================================================
def run_exp_c1_bedside_active(bn: CausalBN, seeds: Sequence[int] = (1, 2, 3), n_eval: int = 120) -> Dict:
    """Realistic clinical active querying using a LEARNED model (RelFactor-Prior CPT, N=2000),
    where internal physiological states (TPR, CO, STROKEVOLUME, LVFAILURE, HYPOVOLEMIA...)
    are unmeasurable and ONLY bedside monitors & ventilator settings can be queried."""
    # Clinically measurable bedside monitors/settings (9 dropped non-ancestors + 7 ancestors)
    bedside_pool = [
        # 9 dropped non-ancestor ICU monitors
        "HRBP", "HREKG", "HRSAT", "CVP", "PCWP", "EXPCO2", "PRESS", "PAP", "SAO2",
        # 7 measurable ancestor settings/observations
        "HISTORY", "HR", "MINVOL", "MINVOLSET", "FIO2", "DISCONNECT", "VENTMACH",
    ]
    non_anc = set(bn.non_ancestors("BP"))
    anc_bedside = [c for c in bedside_pool if c not in non_anc]
    idx = bn.node_to_idx
    steps = 8

    per_seed = []
    for seed in seeds:
        print(f"\n--- Exp C1 (Learned-Model Bedside Active Observation on Alarm) | seed={seed} ---", flush=True)
        full = bn.sample(2000 + 1000 + n_eval, seed=seed * 100 + 83)
        tr, va, te = full[:2000], full[2000:3000], full[3000:]

        _, bn_rel, _ = fit_neural_factor_model(
            bn, tr, va, d_hidden=16, n_bases=8, shared_bases=True,
            lr=8e-3, weight_decay=1e-2, max_epochs=350, patience=35, seed=seed, device="cpu",
        )
        est_bn, _ = fit_neural_prior_cpts(bn, tr, va, bn_rel)

        policies = ["active_obs_eig", "active_do_sens", "static_topo_anc_only", "random"]
        rng = np.random.default_rng(seed)
        acc = {p: np.zeros(steps + 1) for p in policies}
        nll = {p: np.zeros(steps + 1) for p in policies}
        dropped_picked = {p: np.zeros(steps) for p in policies}
        pick_counts = {p: {} for p in policies}

        p_y0 = est_bn.query_exact("BP")
        topo_order = [n for n in bn.nodes if n in anc_bedside] + [n for n in bedside_pool if n not in anc_bedside]

        # Memoize exact VE calls for dramatic speedup (10x+)
        ve_cache: Dict[Tuple, np.ndarray] = {}

        def cached_ve(target: str, obs_d: Mapping[str, int], do_d: Optional[Mapping[str, int]] = None) -> np.ndarray:
            key = (target, tuple(sorted(obs_d.items())), tuple(sorted((do_d or {}).items())))
            if key not in ve_cache:
                ve_cache[key] = est_bn.query_exact(target, obs=obs_d, do=do_d)
            return ve_cache[key]

        for b in range(n_eval):
            row = te[b]
            y_true = int(row[idx["BP"]])
            for pol in policies:
                obs: Dict[str, int] = {}
                rem = list(bedside_pool)
                p_cur = p_y0.copy()
                acc[pol][0] += float(int(np.argmax(p_cur)) == y_true)
                nll[pol][0] += float(-np.log(max(p_cur[y_true], 1e-12)))
                rand_q = list(rng.permutation(bedside_pool))

                for t in range(steps):
                    if pol == "static_topo_anc_only":
                        chosen = topo_order[t] if t < len(anc_bedside) else None
                    elif pol == "random":
                        chosen = str(rand_q[t])
                    elif pol == "active_obs_eig":
                        h_cur = float(entropy_bits(p_cur))
                        best_c, best_sc = rem[0], -1.0
                        for c in rem:
                            pc = cached_ve(c, obs)
                            if float(np.max(pc)) > 0.9999:
                                sc = 0.0
                            else:
                                h_exp = 0.0
                                for v in range(est_bn.cardinalities[c]):
                                    if pc[v] > 1e-8:
                                        py = cached_ve("BP", {**obs, c: v})
                                        h_exp += float(pc[v]) * float(entropy_bits(py))
                                sc = h_cur - h_exp
                            if sc > best_sc:
                                best_sc, best_c = sc, c
                        chosen = best_c
                    elif pol == "active_do_sens":
                        cand_anc = [c for c in rem if c not in non_anc]
                        if not cand_anc:
                            chosen = None
                        else:
                            best_c, best_sc = cand_anc[0], -1.0
                            for c in cand_anc:
                                pc = cached_ve(c, obs)
                                hc = float(entropy_bits(pc))
                                if hc < 1e-6:
                                    sc = 0.0
                                else:
                                    etv = 0.0
                                    for v in range(est_bn.cardinalities[c]):
                                        if pc[v] > 1e-8:
                                            py_do = cached_ve("BP", obs, {c: v})
                                            etv += float(pc[v]) * float(tv_distance(py_do, p_cur))
                                    sc = hc * etv
                                if sc > best_sc:
                                    best_sc, best_c = sc, c
                            chosen = best_c

                    if chosen is not None:
                        rem.remove(chosen)
                        obs[chosen] = int(row[idx[chosen]])
                        pick_counts[pol][chosen] = pick_counts[pol].get(chosen, 0) + 1
                        if chosen in non_anc:
                            dropped_picked[pol][t] += 1.0
                        p_cur = cached_ve("BP", obs)

                    acc[pol][t + 1] += float(int(np.argmax(p_cur)) == y_true)
                    nll[pol][t + 1] += float(-np.log(max(p_cur[y_true], 1e-12)))

        per_seed.append({
            "seed": seed,
            "acc_curves": {p: (arr / n_eval).tolist() for p, arr in acc.items()},
            "nll_curves": {p: (arr / n_eval).tolist() for p, arr in nll.items()},
            "dropped_pick_rate": {p: (arr / n_eval).tolist() for p, arr in dropped_picked.items()},
            "pick_counts": pick_counts,
        })
        print(
            f"  k=4 BP acc: obsEIG={100*per_seed[-1]['acc_curves']['active_obs_eig'][4]:.1f}%, "
            f"doSens={100*per_seed[-1]['acc_curves']['active_do_sens'][4]:.1f}%, "
            f"topoAnc={100*per_seed[-1]['acc_curves']['static_topo_anc_only'][4]:.1f}%, "
            f"rand={100*per_seed[-1]['acc_curves']['random'][4]:.1f}% | "
            f"k=8 NLL: obsEIG={per_seed[-1]['nll_curves']['active_obs_eig'][8]:.3f} vs "
            f"doSens={per_seed[-1]['nll_curves']['active_do_sens'][8]:.3f}",
            flush=True,
        )

    return {"bedside_pool": bedside_pool, "n_eval": n_eval, "steps": steps, "per_seed": per_seed}


# =============================================================================
# Experiment C2: 3rd-BN Validation on Sachs (Dropped Jnk & P38 -> Akt, 5 seeds)
# =============================================================================
def run_exp_c2_sachs(seeds: Sequence[int] = (1, 2, 3, 4, 5), device: str = "cuda") -> Dict:
    """3rd benchmark BN (Sachs, 11 nodes, 3 states/node, 5/11 dropped non-ancestors).
    Compares Exact BN, FactorGraph-CBM (RelFactor), Smoothed-CPT + same encoder,
    C2BM, C2BM-RelMP, and SCBM on obs(Jnk, P38) vs do(Jnk, P38) vs do(Erk)."""
    bn = load_benchmark_bn("sachs")
    roots = [n for n in bn.nodes if not bn.parents[n]]  # PKC, Plcg
    dropped_diag = ["Jnk", "P38"]  # High-EIG dropped non-ancestors of Akt!
    idx = bn.node_to_idx
    per_seed = []

    for seed in seeds:
        print(f"\n--- Exp C2 (Sachs 3rd-BN obs vs do: Jnk & P38 -> Akt) | seed={seed} ---", flush=True)
        full = bn.sample(7000 + 1000 + 1500, seed=seed * 100 + 91)
        tr, va, te = full[:7000], full[7000:8000], full[8000:]

        ae = TrainOnlyAutoencoderBundle(
            bn, selected_vars=roots, latent_dim=32, noise_level=0.5,
            epochs=500, seed=seed, device="cpu",
        ).fit(tr)
        x_tr = ae.encode(tr, seed=seed * 10 + 1)
        x_va = ae.encode(va, seed=seed * 10 + 2)
        x_te = ae.encode(te, seed=seed * 10 + 3)

        bn_sm_m, _ = fit_smoothed_cpts(bn, tr, va, backoff="marginal")
        _, bn_rel, _ = fit_neural_factor_model(
            bn, tr, va, d_hidden=16, n_bases=4, shared_bases=True,
            lr=8e-3, weight_decay=1e-3, max_epochs=350, patience=35, seed=seed, device="cpu",
        )
        bn_rel_eb, _ = fit_neural_prior_cpts(bn, tr, va, bn_rel)

        c2bm, lbls = train_repo_cbm(
            "c2bm", bn, x_tr, tr, x_va, va,
            hidden_size=32, concept_hidden_size=8, lr=7.5e-4, max_epochs=250, seed=seed, device=device,
        )
        relmp, _ = train_repo_cbm(
            "relmp", bn, x_tr, tr, x_va, va,
            hidden_size=32, concept_hidden_size=8, lr=7.5e-4, max_epochs=250, seed=seed, device=device,
        )
        scbm, _ = train_repo_cbm(
            "scbm", bn, x_tr, tr, x_va, va,
            hidden_size=32, lr=7.5e-4, max_epochs=150, seed=seed, device=device,
        )
        fg_rel = train_continuous_factor_cbm(
            bn_rel, x_tr, tr, x_va, va, unary_vars=roots, hidden_size=64,
            n_bp_iters=12, max_epochs=120, batch_size=512, seed=seed, device="cpu",
        )
        fg_sm = train_continuous_factor_cbm(
            bn_sm_m, x_tr, tr, x_va, va, unary_vars=roots, hidden_size=64,
            n_bp_iters=12, max_epochs=120, batch_size=512, seed=seed, device="cpu",
        )

        B = len(te)
        N = len(bn.nodes)
        y_true = te[:, idx["Akt"]]
        xt = torch.tensor(x_te, dtype=torch.float32)
        vals_t = torch.tensor(te, dtype=torch.long)

        obs_m = torch.zeros((B, N), dtype=torch.bool)
        for s in dropped_diag:
            obs_m[:, idx[s]] = True
        do_drop_m = torch.zeros((B, N), dtype=torch.bool)
        vals_drop_fixed = torch.zeros((B, N), dtype=torch.long)
        for s in dropped_diag:
            do_drop_m[:, idx[s]] = True
            vals_drop_fixed[:, idx[s]] = 2  # HIGH state
        do_erk_m = torch.zeros((B, N), dtype=torch.bool)
        do_erk_m[:, idx["Erk"]] = True

        # Exact-sensor oracle reference using a calibrated sensor encoder on roots
        sens = CalibratedSensorEncoder(bn, roots, in_dim=x_tr.shape[1], hidden=64).fit_sensor(x_tr, tr, x_va, va, seed=seed)
        soft_sub = sens.unary_likelihood_ratios(x_te[:400])
        ref_obs = np.array([
            bn.query_exact("Akt", obs={s: int(te[i, idx[s]]) for s in dropped_diag}, soft_evidence=soft_sub[i])
            for i in range(400)
        ])
        ref_do_drop = np.array([
            bn.query_exact("Akt", do={"Jnk": 2, "P38": 2}, soft_evidence=soft_sub[i])
            for i in range(400)
        ])

        def eval_fg(model):
            with torch.no_grad():
                pb = model(xt)["Akt"].numpy()
                po = model(xt, obs_mask=obs_m, values=vals_t)["Akt"].numpy()
                pdd = model(xt, do_mask=do_drop_m, values=vals_drop_fixed)["Akt"].numpy()
                pe = model(xt, do_mask=do_erk_m, values=vals_t)["Akt"].numpy()
            return pb, po, pdd, pe

        pb_rel, po_rel, pdd_rel, pe_rel = eval_fg(fg_rel)
        pb_sm, po_sm, pdd_sm, pe_sm = eval_fg(fg_sm)

        pb_c2, _ = predict_repo_cbm(c2bm, lbls, x_te, {}, device=device)
        po_c2 = _predict_repo_per_sample(c2bm, lbls, x_te, te, bn, dropped_diag, device=device)
        pdd_c2, _ = predict_repo_cbm(c2bm, lbls, x_te, {"Jnk": 2, "P38": 2}, device=device)
        pe_c2 = _predict_repo_per_sample(c2bm, lbls, x_te, te, bn, ["Erk"], device=device)

        pb_rm, _ = predict_repo_cbm(relmp, lbls, x_te, {}, device=device)
        po_rm = _predict_repo_per_sample(relmp, lbls, x_te, te, bn, dropped_diag, device=device)
        pdd_rm, _ = predict_repo_cbm(relmp, lbls, x_te, {"Jnk": 2, "P38": 2}, device=device)
        pe_rm = _predict_repo_per_sample(relmp, lbls, x_te, te, bn, ["Erk"], device=device)

        pb_sc, _ = predict_repo_cbm(scbm, lbls, x_te, {}, device=device)
        po_sc = _predict_repo_per_sample(scbm, lbls, x_te, te, bn, dropped_diag, device=device)
        pdd_sc, _ = predict_repo_cbm(scbm, lbls, x_te, {"Jnk": 2, "P38": 2}, device=device)
        pe_sc = _predict_repo_per_sample(scbm, lbls, x_te, te, bn, ["Erk"], device=device)

        def acc(p):
            return float((p.argmax(1) == y_true).mean())

        res_s = {}
        for mname, (pb, po, pdd, pe) in [
            ("FactorGraph-CBM (RelFactor)", (pb_rel, po_rel, pdd_rel, pe_rel)),
            ("FactorGraph-CBM (Smoothed)", (pb_sm, po_sm, pdd_sm, pe_sm)),
            ("C2BM", (pb_c2, po_c2, pdd_c2, pe_c2)),
            ("C2BM-RelMP", (pb_rm, po_rm, pdd_rm, pe_rm)),
            ("SCBM", (pb_sc, po_sc, pdd_sc, pe_sc)),
        ]:
            res_s[mname] = {
                "acc_base": acc(pb),
                "acc_obs_jnk_p38": acc(po),
                "gain_obs_jnk_p38": acc(po) - acc(pb),
                "spurious_shift_do_jnk_p38": float(tv_distance(pdd, pb).mean()),
                "acc_do_erk": acc(pe),
                "tv_obs_to_oracle": float(tv_distance(po[:400], ref_obs).mean()),
                "tv_do_drop_to_oracle": float(tv_distance(pdd[:400], ref_do_drop).mean()),
            }
        per_seed.append({"seed": seed, "models": res_s})

    return {"dropped_diag": dropped_diag, "per_seed": per_seed}


# =============================================================================
# Experiment D: Interpretability of RelFactor Shared R-GCN Bases on Alarm
# =============================================================================
def run_exp_d_basis_interpretability(bn: CausalBN, seed: int = 1) -> Dict:
    """Inspect learned R-GCN basis coefficients alpha_{ji} across all 46 Alarm edges
    and measure edge-level causal sensitivity + semantic grouping."""
    print("\n--- Exp D (Interpretability of RelFactor R-GCN Bases on Alarm) ---", flush=True)
    full = bn.sample(7000 + 1000, seed=seed * 100 + 13)
    model, bn_rel, info = fit_neural_factor_model(
        bn, full[:7000], full[7000:], d_hidden=16, n_bases=8, shared_bases=True,
        lr=8e-3, weight_decay=5e-3, max_epochs=350, patience=35, seed=seed, device="cpu",
    )
    alpha = model.alpha.detach().cpu().numpy().astype(np.float64)  # [46, 8]
    edges = [f"{p} -> {c}" for p, c in bn.edges]

    # Compute exact edge-level causal TV sensitivity for every edge (mean pairwise TV across parent states)
    edge_sens = {}
    for p, c in bn.edges:
        cpt = bn_rel.cpts[c]
        p_ax = bn.parents[c].index(p)
        K_p = bn.cardinalities[p]
        tvs = []
        for s1 in range(K_p):
            for s2 in range(s1 + 1, K_p):
                sl1 = np.take(cpt, s1, axis=p_ax)
                sl2 = np.take(cpt, s2, axis=p_ax)
                tvs.append(float(tv_distance(sl1, sl2).mean()))
        edge_sens[f"{p} -> {c}"] = float(np.mean(tvs)) if tvs else 0.0

    # Cosine similarity between normalized alpha rows for interpretable edge pairs
    norms = np.linalg.norm(alpha, axis=1, keepdims=True) + 1e-12
    alpha_unit = alpha / norms
    cos_sim = alpha_unit @ alpha_unit.T

    # Top nearest-neighbor edge pairs in basis space
    pairs = []
    for i in range(len(edges)):
        for j in range(i + 1, len(edges)):
            pairs.append((float(cos_sim[i, j]), edges[i], edges[j]))
    pairs.sort(reverse=True)

    return {
        "n_params": info["n_params"],
        "edges": edges,
        "alpha": alpha.tolist(),
        "edge_sens": edge_sens,
        "top_similar_edge_pairs": pairs[:12],
        "most_opposite_edge_pairs": pairs[-8:],
    }


def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--only", type=str, nargs="+", default=["a", "b", "c1", "c2", "d"])
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bn_alarm = load_benchmark_bn("alarm")
    parts = set(args.only)

    if "a" in parts:
        res_a = run_exp_a_matched_alarm(bn_alarm, sample_sizes=(500, 7000), seeds=args.seeds)
        with open(RESULTS_DIR / "exp_a_matched_alarm.json", "w") as f:
            json.dump(res_a, f, indent=2)

    if "b" in parts:
        res_b = run_exp_b_fair_bp(bn_alarm, seeds=args.seeds, n_train=2000)
        with open(RESULTS_DIR / "exp_b_fair_bp.json", "w") as f:
            json.dump(res_b, f, indent=2)

    if "c1" in parts:
        res_c1 = run_exp_c1_bedside_active(bn_alarm, seeds=args.seeds[:3], n_eval=120)
        with open(RESULTS_DIR / "exp_c1_bedside_active.json", "w") as f:
            json.dump(res_c1, f, indent=2)

    if "c2" in parts:
        res_c2 = run_exp_c2_sachs(seeds=args.seeds, device=args.device)
        with open(RESULTS_DIR / "exp_c2_sachs.json", "w") as f:
            json.dump(res_c2, f, indent=2)

    if "d" in parts:
        res_d = run_exp_d_basis_interpretability(bn_alarm, seed=1)
        with open(RESULTS_DIR / "exp_d_basis_interpretability.json", "w") as f:
            json.dump(res_d, f, indent=2)

    print(f"\nCompleted Phase 4 parts {sorted(parts)} in {RESULTS_DIR}", flush=True)


if __name__ == "__main__":
    main()
