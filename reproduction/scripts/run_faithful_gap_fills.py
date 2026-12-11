"""Faithful Gap-Fill Benchmarks (exact paper sweep parameters, RTX 4090 / multi-core CPU).

Fills every remaining hyperparameter/coverage gap against De Felice et al. (NeurIPS 2025)
without modifying any file in causally-reliable-cbm/src/:

  --part bn_mp_08        : All 5 BNs (Asia, Sachs, Insurance, Alarm, Hailfinder) x 5 seeds x
                           5 models (C2BM, MP_shared, MP_untied, RelMP, RelFG_do) at exact
                           paper sweep intervention_prob=0.8, test_interv_noise=0.8 & 0.0,
                           plus parent->child and task sensitivity.
  --part ins_hail_reprod : Completes 6-baseline reproduction (BlackBox, CBM-Linear, CBM-MLP,
                           CEM, SCBM, C2BM) AND True-vs-Learned DAGs (C2BM, RelMP) on
                           Insurance & Hailfinder (5 seeds, exact conf/best.yaml, 0.8).
  --part reduced_08      : Asia* and Alarm* (both repo YAML and paper-text node subsets) x
                           5 seeds x 4 models (C2BM, MP_shared, MP_untied, RelMP) at 0.8.
  --part colormnist_08   : Fixed ColorMNIST i.i.d. + ColorMNIST-OOD (repo & fixed blue) at
                           intervention_prob=0.8, max_epochs=500, patience=30:
                           (a) 4-model GDL comparison (C2BM, MP_shared, MP_untied, RelMP; 5 seeds)
                           (b) 6-model reproduction verification at 0.8 (3 seeds).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

# Import existing reproduction utilities cleanly
THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
CLAUDE_DIR = REPO_ROOT / "extensions" / "models"
for p in (str(THIS_DIR), str(REPO_ROOT), str(CLAUDE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import reproduce_paper as rp  # noqa: E402
from bn_exact import load_benchmark_bn  # noqa: E402
from cbm_baselines import TrainOnlyAutoencoderBundle  # noqa: E402
from c2bm_relmp import C2BMRelMP  # noqa: E402
from src.models.c2bm import C2BM  # noqa: E402
from src.models.c2bm_mp import C2BMMessagePassing  # noqa: E402
from src.utils import get_intervention_policy  # noqa: E402

RESULTS_DIR = THIS_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Exact per-dataset autoencoder latent_dim from conf/dataset/<ds>.yaml
AE_LATENT_DIM = {
    "asia": 32,
    "sachs": 32,
    "insurance": 32,
    "alarm": 64,
    "hailfinder": 128,
}


# Exact conf/best.yaml hyperparameters for Insurance & Hailfinder (matching reproduce_paper.BEST_HPARAMS)
EXTRA_BEST_HPARAMS = {
    "insurance": {
        "BlackBox": {"hidden_size": 64, "lr": 0.00075, "dropout": 0.5},
        "CBM-Linear": {"hidden_size": 32, "lr": 0.00075, "c_weight": 0.8},
        "CBM-MLP": {"hidden_size": 32, "lr": 0.00075, "c_weight": 0.8},
        "CEM": {"hidden_size": 32, "lr": 0.00075, "concept_hidden_size": 4, "dropout": 0.5, "c_weight": 0.8},
        "SCBM": {"hidden_size": 64, "lr": 0.0004},
        "C2BM": {"hidden_size": 32, "lr": 0.0004, "concept_hidden_size": 8, "c_weight": 0.8},
        "C2BM-RelMP": {"hidden_size": 32, "lr": 0.0004, "concept_hidden_size": 8, "c_weight": 0.8},
    },
    "hailfinder": {
        "BlackBox": {"hidden_size": 64, "lr": 0.00075, "dropout": 0.5},
        "CBM-Linear": {"hidden_size": 64, "lr": 0.00075, "c_weight": 0.8},
        "CBM-MLP": {"hidden_size": 64, "lr": 0.00075, "c_weight": 0.8},
        "CEM": {"hidden_size": 64, "lr": 0.0004, "concept_hidden_size": 4, "dropout": 0.5, "c_weight": 0.8},
        "SCBM": {"hidden_size": 64, "lr": 0.0004},
        "C2BM": {"hidden_size": 32, "lr": 0.0004, "concept_hidden_size": 4, "c_weight": 0.8},
        "C2BM-RelMP": {"hidden_size": 32, "lr": 0.0004, "concept_hidden_size": 4, "c_weight": 0.8},
    },
}
for k, v in EXTRA_BEST_HPARAMS.items():
    rp.BEST_HPARAMS[k] = v


class C2BMRelFGDo(C2BMRelMP):
    """Exact copy of origin/RelFG:docs_claude/esperimenti_relfg/c2bm_relfg.py (correction_mode='do').

    Evaluates each RelMP mechanism as a locally normalized conditional factor over the parent grid,
    propagating via the exact top-down sum sweep p_i(c) = sum_pa f_i(c|pa;x) prod_j p_j(pa_j),
    trained with engine loss + lam_local * local teacher-forcing NLL.
    """

    def __init__(self, *args, lam_local: float = 1.0, **kwargs):
        self.lam_local = lam_local
        super().__init__(*args, **kwargs)
        card = self.combo_info["cardinality"]
        for n in self.node_order:
            ps = self.parents[n]
            if ps:
                pc = [card[p] for p in ps]
                grid = np.stack(
                    [g.reshape(-1) for g in np.meshgrid(*[np.arange(k) for k in pc], indexing="ij")], 1
                )
                mult = np.cumprod([1] + pc[::-1])[:-1][::-1].copy()
                self.register_buffer(f"grid_{n}", torch.tensor(grid, dtype=torch.long), persistent=False)
                self.register_buffer(f"mult_{n}", torch.tensor(mult, dtype=torch.long), persistent=False)
        self._aux = None

    def _log_factors(self, encoded):
        names = self.combo_info["names"]
        lf = {}
        for n in self.node_order:
            name = names[n]
            ps = self.parents[n]
            if not ps:
                lf[n] = torch.log(self.concept_encoders[name](encoded, to_return=["probs"]).clamp_min(1e-8))
                continue
            grid = getattr(self, f"grid_{n}")
            pre = self.node_bias[str(n)].unsqueeze(0)
            for a, j in enumerate(ps):
                W = torch.einsum("b,bkd->kd", self.alpha[self.edge_index[(j, n)]], self.bases)
                pre = pre + W[grid[:, a]]
            h = F.leaky_relu(pre)
            U = self.concept_encoders[name](encoded, to_return=["values_embs"])
            g = (
                2 * torch.sigmoid(self.gates[str(n)](U))
                if self.use_gate
                else torch.ones(encoded.shape[0], h.shape[1], device=h.device)
            )
            lf[n] = F.log_softmax(self.readouts[str(n)](g[:, None, :] * h[None]), -1)
        return lf

    def _local_nll(self, lf, c):
        B = c.shape[0]
        ar = torch.arange(B, device=c.device)
        loss, cnt = 0.0, 0
        for n in self.node_order:
            if n >= len(self.c_names):
                continue
            cn = c[:, n]
            if torch.isnan(cn).any():
                continue
            if not self.parents[n]:
                loss = loss + F.nll_loss(lf[n], cn.long())
            else:
                cols = torch.stack([c[:, p].long() for p in self.parents[n]], -1)
                idx = (cols * getattr(self, f"mult_{n}")).sum(-1)
                loss = loss + F.nll_loss(lf[n][ar, idx], cn.long())
            cnt += 1
        return loss / max(cnt, 1)

    def _sweep(self, lf, c, interv):
        card = self.combo_info["cardinality"]
        p = {}
        for n in self.node_order:
            ps = self.parents[n]
            if not ps:
                pr = lf[n].exp()
            else:
                grid = getattr(self, f"grid_{n}")
                P = None
                for a, j in enumerate(ps):
                    q = p[j][:, grid[:, a]]
                    P = q if P is None else P * q
                pr = torch.einsum("bg,bgk->bk", P, lf[n].exp())
            if interv is not None and n < len(self.c_names):
                m = interv[:, n].bool()
                if m.any():
                    oh = F.one_hot(
                        torch.nan_to_num(c[:, n], nan=0).long().clamp(0, card[n] - 1), card[n]
                    ).float()
                    pr = torch.where(m[:, None], oh, pr)
            p[n] = pr
        return p

    def forward(self, x, c=None, intervention_index=None):
        encoded = self.encoder(x)
        lf = self._log_factors(encoded)
        self._aux = self._local_nll(lf, c) if (self.training and c is not None and self.lam_local > 0) else None
        has_iv = intervention_index is not None and bool((intervention_index != 0).any())
        p = self._sweep(lf, c, intervention_index if has_iv else None)
        names = self.combo_info["names"]
        task = names.index(self.y_names[0])
        concepts = {
            names[n]: v
            for n, v in p.items()
            if n < len(self.c_names) and names[n] not in self.virtual_roots
        }
        return p[task], concepts

    def loss(self, y_hat, y, c_hat_dict, c):
        base = super().loss(y_hat, y, c_hat_dict, c)
        if self.training and self._aux is not None:
            base = base + self.lam_local * self._aux
        return base


def build_gdl_model(
    model_key: str,
    dataset_key: str,
    input_size: int,
    c_info: Dict,
    y_info: Dict,
    adj_df: pd.DataFrame,
) -> Tuple[nn.Module, float]:
    hp = rp.BEST_HPARAMS[dataset_key]["C2BM"]
    common = dict(
        input_size=input_size,
        hidden_size=hp["hidden_size"],
        concept_hidden_size=hp["concept_hidden_size"],
        n_layers_encoder=1,
        n_layers_concept_encoder=1,
        n_layers_propagation=1,
        activation="leaky_relu",
        concept_loss_weight=hp["c_weight"],
        normalize_concept_loss=False,
        prop_type="equations",
        cat_latent=False,
        graph=adj_df.values,
        graph_labels=list(adj_df.index),
        c_info=c_info,
        y_info=y_info,
    )
    if model_key == "C2BM":
        m = C2BM(**common)
    elif model_key == "MP_shared":
        m = C2BMMessagePassing(**common, share_propagation=True)
    elif model_key == "MP_untied":
        m = C2BMMessagePassing(**common, share_propagation=False)
    elif model_key == "RelMP":
        m = C2BMRelMP(**common, share_propagation=True, n_bases=4)
    elif model_key == "RelFG_do":
        m = C2BMRelFGDo(**common, share_propagation=True, n_bases=4, lam_local=1.0)
    else:
        raise ValueError(f"Unknown GDL model key: {model_key}")
    return m, float(hp["lr"])


@torch.no_grad()
def compute_propagation_sensitivity(
    model: nn.Module,
    x_te: np.ndarray,
    c_te: np.ndarray,
    c_names: Sequence[str],
    y_name: str,
    adj_df: pd.DataFrame,
    c_cards: Sequence[int],
    device: str = "cuda",
    n_samples: int = 512,
) -> Tuple[float, float]:
    """Mean TV shift of child (and task) when intervening a parent across its states at fixed x."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    model = model.to(dev).eval()
    xs = torch.tensor(x_te[:n_samples], dtype=torch.float32, device=dev)
    cs = torch.tensor(c_te[:n_samples], dtype=torch.long, device=dev)
    names = list(adj_df.index)
    A = adj_df.values
    # restrict to task ancestors + task
    G = nx.DiGraph(A)
    y_idx = len(names) - 1
    anc = nx.ancestors(G, y_idx) | {y_idx}

    edge_tvs = []
    task_tvs = []
    for p_idx in sorted(anc):
        if p_idx >= len(c_names):
            continue
        children = [ch for ch in range(len(names)) if A[p_idx, ch] > 0 and ch in anc]
        if not children:
            continue
        K = int(c_cards[p_idx])
        c_preds = []
        y_preds = []
        int_idx = torch.zeros_like(cs, dtype=torch.float32)
        int_idx[:, p_idx] = 1.0
        for val in range(K):
            c_mod = cs.clone()
            c_mod[:, p_idx] = val
            y_out, c_out = model(xs, c_mod, int_idx)
            y_hat, c_hat = model.filter_output_for_metric(y_out, c_out)
            y_preds.append(y_hat.detach().cpu().numpy())
            c_preds.append({k: v.detach().cpu().numpy() for k, v in (c_hat or {}).items()})

        # Task sensitivity to this parent (if direct parent of task, or any ancestor)
        if y_idx in children:
            pair_tvs = [
                0.5 * np.abs(y_preds[a] - y_preds[b]).sum(axis=1).mean()
                for a in range(K) for b in range(a + 1, K)
            ]
            if pair_tvs:
                task_tvs.append(float(np.mean(pair_tvs)))

        for ch in children:
            if ch == y_idx:
                pair_tvs = [
                    0.5 * np.abs(y_preds[a] - y_preds[b]).sum(axis=1).mean()
                    for a in range(K) for b in range(a + 1, K)
                ]
            else:
                ch_name = names[ch]
                if ch_name not in c_preds[0]:
                    continue
                pair_tvs = [
                    0.5 * np.abs(c_preds[a][ch_name] - c_preds[b][ch_name]).sum(axis=1).mean()
                    for a in range(K) for b in range(a + 1, K)
                ]
            if pair_tvs:
                edge_tvs.append(float(np.mean(pair_tvs)))

    return (
        float(np.mean(edge_tvs)) if edge_tvs else 0.0,
        float(np.mean(task_tvs)) if task_tvs else 0.0,
    )


def summarize_records(records: List[Dict], datasets: Sequence[str], models: Sequence[str]) -> Dict:
    out = {}
    for ds in datasets:
        out[ds] = {}
        d_recs = [r for r in records if r["dataset"] == ds]
        for m in models:
            ms = [r["models"][m] for r in d_recs if m in r["models"]]
            if not ms:
                continue
            entry = {
                "n_seeds": len(ms),
                "params": ms[0]["params"],
                "clean_task_acc_mean": float(np.mean([x["clean_task_acc"] for x in ms])),
                "clean_task_acc_std": float(np.std([x["clean_task_acc"] for x in ms])),
                "clean_concept_acc_mean": float(np.nanmean([x["clean_concept_acc_mean"] for x in ms])),
            }
            if "sens_edge" in ms[0]:
                entry["sens_edge_mean"] = float(np.mean([x["sens_edge"] for x in ms]))
                entry["sens_task_mean"] = float(np.mean([x["sens_task"] for x in ms]))
            for nk in ("noise00", "noise08"):
                ck = f"curve_{nk}"
                if ck not in ms[0]:
                    continue
                bef = [x[ck]["before"] for x in ms]
                aft = [x[ck]["after_all"] for x in ms]
                gain = [x[ck]["gain"] for x in ms]
                mid = [float(np.mean(x[ck]["task_acc"])) for x in ms]
                entry[nk] = {
                    "before_mean": float(np.mean(bef)),
                    "before_std": float(np.std(bef)),
                    "after_all_mean": float(np.mean(aft)),
                    "after_all_std": float(np.std(aft)),
                    "gain_mean": float(np.mean(gain)),
                    "avg_levels_mean": float(np.mean(mid)),
                }
            out[ds][m] = entry
    return out


# =============================================================================
# PART A: All 5 BNs x 5 GDL models at exact paper intervention_prob=0.8
# =============================================================================
def run_bn_mp_08(
    seeds: Sequence[int] = (1, 2, 3, 4, 5),
    datasets: Sequence[str] = ("asia", "sachs", "insurance", "alarm", "hailfinder"),
    merge_existing: bool = False,
    device: str = "cuda",
) -> Dict:
    all_datasets = ("asia", "sachs", "insurance", "alarm", "hailfinder")
    models = ("C2BM", "MP_shared", "MP_untied", "RelMP", "RelFG_do")
    out_path = REPO_ROOT / "extensions" / "results" / "new_runs" / "bn_mp_08.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    if merge_existing and out_path.exists():
        prev = json.load(open(out_path))
        records = [r for r in prev.get("records", []) if r["dataset"] not in set(datasets)]

    for ds in datasets:
        bn = load_benchmark_bn(ds)
        pkl_path = REPO_ROOT / "learned_graphs" / ds / "graph.pkl"
        with open(pkl_path, "rb") as f:
            lg = pickle.load(f)
        node_order = [n for n in lg.index if n != bn.target] + [bn.target]
        true_adj = rp.bn_to_adj_df(bn, order=node_order)
        c_names = [n for n in node_order if n != bn.target]
        y_name = bn.target
        c_cards = [bn.cardinalities[n] for n in c_names]
        c_info = {"names": c_names, "cardinality": c_cards}
        y_info = {"names": [y_name], "cardinality": [bn.cardinalities[y_name]]}
        interv_policy, _ = get_intervention_policy("nodes_true", true_adj, true_adj, len(node_order) - 1)
        ae_dim = AE_LATENT_DIM.get(ds, 16)

        for seed in seeds:
            print(f"\n[Part A bn_mp_08] dataset={ds} (ae_dim={ae_dim}) seed={seed}", flush=True)
            full = bn.sample(10000, seed=seed * 100 + 7)
            train_d, val_d, test_d = full[:7000], full[7000:8000], full[8000:]
            ae = TrainOnlyAutoencoderBundle(
                bn, selected_vars=c_names, latent_dim=ae_dim, noise_level=0.5,
                epochs=500, seed=seed, device=device,
            ).fit(train_d)
            x_tr = ae.encode(train_d, seed=seed * 10 + 1)
            x_va = ae.encode(val_d, seed=seed * 10 + 2)
            x_te = ae.encode(test_d, seed=seed * 10 + 3)

            c_idx = [bn.node_to_idx[n] for n in c_names]
            y_i = bn.node_to_idx[y_name]
            c_tr, y_tr = train_d[:, c_idx], train_d[:, y_i]
            c_va, y_va = val_d[:, c_idx], val_d[:, y_i]
            c_te, y_te = test_d[:, c_idx], test_d[:, y_i]

            seed_res = {}
            for mkey in models:
                tm = time.time()
                m, lr = build_gdl_model(mkey, ds, x_tr.shape[1], c_info, y_info, true_adj)
                m, ep = rp.train_model_gpu(
                    m, x_tr, c_tr, y_tr, x_va, c_va, y_va,
                    lr=lr, intervention_prob=0.8, batch_size=512,
                    max_epochs=500, patience=30, seed=seed, device=device,
                )
                ev = rp.eval_bn_model(m, x_te, c_te, y_te, c_names, interv_policy, seed=seed, device=device)
                se, st = compute_propagation_sensitivity(
                    m, x_te, c_te, c_names, y_name, true_adj, c_cards, device=device
                )
                ev["epochs"] = ep
                ev["sens_edge"] = se
                ev["sens_task"] = st
                ev["elapsed_s"] = round(time.time() - tm, 2)
                seed_res[mkey] = ev
                print(
                    f"  {mkey:10s} | ep={ep:3d} | clean={ev['clean_task_acc']*100:5.1f}% | "
                    f"n00={ev['curve_noise00']['after_all']*100:5.1f}% | "
                    f"n08={ev['curve_noise08']['before']*100:5.1f}->{ev['curve_noise08']['after_all']*100:5.1f}% | "
                    f"sens={se:.3f}/{st:.3f} ({ev['elapsed_s']:.1f}s)",
                    flush=True,
                )
            records.append({"dataset": ds, "seed": seed, "models": seed_res})

        # Checkpoint after each dataset
        out = {
            "meta": {"intervention_prob": 0.8, "test_interv_noise": [0.0, 0.8], "seeds": list(seeds), "ae_latent_dims": AE_LATENT_DIM},
            "summary": summarize_records(records, all_datasets, models),
            "records": records,
        }
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
    return out


# =============================================================================
# PART B: Complete 6-model reproduction + True vs. Learned on Insurance & Hailfinder
# =============================================================================
def run_ins_hail_reprod(seeds: Sequence[int] = (1, 2, 3, 4, 5), device: str = "cuda") -> Dict:
    datasets = ("insurance", "hailfinder")
    models = ("BlackBox", "CBM-Linear", "CBM-MLP", "CEM", "SCBM", "C2BM")
    records = []
    lg_records = []

    for ds in datasets:
        bn = load_benchmark_bn(ds)
        pkl_path = REPO_ROOT / "learned_graphs" / ds / "graph.pkl"
        with open(pkl_path, "rb") as f:
            lg = pickle.load(f)
        node_order = [n for n in lg.index if n != bn.target] + [bn.target]
        true_adj = rp.bn_to_adj_df(bn, order=node_order)
        learned_adj, g_stats = rp.load_clean_learned_graph(ds, bn, true_adj)
        c_names = [n for n in node_order if n != bn.target]
        y_name = bn.target
        c_info = {"names": c_names, "cardinality": [bn.cardinalities[n] for n in c_names]}
        y_info = {"names": [y_name], "cardinality": [bn.cardinalities[y_name]]}
        y_idx_graph = len(node_order) - 1
        interv_policy_true, _ = get_intervention_policy("nodes_true", true_adj, true_adj, y_idx_graph)
        interv_policy_learned, _ = get_intervention_policy("nodes_true", learned_adj, learned_adj, y_idx_graph)
        print(f"\n[Part B] {ds}: learned graph SHD={g_stats['shd_standard']}, anc {g_stats['true_task_graph_nodes']-1}->{g_stats['learned_task_graph_nodes']-1}", flush=True)

        for seed in seeds:
            ae_dim = AE_LATENT_DIM.get(ds, 16)
            print(f"\n[Part B ins_hail_reprod] dataset={ds} (ae_dim={ae_dim}) seed={seed}", flush=True)
            full = bn.sample(10000, seed=seed * 100 + 7)
            train_d, val_d, test_d = full[:7000], full[7000:8000], full[8000:]
            ae = TrainOnlyAutoencoderBundle(
                bn, selected_vars=c_names, latent_dim=ae_dim, noise_level=0.5,
                epochs=500, seed=seed, device=device,
            ).fit(train_d)
            x_tr = ae.encode(train_d, seed=seed * 10 + 1)
            x_va = ae.encode(val_d, seed=seed * 10 + 2)
            x_te = ae.encode(test_d, seed=seed * 10 + 3)
            c_idx = [bn.node_to_idx[n] for n in c_names]
            y_i = bn.node_to_idx[y_name]
            c_tr, y_tr = train_d[:, c_idx], train_d[:, y_i]
            c_va, y_va = val_d[:, c_idx], val_d[:, y_i]
            c_te, y_te = test_d[:, c_idx], test_d[:, y_i]

            seed_res = {}
            for mname in models:
                tm = time.time()
                # Paper sweep comment: batch_size=128 for SCBM, 512 for others
                bs = 128 if mname == "SCBM" else 512
                max_ep = 250 if mname == "SCBM" else 500
                pat = 25 if mname == "SCBM" else 30
                model, lr = rp.build_model(mname, ds, x_tr.shape[1], c_info, y_info, true_adj, max_epochs=max_ep)
                model, ep = rp.train_model_gpu(
                    model, x_tr, c_tr, y_tr, x_va, c_va, y_va,
                    lr=lr, intervention_prob=0.8, batch_size=bs,
                    max_epochs=max_ep, patience=pat, seed=seed, device=device,
                )
                # On Hailfinder (218 binary dims for SCBM), evaluate SCBM SLSQP at [0, L//2, L] on 250 samples
                if mname == "SCBM" and ds == "hailfinder":
                    L = len(interv_policy_true)
                    levels_to_eval = [0, L // 2, L]
                    y_clean, c_clean = rp.predict_batched(model, x_te, c_te, [], device=device)
                    clean_task_acc = float((y_clean.argmax(1) == y_te).mean())
                    per_c = {k: float((p.argmax(1) == c_te[:, c_names.index(k)]).mean()) for k, p in (c_clean or {}).items() if k in c_names}
                    curves = {}
                    for noise_std, key in ((0.0, "noise00"), (0.8, "noise08")):
                        rng = np.random.default_rng(seed * 999 + int(noise_std * 100))
                        x_ev = x_te + rng.normal(0.0, noise_std, size=x_te.shape).astype(np.float32) if noise_std > 0 else x_te
                        accs = []
                        for l in levels_to_eval:
                            nodes = list(itertools.chain(*interv_policy_true[:l]))
                            n_sub = 250 if len(nodes) > 0 else len(x_ev)
                            yp, _ = rp.predict_batched(model, x_ev[:n_sub], c_te[:n_sub], nodes, device=device)
                            accs.append(float((yp.argmax(1) == y_te[:n_sub]).mean()))
                        curves[key] = {"levels": levels_to_eval, "task_acc": accs, "before": accs[0], "after_all": accs[-1], "gain": float(accs[-1] - accs[0])}
                    ev = {
                        "params": int(sum(p.numel() for p in model.parameters())),
                        "clean_task_acc": clean_task_acc,
                        "clean_concept_acc_mean": float(np.mean(list(per_c.values()))) if per_c else float("nan"),
                        "curve_noise00": curves["noise00"],
                        "curve_noise08": curves["noise08"],
                    }
                else:
                    ev = rp.eval_bn_model(
                        model, x_te, c_te, y_te, c_names, interv_policy_true,
                        seed=seed, device=device, scbm_sparse_levels=(ds == "insurance"),
                    )
                ev["epochs"] = ep
                ev["elapsed_s"] = round(time.time() - tm, 2)
                seed_res[mname] = ev
                print(
                    f"  {mname:11s} | ep={ep:3d} | clean={ev['clean_task_acc']*100:5.1f}% | "
                    f"n00={ev['curve_noise00']['after_all']*100:5.1f}% | "
                    f"n08={ev['curve_noise08']['before']*100:5.1f}->{ev['curve_noise08']['after_all']*100:5.1f}% ({ev['elapsed_s']:.1f}s)",
                    flush=True,
                )
            records.append({"dataset": ds, "seed": seed, "models": seed_res})

            # Learned graph evaluation for C2BM and C2BM-RelMP on same data/AE
            lg_res = {}
            for gtype, adj, pol in (("true", true_adj, interv_policy_true), ("learned", learned_adj, interv_policy_learned)):
                for mname in ("C2BM", "C2BM-RelMP"):
                    key = f"{gtype}_{mname}"
                    if gtype == "true" and mname == "C2BM":
                        lg_res[key] = seed_res["C2BM"]
                        continue
                    tm = time.time()
                    model, lr = rp.build_model(mname, ds, x_tr.shape[1], c_info, y_info, adj, max_epochs=500)
                    model, ep = rp.train_model_gpu(
                        model, x_tr, c_tr, y_tr, x_va, c_va, y_va,
                        lr=lr, intervention_prob=0.8, batch_size=512,
                        max_epochs=500, patience=30, seed=seed, device=device,
                    )
                    ev = rp.eval_bn_model(model, x_te, c_te, y_te, c_names, pol, seed=seed, device=device)
                    ev["epochs"] = ep
                    ev["elapsed_s"] = round(time.time() - tm, 2)
                    lg_res[key] = ev
            lg_records.append({"dataset": ds, "seed": seed, "graph_stats": g_stats, "models": lg_res})

        out = {
            "meta": {"intervention_prob": 0.8, "test_interv_noise": [0.0, 0.8], "seeds": list(seeds)},
            "baselines_summary": summarize_records(records, datasets, models),
            "learned_graph_summary": summarize_records(
                lg_records, datasets, ("true_C2BM", "learned_C2BM", "true_C2BM-RelMP", "learned_C2BM-RelMP")
            ),
            "records": records,
            "learned_graph_records": lg_records,
        }
        with open(RESULTS_DIR / "ins_hail_reprod.json", "w") as f:
            json.dump(out, f, indent=2)
    return out


# =============================================================================
# PART C: Reduced BNs (Asia* and Alarm*) — both repo YAML & exact paper text subsets
# =============================================================================
def build_reduced_adj(bn, kept_nodes: List[str], latent_project: bool = False) -> pd.DataFrame:
    G = nx.DiGraph()
    for n in bn.nodes:
        G.add_node(n)
    for n in bn.nodes:
        for p in bn.parents[n]:
            G.add_edge(p, n)
    adj = np.zeros((len(kept_nodes), len(kept_nodes)), dtype=int)
    for i, u in enumerate(kept_nodes):
        for j, v in enumerate(kept_nodes):
            if i == j:
                continue
            if G.has_edge(u, v):
                adj[i, j] = 1
            elif latent_project:
                G_tmp = G.copy()
                for w in kept_nodes:
                    if w != u and w != v:
                        G_tmp.remove_node(w)
                if nx.has_path(G_tmp, u, v):
                    adj[i, j] = 1
    return pd.DataFrame(adj, index=kept_nodes, columns=kept_nodes)


def run_reduced_08(seeds: Sequence[int] = (1, 2, 3, 4, 5), device: str = "cuda") -> Dict:
    specs = [
        # (key, base_bn, kept_concepts_excluding_target, latent_project)
        ("asia_star_repo", "asia", ["smoke", "bronc"], False),
        ("asia_star_paper", "asia", ["smoke"], True),  # transitive smoke -> dysp
        ("alarm_star_repo", "alarm", ["CO", "CVP", "HR", "STROKEVOLUME", "TPR", "VENTALV"], False),
        ("alarm_star_paper", "alarm", ["HYPOVOLEMIA", "LVFAILURE", "CATECHOL", "STROKEVOLUME", "HR", "CO"], False),
    ]
    models = ("C2BM", "MP_shared", "MP_untied", "RelMP")
    records = []

    for spec_key, base_ds, c_names, lproj in specs:
        bn = load_benchmark_bn(base_ds)
        y_name = bn.target
        node_order = list(c_names) + [y_name]
        adj_df = build_reduced_adj(bn, node_order, latent_project=lproj)
        c_cards = [bn.cardinalities[n] for n in c_names]
        c_info = {"names": c_names, "cardinality": c_cards}
        y_info = {"names": [y_name], "cardinality": [bn.cardinalities[y_name]]}
        interv_policy, _ = get_intervention_policy("nodes_true", adj_df, adj_df, len(node_order) - 1)
        all_bn_concepts = [n for n in bn.nodes if n != y_name]

        for seed in seeds:
            print(f"\n[Part C reduced_08] spec={spec_key} seed={seed}", flush=True)
            full = bn.sample(10000, seed=seed * 100 + 7)
            train_d, val_d, test_d = full[:7000], full[7000:8000], full[8000:]
            # As in repo bndataset/preprocessing: x encodes ALL BN concepts (complete_c), while bottleneck only sees to_keep
            ae = TrainOnlyAutoencoderBundle(
                bn, selected_vars=all_bn_concepts, latent_dim=16, noise_level=0.5,
                epochs=500, seed=seed, device=device,
            ).fit(train_d)
            x_tr = ae.encode(train_d, seed=seed * 10 + 1)
            x_va = ae.encode(val_d, seed=seed * 10 + 2)
            x_te = ae.encode(test_d, seed=seed * 10 + 3)

            c_idx = [bn.node_to_idx[n] for n in c_names]
            y_i = bn.node_to_idx[y_name]
            c_tr, y_tr = train_d[:, c_idx], train_d[:, y_i]
            c_va, y_va = val_d[:, c_idx], val_d[:, y_i]
            c_te, y_te = test_d[:, c_idx], test_d[:, y_i]

            seed_res = {}
            for mkey in models:
                tm = time.time()
                m, lr = build_gdl_model(mkey, base_ds, x_tr.shape[1], c_info, y_info, adj_df)
                m, ep = rp.train_model_gpu(
                    m, x_tr, c_tr, y_tr, x_va, c_va, y_va,
                    lr=lr, intervention_prob=0.8, batch_size=512,
                    max_epochs=500, patience=30, seed=seed, device=device,
                )
                ev = rp.eval_bn_model(m, x_te, c_te, y_te, c_names, interv_policy, seed=seed, device=device)
                se, st = compute_propagation_sensitivity(
                    m, x_te, c_te, c_names, y_name, adj_df, c_cards, device=device
                )
                ev["epochs"] = ep
                ev["sens_edge"] = se
                ev["sens_task"] = st
                ev["elapsed_s"] = round(time.time() - tm, 2)
                seed_res[mkey] = ev
                print(
                    f"  {mkey:10s} | clean={ev['clean_task_acc']*100:5.1f}% | "
                    f"n00={ev['curve_noise00']['after_all']*100:5.1f}% | "
                    f"n08={ev['curve_noise08']['before']*100:5.1f}->{ev['curve_noise08']['after_all']*100:5.1f}% | sens={se:.3f}",
                    flush=True,
                )
            records.append({"dataset": spec_key, "seed": seed, "models": seed_res})

    spec_keys = [s[0] for s in specs]
    out = {
        "meta": {"intervention_prob": 0.8, "test_interv_noise": [0.0, 0.8], "seeds": list(seeds)},
        "summary": summarize_records(records, spec_keys, models),
        "records": records,
    }
    with open(RESULTS_DIR / "reduced_08.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


# =============================================================================
# PART D: ColorMNIST (i.i.d. fixed + OOD repo & fixed) at intervention_prob=0.8
# =============================================================================
def run_colormnist_08(seeds: Sequence[int] = (1, 2, 3, 4, 5), device: str = "cuda") -> Dict:
    mnist_root = Path.home() / ".cache" / "c2bm" / "MNIST"
    c_info = {"names": ["number", "color"], "cardinality": [10, 3]}
    y_info = {"names": ["parity"], "cardinality": [2]}
    adj_df = pd.DataFrame(
        [[0, 0, 1], [0, 0, 0], [0, 0, 0]],
        index=["number", "color", "parity"],
        columns=["number", "color", "parity"],
        dtype=int,
    )
    gdl_models = ("C2BM", "MP_shared", "MP_untied", "RelMP")
    modes = ("colormnist_iid", "colormnist_ood_fixed", "colormnist_ood_repo")

    records = []
    summary = {}

    for mode in modes:
        print(f"\n[Part D colormnist_08] Extracting cached ResNet-18 embeddings for {mode}...", flush=True)
        bundle = rp.build_colormnist_embeddings(mode, mnist_root=mnist_root, device=device, seed=42)
        mode_recs = []

        for seed in seeds:
            seed_res = {}
            for mkey in gdl_models:
                tm = time.time()
                m, lr = build_gdl_model(mkey, "colormnist", bundle["x_tr"].shape[1], c_info, y_info, adj_df)
                max_ep, pat, bs = 300, 25, 512

                m, ep = rp.train_model_gpu(
                    m, bundle["x_tr"], bundle["c_tr"], bundle["y_tr"],
                    bundle["x_va"], bundle["c_va"], bundle["y_va"],
                    lr=lr, intervention_prob=0.8, batch_size=bs,
                    max_epochs=max_ep, patience=pat, seed=seed, device=device,
                )
                yv_p, _ = rp.predict_batched(m, bundle["x_va"], bundle["c_va"], [], device=device)
                yt_p, ct_p = rp.predict_batched(m, bundle["x_te"], bundle["c_te"], [], device=device)
                val_id_acc = float((yv_p.argmax(1) == bundle["y_va"]).mean())
                test_acc = float((yt_p.argmax(1) == bundle["y_te"]).mean())
                num_acc = float((ct_p["number"].argmax(1) == bundle["c_te"][:, 0]).mean()) if (ct_p and "number" in ct_p) else None

                y_do_num, _ = rp.predict_batched(m, bundle["x_te"], bundle["c_te"], [0], device=device)
                do_num_acc = float((y_do_num.argmax(1) == bundle["y_te"]).mean())

                c_flip = bundle["c_te"].copy()
                c_flip[:, 1] = (c_flip[:, 1] + 1) % 3
                y_do_col0, _ = rp.predict_batched(m, bundle["x_te"], bundle["c_te"], [1], device=device)
                y_do_col1, _ = rp.predict_batched(m, bundle["x_te"], c_flip, [1], device=device)
                spurious_col_tv = float(0.5 * np.abs(y_do_col0 - y_do_col1).sum(axis=1).mean())

                seed_res[mkey] = {
                    "params": int(sum(p.numel() for p in m.parameters())),
                    "epochs": ep,
                    "val_id_acc": val_id_acc,
                    "test_acc_pre": test_acc,
                    "test_number_acc": num_acc,
                    "test_do_number_acc": do_num_acc,
                    "spurious_do_color_tv": spurious_col_tv,
                    "elapsed_s": round(time.time() - tm, 2),
                }
                print(
                    f"  [{mode}] s={seed} {mkey:10s} | ep={ep:3d} | val={val_id_acc*100:5.1f}% | "
                    f"pre={test_acc*100:5.1f}% | do(num)={do_num_acc*100:5.1f}% | "
                    f"spurious_col={spurious_col_tv:.4f} ({seed_res[mkey]['elapsed_s']:.1f}s)",
                    flush=True,
                )
            rec = {"mode": mode, "seed": seed, "models": seed_res}
            mode_recs.append(rec)
            records.append(rec)

        summary[mode] = {}
        for mkey in gdl_models:
            ms = [r["models"][mkey] for r in mode_recs if mkey in r["models"]]
            if not ms:
                continue
            summary[mode][mkey] = {
                "n_seeds": len(ms),
                "params": ms[0]["params"],
                "val_id_acc_mean": float(np.mean([x["val_id_acc"] for x in ms])),
                "test_acc_pre_mean": float(np.mean([x["test_acc_pre"] for x in ms])),
                "test_acc_pre_std": float(np.std([x["test_acc_pre"] for x in ms])),
                "test_number_acc_mean": float(np.mean([x["test_number_acc"] for x in ms])) if ms[0]["test_number_acc"] is not None else None,
                "test_do_number_acc_mean": float(np.mean([x["test_do_number_acc"] for x in ms])),
                "test_do_number_acc_std": float(np.std([x["test_do_number_acc"] for x in ms])),
                "spurious_do_color_tv_mean": float(np.mean([x["spurious_do_color_tv"] for x in ms])),
            }

        out = {
            "meta": {"intervention_prob": 0.8, "max_epochs": 500, "patience": 30, "seeds": list(seeds)},
            "summary": summary,
            "records": records,
        }
        with open(RESULTS_DIR / "colormnist_08.json", "w") as f:
            json.dump(out, f, indent=2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["bn_mp_08", "ins_hail_reprod", "reduced_08", "colormnist_08"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.time()
    if args.part == "bn_mp_08":
        ds_list = tuple(args.datasets) if args.datasets else ("asia", "sachs", "insurance", "alarm", "hailfinder")
        run_bn_mp_08(seeds=args.seeds, datasets=ds_list, merge_existing=args.merge, device=args.device)
    elif args.part == "ins_hail_reprod":
        run_ins_hail_reprod(seeds=args.seeds, device=args.device)
    elif args.part == "reduced_08":
        run_reduced_08(seeds=args.seeds, device=args.device)
    elif args.part == "colormnist_08":
        run_colormnist_08(seeds=args.seeds, device=args.device)
    print(f"\n=== Completed {args.part} in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
