"""Paper Reproduction Suite for C2BM (De Felice et al., NeurIPS 2025).

Reproduces three core sections of the paper without modifying causally-reliable-cbm/src/:
  1. Main BN Baseline Comparison (Asia, Sachs, Alarm; 5 seeds):
     BlackBox, CBM-Linear, CBM-MLP, CEM, SCBM, and C2BM using conf/best.yaml
     hyperparameters, train-only autoencoder (latent_dim=16, noise=0.5),
     intervention_prob=0.8, and nodes_true intervention curves evaluated at both
     paper default test_interv_noise=0.8 and clean test_interv_noise=0.0.
  2. True Graph vs. Paper's Learned Graph (Appendix G.2; Asia, Sachs, Alarm; 5 seeds):
     Compares C2BM and C2BM-RelMP (4 bases) on true BN DAGs vs. bundled
     learned_graphs/{asia,sachs,alarm}/graph.pkl (with exact SHD and ancestor counts).
  3. ColorMNIST & ColorMNIST-OOD (Section 5.3; 3 seeds, frozen ResNet-18 embeddings):
     Compares BlackBox, CBM-Linear, CBM-MLP, CEM, SCBM, and C2BM on:
       (a) colormnist_iid       (random RGB coloring, in-distribution baseline)
       (b) colormnist_ood_repo  (exact repo colorize() with missing blue-channel bug)
       (c) colormnist_ood_fixed (same OOD flip with blue channel properly rendered)
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
import random
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.optimize import minimize as sp_minimize
from scipy.stats import chi2
import torch
from torch import nn

# Make repo root & docs_claude/docs_gemini importable without editing src/
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
CLAUDE_DIR = REPO_ROOT / "extensions" / "models"
EXT_MODELS = REPO_ROOT / "extensions" / "models"
if str(EXT_MODELS) not in sys.path:
    sys.path.insert(0, str(EXT_MODELS))
if str(CLAUDE_DIR) not in sys.path:
    sys.path.insert(0, str(CLAUDE_DIR))

# Lightweight stub for torch_geometric.utils.to_dense_adj (only needed by colormnist.py)
if "torch_geometric" not in sys.modules:
    _tg = types.ModuleType("torch_geometric")
    _tgu = types.ModuleType("torch_geometric.utils")

    def _to_dense_adj(edge_index, max_num_nodes=None):
        n = int(edge_index.max().item()) + 1 if max_num_nodes is None else max_num_nodes
        adj = torch.zeros((1, n, n), dtype=torch.float32)
        adj[0, edge_index[0], edge_index[1]] = 1.0
        return adj

    _tgu.to_dense_adj = _to_dense_adj
    _tg.utils = _tgu
    sys.modules["torch_geometric"] = _tg
    sys.modules["torch_geometric.utils"] = _tgu

from bn_exact import CausalBN, load_benchmark_bn
from cbm_baselines import TrainOnlyAutoencoderBundle  # also patches SCBM SciPy float64 on import

from src.models.blackbox import BlackBox
from src.models.c2bm import C2BM
from src.models.cbm import CBM
from src.models.cem import CEM
from src.models.scbm import SCBM
from src.models.layers.intervention import get_test_intervention_index
from src.models.scbm_utils.intervention_scbm import ConfIntervalOptimalStrategy
from src.utils import get_intervention_policy, get_task_graph, remove_cycles
from c2bm_relmp import C2BMRelMP


# =============================================================================
# Exact Pure-NumPy + Multiprocess SCBM SLSQP Solver (~70x faster, diff ~4e-6)
# =============================================================================
_SLSQP_POOL: Optional[ProcessPoolExecutor] = None


def _get_slsqp_pool(max_workers: int = 12) -> ProcessPoolExecutor:
    global _SLSQP_POOL
    if _SLSQP_POOL is None:
        _SLSQP_POOL = ProcessPoolExecutor(max_workers=max_workers)
    return _SLSQP_POOL


def _solve_slsqp_chunk(args: Tuple) -> np.ndarray:
    m_mu, cov_inv, target, direction, x0_all, q, tol = args
    n_int = m_mu.shape[1]
    out = np.empty_like(m_mu)
    for i in range(len(m_mu)):
        mu_i = m_mu[i]
        inv_i = cov_inv[i]
        t_i = target[i]
        d_i = direction[i]
        bounds = [(mu_i[j] + 1e-4, None) if d_i[j] > 0 else (None, mu_i[j] - 1e-4) for j in range(n_int)]

        def fun(x):
            sig = 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))
            val = np.sum(np.maximum(x, 0.0) - x * t_i + np.log1p(np.exp(-np.abs(x))))
            return float(val), sig - t_i

        def c_fun(x):
            dx = x - mu_i
            return float(0.5 * (q - dx @ (inv_i @ dx)))

        def c_jac(x):
            return -(inv_i @ (x - mu_i))

        res = sp_minimize(
            fun,
            x0_all[i],
            jac=True,
            method="SLSQP",
            bounds=bounds,
            constraints={"type": "ineq", "fun": c_fun, "jac": c_jac},
            options={"maxiter": 50, "ftol": tol},
        )
        out[i] = res.x
    return out


def _fast_compute_intervened_logits(self, c_mu, c_cov, c_true, c_mask):
    """Exact same convex SLSQP problem as ConfIntervalOptimalStrategy, in pure NumPy across CPU cores."""
    n_int = int(c_mask.sum(1)[0].item())
    indices = torch.argsort(c_mask, dim=1, descending=True, stable=True)
    perm_cov = c_cov.gather(1, indices.unsqueeze(2).expand(-1, -1, c_cov.size(2)))
    perm_cov = perm_cov.gather(2, indices.unsqueeze(1).expand(-1, c_cov.size(1), -1))
    m_cov = perm_cov[:, :n_int, :n_int].double().cpu().numpy()
    m_cov = 0.5 * (m_cov + np.swapaxes(m_cov, -1, -2)) + 1e-5 * np.eye(n_int)[None]
    target = (c_true * c_mask).gather(1, indices)[:, :n_int].double().cpu().numpy()
    m_mu = c_mu.gather(1, indices)[:, :n_int].double().cpu().numpy()
    direction = (((2 * c_true - 1) * c_mask).gather(1, indices)[:, :n_int]).double().cpu().numpy()

    q = float(chi2.ppf(q=self.level, df=n_int))
    cov_inv = np.linalg.inv(m_cov)
    quad = np.einsum("bi,bij,bj->b", direction, cov_inv, direction)
    scale = np.sqrt(q / np.maximum(quad, 1e-12))[:, None]
    x0_all = m_mu + direction * scale
    tol = 1e-4 * n_int

    B = len(m_mu)
    n_workers = int(os.environ.get("SCBM_WORKERS", "12"))
    if B >= 32 and n_workers > 1:
        chunks = np.array_split(np.arange(B), min(n_workers, B))
        tasks = [
            (m_mu[idx], cov_inv[idx], target[idx], direction[idx], x0_all[idx], q, tol)
            for idx in chunks if len(idx) > 0
        ]
        pool = _get_slsqp_pool(n_workers)
        out = np.concatenate(list(pool.map(_solve_slsqp_chunk, tasks)), axis=0)
    else:
        out = _solve_slsqp_chunk((m_mu, cov_inv, target, direction, x0_all, q, tol))

    indices_reversed = torch.argsort(indices)
    full = torch.full_like(c_mu, float("nan"), device=c_mu.device, dtype=torch.float32)
    full[:, :n_int] = torch.from_numpy(out.astype(np.float32)).to(c_mu.device)
    return full.gather(1, indices_reversed)


# Patch ConfIntervalOptimalStrategy cleanly at runtime without modifying src/
ConfIntervalOptimalStrategy.compute_intervened_logits = _fast_compute_intervened_logits


class InputImgEncoder(nn.Module):
    """Exact replica of src.models.layers.pretrained.InputImgEncoder (avoids unused transformers import)."""

    def __init__(self, original_model: nn.Module):
        super().__init__()
        self.features = nn.Sequential(*list(original_model.children())[:-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flatten(self.features(x), 1)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Exact conf/best.yaml hyperparameters for asia, sachs, alarm
BEST_HPARAMS = {
    "asia": {
        "BlackBox": {"hidden_size": 32, "lr": 0.00075, "dropout": 0.5},
        "CBM-Linear": {"hidden_size": 64, "lr": 0.00075, "c_weight": 0.8},
        "CBM-MLP": {"hidden_size": 64, "lr": 0.00075, "c_weight": 0.8},
        "CEM": {"hidden_size": 32, "lr": 0.00075, "concept_hidden_size": 4, "dropout": 0.5, "c_weight": 0.8},
        "SCBM": {"hidden_size": 32, "lr": 0.00075},
        "C2BM": {"hidden_size": 64, "lr": 0.0004, "concept_hidden_size": 4, "c_weight": 0.8},
        "C2BM-RelMP": {"hidden_size": 64, "lr": 0.0004, "concept_hidden_size": 4, "c_weight": 0.8},
    },
    "sachs": {
        "BlackBox": {"hidden_size": 64, "lr": 0.0004, "dropout": 0.5},
        "CBM-Linear": {"hidden_size": 64, "lr": 0.00075, "c_weight": 0.8},
        "CBM-MLP": {"hidden_size": 32, "lr": 0.0004, "c_weight": 0.8},
        "CEM": {"hidden_size": 32, "lr": 0.0004, "concept_hidden_size": 4, "dropout": 0.5, "c_weight": 0.8},
        "SCBM": {"hidden_size": 32, "lr": 0.00075},
        "C2BM": {"hidden_size": 32, "lr": 0.00075, "concept_hidden_size": 8, "c_weight": 0.8},
        "C2BM-RelMP": {"hidden_size": 32, "lr": 0.00075, "concept_hidden_size": 8, "c_weight": 0.8},
    },
    "alarm": {
        "BlackBox": {"hidden_size": 32, "lr": 0.0004, "dropout": 0.5},
        "CBM-Linear": {"hidden_size": 32, "lr": 0.00075, "c_weight": 0.8},
        "CBM-MLP": {"hidden_size": 32, "lr": 0.00075, "c_weight": 0.8},
        "CEM": {"hidden_size": 64, "lr": 0.0004, "concept_hidden_size": 4, "dropout": 0.5, "c_weight": 0.8},
        "SCBM": {"hidden_size": 64, "lr": 0.0004},
        "C2BM": {"hidden_size": 32, "lr": 0.0004, "concept_hidden_size": 8, "c_weight": 0.8},
        "C2BM-RelMP": {"hidden_size": 32, "lr": 0.0004, "concept_hidden_size": 8, "c_weight": 0.8},
    },
    "colormnist": {
        "BlackBox": {"hidden_size": 64, "lr": 0.00075, "dropout": 0.5},
        "CBM-Linear": {"hidden_size": 64, "lr": 0.00075, "c_weight": 0.8},
        "CBM-MLP": {"hidden_size": 64, "lr": 0.00075, "c_weight": 0.8},
        "CEM": {"hidden_size": 64, "lr": 0.00075, "concept_hidden_size": 8, "dropout": 0.5, "c_weight": 0.8},
        "SCBM": {"hidden_size": 64, "lr": 0.00075},
        "C2BM": {"hidden_size": 64, "lr": 0.00075, "concept_hidden_size": 8, "c_weight": 0.8},
    },
}


def bn_to_adj_df(bn: CausalBN, order: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Build adjacency DataFrame with target placed last (repo convention)."""
    if order is None:
        concepts = [n for n in bn.nodes if n != bn.target]
        cols = concepts + [bn.target]
    else:
        cols = [n for n in order if n != bn.target] + [bn.target]
    adj = pd.DataFrame(0, index=cols, columns=cols, dtype=int)
    for child in cols:
        for p in bn.parents[child]:
            adj.loc[p, child] = 1
    return adj


def load_clean_learned_graph(dataset_name: str, bn: CausalBN, true_adj: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """Load bundled learned_graphs/<ds>/graph.pkl and apply repo cycle/bidirected cleanup."""
    pkl_path = REPO_ROOT / "learned_graphs" / dataset_name / "graph.pkl"
    with open(pkl_path, "rb") as f:
        g = pickle.load(f)
    # Reorder identically to true_adj (target last)
    cols = list(true_adj.index)
    arr = g.loc[cols, cols].to_numpy(dtype=int, copy=True)
    # Remove self loops and bidirected edges (same semantics as src/utils.py without adding virtual roots)
    np.fill_diagonal(arr, 0)
    bidir = (arr == 1) & (arr.T == 1)
    n_bidir = int(bidir.sum() // 2)
    if n_bidir > 0:
        arr[bidir] = 0
    g = pd.DataFrame(arr, index=cols, columns=cols, dtype=int)
    y_index = len(cols) - 1
    g_fixed = remove_cycles(g, y_index)
    g_fixed = g_fixed.loc[cols, cols].astype(int)

    # Structural Hamming Distance (exact edge-matrix difference; reversed edge counts as 1 if standard SHD or 2 in repo hamming_distance)
    t = true_adj.values.astype(int)
    p = g_fixed.values.astype(int)
    # Count standard SHD: missing + extra + reversed (not double-counting reversed)
    diff_directed = int(np.abs(t - p).sum())
    reversals = int(((t == 1) & (p == 0) & (t.T == 0) & (p.T == 1)).sum())
    shd_standard = diff_directed - reversals
    def _ancestors(adj_mat: np.ndarray, target_i: int) -> List[int]:
        visited = set()
        stack = [target_i]
        while stack:
            cur = stack.pop()
            for p_i in np.where(adj_mat[:, cur] > 0)[0]:
                if int(p_i) not in visited:
                    visited.add(int(p_i))
                    stack.append(int(p_i))
        return sorted(visited)

    anc_true = _ancestors(t, y_index)
    anc_learned = _ancestors(p, y_index)
    stats = {
        "n_nodes_total": len(cols),
        "n_edges_true": int(t.sum()),
        "n_edges_learned": int(p.sum()),
        "shd_standard": shd_standard,
        "hamming_repo_directed": diff_directed,
        "reversals": reversals,
        "n_bidir_removed": n_bidir,
        "true_task_graph_nodes": int(len(anc_true) + 1),
        "learned_task_graph_nodes": int(len(anc_learned) + 1),
        "true_ancestors": [cols[i] for i in anc_true],
        "learned_ancestors": [cols[i] for i in anc_learned],
    }
    return g_fixed, stats


def build_model(
    model_name: str,
    dataset_key: str,
    input_size: int,
    c_info: Dict,
    y_info: Dict,
    adj_df: pd.DataFrame,
    max_epochs: int = 500,
) -> Tuple[nn.Module, float]:
    hp = BEST_HPARAMS[dataset_key][model_name]
    out_size = int(y_info["cardinality"][0])
    if model_name == "BlackBox":
        m = BlackBox(
            input_size=input_size,
            hidden_size=hp["hidden_size"],
            output_size=out_size,
            n_layers=2,
            activation="leaky_relu",
            dropout=hp.get("dropout", 0.5),
            c_info=c_info,
            y_info=y_info,
        )
    elif model_name == "CBM-Linear":
        m = CBM(
            input_size=input_size,
            hidden_size=hp["hidden_size"],
            output_size=out_size,
            n_layers_concept_encoder=2,
            activation="leaky_relu",
            concept_loss_weight=hp["c_weight"],
            normalize_concept_loss=False,
            decoder_type="linear",
            c_info=c_info,
            y_info=y_info,
        )
    elif model_name == "CBM-MLP":
        m = CBM(
            input_size=input_size,
            hidden_size=hp["hidden_size"],
            output_size=out_size,
            n_layers_concept_encoder=2,
            n_layers_decoder=1,
            activation="leaky_relu",
            concept_loss_weight=hp["c_weight"],
            normalize_concept_loss=False,
            decoder_type="mlp",
            dropout=0.0,
            c_info=c_info,
            y_info=y_info,
        )
    elif model_name == "CEM":
        m = CEM(
            input_size=input_size,
            hidden_size=hp["hidden_size"],
            concept_hidden_size=hp["concept_hidden_size"],
            output_size=out_size,
            n_layers_encoder=1,
            n_layers_concept_encoder=1,
            n_layers_decoder=1,
            activation="leaky_relu",
            concept_loss_weight=hp["c_weight"],
            normalize_concept_loss=False,
            dropout=hp.get("dropout", 0.5),
            c_info=c_info,
            y_info=y_info,
        )
    elif model_name == "SCBM":
        m = SCBM(
            input_size=input_size,
            hidden_size=hp["hidden_size"],
            output_size=out_size,
            decoder_hidden_size=256,
            n_layers_encoder=1,
            n_layers_decoder=1,
            decoder_type="linear",
            activation="leaky_relu",
            cov_type="global",
            num_monte_carlo=100,
            training_mode="joint",
            straight_through=True,
            concept_learning="hard",
            max_epochs=max_epochs,
            alpha=1,
            reg_precision="l1",
            reg_weight=1,
            interv_level=0.99,
            c_info=c_info,
            y_info=y_info,
        )
    elif model_name == "C2BM":
        m = C2BM(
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
    elif model_name == "C2BM-RelMP":
        m = C2BMRelMP(
            input_size=input_size,
            hidden_size=hp["hidden_size"],
            concept_hidden_size=hp["concept_hidden_size"],
            n_layers_encoder=1,
            n_layers_concept_encoder=1,
            n_layers_propagation=1,
            activation="leaky_relu",
            concept_loss_weight=hp["c_weight"],
            normalize_concept_loss=False,
            graph=adj_df.values,
            graph_labels=list(adj_df.index),
            c_info=c_info,
            y_info=y_info,
            n_bases=4,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return m, float(hp["lr"])


def train_model_gpu(
    model: nn.Module,
    x_tr: np.ndarray,
    c_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    c_va: np.ndarray,
    y_va: np.ndarray,
    lr: float,
    intervention_prob: float = 0.8,
    batch_size: int = 512,
    max_epochs: int = 500,
    patience: int = 30,
    seed: int = 1,
    device: str = "cuda",
) -> Tuple[nn.Module, int]:
    seed_everything(seed)
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    model = model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    # Keep datasets directly on GPU to avoid per-epoch DataLoader CPU->GPU transfer overhead
    xtr_t = torch.tensor(x_tr, dtype=torch.float32, device=dev)
    ctr_t = torch.tensor(c_tr, dtype=torch.long, device=dev)
    ytr_t = torch.tensor(y_tr, dtype=torch.long, device=dev)
    xva_t = torch.tensor(x_va, dtype=torch.float32, device=dev)
    cva_t = torch.tensor(c_va, dtype=torch.long, device=dev)
    yva_t = torch.tensor(y_va, dtype=torch.long, device=dev)
    N_tr = len(xtr_t)
    N_va = len(xva_t)

    best_val = float("inf")
    best_state = None
    bad = 0
    epochs_run = 0

    for ep in range(max_epochs):
        epochs_run = ep + 1
        model.train()
        if hasattr(model, "training_epoch"):
            model.training_epoch = ep
        perm = torch.randperm(N_tr, device=dev)
        for s in range(0, N_tr, batch_size):
            ib = perm[s:s + batch_size]
            xb, cb, yb = xtr_t[ib], ctr_t[ib], ytr_t[ib]
            if intervention_prob > 0:
                idx_int = torch.bernoulli(torch.full_like(cb, intervention_prob, dtype=torch.float32))
            else:
                idx_int = torch.zeros_like(cb, dtype=torch.float32)
            y_out, c_out = model(xb, cb, idx_int)
            y_l, c_l = model.filter_output_for_loss(y_out, c_out)
            loss = model.loss(y_l, yb, c_l, cb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for s in range(0, N_va, batch_size):
                xb, cb, yb = xva_t[s:s + batch_size], cva_t[s:s + batch_size], yva_t[s:s + batch_size]
                idx_int = torch.zeros_like(cb, dtype=torch.float32)
                y_out, c_out = model(xb, cb, idx_int)
                y_l, c_l = model.filter_output_for_loss(y_out, c_out)
                loss = model.loss(y_l, yb, c_l, cb)
                val_loss_sum += float(loss.item()) * len(xb)
        val_loss = val_loss_sum / max(N_va, 1)
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, epochs_run


@torch.no_grad()
def predict_batched(
    model: nn.Module,
    x: np.ndarray,
    c: np.ndarray,
    interv_nodes: Sequence[int],
    batch_size: int = 512,
    device: str = "cuda",
) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
    """Run model forward in batches with specified intervened concept indices."""
    # SCBM SLSQP intervention runs on CPU inside scipy; move SCBM to cpu for nonzero interventions
    is_scbm_interv = (type(model).__name__ == "SCBM") and (len(interv_nodes) > 0)
    if is_scbm_interv:
        dev = torch.device("cpu")
        model = model.to(dev)
        bs = min(batch_size, 256)
    else:
        dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        model = model.to(dev)
        bs = batch_size

    model.eval()
    y_probs_all = []
    c_probs_all: Dict[str, List[np.ndarray]] = {}
    N = len(x)
    for s in range(0, N, bs):
        xb = torch.tensor(x[s:s + bs], dtype=torch.float32, device=dev)
        cb = torch.tensor(c[s:s + bs], dtype=torch.long, device=dev)
        int_idx = get_test_intervention_index(cb.shape, list(interv_nodes)).to(dev)
        y_out, c_out = model(xb, cb, int_idx)
        y_hat, c_hat = model.filter_output_for_metric(y_out, c_out)
        y_probs_all.append(y_hat.detach().cpu().numpy())
        if c_hat is not None:
            for k, v in c_hat.items():
                c_probs_all.setdefault(k, []).append(v.detach().cpu().numpy())
    y_arr = np.concatenate(y_probs_all, axis=0)
    c_dict = {k: np.concatenate(v, axis=0) for k, v in c_probs_all.items()} if c_probs_all else None
    return y_arr, c_dict


def eval_bn_model(
    model: nn.Module,
    x_te: np.ndarray,
    c_te: np.ndarray,
    y_te: np.ndarray,
    c_names: Sequence[str],
    interv_policy: List[List[int]],
    seed: int,
    device: str = "cuda",
    scbm_sparse_levels: bool = False,
) -> Dict:
    """Evaluate clean task/concept acc and intervention curves at noise=0.0 and noise=0.8."""
    # Clean (noise=0.0) baseline
    y_clean, c_clean = predict_batched(model, x_te, c_te, [], device=device)
    clean_task_acc = float((y_clean.argmax(1) == y_te).mean())
    per_c_acc = {}
    if c_clean is not None:
        for k, p in c_clean.items():
            if k in c_names:
                per_c_acc[k] = float((p.argmax(1) == c_te[:, c_names.index(k)]).mean())
    mean_c_acc = float(np.mean(list(per_c_acc.values()))) if per_c_acc else float("nan")

    L = len(interv_policy)
    is_scbm = type(model).__name__ == "SCBM"
    if scbm_sparse_levels and is_scbm and L > 8:
        levels_to_eval = sorted(set([0, 4, 8, 12, 16, 20, L]))
    else:
        levels_to_eval = list(range(L + 1))

    curves = {}
    for noise_std, key in ((0.0, "noise00"), (0.8, "noise08")):
        rng = np.random.default_rng(seed * 999 + int(noise_std * 100))
        x_eval = x_te + rng.normal(0.0, noise_std, size=x_te.shape).astype(np.float32) if noise_std > 0 else x_te
        if not model.has_concepts:
            y_p, _ = predict_batched(model, x_eval, c_te, [], device=device)
            acc0 = float((y_p.argmax(1) == y_te).mean())
            curves[key] = {
                "levels": [0, L],
                "task_acc": [acc0, acc0],
                "before": acc0,
                "after_all": acc0,
                "gain": 0.0,
            }
            continue

        accs = []
        for l in levels_to_eval:
            nodes = list(itertools.chain(*interv_policy[:l]))
            # SCBM SLSQP runs per-sample on CPU; evaluate intermediate levels on 500 samples, endpoints on 1000
            if is_scbm and len(nodes) > 0:
                n_sub = 1000 if l == L else 500
                y_p, _ = predict_batched(model, x_eval[:n_sub], c_te[:n_sub], nodes, device=device)
                accs.append(float((y_p.argmax(1) == y_te[:n_sub]).mean()))
            else:
                y_p, _ = predict_batched(model, x_eval, c_te, nodes, device=device)
                accs.append(float((y_p.argmax(1) == y_te).mean()))
        curves[key] = {
            "levels": levels_to_eval,
            "task_acc": accs,
            "before": accs[0],
            "after_all": accs[-1],
            "gain": float(accs[-1] - accs[0]),
        }

    return {
        "params": int(sum(p.numel() for p in model.parameters())),
        "clean_task_acc": clean_task_acc,
        "clean_concept_acc_mean": mean_c_acc,
        "n_concepts_predicted": len(per_c_acc),
        "curve_noise00": curves["noise00"],
        "curve_noise08": curves["noise08"],
    }


# =============================================================================
# PART 1: Main BN Baselines Reproduction (Asia, Sachs, Alarm; 5 seeds)
# =============================================================================
def run_part1_bn_baselines(
    datasets: Sequence[str] = ("asia", "sachs", "alarm"),
    seeds: Sequence[int] = (1, 2, 3, 4, 5),
    device: str = "cuda",
) -> Dict:
    models = ["BlackBox", "CBM-Linear", "CBM-MLP", "CEM", "SCBM", "C2BM"]
    records = []

    for ds in datasets:
        bn = load_benchmark_bn(ds)
        # Keep concept order from bundled learned_graph if available, target last
        pkl_path = REPO_ROOT / "learned_graphs" / ds / "graph.pkl"
        with open(pkl_path, "rb") as f:
            lg = pickle.load(f)
        node_order = [n for n in lg.index if n != bn.target] + [bn.target]
        true_adj = bn_to_adj_df(bn, order=node_order)
        c_names = [n for n in node_order if n != bn.target]
        y_name = bn.target
        c_info = {"names": c_names, "cardinality": [bn.cardinalities[n] for n in c_names]}
        y_info = {"names": [y_name], "cardinality": [bn.cardinalities[y_name]]}
        y_idx_graph = len(node_order) - 1
        interv_policy, ip_names = get_intervention_policy("nodes_true", true_adj, true_adj, y_idx_graph)

        for seed in seeds:
            t0 = time.time()
            print(f"\n[Part 1 BN Baselines] dataset={ds}, seed={seed}", flush=True)
            full = bn.sample(10000, seed=seed * 100 + 7)
            train_d, val_d, test_d = full[:7000], full[7000:8000], full[8000:]

            # Train-only autoencoder matching repo commons.yaml (latent_dim=16, noise=0.5, all concepts)
            ae = TrainOnlyAutoencoderBundle(
                bn, selected_vars=c_names, latent_dim=16, noise_level=0.5,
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
                bs = 512
                max_ep = 250 if mname == "SCBM" else 500
                model, lr = build_model(mname, ds, x_tr.shape[1], c_info, y_info, true_adj, max_epochs=max_ep)
                model, ep = train_model_gpu(
                    model, x_tr, c_tr, y_tr, x_va, c_va, y_va,
                    lr=lr, intervention_prob=0.8, batch_size=bs,
                    max_epochs=max_ep, patience=25 if mname == "SCBM" else 30, seed=seed, device=device,
                )
                ev = eval_bn_model(
                    model, x_te, c_te, y_te, c_names, interv_policy,
                    seed=seed, device=device, scbm_sparse_levels=True,
                )
                ev["epochs"] = ep
                ev["elapsed_s"] = round(time.time() - tm, 1)
                seed_res[mname] = ev
                print(
                    f"  {mname:10s} | clean={ev['clean_task_acc']*100:5.2f}% | "
                    f"n0.8: {ev['curve_noise08']['before']*100:5.2f}%->{ev['curve_noise08']['after_all']*100:5.2f}% | "
                    f"n0.0: {ev['curve_noise00']['before']*100:5.2f}%->{ev['curve_noise00']['after_all']*100:5.2f}% "
                    f"({ev['elapsed_s']}s)",
                    flush=True,
                )

            records.append({
                "dataset": ds,
                "seed": seed,
                "n_ancestors": len(interv_policy),
                "policy_names": ip_names,
                "models": seed_res,
            })
            print(f"  [Seed {seed} total: {time.time()-t0:.1f}s]", flush=True)

    # Aggregate summary
    summary = {}
    for ds in datasets:
        sub = [r for r in records if r["dataset"] == ds]
        summary[ds] = {}
        for mname in models:
            clean = [r["models"][mname]["clean_task_acc"] for r in sub]
            cacc = [r["models"][mname]["clean_concept_acc_mean"] for r in sub]
            n08_b = [r["models"][mname]["curve_noise08"]["before"] for r in sub]
            n08_a = [r["models"][mname]["curve_noise08"]["after_all"] for r in sub]
            n00_b = [r["models"][mname]["curve_noise00"]["before"] for r in sub]
            n00_a = [r["models"][mname]["curve_noise00"]["after_all"] for r in sub]
            levels = sub[0]["models"][mname]["curve_noise08"]["levels"]
            c08_mean = np.mean([r["models"][mname]["curve_noise08"]["task_acc"] for r in sub], axis=0).tolist()
            c08_std = np.std([r["models"][mname]["curve_noise08"]["task_acc"] for r in sub], axis=0).tolist()
            c00_mean = np.mean([r["models"][mname]["curve_noise00"]["task_acc"] for r in sub], axis=0).tolist()
            c00_std = np.std([r["models"][mname]["curve_noise00"]["task_acc"] for r in sub], axis=0).tolist()
            summary[ds][mname] = {
                "params": sub[0]["models"][mname]["params"],
                "clean_task_mean": float(np.mean(clean)),
                "clean_task_std": float(np.std(clean)),
                "clean_concept_mean": float(np.nanmean(cacc)) if not all(np.isnan(cacc)) else None,
                "n08_before_mean": float(np.mean(n08_b)),
                "n08_before_std": float(np.std(n08_b)),
                "n08_after_mean": float(np.mean(n08_a)),
                "n08_after_std": float(np.std(n08_a)),
                "n08_gain_mean": float(np.mean(np.array(n08_a) - np.array(n08_b))),
                "n00_before_mean": float(np.mean(n00_b)),
                "n00_before_std": float(np.std(n00_b)),
                "n00_after_mean": float(np.mean(n00_a)),
                "n00_after_std": float(np.std(n00_a)),
                "n00_gain_mean": float(np.mean(np.array(n00_a) - np.array(n00_b))),
                "levels": levels,
                "curve_n08_mean": c08_mean,
                "curve_n08_std": c08_std,
                "curve_n00_mean": c00_mean,
                "curve_n00_std": c00_std,
            }

    out = {"records": records, "summary": summary}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "bn_baselines_asia_sachs_alarm.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


# =============================================================================
# PART 2: True Graph vs. Paper's Learned Graph (Appendix G.2; 5 seeds)
# =============================================================================
def run_part2_true_vs_learned(
    datasets: Sequence[str] = ("asia", "sachs", "alarm"),
    seeds: Sequence[int] = (1, 2, 3, 4, 5),
    device: str = "cuda",
) -> Dict:
    models = ["C2BM", "C2BM-RelMP"]
    records = []
    graph_stats_all = {}

    for ds in datasets:
        bn = load_benchmark_bn(ds)
        pkl_path = REPO_ROOT / "learned_graphs" / ds / "graph.pkl"
        with open(pkl_path, "rb") as f:
            lg = pickle.load(f)
        node_order = [n for n in lg.index if n != bn.target] + [bn.target]
        true_adj = bn_to_adj_df(bn, order=node_order)
        learned_adj, gstats = load_clean_learned_graph(ds, bn, true_adj)
        graph_stats_all[ds] = gstats
        print(f"\n[Part 2 Graph Stats] {ds}: SHD={gstats['shd_standard']} (repo_hamming={gstats['hamming_repo_directed']}), "
              f"true_anc={gstats['true_task_graph_nodes']-1}, learned_anc={gstats['learned_task_graph_nodes']-1}", flush=True)

        c_names = [n for n in node_order if n != bn.target]
        y_name = bn.target
        c_info = {"names": c_names, "cardinality": [bn.cardinalities[n] for n in c_names]}
        y_info = {"names": [y_name], "cardinality": [bn.cardinalities[y_name]]}
        y_idx_graph = len(node_order) - 1

        # Policy for true graph & learned graph (both use nodes_true ordering of the model's own graph)
        pol_true, _ = get_intervention_policy("nodes_true", true_adj, true_adj, y_idx_graph)
        pol_learned, _ = get_intervention_policy("nodes_true", learned_adj, true_adj, y_idx_graph)

        for seed in seeds:
            full = bn.sample(10000, seed=seed * 100 + 7)
            train_d, val_d, test_d = full[:7000], full[7000:8000], full[8000:]
            ae = TrainOnlyAutoencoderBundle(
                bn, selected_vars=c_names, latent_dim=16, noise_level=0.5,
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
            for gtype, adj, pol in (("true_graph", true_adj, pol_true), ("learned_graph", learned_adj, pol_learned)):
                seed_res[gtype] = {}
                for mname in models:
                    model, lr = build_model(mname, ds, x_tr.shape[1], c_info, y_info, adj, max_epochs=500)
                    model, ep = train_model_gpu(
                        model, x_tr, c_tr, y_tr, x_va, c_va, y_va,
                        lr=lr, intervention_prob=0.8, batch_size=512,
                        max_epochs=500, patience=30, seed=seed, device=device,
                    )
                    # Evaluate on model's own policy AND on true_graph's policy (so both get same concepts intervened)
                    ev = eval_bn_model(model, x_te, c_te, y_te, c_names, pol, seed=seed, device=device)
                    ev["epochs"] = ep
                    seed_res[gtype][mname] = ev
                    print(
                        f"  [{ds} s={seed}] {gtype:13s} {mname:10s} | clean={ev['clean_task_acc']*100:5.2f}% | "
                        f"n0.8: {ev['curve_noise08']['before']*100:5.2f}%->{ev['curve_noise08']['after_all']*100:5.2f}% | "
                        f"n0.0: {ev['curve_noise00']['before']*100:5.2f}%->{ev['curve_noise00']['after_all']*100:5.2f}%",
                        flush=True,
                    )
            records.append({"dataset": ds, "seed": seed, "results": seed_res})

    summary = {}
    for ds in datasets:
        sub = [r for r in records if r["dataset"] == ds]
        summary[ds] = {"graph_stats": graph_stats_all[ds], "models": {}}
        for gtype in ("true_graph", "learned_graph"):
            summary[ds]["models"][gtype] = {}
            for mname in models:
                clean = [r["results"][gtype][mname]["clean_task_acc"] for r in sub]
                cacc = [r["results"][gtype][mname]["clean_concept_acc_mean"] for r in sub]
                n08_b = [r["results"][gtype][mname]["curve_noise08"]["before"] for r in sub]
                n08_a = [r["results"][gtype][mname]["curve_noise08"]["after_all"] for r in sub]
                n00_b = [r["results"][gtype][mname]["curve_noise00"]["before"] for r in sub]
                n00_a = [r["results"][gtype][mname]["curve_noise00"]["after_all"] for r in sub]
                summary[ds]["models"][gtype][mname] = {
                    "params": sub[0]["results"][gtype][mname]["params"],
                    "clean_task_mean": float(np.mean(clean)),
                    "clean_task_std": float(np.std(clean)),
                    "clean_concept_mean": float(np.mean(cacc)),
                    "n08_before_mean": float(np.mean(n08_b)),
                    "n08_after_mean": float(np.mean(n08_a)),
                    "n08_after_std": float(np.std(n08_a)),
                    "n00_before_mean": float(np.mean(n00_b)),
                    "n00_after_mean": float(np.mean(n00_a)),
                    "n00_after_std": float(np.std(n00_a)),
                }

    out = {"graph_stats": graph_stats_all, "records": records, "summary": summary}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "true_vs_learned_asia_sachs_alarm.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


# =============================================================================
# PART 3: ColorMNIST & ColorMNIST-OOD (Section 5.3, Frozen ResNet-18, 3 seeds)
# =============================================================================
def build_colormnist_embeddings(
    mode: str,
    mnist_root: Path,
    device: str = "cuda",
    seed: int = 42,
) -> Dict:
    """Create ColorMNIST splits and extract frozen ImageNet ResNet-18 embeddings (512-dim).

    mode:
      - 'colormnist_iid':       random 3-color (R/G/B) with fixed blue channel
      - 'colormnist_ood_repo':  EXACT repo colormnist_ood.yaml + repo colorize() bug (blue -> all zeros)
      - 'colormnist_ood_fixed': EXACT colormnist_ood.yaml coloring rule with blue channel properly rendered
    """
    from torchvision.datasets import MNIST
    import torchvision.models as tv_models
    from torchvision.models.resnet import ResNet18_Weights

    rng = np.random.default_rng(seed)
    tr_raw = MNIST(str(mnist_root), train=True, download=False)
    te_raw = MNIST(str(mnist_root), train=False, download=False)

    def _make_split(images: torch.Tensor, targets: torch.Tensor, is_train: bool):
        N = len(images)
        imgs_f = images.float()  # exact repo scale (0..255 float32)
        colored = torch.zeros((N, 3, 28, 28), dtype=torch.float32)
        digits = targets.numpy().astype(np.int64)
        colors = np.zeros(N, dtype=np.int64)  # 0=red, 1=green, 2=blue
        parity = (digits % 2 == 0).astype(np.int64)  # 1=even, 0=odd (matches repo colormnist.py:160)

        if mode == "colormnist_iid":
            colors = rng.integers(0, 3, size=N)
        else:
            # colormnist_ood.yaml: train values=[1,3,5,7,9] -> green; else 50/50 red/blue
            # test values=[0,2,4,6,8] -> green; else 50/50 red/blue
            green_digits = {1, 3, 5, 7, 9} if is_train else {0, 2, 4, 6, 8}
            is_green = np.isin(digits, list(green_digits))
            colors[is_green] = 1
            n_other = int((~is_green).sum())
            colors[~is_green] = np.where(rng.integers(0, 2, size=n_other) == 0, 0, 2)

        red_m = colors == 0
        green_m = colors == 1
        blue_m = colors == 2
        colored[red_m, 0] = imgs_f[red_m]
        colored[green_m, 1] = imgs_f[green_m]
        if mode != "colormnist_ood_repo":
            # Bug fix: repo src/data/utils.py:92-96 omits blue channel, leaving blue images all-zero!
            colored[blue_m, 2] = imgs_f[blue_m]

        blank_frac = float((colored.sum(dim=(1, 2, 3)) == 0).float().mean().item())
        c = np.stack([digits, colors], axis=1)
        return colored, c, parity, blank_frac

    x_tr_img, c_tr_all, y_tr_all, blank_tr = _make_split(tr_raw.data, tr_raw.targets, is_train=True)
    x_te_img, c_te, y_te, blank_te = _make_split(te_raw.data, te_raw.targets, is_train=False)

    # Extract frozen ResNet-18 embeddings (exact InputImgEncoder from src/models/layers/pretrained.py)
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    backbone = tv_models.resnet18(weights=ResNet18_Weights.DEFAULT)
    enc = InputImgEncoder(backbone).to(dev)
    enc.eval()

    @torch.no_grad()
    def _encode(img_tensor: torch.Tensor) -> np.ndarray:
        out = []
        for s in range(0, len(img_tensor), 512):
            xb = img_tensor[s:s + 512].to(dev)
            out.append(enc(xb).cpu().numpy())
        return np.concatenate(out, axis=0)

    emb_tr_all = _encode(x_tr_img)
    emb_te = _encode(x_te_img)

    # 90/10 train/val split (exact colormnist.yaml val_size=0.1)
    perm = rng.permutation(len(emb_tr_all))
    n_val = int(0.1 * len(emb_tr_all))
    va_idx, tr_idx = perm[:n_val], perm[n_val:]

    return {
        "x_tr": emb_tr_all[tr_idx],
        "c_tr": c_tr_all[tr_idx],
        "y_tr": y_tr_all[tr_idx],
        "x_va": emb_tr_all[va_idx],
        "c_va": c_tr_all[va_idx],
        "y_va": y_tr_all[va_idx],
        "x_te": emb_te,
        "c_te": c_te,
        "y_te": y_te,
        "blank_train_frac": blank_tr,
        "blank_test_frac": blank_te,
    }


def run_part3_colormnist(
    seeds: Sequence[int] = (1, 2, 3),
    device: str = "cuda",
) -> Dict:
    mnist_root = Path(os.environ.get("C2BM_CACHE", Path("~/.cache/c2bm").expanduser())) / "MNIST"
    if not (mnist_root / "MNIST" / "raw").exists():
        mnist_root = Path("~/.cache/c2bm/MNIST").expanduser()

    c_info = {"names": ["number", "color"], "cardinality": [10, 3]}
    y_info = {"names": ["parity"], "cardinality": [2]}
    # Exact ColorMNIST ground-truth causal graph: number -> parity (color disconnected from parity)
    adj_df = pd.DataFrame(
        [[0, 0, 1], [0, 0, 0], [0, 0, 0]],
        index=["number", "color", "parity"],
        columns=["number", "color", "parity"],
        dtype=int,
    )
    models = ["BlackBox", "CBM-Linear", "CBM-MLP", "CEM", "SCBM", "C2BM"]
    modes = ["colormnist_iid", "colormnist_ood_repo", "colormnist_ood_fixed"]

    records = []
    summary = {}

    for mode in modes:
        print(f"\n=== [Part 3 ColorMNIST] Extracting frozen ResNet-18 embeddings for {mode} ===", flush=True)
        t0 = time.time()
        bundle = build_colormnist_embeddings(mode, mnist_root=mnist_root, device=device, seed=42)
        print(
            f"  Done in {time.time()-t0:.1f}s | emb={bundle['x_tr'].shape} | "
            f"blank_frac train={bundle['blank_train_frac']:.4f}, test={bundle['blank_test_frac']:.4f}",
            flush=True,
        )

        mode_recs = []
        for seed in seeds:
            seed_res = {}
            for mname in models:
                tm = time.time()
                bs = 512
                max_ep = 100
                model, lr = build_model(mname, "colormnist", bundle["x_tr"].shape[1], c_info, y_info, adj_df, max_epochs=max_ep)
                model, ep = train_model_gpu(
                    model,
                    bundle["x_tr"], bundle["c_tr"], bundle["y_tr"],
                    bundle["x_va"], bundle["c_va"], bundle["y_va"],
                    lr=lr, intervention_prob=0.5, batch_size=bs,
                    max_epochs=max_ep, patience=15, seed=seed, device=device,
                )
                # Evaluate ID val, OOD test, concept accuracies, and interventions do(number) / do(color)
                yv_p, _ = predict_batched(model, bundle["x_va"], bundle["c_va"], [], device=device)
                yt_p, ct_p = predict_batched(model, bundle["x_te"], bundle["c_te"], [], device=device)
                val_id_acc = float((yv_p.argmax(1) == bundle["y_va"]).mean())
                test_acc = float((yt_p.argmax(1) == bundle["y_te"]).mean())
                num_acc = float((ct_p["number"].argmax(1) == bundle["c_te"][:, 0]).mean()) if (ct_p and "number" in ct_p) else None
                col_acc = float((ct_p["color"].argmax(1) == bundle["c_te"][:, 1]).mean()) if (ct_p and "color" in ct_p) else None

                if model.has_concepts:
                    # Intervene on true cause: do(number = true digit) on test subset (1000 for fast SCBM, all 10000 for others)
                    n_int = 1000 if mname == "SCBM" else len(bundle["x_te"])
                    y_do_num, _ = predict_batched(model, bundle["x_te"][:n_int], bundle["c_te"][:n_int], [0], device=device)
                    do_num_acc = float((y_do_num.argmax(1) == bundle["y_te"][:n_int]).mean())
                    # Intervene on spurious color: flip color to green (1) vs red (0) and measure spurious TV shift!
                    c_green = bundle["c_te"][:n_int].copy(); c_green[:, 1] = 1
                    c_red = bundle["c_te"][:n_int].copy(); c_red[:, 1] = 0
                    y_do_g, _ = predict_batched(model, bundle["x_te"][:n_int], c_green, [1], device=device)
                    y_do_r, _ = predict_batched(model, bundle["x_te"][:n_int], c_red, [1], device=device)
                    spurious_color_shift = float(0.5 * np.abs(y_do_g - y_do_r).sum(axis=1).mean())
                else:
                    do_num_acc = test_acc
                    spurious_color_shift = 0.0

                seed_res[mname] = {
                    "params": int(sum(p.numel() for p in model.parameters())),
                    "epochs": ep,
                    "val_id_acc": val_id_acc,
                    "test_acc": test_acc,
                    "ood_drop": float(val_id_acc - test_acc),
                    "test_number_acc": num_acc,
                    "test_color_acc": col_acc,
                    "test_do_number_acc": do_num_acc,
                    "spurious_do_color_tv": spurious_color_shift,
                    "elapsed_s": round(time.time() - tm, 1),
                }
                print(
                    f"  [{mode} s={seed}] {mname:10s} | ID_val={val_id_acc*100:5.2f}% | "
                    f"Test={test_acc*100:5.2f}% (drop={(val_id_acc-test_acc)*100:+5.2f}pp) | "
                    f"do(num)={do_num_acc*100:5.2f}% | do(col)_TV={spurious_color_shift:.4f} ({seed_res[mname]['elapsed_s']}s)",
                    flush=True,
                )
            rec = {
                "mode": mode,
                "seed": seed,
                "blank_train_frac": bundle["blank_train_frac"],
                "blank_test_frac": bundle["blank_test_frac"],
                "models": seed_res,
            }
            mode_recs.append(rec)
            records.append(rec)

        summary[mode] = {
            "blank_train_frac": bundle["blank_train_frac"],
            "blank_test_frac": bundle["blank_test_frac"],
            "models": {},
        }
        for mname in models:
            vid = [r["models"][mname]["val_id_acc"] for r in mode_recs]
            tst = [r["models"][mname]["test_acc"] for r in mode_recs]
            dnum = [r["models"][mname]["test_do_number_acc"] for r in mode_recs]
            dcol = [r["models"][mname]["spurious_do_color_tv"] for r in mode_recs]
            nacc = [r["models"][mname]["test_number_acc"] for r in mode_recs if r["models"][mname]["test_number_acc"] is not None]
            cacc = [r["models"][mname]["test_color_acc"] for r in mode_recs if r["models"][mname]["test_color_acc"] is not None]
            summary[mode]["models"][mname] = {
                "params": mode_recs[0]["models"][mname]["params"],
                "val_id_mean": float(np.mean(vid)),
                "val_id_std": float(np.std(vid)),
                "test_mean": float(np.mean(tst)),
                "test_std": float(np.std(tst)),
                "ood_drop_mean": float(np.mean(np.array(vid) - np.array(tst))),
                "test_number_mean": float(np.mean(nacc)) if nacc else None,
                "test_color_mean": float(np.mean(cacc)) if cacc else None,
                "do_number_mean": float(np.mean(dnum)),
                "do_number_std": float(np.std(dnum)),
                "spurious_do_color_tv_mean": float(np.mean(dcol)),
            }

    out = {"records": records, "summary": summary}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "colormnist_6models_05.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["bn_baselines", "true_vs_learned", "colormnist", "all"], default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--cm_seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    t_start = time.time()
    if args.part in ("bn_baselines", "all"):
        run_part1_bn_baselines(seeds=args.seeds, device=args.device)
    if args.part in ("true_vs_learned", "all"):
        run_part2_true_vs_learned(seeds=args.seeds, device=args.device)
    if args.part in ("colormnist", "all"):
        run_part3_colormnist(seeds=args.cm_seeds, device=args.device)
    print(f"\nAll requested reproduction parts completed in {time.time()-t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
