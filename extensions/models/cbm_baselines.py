"""Wrappers for repository CBM baselines (C2BM, C2BM-RelMP, SCBM), train-only autoencoder,
and end-to-end Continuous-Input Factor-Graph CBM.

All wrappers share identical data splits and strictly fit the autoencoder on the
training split only (avoiding the train+val+test leakage in src/data/autoencoder.py).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler

# Ensure repo root and Claude's RelMP module are importable
REPO_ROOT = Path(__file__).resolve().parents[2]
CLAUDE_CAUSALMP = Path(__file__).resolve().parent
for p in (str(REPO_ROOT), str(CLAUDE_CAUSALMP)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.data.autoencoder import Autoencoder
from src.models.c2bm import C2BM
from src.models.scbm import SCBM
import src.models.scbm_utils.minimize_constraint as _scbm_mc
from c2bm_relmp import C2BMRelMP

# SciPy >= 1.16 enforces strict float64 inputs for SLSQP; wrap minimize_scipy cleanly
# without modifying repository source files.
_ORIG_MINIMIZE_SCIPY = _scbm_mc.minimize_scipy


def _float64_minimize_scipy(fun, x0, *args, **kwargs):
    x0_64 = np.asarray(x0, dtype=np.float64)

    def fun64(x):
        res = fun(x)
        if isinstance(res, tuple):
            return float(res[0]), np.asarray(res[1], dtype=np.float64)
        return float(res)

    if "constraints" in kwargs and isinstance(kwargs["constraints"], dict):
        c = dict(kwargs["constraints"])
        ofun, ojac = c["fun"], c["jac"]
        c["fun"] = lambda x: np.asarray(ofun(x), dtype=np.float64)
        c["jac"] = lambda x: np.asarray(ojac(x), dtype=np.float64)
        kwargs["constraints"] = c
    return _ORIG_MINIMIZE_SCIPY(fun64, x0_64, *args, **kwargs)


_scbm_mc.minimize_scipy = _float64_minimize_scipy

from bn_exact import CausalBN
from inference_bp import CausalFactorGraphBP


class TrainOnlyAutoencoderBundle:
    """Train-only autoencoder matching src/data/autoencoder.py + exact Gaussian likelihood."""

    def __init__(
        self,
        bn: CausalBN,
        selected_vars: Sequence[str],
        latent_dim: int = 32,
        noise_level: float = 0.5,
        lr: float = 5e-4,
        epochs: int = 800,
        batch_size: int = 512,
        patience: int = 50,
        seed: int = 0,
        device: str = "cpu",
    ):
        self.bn = bn
        self.selected_vars = list(selected_vars)
        self.selected_indices = [bn.node_to_idx[v] for v in self.selected_vars]
        self.latent_dim = latent_dim
        self.noise_level = noise_level
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.seed = seed
        self.dev = torch.device(device)
        self.ae = Autoencoder(len(self.selected_vars), latent_dim).to(self.dev)
        self.scaler = StandardScaler()

    def fit(self, train_int: np.ndarray) -> "TrainOnlyAutoencoderBundle":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        X_tr = torch.tensor(
            train_int[:, self.selected_indices], dtype=torch.float32, device=self.dev
        )
        opt = torch.optim.Adam(self.ae.parameters(), lr=self.lr)
        crit = nn.MSELoss()
        N = X_tr.shape[0]
        bs = min(self.batch_size, N)

        best_loss = float("inf")
        best_state = None
        bad = 0
        for _ in range(self.epochs):
            self.ae.train()
            perm = torch.randperm(N, device=self.dev)
            tot = 0.0
            for s in range(0, N, bs):
                b = X_tr[perm[s:s + bs]]
                opt.zero_grad()
                _, rec = self.ae(b)
                loss = crit(rec, b)
                loss.backward()
                opt.step()
                tot += float(loss.item()) * len(b)
            tot /= N
            if tot < best_loss - 1e-6:
                best_loss = tot
                best_state = {k: v.detach().cpu().clone() for k, v in self.ae.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        assert best_state is not None
        self.ae.load_state_dict({k: v.to(self.dev) for k, v in best_state.items()})
        self.ae.eval()

        # Fit StandardScaler strictly on noisy training embeddings
        raw_train = self._encode_raw(train_int, seed=self.seed + 1000)
        self.scaler.fit(raw_train)
        return self

    @torch.no_grad()
    def _encode_raw(self, data_int: np.ndarray, seed: int) -> np.ndarray:
        self.ae.eval()
        g = torch.Generator(device=self.dev).manual_seed(seed)
        X = torch.tensor(data_int[:, self.selected_indices], dtype=torch.float32, device=self.dev)
        enc, _ = self.ae(X)
        if self.noise_level > 0.0:
            eps = torch.randn(enc.shape, generator=g, device=self.dev, dtype=enc.dtype)
            enc = (1.0 - self.noise_level) * enc + self.noise_level * eps
        return enc.cpu().numpy().astype(np.float64)

    def encode(self, data_int: np.ndarray, seed: int) -> np.ndarray:
        raw = self._encode_raw(data_int, seed=seed)
        return self.scaler.transform(raw).astype(np.float32)

    @torch.no_grad()
    def exact_log_likelihood(self, x_scaled: np.ndarray, states_int: np.ndarray) -> np.ndarray:
        """Exact log p(x_raw | state) up to additive constant over all enumerated states.

        Because x_raw = (1 - sigma) * enc(c_selected) + sigma * N(0, I),
        log p(x_raw | state) = -0.5 / sigma^2 * ||x_raw - (1 - sigma) * enc(state)||^2.
        Args:
          x_scaled: [B, D] standardized embeddings
          states_int: [S, N] enumerated BN states in bn.nodes order
        Returns:
          log_lik: [B, S] float64
        """
        if self.noise_level <= 0.0:
            raise ValueError("Exact Gaussian density requires noise_level > 0")
        self.ae.eval()
        x_raw = self.scaler.inverse_transform(x_scaled).astype(np.float64)  # [B, D]
        st = torch.tensor(states_int[:, self.selected_indices], dtype=torch.float32, device=self.dev)
        means, _ = self.ae(st)
        means = ((1.0 - self.noise_level) * means).cpu().numpy().astype(np.float64)  # [S, D]
        # Pairwise squared Euclidean distance: [B, S]
        x2 = (x_raw ** 2).sum(axis=1, keepdims=True)
        m2 = (means ** 2).sum(axis=1, keepdims=True).T
        sq_dist = np.maximum(x2 + m2 - 2.0 * (x_raw @ means.T), 0.0)
        return -0.5 * sq_dist / (self.noise_level ** 2)


def _repo_c_y_ordering(bn: CausalBN) -> Tuple[List[str], Dict, Dict, np.ndarray]:
    """Build c_info, y_info, graph_labels (concepts first, target last) for repo models."""
    c_names = [n for n in bn.nodes if n != bn.target]
    y_names = [bn.target]
    labels = c_names + y_names
    c_info = {"names": c_names, "cardinality": [bn.cardinalities[n] for n in c_names]}
    y_info = {"names": y_names, "cardinality": [bn.cardinalities[bn.target]]}
    adj = bn.adjacency_matrix(labels)
    return labels, c_info, y_info, adj


def _reorder_data_for_repo(bn: CausalBN, data_int: np.ndarray, labels: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    idx = bn.node_to_idx
    c_cols = [idx[n] for n in labels[:-1]]
    y_col = idx[labels[-1]]
    return data_int[:, c_cols], data_int[:, y_col]


def train_repo_cbm(
    model_kind: str,
    bn: CausalBN,
    x_train: np.ndarray,
    data_train: np.ndarray,
    x_val: np.ndarray,
    data_val: np.ndarray,
    *,
    hidden_size: int = 64,
    concept_hidden_size: int = 4,
    lr: float = 4e-4,
    concept_loss_weight: float = 0.8,
    intervention_prob: float = 0.25,
    max_epochs: int = 300,
    patience: int = 30,
    batch_size: int = 512,
    seed: int = 0,
    device: str = "cpu",
    n_bases: int = 4,
) -> Tuple[nn.Module, List[str]]:
    """Train C2BM, C2BMRelMP, or SCBM cleanly in PyTorch (matching repo hyperparameters)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    labels, c_info, y_info, adj = _repo_c_y_ordering(bn)
    c_tr, y_tr = _reorder_data_for_repo(bn, data_train, labels)
    c_va, y_va = _reorder_data_for_repo(bn, data_val, labels)
    in_dim = x_train.shape[1]
    out_dim = bn.cardinalities[bn.target]

    if model_kind == "c2bm":
        model = C2BM(
            input_size=in_dim,
            hidden_size=hidden_size,
            concept_hidden_size=concept_hidden_size,
            output_size=out_dim,
            concept_loss_weight=concept_loss_weight,
            c_info=c_info,
            y_info=y_info,
            graph=adj.tolist(),
            graph_labels=labels,
            prop_type="equations",
        ).to(dev)
    elif model_kind == "relmp":
        model = C2BMRelMP(
            input_size=in_dim,
            hidden_size=hidden_size,
            concept_hidden_size=concept_hidden_size,
            output_size=out_dim,
            concept_loss_weight=concept_loss_weight,
            c_info=c_info,
            y_info=y_info,
            graph=adj.tolist(),
            graph_labels=labels,
            n_bases=n_bases,
        ).to(dev)
    elif model_kind == "scbm":
        model = SCBM(
            input_size=in_dim,
            hidden_size=hidden_size,
            output_size=out_dim,
            decoder_hidden_size=hidden_size,
            cov_type="amortized",
            num_monte_carlo=50,
            max_epochs=max_epochs,
            c_info=c_info,
            y_info=y_info,
        ).to(dev)
    else:
        raise ValueError(f"Unknown model_kind: {model_kind}")

    x_tr_t = torch.tensor(x_train, dtype=torch.float32, device=dev)
    c_tr_t = torch.tensor(c_tr, dtype=torch.float32, device=dev)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=dev)
    x_va_t = torch.tensor(x_val, dtype=torch.float32, device=dev)
    c_va_t = torch.tensor(c_va, dtype=torch.float32, device=dev)
    y_va_t = torch.tensor(y_va, dtype=torch.long, device=dev)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    N = len(x_tr_t)
    bs = min(batch_size, N)
    best_val = float("inf")
    best_state = None
    bad = 0

    for epoch in range(max_epochs):
        if model_kind == "scbm":
            model.training_epoch = epoch
        model.train()
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, bs):
            idx_b = perm[s:s + bs]
            xb, cb, yb = x_tr_t[idx_b], c_tr_t[idx_b], y_tr_t[idx_b]
            interv = (torch.rand_like(cb) < intervention_prob).float() if model_kind != "scbm" else torch.zeros_like(cb)
            opt.zero_grad()
            y_out, c_out = model(xb, cb, interv)
            yl, cl = model.filter_output_for_loss(y_out, c_out)
            loss = model.loss(yl, yb, cl, cb)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            z_va = torch.zeros_like(c_va_t)
            y_out, c_out = model(x_va_t, c_va_t, z_va)
            yl, cl = model.filter_output_for_loss(y_out, c_out)
            vloss = float(model.loss(yl, y_va_t, cl, c_va_t).item())
        if vloss < best_val - 1e-5:
            best_val = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    assert best_state is not None
    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return model, labels


@torch.no_grad()
def predict_repo_cbm(
    model: nn.Module,
    labels: Sequence[str],
    x: np.ndarray,
    interventions: Optional[Mapping[str, int]] = None,
    device: str = "cpu",
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Query a trained repo model (C2BM, RelMP, SCBM) with fixed interventions on concepts."""
    dev = torch.device(device)
    model.eval()
    B = x.shape[0]
    c_names = list(labels[:-1])
    c_val = torch.zeros((B, len(c_names)), dtype=torch.float32, device=dev)
    i_idx = torch.zeros((B, len(c_names)), dtype=torch.float32, device=dev)
    if interventions:
        for name, val in interventions.items():
            if name in c_names:
                j = c_names.index(name)
                c_val[:, j] = float(val)
                i_idx[:, j] = 1.0
    xt = torch.tensor(x, dtype=torch.float32, device=dev)
    # Note: SCBM uses torchmin inside maybe_intervene_scbm which needs autograd enabled internally
    if isinstance(model, SCBM) and interventions:
        with torch.enable_grad():
            y_out, c_out = model(xt, c_val, i_idx)
    else:
        y_out, c_out = model(xt, c_val, i_idx)
    y_probs, c_probs = model.filter_output_for_metric(y_out, c_out)
    y_np = y_probs.detach().cpu().numpy().astype(np.float64)
    c_np = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in c_probs.items()}
    return y_np, c_np


class ContinuousFactorCBM(nn.Module):
    """End-to-end Continuous-Input Causal Factor-Graph CBM.

    Combines:
      1. A fixed locally normalized causal factor graph `est_bn` (learned via RelFactor),
         so causal modularity and Pearl `obs` vs. `do` surgery are guaranteed by construction.
      2. A neural unary encoder mapping continuous input x -> per-variable log-likelihood
         potentials u_i(x) (only on variables encoded by x, or all non-target variables),
         trained end-to-end through differentiable BP (so any correlation/overcounting in x
         is automatically calibrated against the causal factors!).

    At test time:
      - `obs(C_k = v)`: keeps factor f_k and clamps variable k to v.
      - `do(C_k = v)`:  deletes factor f_k AND removes x's unary potential on k, clamping k to v.
    """

    def __init__(
        self,
        est_bn: CausalBN,
        input_dim: int,
        unary_vars: Optional[Sequence[str]] = None,
        hidden_size: int = 64,
        n_bp_iters: int = 10,
        device: str = "cpu",
    ):
        super().__init__()
        self.bn = est_bn
        self.unary_vars = list(unary_vars) if unary_vars is not None else [n for n in est_bn.nodes if n != est_bn.target]
        self.bp = CausalFactorGraphBP(est_bn, n_iters=n_bp_iters, init_damping=0.5, learnable=False, device=device)

        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
        )
        self.unary_heads = nn.ModuleDict({
            v: nn.Linear(hidden_size, est_bn.cardinalities[v]) for v in self.unary_vars
        })
        # Start near zero unary potentials so BP begins at the calibrated causal prior
        for head in self.unary_heads.values():
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.to(torch.device(device))

    def unary_log_potentials(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.backbone(x)
        out = {}
        for v in self.unary_vars:
            u = self.unary_heads[v](h)
            # Zero-center log-potentials for identifiability
            out[v] = u - u.mean(dim=-1, keepdim=True)
        return out

    def forward(
        self,
        x: torch.Tensor,
        obs_mask: Optional[torch.Tensor] = None,
        do_mask: Optional[torch.Tensor] = None,
        values: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B = x.shape[0]
        N = len(self.bn.nodes)
        dev = x.device
        if obs_mask is None:
            obs_mask = torch.zeros((B, N), dtype=torch.bool, device=dev)
        if do_mask is None:
            do_mask = torch.zeros((B, N), dtype=torch.bool, device=dev)
        if values is None:
            values = torch.zeros((B, N), dtype=torch.long, device=dev)
        soft_u = self.unary_log_potentials(x)
        return self.bp.forward_beliefs(obs_mask, do_mask, values, soft_log_unary=soft_u)


def train_continuous_factor_cbm(
    est_bn: CausalBN,
    x_train: np.ndarray,
    data_train: np.ndarray,
    x_val: np.ndarray,
    data_val: np.ndarray,
    *,
    unary_vars: Optional[Sequence[str]] = None,
    hidden_size: int = 64,
    n_bp_iters: int = 10,
    lr: float = 2e-3,
    weight_decay: float = 1e-3,
    max_epochs: int = 150,
    patience: int = 20,
    batch_size: int = 256,
    seed: int = 0,
    device: str = "cpu",
) -> ContinuousFactorCBM:
    """Train ContinuousFactorCBM end-to-end through BP on observational concept + task NLL."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    model = ContinuousFactorCBM(
        est_bn=est_bn,
        input_dim=x_train.shape[1],
        unary_vars=unary_vars,
        hidden_size=hidden_size,
        n_bp_iters=n_bp_iters,
        device=device,
    )
    x_tr = torch.tensor(x_train, dtype=torch.float32, device=dev)
    d_tr = torch.tensor(data_train, dtype=torch.long, device=dev)
    x_va = torch.tensor(x_val, dtype=torch.float32, device=dev)
    d_va = torch.tensor(data_val, dtype=torch.long, device=dev)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    N, num_nodes = d_tr.shape
    bs = min(batch_size, N)
    idx = est_bn.node_to_idx

    best_val = float("inf")
    best_state = None
    bad = 0

    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, bs):
            ib = perm[s:s + bs]
            xb, db = x_tr[ib], d_tr[ib]
            # Randomly drop out unary heads / reveal random obs concepts during training
            obs_m = torch.rand((len(ib), num_nodes), device=dev) < 0.2
            obs_m[:, idx[est_bn.target]] = False
            do_m = torch.zeros_like(obs_m)

            opt.zero_grad()
            beliefs = model(xb, obs_mask=obs_m, do_mask=do_m, values=db)
            loss = torch.tensor(0.0, device=dev)
            for v in est_bn.nodes:
                vi = idx[v]
                unobs = ~obs_m[:, vi]
                if unobs.any():
                    w = 2.0 if v == est_bn.target else 1.0
                    loss = loss + w * F.nll_loss(torch.log(beliefs[v][unobs].clamp(1e-7, 1.0)), db[unobs, vi])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            beliefs_va = model(x_va)
            vloss = 0.0
            for v in est_bn.nodes:
                vi = idx[v]
                w = 2.0 if v == est_bn.target else 1.0
                vloss += w * float(F.nll_loss(torch.log(beliefs_va[v].clamp(1e-7, 1.0)), d_va[:, vi]).item())
        if vloss < best_val - 1e-5:
            best_val = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    assert best_state is not None
    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return model
