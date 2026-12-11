"""Locally normalized causal factor models for discrete Causal BNs.

All models are trained strictly on observational training data and export locally
normalized conditional probability tables P_theta(C_i | PA_i). This cleanly decouples
mechanism learning from inference: every model can be evaluated under the EXACT same
Variable Elimination engine (and separately under Loopy BP / Learned BPNN).

Factor families implemented:
  1. fit_mle_cpts             — empirical counting with uniform fallback on unseen configs.
  2. fit_smoothed_cpts        — Dirichlet smoothing (uniform OR empirical-marginal backoff),
                                with alpha selected on validation NLL.
  3. RelationalCausalFactorNet— Compact shared-basis relational neural causal factors:
                                W_{ji} = sum_b alpha_{ji,b} V_b (shared R-GCN bases across
                                all directed edges), h_i = GELU(sum_j m_{ji} + b_i),
                                P_theta(C_i | PA_i) = softmax(A_i h_i + c_i).
                                Setting shared_bases=False gives the UnsharedNeural ablation.
  4. fit_neural_prior_cpts    — Empirical-Bayes Dirichlet CPT backed off to a trained
                                RelationalCausalFactorNet prior on rare/unseen rows.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bn_exact import CausalBN


def count_parent_configs(bn: CausalBN, data: np.ndarray) -> Dict[str, np.ndarray]:
    """Count occurrences of each (parent_config, child_state) in integer data [N, num_nodes]."""
    idx = bn.node_to_idx
    counts: Dict[str, np.ndarray] = {}
    for n in bn.nodes:
        ps = bn.parents[n]
        shape = tuple(bn.cardinalities[p] for p in ps) + (bn.cardinalities[n],)
        arr = np.zeros(shape, dtype=np.float64)
        coords = tuple(data[:, idx[p]] for p in ps) + (data[:, idx[n]],)
        np.add.at(arr, coords, 1.0)
        counts[n] = arr
    return counts


def local_conditional_nll(bn_est: CausalBN, data: np.ndarray) -> float:
    """Mean per-sample joint negative log-likelihood = sum_i -log P(C_i | PA_i)."""
    idx = bn_est.node_to_idx
    total_nll = 0.0
    for n in bn_est.nodes:
        ps = bn_est.parents[n]
        cpt = np.clip(bn_est.cpts[n], 1e-12, 1.0)
        if not ps:
            probs = cpt[data[:, idx[n]]]
        else:
            coords = tuple(data[:, idx[p]] for p in ps) + (data[:, idx[n]],)
            probs = cpt[coords]
        total_nll += float(-np.log(probs).mean())
    return total_nll


def fit_mle_cpts(bn: CausalBN, train_data: np.ndarray) -> CausalBN:
    """Raw MLE CPTs with uniform fallback on unseen parent configurations."""
    counts = count_parent_configs(bn, train_data)
    cpts = {}
    for n in bn.nodes:
        c = counts[n]
        denom = c.sum(axis=-1, keepdims=True)
        K = bn.cardinalities[n]
        cpt = np.where(denom > 0, c / np.maximum(denom, 1.0), 1.0 / K)
        cpts[n] = cpt
    return bn.with_cpts(cpts, name=f"{bn.name}_mle")


def fit_smoothed_cpts(
    bn: CausalBN,
    train_data: np.ndarray,
    val_data: Optional[np.ndarray] = None,
    alphas: Sequence[float] = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0),
    backoff: str = "uniform",
) -> Tuple[CausalBN, float]:
    """Dirichlet-smoothed CPTs with uniform or empirical-marginal backoff."""
    counts = count_parent_configs(bn, train_data)
    idx = bn.node_to_idx
    marginals = {}
    for n in bn.nodes:
        K = bn.cardinalities[n]
        m = np.bincount(train_data[:, idx[n]], minlength=K).astype(np.float64)
        m = (m + 1e-3) / (m.sum() + K * 1e-3)
        marginals[n] = m

    def build(alpha: float) -> CausalBN:
        cpts = {}
        for n in bn.nodes:
            c = counts[n]
            K = bn.cardinalities[n]
            if backoff == "uniform":
                prior = np.full(K, alpha / K, dtype=np.float64)
            elif backoff == "marginal":
                prior = alpha * marginals[n]
            else:
                raise ValueError(f"Unknown backoff: {backoff}")
            smoothed = c + prior
            cpts[n] = smoothed / smoothed.sum(axis=-1, keepdims=True)
        return bn.with_cpts(cpts, name=f"{bn.name}_dirichlet_{backoff}")

    if val_data is None or len(alphas) == 1:
        a = float(alphas[0])
        return build(a), a

    best_bn, best_a, best_nll = None, float(alphas[0]), float("inf")
    for a in alphas:
        cand = build(float(a))
        nll = local_conditional_nll(cand, val_data)
        if nll < best_nll:
            best_nll, best_a, best_bn = nll, float(a), cand
    assert best_bn is not None
    return best_bn, best_a


def fit_neural_prior_cpts(
    bn: CausalBN,
    train_data: np.ndarray,
    val_data: np.ndarray,
    prior_bn: CausalBN,
    alphas: Sequence[float] = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 200.0),
) -> Tuple[CausalBN, float]:
    """Empirical-Bayes Dirichlet posterior using a learned neural causal factor as prior:
        P(C_i | PA_i) = (count(C_i, PA_i) + alpha * P_neural(C_i | PA_i)) / (count(PA_i) + alpha)
    Uses empirical counts where parent configurations are well-observed while backing off
    to the compositional relational neural factor on rare/unseen parent configurations.
    """
    counts = count_parent_configs(bn, train_data)

    def build(alpha: float) -> CausalBN:
        cpts = {}
        for n in bn.nodes:
            c = counts[n]
            smoothed = c + alpha * prior_bn.cpts[n]
            cpts[n] = smoothed / smoothed.sum(axis=-1, keepdims=True)
        return bn.with_cpts(cpts, name=f"{prior_bn.name}_eb_prior")

    best_bn, best_a, best_nll = None, float(alphas[0]), float("inf")
    for a in alphas:
        cand = build(float(a))
        nll = local_conditional_nll(cand, val_data)
        if nll < best_nll:
            best_nll, best_a, best_bn = nll, float(a), cand
    assert best_bn is not None
    return best_bn, best_a


class RelationalCausalFactorNet(nn.Module):
    """Compact locally normalized neural causal factor network with R-GCN basis sharing.

    For each non-root node i with parents PA_i:
      - Edge matrices built in one vectorized op:
          W = einsum('eb,bkd->ekd', alpha, bases)    (shared_bases=True)
          W = edge_weights                           (shared_bases=False)
      - Parent aggregation:
          h_i = GELU(sum_{j in PA_i} W_{ji}[pa_j] + b_i)   in R^d
      - Optional shared 2nd hidden layer (when shared_mlp=True)
      - Readout:
          P_theta(C_i | PA_i) = softmax(A_i h_i + c_i)

    Compact parameterization (~2.2k params across all 37 nodes of Alarm with d=16, n_bases=8),
    avoiding per-node MLP overparameterization in scarce-data regimes.
    """

    def __init__(
        self,
        bn: CausalBN,
        d_hidden: int = 16,
        n_bases: int = 8,
        shared_bases: bool = True,
        shared_mlp: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.bn = bn
        self.d_hidden = d_hidden
        self.n_bases = n_bases
        self.shared_bases = shared_bases
        self.shared_mlp = shared_mlp
        self.dropout = dropout

        self.max_card = max(bn.cardinalities.values())
        self.edges = bn.edges
        self.edge_to_idx = {e: k for k, e in enumerate(self.edges)}

        if shared_bases:
            self.bases = nn.Parameter(
                torch.randn(n_bases, self.max_card, d_hidden) / (self.max_card ** 0.5)
            )
            self.alpha = nn.Parameter(
                torch.randn(len(self.edges), n_bases) / (n_bases ** 0.5)
            )
        else:
            self.edge_weights = nn.Parameter(
                torch.randn(len(self.edges), self.max_card, d_hidden) / (self.max_card ** 0.5)
            )

        if shared_mlp:
            self.shared_hidden = nn.Sequential(
                nn.Linear(d_hidden, d_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_hidden, d_hidden),
            )

        self.root_logits = nn.ParameterDict()
        self.node_bias = nn.ParameterDict()
        self.readouts = nn.ModuleDict()

        # Precompute edge indices & parent column indices per non-root node for fast loops
        idx = bn.node_to_idx
        self._nonroot_meta: List[Tuple[str, int, List[int], List[int]]] = []
        self._root_meta: List[Tuple[str, int]] = []
        for n in bn.nodes:
            K = bn.cardinalities[n]
            ps = bn.parents[n]
            if not ps:
                self.root_logits[n] = nn.Parameter(torch.zeros(K))
                self._root_meta.append((n, idx[n]))
            else:
                self.node_bias[n] = nn.Parameter(torch.zeros(d_hidden))
                self.readouts[n] = nn.Linear(d_hidden, K)
                p_cols = [idx[p] for p in ps]
                e_ids = [self.edge_to_idx[(p, n)] for p in ps]
                self._nonroot_meta.append((n, idx[n], p_cols, e_ids))

    def _all_edge_matrices(self) -> torch.Tensor:
        """Compute all |E| edge weight matrices [|E|, K_max, d] in one vectorized einsum."""
        if self.shared_bases:
            return torch.einsum("eb,bkd->ekd", self.alpha, self.bases)
        return self.edge_weights

    def local_nll_loss(self, batch_int: torch.Tensor) -> torch.Tensor:
        """Sum of local conditional NLLs across all nodes on observational batch [B, N]."""
        B = batch_int.shape[0]
        W_all = self._all_edge_matrices()
        total = torch.tensor(0.0, device=batch_int.device)

        for n, ni in self._root_meta:
            logits = self.root_logits[n].unsqueeze(0).expand(B, -1)
            total = total + F.cross_entropy(logits, batch_int[:, ni])

        for n, ni, p_cols, e_ids in self._nonroot_meta:
            s = self.node_bias[n].unsqueeze(0).expand(B, -1)
            for p_col, eid in zip(p_cols, e_ids):
                s = s + W_all[eid][batch_int[:, p_col]]
            h = F.gelu(s)
            if self.dropout > 0.0 and self.training:
                h = F.dropout(h, p=self.dropout, training=True)
            if self.shared_mlp:
                h = h + 0.5 * self.shared_hidden(h)
            logits = self.readouts[n](h)
            total = total + F.cross_entropy(logits, batch_int[:, ni])
        return total

    @torch.no_grad()
    def export_cpts(self, device: Optional[torch.device] = None) -> CausalBN:
        """Export every node's locally normalized CPT tensor P_theta(C_i | PA_i)."""
        was_training = self.training
        self.eval()
        dev = device or next(self.parameters()).device
        W_all = self._all_edge_matrices()
        cpts: Dict[str, np.ndarray] = {}

        for n, _ in self._root_meta:
            cpts[n] = F.softmax(self.root_logits[n], dim=-1).cpu().numpy().astype(np.float64)

        for n, _, _, e_ids in self._nonroot_meta:
            ps = self.bn.parents[n]
            p_cards = [self.bn.cardinalities[p] for p in ps]
            grids = np.meshgrid(*[np.arange(k) for k in p_cards], indexing="ij")
            p_tensors = [torch.tensor(g.reshape(-1), dtype=torch.long, device=dev) for g in grids]
            B = p_tensors[0].shape[0]
            s = self.node_bias[n].unsqueeze(0).expand(B, -1)
            for pt, eid in zip(p_tensors, e_ids):
                s = s + W_all[eid][pt]
            h = F.gelu(s)
            if self.shared_mlp:
                h = h + 0.5 * self.shared_hidden(h)
            logits = self.readouts[n](h)
            probs = F.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
            cpts[n] = probs.reshape(*p_cards, self.bn.cardinalities[n])

        if was_training:
            self.train()
        suffix = f"relfactor_b{self.n_bases}" if self.shared_bases else "unshared_factor"
        return self.bn.with_cpts(cpts, name=f"{self.bn.name}_{suffix}")


def fit_neural_factor_model(
    bn: CausalBN,
    train_data: np.ndarray,
    val_data: np.ndarray,
    *,
    d_hidden: int = 16,
    n_bases: int = 8,
    shared_bases: bool = True,
    shared_mlp: bool = False,
    dropout: float = 0.0,
    lr: float = 8e-3,
    weight_decay: float = 5e-3,
    max_epochs: int = 400,
    patience: int = 35,
    batch_size: int = 512,
    seed: int = 0,
    device: str = "cpu",
) -> Tuple[RelationalCausalFactorNet, CausalBN, Dict[str, float]]:
    """Train RelationalCausalFactorNet on observational local conditional NLL (fast on CPU!)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    model = RelationalCausalFactorNet(
        bn=bn,
        d_hidden=d_hidden,
        n_bases=n_bases,
        shared_bases=shared_bases,
        shared_mlp=shared_mlp,
        dropout=dropout,
    ).to(dev)

    train_t = torch.tensor(train_data, dtype=torch.long, device=dev)
    val_t = torch.tensor(val_data, dtype=torch.long, device=dev)
    N = train_t.shape[0]
    bs = min(batch_size, N)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_val = float("inf")
    best_state = None
    best_epoch = 0
    bad = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        if bs >= N:
            opt.zero_grad()
            loss = model.local_nll_loss(train_t)
            loss.backward()
            opt.step()
        else:
            perm = torch.randperm(N, device=dev)
            for start in range(0, N, bs):
                batch = train_t[perm[start:start + bs]]
                opt.zero_grad()
                loss = model.local_nll_loss(batch)
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(model.local_nll_loss(val_t).item())
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    assert best_state is not None
    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    exported = model.export_cpts(device=dev)
    n_params = sum(p.numel() for p in model.parameters())
    return model, exported, {"best_val_nll": best_val, "best_epoch": best_epoch, "n_params": n_params}


def evaluate_cpt_stratified(
    true_bn: CausalBN,
    est_bn: CausalBN,
    train_data: np.ndarray,
    test_data: np.ndarray,
    rare_threshold: int = 5,
) -> Dict[str, float]:
    """Evaluate local conditional mechanism error stratified by parent-config training frequency."""
    train_counts = count_parent_configs(true_bn, train_data)
    idx = true_bn.node_to_idx

    buckets_tv: Dict[str, List[float]] = {"all": [], "common": [], "rare": [], "unseen": []}
    buckets_nll: Dict[str, List[float]] = {"all": [], "common": [], "rare": [], "unseen": []}
    row_tv: Dict[str, List[float]] = {"all": [], "common": [], "rare": [], "unseen": []}

    for n in true_bn.nodes:
        ps = true_bn.parents[n]
        if not ps:
            continue
        pa_counts = train_counts[n].sum(axis=-1)
        true_cpt = true_bn.cpts[n]
        est_cpt = np.clip(est_bn.cpts[n], 1e-12, 1.0)

        flat_counts = pa_counts.reshape(-1)
        flat_true = true_cpt.reshape(-1, true_bn.cardinalities[n])
        flat_est = est_cpt.reshape(-1, true_bn.cardinalities[n])
        tv_rows = 0.5 * np.abs(flat_true - flat_est).sum(axis=-1)
        for cnt, tv_val in zip(flat_counts, tv_rows):
            row_tv["all"].append(float(tv_val))
            if cnt == 0:
                row_tv["unseen"].append(float(tv_val))
            elif cnt <= rare_threshold:
                row_tv["rare"].append(float(tv_val))
            else:
                row_tv["common"].append(float(tv_val))

        p_coords = tuple(test_data[:, idx[p]] for p in ps)
        c_vals = test_data[:, idx[n]]
        sample_cnt = pa_counts[p_coords]
        p_true = true_cpt[p_coords]
        p_est = est_cpt[p_coords]
        sample_tv = 0.5 * np.abs(p_true - p_est).sum(axis=-1)
        sample_nll = -np.log(p_est[np.arange(len(c_vals)), c_vals])

        buckets_tv["all"].extend(sample_tv.tolist())
        buckets_nll["all"].extend(sample_nll.tolist())
        for name, mask in [
            ("unseen", sample_cnt == 0),
            ("rare", (sample_cnt >= 1) & (sample_cnt <= rare_threshold)),
            ("common", sample_cnt > rare_threshold),
        ]:
            if np.any(mask):
                buckets_tv[name].extend(sample_tv[mask].tolist())
                buckets_nll[name].extend(sample_nll[mask].tolist())

    out: Dict[str, float] = {}
    for k in ("all", "common", "rare", "unseen"):
        out[f"test_tv_{k}"] = float(np.mean(buckets_tv[k])) if buckets_tv[k] else float("nan")
        out[f"test_nll_{k}"] = float(np.mean(buckets_nll[k])) if buckets_nll[k] else float("nan")
        out[f"test_count_{k}"] = int(len(buckets_tv[k]))
        out[f"row_tv_{k}"] = float(np.mean(row_tv[k])) if row_tv[k] else float("nan")
        out[f"row_count_{k}"] = int(len(row_tv[k]))
    out["joint_test_nll"] = local_conditional_nll(est_bn, test_data)
    return out
