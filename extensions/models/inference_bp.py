"""Differentiable Bipartite Variable-Factor MPNN (Damped Loopy BP & Learned BPNN).

Implements message passing on the causal factor graph (variable nodes V, factor nodes F)
with exact Pearl surgery:
  - obs(k = v): keeps factor f_k active, clamps variable k's unary log-potential to delta(v).
  - do(k = v):  disconnects factor f_k (mutilation!) and clamps variable k to delta(v),
                while keeping all outgoing edges from variable k to children's factors intact.

Supports two inference modes on the EXACT same causal factors:
  1. Ordinary Damped Loopy BP (damping gamma, zero learned inference parameters).
  2. Learned BPNN (Kuck et al. 2020 style): per-edge learned damping & message-scaling
     initialized at exact damped Loopy BP, trained on masked observational queries to
     compensate for loopy overcounting on cyclic graphs like Alarm.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bn_exact import CausalBN


class CausalFactorGraphBP(nn.Module):
    """Differentiable Bipartite Variable-Factor Belief Propagation / BPNN."""

    def __init__(
        self,
        bn: CausalBN,
        n_iters: int = 12,
        init_damping: float = 0.5,
        learnable: bool = False,
        device: str = "cpu",
    ):
        super().__init__()
        self.bn = bn
        self.n_iters = n_iters
        self.learnable = learnable
        self.dev = torch.device(device)

        # Register log-CPTs as fixed buffers (inference module operates on fixed factors)
        self.scopes: Dict[str, List[str]] = {}
        self.var_to_factors: Dict[str, List[str]] = {n: [] for n in bn.nodes}
        self.bipartite_edges: List[Tuple[str, str]] = []  # (factor_name, var_name)

        for n in bn.nodes:
            sc = list(bn.parents[n]) + [n]
            self.scopes[n] = sc
            log_cpt = torch.tensor(
                np.log(np.clip(bn.cpts[n], 1e-12, 1.0)),
                dtype=torch.float32,
                device=self.dev,
            )
            self.register_buffer(f"log_cpt_{n}", log_cpt)
            for v in sc:
                self.var_to_factors[v].append(n)
                self.bipartite_edges.append((n, v))

        self.edge_to_id = {e: i for i, e in enumerate(self.bipartite_edges)}
        # Damping parameter in logit space: sigmoid(logit) = damping weight on NEW message
        init_logit = float(np.log(init_damping / (1.0 - init_damping)))
        if learnable:
            self.damp_logits = nn.Parameter(
                torch.full((len(self.bipartite_edges),), init_logit, device=self.dev)
            )
            # Learned temperature / message reweighting (Bethe/tree-reweighted style, initialized at 1.0)
            self.msg_scale = nn.Parameter(
                torch.ones(len(self.bipartite_edges), device=self.dev)
            )
        else:
            self.register_buffer(
                "damp_logits",
                torch.full((len(self.bipartite_edges),), init_logit, device=self.dev),
            )
            self.register_buffer(
                "msg_scale",
                torch.ones(len(self.bipartite_edges), device=self.dev),
            )

    def _log_cpt(self, factor_name: str) -> torch.Tensor:
        return getattr(self, f"log_cpt_{factor_name}")

    def forward_beliefs(
        self,
        obs_mask: torch.Tensor,
        do_mask: torch.Tensor,
        values: torch.Tensor,
        soft_log_unary: Optional[Dict[str, torch.Tensor]] = None,
        n_iters: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Batched differentiable Belief Propagation on the causal factor graph.

        Args:
          obs_mask: [B, N] bool — observed variables (keep factor f_k)
          do_mask:  [B, N] bool — intervened variables (delete factor f_k)
          values:   [B, N] long — integer state values where obs_mask or do_mask is True
          soft_log_unary: optional dict {node_name: [B, K_node]} log soft unary potentials
        Returns:
          dict {node_name: [B, K_node]} posterior marginal probabilities
        """
        B = values.shape[0]
        dev = values.device
        iters = n_iters or self.n_iters
        idx = self.bn.node_to_idx

        # Build unary log-potentials [B, K_v] for each variable v
        unary: Dict[str, torch.Tensor] = {}
        clamped_mask = obs_mask | do_mask
        for v in self.bn.nodes:
            vi = idx[v]
            K = self.bn.cardinalities[v]
            u = torch.zeros((B, K), dtype=torch.float32, device=dev)
            if soft_log_unary and v in soft_log_unary:
                u = u + soft_log_unary[v]
            # Hard clamp overrides soft unary on obs/do positions
            hard = torch.full((B, K), -30.0, dtype=torch.float32, device=dev)
            hard.scatter_(1, values[:, vi:vi + 1].clamp(0, K - 1), 0.0)
            cm = clamped_mask[:, vi].unsqueeze(-1)
            unary[v] = torch.where(cm, hard, u)

        # Initialize factor-to-variable log messages m_{f -> v}: [B, K_v]
        f2v: Dict[Tuple[str, str], torch.Tensor] = {
            (f, v): torch.zeros((B, self.bn.cardinalities[v]), dtype=torch.float32, device=dev)
            for f, v in self.bipartite_edges
        }
        # Variable-to-factor messages initialized to unary
        v2f: Dict[Tuple[str, str], torch.Tensor] = {
            (v, f): unary[v] for f, v in self.bipartite_edges
        }

        damps = torch.sigmoid(self.damp_logits)
        scales = F.softplus(self.msg_scale - 1.0 + float(np.log(np.e - 1.0))) if self.learnable else self.msg_scale

        for _ in range(iters):
            # 1. Factor-to-variable update (sum-product in log domain)
            new_f2v: Dict[Tuple[str, str], torch.Tensor] = {}
            for f in self.bn.nodes:
                sc = self.scopes[f]
                log_psi = self._log_cpt(f)  # shape (*cards)
                # Factor f is active iff sample does NOT intervene on f (do_mask[:, idx[f]] == False)
                active_f = (~do_mask[:, idx[f]]).float().unsqueeze(-1)  # [B, 1]

                # Expand log_psi to [B, *cards] and add incoming v2f messages
                joint = log_psi.unsqueeze(0).expand(B, *log_psi.shape).clone()
                ndim = len(sc)
                for ax, v in enumerate(sc):
                    msg = v2f[(v, f)]  # [B, K_v]
                    shape = [B] + [1] * ndim
                    shape[ax + 1] = self.bn.cardinalities[v]
                    joint = joint + msg.reshape(shape)

                # For each variable v in scope, subtract its own v2f and logsumexp over all other axes
                for ax, v in enumerate(sc):
                    msg_self = v2f[(v, f)]
                    shape = [B] + [1] * ndim
                    shape[ax + 1] = self.bn.cardinalities[v]
                    without_v = joint - msg_self.reshape(shape)
                    reduce_axes = [a + 1 for a in range(ndim) if a != ax]
                    if reduce_axes:
                        raw = torch.logsumexp(without_v, dim=reduce_axes)  # [B, K_v]
                    else:
                        raw = without_v  # root factor, single variable
                    # Normalize log-message (subtract logsumexp)
                    raw = raw - torch.logsumexp(raw, dim=-1, keepdim=True)
                    # Pearl mutilation: if do(f), factor f sends uniform 0 log-message to ALL neighbors
                    raw = raw * active_f

                    eid = self.edge_to_id[(f, v)]
                    raw = raw * scales[eid]
                    gamma = damps[eid]
                    updated = (1.0 - gamma) * f2v[(f, v)] + gamma * raw
                    updated = updated - torch.logsumexp(updated, dim=-1, keepdim=True)
                    new_f2v[(f, v)] = updated
            f2v = new_f2v

            # 2. Variable-to-factor update
            new_v2f: Dict[Tuple[str, str], torch.Tensor] = {}
            for v in self.bn.nodes:
                nbrs = self.var_to_factors[v]
                total = unary[v]
                for f in nbrs:
                    total = total + f2v[(f, v)]
                for f in nbrs:
                    m = total - f2v[(f, v)]
                    m = m - torch.logsumexp(m, dim=-1, keepdim=True)
                    new_v2f[(v, f)] = m
            v2f = new_v2f

        # Final beliefs
        beliefs: Dict[str, torch.Tensor] = {}
        for v in self.bn.nodes:
            total = unary[v]
            for f in self.var_to_factors[v]:
                total = total + f2v[(f, v)]
            beliefs[v] = F.softmax(total, dim=-1)
        return beliefs

    @torch.no_grad()
    def query_single(
        self,
        target: str,
        obs: Optional[Mapping[str, int | str]] = None,
        do: Optional[Mapping[str, int | str]] = None,
        soft_evidence: Optional[Mapping[str, np.ndarray]] = None,
        n_iters: Optional[int] = None,
    ) -> np.ndarray:
        """Convenience single-query API matching CausalBN.query_exact."""
        N = len(self.bn.nodes)
        idx = self.bn.node_to_idx
        obs_mask = torch.zeros((1, N), dtype=torch.bool, device=self.dev)
        do_mask = torch.zeros((1, N), dtype=torch.bool, device=self.dev)
        values = torch.zeros((1, N), dtype=torch.long, device=self.dev)
        if do:
            for k, v in do.items():
                do_mask[0, idx[k]] = True
                values[0, idx[k]] = self.bn.state_index(k, v)
        if obs:
            for k, v in obs.items():
                if not (do and k in do):
                    obs_mask[0, idx[k]] = True
                    values[0, idx[k]] = self.bn.state_index(k, v)
        soft_log = None
        if soft_evidence:
            soft_log = {
                k: torch.tensor(
                    np.log(np.clip(vec, 1e-12, None)), dtype=torch.float32, device=self.dev
                ).unsqueeze(0)
                for k, vec in soft_evidence.items()
            }
        beliefs = self.forward_beliefs(obs_mask, do_mask, values, soft_log_unary=soft_log, n_iters=n_iters)
        return beliefs[target][0].cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def query_batch(
        self,
        queries: List[Dict],
        soft_ev_list: Optional[List[Optional[Mapping[str, np.ndarray]]]] = None,
        n_iters: Optional[int] = None,
    ) -> List[np.ndarray]:
        """Vectorized evaluation of a batch of (target, obs, do, soft_evidence) queries."""
        B = len(queries)
        if B == 0:
            return []
        N = len(self.bn.nodes)
        idx = self.bn.node_to_idx
        obs_mask = torch.zeros((B, N), dtype=torch.bool, device=self.dev)
        do_mask = torch.zeros((B, N), dtype=torch.bool, device=self.dev)
        values = torch.zeros((B, N), dtype=torch.long, device=self.dev)

        for b, q in enumerate(queries):
            for k, v in q.get("do", {}).items():
                do_mask[b, idx[k]] = True
                values[b, idx[k]] = self.bn.state_index(k, v)
            for k, v in q.get("obs", {}).items():
                if k not in q.get("do", {}):
                    obs_mask[b, idx[k]] = True
                    values[b, idx[k]] = self.bn.state_index(k, v)

        soft_log = None
        if soft_ev_list is not None:
            soft_log = {
                v: torch.zeros((B, self.bn.cardinalities[v]), dtype=torch.float32, device=self.dev)
                for v in self.bn.nodes
            }
            for b, sev in enumerate(soft_ev_list):
                if sev:
                    for k, vec in sev.items():
                        soft_log[k][b] = torch.tensor(
                            np.log(np.clip(vec, 1e-12, None)), dtype=torch.float32, device=self.dev
                        )

        beliefs = self.forward_beliefs(obs_mask, do_mask, values, soft_log_unary=soft_log, n_iters=n_iters)
        return [beliefs[q["target"]][b].cpu().numpy().astype(np.float64) for b, q in enumerate(queries)]


def fit_learned_bpnn(
    est_bn: CausalBN,
    train_data: np.ndarray,
    val_data: np.ndarray,
    *,
    n_iters: int = 10,
    n_epochs: int = 25,
    batch_size: int = 512,
    lr: float = 3e-2,
    seed: int = 0,
    device: str = "cpu",
) -> CausalFactorGraphBP:
    """Train BPNN message damping & reweighting parameters on masked observational queries.

    Only learns the bipartite inference parameters (damp_logits, msg_scale) on FIXED
    causal factors est_bn, so causal modularity is strictly preserved.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    bpnn = CausalFactorGraphBP(est_bn, n_iters=n_iters, init_damping=0.5, learnable=True, device=device)

    train_t = torch.tensor(train_data, dtype=torch.long, device=dev)
    val_t = torch.tensor(val_data, dtype=torch.long, device=dev)
    N_tr, num_nodes = train_t.shape
    bs = min(batch_size, N_tr)
    opt = torch.optim.Adam(bpnn.parameters(), lr=lr)

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in bpnn.state_dict().items()}

    def masked_loss(batch: torch.Tensor, rng_gen: torch.Generator) -> torch.Tensor:
        B = batch.shape[0]
        # Random observation density per sample in [0.15, 0.70]
        p_obs = 0.15 + 0.55 * torch.rand((B, 1), generator=rng_gen, device=dev)
        obs_mask = torch.rand((B, num_nodes), generator=rng_gen, device=dev) < p_obs
        do_mask = torch.zeros_like(obs_mask)
        beliefs = bpnn.forward_beliefs(obs_mask, do_mask, batch)
        loss = torch.tensor(0.0, device=dev)
        count = 0
        for vi, v in enumerate(est_bn.nodes):
            unobs = ~obs_mask[:, vi]
            if unobs.any():
                probs = beliefs[v][unobs].clamp(1e-7, 1.0)
                loss = loss + F.nll_loss(torch.log(probs), batch[unobs, vi])
                count += 1
        return loss / max(count, 1)

    gen = torch.Generator(device=dev).manual_seed(seed + 100)
    val_gen = torch.Generator(device=dev).manual_seed(seed + 999)

    for _ in range(n_epochs):
        bpnn.train()
        perm = torch.randperm(N_tr, device=dev)
        for start in range(0, N_tr, bs):
            batch = train_t[perm[start:start + bs]]
            opt.zero_grad()
            loss = masked_loss(batch, gen)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bpnn.parameters(), 2.0)
            opt.step()

        bpnn.eval()
        with torch.no_grad():
            val_gen.manual_seed(seed + 999)
            vloss = float(masked_loss(val_t[: min(512, len(val_t))], val_gen).item())
        if vloss < best_val:
            best_val = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in bpnn.state_dict().items()}

    bpnn.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    bpnn.eval()
    return bpnn
