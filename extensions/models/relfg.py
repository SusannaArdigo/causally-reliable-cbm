"""C2BM-RelFG: RelMP mechanisms used as factors of a causal factor graph (2026-12-06).

Unifies
  * RelMP  (docs_claude/esperimenti_causalmp/c2bm_causalmp.py): R-GCN shared-basis mechanisms with a
    multiplicative exogenous gate g_i(x);
  * the factor-graph CBM of docs_gemini (experiments/factors.py + inference_bp.py): locally normalised
    factors on the FULL concept graph, inference with Pearl surgery (obs keeps the factor, do deletes it).

Factor of a non-root node i, one CPT per sample:
    f_i(c_i | pa_i; x) = softmax_c( A_i [ g_i(x) * act( sum_j W_ji[pa_j] + b_i ) ] + c_i ),
    W_ji = sum_b alpha_ji,b V_b,       g_i(x) = 2 sigmoid(r_i(h(x)))   (starts at exactly 1)
Factor of a root:  f_r(c_r; x) = softmax(head_r(h(x))).

Inference modes (same parameters, same training loss):
    'exact'   : enumeration of all joint states (VE-equivalent; fine for Asia 2^8, ctxflip 2^6)
    'bp'      : damped loopy BP on the bipartite variable-factor graph with per-sample factors
                (port of docs_gemini CausalFactorGraphBP; needed for larger graphs)
    'forward' : RelMP-style single forward pass with plug-in soft parents; every edit is a clamp,
                nothing flows from children to parents (= RelMP inference)
Ablation use_gate=False: factors do not depend on x (= docs_gemini FactorGraph-CBM with x only on the roots).

No repository file is modified; this file has no dependency on the repository.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

NEG = -1e9


class RelFG(nn.Module):
    def __init__(self, nodes: List[str], parents: Dict[str, List[str]], cards: Dict[str, int], target: str,
                 input_dim: int, d: int = 16, n_bases: int = 4, hidden: int = 64, use_gate: bool = True,
                 inference: str = "exact", bp_iters: int = 20, bp_damping: float = 0.7):
        super().__init__()
        self.nodes, self.parents, self.cards, self.target = list(nodes), parents, cards, target
        self.idx = {n: i for i, n in enumerate(self.nodes)}
        self.use_gate, self.inference = use_gate, inference
        self.bp_iters, self.bp_damping = bp_iters, bp_damping
        self.roots = [n for n in self.nodes if not parents[n]]
        self.nonroots = [n for n in self.nodes if parents[n]]
        K = max(cards.values())
        self.backbone = nn.Sequential(nn.Linear(input_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.root_heads = nn.ModuleDict({n: nn.Linear(hidden, cards[n]) for n in self.roots})
        self.edges = [(j, i) for i in self.nonroots for j in parents[i]]
        self.eidx = {e: k for k, e in enumerate(self.edges)}
        self.bases = nn.Parameter(torch.randn(n_bases, K, d) / K ** 0.5)
        self.alpha = nn.Parameter(torch.randn(len(self.edges), n_bases) / n_bases ** 0.5)
        self.node_bias = nn.ParameterDict({n: nn.Parameter(torch.zeros(d)) for n in self.nonroots})
        self.gates = nn.ModuleDict({n: nn.Linear(hidden, d) for n in self.nonroots})
        for g in self.gates.values():
            nn.init.zeros_(g.weight); nn.init.zeros_(g.bias)
        self.readouts = nn.ModuleDict({n: nn.Linear(d, cards[n]) for n in self.nonroots})
        # parent-configuration grids (C order, same as reshape to [*pa_cards])
        for n in self.nonroots:
            pc = [cards[p] for p in parents[n]]
            grid = np.stack([g.reshape(-1) for g in np.meshgrid(*[np.arange(k) for k in pc], indexing="ij")], 1)
            self.register_buffer(f"grid_{n}", torch.tensor(grid, dtype=torch.long))
            self.register_buffer(f"mult_{n}", torch.tensor(np.cumprod([1] + pc[::-1])[:-1][::-1].copy(), dtype=torch.long))
        # joint state enumeration for exact inference
        S = int(np.prod([cards[n] for n in self.nodes]))
        if S <= 50_000:
            st = np.stack([g.reshape(-1) for g in np.meshgrid(*[np.arange(cards[n]) for n in self.nodes], indexing="ij")], 1)
            self.register_buffer("states", torch.tensor(st, dtype=torch.long))
        else:
            self.states = None

    # ---------------- mechanisms ----------------
    def _W(self, j, i):
        return torch.einsum("b,bkd->kd", self.alpha[self.eidx[(j, i)]], self.bases)

    def _gate(self, n, hx):
        if not self.use_gate:
            return torch.ones(hx.shape[0], self.node_bias[n].shape[0], device=hx.device)
        return 2 * torch.sigmoid(self.gates[n](hx))

    def log_factors(self, x) -> Dict[str, torch.Tensor]:
        """Per-sample log CPTs: roots [B, K]; non-roots [B, G, K] with G = number of parent configurations."""
        hx = self.backbone(x)
        out = {n: F.log_softmax(self.root_heads[n](hx), -1) for n in self.roots}
        for n in self.nonroots:
            grid = getattr(self, f"grid_{n}")
            pre = self.node_bias[n].unsqueeze(0)
            for a, j in enumerate(self.parents[n]):
                pre = pre + self._W(j, n)[grid[:, a]]
            h = F.leaky_relu(pre)                                   # [G, d]
            g = self._gate(n, hx)                                   # [B, d]
            out[n] = F.log_softmax(self.readouts[n](g[:, None, :] * h[None]), -1)   # [B, G, K]
        return out

    def _cfg_index(self, n, vals):  # vals [.., N] integer states -> flat parent-configuration index
        cols = torch.stack([vals[..., self.idx[p]] for p in self.parents[n]], -1)
        return (cols * getattr(self, f"mult_{n}")).sum(-1)

    def local_nll(self, lf, c):
        """Teacher forcing: -log f_i(c_i | true parents; x), summed over nodes."""
        B = c.shape[0]; ar = torch.arange(B, device=c.device)
        loss = 0.0
        for n in self.nodes:
            ci = c[:, self.idx[n]]
            if n in self.roots:
                loss = loss + F.nll_loss(lf[n], ci)
            else:
                loss = loss + F.nll_loss(lf[n][ar, self._cfg_index(n, c)], ci)
        return loss

    # ---------------- inference ----------------
    def beliefs(self, x, obs_mask=None, do_mask=None, values=None, lf=None) -> Dict[str, torch.Tensor]:
        B, N = x.shape[0], len(self.nodes)
        dev = x.device
        obs_mask = torch.zeros(B, N, dtype=torch.bool, device=dev) if obs_mask is None else obs_mask
        do_mask = torch.zeros(B, N, dtype=torch.bool, device=dev) if do_mask is None else do_mask
        values = torch.zeros(B, N, dtype=torch.long, device=dev) if values is None else values
        obs_mask = obs_mask & ~do_mask
        if self.inference == "forward":
            return self._forward(x, obs_mask | do_mask, values)
        lf = self.log_factors(x) if lf is None else lf
        if self.inference == "exact":
            return self._exact(lf, obs_mask, do_mask, values)
        return self._bp(lf, obs_mask, do_mask, values)

    def _exact(self, lf, obs_mask, do_mask, values):
        st = self.states                                            # [S, N]
        B = values.shape[0]
        lj = 0.0
        for n in self.nodes:
            k = self.idx[n]
            if n in self.roots:
                contrib = lf[n][:, st[:, k]]                        # [B, S]
            else:
                contrib = lf[n][:, self._cfg_index(n, st), st[:, k]]
            clamp = torch.where(st[None, :, k] == values[:, k:k + 1], 0.0, NEG)   # [B, S]
            contrib = torch.where(do_mask[:, k:k + 1], clamp, contrib)          # do: delete factor, clamp
            contrib = contrib + torch.where(obs_mask[:, k:k + 1], clamp, torch.zeros_like(clamp))  # obs: keep + clamp
            lj = lj + contrib
        post = torch.softmax(lj, -1)
        return {n: torch.stack([post[:, st[:, self.idx[n]] == v].sum(-1) for v in range(self.cards[n])], -1)
                for n in self.nodes}

    def _forward(self, x, edit_mask, values):
        hx = self.backbone(x)
        p = {}
        for n in self.nodes:            # nodes are in topological order
            k = self.idx[n]
            if n in self.roots:
                pr = torch.softmax(self.root_heads[n](hx), -1)
            else:
                pre = self.node_bias[n].unsqueeze(0)
                for j in self.parents[n]:
                    pre = pre + p[j] @ self._W(j, n)[: self.cards[j]]
                pr = torch.softmax(self.readouts[n](self._gate(n, hx) * F.leaky_relu(pre)), -1)
            oh = F.one_hot(values[:, k].clamp(0, self.cards[n] - 1), self.cards[n]).float()
            p[n] = torch.where(edit_mask[:, k:k + 1], oh, pr)
        return p

    def _bp(self, lf, obs_mask, do_mask, values):
        """Damped sum-product BP, per-sample factors, Pearl surgery as in docs_gemini/inference_bp.py."""
        B = values.shape[0]; dev = values.device
        scopes = {n: list(self.parents[n]) + [n] for n in self.nodes}
        psi = {n: (lf[n] if n in self.roots else lf[n].reshape(B, *[self.cards[v] for v in scopes[n]]))
               for n in self.nodes}
        unary = {}
        for v in self.nodes:
            k = self.idx[v]
            hard = torch.full((B, self.cards[v]), -30.0, device=dev).scatter_(1, values[:, k:k + 1], 0.0)
            unary[v] = torch.where((obs_mask | do_mask)[:, k:k + 1], hard, torch.zeros_like(hard))
        v2f = {(v, f): unary[v] for f in self.nodes for v in scopes[f]}
        f2v = {(f, v): torch.zeros(B, self.cards[v], device=dev) for f in self.nodes for v in scopes[f]}
        var_f = {v: [f for f in self.nodes if v in scopes[f]] for v in self.nodes}
        gam = self.bp_damping
        for _ in range(self.bp_iters):
            new = {}
            for f in self.nodes:
                sc = scopes[f]; nd = len(sc)
                active = (~do_mask[:, self.idx[f]]).float().unsqueeze(-1)
                joint = psi[f]
                for ax, v in enumerate(sc):
                    shp = [B] + [1] * nd; shp[ax + 1] = self.cards[v]
                    joint = joint + v2f[(v, f)].reshape(shp)
                for ax, v in enumerate(sc):
                    shp = [B] + [1] * nd; shp[ax + 1] = self.cards[v]
                    wo = joint - v2f[(v, f)].reshape(shp)
                    red = [a + 1 for a in range(nd) if a != ax]
                    raw = torch.logsumexp(wo, dim=red) if red else wo
                    raw = (raw - torch.logsumexp(raw, -1, keepdim=True)) * active
                    m = (1 - gam) * f2v[(f, v)] + gam * raw
                    new[(f, v)] = m - torch.logsumexp(m, -1, keepdim=True)
            f2v = new
            nv = {}
            for v in self.nodes:
                tot = unary[v] + sum(f2v[(f, v)] for f in var_f[v])
                for f in var_f[v]:
                    m = tot - f2v[(f, v)]
                    nv[(v, f)] = m - torch.logsumexp(m, -1, keepdim=True)
            v2f = nv
        return {v: torch.softmax(unary[v] + sum(f2v[(f, v)] for f in var_f[v]), -1) for v in self.nodes}


def train_relfg(model: RelFG, x_tr, c_tr, x_va, c_va, *, epochs=200, lr=3e-3, wd=1e-4, bs=256, patience=25,
                lam_belief=1.0, p_obs=0.2, p_do=0.1, p_edit_forward=0.25, seed=0):
    """Loss = local NLL with true parents (teacher forcing) + lam * NLL of the inferred beliefs under random
    obs/do masks (target weighted 2x). 'forward' mode: random clamps with prob 0.25, as in C2BM training."""
    torch.manual_seed(seed); np.random.seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    xt, ct = torch.as_tensor(x_tr, dtype=torch.float32), torch.as_tensor(c_tr, dtype=torch.long)
    xv, cv = torch.as_tensor(x_va, dtype=torch.float32), torch.as_tensor(c_va, dtype=torch.long)
    N = len(xt); ti = model.idx[model.target]
    g = torch.Generator().manual_seed(seed)

    def loss_fn(xb, cb, train):
        lf = model.log_factors(xb) if model.inference != "forward" else None
        loss = model.local_nll(lf if lf is not None else model.log_factors(xb), cb)
        if lam_belief > 0:
            B, Nn = cb.shape
            if train:
                if model.inference == "forward":
                    om = torch.rand(B, Nn, generator=g) < p_edit_forward; dm = torch.zeros_like(om)
                else:
                    om = torch.rand(B, Nn, generator=g) < p_obs; dm = torch.rand(B, Nn, generator=g) < p_do
                om[:, ti] = False; dm[:, ti] = False
            else:
                om = torch.zeros(B, Nn, dtype=torch.bool); dm = torch.zeros_like(om)
            bel = model.beliefs(xb, om, dm, cb, lf=lf)
            free = ~(om | dm)
            bl = 0.0
            for n in model.nodes:
                k = model.idx[n]; m = free[:, k]
                if m.any():
                    w = 2.0 if n == model.target else 1.0
                    bl = bl + w * F.nll_loss(torch.log(bel[n][m].clamp_min(1e-7)), cb[m, k])
            loss = loss + lam_belief * bl
        return loss

    best, best_state, bad = float("inf"), None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N, generator=g)
        for s in range(0, N, bs):
            ib = perm[s:s + bs]
            opt.zero_grad(); l = loss_fn(xt[ib], ct[ib], True); l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss_fn(xv, cv, False))
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state); model.eval()
    model.best_epoch = ep - bad
    return model
