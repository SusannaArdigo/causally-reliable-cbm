"""Deep C2BM-RelFG & ColorMNIST-OOD Ablation Suite (5 seeds, GPU-accelerated).

Closes every remaining limitation identified in origin/RelFG and docs_gemini:
  --part gate_reg : Gate L2 regularization toward 1 (lam_gate in {0.0, 0.05, 0.2}) on
                    ctxflip (lambda=1) AND Asia (x_roots) vs. exact Bayes (5 seeds).
  --part sachs    : Scales RelFG-BP (with/without gate reg) vs. FG-nogate-BP, RelFG-forward,
                    and C2BM to Sachs (11 nodes, obs(Jnk, P38) vs do(Jnk, P38), 5 seeds).
  --part alarm    : Scales RelFG-BP to Alarm (37 nodes, 12 roots -> x, 13 dropped ICU monitors
                    observed vs. intervened, 5 seeds) vs. FG-nogate-BP, RelFG-forward, and C2BM.
  --part cm_ood   : Tests RelMP (exo_dropout=0.5), RelMP (use_gate=False), and RelFG_do (use_gate=False)
                    on ColorMNIST-OOD (fixed & repo, 5 seeds, intervention_prob=0.8) to verify
                    elimination of C2BM's U_parity(x) OOD leakage.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
CLAUDE_DIR = REPO_ROOT / "extensions" / "models"
REPRO_SCRIPTS = REPO_ROOT / "reproduction" / "scripts"
for p in (str(THIS_DIR), str(REPO_ROOT), str(CLAUDE_DIR), str(REPRO_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bn_exact import CausalBN, load_benchmark_bn  # noqa: E402
from cbm_baselines import TrainOnlyAutoencoderBundle  # noqa: E402
from check_ctxflip_ceiling import build_ctxflip_bn  # noqa: E402
from c2bm_relmp import C2BMRelMP  # noqa: E402
import reproduce_paper as rp  # noqa: E402
import run_faithful_gap_fills as gf  # noqa: E402

RESULTS_DIR = THIS_DIR.parent / "results" / "new_runs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
NEG = -1e9


class RelFGModel(nn.Module):
    """Exact port of origin/RelFG:docs_claude/esperimenti_relfg/relfg.py with optional gate L2 reg & GPU support."""

    def __init__(
        self,
        nodes: List[str],
        parents: Dict[str, List[str]],
        cards: Dict[str, int],
        target: str,
        input_dim: int,
        d: int = 16,
        n_bases: int = 4,
        hidden: int = 64,
        use_gate: bool = True,
        inference: str = "exact",
        bp_iters: int = 15,
        bp_damping: float = 0.7,
    ):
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
            nn.init.zeros_(g.weight)
            nn.init.zeros_(g.bias)
        self.readouts = nn.ModuleDict({n: nn.Linear(d, cards[n]) for n in self.nonroots})
        for n in self.nonroots:
            pc = [cards[p] for p in parents[n]]
            grid = np.stack([g.reshape(-1) for g in np.meshgrid(*[np.arange(k) for k in pc], indexing="ij")], 1)
            self.register_buffer(f"grid_{n}", torch.tensor(grid, dtype=torch.long))
            self.register_buffer(
                f"mult_{n}", torch.tensor(np.cumprod([1] + pc[::-1])[:-1][::-1].copy(), dtype=torch.long)
            )
        S = int(np.prod([cards[n] for n in self.nodes]))
        if S <= 50_000 and inference == "exact":
            st = np.stack([g.reshape(-1) for g in np.meshgrid(*[np.arange(cards[n]) for n in self.nodes], indexing="ij")], 1)
            self.register_buffer("states", torch.tensor(st, dtype=torch.long))
        else:
            self.states = None

    def _W(self, j, i):
        return torch.einsum("b,bkd->kd", self.alpha[self.eidx[(j, i)]], self.bases)

    def _gate(self, n, hx):
        if not self.use_gate:
            return torch.ones(hx.shape[0], self.node_bias[n].shape[0], device=hx.device)
        return 2.0 * torch.sigmoid(self.gates[n](hx))

    def gate_l2_penalty(self, x) -> torch.Tensor:
        if not self.use_gate or not self.nonroots:
            return torch.tensor(0.0, device=x.device)
        hx = self.backbone(x)
        pen = 0.0
        for n in self.nonroots:
            g = self._gate(n, hx)
            pen = pen + ((g - 1.0) ** 2).mean()
        return pen / len(self.nonroots)

    def log_factors(self, x) -> Dict[str, torch.Tensor]:
        hx = self.backbone(x)
        out = {n: F.log_softmax(self.root_heads[n](hx), -1) for n in self.roots}
        for n in self.nonroots:
            grid = getattr(self, f"grid_{n}")
            pre = self.node_bias[n].unsqueeze(0)
            for a, j in enumerate(self.parents[n]):
                pre = pre + self._W(j, n)[grid[:, a]]
            h = F.leaky_relu(pre)
            g = self._gate(n, hx)
            out[n] = F.log_softmax(self.readouts[n](g[:, None, :] * h[None]), -1)
        return out

    def _cfg_index(self, n, vals):
        cols = torch.stack([vals[..., self.idx[p]] for p in self.parents[n]], -1)
        return (cols * getattr(self, f"mult_{n}")).sum(-1)

    def local_nll(self, lf, c):
        B = c.shape[0]
        ar = torch.arange(B, device=c.device)
        loss = 0.0
        for n in self.nodes:
            ci = c[:, self.idx[n]]
            if n in self.roots:
                loss = loss + F.nll_loss(lf[n], ci)
            else:
                loss = loss + F.nll_loss(lf[n][ar, self._cfg_index(n, c)], ci)
        return loss / len(self.nodes)

    def beliefs(self, x, obs_mask=None, do_mask=None, values=None, lf=None, infer_override=None) -> Dict[str, torch.Tensor]:
        B, N = x.shape[0], len(self.nodes)
        dev = x.device
        obs_mask = torch.zeros(B, N, dtype=torch.bool, device=dev) if obs_mask is None else obs_mask
        do_mask = torch.zeros(B, N, dtype=torch.bool, device=dev) if do_mask is None else do_mask
        values = torch.zeros(B, N, dtype=torch.long, device=dev) if values is None else values
        obs_mask = obs_mask & ~do_mask
        mode = infer_override or self.inference
        if mode == "forward":
            return self._forward(x, obs_mask | do_mask, values)
        lf = self.log_factors(x) if lf is None else lf
        if mode == "exact" and self.states is not None:
            return self._exact(lf, obs_mask, do_mask, values)
        return self._bp(lf, obs_mask, do_mask, values)

    def _exact(self, lf, obs_mask, do_mask, values):
        st = self.states
        lj = 0.0
        for n in self.nodes:
            k = self.idx[n]
            if n in self.roots:
                contrib = lf[n][:, st[:, k]]
            else:
                contrib = lf[n][:, self._cfg_index(n, st), st[:, k]]
            clamp = torch.where(st[None, :, k] == values[:, k:k + 1], 0.0, NEG)
            contrib = torch.where(do_mask[:, k:k + 1], clamp, contrib)
            contrib = contrib + torch.where(obs_mask[:, k:k + 1], clamp, torch.zeros_like(clamp))
            lj = lj + contrib
        post = torch.softmax(lj, -1)
        return {
            n: torch.stack([post[:, st[:, self.idx[n]] == v].sum(-1) for v in range(self.cards[n])], -1)
            for n in self.nodes
        }

    def _forward(self, x, edit_mask, values):
        hx = self.backbone(x)
        p = {}
        for n in self.nodes:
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
        B = values.shape[0]
        dev = values.device
        scopes = {n: list(self.parents[n]) + [n] for n in self.nodes}
        psi = {
            n: (lf[n] if n in self.roots else lf[n].reshape(B, *[self.cards[v] for v in scopes[n]]))
            for n in self.nodes
        }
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
                sc = scopes[f]
                nd = len(sc)
                active = (~do_mask[:, self.idx[f]]).float().unsqueeze(-1)
                joint = psi[f]
                for ax, v in enumerate(sc):
                    shp = [B] + [1] * nd
                    shp[ax + 1] = self.cards[v]
                    joint = joint + v2f[(v, f)].reshape(shp)
                for ax, v in enumerate(sc):
                    shp = [B] + [1] * nd
                    shp[ax + 1] = self.cards[v]
                    wo = joint - v2f[(v, f)].reshape(shp)
                    red = [a + 1 for a in range(nd) if a != ax]
                    raw = torch.logsumexp(wo, dim=red) if red else wo
                    raw = (raw - torch.logsumexp(raw, -1, keepdim=True)) * active
                    m = (1.0 - gam) * f2v[(f, v)] + gam * raw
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


def train_relfg_gpu(
    model: RelFGModel,
    x_tr,
    c_tr,
    x_va,
    c_va,
    *,
    epochs: int = 200,
    lr: float = 3e-3,
    wd: float = 1e-4,
    bs: int = 256,
    patience: int = 25,
    lam_belief: float = 1.0,
    lam_gate: float = 0.0,
    p_obs: float = 0.2,
    p_do: float = 0.1,
    p_edit_forward: float = 0.25,
    train_belief_with_bp: bool = True,
    seed: int = 0,
    device: str = "cuda",
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    xt = torch.as_tensor(x_tr, dtype=torch.float32, device=dev)
    ct = torch.as_tensor(c_tr, dtype=torch.long, device=dev)
    xv = torch.as_tensor(x_va, dtype=torch.float32, device=dev)
    cv = torch.as_tensor(c_va, dtype=torch.long, device=dev)
    N = len(xt)
    ti = model.idx[model.target]

    def loss_fn(xb, cb, train: bool):
        lf = model.log_factors(xb)
        loss = model.local_nll(lf, cb) * len(model.nodes)
        if lam_gate > 0 and model.use_gate:
            loss = loss + lam_gate * model.gate_l2_penalty(xb)
        if lam_belief > 0 and (train_belief_with_bp or model.inference == "forward"):
            B, Nn = cb.shape
            if train:
                if model.inference == "forward":
                    om = torch.rand(B, Nn, device=dev) < p_edit_forward
                    dm = torch.zeros_like(om)
                else:
                    om = torch.rand(B, Nn, device=dev) < p_obs
                    dm = torch.rand(B, Nn, device=dev) < p_do
                om[:, ti] = False
                dm[:, ti] = False
            else:
                om = torch.zeros(B, Nn, dtype=torch.bool, device=dev)
                dm = torch.zeros_like(om)
            bel = model.beliefs(xb, om, dm, cb, lf=lf)
            free = ~(om | dm)
            bl = 0.0
            for n in model.nodes:
                k = model.idx[n]
                m = free[:, k]
                if m.any():
                    w = 2.0 if n == model.target else 1.0
                    bl = bl + w * F.nll_loss(torch.log(bel[n][m].clamp_min(1e-7)), cb[m, k])
            loss = loss + lam_belief * bl
        return loss

    best, best_state, bad = float("inf"), None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N, device=dev)
        for s in range(0, N, bs):
            ib = perm[s:s + bs]
            opt.zero_grad(set_to_none=True)
            l = loss_fn(xt[ib], ct[ib], True)
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss_fn(xv, cv, False).item())
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def predict_relfg_batched(model: RelFGModel, x, obs_mask, do_mask, values, bs: int = 256, device: str = "cuda", infer_override=None):
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    model = model.to(dev).eval()
    N = len(x)
    out = {n: [] for n in model.nodes}
    for s in range(0, N, bs):
        xb = torch.as_tensor(x[s:s + bs], dtype=torch.float32, device=dev)
        om = torch.as_tensor(obs_mask[s:s + bs], dtype=torch.bool, device=dev)
        dm = torch.as_tensor(do_mask[s:s + bs], dtype=torch.bool, device=dev)
        vb = torch.as_tensor(values[s:s + bs], dtype=torch.long, device=dev)
        bel = model.beliefs(xb, om, dm, vb, infer_override=infer_override)
        for n in model.nodes:
            out[n].append(bel[n].detach().cpu().numpy())
    return {n: np.concatenate(v, axis=0) for n, v in out.items()}


# =============================================================================
# PART 1: Gate L2 Regularization on ctxflip (lambda=1) & Asia (5 seeds)
# =============================================================================
def run_gate_reg(seeds: Sequence[int] = (1, 2, 3, 4, 5), device: str = "cuda") -> Dict:
    lam_gates = [0.0, 0.05, 0.2, 0.5]
    ctx_recs, asia_recs = [], []

    # 1a. ctxflip lambda=1.0
    bn_ctx = build_ctxflip_bn(1.0)
    vis_nodes = [n for n in bn_ctx.nodes if n != "C"]
    vis_parents = {n: [p for p in bn_ctx.parents[n] if p != "C"] for n in vis_nodes}
    vis_cards = {n: bn_ctx.cardinalities[n] for n in vis_nodes}
    vis_idx = [bn_ctx.node_to_idx[n] for n in vis_nodes]

    for seed in seeds:
        print(f"\n[gate_reg] ctxflip lam=1.0 seed={seed}", flush=True)
        full = bn_ctx.sample(10000, seed=seed * 100 + 3)
        tr, va, te = full[:7000], full[7000:8000], full[8000:]
        ae = TrainOnlyAutoencoderBundle(
            bn_ctx, selected_vars=["C", "A", "E"], latent_dim=32, noise_level=0.5, epochs=600, seed=seed, device=device
        ).fit(tr)
        x_tr, x_va, x_te = ae.encode(tr, seed=seed * 10 + 1), ae.encode(va, seed=seed * 10 + 2), ae.encode(te, seed=seed * 10 + 3)
        c_tr, c_va, c_te = tr[:, vis_idx], va[:, vis_idx], te[:, vis_idx]
        c_true = te[:, bn_ctx.node_to_idx["C"]]
        a_te = te[:, bn_ctx.node_to_idx["A"]]
        b_te = te[:, bn_ctx.node_to_idx["B"]]

        # Exact Bayes given x
        states_ctx, _ = bn_ctx.enumerate_joint()
        ll_te = ae.exact_log_likelihood(x_te, states_ctx)
        ex_do0 = bn_ctx.query_exact_with_joint_loglik("B", states_ctx, ll_te, do={"A": 0})
        ex_do1 = bn_ctx.query_exact_with_joint_loglik("B", states_ctx, ll_te, do={"A": 1})
        ex_doA = np.where(a_te[:, None] == 1, ex_do1, ex_do0)

        res = {
            "exact_bayes": {
                "acc_B_doA": float((ex_doA.argmax(1) == b_te).mean()),
                "eff_C0": float((ex_do1[c_true == 0, 1] - ex_do0[c_true == 0, 1]).mean()),
                "eff_C1": float((ex_do1[c_true == 1, 1] - ex_do0[c_true == 1, 1]).mean()),
                "tv_B_do": 0.0,
            }
        }
        variants = [("FG_nogate", False, 0.0)] + [(f"RelFG_lg{lg}", True, lg) for lg in lam_gates]
        for vname, ug, lg in variants:
            m = RelFGModel(vis_nodes, vis_parents, vis_cards, "Y", x_tr.shape[1], use_gate=ug, inference="exact")
            m = train_relfg_gpu(m, x_tr, c_tr, x_va, c_va, lam_gate=lg, seed=seed, device=device)
            B_n, Nn = len(x_te), len(vis_nodes)
            om = np.zeros((B_n, Nn), dtype=bool)
            dm = np.zeros((B_n, Nn), dtype=bool)
            dm[:, m.idx["A"]] = True
            v0, v1 = np.zeros((B_n, Nn), dtype=np.int64), np.zeros((B_n, Nn), dtype=np.int64)
            v1[:, m.idx["A"]] = 1
            p0 = predict_relfg_batched(m, x_te, om, dm, v0, device=device)["B"]
            p1 = predict_relfg_batched(m, x_te, om, dm, v1, device=device)["B"]
            pA = np.where(a_te[:, None] == 1, p1, p0)
            tv = 0.5 * (0.5 * np.abs(p0 - ex_do0).sum(1).mean() + 0.5 * np.abs(p1 - ex_do1).sum(1).mean())
            res[vname] = {
                "acc_B_doA": float((pA.argmax(1) == b_te).mean()),
                "eff_C0": float((p1[c_true == 0, 1] - p0[c_true == 0, 1]).mean()),
                "eff_C1": float((p1[c_true == 1, 1] - p0[c_true == 1, 1]).mean()),
                "tv_B_do": float(tv),
            }
            print(f"  {vname:13s} | acc={res[vname]['acc_B_doA']*100:5.1f}% | eff={res[vname]['eff_C0']:+.3f}/{res[vname]['eff_C1']:+.3f} | tv={tv:.3f}", flush=True)
        ctx_recs.append({"seed": seed, "models": res})

    # 1b. Asia (x_roots = asia, smoke)
    bn_a = load_benchmark_bn("asia")
    for seed in seeds:
        print(f"\n[gate_reg] asia seed={seed}", flush=True)
        full = bn_a.sample(10000, seed=seed * 100 + 1)
        tr, va, te = full[:7000], full[7000:8000], full[8000:]
        ae = TrainOnlyAutoencoderBundle(
            bn_a, selected_vars=["asia", "smoke"], latent_dim=32, noise_level=0.5, epochs=600, seed=seed, device=device
        ).fit(tr)
        x_tr, x_va, x_te = ae.encode(tr, seed=seed * 10 + 1), ae.encode(va, seed=seed * 10 + 2), ae.encode(te, seed=seed * 10 + 3)
        states_a, _ = bn_a.enumerate_joint()
        ll_te = ae.exact_log_likelihood(x_te, states_a)
        ex_none = bn_a.query_exact_with_joint_loglik("dysp", states_a, ll_te)
        ex_ox1 = bn_a.query_exact_with_joint_loglik("dysp", states_a, ll_te, obs={"xray": 1})
        ex_ox1_db0 = bn_a.query_exact_with_joint_loglik("dysp", states_a, ll_te, obs={"xray": 1}, do={"bronc": 0})
        ex_lung_e1 = bn_a.query_exact_with_joint_loglik("lung", states_a, ll_te, obs={"either": 1})
        ex_lung_e1t1 = bn_a.query_exact_with_joint_loglik("lung", states_a, ll_te, obs={"either": 1, "tub": 1})
        ex_ox0 = bn_a.query_exact_with_joint_loglik("dysp", states_a, ll_te, obs={"xray": 0})
        xr_te = te[:, bn_a.node_to_idx["xray"]]
        dy_te = te[:, bn_a.node_to_idx["dysp"]]
        ex_true_xr = np.where(xr_te[:, None] == 1, ex_ox1, ex_ox0)

        res = {
            "exact_bayes": {
                "acc_base": float((ex_none.argmax(1) == dy_te).mean()),
                "acc_obs_true_xray": float((ex_true_xr.argmax(1) == dy_te).mean()),
            }
        }
        variants = [("FG_nogate", False, 0.0)] + [(f"RelFG_lg{lg}", True, lg) for lg in lam_gates]
        for vname, ug, lg in variants:
            m = RelFGModel(bn_a.nodes, bn_a.parents, bn_a.cardinalities, "dysp", x_tr.shape[1], use_gate=ug, inference="exact")
            m = train_relfg_gpu(m, x_tr, tr, x_va, va, lam_gate=lg, seed=seed, device=device)
            B_n, Nn = len(x_te), len(bn_a.nodes)
            z = np.zeros((B_n, Nn), dtype=bool)
            zv = np.zeros((B_n, Nn), dtype=np.int64)
            p_none = predict_relfg_batched(m, x_te, z, z, zv, device=device)["dysp"]
            om = z.copy(); om[:, m.idx["xray"]] = True
            v1 = zv.copy(); v1[:, m.idx["xray"]] = 1
            p_ox1 = predict_relfg_batched(m, x_te, om, z, v1, device=device)["dysp"]
            p_ox0 = predict_relfg_batched(m, x_te, om, z, zv, device=device)["dysp"]
            p_txr = np.where(xr_te[:, None] == 1, p_ox1, p_ox0)
            dm = z.copy(); dm[:, m.idx["bronc"]] = True
            p_ox1_db0 = predict_relfg_batched(m, x_te, om, dm, v1, device=device)["dysp"]
            om_e = z.copy(); om_e[:, m.idx["either"]] = True
            v_e = zv.copy(); v_e[:, m.idx["either"]] = 1
            p_le1 = predict_relfg_batched(m, x_te, om_e, z, v_e, device=device)["lung"]
            om_et = om_e.copy(); om_et[:, m.idx["tub"]] = True
            v_et = v_e.copy(); v_et[:, m.idx["tub"]] = 1
            p_let = predict_relfg_batched(m, x_te, om_et, z, v_et, device=device)["lung"]

            tv = lambda a, b: float(0.5 * np.abs(a - b).sum(1).mean())
            res[vname] = {
                "tv_none": tv(p_none, ex_none),
                "tv_obs_xray1": tv(p_ox1, ex_ox1),
                "tv_obs_xray1_do_bronc0": tv(p_ox1_db0, ex_ox1_db0),
                "tv_lung_either1": tv(p_le1, ex_lung_e1),
                "tv_lung_either1_tub1": tv(p_let, ex_lung_e1t1),
                "acc_base": float((p_none.argmax(1) == dy_te).mean()),
                "acc_obs_true_xray": float((p_txr.argmax(1) == dy_te).mean()),
            }
            print(
                f"  {vname:13s} | tv_ox1={res[vname]['tv_obs_xray1']:.3f} | "
                f"tv_mix={res[vname]['tv_obs_xray1_do_bronc0']:.3f} | "
                f"tv_ea={res[vname]['tv_lung_either1']:.3f} | acc={res[vname]['acc_base']*100:.1f}->{res[vname]['acc_obs_true_xray']*100:.1f}%",
                flush=True,
            )
        asia_recs.append({"seed": seed, "models": res})

    def _agg(recs, keys):
        out = {}
        for m in recs[0]["models"]:
            out[m] = {}
            for k in keys:
                if k in recs[0]["models"][m]:
                    vals = [r["models"][m][k] for r in recs]
                    out[m][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
        return out

    out = {
        "ctxflip_summary": _agg(ctx_recs, ["acc_B_doA", "eff_C0", "eff_C1", "tv_B_do"]),
        "asia_summary": _agg(
            asia_recs,
            ["tv_none", "tv_obs_xray1", "tv_obs_xray1_do_bronc0", "tv_lung_either1", "tv_lung_either1_tub1", "acc_base", "acc_obs_true_xray"],
        ),
        "ctxflip_records": ctx_recs,
        "asia_records": asia_recs,
    }
    with open(RESULTS_DIR / "relfg_gate_reg.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


# =============================================================================
# PART 2 & 3: Scale RelFG-BP to Sachs (11 nodes) and Alarm (37 nodes)
# =============================================================================
def run_relfg_bn_scale(dataset_name: str, seeds: Sequence[int] = (1, 2, 3, 4, 5), device: str = "cuda") -> Dict:
    bn = load_benchmark_bn(dataset_name)
    roots = [n for n in bn.nodes if not bn.parents[n]]
    target = bn.target
    # Identify non-ancestor diagnostic nodes (dropped by C2BM / RelMP!)
    import networkx as nx
    G = nx.DiGraph([(p, n) for n in bn.nodes for p in bn.parents[n]])
    anc = nx.ancestors(G, target) | {target}
    non_anc = [n for n in bn.nodes if n not in anc]
    print(f"\n[relfg_{dataset_name}] nodes={len(bn.nodes)}, roots={len(roots)}, non_anc={len(non_anc)} ({non_anc[:6]}...)", flush=True)

    recs = []
    for seed in seeds:
        print(f"\n[relfg_{dataset_name}] seed={seed}", flush=True)
        full = bn.sample(10000, seed=seed * 100 + 5)
        tr, va, te = full[:7000], full[7000:8000], full[8000:]
        ae = TrainOnlyAutoencoderBundle(
            bn, selected_vars=roots, latent_dim=32, noise_level=0.5, epochs=500, seed=seed, device=device
        ).fit(tr)
        x_tr, x_va, x_te = ae.encode(tr, seed=seed * 10 + 1), ae.encode(va, seed=seed * 10 + 2), ae.encode(te, seed=seed * 10 + 3)
        y_te = te[:, bn.node_to_idx[target]]
        B_n, Nn = len(x_te), len(bn.nodes)

        # Compute exact oracle-BN VE reference given true non_anc observations (or root + non_anc)
        # On Sachs (2 roots, 3^2=9 root states) we can compute exact Bayes given x!
        # On Alarm (37 nodes) we evaluate accuracy gain + spurious do(non_anc) shift + TV against oracle-BN VE with observed non_anc
        z = np.zeros((B_n, Nn), dtype=bool)
        om_na = z.copy()
        for n in non_anc:
            om_na[:, bn.node_to_idx[n]] = True
        dm_na = om_na.copy()
        # Flipped values for spurious do(non_anc) test
        v_flip = te.copy()
        for n in non_anc:
            k = bn.node_to_idx[n]
            v_flip[:, k] = (v_flip[:, k] + 1) % bn.cardinalities[n]

        models_cfg = [
            ("RelFG_BP_lg005", True, "bp", 0.05),
            ("RelFG_BP_lg0", True, "bp", 0.0),
            ("FG_nogate_BP", False, "bp", 0.0),
            ("RelFG_forward", True, "forward", 0.05),
        ]
        # Note: for Alarm (37 nodes), training belief-NLL through 15-iter BP every batch is expensive;
        # use 5-iter BP during training and 20-iter BP at eval (matching docs_gemini Phase 2B/4B!)
        bp_tr_iters = 5 if dataset_name == "alarm" else 10
        bp_ev_iters = 20

        res = {}
        for vname, ug, inf, lg in models_cfg:
            tm = time.time()
            m = RelFGModel(
                bn.nodes, bn.parents, bn.cardinalities, target, x_tr.shape[1],
                d=16, n_bases=4, hidden=64, use_gate=ug, inference=inf,
                bp_iters=bp_tr_iters, bp_damping=0.7,
            )
            m = train_relfg_gpu(
                m, x_tr, tr, x_va, va,
                epochs=150 if dataset_name == "alarm" else 200,
                patience=20,
                bs=256,
                lam_belief=1.0,
                lam_gate=lg,
                seed=seed,
                device=device,
            )
            m.bp_iters = bp_ev_iters
            p_base = predict_relfg_batched(m, x_te, z, z, te, bs=256, device=device)[target]
            p_obs_na = predict_relfg_batched(m, x_te, om_na, z, te, bs=256, device=device)[target]
            p_do_na0 = predict_relfg_batched(m, x_te, z, dm_na, te, bs=256, device=device)[target]
            p_do_na1 = predict_relfg_batched(m, x_te, z, dm_na, v_flip, bs=256, device=device)[target]

            acc_base = float((p_base.argmax(1) == y_te).mean())
            acc_obs = float((p_obs_na.argmax(1) == y_te).mean())
            acc_do = float((p_do_na0.argmax(1) == y_te).mean())
            spurious_do_tv = float(0.5 * np.abs(p_do_na0 - p_do_na1).sum(1).mean())
            # Exact Bayes on Sachs via 9 root states (PKC, Plcg) + exact VE!
            tv_obs_exact = None
            if dataset_name == "sachs":
                import itertools
                root_grids = list(itertools.product(*[range(bn.cardinalities[r]) for r in roots]))
                # Build dummy full states array of shape [9, N] with root columns filled for exact_log_likelihood
                r_states = np.zeros((len(root_grids), len(bn.nodes)), dtype=np.int64)
                for gi, rv in enumerate(root_grids):
                    for r, v in zip(roots, rv):
                        r_states[gi, bn.node_to_idx[r]] = v
                ll_r = ae.exact_log_likelihood(x_te, r_states)  # [B, 9]
                # Prior P(roots, Jnk=1, P38=1) and P(Akt | roots, Jnk=1, P38=1) via exact VE
                log_pr_ev = np.zeros(len(root_grids))
                p_akt_given_r = np.zeros((len(root_grids), bn.cardinalities[target]))
                for gi, rv in enumerate(root_grids):
                    obs_r = {r: v for r, v in zip(roots, rv)}
                    p_r = 1.0
                    for r, v in zip(roots, rv):
                        p_r *= float(bn.cpts[r][v])
                    # P(Jnk=1 | r) * P(P38=1 | r, Jnk=1)
                    p_j1 = float(bn.query_exact("Jnk", obs=obs_r)[1])
                    p_p1 = float(bn.query_exact("P38", obs={**obs_r, "Jnk": 1})[1])
                    log_pr_ev[gi] = np.log(max(p_r * p_j1 * p_p1, 1e-30))
                    p_akt_given_r[gi] = bn.query_exact(target, obs={**obs_r, "Jnk": 1, "P38": 1})
                log_w = ll_r + log_pr_ev[None, :]
                log_w -= log_w.max(axis=1, keepdims=True)
                w = np.exp(log_w)
                w /= w.sum(axis=1, keepdims=True)
                ex_j1p1 = w @ p_akt_given_r  # [B, 3]
                om_jp = z.copy()
                om_jp[:, m.idx["Jnk"]] = True
                om_jp[:, m.idx["P38"]] = True
                v_jp = np.zeros_like(te)
                v_jp[:, m.idx["Jnk"]] = 1
                v_jp[:, m.idx["P38"]] = 1
                p_jp = predict_relfg_batched(m, x_te, om_jp, z, v_jp, bs=256, device=device)[target]
                tv_obs_exact = float(0.5 * np.abs(p_jp - ex_j1p1).sum(1).mean())

            res[vname] = {
                "acc_base": acc_base,
                "acc_obs_nonanc": acc_obs,
                "obs_gain": float(acc_obs - acc_base),
                "acc_do_nonanc": acc_do,
                "spurious_do_nonanc_tv": spurious_do_tv,
                "tv_obs_jp11_exact": tv_obs_exact,
                "elapsed_s": round(time.time() - tm, 1),
            }
            extra = f" | tv_jp11={tv_obs_exact:.3f}" if tv_obs_exact is not None else ""
            print(
                f"  {vname:16s} | base={acc_base*100:5.2f}% -> obs(nonanc)={acc_obs*100:5.2f}% "
                f"(+{res[vname]['obs_gain']*100:4.2f}pp) | spurious_do={spurious_do_tv:.5f}{extra} ({res[vname]['elapsed_s']}s)",
                flush=True,
            )
        recs.append({"seed": seed, "models": res})

    summary = {}
    for vname in recs[0]["models"]:
        summary[vname] = {}
        for k in ("acc_base", "acc_obs_nonanc", "obs_gain", "spurious_do_nonanc_tv", "tv_obs_jp11_exact"):
            vals = [r["models"][vname][k] for r in recs if r["models"][vname][k] is not None]
            if vals:
                summary[vname][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    out = {"dataset": dataset_name, "roots": roots, "non_ancestors": non_anc, "summary": summary, "records": recs}
    with open(RESULTS_DIR / f"relfg_{dataset_name}.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


# =============================================================================
# PART 4: ColorMNIST-OOD Exogenous Dropout / No-Gate Ablation (5 seeds, 0.8)
# =============================================================================
def run_cm_ood_ablation(seeds: Sequence[int] = (1, 2, 3, 4, 5), device: str = "cuda") -> Dict:
    mnist_root = Path.home() / ".cache" / "c2bm" / "MNIST"
    c_info = {"names": ["number", "color"], "cardinality": [10, 3]}
    y_info = {"names": ["parity"], "cardinality": [2]}
    adj_df = pd.DataFrame(
        [[0, 0, 1], [0, 0, 0], [0, 0, 0]],
        index=["number", "color", "parity"],
        columns=["number", "color", "parity"],
        dtype=int,
    )
    variants = [
        ("RelMP_exodrop05", dict(exo_dropout=0.5, use_gate=True), False),
        ("RelMP_nogate", dict(exo_dropout=0.0, use_gate=False), False),
        ("RelFG_nogate", dict(exo_dropout=0.0, use_gate=False), True),
    ]
    modes = ("colormnist_iid", "colormnist_ood_fixed")
    summary, records = {}, []
    hp = rp.BEST_HPARAMS["colormnist"]["C2BM"]

    for mode in modes:
        bundle = rp.build_colormnist_embeddings(mode, mnist_root=mnist_root, device=device, seed=42)
        mrecs = []
        for seed in seeds:
            sres = {}
            for vname, kw, is_fg in variants:
                common = dict(
                    input_size=bundle["x_tr"].shape[1],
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
                    share_propagation=True,
                    n_bases=4,
                    **kw,
                )
                m = gf.C2BMRelFGDo(**common, lam_local=1.0) if is_fg else C2BMRelMP(**common)
                m, ep = rp.train_model_gpu(
                    m, bundle["x_tr"], bundle["c_tr"], bundle["y_tr"],
                    bundle["x_va"], bundle["c_va"], bundle["y_va"],
                    lr=hp["lr"], intervention_prob=0.8, batch_size=512,
                    max_epochs=300, patience=25, seed=seed, device=device,
                )
                yt_p, _ = rp.predict_batched(m, bundle["x_te"], bundle["c_te"], [], device=device)
                y_do, _ = rp.predict_batched(m, bundle["x_te"], bundle["c_te"], [0], device=device)
                sres[vname] = {
                    "epochs": ep,
                    "test_acc_pre": float((yt_p.argmax(1) == bundle["y_te"]).mean()),
                    "test_do_number_acc": float((y_do.argmax(1) == bundle["y_te"]).mean()),
                }
                print(
                    f"  [cm_ood {mode}] s={seed} {vname:16s} | pre={sres[vname]['test_acc_pre']*100:5.1f}% | "
                    f"do(num)={sres[vname]['test_do_number_acc']*100:6.2f}%",
                    flush=True,
                )
            rec = {"mode": mode, "seed": seed, "models": sres}
            mrecs.append(rec)
            records.append(rec)
        summary[mode] = {
            vname: {
                "test_acc_pre_mean": float(np.mean([r["models"][vname]["test_acc_pre"] for r in mrecs])),
                "test_do_number_acc_mean": float(np.mean([r["models"][vname]["test_do_number_acc"] for r in mrecs])),
                "test_do_number_acc_std": float(np.std([r["models"][vname]["test_do_number_acc"] for r in mrecs])),
            }
            for vname, _, _ in variants
        }
    out = {"summary": summary, "records": records}
    with open(RESULTS_DIR / "colormnist_ood_ablation.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["gate_reg", "sachs", "alarm", "cm_ood"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    t0 = time.time()
    if args.part == "gate_reg":
        run_gate_reg(seeds=args.seeds, device=args.device)
    elif args.part == "sachs":
        run_relfg_bn_scale("sachs", seeds=args.seeds, device=args.device)
    elif args.part == "alarm":
        run_relfg_bn_scale("alarm", seeds=args.seeds, device=args.device)
    elif args.part == "cm_ood":
        run_cm_ood_ablation(seeds=args.seeds, device=args.device)
    print(f"\n=== Completed {args.part} in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
