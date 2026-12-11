"""C2BM-RelFG inside the repository engine (2026-12-06), for the 2/12 comparison protocol.

Same parameters as C2BMRelMP (R-GCN shared bases, edge coefficients, node bias, gate from U_i, readout,
root concept encoders), but each node's mechanism is used as a locally normalised FACTOR
    f_i(c_i | pa_i; x) = softmax(A_i [g_i(U_i) * LeakyReLU(sum_j W_ji[pa_j] + b_i)] + c_i)
evaluated on every parent configuration, and the output is obtained by inference on the factor graph:

  correction_mode='do'  (default; = the C2BM protocol, corrections are interventions)
      With only do-evidence and no observations, every child-to-parent message of belief propagation is
      uniform, so BP reduces to one top-down sweep:  p_i(c) = sum_pa f_i(c | pa; x) prod_j p_j(pa_j).
      A corrected concept has its factor deleted and is clamped. Difference from RelMP: the sum over parent
      configurations replaces RelMP's plug-in of the expected parent vector inside the nonlinearity.
  correction_mode='obs' (corrections are observations of the true value of the same patient)
      Corrected concepts keep their factor and are clamped as evidence; damped loopy BP (bp_iters
      iterations) on the task subgraph propagates the evidence both down and up (explaining away).

Training: the engine's loss (concept + task NLL, random corrections 25%, computed with the do-sweep) plus
lam_local * the local NLL of every factor with the TRUE parent values (teacher forcing).
Both modes share the same trained weights (training never uses BP), so relfg and relfg_obs with the same
seed are the same network queried in two ways. The repository is not modified.
"""
import numpy as np
import torch
from torch.nn import functional as F

from c2bm_relmp import C2BMRelMP


class C2BMRelFG(C2BMRelMP):
    def __init__(self, *args, correction_mode='do', lam_local=1.0, bp_iters=20, bp_damping=0.7, **kwargs):
        self.correction_mode = correction_mode
        self.lam_local = lam_local
        self.bp_iters, self.bp_damping = bp_iters, bp_damping
        super().__init__(*args, **kwargs)
        card = self.combo_info['cardinality']
        self._grids = {}
        for n in self.node_order:
            ps = self.parents[n]
            if ps:
                pc = [card[p] for p in ps]
                grid = np.stack([g.reshape(-1) for g in np.meshgrid(*[np.arange(k) for k in pc], indexing='ij')], 1)
                mult = np.cumprod([1] + pc[::-1])[:-1][::-1].copy()
                self.register_buffer(f'grid_{n}', torch.tensor(grid, dtype=torch.long), persistent=False)
                self.register_buffer(f'mult_{n}', torch.tensor(mult, dtype=torch.long), persistent=False)
        self._aux = None

    # ---- factors ----
    def _log_factors(self, encoded):
        names = self.combo_info['names']
        lf = {}
        for n in self.node_order:
            name = names[n]; ps = self.parents[n]
            if not ps:
                lf[n] = torch.log(self.concept_encoders[name](encoded, to_return=['probs']).clamp_min(1e-8))
                continue
            grid = getattr(self, f'grid_{n}')
            pre = self.node_bias[str(n)].unsqueeze(0)
            for a, j in enumerate(ps):
                W = torch.einsum('b,bkd->kd', self.alpha[self.edge_index[(j, n)]], self.bases)
                pre = pre + W[grid[:, a]]
            h = F.leaky_relu(pre)                                              # [G, d]
            U = self.concept_encoders[name](encoded, to_return=['values_embs'])
            g = 2 * torch.sigmoid(self.gates[str(n)](U)) if self.use_gate else torch.ones(encoded.shape[0], h.shape[1], device=h.device)
            lf[n] = F.log_softmax(self.readouts[str(n)](g[:, None, :] * h[None]), -1)   # [B, G, K]
        return lf

    def _local_nll(self, lf, c):
        B = c.shape[0]; ar = torch.arange(B, device=c.device)
        loss, cnt = 0.0, 0
        for n in self.node_order:
            if n >= len(self.c_names):
                continue          # task node: its NLL is already in the engine's task loss
            cn = c[:, n]
            if torch.isnan(cn).any():
                continue          # virtual roots
            if not self.parents[n]:
                loss = loss + F.nll_loss(lf[n], cn.long())
            else:
                cols = torch.stack([c[:, p].long() for p in self.parents[n]], -1)
                idx = (cols * getattr(self, f'mult_{n}')).sum(-1)
                loss = loss + F.nll_loss(lf[n][ar, idx], cn.long())
            cnt += 1
        t = self.combo_info['names'].index(self.y_names[0])
        return loss / max(cnt, 1)

    # ---- inference ----
    def _sweep(self, lf, c, interv):
        card = self.combo_info['cardinality']
        p = {}
        for n in self.node_order:
            ps = self.parents[n]
            if not ps:
                pr = lf[n].exp()
            else:
                grid = getattr(self, f'grid_{n}')
                P = None
                for a, j in enumerate(ps):
                    q = p[j][:, grid[:, a]]                          # [B, G]
                    P = q if P is None else P * q
                pr = torch.einsum('bg,bgk->bk', P, lf[n].exp())
            if interv is not None and n < len(self.c_names):
                m = interv[:, n].bool()
                if m.any():
                    oh = F.one_hot(torch.nan_to_num(c[:, n], nan=0).long().clamp(0, card[n] - 1), card[n]).float()
                    pr = torch.where(m[:, None], oh, pr)
            p[n] = pr
        return p

    def _bp_obs(self, lf, c, interv):
        card = self.combo_info['cardinality']
        nodes = self.node_order; B = next(iter(lf.values())).shape[0]; dev = next(iter(lf.values())).device
        scopes = {n: list(self.parents[n]) + [n] for n in nodes}
        psi = {n: (lf[n] if not self.parents[n] else lf[n].reshape(B, *[card[v] for v in scopes[n]])) for n in nodes}
        unary = {}
        for v in nodes:
            u = torch.zeros(B, card[v], device=dev)
            if interv is not None and v < len(self.c_names):
                m = interv[:, v].bool()
                if m.any():
                    val = torch.nan_to_num(c[:, v], nan=0).long().clamp(0, card[v] - 1)
                    hard = torch.full((B, card[v]), -30.0, device=dev).scatter_(1, val[:, None], 0.0)
                    u = torch.where(m[:, None], hard, u)
            unary[v] = u
        v2f = {(v, f): unary[v] for f in nodes for v in scopes[f]}
        f2v = {(f, v): torch.zeros(B, card[v], device=dev) for f in nodes for v in scopes[f]}
        var_f = {v: [f for f in nodes if v in scopes[f]] for v in nodes}
        gam = self.bp_damping
        for _ in range(self.bp_iters):
            new = {}
            for f in nodes:
                sc = scopes[f]; nd = len(sc)
                joint = psi[f]
                for ax, v in enumerate(sc):
                    shp = [B] + [1] * nd; shp[ax + 1] = card[v]
                    joint = joint + v2f[(v, f)].reshape(shp)
                for ax, v in enumerate(sc):
                    shp = [B] + [1] * nd; shp[ax + 1] = card[v]
                    wo = joint - v2f[(v, f)].reshape(shp)
                    red = [a + 1 for a in range(nd) if a != ax]
                    raw = torch.logsumexp(wo, dim=red) if red else wo
                    raw = raw - torch.logsumexp(raw, -1, keepdim=True)
                    m = (1 - gam) * f2v[(f, v)] + gam * raw
                    new[(f, v)] = m - torch.logsumexp(m, -1, keepdim=True)
            f2v = new
            nv = {}
            for v in nodes:
                tot = unary[v] + sum(f2v[(f, v)] for f in var_f[v])
                for f in var_f[v]:
                    m = tot - f2v[(f, v)]
                    nv[(v, f)] = m - torch.logsumexp(m, -1, keepdim=True)
            v2f = nv
        return {v: torch.softmax(unary[v] + sum(f2v[(f, v)] for f in var_f[v]), -1) for v in nodes}

    def forward(self, x, c=None, intervention_index=None):
        encoded = self.encoder(x)
        lf = self._log_factors(encoded)
        self._aux = self._local_nll(lf, c) if (self.training and c is not None and self.lam_local > 0) else None
        has_iv = intervention_index is not None and bool((intervention_index != 0).any())
        if self.correction_mode == 'obs' and has_iv:
            p = self._bp_obs(lf, c, intervention_index)
        else:
            p = self._sweep(lf, c, intervention_index if has_iv else None)
        names = self.combo_info['names']; card = self.combo_info['cardinality']
        task = names.index(self.y_names[0])
        concepts = {names[n]: v for n, v in p.items()
                    if n < len(self.c_names) and names[n] not in self.virtual_roots}
        return p[task], concepts

    def loss(self, y_hat, y, c_hat_dict, c):
        base = super().loss(y_hat, y, c_hat_dict, c)
        if self.training and self._aux is not None:
            base = base + self.lam_local * self._aux
        return base
