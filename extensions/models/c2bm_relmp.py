"""Causal message-passing variants (2026-11-29). New file; no repository file is modified.

Two ideas, each tested separately and together:

(A) C2BM-RelMP  (architecture). Relational message passing on the causal DAG:
      message      m_ji = sum_b alpha_ji,b * (p_j @ V_b)          R-GCN basis decomposition:
                                                                  bases V_b (K_max x d) shared by ALL edges,
                                                                  one coefficient vector alpha_ji per edge.
                                                                  Linear in the parent's (possibly corrected)
                                                                  distribution p_j: a corrected parent always
                                                                  sends the exact message of its new state.
      aggregation  h_i  = LeakyReLU( sum_j m_ji + b_i )          nonlinear: can encode interactions such as
                                                                  OR / XOR between parents.
      exogenous    g_i  = 2 * sigmoid( r_i(U_i) )                U_i (from x) only rescales the d mechanism
                                                                  channels around 1; it never enters additively.
      readout      p_i  = softmax( W_i (g_i * h_i) + c_i )

    What is new vs C2BM: C2BM builds, for each node, a full weight matrix W(U_i) with a hypernetwork and
    computes softmax(W(U_i) p_pa) (additive in logit space, no sharing between nodes, U_i decides every
    weight). RelMP has a fixed, shared relational mechanism with edge-specific coefficients, a hidden
    nonlinear aggregation, and U_i limited to a d-dimensional gate. It does not reduce to C2BM for any
    setting of its parameters (U_i cannot choose the parent->child weights).
    What is new vs c2bm_mp: messages are linear in p_j with relation-specific (not node-embedding) weights,
    no U_i in the update, sharing through bases instead of one MLP for all edges.

(B) Exogenous dropout (training objective). During training only, with probability q per sample and per
    node, the exogenous latent U_i is removed (RelMP: gate set to 1; c2bm_mp: U_i set to 0). In those
    samples the child can only be predicted from its parents, so the model is forced to learn a mechanism
    that actually reads the parents. At test time U_i is always used. This is a regulariser, not present in
    C2BM, that targets the failure measured by the sensitivity test. It can be added to any MP model.
"""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F

from src.models.c2bm_mp import C2BMMessagePassing
from src.models.layers.intervention import maybe_intervene


class C2BMRelMP(C2BMMessagePassing):
    def __init__(self, *args, n_bases=4, mech_width=None, exo_dropout=0.0, use_gate=True, **kwargs):
        self.use_gate = use_gate   # ablation: False = no exogenous input at all for non-root nodes
        self.n_bases = n_bases
        self.mech_width = mech_width
        self.exo_dropout = exo_dropout
        super().__init__(*args, **kwargs)

    def _build_propagators(self, graph_levels, hidden_size, n_layers_propagation, activation):
        self.node_order = [node for level in graph_levels for node in level]
        self.parents = {node: get_parents_list(self.graph, node) for node in self.node_order}
        card = self.combo_info['cardinality']
        self.max_cardinality = max(card[n] for n in self.node_order)
        d = self.mech_width or 2 * self.concept_hidden_size
        self.d = d
        K = self.max_cardinality
        self.bases = nn.Parameter(torch.randn(self.n_bases, K, d) / K ** 0.5)
        edges = [(j, i) for i, ps in self.parents.items() for j in ps]
        self.edge_index = {e: k for k, e in enumerate(edges)}
        self.alpha = nn.Parameter(torch.randn(len(edges), self.n_bases) / self.n_bases ** 0.5)
        nonroot = [str(n) for n, ps in self.parents.items() if ps]
        self.node_bias = nn.ParameterDict({n: nn.Parameter(torch.zeros(d)) for n in nonroot})
        self.gates = nn.ModuleDict({n: nn.Linear(card[int(n)] * self.concept_hidden_size, d) for n in nonroot})
        for g in self.gates.values():
            nn.init.zeros_(g.weight); nn.init.zeros_(g.bias)   # gate starts at exactly 1
        self.readouts = nn.ModuleDict({n: nn.Linear(d, card[int(n)]) for n in nonroot})

    def forward(self, x, c=None, intervention_index=None):
        encoded = self.encoder(x)
        names = self.combo_info['names']; card = self.combo_info['cardinality']
        B = x.shape[0]
        probabilities = {}
        for node in self.node_order:
            name = names[node]; parents = self.parents[node]; k = card[node]
            if parents:
                h = self.node_bias[str(node)].expand(B, -1)
                for j in parents:
                    W = torch.einsum('b,bkd->kd', self.alpha[self.edge_index[(j, node)]], self.bases)
                    h = h + probabilities[j] @ W
                h = F.leaky_relu(h)
                U = self.concept_encoders[name](encoded, to_return=['values_embs'])
                g = 2 * torch.sigmoid(self.gates[str(node)](U)) if self.use_gate else torch.ones_like(h)
                if self.training and self.exo_dropout > 0:
                    drop = (torch.rand(B, 1, device=x.device) < self.exo_dropout).float()
                    g = drop * torch.ones_like(g) + (1 - drop) * g
                probs = self.readouts[str(node)](g * h).softmax(-1)
            else:
                probs = self.concept_encoders[name](encoded, to_return=['probs'])
            if intervention_index is not None and node < len(self.c_names):
                probs = maybe_intervene(probs, c[:, node], intervention_index[:, node])
            probabilities[node] = F.pad(probs, (0, self.max_cardinality - k))
        task = names.index(self.y_names[0])
        concepts = {names[n]: p[:, :card[n]] for n, p in probabilities.items()
                    if n < len(self.c_names) and names[n] not in self.virtual_roots}
        return probabilities[task][:, :card[task]], concepts


def get_parents_list(graph, node):
    from src.utils import get_parents
    return get_parents(graph, node).tolist()


class C2BMMessagePassingExoDrop(C2BMMessagePassing):
    """The group's c2bm_mp, unchanged except for exogenous dropout on U_i during training."""
    def __init__(self, *args, exo_dropout=0.5, **kwargs):
        self.exo_dropout = exo_dropout
        super().__init__(*args, **kwargs)

    def forward(self, x, c=None, intervention_index=None):
        if not (self.training and self.exo_dropout > 0):
            return super().forward(x, c, intervention_index)
        # wrap the concept encoders so that 'values_embs' (U_i) is dropped per sample
        B = x.shape[0]
        orig = {}
        for name, enc in self.concept_encoders.items():
            orig[name] = enc.forward
            def make(f):
                def fwd(*a, to_return=None, **k):
                    out = f(*a, to_return=to_return, **k)
                    if to_return == ['values_embs']:
                        keep = (torch.rand(B, 1, device=x.device) >= self.exo_dropout).float()
                        out = out * keep
                    return out
                return fwd
            enc.forward = make(orig[name])
        try:
            return super().forward(x, c, intervention_index)
        finally:
            for name, enc in self.concept_encoders.items():
                enc.forward = orig[name]
