"""Exact Bayesian Network loader, Variable Elimination, and Pearl obs/do surgery.

Provides a unified, exact discrete causal BN engine for Asia, Alarm, Sachs, and
Insurance (loaded from pgmpy's standard benchmark definitions) supporting:
  - Hard observations obs(C_k = v): keeps local factor P(C_k | PA_k), attaches delta(C_k = v).
  - Causal interventions do(C_k = v): removes factor P(C_k | PA_k) (Pearl graph mutilation),
    clamps C_k = v while keeping all child factors intact.
  - Soft unary evidence phi_k(C_k) (e.g., known-noise sensors or neural concept likelihoods).
  - Exact continuous-autoencoder posterior enumeration on small BNs (Asia, 2^8 = 256 states).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from pgmpy.utils import get_example_model


@dataclass
class CausalBN:
    """Discrete Causal Bayesian Network with canonical integer state indexing."""

    name: str
    nodes: List[str]                       # topological order (parents before children)
    target: str                            # default target variable name
    cardinalities: Dict[str, int]
    state_names: Dict[str, List[str]]
    parents: Dict[str, List[str]]          # ordered parent list matching CPT axes
    cpts: Dict[str, np.ndarray]            # shape (*parent_cards, node_card), sums to 1 on last axis

    @property
    def node_to_idx(self) -> Dict[str, int]:
        return {n: i for i, n in enumerate(self.nodes)}

    @property
    def children(self) -> Dict[str, List[str]]:
        ch = {n: [] for n in self.nodes}
        for n in self.nodes:
            for p in self.parents[n]:
                ch[p].append(n)
        return ch

    @property
    def edges(self) -> List[Tuple[str, str]]:
        return [(p, n) for n in self.nodes for p in self.parents[n]]

    def ancestors(self, node: str) -> set[str]:
        anc = set()
        stack = list(self.parents[node])
        while stack:
            cur = stack.pop()
            if cur not in anc:
                anc.add(cur)
                stack.extend(self.parents[cur])
        return anc

    def non_ancestors(self, target: Optional[str] = None) -> List[str]:
        t = target or self.target
        anc = self.ancestors(t)
        return [n for n in self.nodes if n != t and n not in anc]

    def state_index(self, node: str, state: int | str) -> int:
        if isinstance(state, (int, np.integer)):
            return int(state)
        return self.state_names[node].index(state)

    def with_cpts(self, new_cpts: Mapping[str, np.ndarray], name: Optional[str] = None) -> "CausalBN":
        checked = {}
        for n in self.nodes:
            arr = np.asarray(new_cpts[n], dtype=np.float64)
            expected = tuple(self.cardinalities[p] for p in self.parents[n]) + (self.cardinalities[n],)
            if arr.shape != expected:
                raise ValueError(f"CPT shape mismatch for {n}: got {arr.shape}, expected {expected}")
            arr = np.clip(arr, 1e-12, None)
            arr = arr / arr.sum(axis=-1, keepdims=True)
            checked[n] = arr
        return CausalBN(
            name=name or self.name,
            nodes=list(self.nodes),
            target=self.target,
            cardinalities=dict(self.cardinalities),
            state_names={k: list(v) for k, v in self.state_names.items()},
            parents={k: list(v) for k, v in self.parents.items()},
            cpts=checked,
        )

    def sample(self, n_samples: int, seed: int = 0) -> np.ndarray:
        """Forward ancestral sampling in topological order. Returns int64 array [n_samples, N]."""
        rng = np.random.default_rng(seed)
        data = np.zeros((n_samples, len(self.nodes)), dtype=np.int64)
        idx = self.node_to_idx
        for n in self.nodes:
            ni = idx[n]
            ps = self.parents[n]
            cpt = self.cpts[n]
            if not ps:
                probs = cpt
                u = rng.random(n_samples)
                cdf = np.cumsum(probs)
                data[:, ni] = np.searchsorted(cdf, u).clip(0, self.cardinalities[n] - 1)
            else:
                p_vals = tuple(data[:, idx[p]] for p in ps)
                probs = cpt[p_vals]  # [n_samples, K_n]
                cdf = np.cumsum(probs, axis=-1)
                u = rng.random((n_samples, 1))
                data[:, ni] = (u > cdf).sum(axis=-1).clip(0, self.cardinalities[n] - 1)
        return data

    def sample_interventional(
        self,
        n_samples: int,
        do: Mapping[str, int | str],
        seed: int = 0,
    ) -> np.ndarray:
        """Exact forward sampling from the mutilated BN P(V | do(I))."""
        rng = np.random.default_rng(seed)
        do_idx = {k: self.state_index(k, v) for k, v in do.items()}
        data = np.zeros((n_samples, len(self.nodes)), dtype=np.int64)
        idx = self.node_to_idx
        for n in self.nodes:
            ni = idx[n]
            if n in do_idx:
                data[:, ni] = do_idx[n]
                continue
            ps = self.parents[n]
            cpt = self.cpts[n]
            if not ps:
                cdf = np.cumsum(cpt)
                data[:, ni] = np.searchsorted(cdf, rng.random(n_samples)).clip(0, self.cardinalities[n] - 1)
            else:
                p_vals = tuple(data[:, idx[p]] for p in ps)
                probs = cpt[p_vals]
                cdf = np.cumsum(probs, axis=-1)
                u = rng.random((n_samples, 1))
                data[:, ni] = (u > cdf).sum(axis=-1).clip(0, self.cardinalities[n] - 1)
        return data

    def adjacency_matrix(self, node_order: Optional[Sequence[str]] = None) -> np.ndarray:
        order = list(node_order) if node_order is not None else self.nodes
        pos = {n: i for i, n in enumerate(order)}
        adj = np.zeros((len(order), len(order)), dtype=np.int64)
        for p, c in self.edges:
            adj[pos[p], pos[c]] = 1
        return adj

    def query_exact(
        self,
        targets: str | Sequence[str],
        obs: Optional[Mapping[str, int | str]] = None,
        do: Optional[Mapping[str, int | str]] = None,
        soft_evidence: Optional[Mapping[str, np.ndarray]] = None,
    ) -> np.ndarray:
        """Exact posterior P(targets | obs, do, soft_evidence) via Variable Elimination.

        Pearl surgery rules:
          - If k in do: remove factor P(C_k | PA_k), clamp C_k = do[k].
            Soft evidence on an intervened node k is ignored (post-intervention clamping).
          - If k in obs (and not in do): keep factor P(C_k | PA_k), restrict C_k = obs[k].
          - If k in soft_evidence (and not in do or obs): multiply variable k by unary factor.
        """
        single = isinstance(targets, str)
        target_list = [targets] if single else list(targets)
        do_map = {k: self.state_index(k, v) for k, v in (do or {}).items()}
        obs_map = {k: self.state_index(k, v) for k, v in (obs or {}).items() if k not in do_map}
        clamped = {**obs_map, **do_map}

        # Build active factors: list of (scope: list[str], tensor: np.ndarray)
        factors: List[Tuple[List[str], np.ndarray]] = []
        for n in self.nodes:
            if n in do_map:
                continue  # Pearl graph mutilation: delete P(C_k | PA_k)
            scope = list(self.parents[n]) + [n]
            tensor = self.cpts[n]
            # Slice out clamped variables immediately to shrink factor sizes
            slices = []
            new_scope = []
            for v in scope:
                if v in clamped:
                    slices.append(clamped[v])
                else:
                    slices.append(slice(None))
                    new_scope.append(v)
            reduced = np.asarray(tensor[tuple(slices)], dtype=np.float64)
            if new_scope:
                factors.append((new_scope, reduced))
            else:
                # Scalar factor; if zero, evidence has zero probability
                if float(reduced) == 0.0:
                    factors.append(([], np.asarray(0.0, dtype=np.float64)))

        # Attach soft evidence unary factors for unclamped nodes
        if soft_evidence:
            for n, vec in soft_evidence.items():
                if n in clamped:
                    continue
                v = np.asarray(vec, dtype=np.float64)
                if v.shape != (self.cardinalities[n],):
                    raise ValueError(f"Soft evidence shape mismatch for {n}: {v.shape}")
                factors.append(([n], v))

        # Clamped targets get trivial delta factors added at the end
        free_targets = [t for t in target_list if t not in clamped]
        to_eliminate = [n for n in self.nodes if n not in clamped and n not in free_targets]

        # Min-fill greedy variable elimination
        active = list(factors)
        remaining = set(to_eliminate)
        while remaining:
            # Choose variable producing smallest intermediate factor size
            best_v = None
            best_cost = None
            for v in remaining:
                neighbor_vars = set()
                for sc, _ in active:
                    if v in sc:
                        neighbor_vars.update(sc)
                neighbor_vars.discard(v)
                cost = 1
                for nv in neighbor_vars:
                    cost *= self.cardinalities[nv]
                if best_cost is None or cost < best_cost:
                    best_cost = cost
                    best_v = v
            remaining.remove(best_v)

            involved = [f for f in active if best_v in f[0]]
            active = [f for f in active if best_v not in f[0]]
            if not involved:
                continue
            prod_scope, prod_tensor = _multiply_factors(involved)
            axis = prod_scope.index(best_v)
            summed = prod_tensor.sum(axis=axis)
            new_scope = [s for s in prod_scope if s != best_v]
            # Rescale for numerical stability
            m = float(np.max(summed)) if summed.size > 0 else 0.0
            if m > 0.0:
                summed = summed / m
            if new_scope:
                active.append((new_scope, summed))

        # Multiply remaining factors over free_targets
        if free_targets:
            # Ensure every free target appears (e.g., isolated intervened/free node)
            present = {v for sc, _ in active for v in sc}
            for t in free_targets:
                if t not in present:
                    active.append(([t], np.ones(self.cardinalities[t], dtype=np.float64)))
            prod_scope, prod_tensor = _multiply_factors(active)
            # Reorder axes to match free_targets
            perm = [prod_scope.index(t) for t in free_targets]
            prod_tensor = np.transpose(prod_tensor, perm)
            total = float(prod_tensor.sum())
            if total <= 0.0:
                prod_tensor = np.full_like(prod_tensor, 1.0 / prod_tensor.size)
            else:
                prod_tensor = prod_tensor / total
        else:
            prod_tensor = np.asarray(1.0, dtype=np.float64)

        # Re-insert any clamped targets into requested target_list order
        if len(free_targets) != len(target_list):
            out = prod_tensor
            for pos, t in enumerate(target_list):
                if t in clamped:
                    delta = np.zeros(self.cardinalities[t], dtype=np.float64)
                    delta[clamped[t]] = 1.0
                    # Insert axis at pos via outer product
                    out = np.expand_dims(out, axis=pos)
                    shape = [1] * out.ndim
                    shape[pos] = self.cardinalities[t]
                    out = out * delta.reshape(shape)
            prod_tensor = out

        return prod_tensor if not single else prod_tensor.reshape(-1)

    def enumerate_joint(
        self,
        do: Optional[Mapping[str, int | str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Enumerate all states and exact joint probabilities P(V | do(I)).

        Intended for small BNs (e.g., Asia: 2^8 = 256 states).
        Returns:
          states: int64 array [num_states, N] in self.nodes order
          probs:  float64 array [num_states], sums to 1
        """
        total_states = 1
        for n in self.nodes:
            total_states *= self.cardinalities[n]
        if total_states > 200_000:
            raise ValueError(f"BN {self.name} has {total_states} states; too large to enumerate")

        grids = np.meshgrid(*[np.arange(self.cardinalities[n]) for n in self.nodes], indexing="ij")
        states = np.stack([g.reshape(-1) for g in grids], axis=1).astype(np.int64)
        do_map = {k: self.state_index(k, v) for k, v in (do or {}).items()}
        idx = self.node_to_idx

        probs = np.ones(total_states, dtype=np.float64)
        for n in self.nodes:
            ni = idx[n]
            if n in do_map:
                probs *= (states[:, ni] == do_map[n]).astype(np.float64)
                continue
            ps = self.parents[n]
            if not ps:
                probs *= self.cpts[n][states[:, ni]]
            else:
                tup = tuple(states[:, idx[p]] for p in ps) + (states[:, ni],)
                probs *= self.cpts[n][tup]
        probs = probs / probs.sum()
        return states, probs

    def query_exact_with_joint_loglik(
        self,
        target: str,
        states: np.ndarray,
        log_lik: np.ndarray,
        obs: Optional[Mapping[str, int | str]] = None,
        do: Optional[Mapping[str, int | str]] = None,
    ) -> np.ndarray:
        """Exact posterior P(target | x, obs, do) for batched joint likelihoods p(x | states).

        Args:
          states: [S, N] from enumerate_joint()
          log_lik: [B, S] log p(x_b | state_s) for each sample b in batch B
          obs: hard observational evidence applied on top of x
          do: causal intervention (mutilated prior P(V | do); assumes x is measured under
              that mutilated distribution or only depends on non-intervened variables)
        Returns:
          probs: [B, K_target]
        """
        _, prior = self.enumerate_joint(do=do)  # [S]
        idx = self.node_to_idx
        mask = prior > 0.0
        if obs:
            for k, v in obs.items():
                if do and k in do:
                    continue
                mask &= states[:, idx[k]] == self.state_index(k, v)

        log_prior = np.full_like(prior, -np.inf)
        log_prior[mask] = np.log(prior[mask])

        log_post = log_lik + log_prior[None, :]  # [B, S]
        m = np.max(log_post, axis=1, keepdims=True)
        w = np.exp(log_post - m)
        w = np.where(np.isfinite(log_post), w, 0.0)
        w = w / np.clip(w.sum(axis=1, keepdims=True), 1e-30, None)

        ti = idx[target]
        K = self.cardinalities[target]
        out = np.zeros((log_lik.shape[0], K), dtype=np.float64)
        for c in range(K):
            out[:, c] = w[:, states[:, ti] == c].sum(axis=1)
        return out


def _multiply_factors(factors: Sequence[Tuple[List[str], np.ndarray]]) -> Tuple[List[str], np.ndarray]:
    """Multiply a sequence of (scope, tensor) factors using numpy einsum/broadcasting."""
    merged_scope: List[str] = []
    for sc, _ in factors:
        for v in sc:
            if v not in merged_scope:
                merged_scope.append(v)

    if not merged_scope:
        val = 1.0
        for _, t in factors:
            val *= float(t)
        return [], np.asarray(val, dtype=np.float64)

    result = None
    for sc, t in factors:
        if not sc:
            scalar = float(t)
            result = scalar if result is None else result * scalar
            continue
        # Align tensor axes to merged_scope
        shape = [1] * len(merged_scope)
        perm = []
        # Map sc into sorted order of merged_scope positions
        indexed = sorted([(merged_scope.index(v), i) for i, v in enumerate(sc)])
        perm = [i for _, i in indexed]
        aligned = np.transpose(t, perm)
        for pos, orig_i in indexed:
            shape[pos] = t.shape[orig_i]
        aligned = aligned.reshape(shape)
        result = aligned if result is None else result * aligned
    return merged_scope, result


def tv_distance(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Total variation distance 0.5 * sum |p - q| along the last axis."""
    return 0.5 * np.abs(np.asarray(p, dtype=np.float64) - np.asarray(q, dtype=np.float64)).sum(axis=-1)


def entropy_bits(p: np.ndarray) -> np.ndarray:
    """Shannon entropy in bits along the last axis."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-15, 1.0)
    return -(p * np.log2(p)).sum(axis=-1)


def load_benchmark_bn(name: str) -> CausalBN:
    """Load standard benchmark BN from pgmpy with canonical state ordering.

    For binary 'yes'/'no' networks like Asia, state 0 is 'no' and state 1 is 'yes'
    so probabilities align cleanly with P(var = 1) = P(var = yes).
    """
    default_targets = {
        "asia": "dysp",
        "sachs": "Akt",
        "alarm": "BP",
        "insurance": "PropCost",
        "hailfinder": "R5Fcst",
    }
    if name not in default_targets:
        raise ValueError(f"Unsupported benchmark BN: {name}")

    model = get_example_model(name)

    # Topological sort (deterministic tie-breaking by alphabetical name)
    in_deg = {n: len(list(model.get_parents(n))) for n in model.nodes()}
    ready = sorted([n for n, d in in_deg.items() if d == 0])
    topo: List[str] = []
    while ready:
        u = ready.pop(0)
        topo.append(u)
        for v in sorted(model.get_children(u)):
            in_deg[v] -= 1
            if in_deg[v] == 0:
                ready.append(v)
                ready.sort()
    assert len(topo) == len(model.nodes()), "Graph is not a DAG"

    # Canonical state names: flip ['yes', 'no'] -> ['no', 'yes'] for intuitive binary indexing
    state_names: Dict[str, List[str]] = {}
    state_perm: Dict[str, List[int]] = {}
    cardinalities: Dict[str, int] = {}
    for n in topo:
        cpd = model.get_cpds(n)
        raw_states = [str(s) for s in cpd.state_names[n]]
        if [s.lower() for s in raw_states] == ["yes", "no"]:
            canon = [raw_states[1], raw_states[0]]
            perm = [1, 0]
        elif [s.lower() for s in raw_states] == ["true", "false"]:
            canon = [raw_states[1], raw_states[0]]
            perm = [1, 0]
        else:
            canon = raw_states
            perm = list(range(len(raw_states)))
        state_names[n] = canon
        state_perm[n] = perm
        cardinalities[n] = len(canon)

    parents: Dict[str, List[str]] = {}
    cpts: Dict[str, np.ndarray] = {}
    for n in topo:
        cpd = model.get_cpds(n)
        # pgmpy cpd.variables is [child, parent_1, parent_2, ...], values shape is (K_child, K_p1, ...)
        ev = list(cpd.variables[1:])
        vals = np.asarray(cpd.values, dtype=np.float64)
        # Move child axis from 0 to last: shape (*parent_cards, K_child)
        if ev:
            vals = np.moveaxis(vals, 0, -1)
        # Reindex each axis according to state_perm
        axes_vars = ev + [n]
        for ax, var in enumerate(axes_vars):
            p = state_perm[var]
            if p != list(range(len(p))):
                vals = np.take(vals, p, axis=ax)
        vals = vals / vals.sum(axis=-1, keepdims=True)
        parents[n] = ev
        cpts[n] = vals

    return CausalBN(
        name=name,
        nodes=topo,
        target=default_targets[name],
        cardinalities=cardinalities,
        state_names=state_names,
        parents=parents,
        cpts=cpts,
    )
