"""Runner for C2BM-RelFG (2026-12-06): ctxflip and Asia, against exact Bayes given x.

Same data and train-only autoencoder protocol as docs_gemini (phase1_asia.py stage 1C and
check_ctxflip_ceiling.py), so the exact-Bayes references are the same ones used there.

Models:
  RelFG          RelMP mechanisms with gate as factors, exact inference on the full graph   (unified model)
  RelFG-BP       same parameters as RelFG, queried with damped loopy BP (20 iterations)     (Asia only)
  FG-nogate      gate off: factors do not depend on x                                       (= Gemini's factor graph)
  RelFG-forward  gate on, RelMP-style forward plug-in inference, edits are clamps          (= RelMP inference)
  C2BM, RelMP    repository C2BM and docs_claude C2BMRelMP, trained with Gemini's train_repo_cbm wrapper

Usage:  python run_relfg.py --exp ctxflip --seeds 1 2 3 4 5
        python run_relfg.py --exp asia    --seeds 1 2 3 4 5
"""
import argparse, json, sys, time, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
GDL = HERE.parents[1]
REPO_ROOT = HERE.parents[1]
GEMINI = REPO_ROOT / "extensions" / "models"
for p in (REPO_ROOT, GEMINI, HERE):
    sys.path.insert(0, str(p))

import numpy as np
import torch
from bn_exact import CausalBN, load_benchmark_bn, tv_distance
from cbm_baselines import TrainOnlyAutoencoderBundle, train_repo_cbm, predict_repo_cbm
from check_ctxflip_ceiling import build_ctxflip_bn
from relfg import RelFG, train_relfg

torch.set_num_threads(int(os.environ.get("THREADS", "4")))
MODELS = ["RelFG", "RelFG-BP", "FG-nogate", "RelFG-forward", "C2BM", "RelMP"]


def model_bn(bn, drop):
    """Concept graph seen by the models: the BN without the hidden variables in `drop`."""
    nodes = [n for n in bn.nodes if n not in drop]
    par = {n: [p for p in bn.parents[n] if p not in drop] for n in nodes}
    cpts = {n: np.full([bn.cardinalities[p] for p in par[n]] + [bn.cardinalities[n]], 1.0 / bn.cardinalities[n]) for n in nodes}
    return CausalBN(bn.name + "_model", nodes, bn.target, {n: bn.cardinalities[n] for n in nodes},
                    {n: bn.state_names[n] for n in nodes}, par, cpts)


class Fitted:
    """Uniform query interface: q(x, target, edits_obs, edits_do) -> [B, K] (edits: name -> int array or int)."""
    def __init__(self, kind, mbn, obj, labels=None):
        self.kind, self.mbn, self.obj, self.labels = kind, mbn, obj, labels

    def q(self, x, target, obs=None, do=None):
        obs, do = obs or {}, do or {}
        B = len(x)
        if self.kind == "relfg":
            m = self.obj; N = len(m.nodes)
            om = torch.zeros(B, N, dtype=torch.bool); dm = torch.zeros_like(om); vals = torch.zeros(B, N, dtype=torch.long)
            for d, mask in ((obs, om), (do, dm)):
                for k, v in d.items():
                    mask[:, m.idx[k]] = True; vals[:, m.idx[k]] = torch.as_tensor(v)
            with torch.no_grad():
                return m.beliefs(torch.as_tensor(x, dtype=torch.float32), om, dm, vals)[target].numpy().astype(np.float64)
        # repository models: one edit operator (obs and do are the same clamp); per-sample values by grouping
        edits = {**obs, **do}
        keys = list(edits)
        arr = np.stack([np.broadcast_to(np.asarray(edits[k]), (B,)) for k in keys], 1) if keys else np.zeros((B, 0), int)
        out = None
        for combo in np.unique(arr, axis=0) if keys else [np.zeros(0, int)]:
            sel = (arr == combo).all(1) if keys else np.ones(B, bool)
            y, c = predict_repo_cbm(self.obj, self.labels, x[sel], {k: int(v) for k, v in zip(keys, combo)})
            p = y if target == self.mbn.target else c[target]
            if out is None:
                out = np.zeros((B, p.shape[1]))
            out[sel] = p
        return out


def fit_all(mbn, x_tr, d_tr, x_va, d_va, seed, models):
    """d_* are in model-BN column order."""
    fitted = {}
    spec = {"RelFG": (True, "exact"), "FG-nogate": (False, "exact"), "RelFG-forward": (True, "forward")}
    for name in models:
        t0 = time.time()
        if name in spec:
            gate, inf = spec[name]
            m = RelFG(mbn.nodes, mbn.parents, mbn.cardinalities, mbn.target, x_tr.shape[1], use_gate=gate, inference=inf)
            train_relfg(m, x_tr, d_tr, x_va, d_va, seed=seed)
            fitted[name] = Fitted("relfg", mbn, m)
        elif name == "RelFG-BP":
            continue   # shares RelFG's parameters, added below
        else:
            kind = {"C2BM": "c2bm", "RelMP": "relmp"}[name]
            m, labels = train_repo_cbm(kind, mbn, x_tr, d_tr, x_va, d_va, hidden_size=64, concept_hidden_size=4,
                                       lr=4e-4, max_epochs=250, seed=seed)
            fitted[name] = Fitted("repo", mbn, m, labels)
        print(f"    {name}: trained in {time.time() - t0:.0f}s", flush=True)
    if "RelFG-BP" in models and "RelFG" in fitted:
        import copy
        m = copy.deepcopy(fitted["RelFG"].obj); m.inference = "bp"; m.bp_iters = 20; m.bp_damping = 0.7
        fitted["RelFG-BP"] = Fitted("relfg", mbn, m)
    return fitted


# ------------------------------------------------------------------ ctxflip
def run_ctxflip(seeds, lams, models, out):
    rows = []
    for lam in lams:
        bn = build_ctxflip_bn(lam)
        mbn = model_bn(bn, {"C"})
        states, _ = bn.enumerate_joint()
        idx = bn.node_to_idx
        mcols = [idx[n] for n in mbn.nodes]
        for seed in seeds:
            print(f"== ctxflip lambda={lam} seed={seed}", flush=True)
            full = bn.sample(10000, seed=seed * 100 + 3)
            tr, va, te = full[:7000], full[7000:8000], full[8000:]
            ae = TrainOnlyAutoencoderBundle(bn, selected_vars=["C", "A", "E"], latent_dim=32, noise_level=0.5,
                                            epochs=800, seed=seed).fit(tr)
            x_tr, x_va, x_te = (ae.encode(d, seed=seed * 10 + k) for k, d in ((1, tr), (2, va), (3, te)))
            ll = ae.exact_log_likelihood(x_te, states)
            fitted = fit_all(mbn, x_tr, tr[:, mcols], x_va, va[:, mcols], seed, models)
            a_te, b_te, c_te, y_te = te[:, idx["A"]], te[:, idx["B"]], te[:, idx["C"]], te[:, idx["Y"]]
            ref = {"do1": bn.query_exact_with_joint_loglik("B", states, ll, do={"A": 1}),
                   "do0": bn.query_exact_with_joint_loglik("B", states, ll, do={"A": 0}),
                   "Y": bn.query_exact_with_joint_loglik("Y", states, ll)}
            preds = {"Exact Bayes": ref}
            for name, f in fitted.items():
                preds[name] = {"do1": f.q(x_te, "B", do={"A": 1}), "do0": f.q(x_te, "B", do={"A": 0}), "Y": f.q(x_te, "Y")}
            for name, p in preds.items():
                p_doA = np.where(a_te[:, None] == 1, p["do1"], p["do0"])
                eff = p["do1"][:, 1] - p["do0"][:, 1]
                rows.append({"exp": "ctxflip", "lam": lam, "seed": seed, "model": name,
                             "acc_B_doA": float((p_doA.argmax(1) == b_te).mean()),
                             "effect_C0": float(eff[c_te == 0].mean()), "effect_C1": float(eff[c_te == 1].mean()),
                             "tv_B_do": float(0.5 * (tv_distance(p["do1"], ref["do1"]) + tv_distance(p["do0"], ref["do0"])).mean()),
                             "acc_Y": float((p["Y"].argmax(1) == y_te).mean()),
                             "tv_Y": float(tv_distance(p["Y"], ref["Y"]).mean())})
                print("   ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            json.dump(rows, open(out, "w"), indent=1)
    return rows


# ------------------------------------------------------------------ asia
ASIA_Q = [("none", "dysp", {}, {}), ("obs_xray1", "dysp", {"xray": 1}, {}), ("do_xray1", "dysp", {}, {"xray": 1}),
          ("do_bronc0", "dysp", {}, {"bronc": 0}), ("obs_xray1_do_bronc0", "dysp", {"xray": 1}, {"bronc": 0}),
          ("lung|obs_either1", "lung", {"either": 1}, {}), ("lung|obs_either1_tub1", "lung", {"either": 1, "tub": 1}, {})]


def run_asia(seeds, models, out):
    bn = load_benchmark_bn("asia")
    states, _ = bn.enumerate_joint()
    idx = bn.node_to_idx
    rows = []
    for seed in seeds:
        print(f"== asia seed={seed}", flush=True)
        full = bn.sample(10000, seed=seed * 100 + 1)
        tr, va, te = full[:7000], full[7000:8000], full[8000:]
        ae = TrainOnlyAutoencoderBundle(bn, selected_vars=["asia", "smoke"], latent_dim=32, noise_level=0.5,
                                        epochs=600, seed=seed).fit(tr)
        x_tr, x_va, x_te = (ae.encode(d, seed=seed * 10 + k) for k, d in ((1, tr), (2, va), (3, te)))
        ll = ae.exact_log_likelihood(x_te, states)
        fitted = fit_all(bn, x_tr, tr, x_va, va, seed, models)
        y = te[:, idx["dysp"]]; xr = te[:, idx["xray"]]
        all_m = {"Exact Bayes": None, **fitted}
        for name, f in all_m.items():
            r = {"exp": "asia", "seed": seed, "model": name}
            for qn, tgt, obs, do in ASIA_Q:
                ref = bn.query_exact_with_joint_loglik(tgt, states, ll, obs=obs, do=do)
                p = ref if f is None else f.q(x_te, tgt, obs, do)
                r[f"tv_{qn}"] = float(tv_distance(p, ref).mean())
                r[f"p1_{qn}"] = float(p[:, 1].mean())
            # accuracy on dysp, before and after observing each patient's true xray
            ref_x = np.zeros((len(te), 2))
            for v in (0, 1):
                s = xr == v
                ref_x[s] = bn.query_exact_with_joint_loglik("dysp", states, ll[s], obs={"xray": v})
            base = bn.query_exact_with_joint_loglik("dysp", states, ll) if f is None else f.q(x_te, "dysp")
            px = ref_x if f is None else f.q(x_te, "dysp", obs={"xray": xr})
            r["acc_base"] = float((base.argmax(1) == y).mean())
            r["acc_obs_true_xray"] = float((px.argmax(1) == y).mean())
            r["tv_obs_true_xray"] = float(tv_distance(px, ref_x).mean())
            rows.append(r)
            print("   ", name, {k: round(v, 4) for k, v in r.items() if k.startswith(("tv_", "acc_"))}, flush=True)
        json.dump(rows, open(out, "w"), indent=1)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["ctxflip", "asia"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--lams", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = REPO_ROOT / "extensions" / "results" / "relfg_origin"
    res.mkdir(parents=True, exist_ok=True)
    if a.exp == "ctxflip":
        models = a.models or ["RelFG", "FG-nogate", "RelFG-forward", "C2BM", "RelMP"]
        run_ctxflip(a.seeds, a.lams, models, a.out or res / "ctxflip.json")
    else:
        models = a.models or MODELS
        run_asia(a.seeds, models, a.out or res / "asia.json")
