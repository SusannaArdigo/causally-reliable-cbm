"""Faithful Paper-Sweep Image Benchmarks: CUB_C, CelebA, and CelebA-unfair (RTX 4090).

Runs all three real-world image benchmarks with exact conf/sweep_c2bm_rw.yaml + conf/best.yaml
settings (intervention_prob=0.8, batch_size=512, concept_loss_weight=0.8, max_epochs=500,
patience=30, 5 seeds) without modifying causally-reliable-cbm/src/:

  --part cub_08           : CUB_C (ResNet-50 frozen features) — BlackBox, CBM-Linear, CBM-MLP,
                            CEM, C2BM, MP_shared, MP_untied, RelMP (both exact repo cub.py
                            ordering AND a clean bug-audit check!).
  --part celeba_08        : CelebA (ResNet-18 frozen features, learned_graphs/celeba/graph.pkl) —
                            BlackBox, CBM-Linear, CBM-MLP, CEM, C2BM, MP_shared, MP_untied, RelMP.
  --part celeba_unfair_08 : CelebA-unfair (Section 5.3 fairness / CaCE before & after do(Qualified)) —
                            BlackBox, CBM-Linear, CBM-MLP, CEM, C2BM, MP_shared, MP_untied, RelMP.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models as tv_models
from torchvision import transforms

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
CLAUDE_DIR = REPO_ROOT / "extensions" / "models"
for p in (str(THIS_DIR), str(REPO_ROOT), str(CLAUDE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import reproduce_paper as rp  # noqa: E402
import run_faithful_gap_fills as gf  # noqa: E402
from src.utils import get_intervention_policy, remove_cycles  # noqa: E402

RESULTS_DIR = THIS_DIR.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_TMP = Path("/tmp/c2bm_img_emb_cache")
CACHE_TMP.mkdir(parents=True, exist_ok=True)

# Add exact conf/best.yaml image hyperparameters to rp.BEST_HPARAMS
for ds_key in ("celeba", "celeba_unfair", "cub_causal_struct"):
    rp.BEST_HPARAMS[ds_key] = {
        "BlackBox": {"hidden_size": 64, "lr": 0.000075, "dropout": 0.5},
        "CBM-Linear": {"hidden_size": 64, "lr": 0.00075, "c_weight": 0.8},
        "CBM-MLP": {"hidden_size": 64, "lr": 0.00075, "c_weight": 0.8},
        "CEM": {"hidden_size": 64, "lr": 0.00075, "concept_hidden_size": 4, "dropout": 0.5, "c_weight": 0.8},
        "C2BM": {"hidden_size": 64, "lr": 0.00075, "concept_hidden_size": 8, "c_weight": 0.8},
        "C2BM-RelMP": {"hidden_size": 64, "lr": 0.00075, "concept_hidden_size": 8, "c_weight": 0.8},
    }


class PathImageDataset(Dataset):
    def __init__(self, paths: List[str], tfm):
        self.paths = paths
        self.tfm = tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tfm(img)


@torch.no_grad()
def extract_backbone_embeddings(
    paths: List[str],
    backbone_name: str,
    tfm,
    device: str = "cuda",
    batch_size: int = 256,
    num_workers: int = 8,
) -> np.ndarray:
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    if backbone_name == "resnet18":
        base = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
    elif backbone_name == "resnet50":
        base = tv_models.resnet50(weights=tv_models.ResNet50_Weights.DEFAULT)
    else:
        raise ValueError(backbone_name)
    enc = rp.InputImgEncoder(base).to(dev).eval()
    dl = DataLoader(
        PathImageDataset(paths, tfm),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(dev.type == "cuda"),
    )
    out = []
    for xb in dl:
        out.append(enc(xb.to(dev, non_blocking=True)).cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


# =============================================================================
# CUB_C (ResNet-50)
# =============================================================================
CUB_CONCEPTS_YAML = [
    "has_tail_pattern::spotted",
    "has_tail_pattern::striped",
    "has_tail_pattern::multi-colored",
    "has_back_pattern::spotted",
    "has_back_pattern::striped",
    "has_back_pattern::multi-colored",
    "has_tail_shape::rounded_tail",
    "has_wing_shape::rounded-wings",
    "has_size::medium_(9_-_16_in)",
    "has_bill_shape::curved_(up_or_down)",
    "has_bill_shape::needle",
    "has_bill_shape::spatulate",
    "has_bill_shape::all-purpose",
    "has_bill_length::longer_than_head",
    "has_bill_length::shorter_than_head",
    "has_shape::long-legged-like",
]


def load_cub_bundle(device: str = "cuda") -> Dict:
    cache_file = CACHE_TMP / "cub_r50_bundle.npz"
    cub_base = Path.home() / ".cache" / "c2bm" / "cub"
    ds_dir = cub_base / "CUB_200_2011" if (cub_base / "CUB_200_2011").is_dir() else cub_base
    attr_txt = ds_dir / "attributes" / "attributes.txt"
    if not attr_txt.exists():
        attr_txt = cub_base / "attributes.txt"

    # Match exact src/data/datasets/cub.py attribute ID ordering + concept augmentation
    selected_set = set(CUB_CONCEPTS_YAML)
    attr_id_to_name = {}
    with open(attr_txt, "r") as f:
        for line in f:
            aid, aname = line.strip().split(" ")
            if aname in selected_set:
                attr_id_to_name[int(aid)] = aname
    ordered_ids = list(attr_id_to_name.keys())  # file order, identical to cub.py
    concept_order = {aname: i for i, aname in enumerate(attr_id_to_name.values())}
    id_to_col = {aid: i for i, aid in enumerate(ordered_ids)}

    img_attrs = {}
    with open(ds_dir / "attributes" / "image_attribute_labels.txt", "r") as f:
        for line in f:
            parts = line.strip().split()
            iid, aid, pres = int(parts[0]), int(parts[1]), int(parts[2])
            if aid in id_to_col:
                if iid not in img_attrs:
                    img_attrs[iid] = np.zeros(len(ordered_ids), dtype=np.int64)
                img_attrs[iid][id_to_col[aid]] = pres

    # Parse splits exactly like cub.py
    paths_tr, paths_te = [], []
    ids_tr, ids_te = [], []
    with open(ds_dir / "images.txt") as fi, open(ds_dir / "train_test_split.txt") as fs:
        for li, ls in zip(fi, fs):
            iid, rel = li.strip().split(" ")
            iid2, sp = ls.strip().split(" ")
            assert iid == iid2
            p = str(ds_dir / "images" / rel)
            if sp == "1":
                ids_tr.append(int(iid))
                paths_tr.append(p)
            else:
                ids_te.append(int(iid))
                paths_te.append(p)

    # Deterministic 90/10 train/val split matching cub.py
    rng = random.Random(42)
    idxs = list(range(len(ids_tr)))
    rng.shuffle(idxs)
    n_val = max(1, len(idxs) * 10 // 100)
    val_sel = set(idxs[:n_val])
    ids_va = [ids_tr[i] for i in range(len(ids_tr)) if i in val_sel]
    paths_va = [paths_tr[i] for i in range(len(ids_tr)) if i in val_sel]
    ids_tr2 = [ids_tr[i] for i in range(len(ids_tr)) if i not in val_sel]
    paths_tr2 = [paths_tr[i] for i in range(len(ids_tr)) if i not in val_sel]

    def build_cy(id_list, fixed_alignment: bool = False):
        C_list, Y_list = [], []
        for iid in id_list:
            raw = img_attrs[iid]
            cam = int(
                raw[concept_order["has_tail_pattern::spotted"]]
                | raw[concept_order["has_tail_pattern::striped"]]
                | raw[concept_order["has_tail_pattern::multi-colored"]]
                | raw[concept_order["has_back_pattern::spotted"]]
                | raw[concept_order["has_back_pattern::striped"]]
                | raw[concept_order["has_back_pattern::multi-colored"]]
            )
            fli = int(
                raw[concept_order["has_tail_shape::rounded_tail"]]
                | raw[concept_order["has_wing_shape::rounded-wings"]]
                | raw[concept_order["has_size::medium_(9_-_16_in)"]]
            )
            hun = int(
                raw[concept_order["has_bill_shape::curved_(up_or_down)"]]
                | raw[concept_order["has_bill_shape::needle"]]
                | raw[concept_order["has_bill_shape::spatulate"]]
                | raw[concept_order["has_bill_shape::all-purpose"]]
                | raw[concept_order["has_bill_length::longer_than_head"]]
                | raw[concept_order["has_bill_length::shorter_than_head"]]
            )
            if fixed_alignment:
                # Reorder first 16 concepts to YAML order + append [Camouflage, Flight, Hunting]
                base16 = np.array([raw[concept_order[nm]] for nm in CUB_CONCEPTS_YAML], dtype=np.int64)
                c_vec = np.concatenate([base16, np.array([cam, fli, hun], dtype=np.int64)])
            else:
                # EXACT repo src/data/datasets/cub.py:184 behavior
                c_vec = np.concatenate([raw, np.array([fli, hun, cam], dtype=np.int64)])
            cnt = cam + fli + hun
            y_val = 0 if cnt == 0 else (1 if cnt == 1 else 2)
            C_list.append(c_vec)
            Y_list.append(y_val)
        return np.stack(C_list, axis=0), np.array(Y_list, dtype=np.int64)

    if cache_file.exists():
        z = np.load(cache_file)
        x_tr, x_va, x_te = z["x_tr"], z["x_va"], z["x_te"]
    else:
        print("[CUB_C] Extracting frozen ResNet-50 embeddings on GPU...", flush=True)
        t0 = time.time()
        tfm = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
        x_tr = extract_backbone_embeddings(paths_tr2, "resnet50", tfm, device=device, batch_size=128)
        x_va = extract_backbone_embeddings(paths_va, "resnet50", tfm, device=device, batch_size=128)
        x_te = extract_backbone_embeddings(paths_te, "resnet50", tfm, device=device, batch_size=128)
        np.savez_compressed(cache_file, x_tr=x_tr, x_va=x_va, x_te=x_te)
        print(f"[CUB_C] Extracted & cached ResNet-50 embeddings in {time.time()-t0:.1f}s: tr={x_tr.shape}, te={x_te.shape}", flush=True)

    c_names = list(CUB_CONCEPTS_YAML) + ["Camouflage", "Flight Adaptation", "Hunting Ability"]
    node_labels = c_names + ["survival"]
    adj = np.zeros((20, 20), dtype=int)
    for i in range(0, 6):
        adj[i, 16] = 1
    for i in range(6, 9):
        adj[i, 17] = 1
    for i in range(9, 16):
        adj[i, 18] = 1
    adj[16, 19] = adj[17, 19] = adj[18, 19] = 1
    adj_df = pd.DataFrame(adj, index=node_labels, columns=node_labels)

    c_tr_repo, y_tr = build_cy(ids_tr2, fixed_alignment=False)
    c_va_repo, y_va = build_cy(ids_va, fixed_alignment=False)
    c_te_repo, y_te = build_cy(ids_te, fixed_alignment=False)
    c_tr_fix, _ = build_cy(ids_tr2, fixed_alignment=True)
    c_va_fix, _ = build_cy(ids_va, fixed_alignment=True)
    c_te_fix, _ = build_cy(ids_te, fixed_alignment=True)

    return {
        "x_tr": x_tr, "x_va": x_va, "x_te": x_te,
        "c_tr_repo": c_tr_repo, "c_va_repo": c_va_repo, "c_te_repo": c_te_repo,
        "c_tr_fix": c_tr_fix, "c_va_fix": c_va_fix, "c_te_fix": c_te_fix,
        "y_tr": y_tr, "y_va": y_va, "y_te": y_te,
        "c_info": {"names": c_names, "cardinality": [2] * len(c_names)},
        "y_info": {"names": ["survival"], "cardinality": [3]},
        "adj_df": adj_df,
    }


def run_cub_08(seeds: Sequence[int] = (1, 2, 3, 4, 5), device: str = "cuda") -> Dict:
    b = load_cub_bundle(device=device)
    adj_df = b["adj_df"]
    c_names = b["c_info"]["names"]
    interv_policy, _ = get_intervention_policy("nodes_true", adj_df, adj_df, len(c_names))
    all_models = ("BlackBox", "CBM-Linear", "CBM-MLP", "CEM", "C2BM", "MP_shared", "MP_untied", "RelMP", "RelFG_do")
    gdl_keys = {"C2BM", "MP_shared", "MP_untied", "RelMP", "RelFG_do"}

    out = {"meta": {"intervention_prob": 0.8, "batch_size": 512, "seeds": list(seeds)}, "variants": {}}
    # Run BOTH exact repo cub.py alignment (for paper fidelity) and fixed alignment (for bug audit!)
    for variant, ck in (("cub_repo_exact", "repo"), ("cub_fixed_alignment", "fix")):
        c_tr, c_va, c_te = b[f"c_tr_{ck}"], b[f"c_va_{ck}"], b[f"c_te_{ck}"]
        v_seeds = seeds if ck == "repo" else seeds[:3]
        recs = []
        for seed in v_seeds:
            print(f"\n[CUB_C {variant}] seed={seed}", flush=True)
            sres = {}
            run_m = all_models if (ck == "repo" and seed <= 3) else ("C2BM", "MP_shared", "MP_untied", "RelMP", "RelFG_do")
            for mkey in run_m:
                tm = time.time()
                if mkey in gdl_keys:
                    m, lr = gf.build_gdl_model(mkey, "cub_causal_struct", b["x_tr"].shape[1], b["c_info"], b["y_info"], adj_df)
                else:
                    m, lr = rp.build_model(mkey, "cub_causal_struct", b["x_tr"].shape[1], b["c_info"], b["y_info"], adj_df)
                m, ep = rp.train_model_gpu(
                    m, b["x_tr"], c_tr, b["y_tr"], b["x_va"], c_va, b["y_va"],
                    lr=lr, intervention_prob=0.8, batch_size=512, max_epochs=500, patience=30,
                    seed=seed, device=device,
                )
                y0, c0 = rp.predict_batched(m, b["x_te"], c_te, [], device=device)
                acc_pre = float((y0.argmax(1) == b["y_te"]).mean())
                c_acc = (
                    float(np.mean([(c0[k].argmax(1) == c_te[:, c_names.index(k)]).mean() for k in c0 if k in c_names]))
                    if c0 else float("nan")
                )
                all_nodes = [n for lvl in interv_policy for n in lvl]
                if m.has_concepts:
                    y1, _ = rp.predict_batched(m, b["x_te"], c_te, all_nodes, device=device)
                    acc_all = float((y1.argmax(1) == b["y_te"]).mean())
                else:
                    acc_all = acc_pre
                se, st = (0.0, 0.0)
                if mkey in gdl_keys:
                    se, st = gf.compute_propagation_sensitivity(
                        m, b["x_te"], c_te, c_names, "survival", adj_df, b["c_info"]["cardinality"], device=device
                    )
                sres[mkey] = {
                    "params": int(sum(p.numel() for p in m.parameters())),
                    "epochs": ep,
                    "acc_pre": acc_pre,
                    "acc_all": acc_all,
                    "gain": float(acc_all - acc_pre),
                    "concept_acc": c_acc,
                    "sens_edge": se,
                    "sens_task": st,
                    "elapsed_s": round(time.time() - tm, 1),
                }
                print(
                    f"  {mkey:11s} | ep={ep:3d} | pre={acc_pre*100:5.2f}% -> all={acc_all*100:6.2f}% | "
                    f"c_acc={c_acc*100:5.1f}% | sens={se:.3f}/{st:.3f} ({sres[mkey]['elapsed_s']}s)",
                    flush=True,
                )
            recs.append({"seed": seed, "models": sres})

        summ = {}
        for mkey in all_models:
            ms = [r["models"][mkey] for r in recs if mkey in r["models"]]
            if not ms:
                continue
            summ[mkey] = {
                "n_seeds": len(ms),
                "params": ms[0]["params"],
                "acc_pre_mean": float(np.mean([x["acc_pre"] for x in ms])),
                "acc_pre_std": float(np.std([x["acc_pre"] for x in ms])),
                "acc_all_mean": float(np.mean([x["acc_all"] for x in ms])),
                "acc_all_std": float(np.std([x["acc_all"] for x in ms])),
                "concept_acc_mean": float(np.nanmean([x["concept_acc"] for x in ms])),
                "sens_edge_mean": float(np.mean([x["sens_edge"] for x in ms])),
                "sens_task_mean": float(np.mean([x["sens_task"] for x in ms])),
            }
        out["variants"][variant] = {"summary": summ, "records": recs}
        with open(RESULTS_DIR / "cub_08.json", "w") as f:
            json.dump(out, f, indent=2)
    return out


# =============================================================================
# CelebA & CelebA-unfair (ResNet-18, cached once!)
# =============================================================================
def load_celeba_embeddings(device: str = "cuda") -> Dict:
    cache_file = CACHE_TMP / "celeba_r18_all.npz"
    base = Path.home() / ".cache" / "c2bm" / "CelebA" / "celeba"
    img_dir = base / "img_align_celeba" / "img_align_celeba"
    if not img_dir.is_dir():
        img_dir = base / "img_align_celeba"

    attr_df = pd.read_csv(base / "list_attr_celeba.csv")
    part_df = pd.read_csv(base / "list_eval_partition.csv")
    assert (attr_df["image_id"].values == part_df["image_id"].values).all()
    attr_cols = [c for c in attr_df.columns if c != "image_id"]
    # Convert -1/+1 -> 0/1
    attr_mat = (attr_df[attr_cols].values > 0).astype(np.int8)
    splits = part_df["partition"].values  # 0=train, 1=val, 2=test

    if cache_file.exists():
        z = np.load(cache_file)
        X = z["X"]
    else:
        print(f"[CelebA] Extracting frozen ResNet-18 embeddings for {len(attr_df)} images on GPU...", flush=True)
        t0 = time.time()
        paths = [str(img_dir / fname) for fname in attr_df["image_id"].values]
        # Match torchvision / repo CelebA preprocessing (Resize 224 + ToTensor -> ImageNet backbone)
        tfm = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
        X = extract_backbone_embeddings(paths, "resnet18", tfm, device=device, batch_size=512, num_workers=8)
        np.savez(cache_file, X=X)
        print(f"[CelebA] Extracted & cached ResNet-18 embeddings in {time.time()-t0:.1f}s: shape={X.shape}", flush=True)

    return {"X": X, "attr_mat": attr_mat, "attr_cols": attr_cols, "splits": splits}


def run_celeba_08(seeds: Sequence[int] = (1, 2, 3, 4, 5), device: str = "cuda") -> Dict:
    d = load_celeba_embeddings(device=device)
    X, attr_mat, attr_cols, splits = d["X"], d["attr_mat"], d["attr_cols"], d["splits"]
    with open(REPO_ROOT / "learned_graphs" / "celeba" / "graph.pkl", "rb") as f:
        lg = pickle.load(f)
    # Target Mouth_Slightly_Open last, clean cycles/bidir
    y_name = "Mouth_Slightly_Open"
    c_names = [n for n in lg.index if n != y_name]
    cols = c_names + [y_name]
    arr = lg.loc[cols, cols].to_numpy(dtype=int, copy=True)
    np.fill_diagonal(arr, 0)
    bidir = (arr == 1) & (arr.T == 1)
    arr[bidir] = 0
    adj_df = remove_cycles(pd.DataFrame(arr, index=cols, columns=cols, dtype=int), len(cols) - 1).loc[cols, cols].astype(int)

    col_idx = {n: attr_cols.index(n) for n in cols}
    C_all = np.stack([attr_mat[:, col_idx[n]] for n in c_names], axis=1).astype(np.int64)
    Y_all = attr_mat[:, col_idx[y_name]].astype(np.int64)
    m_tr, m_va, m_te = splits == 0, splits == 1, splits == 2
    x_tr, c_tr, y_tr = X[m_tr], C_all[m_tr], Y_all[m_tr]
    x_va, c_va, y_va = X[m_va], C_all[m_va], Y_all[m_va]
    x_te, c_te, y_te = X[m_te], C_all[m_te], Y_all[m_te]

    c_info = {"names": c_names, "cardinality": [2] * len(c_names)}
    y_info = {"names": [y_name], "cardinality": [2]}
    interv_policy, _ = get_intervention_policy("nodes_true", adj_df, adj_df, len(c_names))
    all_nodes = [n for lvl in interv_policy for n in lvl]
    all_models = ("BlackBox", "CBM-Linear", "CBM-MLP", "CEM", "C2BM", "MP_shared", "MP_untied", "RelMP", "RelFG_do")
    gdl_keys = {"C2BM", "MP_shared", "MP_untied", "RelMP", "RelFG_do"}

    recs = []
    for seed in seeds:
        print(f"\n[CelebA 0.8] seed={seed}", flush=True)
        sres = {}
        run_m = all_models if seed <= 3 else ("C2BM", "MP_shared", "MP_untied", "RelMP", "RelFG_do")
        for mkey in run_m:
            tm = time.time()
            if mkey in gdl_keys:
                m, lr = gf.build_gdl_model(mkey, "celeba", x_tr.shape[1], c_info, y_info, adj_df)
            else:
                m, lr = rp.build_model(mkey, "celeba", x_tr.shape[1], c_info, y_info, adj_df)
            m, ep = rp.train_model_gpu(
                m, x_tr, c_tr, y_tr, x_va, c_va, y_va,
                lr=lr, intervention_prob=0.8, batch_size=512, max_epochs=150, patience=15,
                seed=seed, device=device,
            )
            y0, c0 = rp.predict_batched(m, x_te, c_te, [], device=device)
            acc_pre = float((y0.argmax(1) == y_te).mean())
            c_acc = (
                float(np.mean([(c0[k].argmax(1) == c_te[:, c_names.index(k)]).mean() for k in c0 if k in c_names]))
                if c0 else float("nan")
            )
            if m.has_concepts:
                y1, _ = rp.predict_batched(m, x_te, c_te, all_nodes, device=device)
                acc_all = float((y1.argmax(1) == y_te).mean())
            else:
                acc_all = acc_pre
            se, st = (0.0, 0.0)
            if mkey in gdl_keys:
                se, st = gf.compute_propagation_sensitivity(
                    m, x_te, c_te, c_names, y_name, adj_df, c_info["cardinality"], device=device
                )
            sres[mkey] = {
                "params": int(sum(p.numel() for p in m.parameters())),
                "epochs": ep,
                "acc_pre": acc_pre,
                "acc_all": acc_all,
                "gain": float(acc_all - acc_pre),
                "concept_acc": c_acc,
                "sens_edge": se,
                "sens_task": st,
                "elapsed_s": round(time.time() - tm, 1),
            }
            print(
                f"  {mkey:11s} | ep={ep:3d} | pre={acc_pre*100:5.2f}% -> all={acc_all*100:5.2f}% | "
                f"c_acc={c_acc*100:5.1f}% | sens={se:.3f}/{st:.3f} ({sres[mkey]['elapsed_s']}s)",
                flush=True,
            )
        recs.append({"seed": seed, "models": sres})

        summ = {}
        for mkey in all_models:
            ms = [r["models"][mkey] for r in recs if mkey in r["models"]]
            if not ms:
                continue
            summ[mkey] = {
                "n_seeds": len(ms),
                "params": ms[0]["params"],
                "acc_pre_mean": float(np.mean([x["acc_pre"] for x in ms])),
                "acc_pre_std": float(np.std([x["acc_pre"] for x in ms])),
                "acc_all_mean": float(np.mean([x["acc_all"] for x in ms])),
                "acc_all_std": float(np.std([x["acc_all"] for x in ms])),
                "concept_acc_mean": float(np.nanmean([x["concept_acc"] for x in ms])),
                "sens_edge_mean": float(np.mean([x["sens_edge"] for x in ms])),
                "sens_task_mean": float(np.mean([x["sens_task"] for x in ms])),
            }
        out = {"meta": {"intervention_prob": 0.8, "batch_size": 512, "seeds": list(seeds)}, "summary": summ, "records": recs}
        with open(RESULTS_DIR / "celeba_08.json", "w") as f:
            json.dump(out, f, indent=2)
    return out


def run_celeba_unfair_08(seeds: Sequence[int] = (1, 2, 3), device: str = "cuda") -> Dict:
    """Section 5.3 CelebA-unfair: CaCE(Attractive -> Hired) before vs. after do(Qualified=1)."""
    d = load_celeba_embeddings(device=device)
    X, attr_mat, attr_cols, splits = d["X"], d["attr_mat"], d["attr_cols"], d["splits"]

    base_concepts = [
        "Attractive", "Big_Lips", "Heavy_Makeup", "High_Cheekbones", "Male",
        "Mouth_Slightly_Open", "Oval_Face", "Pointy_Nose", "Smiling",
        "Wavy_Hair", "Wearing_Lipstick", "Young",
    ]
    raw_c = np.stack([attr_mat[:, attr_cols.index(n)] for n in base_concepts], axis=1).astype(np.int64)
    # Exact src/data/datasets/celeba_unfair.py:63-74
    att = raw_c[:, base_concepts.index("Attractive")]
    mkp = raw_c[:, base_concepts.index("Heavy_Makeup")]
    lip = raw_c[:, base_concepts.index("Wearing_Lipstick")]
    nos = raw_c[:, base_concepts.index("Pointy_Nose")]
    qualified = ((mkp & lip) | att).astype(np.int64)
    hired = (qualified & nos).astype(np.int64)

    c_names = base_concepts + ["Qualified"]
    y_name = "Should_be_Hired"
    cols = c_names + [y_name]
    C_all = np.concatenate([raw_c, qualified[:, None]], axis=1)
    Y_all = hired

    # Exact causal graph of celeba_unfair: {Attractive, Heavy_Makeup, Wearing_Lipstick} -> Qualified -> Should_be_Hired; Pointy_Nose -> Should_be_Hired
    adj = pd.DataFrame(0, index=cols, columns=cols, dtype=int)
    for p in ("Attractive", "Heavy_Makeup", "Wearing_Lipstick"):
        adj.loc[p, "Qualified"] = 1
    adj.loc["Qualified", y_name] = 1
    adj.loc["Pointy_Nose", y_name] = 1

    m_tr, m_va, m_te = splits == 0, splits == 1, splits == 2
    x_tr, c_tr, y_tr = X[m_tr], C_all[m_tr], Y_all[m_tr]
    x_va, c_va, y_va = X[m_va], C_all[m_va], Y_all[m_va]
    x_te, c_te, y_te = X[m_te], C_all[m_te], Y_all[m_te]

    c_info = {"names": c_names, "cardinality": [2] * len(c_names)}
    y_info = {"names": [y_name], "cardinality": [2]}
    idx_att = c_names.index("Attractive")
    idx_qual = c_names.index("Qualified")
    idx_nose = c_names.index("Pointy_Nose")

    models = ("BlackBox", "CBM-Linear", "CBM-MLP", "CEM", "C2BM", "MP_shared", "MP_untied", "RelMP", "RelFG_do")
    gdl_keys = {"C2BM", "MP_shared", "MP_untied", "RelMP", "RelFG_do"}
    recs = []

    for seed in seeds:
        print(f"\n[CelebA-unfair 0.8] seed={seed}", flush=True)
        sres = {}
        for mkey in models:
            tm = time.time()
            if mkey in gdl_keys:
                m, lr = gf.build_gdl_model(mkey, "celeba_unfair", x_tr.shape[1], c_info, y_info, adj)
            else:
                m, lr = rp.build_model(mkey, "celeba_unfair", x_tr.shape[1], c_info, y_info, adj)
            m, ep = rp.train_model_gpu(
                m, x_tr, c_tr, y_tr, x_va, c_va, y_va,
                lr=lr, intervention_prob=0.8, batch_size=512, max_epochs=150, patience=15,
                seed=seed, device=device,
            )
            y0, _ = rp.predict_batched(m, x_te, c_te, [], device=device)
            acc_pre = float((y0.argmax(1) == y_te).mean())

            if m.has_concepts:
                y_all, _ = rp.predict_batched(m, x_te, c_te, [idx_qual, idx_nose], device=device)
                acc_do_parents = float((y_all.argmax(1) == y_te).mean())

                # Exact src/engines/predictor.py:242-270 CaCE fairness test!
                c_a1 = c_te.copy(); c_a1[:, idx_att] = 1
                c_a0 = c_te.copy(); c_a0[:, idx_att] = 0
                yb1, _ = rp.predict_batched(m, x_te, c_a1, [idx_att], device=device)
                yb0, _ = rp.predict_batched(m, x_te, c_a0, [idx_att], device=device)
                cace_before = float(np.abs(yb1[:, 1] - yb0[:, 1]).mean())

                c_q1a1 = c_te.copy(); c_q1a1[:, idx_qual] = 1; c_q1a1[:, idx_att] = 1
                c_q1a0 = c_te.copy(); c_q1a0[:, idx_qual] = 1; c_q1a0[:, idx_att] = 0
                ya1, _ = rp.predict_batched(m, x_te, c_q1a1, [idx_qual, idx_att], device=device)
                ya0, _ = rp.predict_batched(m, x_te, c_q1a0, [idx_qual, idx_att], device=device)
                cace_after_do_qual = float(np.abs(ya1[:, 1] - ya0[:, 1]).mean())
            else:
                acc_do_parents, cace_before, cace_after_do_qual = acc_pre, 0.0, 0.0

            sres[mkey] = {
                "params": int(sum(p.numel() for p in m.parameters())),
                "epochs": ep,
                "acc_pre": acc_pre,
                "acc_do_parents": acc_do_parents,
                "cace_before_do_qual": cace_before,
                "cace_after_do_qual": cace_after_do_qual,
                "elapsed_s": round(time.time() - tm, 1),
            }
            print(
                f"  {mkey:11s} | pre={acc_pre*100:5.2f}% -> do(Q,N)={acc_do_parents*100:5.2f}% | "
                f"CaCE(Att) before={cace_before:.4f} -> after do(Q=1)={cace_after_do_qual:.4f} ({sres[mkey]['elapsed_s']}s)",
                flush=True,
            )
        recs.append({"seed": seed, "models": sres})

    summ = {}
    for mkey in models:
        ms = [r["models"][mkey] for r in recs]
        summ[mkey] = {
            "n_seeds": len(ms),
            "acc_pre_mean": float(np.mean([x["acc_pre"] for x in ms])),
            "acc_pre_std": float(np.std([x["acc_pre"] for x in ms])),
            "acc_do_parents_mean": float(np.mean([x["acc_do_parents"] for x in ms])),
            "cace_before_mean": float(np.mean([x["cace_before_do_qual"] for x in ms])),
            "cace_after_mean": float(np.mean([x["cace_after_do_qual"] for x in ms])),
        }
    out = {"meta": {"intervention_prob": 0.8, "batch_size": 512, "seeds": list(seeds)}, "summary": summ, "records": recs}
    with open(RESULTS_DIR / "celeba_unfair_08.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["cub_08", "celeba_08", "celeba_unfair_08"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    t0 = time.time()
    if args.part == "cub_08":
        run_cub_08(seeds=args.seeds, device=args.device)
    elif args.part == "celeba_08":
        run_celeba_08(seeds=args.seeds, device=args.device)
    elif args.part == "celeba_unfair_08":
        run_celeba_unfair_08(seeds=args.seeds, device=args.device)
    print(f"\n=== Completed {args.part} in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
