"""Hypergraph Node Injection Attack (HNIA) evaluation.

This script implements the propagation-guided node injection attack described in
``attack_design.md``.  Given a pretrained model path, it attacks each test node
independently under the budgets (b_n, b_e1, b_e2) and reports:

* clean accuracy of the smoothed classifier (majority vote under the smoothing
  distribution, same setup as ``main.py``),
* empirical full-test accuracy after the attack,
* attack success rate (ASR) over clean-correct targets,
* deterministic/base-classifier variants of the above as references.

The interface and dataset/model arguments are kept compatible with
``main.py`` / ``attack.py`` so that a model trained by ``main.py`` can be
loaded directly.
"""

import argparse
import os
import time
import pickle
import csv
from datetime import datetime

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm
from dhg import Hypergraph
from dhg.random import set_seed

from models import (
    _smoothing_with_HGNN_efficient,
    SmoothHGNN,
    SmoothHGCN,
    SmoothHNHN,
    SmoothUniSAGE,
    SmoothUniGAT,
    SmoothUniGIN,
    SmoothHGNNP,
    SmoothAllSet,
    SmoothDecoupledHypergraphNet,
    MLP,
)
from utils import (
    build_structure,
    get_data_features,
    get_data_splits,
    get_dataset,
)

# Stable CPU BLAS threading for reproducible inference.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# Utility helpers (kept compatible with main.py / attack.py)
# ---------------------------------------------------------------------------


def format_hparam(value):
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, float):
        text = f"{value:.6g}"
        return text.replace("-", "m").replace(".", "p")
    return str(value)


def resolve_dataset_hparams(args):
    native_hypergraph_datasets = {
        "Cooking200",
        "CoauthorshipCora",
        "CoauthorshipDBLP",
        "HouseCommittees",
        "News20",
        "YelpRestaurant",
        "Yelp3k",
        "IMDB4k",
        "TrivagoClicks",
        "OGBNArxiv",
        "OGBNProducts",
    }
    dataset_knn_defaults = {
        "CocitationCora": 8,
        "CocitationPubmed": 10,
    }
    if args.dataset in native_hypergraph_datasets:
        args.as_hyper = True
        args.use_feature_knn = False
        args.knn_k = None
        return args
    if args.use_feature_knn and args.knn_k is None:
        args.knn_k = dataset_knn_defaults.get(args.dataset, 2)
    return args


def build_model_path(args):
    """Reconstruct the pretrained model path used by ``main.py``."""
    primary_spec = (
        f"{args.dataset}_{args.model}/"
        f"p_mode={args.p_mode}_"
        f"h={args.hidden}_"
        f"pn={format_hparam(args.pn)}_"
        f"pe={format_hparam(args.pe)}_"
        f"seed={args.seed}"
    )
    secondary_spec_parts = [
        f"hyper{int(args.as_hyper)}",
        f"fknn{int(args.use_feature_knn)}",
        f"knn={args.knn_k if args.use_feature_knn else 0}",
        f"drop={format_hparam(args.drop)}",
        f"lr={format_hparam(args.lr)}",
        f"wd={format_hparam(args.wd)}",
        f"crit{args.criterion}",
    ]
    if args.model == "HGNNP":
        secondary_spec_parts.extend([
            f"bn{format_hparam(args.use_bn)}",
            f"layers={args.num_layers}",
            f"resid={format_hparam(args.residual_rate)}",
        ])
    elif args.model in {"HNHN", "UniSAGE", "UniGAT", "UniGIN"}:
        secondary_spec_parts.append(f"bn{format_hparam(args.use_bn)}")
    elif args.model == "AllSet":
        secondary_spec_parts.extend([
            f"bn{format_hparam(args.use_bn)}",
            f"layers={args.num_layers}",
        ])
    elif args.model == "MLP":
        secondary_spec_parts.append(f"layers{args.num_layers}")
    elif args.model == "DHP":
        secondary_spec_parts.extend([
            f"layers{args.num_layers}",
            f"alpha{format_hparam(args.teleport_alpha)}",
        ])
    if args.model == "UniGAT":
        secondary_spec_parts.append(f"heads{args.unigat_num_heads}")
    secondary_spec = "_".join(secondary_spec_parts)
    model_dir = os.path.join(args.model_dir, primary_spec, secondary_spec)
    return os.path.join(model_dir, "model.pth")


def build_model(args, in_dim, num_classes):
    """Instantiate the model architecture selected by ``args.model``."""
    if args.model == "HGNN":
        model = SmoothHGNN(in_dim, args.hidden, num_classes, args.drop, args.device)
    elif args.model == "HyperGCN":
        model = SmoothHGCN(in_dim, args.hidden, num_classes, args.device)
    elif args.model == "HNHN":
        model = SmoothHNHN(in_dim, args.hidden, num_classes, args.use_bn, args.drop, args.device)
    elif args.model == "UniSAGE":
        model = SmoothUniSAGE(in_dim, args.hidden, num_classes, args.use_bn, args.drop, args.device)
    elif args.model == "UniGAT":
        model = SmoothUniGAT(
            in_dim, args.hidden, num_classes, args.unigat_num_heads,
            args.use_bn, args.drop, args.device
        )
    elif args.model == "UniGIN":
        model = SmoothUniGIN(in_dim, args.hidden, num_classes, args.use_bn, args.drop, args.device)
    elif args.model == "HGNNP":
        model = SmoothHGNNP(
            in_dim, args.hidden, num_classes, args.num_layers, args.use_bn,
            args.drop, args.residual_rate, args.device, bias=True
        )
    elif args.model == "AllSet":
        model = SmoothAllSet(in_dim, args.hidden, num_classes, args.num_layers, args.use_bn, args.drop, args.device)
    elif args.model == "MLP":
        raise ValueError("MLP does not use hypergraph structure; node injection attacks are not applicable.")
    elif args.model == "DHP":
        model = SmoothDecoupledHypergraphNet(
            in_dim, args.hidden, num_classes, args.num_layers, args.drop,
            args.teleport_alpha, args.device
        )
    else:
        raise ValueError(f"Unknown model: {args.model}")
    return model


def evaluate_smoothed_accuracy(model, X, hg, labels, test_mask, n_smoothing, pn, pe, p_mode):
    """Run ``model.smoothed_predict`` and return test-set accuracy."""
    model.eval()
    with torch.no_grad():
        top2, _, _ = model.smoothed_predict(X, hg, n_smoothing, pn, pe, p_mode)
    idx_test = test_mask.cpu().numpy()
    preds_test = top2[idx_test, 0]
    labels_test = labels[test_mask].cpu().numpy()
    correct = (preds_test == labels_test)
    return float(correct.mean()), correct, preds_test


def _smoothed_prediction_for_target(model, X, hg, target, n_smoothing, pn, pe, p_mode, num_classes):
    """Majority-vote smoothed prediction for a single target node on ``hg``."""
    model.eval()
    votes = np.zeros(num_classes, dtype=int)
    with torch.no_grad():
        for _ in range(n_smoothing):
            logit = model.forward_perturb(X, hg, pn, pe, p_mode)[target]
            votes[int(logit.argmax().item())] += 1
    return int(votes.argmax())


# ---------------------------------------------------------------------------
# HNIA core
# ---------------------------------------------------------------------------


def _propagation_relevance(target, hg, num_prop_blocks):
    """Return a_v(u) = sum_{l=0}^{L-1} (P^l)_{v,u} for standard HGNN smoothing."""
    num_v = hg.num_v
    device = hg.device
    r = torch.zeros(num_v, 1, dtype=torch.float32, device=device)
    r[target] = 1.0
    acc = r.clone()
    for _ in range(num_prop_blocks):
        r = _smoothing_with_HGNN_efficient(hg, r)
        acc += r
    return acc.squeeze().cpu().numpy()


def _select_existing_hyperedges(target, hg, n_inj, b_e1, num_prop_blocks):
    """Score existing hyperedges and return the indices of selected ones."""
    if b_e1 <= 0 or hg.num_e == 0:
        return np.array([], dtype=int)

    a = _propagation_relevance(target, hg, num_prop_blocks)
    edge_list, weights = hg.e
    degrees = np.array(hg.deg_v, dtype=float)

    scores = []
    for idx, nodes in enumerate(edge_list):
        if len(nodes) == 0:
            scores.append(-1.0)
            continue
        we = float(weights[idx])
        denom = np.sqrt(degrees[list(nodes)] + we + 1e-12)
        sum_term = np.sum(a[list(nodes)] / denom)
        score = we / (len(nodes) + n_inj) * sum_term
        scores.append(score)
    scores = np.array(scores)

    pos_mask = scores > 0
    pos_indices = np.where(pos_mask)[0]
    if len(pos_indices) == 0:
        return np.array([], dtype=int)

    # Sort by -score, then by edge id ascending (deterministic).
    order = np.lexsort((pos_indices, -scores[pos_indices]))
    pos_indices = pos_indices[order]
    return pos_indices[: min(b_e1, len(pos_indices))]


def _compute_support_size(hg):
    """s_normal = clamped ceil(median non-empty hyperedge size)."""
    edge_list, _ = hg.e
    sizes = [len(e) for e in edge_list if len(e) > 0]
    if not sizes:
        return 1
    s = int(np.ceil(np.median(sizes)))
    s = max(1, min(hg.num_v, s))
    return s


def _select_support_nodes(target, hg, clean_logits, y_ref, b_e2, support_size):
    """Return a list of support-node tuples, one per new hyperedge."""
    if b_e2 <= 0:
        return []

    N = hg.num_v
    probs = torch.softmax(clean_logits, dim=1).cpu().numpy()
    preds = clean_logits.argmax(dim=1).cpu().numpy()

    # Competitive class (fixed, from clean logits).
    logits_target = clean_logits[target].cpu().numpy()
    c_star = int(np.argmax(np.concatenate([logits_target[:y_ref], logits_target[y_ref + 1:]])))
    if c_star >= y_ref:
        c_star += 1

    degrees = np.array(hg.deg_v, dtype=float)
    candidates = np.array([u for u in range(N) if u != target], dtype=int)

    is_pred_cstar = (preds[candidates] == c_star).astype(float)
    R = probs[candidates, c_star] / np.sqrt(degrees[candidates] + 1.0 + 1e-12)
    # Primary: is_pred_cstar desc, secondary: R desc, tertiary: node id asc.
    order = np.lexsort((candidates, -R, -is_pred_cstar))
    sorted_candidates = candidates[order]

    k = support_size - 1
    support_sets = []
    if k <= 0:
        if b_e2 > 0:
            support_sets.append(())
        return support_sets

    used = set()
    for _ in range(b_e2):
        U = []
        for u in sorted_candidates:
            if u not in used:
                U.append(u)
                if len(U) == k:
                    break
        if not U:
            break
        support_sets.append(tuple(U))
        used.update(U)
    return support_sets


def _initialize_malicious_features(
    X, labels, preds_clean, probs_clean, c_star, target, n_inj, train_mask
):
    """Initialize malicious node features from class-c* samples."""
    N, F = X.shape
    X = X.cpu()

    order = []
    # 1) accessible training samples whose true label is c_star
    if train_mask is not None:
        train_idx = train_mask.cpu().numpy()
        cstar_train_local = np.where(labels[train_idx].cpu().numpy() == c_star)[0]
        order.extend(train_idx[cstar_train_local].tolist())

    # 2) clean-prediction c* samples (highest confidence first)
    pred_cstar = np.where(preds_clean == c_star)[0]
    pred_cstar = np.setdiff1d(pred_cstar, np.array(order + [target], dtype=int), assume_unique=True)
    conf = probs_clean[pred_cstar, c_star]
    pred_cstar = pred_cstar[np.argsort(-conf, kind="mergesort")]
    order.extend(pred_cstar.tolist())

    # 3) remaining nodes sorted by p(c*|u)
    others = np.setdiff1d(np.arange(N), np.array(order + [target], dtype=int), assume_unique=True)
    conf2 = probs_clean[others, c_star]
    others = others[np.argsort(-conf2, kind="mergesort")]
    order.extend(others.tolist())

    if len(order) == 0:
        # Fallback: random standard-normal (will be clipped later).
        return torch.randn(n_inj, F, dtype=X.dtype)

    if len(order) >= n_inj:
        selected = order[:n_inj]
    else:
        repeats = (n_inj // len(order)) + 1
        selected = (order * repeats)[:n_inj]
    return X[selected].clone()


def _build_attacked_structure(clean_hg, target, injected_ids, modified_edge_indices, support_sets):
    """Assemble a new Hypergraph with injected nodes and modified/new hyperedges."""
    N = clean_hg.num_v
    n_inj = len(injected_ids)
    new_num_v = N + n_inj

    edge_list, weights = clean_hg.e
    modified_set = set(int(i) for i in modified_edge_indices)

    add_edges = []
    add_weights = []

    for idx, nodes in enumerate(edge_list):
        if idx in modified_set:
            nodes = tuple(sorted(set(nodes) | set(injected_ids)))
        else:
            nodes = tuple(nodes)
        add_edges.append(nodes)
        add_weights.append(float(weights[idx]))

    for support in support_sets:
        nodes = tuple(sorted({target} | set(support) | set(injected_ids)))
        add_edges.append(nodes)
        add_weights.append(1.0)

    new_hg = Hypergraph(new_num_v)
    if add_edges:
        new_hg.add_hyperedges(add_edges, e_weight=add_weights, merge_op="sum")
    return new_hg


def _project_features(X_inj, feat_min, feat_max):
    """Project continuous malicious features to the feasible box."""
    if feat_min is not None and feat_max is not None:
        X_inj = torch.clamp(X_inj, min=feat_min, max=feat_max)
    return X_inj


def attack_target(
    model,
    clean_hg,
    X,
    labels,
    target,
    b_n,
    b_e1,
    b_e2,
    num_prop_blocks,
    support_size,
    feature_spec,
    config,
    use_true_label=False,
    train_mask=None,
    clean_logits=None,
):
    """Generate an independent HNIA perturbation for a single target node.

    Returns a dict with the attacked structure, attacked features, and metadata.
    If the budget cannot produce any modification, the unperturbed clean inputs
    are returned.
    """
    N, F = X.shape
    device = X.device

    # ------------------------------------------------------------------
    # 0. Budget sanity check and clean predictions
    # ------------------------------------------------------------------
    if b_n <= 0 or (b_e1 <= 0 and b_e2 <= 0):
        return {
            "attacked_hg": clean_hg.clone(),
            "attacked_features": X.clone(),
            "injected_ids": [],
            "modified_edge_indices": [],
            "new_hyperedge_supports": [],
            "y_ref": None,
            "c_star": None,
            "best_margin": None,
            "status": "skipped_zero_budget",
        }

    if clean_logits is None:
        model.eval()
        with torch.no_grad():
            clean_logits = model(X, clean_hg)

    preds_clean = clean_logits.argmax(dim=1).cpu().numpy()
    probs_clean = torch.softmax(clean_logits, dim=1).cpu().numpy()
    labels_arr = labels.cpu().numpy() if labels is not None else None

    y_ref = int(labels_arr[target]) if use_true_label and labels_arr is not None else int(preds_clean[target])

    logits_target = clean_logits[target].cpu().numpy()
    c_star = int(np.argmax(np.concatenate([logits_target[:y_ref], logits_target[y_ref + 1:]])))
    if c_star >= y_ref:
        c_star += 1

    # ------------------------------------------------------------------
    # 1. Structure selection
    # ------------------------------------------------------------------
    modified_edge_indices = _select_existing_hyperedges(
        target, clean_hg, b_n, b_e1, num_prop_blocks
    )
    if support_size is None:
        support_size = _compute_support_size(clean_hg)
    support_sets = _select_support_nodes(
        target, clean_hg, clean_logits, y_ref, b_e2, support_size
    )

    if len(modified_edge_indices) == 0 and len(support_sets) == 0:
        return {
            "attacked_hg": clean_hg.clone(),
            "attacked_features": X.clone(),
            "injected_ids": [],
            "modified_edge_indices": [],
            "new_hyperedge_supports": [],
            "y_ref": y_ref,
            "c_star": c_star,
            "best_margin": None,
            "status": "skipped_no_structure",
        }

    injected_ids = list(range(N, N + b_n))

    # ------------------------------------------------------------------
    # 2. Assemble the attacked hypergraph
    # ------------------------------------------------------------------
    attacked_hg = _build_attacked_structure(
        clean_hg, target, injected_ids, modified_edge_indices, support_sets
    )
    attacked_hg = attacked_hg.to(device)

    # ------------------------------------------------------------------
    # 3. Initialize malicious features
    # ------------------------------------------------------------------
    feat_type = feature_spec.get("type", "continuous")
    feat_min = feature_spec.get("min", None)
    feat_max = feature_spec.get("max", None)

    if feat_type != "continuous":
        raise NotImplementedError(
            f"Feature type '{feat_type}' is not implemented in this version; "
            "only continuous features are supported."
        )

    X_inj = _initialize_malicious_features(
        X, labels, preds_clean, probs_clean, c_star, target, b_n, train_mask
    ).to(device)
    X_inj = _project_features(X_inj, feat_min, feat_max)

    X_attacked = torch.cat([X.clone(), X_inj], dim=0)

    # ------------------------------------------------------------------
    # 4. Gradient-based feature optimization (fixed structure)
    # ------------------------------------------------------------------
    steps = config.get("steps", 100)
    lr = config.get("lr", 1e-2)

    was_training = model.training
    model.eval()
    param_grad_states = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    X_inj_opt = X_attacked[N:].clone().detach().requires_grad_(True)
    optimizer = optim.Adam([X_inj_opt], lr=lr)

    best_margin = -float("inf")
    best_X_inj = X_inj_opt.clone().detach()
    fixed_X = X_attacked[:N].clone().detach()

    for _ in range(steps):
        optimizer.zero_grad()
        X_full = torch.cat([fixed_X, X_inj_opt], dim=0)
        logits = model(X_full, attacked_hg)[target]

        ref_logit = logits[y_ref]
        other_logits = torch.cat([logits[:y_ref], logits[y_ref + 1:]])
        margin = other_logits.max() - ref_logit
        loss = -margin
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            X_inj_opt.copy_(_project_features(X_inj_opt, feat_min, feat_max))
            # Re-evaluate on the clipped features to track the best legal state.
            X_full_eval = torch.cat([fixed_X, X_inj_opt], dim=0)
            logits_eval = model(X_full_eval, attacked_hg)[target]
            ref = logits_eval[y_ref]
            other = torch.cat([logits_eval[:y_ref], logits_eval[y_ref + 1:]])
            margin_eval = (other.max() - ref).item()
            if margin_eval > best_margin:
                best_margin = margin_eval
                best_X_inj = X_inj_opt.clone().detach()

    X_attacked[N:] = best_X_inj

    # Restore model state.
    for p, state in zip(model.parameters(), param_grad_states):
        p.requires_grad_(state)
    if was_training:
        model.train()
    else:
        model.eval()

    return {
        "attacked_hg": attacked_hg,
        "attacked_features": X_attacked,
        "injected_ids": injected_ids,
        "modified_edge_indices": modified_edge_indices.tolist(),
        "new_hyperedge_supports": support_sets,
        "y_ref": y_ref,
        "c_star": c_star,
        "best_margin": float(best_margin),
        "status": "ok",
    }


# ---------------------------------------------------------------------------
# Result persistence
# ---------------------------------------------------------------------------


def save_hnia_results(
    output_dir,
    summary,
    per_target_records,
    args,
):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # pickle
    pkl_path = os.path.join(output_dir, "hnia_result.pkl")
    with open(pkl_path, "wb") as handle:
        pickle.dump({"summary": summary, "records": per_target_records}, handle)
    print(f"Save result to {pkl_path}")

    # summary CSV
    csv_path = os.path.join(output_dir, "hnia_result.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
    print(f"Save result to {csv_path}")

    # human-readable text
    txt_path = os.path.join(output_dir, "hnia_result.txt")
    with open(txt_path, "w") as f:
        f.write("HNIA evaluation result\n")
        f.write("=" * 50 + "\n")
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")
        f.write("\n[per_target_records]\n")
        if per_target_records:
            f.write(", ".join(per_target_records[0].keys()) + "\n")
            for r in per_target_records:
                f.write(", ".join(str(r[k]) for k in per_target_records[0].keys()) + "\n")
    print(f"Save result to {txt_path}")

    # per-target CSV
    if per_target_records:
        pt_csv = os.path.join(output_dir, "hnia_per_target.csv")
        with open(pt_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_target_records[0].keys()))
            writer.writeheader()
            writer.writerows(per_target_records)
        print(f"Save per-target result to {pt_csv}")


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------


def main(args):
    # Device
    if torch.cuda.is_available():
        args.device = torch.device(f"cuda:{args.gpuID}")
        print(f"---using GPU---cuda:{args.gpuID}----")
    else:
        print("---using CPU---")
        args.device = torch.device("cpu")

    set_seed(args.seed)
    args = resolve_dataset_hparams(args)

    # Load data
    data = get_dataset(args.dataset, args.data_root)
    X = get_data_features(data)

    # Feature normalization (must match main.py).
    if args.dataset in {"TrivagoClicks", "IMDB4k", "OGBNArxiv", "CoauthorshipCora"}:
        feat_mean = X.mean(dim=0)
        feat_std = X.std(dim=0)
        X = (X - feat_mean) / (feat_std + 1e-8)
        print(
            f"Applied z-score normalization to {args.dataset} features "
            f"(mean={feat_mean.mean().item():.6f}, std={feat_std.mean().item():.6f})."
        )

    labels = data["labels"]
    train_mask, val_mask, test_mask = get_data_splits(data, labels, args.seed, args.n_per_class)

    # Build / load hypergraph structure
    structure_spec = f"hyper{int(args.as_hyper)}_knn{args.knn_k if args.use_feature_knn else 0}"
    struct_file = os.path.join(args.data_root, f"{args.dataset}_structure_{structure_spec}.pt")
    if os.path.exists(struct_file):
        print(f"Loading pre-saved structure from {struct_file}...")
        struct = torch.load(struct_file)
        is_hyper = isinstance(struct, Hypergraph)
    else:
        print("Building structure...")
        struct, is_hyper = build_structure(
            data, args.dataset,
            as_hyper=args.as_hyper,
            use_feature_knn=args.use_feature_knn,
            knn_k=args.knn_k,
            feat_tensor=X,
        )
        try:
            torch.save(struct, struct_file)
            print(f"Saved structure to {struct_file}.")
        except Exception as e:
            print(f"Failed to save structure cache: {e}")

    assert isinstance(struct, Hypergraph), "Currently, we support hypergraph only."
    num_hyperedges = len(struct.state_dict["raw_groups"]["main"])
    num_nodes = X.shape[0]

    # Smoothing-parameter validation
    if args.p_mode == "n":
        if not (float(args.pn).is_integer() and float(args.pe).is_integer()):
            raise ValueError(f'p_mode="n" requires integer pn and pe, got {args.pn} and {args.pe}.')
        args.pn = int(args.pn)
        args.pe = int(args.pe)
        if not (0 <= args.pn <= num_nodes):
            raise ValueError(f'p_mode="n": pn must be in [0, {num_nodes}], got {args.pn}.')
        if not (0 <= args.pe <= num_hyperedges):
            raise ValueError(f'p_mode="n": pe must be in [0, {num_hyperedges}], got {args.pe}.')
    elif args.p_mode == "p":
        if not (0 < args.pn <= 1):
            raise ValueError(f'p_mode="p": pn must be in (0, 1], got {args.pn}.')
        if not (0 < args.pe <= 1):
            raise ValueError(f'p_mode="p": pe must be in (0, 1], got {args.pe}.')
    else:
        raise ValueError(f"Unknown p_mode: {args.p_mode!r}, expected 'n' or 'p'.")

    print(f"数据集 {args.dataset} 加载成功！类型：{'超图' if is_hyper else '图'}")
    print(f"特征维度: {tuple(X.shape)}, 类别数: {int(labels.max().item()) + 1}\n")

    in_dim = X.shape[1]
    num_classes = int(labels.max().item()) + 1

    # Resolve model path
    model_path = args.model_path
    if model_path is None:
        model_path = build_model_path(args)
    if os.path.isdir(model_path):
        model_path = os.path.join(model_path, "model.pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Pretrained model not found at {model_path}")

    # Build model and load weights
    model = build_model(args, in_dim, num_classes)
    X, labels = X.to(args.device), labels.to(args.device)
    struct = struct.to(args.device)
    model = model.to(args.device)
    model.load_state_dict(torch.load(model_path, map_location=args.device))
    print(f"Loaded pretrained model from {model_path}")

    # Output directory
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = os.path.join(
            "./results_hnia",
            f"{args.dataset}_{args.model}",
            f"bn{args.b_n}_be1{args.b_e1}_be2{args.b_e2}",
            datetime.now().strftime("%Y%m%d_%H%M%S"),
        )
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # ------------------------------------------------------------------
    # Clean accuracy
    #
    # For a smoothed model the relevant "clean" accuracy is the majority-vote
    # accuracy of the smoothed classifier under the evaluation smoothing
    # distribution.  The deterministic/base classifier on the full graph is kept
    # only as a reference; attack success and empirical accuracy are reported
    # w.r.t. the smoothed classifier when smoothing is enabled.
    # ------------------------------------------------------------------
    print("\nEvaluating clean accuracy...")
    clean_smoothed_acc = None
    clean_smoothed_correct = None
    clean_smoothed_preds_test = None
    if not args.skip_smoothed_eval:
        tic = time.time()
        clean_smoothed_acc, clean_smoothed_correct, clean_smoothed_preds_test = evaluate_smoothed_accuracy(
            model, X, struct, labels, test_mask, args.n_smoothing, args.pn, args.pe, args.p_mode
        )
        toc = time.time()
        print(f"Clean smoothed acc: {clean_smoothed_acc:.6f} (time: {toc - tic:.2f}s)")
    else:
        print("Skipping smoothed clean accuracy evaluation (--skip_smoothed_eval).")

    model.eval()
    with torch.no_grad():
        clean_logits = model(X, struct)
    clean_logits_np = clean_logits.cpu().numpy()
    clean_preds = clean_logits.argmax(dim=1).cpu().numpy()
    labels_np = labels.cpu().numpy()

    full_test_idx = test_mask.cpu().numpy()
    if full_test_idx.dtype == bool:
        full_test_idx = np.where(full_test_idx)[0]
    test_index_map = {int(node): i for i, node in enumerate(full_test_idx)}

    clean_det_correct = (clean_preds[full_test_idx] == labels_np[full_test_idx])
    clean_det_acc = float(clean_det_correct.mean())
    print(f"Clean base (deterministic) acc: {clean_det_acc:.6f}")

    # Primary filter / success definition uses the smoothed classifier when available.
    if not args.skip_smoothed_eval:
        clean_filter_correct = clean_smoothed_correct
        clean_filter_preds_test = clean_smoothed_preds_test
    else:
        clean_filter_correct = clean_det_correct
        clean_filter_preds_test = clean_preds[full_test_idx]

    test_idx = full_test_idx
    if not args.attack_all_test_nodes:
        test_idx = full_test_idx[clean_filter_correct]
        print(
            f"Filtering to {len(test_idx)} clean-correct target(s) "
            f"({clean_filter_correct.sum()} / {len(clean_filter_correct)})."
        )

    # Feature constraints (continuous box from training features).
    if train_mask is not None:
        train_idx = train_mask.cpu().numpy()
        if train_idx.dtype == bool:
            train_idx = np.where(train_idx)[0]
    else:
        train_idx = np.arange(num_nodes)
    feat_min = X[train_idx].min(dim=0)[0].detach()
    feat_max = X[train_idx].max(dim=0)[0].detach()
    feature_spec = {
        "type": "continuous",
        "min": feat_min,
        "max": feat_max,
    }

    num_prop_blocks = args.num_prop_blocks if args.num_prop_blocks is not None else args.num_layers
    attack_config = {
        "steps": args.attack_steps,
        "lr": args.attack_lr,
    }

    # Optional target subset
    targets = test_idx.tolist()
    if args.num_targets is not None and args.num_targets < len(targets):
        targets = targets[: args.num_targets]
    print(f"\nAttacking {len(targets)} target(s) with budgets "
          f"b_n={args.b_n}, b_e1={args.b_e1}, b_e2={args.b_e2}")

    # ------------------------------------------------------------------
    # Per-target attack loop
    # ------------------------------------------------------------------
    attacked_preds = np.empty(len(targets), dtype=int)
    attacked_smoothed_preds = (
        np.empty(len(targets), dtype=int) if not args.skip_smoothed_eval else None
    )
    margins = np.empty(len(targets), dtype=float)
    statuses = []
    per_target_records = []

    total_tic = time.time()
    for i, target in enumerate(tqdm(targets, desc="HNIA per-target")):
        result = attack_target(
            model,
            struct,
            X,
            labels,
            target,
            args.b_n,
            args.b_e1,
            args.b_e2,
            num_prop_blocks,
            args.support_size,
            feature_spec,
            attack_config,
            use_true_label=args.use_true_label,
            train_mask=train_mask,
            clean_logits=clean_logits,
        )

        attacked_hg = result["attacked_hg"]
        attacked_X = result["attacked_features"]

        # Deterministic prediction on the attacked graph (base classifier reference).
        model.eval()
        with torch.no_grad():
            attacked_logit = model(attacked_X, attacked_hg)[target]
        attacked_pred = int(attacked_logit.argmax().item())
        attacked_preds[i] = attacked_pred

        # Smoothed prediction on the attacked graph (primary metric).
        if not args.skip_smoothed_eval:
            attacked_smoothed_pred = _smoothed_prediction_for_target(
                model,
                attacked_X,
                attacked_hg,
                target,
                args.n_smoothing,
                args.pn,
                args.pe,
                args.p_mode,
                num_classes,
            )
            attacked_smoothed_preds[i] = attacked_smoothed_pred
        else:
            attacked_smoothed_pred = None

        margins[i] = result.get("best_margin", 0.0)
        statuses.append(result["status"])

        label = int(labels_np[target])
        clean_pred = int(clean_preds[target])
        record = {
            "target": int(target),
            "label": label,
            "clean_det_pred": clean_pred,
            "clean_det_correct": int(clean_pred == label),
            "attacked_det_pred": attacked_pred,
            "attacked_det_correct": int(attacked_pred == label),
            "success_det": int((clean_pred == label) and (attacked_pred != label)),
            "margin": float(result.get("best_margin", 0.0)),
            "num_injected": len(result["injected_ids"]),
            "num_modified": len(result["modified_edge_indices"]),
            "num_new": len(result["new_hyperedge_supports"]),
            "status": result["status"],
        }
        if not args.skip_smoothed_eval:
            clean_smoothed_pred = int(clean_filter_preds_test[test_index_map[int(target)]])
            clean_smoothed_correct_flag = int(clean_filter_correct[test_index_map[int(target)]])
            record["clean_smoothed_pred"] = clean_smoothed_pred
            record["clean_smoothed_correct"] = clean_smoothed_correct_flag
            record["attacked_smoothed_pred"] = int(attacked_smoothed_pred)
            record["attacked_smoothed_correct"] = int(attacked_smoothed_pred == label)
            record["success"] = int(
                clean_smoothed_correct_flag and (attacked_smoothed_pred != label)
            )
        else:
            record["success"] = record["success_det"]
        per_target_records.append(record)
    total_toc = time.time()

    # Deterministic ASR / empirical accuracy (base classifier reference).
    clean_det_correct_targets = (clean_preds[targets] == labels_np[targets])
    attacked_det_correct = (attacked_preds == labels_np[targets])
    clean_det_correct_count = int(clean_det_correct_targets.sum())
    if clean_det_correct_count > 0:
        asr_det = float(
            np.sum(clean_det_correct_targets & (~attacked_det_correct)) / clean_det_correct_count
        )
    else:
        asr_det = 0.0

    full_attacked_preds_det = clean_preds[full_test_idx].copy()
    for i, target in enumerate(targets):
        idx = test_index_map.get(int(target))
        if idx is not None:
            full_attacked_preds_det[idx] = attacked_preds[i]
    empirical_det_acc = float(
        (full_attacked_preds_det == labels_np[full_test_idx]).mean()
    )

    # Primary ASR / empirical accuracy: smoothed classifier when available.
    if not args.skip_smoothed_eval:
        clean_filter_correct_targets = clean_filter_correct[
            [test_index_map[int(t)] for t in targets]
        ]
        attacked_primary_correct = (attacked_smoothed_preds == labels_np[targets])
        full_attacked_preds = clean_filter_preds_test.copy()
        for i, target in enumerate(targets):
            idx = test_index_map.get(int(target))
            if idx is not None:
                full_attacked_preds[idx] = attacked_smoothed_preds[i]
        empirical_acc = float(
            (full_attacked_preds == labels_np[full_test_idx]).mean()
        )
    else:
        clean_filter_correct_targets = clean_det_correct_targets
        attacked_primary_correct = attacked_det_correct
        empirical_acc = empirical_det_acc

    clean_correct_count = int(clean_filter_correct_targets.sum())
    if clean_correct_count > 0:
        asr = float(
            np.sum(clean_filter_correct_targets & (~attacked_primary_correct)) / clean_correct_count
        )
    else:
        asr = 0.0

    print(f"\nASR: {asr:.6f}")
    print(f"empirical_acc: {empirical_acc:.6f}")
    print(f"(ASR base-det): {asr_det:.6f}")
    print(f"(empirical_acc base-det): {empirical_det_acc:.6f}")

    summary = {
        "dataset": args.dataset,
        "model": args.model,
        "model_path": model_path,
        "b_n": args.b_n,
        "b_e1": args.b_e1,
        "b_e2": args.b_e2,
        "num_targets_evaluated": len(targets),
        "use_true_label": int(args.use_true_label),
        "num_prop_blocks": num_prop_blocks,
        "attack_steps": args.attack_steps,
        "attack_lr": args.attack_lr,
        "clean_acc": float(clean_smoothed_acc if not args.skip_smoothed_eval else clean_det_acc),
        "empirical_acc": float(empirical_acc),
        "asr": float(asr),
        "total_time_seconds": float(total_toc - total_tic),
    }
    if clean_smoothed_acc is not None:
        summary["standard_smoothed_clean_acc"] = float(clean_smoothed_acc)
    # Deterministic/base-classifier reference metrics are placed last and
    # parenthesized so they are not confused with the primary smoothed metrics.
    summary["(clean_det_acc)"] = float(clean_det_acc)
    summary["(empirical_det_acc)"] = float(empirical_det_acc)
    summary["(asr_det)"] = float(asr_det)

    save_hnia_results(output_dir, summary, per_target_records, args)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HNIA: propagation-guided hypergraph node injection attack")

    # Dataset / model (mirroring main.py)
    parser.add_argument("-gpuID", type=int, default=0)
    parser.add_argument("-seed", type=int, default=2020)
    parser.add_argument("-dataset", type=str, default="CoauthorshipCora",
                        choices=[
                            "CoauthorshipCora", "CoauthorshipDBLP",
                            "CocitationCora", "CocitationPubmed", "CocitationCiteseer",
                            "HouseCommittees", "Cooking200", "News20",
                            "YelpRestaurant", "Yelp3k", "IMDB4k",
                            "TrivagoClicks", "OGBNArxiv", "OGBNProducts",
                        ])
    parser.add_argument("-data_root", type=str, default="./datasets/")
    parser.add_argument("-as_hyper", action="store_true", default=False)
    parser.add_argument("-use_feature_knn", action="store_true", default=False)
    parser.add_argument("-knn_k", type=int, default=None)

    parser.add_argument("-model", type=str, default="HGNN",
                        choices=[
                            "HGNN", "HyperGCN", "HNHN", "UniSAGE",
                            "UniGAT", "UniGIN", "HGNNP", "AllSet", "DHP",
                        ])
    parser.add_argument("-hidden", type=int, default=64)
    parser.add_argument("-drop", type=float, default=None)
    parser.add_argument("-unigat_num_heads", type=int, default=4)
    parser.add_argument("-teleport_alpha", type=float, default=0.2)
    parser.add_argument("-lr", type=float, default=0.001)
    parser.add_argument("-wd", type=float, default=0.0)
    parser.add_argument("-criterion", type=str, default="nll", choices=["nll", "ce"])
    parser.add_argument("-n_per_class", type=int, default=50)
    parser.add_argument("-use_bn", action="store_true", default=False)
    parser.add_argument("-num_layers", type=int, default=3)
    parser.add_argument("-residual_rate", type=float, default=0.7)

    # Smoothing / certification parameters
    parser.add_argument("-p_mode", type=str, default="p", choices=["n", "p"])
    parser.add_argument("-pn", type=float, default=0.5)
    parser.add_argument("-pe", type=float, default=0.5)
    parser.add_argument("-n_smoothing", type=int, default=10000,
                        help="Number of Monte Carlo samples for smoothed clean and attacked-smoothed evaluation.")
    parser.add_argument("--skip_smoothed_eval", action="store_true", default=False,
                        help="Skip smoothed evaluation and fall back to deterministic metrics (useful for clean/non-smoothed models).")

    # HNIA budgets and optimization
    parser.add_argument("-b_n", type=int, default=5, help="Maximum injected malicious nodes (per target).")
    parser.add_argument("-b_e1", type=int, default=5, help="Maximum modified existing hyperedges (per target).")
    parser.add_argument("-b_e2", type=int, default=5, help="Maximum new hyperedges (per target).")
    parser.add_argument("-num_prop_blocks", type=int, default=None,
                        help="Number of propagation blocks L for structure scoring; defaults to -num_layers.")
    parser.add_argument("-support_size", type=int, default=None,
                        help="Normal-node size of each new hyperedge; defaults to median hyperedge size.")
    parser.add_argument("-attack_steps", type=int, default=100)
    parser.add_argument("-attack_lr", type=float, default=1e-2)
    parser.add_argument("-use_true_label", action="store_true", default=False,
                        help="Use the target's true label as the reference class; otherwise use clean prediction.")
    # Directories
    parser.add_argument("-model_dir", type=str, default="./models/", help="model directory")
    parser.add_argument("-output_dir", type=str, default=None, help="output directory")

    # Evaluation scope
    parser.add_argument("-num_targets", type=int, default=None,
                        help="Evaluate only the first N test nodes (useful for quick tests).")
    parser.add_argument("--attack_all_test_nodes", action="store_true", default=False,
                        help="Attack every test node. By default HNIA only attacks nodes that are correctly classified by the clean model.")
    parser.add_argument("-model_path", type=str, default=None,
                        help="Direct path to a pretrained model.pth. If omitted, the path is reconstructed from other args.")

    args = parser.parse_args()
    main(args)
