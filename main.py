"""Certified robustness training and evaluation for smoothed hypergraph neural networks.

Parameter convention:
    - ``p_mode`` selects the smoothing perturbation mode (``"n"`` or ``"p"``).
    - ``pn`` and ``pe`` are the *only* smoothing-related hyper-parameters.
      Their meaning depends on ``p_mode``:
        * ``p_mode == "n"``: ``pn`` / ``pe`` are integer counts of nodes /
          hyperedges to *keep* in each perturbed sample.
        * ``p_mode == "p"``: ``pn`` / ``pe`` are float drop probabilities in
          ``(0, 1]`` for independent node / hyperedge deletion.
    - ``b1`` and ``b2`` are the *attack budgets* (node and hyperedge injection
      budgets) used in the certification grid. They are unrelated to ``pn``/``pe``.
"""

import argparse
import itertools
import os
import time
import torch
import torch.optim as optim
import concurrent.futures
import pickle
import csv
import multiprocessing as mp

from tqdm import tqdm
from datetime import datetime
from dhg import Graph, Hypergraph
from dhg.data import (
    Cooking200,
    CoauthorshipCora,
    CoauthorshipDBLP,
    CocitationCora,
    CocitationPubmed,
    CocitationCiteseer,
    HouseCommittees,
    IMDB4k,
    News20,
    Yelp3k,
    YelpRestaurant,
)
from dhg.metrics import GraphVertexClassificationEvaluator as Evaluator
from dhg.random import set_seed

from certify import *
from certify import certify_fast, certify_fast_probability, compute_certify_probs
from models import *
from train import train
from utils import build_structure, get_data_features, get_data_splits, get_dataset, listSubset

# 限制 OpenMP/MKL 线程数，避免 fork/spawn 后的子进程因线程锁竞争而卡死。
# 该设置对训练阶段也生效；若训练需要多线程 BLAS，可在训练前临时调大。
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
torch.set_num_threads(1)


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
        "IMDB4k"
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


RESULT_FIELDNAMES = ("b1", "b2", "certified_accuracy", "abstain_ratio")


def build_certification_records(certi_acc_map, abstain_ratio_map):
    """Convert the (b1, b2) certification grid into sorted records.

    Args:
        certi_acc_map: dict mapping (b1, b2) -> certified accuracy.
        abstain_ratio_map: dict mapping (b1, b2) -> abstention ratio.

    Returns:
        List of record dicts with keys b1, b2, certified_accuracy, abstain_ratio.
    """
    records = []
    for (b1, b2), accuracy in certi_acc_map.items():
        records.append(
            {
                "b1": int(b1),
                "b2": int(b2),
                "certified_accuracy": float(accuracy),
                "abstain_ratio": float(abstain_ratio_map[(b1, b2)]),
            }
        )
    # Sort by attack budget (b1, b2).
    records.sort(key=lambda r: (r["b1"], r["b2"]))
    return records


def save_certification_results(output_dir, records, b1_list, b2_list, certi_acc_map, clean_accuracy, auc_2d):
    """Persist certification results to pickle, CSV, text, and matrix CSV files.

    Args:
        output_dir: directory to write result files.
        records: list of certification records.
        b1_list: list of node attack budgets used in the grid.
        b2_list: list of hyperedge attack budgets used in the grid.
        certi_acc_map: dict mapping (b1, b2) -> certified accuracy.
        clean_accuracy: clean smoothed accuracy on the test set.
        auc_2d: 2-D area under the certified accuracy surface.
    """
    result_payload = {
        "schema_version": 2,
        "fields": list(RESULT_FIELDNAMES),
        "summary": {
            "clean_accuracy": float(clean_accuracy),
            "auc_2d": float(auc_2d),
            "b1_range": [int(min(b1_list)), int(max(b1_list))],
            "b2_range": [int(min(b2_list)), int(max(b2_list))],
        },
        "records": records,
    }

    pkl_path = os.path.join(output_dir, "certify_result.pkl")
    with open(pkl_path, "wb") as handle:
        pickle.dump(result_payload, handle)
    print(f"Save result to {pkl_path}")

    csv_path = os.path.join(output_dir, "certify_result.csv")
    with open(csv_path, mode="w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=RESULT_FIELDNAMES)
        writer.writeheader()
        writer.writerows(records)
    print(f"Save result to {csv_path}")

    txt_path = os.path.join(output_dir, "certify_result.txt")
    with open(txt_path, "w") as txt_file:
        txt_file.write("schema_version: 2\n")
        txt_file.write(f"fields: {','.join(RESULT_FIELDNAMES)}\n")
        txt_file.write(f"clean_accuracy: {float(clean_accuracy):.10f}\n")
        txt_file.write(f"auc_2d: {float(auc_2d):.10f}\n")
        txt_file.write("\n[runtime_certification]\n")
        for record in records:
            txt_file.write(f"b1: {record['b1']}, b2: {record['b2']}\n")
            txt_file.write(f"certified_accuracy: {record['certified_accuracy']:.10f}\n")
            txt_file.write(f"abstain_ratio: {record['abstain_ratio']:.10f}\n\n")
    print(f"Save result to {txt_path}")

    # 二维矩阵 CSV
    import csv as csv_mod
    matrix_path = os.path.join(output_dir, 'certify_matrix.csv')
    with open(matrix_path, 'w', newline='') as f:
        writer = csv_mod.writer(f)
        header = ['b1\\b2'] + b2_list
        writer.writerow(header)
        for b1 in b1_list:
            row = [b1] + [certi_acc_map.get((b1, b2), 0.0) for b2 in b2_list]
            writer.writerow(row)
    print(f"Save 2D certification matrix to {matrix_path}")


def certify_process(budget_pair, top2_test, count1_test, count2_test, pA_test, pB_test,
                    nclass, n_node, n_he, n_smoothing, conf_alpha, pn, pe,
                    correct, p_mode="n"):
    """Process-pool worker for one (b1, b2) certification budget pair.

    Args:
        budget_pair: tuple (b1, b2) where b1 is the node injection budget and
            b2 is the hyperedge injection budget to certify against.
        top2_test: np array of shape [num_test_nodes, 2], top-2 classes.
        count1_test: top-1 vote counts for each test node.
        count2_test: top-2 vote counts for each test node.
        pA_test, pB_test: pre-computed confidence bounds from
            ``compute_certify_probs``.
        nclass: number of classes.
        n_node: number of nodes in the clean hypergraph.
        n_he: number of hyperedges in the clean hypergraph.
        n_smoothing: number of Monte Carlo smoothing samples.
        conf_alpha: significance level for the binomial test.
        pn, pe: smoothing parameters. Interpretation depends on ``p_mode``:
            - ``p_mode == "n"``: integer counts of nodes/hyperedges to keep.
            - ``p_mode == "p"``: float drop probabilities in (0, 1].
        correct: boolean array indicating clean prediction correctness.
        p_mode: smoothing perturbation mode, ``"n"`` or ``"p"``.

    Returns:
        Tuple of (certified_accuracy, cAHat_list, certified_list, b1, b2).
    """
    b1, b2 = budget_pair
    if p_mode == "n":
        cAHat, certified = certify_fast(
            b1, b2,
            top2_test, count1_test, count2_test,
            pA_test, pB_test,
            nclass, n_node, n_he,
            n_smoothing, conf_alpha, pn, pe
        )
    elif p_mode == "p":
        cAHat, certified = certify_fast_probability(
            b1, b2,
            top2_test, count1_test, count2_test,
            pA_test, pB_test,
            nclass, n_node, n_he,
            n_smoothing, conf_alpha, pn, pe
        )
    else:
        raise ValueError(f"Unknown p_mode: {p_mode!r}, expected 'n' or 'p'.")
    certified_and_correct = np.asarray(certified) & correct
    certified_accuracy = np.sum(certified_and_correct) / len(correct)
    return certified_accuracy, cAHat, certified, b1, b2


def run(certify_func, budget_pairs, max_workers=20):
    """Run certification in parallel with coarse-grained chunking.

    Args:
        certify_func: callable that accepts one (b1, b2) budget pair.
        budget_pairs: iterable of (b1, b2) attack budgets to certify against.
        max_workers: maximum number of process-pool workers.

    Returns:
        List of certification results, one per budget pair.
    """
    # Each worker receives a chunk of (b1, b2) pairs to amortize process-start
    # and IPC overhead.  A chunk size of ~1/80 of the grid (4 chunks per worker)
    # keeps memory bounded while reducing scheduling overhead.
    chunksize = max(1, len(budget_pairs) // (max_workers * 4))
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = list(tqdm(
            executor.map(certify_func, budget_pairs, chunksize=chunksize),
            total=len(budget_pairs)
        ))
    return results

def main(args):
    # Print the device
    if torch.cuda.is_available():
        args.device = torch.device(f'cuda:{args.gpuID}')
        print(f"---using GPU---cuda:{args.gpuID}----")
    else:
        print("---using CPU---")
        args.device = torch.device("cpu")

    set_seed(args.seed)
    args = resolve_dataset_hparams(args)

    # Load datasets
    data = get_dataset(args.dataset, args.data_root)

    X = get_data_features(data)

    # 对特征值尺度极小的数据集做 z-score 标准化，避免 BatchNorm 数值不稳定
    if args.dataset in {"IMDB4k", "CoauthorshipCora"}:
        feat_mean = X.mean(dim=0)
        feat_std = X.std(dim=0)
        X = (X - feat_mean) / (feat_std + 1e-8)
        print(f"Applied z-score normalization to {args.dataset} features (mean={feat_mean.mean().item():.6f}, std={feat_std.mean().item():.6f}).")

    lbl = data["labels"]
    train_mask, val_mask, test_mask = get_data_splits(data, lbl, args.seed, args.n_per_class)

    # Build structure (hypergraph)
    structure_spec = f"hyper{int(args.as_hyper)}_knn{args.knn_k if args.use_feature_knn else 0}"
    struct_file = os.path.join(args.data_root, f'{args.dataset}_structure_{structure_spec}.pt')
    if os.path.exists(struct_file):
        print(f"Loading pre-saved structure from {struct_file}...")
        struct = torch.load(struct_file)
        is_hyper = isinstance(struct, Hypergraph)
    else:
        print("Building structure...")
        # 把结构建好（这里传进 feature 才能加 kNN 超边）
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
    
    assert isinstance(struct, Hypergraph), f"Currently, we support hypergraph only."
    num_hyperedges = len(struct.state_dict["raw_groups"]["main"])
    num_nodes = X.shape[0]
    if args.p_mode == "n":
        # pn/pe are interpreted as the number of kept nodes/hyperedges
        if not (float(args.pn).is_integer() and float(args.pe).is_integer()):
            raise ValueError(
                f'p_mode="n" requires integer pn and pe, got {args.pn} and {args.pe}.'
            )
        args.pn = int(args.pn)
        args.pe = int(args.pe)
        if not (0 <= args.pn <= num_nodes):
            raise ValueError(f'p_mode="n": pn must be in [0, {num_nodes}], got {args.pn}.')
        if not (0 <= args.pe <= num_hyperedges):
            raise ValueError(f'p_mode="n": pe must be in [0, {num_hyperedges}], got {args.pe}.')
        args.train_pn = int(num_nodes - 0.5 * (num_nodes - args.pn))
        args.train_pe = int(num_hyperedges - 0.5 * (num_hyperedges - args.pe))
    elif args.p_mode == "p":
        # pn/pe are interpreted as independent drop probabilities
        if not (0 < args.pn <= 1):
            raise ValueError(f'p_mode="p": pn must be in (0, 1], got {args.pn}.')
        if not (0 < args.pe <= 1):
            raise ValueError(f'p_mode="p": pe must be in (0, 1], got {args.pe}.')
        # training uses a milder perturbation, analogous to n-mode's train counts
        args.train_pn = args.pn / 2.0
        args.train_pe = args.pe / 2.0
    else:
        raise ValueError(f"Unknown p_mode: {args.p_mode!r}, expected 'n' or 'p'.")

    print(f"数据集 {args.dataset} 加载成功！类型：{'超图' if is_hyper else '图'}")
    print(f"特征维度: {tuple(X.shape)}, 类别数: {int(lbl.max().item())+1}\n")

    in_dim = X.shape[1]
    num_classes = int(lbl.max().item()) + 1

    # Build model and optimizer
    primary_spec = (
        f"{args.dataset}_{args.model}/"
        f"p_mode={args.p_mode}_"
        f"h={args.hidden}_"
        f"pn={format_hparam(args.pn)}_"
        f"pe={format_hparam(args.pe)}_"
        f"seed={args.seed}"
    )
    secondary_spec_parts = [
        f'hyper{int(args.as_hyper)}',
        f'fknn{int(args.use_feature_knn)}',
        f'knn={args.knn_k if args.use_feature_knn else 0}',
        f'drop={format_hparam(args.drop)}',
        f'lr={format_hparam(args.lr)}',
        f'wd={format_hparam(args.wd)}',
        f'crit{args.criterion}',
    ]
    if args.model == "HGNNP":
        secondary_spec_parts.extend([
            f'bn{format_hparam(args.use_bn)}',
            f'layers={args.num_layers}',
            f'resid={format_hparam(args.residual_rate)}',
        ])
    elif args.model in {"HNHN", "UniSAGE", "UniGAT", "UniGIN"}:
        secondary_spec_parts.append(f'bn{format_hparam(args.use_bn)}')
    elif args.model == "AllSet":
        secondary_spec_parts.extend([
            f'bn{format_hparam(args.use_bn)}',
            f'layers={args.num_layers}',
        ])
    elif args.model == "MLP":
        secondary_spec_parts.append(f'layers{args.num_layers}')
    elif args.model == "DHP":
        secondary_spec_parts.extend([
            f'layers{args.num_layers}',
            f'alpha{format_hparam(args.teleport_alpha)}',
        ])
    if args.model == "UniGAT":
        secondary_spec_parts.append(f'heads{args.unigat_num_heads}')
    secondary_spec = "_".join(secondary_spec_parts)
    model_dir = os.path.join(args.model_dir, primary_spec, secondary_spec)
    args.output_dir = os.path.join(
        args.output_dir, primary_spec,
        f"{secondary_spec}_{args.n_smoothing}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    args.model_file = os.path.join(model_dir, "model.pth")  
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    # exit(0)

    if args.model == "HGNN":
        assert is_hyper, "HGNN 需在超图上使用，请加 -as_hyper。"
        model = SmoothHGNN(in_dim, args.hidden, num_classes, args.drop, args.device)
    elif args.model == "HyperGCN":
        assert is_hyper, "HyperGCN 需在超图上使用，请加 -as_hyper。"
        model = SmoothHGCN(in_dim, args.hidden, num_classes, args.device)
    elif args.model == "HNHN":
        assert is_hyper, "HNHN 需在超图上使用，请加 -as_hyper。"
        model = SmoothHNHN(in_dim, args.hidden, num_classes, args.use_bn, args.drop, args.device)
    elif args.model == "UniSAGE":
        assert is_hyper, "UniSAGE 需在超图上使用，请加 -as_hyper。"
        model = SmoothUniSAGE(in_dim, args.hidden, num_classes, args.use_bn, args.drop, args.device)
    elif args.model == "UniGAT":
        assert is_hyper, "UniGAT 需在超图上使用，请加 -as_hyper。"
        model = SmoothUniGAT(in_dim, args.hidden, num_classes, args.unigat_num_heads, args.use_bn, args.drop, args.device)
    elif args.model == "UniGIN":
        assert is_hyper, "UniGIN 需在超图上使用，请加 -as_hyper。"
        model = SmoothUniGIN(in_dim, args.hidden, num_classes, args.use_bn, args.drop, args.device)
    elif args.model == "HGNNP":
        assert is_hyper, "HGNNP 需在超图上使用，请加 -as_hyper。"
        model = SmoothHGNNP(in_dim, args.hidden, num_classes, args.num_layers, args.use_bn, args.drop, args.residual_rate, args.device, bias=True)
    elif args.model == "AllSet":
        assert is_hyper, "AllSet 需在超图上使用，请加 -as_hyper。"
        model = SmoothAllSet(in_dim, args.hidden, num_classes, args.num_layers, args.use_bn, args.drop, args.device)
    elif args.model == "MLP":
        model = MLP(in_dim, args.hidden, num_classes, args.num_layers, args.drop, use_bn=args.use_bn)
    elif args.model == "DHP":
        assert is_hyper, "DHP 需在超图上使用，请加 -as_hyper。"
        model = SmoothDecoupledHypergraphNet(in_dim, args.hidden, num_classes, args.num_layers, args.drop, args.teleport_alpha, args.device)

    else:
        raise ValueError(f"Unknown model:{args.model}")

    X, lbl = X.to(args.device), lbl.to(args.device)
    struct = struct.to(args.device)
    model = model.to(args.device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    evaluator = Evaluator(["accuracy", "f1_score", {"f1_score": {"average": "micro"}}])
    
    # Train the model (or load the pre-trained model if exists)
    if not os.path.exists(args.model_file) or args.force_training:
        train(
            model, X, struct, lbl, optimizer, args.epochs, train_mask, val_mask, test_mask,
            evaluator, args.model_file, os.path.join(model_dir, "train_log.csv"), model_dir, args
        )

    # 显式加载最优模型，确保后续 certify 使用的是最优轮次而非最后轮次
    if os.path.exists(args.model_file):
        model.load_state_dict(torch.load(args.model_file, map_location=args.device))
        model.to(args.device)

    sample_config = {}

    if args.train_only or args.model == "MLP":
        if args.train_only:
            print("--train_only is set; skipping certification.")
        exit(0)  # MLP 也不需要 certify

    # Smoothed prediction
    tic = time.time()
    model.eval()
    top2, count1, count2 = model.smoothed_predict(
        X, struct, args.n_smoothing, args.pn, args.pe, args.p_mode
    )
    # print(f'[main.py:141] top2.shape: {top2.shape}, count1.shape: {len(count1)}, count2.shape: {len(count2)}')

    # 现在仅仅完成了预测，后续还需要根据 top2, count1, count2 来计算 certified radius 等指标，并保存结果

    # print(f"type of top2: {type(top2)}, shape of top2: {top2.shape}, type of test_mask: {type(test_mask)}")
    # type of top2: <class 'numpy.ndarray'>, shape of top2: (2708, 2), type of test_mask: <class 'torch.Tensor'>
    # exit(0)

    # 获取测试集的预测结果和真实标签，计算平滑模型的预测准确率
    idx_test = test_mask.cpu().numpy()
    preds_test = top2[idx_test, 0]
    labels_test = lbl[test_mask].cpu().numpy()

    correct = (preds_test == labels_test)
    print("Standard smoothed clean acc:", correct.mean())

    # 预先取出测试集子集并计算与 (b1, b2) 无关的 pA/pB，避免每个网格点重复计算
    top2_test = top2[idx_test]
    count1_test = np.asarray(listSubset(count1, idx_test), dtype=np.int64)
    count2_test = np.asarray(listSubset(count2, idx_test), dtype=np.int64)
    pA_test, pB_test = compute_certify_probs(
        count1_test, count2_test, args.n_smoothing, args.conf_alpha, model.nclass
    )
    correct = np.asarray(correct)

    # Certification is performed on a 2-D grid of attack budgets (b1, b2).
    max_b1 = args.max_b1
    max_b2 = args.max_b2
    b1_list = [*range(0, max_b1 + 1)]
    b2_list = [*range(0, max_b2 + 1)]
    budget_pairs = list(itertools.product(b1_list, b2_list))

    from functools import partial
    certify_func = partial(
        certify_process,
        top2_test=top2_test,
        count1_test=count1_test,
        count2_test=count2_test,
        pA_test=pA_test,
        pB_test=pB_test,
        nclass=model.nclass,
        n_node=num_nodes,
        n_he=num_hyperedges,
        n_smoothing=args.n_smoothing,
        conf_alpha=args.conf_alpha,
        pn=args.pn,
        pe=args.pe,
        correct=correct,
        p_mode=args.p_mode,
    )

    print('multi-process mode for 2D certification (b1 x b2)')
    results = run(certify_func, budget_pairs)

    toc = time.time()
    certification_time = toc - tic
    print(f'Certification time (smoothed predict + 2D certification): {certification_time:.2f} seconds')
    try:
        with open(os.path.join(args.output_dir, 'time_results.txt'), 'w') as tf:
            tf.write(f"certification_seconds: {certification_time:.6f}\n")
            tf.write(f"certification_minutes: {certification_time/60:.6f}\n")
    except Exception as e:
        print(f"Failed to write certification time: {e}")

    certi_acc_map = {}
    abstain_ratio_map = {}
    for res in results:
        certified_accuracy, cAHat, _, b1, b2 = res
        certi_acc_map[(b1, b2)] = certified_accuracy
        abstain_ratio_map[(b1, b2)] = np.mean(np.asarray(cAHat) == -1)

    print('ABSTAIN ratio by (b1, b2):')
    for (b1, b2), ratio in abstain_ratio_map.items():
        print(f'  ({b1}, {b2}): {ratio:.4f}')

    clean_accuracy = np.sum(correct) / len(idx_test)

    # 二维 AUC（复合梯形法则）
    total = sum(certi_acc_map.values())
    edge_b1_0 = sum(certi_acc_map.get((0, b2), 0.0) for b2 in b2_list)
    edge_b1_max = sum(certi_acc_map.get((max_b1, b2), 0.0) for b2 in b2_list)
    edge_b2_0 = sum(certi_acc_map.get((b1, 0), 0.0) for b1 in b1_list)
    edge_b2_max = sum(certi_acc_map.get((b1, max_b2), 0.0) for b1 in b1_list)
    corners = (
        certi_acc_map.get((0, 0), 0.0)
        + certi_acc_map.get((0, max_b2), 0.0)
        + certi_acc_map.get((max_b1, 0), 0.0)
        + certi_acc_map.get((max_b1, max_b2), 0.0)
    )
    auc_2d = total - 0.5 * (edge_b1_0 + edge_b1_max + edge_b2_0 + edge_b2_max) + 0.25 * corners
    # print(f"2D AUC (trapezoidal): {auc_2d:.4f}")
    # use a more effcient method

    records = build_certification_records(certi_acc_map, abstain_ratio_map)
    save_certification_results(
        args.output_dir, records, b1_list, b2_list, certi_acc_map, clean_accuracy, auc_2d
    )

    return certi_acc_map, abstain_ratio_map


if __name__ == "__main__":
    # 使用 spawn 启动多进程，避免 Linux 默认 fork 继承 PyTorch/NumPy 的
    # OpenMP/MKL 线程锁，从而防止子进程在认证阶段死锁/卡死。
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    # Model Settings=======================================
    parser = argparse.ArgumentParser(description='certify HGNN node injecttion')

    parser.add_argument('-gpuID', type=int, default=0)
    parser.add_argument('-seed', type=int, default=2020)

    parser.add_argument('-dataset', type=str, default='CoauthorshipCora',
                        choices=["CoauthorshipCora", "CoauthorshipDBLP",
                                 "News20", "Yelp3k", "IMDB4k"
                                ], help='dataset name')
    parser.add_argument('-data_root', type=str, default='./datasets/', help='data root directory')
    parser.add_argument('-as_hyper', action='store_true', default=False, 
                        help="把图数据当成超图来建（如Cocitation 系列想用 HGNN 时要开）")
    parser.add_argument('-use_feature_knn', action='store_true', default=False, 
                        help="是否添加特征KNN超边，需配合 -as_hyper 或本身就是超图")
    parser.add_argument("-knn_k", type=int, default=None,
                        help="特征KNN的k；默认按数据集选择，Pubmed=10，Cora=8，其余=2")
    
    parser.add_argument('-model', type=str, default='HGNN',
                        choices=['HGNN', 'HyperGCN', 'HNHN', 'UniSAGE',
                                 'UniGAT', 'UniGIN', 'HGNNP', 'AllSet', 'MLP', 'DHP'],
                        help='model name')
    parser.add_argument('-hidden', type=int, default=64, help='size of hidden layer')
    parser.add_argument('-drop', type=float, default=None, help='dropout rate; model-specific default if omitted')
    parser.add_argument('-unigat_num_heads', type=int, default=4,
                        help='number of attention heads for UniGAT; default is 4')
    parser.add_argument('-teleport_alpha', type=float, default=0.2,
                        help='teleport probability for decoupled propagation; default is 0.2')
    parser.add_argument('-epochs', type=int, default=1500, help='training epoch')
    parser.add_argument('-lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('-wd', type=float, default=0.0, help='weight decay')
    parser.add_argument('-clip_max', type=float, default=2.0, help='gradient clipping max norm')
    parser.add_argument('-criterion', type=str, default='nll', choices=['nll', 'ce'], help='loss function')
    parser.add_argument('-patience', type=int, default=120, help='patience for early stopping')
    parser.add_argument('-min_epochs_before_early_stop', type=int, default=200,
                        help='minimum number of epochs to train before enabling early stopping')
    parser.add_argument('-early_stop_min_delta', type=float, default=0.002,
                        help='minimum noisy proxy val improvement required to reset early stopping')
    parser.add_argument('-base_eval_samples', type=int, default=7,
                        help='number of perturbed validation/test runs used for noisy proxy metrics')
    parser.add_argument('--save_model', action=argparse.BooleanOptionalAction, default=True, help="save model")
    parser.add_argument('-n_per_class', type=int, default=50, help='sample number per class')
    parser.add_argument('-force_training', action='store_true', default=False,
                        help="force training even if pretrained model exist")
    parser.add_argument('--skip_validation', action='store_true', default=False,
                        help='skip validation/test evaluation during training; train for the full epoch budget and save the final model')
    parser.add_argument('--train_only', action='store_true', default=False,
                        help='stop after training; do not run certification')
    parser.add_argument('--use_bn', action='store_true', default=False,
                        help='whether the model blocks use batch norm')
    parser.add_argument('-num_layers', type=int, default=3,
                        help='number of layers; default is 3')
    parser.add_argument('-residual_rate', type=float, default=0.7,
                        help='residual branch weight; default is 0.7')

    # Certify / smoothing setting----------------------
    # p_mode selects how pn/pe are interpreted. Both modes share the same two
    # arguments, but their semantics differ:
    #   - "n": pn/pe are integer counts of nodes/hyperedges to KEEP.
    #   - "p": pn/pe are float drop probabilities in (0, 1].
    parser.add_argument('-p_mode', type=str, default='p', choices=['n', 'p'],
                        help='smoothing perturbation mode: n=keep counts, p=drop probabilities')
    parser.add_argument('-pn', type=float, default=0.5,
                        help='node-side smoothing parameter (integer count kept when p_mode=n, drop probability when p_mode=p)')
    parser.add_argument('-pe', type=float, default=0.5,
                        help='hyperedge-side smoothing parameter (integer count kept when p_mode=n, drop probability when p_mode=p)')
    parser.add_argument('-n_smoothing', type=int, default=10000, help='number of smoothing samples evalute (N)')
    parser.add_argument('-n_smoothing_train', type=int, default=500, help='number of smoothing samples for training-time clean accuracy eval')
    parser.add_argument('-conf_alpha', type=float, default=0.01, help='confident alpha for statistic testing')
    # b1/b2 define the certification grid: attack budgets (node / hyperedge injections).
    parser.add_argument('-max_b1', type=int, default=200, help='maximum node injection budget (b1) to certify against')
    parser.add_argument('-max_b2', type=int, default=200, help='maximum hyperedge injection budget (b2) to certify against')

    # Dir setting-------------------------
    parser.add_argument('-model_dir', type=str, default='./models/', help='model directory')
    parser.add_argument('-output_dir', type=str, default='./results/', help='output directory')

    args = parser.parse_args()

    main(args)

# conda activate /root/autodl-tmp/conda_envs/hgnn



