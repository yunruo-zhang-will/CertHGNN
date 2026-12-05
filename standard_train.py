"""Standard (non-smoothed) training for hypergraph neural networks.

This script trains a plain HGNN/GNN model without randomized smoothing and
without injecting structural noise.  Trained checkpoints are saved under
``models_clean/`` and the save path omits all smoothing-related hyper-parameters
(e.g. ``p_mode``, ``pn``, ``pe``, ``n_smoothing``).
"""

import argparse
import csv
import os
import time

import torch
import torch.optim as optim

from dhg import Hypergraph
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
from dhg.models import HGNN, HNHN, HyperGCN, UniGAT, UniGIN, UniSAGE
from dhg.random import set_seed

from models import (
    MLP,
    AllSet,
    DecoupledHypergraphNet,
    ResidualHGNNP,
)
from utils import build_structure, get_data_features, get_data_splits, get_dataset


TRAIN_LOG_FIELDNAMES = (
    "epoch",
    "train_loss",
    "val_score",
    "test_score",
    "best_val_score",
)

TRAIN_SUMMARY_FIELDNAMES = (
    "best_epoch",
    "best_val_score",
    "test_accuracy",
    "test_f1_score",
    "test_f1_score_average_micro",
    "total_train_time_seconds",
    "avg_epoch_time_seconds",
    "learning_rate",
    "weight_decay",
    "hidden_dimension",
    "dropout",
    "seed",
    "patience",
    "criterion",
    "clip_max",
    "save_model",
    "use_feature_knn",
    "knn_k",
    "as_hyper",
    "min_epochs_before_early_stop",
    "early_stop_min_delta",
)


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


def normalize_metric_field_name(name):
    chars = []
    last_was_sep = False
    for char in name.lower():
        if char.isalnum():
            chars.append(char)
            last_was_sep = False
        elif not last_was_sep:
            chars.append("_")
            last_was_sep = True
    normalized = "".join(chars).strip("_")
    return normalized or "metric"


def flatten_metric_result(metric_result, prefix):
    flat_result = {}
    if isinstance(metric_result, dict):
        for key, value in metric_result.items():
            flat_result[f"{prefix}_{normalize_metric_field_name(key)}"] = float(value)
    else:
        flat_result[prefix] = float(metric_result)
    return flat_result


def build_loss(outs, lbls, criterion_name):
    if criterion_name == "ce":
        return torch.nn.functional.cross_entropy(outs, lbls)
    if criterion_name == "nll":
        return torch.nn.functional.nll_loss(
            torch.nn.functional.log_softmax(outs, dim=1), lbls
        )
    raise ValueError(f"Unknown criterion: {criterion_name}")


def metric_to_scalar(metric_result):
    if isinstance(metric_result, dict):
        if "accuracy" in metric_result:
            return float(metric_result["accuracy"])
        return float(next(iter(metric_result.values())))
    return float(metric_result)


def train_step(net, X, struct, lbls, train_idx, optimizer, criterion_name, clip_max, epoch):
    """One deterministic training step (no smoothing perturbation)."""
    net.train()
    st = time.time()
    optimizer.zero_grad()
    outs = net(X, struct)
    outs, lbls = outs[train_idx], lbls[train_idx]
    loss = build_loss(outs, lbls, criterion_name)
    loss.backward()
    if clip_max is not None and clip_max > 0:
        torch.nn.utils.clip_grad_norm_(net.parameters(), clip_max)
    optimizer.step()
    print(
        f"Epoch {epoch:03d}: Loss={loss.item():.5f}, Time={time.time() - st:.3f}s"
    )
    return loss.item()


@torch.no_grad()
def evaluate(net, X, struct, lbls, idx, evaluator, test=False):
    """Standard deterministic evaluation on a clean structure."""
    net.eval()
    outs = net(X, struct)
    outs_eval = outs[idx]
    labels_eval = lbls[idx]
    if test:
        return evaluator.test(labels_eval, outs_eval)
    return evaluator.validate(labels_eval, outs_eval)


def save_training_outputs(save_dir, log_path, log_records, summary):
    log_payload = {
        "schema_version": 1,
        "fields": list(TRAIN_LOG_FIELDNAMES),
        "records": log_records,
    }
    with open(log_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=TRAIN_LOG_FIELDNAMES)
        writer.writeheader()
        writer.writerows(log_records)

    train_log_pkl_path = os.path.join(save_dir, "train_log.pkl")
    with open(train_log_pkl_path, "wb") as handle:
        torch.save(log_payload, handle)

    summary_payload = {
        "schema_version": 1,
        "fields": list(TRAIN_SUMMARY_FIELDNAMES),
        "summary": summary,
    }
    train_results_pkl_path = os.path.join(save_dir, "train_results.pkl")
    with open(train_results_pkl_path, "wb") as handle:
        torch.save(summary_payload, handle)

    train_results_csv_path = os.path.join(save_dir, "train_results.csv")
    with open(train_results_csv_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=TRAIN_SUMMARY_FIELDNAMES)
        writer.writeheader()
        writer.writerow(summary)

    train_results_txt_path = os.path.join(save_dir, "train_results.txt")
    with open(train_results_txt_path, "w") as handle:
        handle.write("schema_version: 1\n")
        handle.write(f"fields: {','.join(TRAIN_SUMMARY_FIELDNAMES)}\n")
        handle.write("\n[training_summary]\n")
        for field in TRAIN_SUMMARY_FIELDNAMES:
            handle.write(f"{field}: {summary.get(field, 'N/A')}\n")


def build_training_summary(
    args,
    best_epoch,
    best_val_score,
    test_res,
    total_train_time,
    avg_epoch_time,
):
    summary = {
        "best_epoch": int(best_epoch),
        "best_val_score": float(best_val_score),
        "learning_rate": float(args.lr),
        "weight_decay": float(args.wd),
        "hidden_dimension": int(args.hidden),
        "dropout": -1.0 if args.drop is None else float(args.drop),
        "seed": int(args.seed),
        "patience": int(args.patience),
        "criterion": str(args.criterion),
        "clip_max": float(args.clip_max),
        "save_model": bool(args.save_model),
        "use_feature_knn": bool(args.use_feature_knn),
        "knn_k": -1 if args.knn_k is None else int(args.knn_k),
        "as_hyper": bool(args.as_hyper),
        "min_epochs_before_early_stop": int(min(args.min_epochs_before_early_stop, args.epochs)),
        "early_stop_min_delta": float(args.early_stop_min_delta),
    }
    summary.update(flatten_metric_result(test_res, "test"))
    summary["total_train_time_seconds"] = float(total_train_time)
    summary["avg_epoch_time_seconds"] = float(avg_epoch_time)
    return summary


def standard_train(
    net,
    X,
    struct,
    lbl,
    optimizer,
    epochs,
    train_mask,
    val_mask,
    test_mask,
    evaluator,
    save_path,
    log_path,
    save_dir,
    args,
):
    """Train a standard (non-smoothed) model with early stopping on clean metrics."""
    log_records = []
    start_time = time.time()
    best_state, best_epoch, best_val_score = None, 0, float("-inf")
    no_improve_epochs = 0
    min_epochs_before_stop = min(args.min_epochs_before_early_stop, args.epochs)
    early_stop_min_delta = args.early_stop_min_delta

    print(
        f"Validation uses deterministic clean evaluation. "
        f"Patience counting starts after epoch {min_epochs_before_stop} "
        f"with min_delta={early_stop_min_delta:.6f}."
    )

    for epoch in range(1, epochs + 1):
        train_loss = train_step(
            net,
            X,
            struct,
            lbl,
            train_mask,
            optimizer,
            args.criterion,
            args.clip_max,
            epoch,
        )
        val_res = evaluate(net, X, struct, lbl, val_mask, evaluator)
        val_score = metric_to_scalar(val_res)
        test_res = evaluate(net, X, struct, lbl, test_mask, evaluator, test=True)
        test_score = metric_to_scalar(test_res)

        if val_score > best_val_score + early_stop_min_delta:
            best_val_score = val_score
            best_epoch = epoch
            best_state = net.state_dict().copy()
            no_improve_epochs = 0
            if args.save_model:
                torch.save(best_state, save_path)
                print(
                    f"保存最佳模型 @Epoch {epoch} | val={val_score:.5f} "
                    f"test={test_score:.5f} | {save_path}"
                )
            else:
                print(
                    f"更新最佳模型 @Epoch {epoch} | val={val_score:.5f} "
                    f"test={test_score:.5f} | 仅保存在内存中"
                )
        elif epoch > min_epochs_before_stop:
            no_improve_epochs += 1

        log_records.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_score": val_score,
                "test_score": test_score,
                "best_val_score": best_val_score,
            }
        )

        if epoch > min_epochs_before_stop and no_improve_epochs >= args.patience:
            print(
                f"Early stopping at epoch {epoch} (no improvement for {args.patience} epochs)"
            )
            break

    total_train_time = time.time() - start_time
    avg_epoch_time = total_train_time / max(1, len(log_records))
    print(f"\n训练完成！总耗时: {total_train_time:.2f}s, 平均每轮: {avg_epoch_time:.3f}s")

    print("\n 训练完成，加载最佳模型进行测试...")
    if args.save_model and os.path.exists(save_path):
        net.load_state_dict(torch.load(save_path, map_location=args.device))
    elif best_state is not None:
        net.load_state_dict(best_state)
    else:
        raise RuntimeError("Best model state was not recorded during training.")

    test_res = evaluate(net, X, struct, lbl, test_mask, evaluator, test=True)
    print(f"\n 最终结果：Epoch {best_epoch}, Best val={best_val_score:.5f}")
    print(f"Test metrics: {test_res}")

    summary = build_training_summary(
        args,
        best_epoch,
        best_val_score,
        test_res,
        total_train_time,
        avg_epoch_time,
    )
    save_training_outputs(save_dir, log_path, log_records, summary)


def build_model(model_name, in_dim, num_classes, args):
    """Instantiate a plain (non-smoothed) model by name."""
    if model_name == "HGNN":
        return HGNN(in_dim, args.hidden, num_classes, drop_rate=args.drop)
    if model_name == "HyperGCN":
        return HyperGCN(in_dim, args.hidden, num_classes)
    if model_name == "HNHN":
        return HNHN(in_dim, args.hidden, num_classes, use_bn=args.use_bn, drop_rate=args.drop)
    if model_name == "UniSAGE":
        return UniSAGE(in_dim, args.hidden, num_classes, use_bn=args.use_bn, drop_rate=args.drop)
    if model_name == "UniGAT":
        return UniGAT(
            in_dim,
            args.hidden,
            num_classes,
            num_heads=args.unigat_num_heads,
            use_bn=args.use_bn,
            drop_rate=args.drop,
        )
    if model_name == "UniGIN":
        return UniGIN(in_dim, args.hidden, num_classes, use_bn=args.use_bn, drop_rate=args.drop)
    if model_name == "HGNNP":
        return ResidualHGNNP(
            in_dim,
            args.hidden,
            num_classes,
            args.num_layers,
            args.use_bn,
            args.drop,
            args.residual_rate,
            bias=True,
        )
    if model_name == "AllSet":
        return AllSet(
            in_dim,
            args.hidden,
            num_classes,
            args.num_layers,
            args.use_bn,
            args.drop,
        )
    if model_name == "MLP":
        return MLP(in_dim, args.hidden, num_classes, args.num_layers, args.drop, use_bn=args.use_bn)
    if model_name == "DHP":
        return DecoupledHypergraphNet(
            in_dim,
            args.hidden,
            num_classes,
            args.num_layers,
            args.drop,
            args.teleport_alpha,
        )
    raise ValueError(f"Unknown model: {model_name}")


def main(args):
    if torch.cuda.is_available():
        args.device = torch.device(f"cuda:{args.gpuID}")
        print(f"---using GPU---cuda:{args.gpuID}----")
    else:
        print("---using CPU---")
        args.device = torch.device("cpu")

    set_seed(args.seed)
    args = resolve_dataset_hparams(args)

    data = get_dataset(args.dataset, args.data_root)
    X = get_data_features(data)

    if args.dataset in {"IMDB4k", "CoauthorshipCora"}:
        feat_mean = X.mean(dim=0)
        feat_std = X.std(dim=0)
        X = (X - feat_mean) / (feat_std + 1e-8)
        print(
            f"Applied z-score normalization to {args.dataset} features "
            f"(mean={feat_mean.mean().item():.6f}, std={feat_std.mean().item():.6f})."
        )

    lbl = data["labels"]
    train_mask, val_mask, test_mask = get_data_splits(data, lbl, args.seed, args.n_per_class)

    structure_spec = f"hyper{int(args.as_hyper)}_knn{args.knn_k if args.use_feature_knn else 0}"
    struct_file = os.path.join(
        args.data_root, f"{args.dataset}_structure_{structure_spec}.pt"
    )
    if os.path.exists(struct_file):
        print(f"Loading pre-saved structure from {struct_file}...")
        struct = torch.load(struct_file)
        is_hyper = isinstance(struct, Hypergraph)
    else:
        print("Building structure...")
        struct, is_hyper = build_structure(
            data,
            args.dataset,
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

    if args.drop is None:
        args.drop = 0.5

    print(f"数据集 {args.dataset} 加载成功！类型：{'超图' if is_hyper else '图'}")
    print(f"特征维度: {tuple(X.shape)}, 类别数: {int(lbl.max().item()) + 1}\n")

    in_dim = X.shape[1]
    num_classes = int(lbl.max().item()) + 1

    # Build a clean model save path without smoothing-related parameters.
    primary_spec = (
        f"{args.dataset}_{args.model}/"
        f"h={args.hidden}_"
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
    args.model_file = os.path.join(model_dir, "model.pth")
    os.makedirs(model_dir, exist_ok=True)

    if args.model != "MLP":
        assert is_hyper, f"{args.model} 需在超图上使用，请加 -as_hyper。"

    model = build_model(args.model, in_dim, num_classes, args)

    X, lbl = X.to(args.device), lbl.to(args.device)
    struct = struct.to(args.device)
    model = model.to(args.device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    evaluator = Evaluator(["accuracy", "f1_score", {"f1_score": {"average": "micro"}}])

    if not os.path.exists(args.model_file) or args.force_training:
        standard_train(
            model,
            X,
            struct,
            lbl,
            optimizer,
            args.epochs,
            train_mask,
            val_mask,
            test_mask,
            evaluator,
            args.model_file,
            os.path.join(model_dir, "train_log.csv"),
            model_dir,
            args,
        )

    if os.path.exists(args.model_file):
        model.load_state_dict(torch.load(args.model_file, map_location=args.device))
        model.to(args.device)

    final_test_res = evaluate(model, X, struct, lbl, test_mask, evaluator, test=True)
    print(f"\n最终测试集结果 (clean): {final_test_res}")
    print(f"最终测试准确率: {metric_to_scalar(final_test_res):.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Standard training for HGNNs")

    parser.add_argument("-gpuID", type=int, default=0)
    parser.add_argument("-seed", type=int, default=2020)

    parser.add_argument(
        "-dataset",
        type=str,
        default="CoauthorshipCora",
        choices=[
            "CoauthorshipCora",
            "CoauthorshipDBLP",
            "News20",
            "Yelp3k",
            "IMDB4k",
        ],
        help="dataset name",
    )
    parser.add_argument(
        "-data_root", type=str, default="./datasets/", help="data root directory"
    )
    parser.add_argument(
        "-as_hyper",
        action="store_true",
        default=False,
        help="把图数据当成超图来建（如Cocitation 系列想用 HGNN 时要开）",
    )
    parser.add_argument(
        "-use_feature_knn",
        action="store_true",
        default=False,
        help="是否添加特征KNN超边，需配合 -as_hyper 或本身就是超图",
    )
    parser.add_argument(
        "-knn_k",
        type=int,
        default=None,
        help="特征KNN的k；默认按数据集选择，Pubmed=10，Cora=8，其余=2",
    )

    parser.add_argument(
        "-model",
        type=str,
        default="HGNN",
        choices=[
            "HGNN",
            "HyperGCN",
            "HNHN",
            "UniSAGE",
            "UniGAT",
            "UniGIN",
            "HGNNP",
            "AllSet",
            "MLP",
            "DHP",
        ],
        help="model name",
    )
    parser.add_argument("-hidden", type=int, default=64, help="size of hidden layer")
    parser.add_argument(
        "-drop",
        type=float,
        default=None,
        help="dropout rate; model-specific default if omitted",
    )
    parser.add_argument(
        "-unigat_num_heads",
        type=int,
        default=4,
        help="number of attention heads for UniGAT; default is 4",
    )
    parser.add_argument(
        "-teleport_alpha",
        type=float,
        default=0.2,
        help="teleport probability for decoupled propagation; default is 0.2",
    )
    parser.add_argument("-epochs", type=int, default=1500, help="training epoch")
    parser.add_argument("-lr", type=float, default=0.001, help="learning rate")
    parser.add_argument("-wd", type=float, default=0.0, help="weight decay")
    parser.add_argument("-clip_max", type=float, default=2.0, help="gradient clipping max norm")
    parser.add_argument(
        "-criterion",
        type=str,
        default="nll",
        choices=["nll", "ce"],
        help="loss function",
    )
    parser.add_argument("-patience", type=int, default=120, help="patience for early stopping")
    parser.add_argument(
        "-min_epochs_before_early_stop",
        type=int,
        default=200,
        help="minimum number of epochs to train before enabling early stopping",
    )
    parser.add_argument(
        "-early_stop_min_delta",
        type=float,
        default=0.002,
        help="minimum validation improvement required to reset early stopping",
    )
    parser.add_argument(
        "--save_model",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="save model",
    )
    parser.add_argument(
        "-n_per_class", type=int, default=50, help="sample number per class"
    )
    parser.add_argument(
        "-force_training",
        action="store_true",
        default=False,
        help="force training even if pretrained model exists",
    )
    parser.add_argument(
        "--use_bn",
        action="store_true",
        default=False,
        help="whether the model blocks use batch norm",
    )
    parser.add_argument(
        "-num_layers", type=int, default=3, help="number of layers; default is 3"
    )
    parser.add_argument(
        "-residual_rate",
        type=float,
        default=0.7,
        help="residual branch weight; default is 0.7",
    )

    parser.add_argument(
        "-model_dir",
        type=str,
        default="./models_clean/",
        help="model directory",
    )

    args = parser.parse_args()
    main(args)
