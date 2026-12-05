"""Training helpers for smoothed hypergraph neural networks.

Smoothing-parameter convention:
    - ``p_mode`` selects the perturbation mode (``"n"`` or ``"p"``).
    - ``pn`` / ``pe`` are the unified smoothing hyper-parameters:
        * ``p_mode == "n"``: integer counts of nodes / hyperedges to keep.
        * ``p_mode == "p"``: float drop probabilities in ``(0, 1]``.
    - ``train_pn`` / ``train_pe`` are the (possibly milder) values used during
      training; evaluation always uses ``pn`` / ``pe``.
"""

import csv
import os
import time
import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
from copy import deepcopy
from dhg.metrics import GraphVertexClassificationEvaluator as Evaluator
from models import MLP


DEFAULT_BASE_EVAL_SAMPLES = 5
TRAIN_LOG_FIELDNAMES = ("epoch", "train_loss", "noisy_proxy_val_score", "noisy_proxy_test_score", "best_noisy_proxy_val")
TRAIN_SUMMARY_FIELDNAMES = (
    "best_epoch",
    "best_noisy_proxy_val",
    "proxy_test_accuracy",
    "proxy_test_f1_score",
    "proxy_test_f1_score_average_micro",
    "standard_smoothed_clean_acc",
    "final_smoothed_clean_acc_time_seconds",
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
    "base_eval_samples",
    "min_epochs_before_early_stop",
    "early_stop_min_delta",
    "p_mode",
    "pn",
    "pe",
)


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


def build_training_summary(args, best_epoch, best_noisy_proxy_val, proxy_test_res, final_smoothed_clean_acc, final_smoothed_clean_acc_time, total_train_time, avg_epoch_time):
    summary = {
        "best_epoch": int(best_epoch),
        "best_noisy_proxy_val": float(best_noisy_proxy_val),
        "standard_smoothed_clean_acc": float(final_smoothed_clean_acc),
        "final_smoothed_clean_acc_time_seconds": float(final_smoothed_clean_acc_time),
        "total_train_time_seconds": float(total_train_time),
        "avg_epoch_time_seconds": float(avg_epoch_time),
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
        "base_eval_samples": int(get_base_eval_samples(args)),
        "min_epochs_before_early_stop": int(min(args.min_epochs_before_early_stop, args.epochs)),
        "early_stop_min_delta": float(args.early_stop_min_delta),
        "p_mode": str(getattr(args, "p_mode", "n")),
        "pn": float(getattr(args, "pn", 0.0)),
        "pe": float(getattr(args, "pe", 0.0)),
    }
    summary.update(flatten_metric_result(proxy_test_res, "proxy_test"))
    return summary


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


def build_loss(outs, lbls, criterion_name):
    if criterion_name == "ce":
        return F.cross_entropy(outs, lbls)
    if criterion_name == "nll":
        return F.nll_loss(F.log_softmax(outs, dim=1), lbls)
    raise ValueError(f"Unknown criterion: {criterion_name}")


def metric_to_scalar(metric_result):
    if isinstance(metric_result, dict):
        if "accuracy" in metric_result:
            return float(metric_result["accuracy"])
        return float(next(iter(metric_result.values())))
    return float(metric_result)


def train_step(net, X, A, lbls, train_idx, optimizer, epoch, pn, pe, p_mode, criterion_name, clip_max):
    """Execute one training step under smoothing perturbation.

    Args:
        net: the model to train.
        X: node feature matrix.
        A: hypergraph structure.
        lbls: node labels.
        train_idx: indices of training nodes.
        optimizer: PyTorch optimizer.
        epoch: current epoch number (for logging).
        pn, pe: smoothing parameters (mode-specific, see module docstring).
        p_mode: perturbation mode, ``"n"`` or ``"p"``.
        criterion_name: loss function name (``"ce"`` or ``"nll"``).
        clip_max: gradient clipping max norm (None or <=0 to disable).

    Returns:
        The scalar training loss.
    """
    net.train()
    st = time.time()
    optimizer.zero_grad()
    # Training uses a possibly milder smoothing distribution than evaluation.
    outs = net.forward_perturb(X, A, pn, pe, p_mode)
    outs, lbls = outs[train_idx], lbls[train_idx]
    loss = build_loss(outs, lbls, criterion_name)
    loss.backward()
    if clip_max is not None and clip_max > 0:
        torch.nn.utils.clip_grad_norm_(net.parameters(), clip_max)
    optimizer.step()
    print(f"Epoch {epoch:03d}: Loss={loss.item():.5f}, Time={time.time()-st:.3f}s")
    return loss.item()


def average_metric_results(metric_results):
    first_result = metric_results[0]
    if isinstance(first_result, dict):
        return {
            key: sum(float(result[key]) for result in metric_results) / len(metric_results)
            for key in first_result
        }
    return sum(float(result) for result in metric_results) / len(metric_results)


def get_base_eval_samples(args):
    return getattr(args, "base_eval_samples", DEFAULT_BASE_EVAL_SAMPLES)


def majority_vote_label(predictions):
    label_counts = {}
    best_label = predictions[0]
    best_count = 0

    for pred in predictions:
        label_counts[pred] = label_counts.get(pred, 0) + 1
        if label_counts[pred] > best_count:
            best_label = pred
            best_count = label_counts[pred]

    return best_label


@torch.no_grad()
def smoothed_clean_accuracy(net, X, A, lbls, idx, args, save_path=None):
    """Evaluate the standard smoothed clean accuracy on a given index set.

    Args:
        net: the model.
        X: node feature matrix.
        A: hypergraph structure.
        lbls: node labels.
        idx: node indices to evaluate (torch.Tensor or numpy array).
        args: must contain ``p_mode``, ``pn``, ``pe``, and optionally
            ``n_smoothing_train``.
        save_path: if provided, write per-node predictions and vote counts to CSV.

    Returns:
        The scalar accuracy.
    """
    net.eval()
    n_smooth = getattr(args, "n_smoothing_train", 500)
    p_mode = getattr(args, "p_mode", "n")
    pn = getattr(args, "pn")
    pe = getattr(args, "pe")
    top2, count1, count2 = net.smoothed_predict(X, A, n_smooth, pn, pe, p_mode)

    if hasattr(idx, "detach"):
        idx = idx.detach().cpu().numpy()
    elif hasattr(idx, "cpu"):
        idx = idx.cpu().numpy()

    preds_eval = top2[idx, 0]
    labels_eval = lbls[idx].detach().cpu().numpy()
    accuracy = float((preds_eval == labels_eval).mean())

    if save_path is not None:
        top1_counts = np.asarray(count1)[idx]
        top2_counts = np.asarray(count2)[idx]
        with open(save_path, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["smoothed_pred", "label", "top1_count", "top2_count"])
            for pred, label, first_count, second_count in zip(preds_eval, labels_eval, top1_counts, top2_counts):
                writer.writerow([int(pred), int(label), int(first_count), int(second_count)])

    return accuracy


@torch.no_grad()
def infer(net, X, A, lbls, idx, evaluator: Evaluator, args, test=False, save_path=None):
    """Run noisy-proxy inference on a validation/test set.

    Args:
        net: the model.
        X: node feature matrix.
        A: hypergraph structure.
        lbls: node labels.
        idx: node indices to evaluate.
        evaluator: DHG evaluator instance.
        args: must contain ``p_mode``, ``pn``, ``pe``, ``base_eval_samples``.
        test: if True, use evaluator.test() and optionally save per-run predictions.
        save_path: CSV path for per-run predictions when ``test=True``.

    Returns:
        Averaged metric result over multiple perturbed runs.
    """
    net.eval()
    labels_eval = lbls[idx]

    # MLP does not use the hypergraph structure, so a single deterministic forward is enough.
    if isinstance(net, MLP):
        outs = net(X, A)
        outs_eval = outs[idx]
        metric_result = evaluator.test(labels_eval, outs_eval) if test else evaluator.validate(labels_eval, outs_eval)
        if test and save_path is not None:
            labels_list = labels_eval.detach().cpu().tolist()
            preds = outs_eval.argmax(dim=1).detach().cpu().tolist()
            with open(save_path, "w", newline="") as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(["pred_run_1", "label", "majority_vote_pred"])
                for sample_idx, label in enumerate(labels_list):
                    writer.writerow([preds[sample_idx], label, preds[sample_idx]])
        return metric_result

    base_eval_samples = get_base_eval_samples(args)
    metric_results = []
    prediction_runs = []

    p_mode = getattr(args, "p_mode", "n")
    pn = getattr(args, "pn")
    pe = getattr(args, "pe")

    for _ in range(base_eval_samples):
        outs = net.forward_perturb(X, A, pn, pe, p_mode)
        outs_eval = outs[idx]
        metric_results.append(
            evaluator.test(labels_eval, outs_eval) if test else evaluator.validate(labels_eval, outs_eval)
        )
        if test and save_path is not None:
            prediction_runs.append(outs_eval.argmax(dim=1).detach().cpu().tolist())

    if test and save_path is not None and prediction_runs:
        labels_list = labels_eval.detach().cpu().tolist()
        with open(save_path, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(
                [f"pred_run_{idx + 1}" for idx in range(base_eval_samples)] + ["label", "majority_vote_pred"]
            )
            for sample_idx, label in enumerate(labels_list):
                sample_preds = [run_preds[sample_idx] for run_preds in prediction_runs]
                writer.writerow(sample_preds + [label, majority_vote_label(sample_preds)])
    return average_metric_results(metric_results)


def train(net, X, struct, lbl, optimizer, epochs, train_mask, val_mask, test_mask, evaluator, save_path, log_path, save_dir, args):
    """Train a smoothed hypergraph model with early stopping.

    Args:
        net: the model to train.
        X: node feature matrix.
        struct: hypergraph structure.
        lbl: node labels.
        optimizer: PyTorch optimizer.
        epochs: maximum number of training epochs.
        train_mask, val_mask, test_mask: boolean index masks.
        evaluator: DHG evaluator instance.
        save_path: path to save the best model checkpoint.
        log_path: path to the training log CSV.
        save_dir: directory for additional outputs (test CSVs, summary files).
        args: must contain ``p_mode``, ``pn``, ``pe``, ``train_pn``, ``train_pe``,
            and the usual training hyper-parameters.

    Returns:
        None. The best checkpoint is saved to ``save_path``.
    """
    log_records = []
    start_time = time.time()
    best_state, best_epoch, best_noisy_proxy_val = None, 0, float("-inf")
    no_improve_epochs = 0
    min_epochs_before_stop = min(args.min_epochs_before_early_stop, args.epochs)
    early_stop_min_delta = args.early_stop_min_delta
    skip_validation = getattr(args, "skip_validation", False)

    if skip_validation:
        print(
            f"Validation/test evaluation during training is disabled. "
            f"Training for the full {args.epochs} epochs and saving the final model."
        )
    elif isinstance(net, MLP):
        print(
            f"Validation uses deterministic evaluation (MLP). "
            f"Patience counting starts after epoch {min_epochs_before_stop} with min_delta={early_stop_min_delta:.6f}."
        )
    else:
        print(
            f"Validation uses the noisy proxy averaged over {get_base_eval_samples(args)} perturbed runs. "
            f"Patience counting starts after epoch {min_epochs_before_stop} with min_delta={early_stop_min_delta:.6f}."
        )

    p_mode = getattr(args, "p_mode", "n")
    train_pn = getattr(args, "train_pn", args.pn)
    train_pe = getattr(args, "train_pe", args.pe)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_step(
            net,
            X,
            struct,
            lbl,
            train_mask,
            optimizer,
            epoch,
            train_pn,
            train_pe,
            p_mode,
            args.criterion,
            args.clip_max,
        )

        if skip_validation:
            if epoch == 1 or epoch % 50 == 0 or epoch == args.epochs:
                print(f"Epoch {epoch:03d}: train_loss={train_loss:.5f}")
            log_records.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "noisy_proxy_val_score": float("nan"),
                "noisy_proxy_test_score": float("nan"),
                "best_noisy_proxy_val": float("nan"),
            })
            continue

        val_res = infer(net, X, struct, lbl, val_mask, evaluator, args)
        noisy_proxy_val_score = metric_to_scalar(val_res)
        test_res = infer(net, X, struct, lbl, test_mask, evaluator, args)
        noisy_proxy_test_score = metric_to_scalar(test_res)

        if noisy_proxy_val_score > best_noisy_proxy_val + early_stop_min_delta:
            best_noisy_proxy_val = noisy_proxy_val_score
            best_epoch = epoch
            best_state = deepcopy(net.state_dict())
            no_improve_epochs = 0
            if args.save_model:
                torch.save(best_state, save_path)
                print(f"保存最佳模型 @Epoch {epoch} | val={noisy_proxy_val_score:.5f} test={noisy_proxy_test_score:.5f} | {save_path}")
            else:
                print(f"更新最佳模型 @Epoch {epoch} | val={noisy_proxy_val_score:.5f} test={noisy_proxy_test_score:.5f} | 仅保存在内存中")
        elif epoch > min_epochs_before_stop:
            no_improve_epochs += 1

        if epoch > min_epochs_before_stop and no_improve_epochs >= args.patience:
            log_records.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "noisy_proxy_val_score": noisy_proxy_val_score,
                "noisy_proxy_test_score": noisy_proxy_test_score,
                "best_noisy_proxy_val": best_noisy_proxy_val,
            })
            print(f"Early stopping at epoch {epoch} (no improvement for {args.patience} epochs)")
            break

        log_records.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "noisy_proxy_val_score": noisy_proxy_val_score,
            "noisy_proxy_test_score": noisy_proxy_test_score,
            "best_noisy_proxy_val": best_noisy_proxy_val,
        })

    total_train_time = time.time() - start_time
    avg_epoch_time = total_train_time / max(1, len(log_records))

    print(f"\n训练完成！总耗时: {total_train_time:.2f}s, 平均每轮: {avg_epoch_time:.3f}s")

    if skip_validation:
        best_epoch = args.epochs
        best_state = net.state_dict()
        best_noisy_proxy_val = float("nan")
        if args.save_model:
            torch.save(best_state, save_path)
            print(f"Saved final model (no validation) to {save_path}")

    print("\n 训练完成，加载最佳模型进行测试...")
    if args.save_model and os.path.exists(save_path):
        net.load_state_dict(torch.load(save_path, map_location=args.device))
    elif best_state is not None:
        net.load_state_dict(best_state)
    else:
        raise RuntimeError("Best model state was not recorded during training.")
    proxy_test_res = infer(
        net,
        X,
        struct,
        lbl,
        test_mask,
        evaluator,
        args,
        test=True,
        save_path=os.path.join(save_dir, "test_proxy_results.csv"),
    )
    smoothed_clean_start = time.time()
    final_smoothed_clean_acc = smoothed_clean_accuracy(
        net,
        X,
        struct,
        lbl,
        test_mask,
        args,
        save_path=os.path.join(save_dir, "test_results.csv"),
    )
    final_smoothed_clean_acc_time = time.time() - smoothed_clean_start
    if skip_validation:
        print(f"\n 最终结果：Epoch {best_epoch} (trained without validation)")
    else:
        print(f"\n 最终结果：Epoch {best_epoch}, Best noisy proxy val={best_noisy_proxy_val:.5f}")
    print(f"Noisy proxy test metrics: {proxy_test_res}")
    print(f"Standard smoothed clean acc: {final_smoothed_clean_acc:.6f}")
    print(f"Standard smoothed clean acc computation time: {final_smoothed_clean_acc_time:.3f}s")

    summary = build_training_summary(
        args,
        best_epoch,
        best_noisy_proxy_val,
        proxy_test_res,
        final_smoothed_clean_acc,
        final_smoothed_clean_acc_time,
        total_train_time,
        avg_epoch_time,
    )
    save_training_outputs(save_dir, log_path, log_records, summary)