# -*- coding: utf-8 -*-
import argparse
import copy
import json
import sys
from pathlib import Path
from timeit import default_timer as timer

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Model.models import GraphTransformer
from Model.utils import count_parameters


class BrainGraphDataset(Dataset):
    def __init__(self, tensors, indices):
        self.timeseries = tensors["timeseries"][indices]
        self.adj = tensors["adj"][indices]
        self.ve = tensors["ve"][indices]
        self.update_x = tensors["update_x"][indices]
        self.labels = tensors["labels"][indices]

    def __len__(self):
        return int(self.labels.shape[0])

    def __getitem__(self, index):
        return (
            torch.from_numpy(self.timeseries[index]),
            torch.from_numpy(self.adj[index]),
            torch.from_numpy(self.ve[index]),
            torch.from_numpy(self.update_x[index]),
            torch.tensor(self.labels[index], dtype=torch.long),
        )


def load_args():
    parser = argparse.ArgumentParser(
        description="BioBGT on ABIDE Craddock",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", type=Path, default=Path("/home/user/ankit/Brain_graph1/ABIDE_data/Craddock"))
    parser.add_argument("--split-file", type=Path, default=Path("/home/user/ankit/Brain_graph1/common_splits/Craddock/abide_craddock_site_70_10_20_seed42.npz"))
    parser.add_argument("--cache-file", type=Path, default=Path("/home/user/ankit/Brain_graph1/Biobgt/cache/abide_craddock_biobgt.npz"))
    parser.add_argument("--outdir", type=Path, default=Path("/home/user/ankit/Brain_graph1/Biobgt/results/abide_craddock"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dim-hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--edge-dim", type=int, default=128)
    parser.add_argument("--threshold", type=float, default=0.2, help="absolute correlation threshold for graph edges")
    parser.add_argument("--max-rois", type=int, default=200, help="fixed ROI count; samples are padded or truncated")
    parser.add_argument("--timepoints", type=int, default=200, help="fixed time length; samples are padded or truncated")
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--amp", action="store_true", help="use CUDA automatic mixed precision")
    parser.add_argument("--patience", type=int, default=30, help="early stopping patience in epochs; <=0 disables")
    parser.add_argument("--min-delta", type=float, default=0.0, help="minimum validation improvement for early stopping")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--force-rebuild-cache", action="store_true")
    return parser.parse_args()


def resolve_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_arg)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return device


def sorted_npz_keys(npz):
    return sorted(npz.files, key=lambda key: int(key.split("_")[1]))


def fit_to_shape(sample, timepoints, rois):
    sample = sample.astype(np.float32)
    fitted = np.zeros((timepoints, rois), dtype=np.float32)
    t = min(timepoints, sample.shape[0])
    r = min(rois, sample.shape[1])
    fitted[:t, :r] = sample[:t, :r]
    return fitted


def corrcoef_features(sample, rois):
    valid = np.abs(sample).sum(axis=0) > 0
    corr = np.zeros((rois, rois), dtype=np.float32)
    if valid.sum() > 1:
        corr_valid = np.corrcoef(sample[:, valid], rowvar=False)
        corr_valid = np.nan_to_num(corr_valid, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        corr[np.ix_(valid, valid)] = corr_valid
    np.fill_diagonal(corr, 0.0)
    return corr


def node_importance(adj):
    degree = adj.sum(axis=1, keepdims=True)
    max_degree = float(degree.max())
    if max_degree > 0:
        degree = degree / max_degree
    return degree.astype(np.float32)


def prepare_cache(args):
    if args.cache_file.exists() and not args.force_rebuild_cache:
        data = np.load(args.cache_file, allow_pickle=True)
        cached = {key: data[key] for key in data.files}
        expected_shapes = {
            "timeseries": (None, args.timepoints, args.max_rois),
            "adj": (None, args.max_rois, args.max_rois),
            "ve": (None, args.max_rois, 1),
            "update_x": (None, args.max_rois, args.dim_hidden),
        }
        valid = all(key in cached for key in [*expected_shapes, "labels"])
        for key, shape in expected_shapes.items():
            if not valid:
                break
            actual = cached[key].shape
            valid = len(actual) == len(shape) and all(s is None or a == s for a, s in zip(actual, shape))
        if valid:
            return cached
        print(f"Ignoring incompatible cache: {args.cache_file}")

    x_path = args.data_dir / "X.npz"
    y_path = args.data_dir / "Y.npy"
    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(f"Expected X.npz and Y.npy in {args.data_dir}")

    signals = np.load(x_path, allow_pickle=True)
    keys = sorted_npz_keys(signals)
    labels = np.load(y_path, allow_pickle=True).astype(np.int64)

    n_subjects = len(keys)
    timeseries = np.zeros((n_subjects, args.timepoints, args.max_rois), dtype=np.float32)
    adj = np.zeros((n_subjects, args.max_rois, args.max_rois), dtype=np.float32)
    ve = np.zeros((n_subjects, args.max_rois, 1), dtype=np.float32)
    update_x = np.zeros((n_subjects, args.max_rois, args.dim_hidden), dtype=np.float32)

    for idx, key in enumerate(keys):
        sample = fit_to_shape(signals[key], args.timepoints, args.max_rois)
        corr = corrcoef_features(sample, args.max_rois)
        graph = (np.abs(corr) >= args.threshold).astype(np.float32)
        np.fill_diagonal(graph, 0.0)
        timeseries[idx] = sample
        adj[idx] = graph
        ve[idx] = node_importance(graph)
        feature_width = min(args.dim_hidden, sample.shape[0])
        update_x[idx, :, :feature_width] = sample.T[:, :feature_width]
        if args.dim_hidden > feature_width:
            update_x[idx, :, feature_width:] = ve[idx]

    args.cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.cache_file,
        timeseries=timeseries,
        adj=adj,
        ve=ve,
        update_x=update_x,
        labels=labels,
    )
    return {
        "timeseries": timeseries,
        "adj": adj,
        "ve": ve,
        "update_x": update_x,
        "labels": labels,
    }


def load_splits(split_file):
    split = np.load(split_file, allow_pickle=True)
    return split["train_idx"], split["val_idx"], split["test_idx"]


def make_loader(tensors, indices, batch_size, shuffle, num_workers):
    dataset = BrainGraphDataset(tensors, indices)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, drop_last=False)


def batch_to_outputs(model, batch, device):
    timeseries, adj, ve, update_x, _ = batch
    timeseries = timeseries.to(device)
    adj = adj.to(device)
    ve = ve.to(device)
    update_x = update_x.to(device)

    outputs = []
    for idx in range(timeseries.shape[0]):
        edge_index = torch.nonzero(adj[idx] > 0, as_tuple=False).t().contiguous()
        if edge_index.numel() == 0:
            edge_index = torch.arange(timeseries.shape[2], device=device).repeat(2, 1)
        graph_data = [
            timeseries[idx].T.contiguous(),
            edge_index,
            ve[idx],
            update_x[idx],
        ]
        node_logits = model(graph_data)
        outputs.append(node_logits.mean(dim=0))
    return torch.stack(outputs, dim=0)


def train_epoch(model, loader, criterion, optimizer, device, scaler, use_amp):
    model.train()
    running_loss = 0.0
    for batch in loader:
        labels = batch[-1].to(device)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = batch_to_outputs(model, batch, device)
            loss = criterion(logits, labels)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        running_loss += loss.item() * labels.shape[0]
    return running_loss / len(loader.dataset)


def eval_epoch(model, loader, criterion, device, use_amp=False):
    model.eval()
    running_loss = 0.0
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            labels = batch[-1].to(device)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = batch_to_outputs(model, batch, device)
                loss = criterion(logits, labels)
            running_loss += loss.item() * labels.shape[0]
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    prob = torch.softmax(logits, dim=-1)[:, 1].numpy()
    pred = logits.argmax(dim=-1).numpy()
    true = labels.numpy()
    acc = float((pred == true).mean())
    cm = confusion_matrix(true, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sensitivity = float(tp / (tp + fn)) if (tp + fn) else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
    try:
        auc = float(roc_auc_score(true, prob))
    except ValueError:
        auc = float("nan")
    return {
        "loss": running_loss / len(loader.dataset),
        "acc": acc,
        "auc": auc,
        "f1": float(f1_score(true, pred, zero_division=0)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "confusion_matrix": cm.tolist(),
    }


def main():
    args = load_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    tensors = prepare_cache(args)
    train_idx, val_idx, test_idx = load_splits(args.split_file)
    device = resolve_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if use_amp else None

    train_loader = make_loader(tensors, train_idx, args.batch_size, True, args.num_workers)
    val_loader = make_loader(tensors, val_idx, args.batch_size, False, args.num_workers)
    test_loader = make_loader(tensors, test_idx, args.batch_size, False, args.num_workers)

    model = GraphTransformer(
        in_size=args.timepoints,
        num_class=2,
        d_model=args.dim_hidden,
        num_heads=args.num_heads,
        dim_feedforward=2 * args.dim_hidden,
        dropout=args.dropout,
        num_layers=args.num_layers,
        batch_norm=True,
        abs_pe_dim=0,
        num_edge_features=args.timepoints,
        edge_dim=args.edge_dim,
        in_embed=False,
        edge_embed=False,
        global_pool="mean",
    ).to(device)

    print(args)
    print(f"Using device: {device}; amp={use_amp}; early_stopping_patience={args.patience}")
    print(f"Data: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
    print(f"Prepared tensors: timeseries={tensors['timeseries'].shape} adj={tensors['adj'].shape}")
    print(f"Total number of parameters: {count_parameters(model)}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, args.epochs - args.warmup))

    args.outdir.mkdir(parents=True, exist_ok=True)
    best_val_auc = -float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    best_epoch = 0
    bad_epochs = 0
    stopped_early = False
    logs = []
    start = timer()

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, scaler, use_amp)
        val_metrics = eval_epoch(model, val_loader, criterion, device, use_amp)
        test_metrics = eval_epoch(model, test_loader, criterion, device, use_amp)
        if epoch > args.warmup:
            scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "val_auc": val_metrics["auc"],
            "test_loss": test_metrics["loss"],
            "test_acc": test_metrics["acc"],
            "test_auc": test_metrics["auc"],
            "test_f1": test_metrics["f1"],
            "test_confusion_matrix": test_metrics["confusion_matrix"],
        }
        logs.append(row)
        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"train_loss={train_loss:.4f} val_auc={val_metrics['auc']:.4f} "
            f"val_acc={val_metrics['acc']:.4f} test_auc={test_metrics['auc']:.4f} "
            f"test_acc={test_metrics['acc']:.4f}"
        )

        val_key = val_metrics["auc"] if not np.isnan(val_metrics["auc"]) else val_metrics["acc"]
        if val_key > best_val_auc + args.min_delta:
            best_val_auc = val_key
            best_epoch = epoch
            bad_epochs = 0
            best_weights = copy.deepcopy(model.state_dict())
            torch.save({"args": vars(args), "state_dict": best_weights}, args.outdir / "best_model.pth")
        else:
            bad_epochs += 1
            if args.patience > 0 and bad_epochs >= args.patience:
                stopped_early = True
                print(f"Early stopping at epoch {epoch}; best_epoch={best_epoch}, best_val_auc={best_val_auc:.4f}")
                break

    model.load_state_dict(best_weights)
    final_metrics = eval_epoch(model, test_loader, criterion, device, use_amp)
    total_time = timer() - start

    pd.DataFrame(logs).to_csv(args.outdir / "logs.csv", index=False)
    with open(args.outdir / "results.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "test": final_metrics,
                "best_val_auc": best_val_auc,
                "best_epoch": best_epoch,
                "stopped_early": stopped_early,
                "total_time": total_time,
                "device": str(device),
                "amp": use_amp,
                "split_file": str(args.split_file),
            },
            handle,
            indent=2,
        )

    print("Testing with best validation checkpoint")
    print(json.dumps(final_metrics, indent=2))
    print(f"Saved results to {args.outdir}")


if __name__ == "__main__":
    main()
