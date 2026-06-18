import argparse
import copy
import json
import random
import time
from pathlib import Path

import dgl
import numpy as np
import torch
import torch.optim as optim
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from nets.load_net import gnn_model
from train_TUs_graph_classification import train_epoch_sparse as train_epoch


class DGLFormDataset(torch.utils.data.Dataset):
    def __init__(self, graphs, labels):
        self.graph_lists = graphs
        self.graph_labels = labels

    def __getitem__(self, index):
        return self.graph_lists[index], self.graph_labels[index]

    def __len__(self):
        return len(self.graph_lists)


def collate(samples):
    graphs, labels = map(list, zip(*samples))
    return dgl.batch(graphs), torch.tensor(np.array(labels))


def build_dataset(bundle_path):
    bundle = np.load(bundle_path, allow_pickle=True).item()
    corr = bundle["corr"].astype(np.float32)
    labels = bundle["label"].astype(np.int64)

    graphs = []
    graph_labels = []
    for sample_corr, label in zip(corr, labels):
        src, dst = np.nonzero(np.ones_like(sample_corr, dtype=np.int8))
        g = dgl.graph((src, dst), num_nodes=sample_corr.shape[0])
        g.ndata["feat"] = torch.from_numpy(sample_corr.copy()).float()
        edge_feat = np.abs(sample_corr[src, dst]).astype(np.float32)[:, None]
        g.edata["feat"] = torch.from_numpy(edge_feat).float()
        graphs.append(g)
        graph_labels.append(int(label))
    return DGLFormDataset(graphs, graph_labels)


def subset_dataset(dataset, indices):
    graphs = [dataset.graph_lists[int(i)] for i in indices]
    labels = [dataset.graph_labels[int(i)] for i in indices]
    return DGLFormDataset(graphs, labels)


def evaluate_metrics(model, device, data_loader):
    model.eval()
    epoch_loss = 0.0
    probs = []
    preds = []
    labels = []
    with torch.no_grad():
        for iter_idx, (batch_graphs, batch_labels) in enumerate(data_loader):
            batch_graphs = batch_graphs.to(device)
            batch_x = batch_graphs.ndata["feat"].to(device)
            batch_e = batch_graphs.edata["feat"].to(device)
            batch_labels = batch_labels.to(device)
            batch_scores = model.forward(batch_graphs, batch_x, batch_e)
            loss = model.loss(batch_scores, batch_labels)
            epoch_loss += loss.detach().item()

            batch_prob = torch.softmax(batch_scores, dim=1)[:, 1]
            batch_pred = batch_scores.argmax(dim=1)
            probs.extend(batch_prob.cpu().numpy().tolist())
            preds.extend(batch_pred.cpu().numpy().tolist())
            labels.extend(batch_labels.cpu().numpy().tolist())

    labels = np.array(labels)
    preds = np.array(preds)
    probs = np.array(probs)
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "loss": epoch_loss / (iter_idx + 1),
        "auc": roc_auc_score(labels, probs),
        "f1": f1_score(labels, preds),
        "sensitivity": tp / (tp + fn + 1e-8),
        "specificity": tn / (tn + fp + 1e-8),
        "confusion_matrix": cm.tolist(),
    }


def load_config(config_path):
    with open(config_path) as f:
        return json.load(f)


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def run(args):
    config = load_config(args.config)
    params = config["params"]
    net_params = config["net_params"]
    device = torch.device("cuda" if torch.cuda.is_available() and args.use_gpu else "cpu")
    if args.epochs is not None:
        params["epochs"] = args.epochs

    setup_seed(params["seed"])
    dataset = build_dataset(args.bundle_path)
    split = np.load(args.split_path, allow_pickle=True)
    trainset = subset_dataset(dataset, split["train_idx"])
    valset = subset_dataset(dataset, split["val_idx"])
    testset = subset_dataset(dataset, split["test_idx"])

    net_params["device"] = device
    net_params["batch_size"] = params["batch_size"]
    net_params["in_dim"] = dataset.graph_lists[0].ndata["feat"].shape[1]
    net_params["edge_dim"] = dataset.graph_lists[0].edata["feat"][0].shape[0]
    net_params["n_classes"] = len(np.unique(dataset.graph_labels))
    net_params["node_num"] = dataset.graph_lists[0].number_of_nodes()
    net_params["max_num_node"] = net_params["node_num"]
    net_params["assign_dim"] = int(net_params["max_num_node"] * net_params.get("pool_ratio", 0.5)) * params["batch_size"]
    net_params["total_param"] = 0
    net_params["contrast"] = args.contrast
    net_params["lambda1"] = args.lambda1
    net_params["learnable_q"] = args.learnable_q

    model = gnn_model("ContrastPool", net_params).to(device)
    model.cal_contrast(trainset, device)
    optimizer = optim.Adam(model.parameters(), lr=params["init_lr"], weight_decay=params["weight_decay"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=params["lr_reduce_factor"],
        patience=params["lr_schedule_patience"],
        verbose=True,
    )

    train_loader = DataLoader(trainset, batch_size=params["batch_size"], shuffle=True, drop_last=True, collate_fn=collate)
    val_loader = DataLoader(valset, batch_size=params["batch_size"], shuffle=False, drop_last=False, collate_fn=collate)
    test_loader = DataLoader(testset, batch_size=params["batch_size"], shuffle=False, drop_last=False, collate_fn=collate)

    best_val_auc = float("-inf")
    best_state = None
    best_metrics = None

    with tqdm(range(params["epochs"])) as progress:
        for epoch in progress:
            train_loss, train_acc, optimizer = train_epoch(model, optimizer, device, train_loader, epoch)
            val_metrics = evaluate_metrics(model, device, val_loader)
            test_metrics = evaluate_metrics(model, device, test_loader)

            progress.set_postfix(
                train_loss=train_loss,
                val_auc=val_metrics["auc"],
                test_auc=test_metrics["auc"],
            )

            if val_metrics["auc"] > best_val_auc:
                best_val_auc = val_metrics["auc"]
                best_state = copy.deepcopy(model.state_dict())
                best_metrics = {
                    "epoch": epoch,
                    "val_auc": val_metrics["auc"],
                    "test_auc": test_metrics["auc"],
                    "f1": test_metrics["f1"],
                    "sensitivity": test_metrics["sensitivity"],
                    "specificity": test_metrics["specificity"],
                    "confusion_matrix": test_metrics["confusion_matrix"],
                }

            scheduler.step(val_metrics["loss"])
            if optimizer.param_groups[0]["lr"] < params["min_lr"]:
                break

    if args.save_path and best_state is not None:
        save_path = Path(args.save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, save_path)

    if best_metrics is None:
        raise RuntimeError("ContrastPool run did not produce evaluation metrics")

    print("[ContrastPool] model=contrastpool")
    print(f"  Best val epoch: {best_metrics['epoch']}")
    print(f"  Val AUC: {best_metrics['val_auc']:.6f}")
    print(f"  AUC-ROC: {best_metrics['test_auc']:.6f}")
    print(f"  F1-score: {best_metrics['f1']:.6f}")
    print(f"  Sensitivity: {best_metrics['sensitivity']:.6f}")
    print(f"  Specificity: {best_metrics['specificity']:.6f}")
    print(f"  Confusion matrix: {best_metrics['confusion_matrix']}")


def parse_args():
    parser = argparse.ArgumentParser(description="ContrastPool fixed-split runner")
    parser.add_argument("--config", required=True)
    parser.add_argument("--bundle_path", required=True)
    parser.add_argument("--split_path", required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--contrast", action="store_true", default=False)
    parser.add_argument("--lambda1", type=float, default=0.001)
    parser.add_argument("--learnable_q", action="store_true", default=False)
    parser.add_argument("--save_path", default="")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
