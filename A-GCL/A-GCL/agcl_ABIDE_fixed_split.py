import argparse
import copy
import logging
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from torch_geometric.data import Data, DataLoader

from unsupervised.encoder import TUEncoder
from unsupervised.learning import GInfoMinMax
from unsupervised.view_learner import ViewLearner


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    np.random.seed(seed)
    random.seed(seed)


def build_dataset(bundle_path):
    bundle = np.load(bundle_path, allow_pickle=True).item()
    time_series = bundle["timeseires"].astype(np.float32)
    corr = bundle["corr"].astype(np.float32)
    labels = bundle["label"].astype(np.int64)

    dataset = []
    for sample_ts, sample_corr, label in zip(time_series, corr, labels):
        node_mean = sample_ts.mean(axis=1)
        node_std = sample_ts.std(axis=1)
        node_energy = np.mean(sample_ts ** 2, axis=1)
        x = np.stack([node_mean, node_std, node_energy], axis=1).astype(np.float32)

        edge_index = np.vstack(np.nonzero(np.ones_like(sample_corr, dtype=np.int8)))
        edge_weight = sample_corr[edge_index[0], edge_index[1]].astype(np.float32)

        dataset.append(
            Data(
                x=torch.from_numpy(x),
                edge_index=torch.from_numpy(edge_index).long(),
                edge_weight=torch.from_numpy(edge_weight).float(),
                y=torch.tensor([int(label)], dtype=torch.long),
            )
        )
    return dataset


def scatter_sum(values, index):
    num_segments = int(index.max().item()) + 1
    sums = torch.zeros(num_segments, device=values.device)
    sums.index_add_(0, index, values)
    return sums


def get_embeddings(dataset_slice, encoder, device, batch_size):
    loader = DataLoader(dataset_slice, batch_size=batch_size, shuffle=False)
    return encoder.get_embeddings(loader, device)


def fit_classifier(train_emb, train_y, classifier_name):
    if classifier_name == "linear":
        base = LinearSVC(dual=False, fit_intercept=True, max_iter=10000)
    else:
        base = SVC()

    clf = make_pipeline(
        StandardScaler(),
        GridSearchCV(base, {"C": [0.001, 0.01, 0.1, 1, 10, 100, 1000]}, cv=5, scoring="roc_auc", n_jobs=1),
    )
    clf.fit(train_emb, np.squeeze(train_y))
    return clf


def predict_scores(classifier, emb):
    estimator = classifier
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(emb)
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(emb)[:, 1]
    raise RuntimeError("Classifier does not support decision_function or predict_proba")


def compute_metrics(classifier, emb, y_true):
    y_true = np.squeeze(y_true)
    scores = predict_scores(classifier, emb)
    y_pred = classifier.predict(emb)
    auc = roc_auc_score(y_true, scores)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "auc": auc,
        "f1": f1,
        "sensitivity": tp / (tp + fn + 1e-8),
        "specificity": tn / (tn + fp + 1e-8),
        "confusion_matrix": cm.tolist(),
    }


def evaluate_fixed_split(encoder, dataset, split_path, device, batch_size, classifier_name):
    split = np.load(split_path, allow_pickle=True)
    train_idx, val_idx, test_idx = split["train_idx"], split["val_idx"], split["test_idx"]

    train_set = [dataset[int(i)] for i in train_idx]
    val_set = [dataset[int(i)] for i in val_idx]
    test_set = [dataset[int(i)] for i in test_idx]

    train_emb, train_y = get_embeddings(train_set, encoder, device, batch_size)
    val_emb, val_y = get_embeddings(val_set, encoder, device, batch_size)
    test_emb, test_y = get_embeddings(test_set, encoder, device, batch_size)

    classifier = fit_classifier(train_emb, train_y, classifier_name)
    return compute_metrics(classifier, val_emb, val_y), compute_metrics(classifier, test_emb, test_y)


def run(args):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s", datefmt="%d-%b-%y %H:%M:%S")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    setup_seed(args.seed)

    dataset = build_dataset(args.bundle_path)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    model = GInfoMinMax(
        TUEncoder(
            num_dataset_features=dataset[0].x.shape[1],
            emb_dim=args.emb_dim,
            num_gc_layers=args.num_gc_layers,
            drop_ratio=args.drop_ratio,
            pooling_type=args.pooling_type,
        ),
        args.emb_dim,
    ).to(device)
    model_optimizer = torch.optim.Adam(model.parameters(), lr=args.model_lr)

    view_learner = ViewLearner(
        TUEncoder(
            num_dataset_features=dataset[0].x.shape[1],
            emb_dim=args.emb_dim,
            num_gc_layers=args.num_gc_layers,
            drop_ratio=args.drop_ratio,
            pooling_type=args.pooling_type,
        ),
        mlp_edge_model_dim=args.mlp_edge_model_dim,
    ).to(device)
    view_optimizer = torch.optim.Adam(view_learner.parameters(), lr=args.view_lr)

    best_val_auc = float("-inf")
    best_metrics = None
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model_loss_all = 0.0
        view_loss_all = 0.0
        reg_all = 0.0

        for batch in dataloader:
            batch = batch.to(device)

            view_learner.train()
            view_learner.zero_grad()
            model.eval()

            x, _ = model(batch.batch, batch.x, batch.edge_index, None, batch.edge_weight)
            edge_logits = view_learner(batch.batch, batch.x, batch.edge_index, None, batch.edge_weight)
            temperature = 1.0
            bias = 0.0001
            eps = (bias - (1 - bias)) * torch.rand(edge_logits.size(), device=device) + (1 - bias)
            gate_inputs = (torch.log(eps) - torch.log(1 - eps) + edge_logits) / temperature
            batch_aug_edge_weight = torch.sigmoid(gate_inputs).squeeze()

            x_aug, _ = model(batch.batch, batch.x, batch.edge_index, None, batch_aug_edge_weight)

            row, _ = batch.edge_index
            edge_batch = batch.batch[row]
            edge_drop_out_prob = 1 - batch_aug_edge_weight
            uni, edge_batch_num = edge_batch.unique(return_counts=True)
            sum_pe = scatter_sum(edge_drop_out_prob, edge_batch)
            reg = []
            for b_id in range(args.batch_size):
                if b_id in uni:
                    num_edges = edge_batch_num[uni.tolist().index(b_id)]
                    reg.append(sum_pe[b_id] / num_edges)
            reg = torch.stack(reg).mean()

            view_loss = model.calc_loss(x, x_aug) - (args.reg_lambda * reg)
            view_loss_all += view_loss.item() * batch.num_graphs
            reg_all += reg.item()
            (-view_loss).backward()
            view_optimizer.step()

            model.train()
            view_learner.eval()
            model.zero_grad()

            x, _ = model(batch.batch, batch.x, batch.edge_index, None, batch.edge_weight)
            edge_logits = view_learner(batch.batch, batch.x, batch.edge_index, None, batch.edge_weight)
            eps = (bias - (1 - bias)) * torch.rand(edge_logits.size(), device=device) + (1 - bias)
            gate_inputs = (torch.log(eps) - torch.log(1 - eps) + edge_logits) / temperature
            batch_aug_edge_weight = torch.sigmoid(gate_inputs).squeeze().detach()
            x_aug, _ = model(batch.batch, batch.x, batch.edge_index, None, batch_aug_edge_weight)

            model_loss = model.calc_loss(x, x_aug)
            model_loss_all += model_loss.item() * batch.num_graphs
            model_loss.backward()
            model_optimizer.step()

        logging.info(
            "Epoch %d, Model Loss %.6f, View Loss %.6f, Reg %.6f",
            epoch,
            model_loss_all / len(dataloader),
            view_loss_all / len(dataloader),
            reg_all / len(dataloader),
        )

        if epoch % args.eval_interval == 0:
            model.eval()
            val_metrics, test_metrics = evaluate_fixed_split(
                model.encoder,
                dataset,
                args.split_path,
                device,
                args.batch_size,
                args.downstream_classifier,
            )
            logging.info(
                "Eval epoch %d | Val AUC %.6f | Test AUC %.6f | Test F1 %.6f",
                epoch,
                val_metrics["auc"],
                test_metrics["auc"],
                test_metrics["f1"],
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

    if best_state is not None and args.save_path:
        save_path = Path(args.save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, save_path)

    if best_metrics is None:
        raise RuntimeError("No evaluation was run. Check eval_interval and epochs.")

    print("[A-GCL] model=agcl")
    print(f"  Best val epoch: {best_metrics['epoch']}")
    print(f"  Val AUC: {best_metrics['val_auc']:.6f}")
    print(f"  AUC-ROC: {best_metrics['test_auc']:.6f}")
    print(f"  F1-score: {best_metrics['f1']:.6f}")
    print(f"  Sensitivity: {best_metrics['sensitivity']:.6f}")
    print(f"  Specificity: {best_metrics['specificity']:.6f}")
    print(f"  Confusion matrix: {best_metrics['confusion_matrix']}")


def arg_parse():
    parser = argparse.ArgumentParser(description="A-GCL fixed-split ABIDE runner")
    parser.add_argument("--bundle_path", type=str, required=True)
    parser.add_argument("--split_path", type=str, required=True)
    parser.add_argument("--model_lr", type=float, default=0.0005)
    parser.add_argument("--view_lr", type=float, default=0.0005)
    parser.add_argument("--num_gc_layers", type=int, default=2)
    parser.add_argument("--pooling_type", type=str, default="standard")
    parser.add_argument("--emb_dim", type=int, default=32)
    parser.add_argument("--mlp_edge_model_dim", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--drop_ratio", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--reg_lambda", type=float, default=2.0)
    parser.add_argument("--eval_interval", type=int, default=5)
    parser.add_argument("--downstream_classifier", type=str, default="linear")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--save_path", type=str, default="")
    return parser.parse_args()


if __name__ == "__main__":
    run(arg_parse())
