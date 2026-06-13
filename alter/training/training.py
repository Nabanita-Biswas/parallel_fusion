from alter.utils import accuracy, TotalMeter, count_params, isfloat
import torch
import numpy as np
from pathlib import Path
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, confusion_matrix
from sklearn.metrics import precision_recall_fscore_support, classification_report
from alter.utils import continus_mixup_data
from alter.utils.wandb_compat import wandb
from omegaconf import DictConfig
from typing import List
import torch.utils.data as utils
from alter.components import LRScheduler
import logging


class Train:

    def __init__(self, cfg: DictConfig,
                 model: torch.nn.Module,
                 optimizers: List[torch.optim.Optimizer],
                 lr_schedulers: List[LRScheduler],
                 dataloaders: List[utils.DataLoader],
                 logger: logging.Logger) -> None:

        self.config = cfg
        self.logger = logger
        self.model = model
        self.logger.info(f'#model params: {count_params(self.model)}')
        self.train_dataloader, self.val_dataloader, self.test_dataloader = dataloaders
        self.epochs = cfg.training.epochs
        self.total_steps = cfg.total_steps
        self.optimizers = optimizers
        self.lr_schedulers = lr_schedulers
        self.loss_fn = torch.nn.CrossEntropyLoss(reduction='sum')
        self.save_path = Path(cfg.log_path) / cfg.unique_id
        self.save_learnable_graph = cfg.save_learnable_graph
        self.device = torch.device(cfg.device)

        self.init_meters()

    def init_meters(self):
        self.train_loss, self.val_loss,\
            self.test_loss, self.train_accuracy,\
            self.val_accuracy, self.test_accuracy = [
                TotalMeter() for _ in range(6)]

    def reset_meters(self):
        for meter in [self.train_accuracy, self.val_accuracy,
                      self.test_accuracy, self.train_loss,
                      self.val_loss, self.test_loss]:
            meter.reset()

    def train_per_epoch(self, optimizer, lr_scheduler):
        self.model.train()

        for time_series, node_feature, label in self.train_dataloader:
            label = label.float()
            self.current_step += 1

            lr_scheduler.update(optimizer=optimizer, step=self.current_step)

            time_series = time_series.to(self.device)
            node_feature = node_feature.to(self.device)
            label = label.to(self.device)

            if self.config.preprocess.continus:
                time_series, node_feature, label = continus_mixup_data(
                    time_series, node_feature, y=label)

            predict = self.model(time_series, node_feature)

            loss = self.loss_fn(predict, label)

            self.train_loss.update_with_weight(loss.item(), label.shape[0])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            top1 = accuracy(predict, label[:, 1])[0]
            self.train_accuracy.update_with_weight(top1, label.shape[0])
            # wandb.log({"LR": lr_scheduler.lr,
            #            "Iter loss": loss.item()})

    def _select_threshold(self, labels, probabilities):
        metric_name = getattr(self.config.training, "threshold_metric", "f1")
        thresholds = np.linspace(0.05, 0.95, 181)
        best_threshold = 0.5
        best_score = float("-inf")

        for threshold in thresholds:
            prediction = (probabilities > threshold).astype(np.int64)
            if metric_name == "balanced_accuracy":
                score = balanced_accuracy_score(labels, prediction)
            elif metric_name == "f1":
                score = precision_recall_fscore_support(
                    labels, prediction, average='micro', zero_division=0)[2]
            else:
                raise ValueError("training.threshold_metric must be 'f1' or 'balanced_accuracy'")

            if score > best_score:
                best_score = score
                best_threshold = float(threshold)
        return best_threshold, best_score

    def test_per_epoch(self, dataloader, loss_meter, acc_meter, threshold=0.5, tune_threshold=False):
        labels = []
        result = []

        self.model.eval()

        for time_series, node_feature, label in dataloader:
            time_series = time_series.to(self.device)
            node_feature = node_feature.to(self.device)
            label = label.to(self.device)
            output = self.model(time_series, node_feature)

            label = label.float()

            loss = self.loss_fn(output, label)
            loss_meter.update_with_weight(
                loss.item(), label.shape[0])
            top1 = accuracy(output, label[:, 1])[0]
            acc_meter.update_with_weight(top1, label.shape[0])
            result += F.softmax(output, dim=1)[:, 1].tolist()
            labels += label[:, 1].tolist()

        auc = roc_auc_score(labels, result)
        result, labels = np.array(result), np.array(labels)
        selected_threshold = threshold
        threshold_score = None
        if tune_threshold:
            selected_threshold, threshold_score = self._select_threshold(labels, result)

        prediction = (result > selected_threshold).astype(np.int64)
        tn, fp, fn, tp = confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
        metric = precision_recall_fscore_support(
            labels, prediction, average='micro', zero_division=0)

        report = classification_report(
            labels, prediction, output_dict=True, zero_division=0)

        recall = [0, 0]
        for k in report:
            if isfloat(k):
                recall[int(float(k))] = report[k]['recall']
        return {
            "auc": auc,
            "accuracy": float((prediction == labels).mean() * 100.0),
            "precision": metric[0],
            "recall": metric[1],
            "f1": metric[2],
            "support": metric[3],
            "specificity": recall[0],
            "sensitivity": recall[1],
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
            "threshold": selected_threshold,
            "threshold_score": threshold_score,
        }

    def generate_save_learnable_matrix(self):

        # wandb.log({'heatmap_with_text': wandb.plots.HeatMap(x_labels, y_labels, matrix_values, show_text=False)})
        learable_matrixs = []

        labels = []

        for time_series, node_feature, label in self.test_dataloader:
            label = label.long()
            time_series = time_series.to(self.device)
            node_feature = node_feature.to(self.device)
            label = label.to(self.device)
            _, learable_matrix, _ = self.model(time_series, node_feature)

            learable_matrixs.append(learable_matrix.cpu().detach().numpy())
            labels += label.tolist()

        self.save_path.mkdir(exist_ok=True, parents=True)
        np.save(self.save_path/"learnable_matrix.npy", {'matrix': np.vstack(
            learable_matrixs), "label": np.array(labels)}, allow_pickle=True)

    def save_result(self, results: torch.Tensor):
        self.save_path.mkdir(exist_ok=True, parents=True)
        np.save(self.save_path/"training_process.npy",
                results, allow_pickle=True)

        torch.save(self.model.state_dict(), self.save_path/"model.pt")

    def train(self):
        training_process = []
        self.current_step = 0
        best_val_auc = float("-inf")
        best_epoch = -1
        for epoch in range(self.epochs):
            self.reset_meters()
            self.train_per_epoch(self.optimizers[0], self.lr_schedulers[0])
            tune_threshold = getattr(self.config.training, "tune_threshold", False)
            val_result = self.test_per_epoch(self.val_dataloader,
                                             self.val_loss, self.val_accuracy,
                                             tune_threshold=tune_threshold)

            test_result = self.test_per_epoch(self.test_dataloader,
                                              self.test_loss, self.test_accuracy,
                                              threshold=val_result["threshold"])

            self.logger.info(" | ".join([
                f'Epoch[{epoch}/{self.epochs}]',
                f'Train Loss:{self.train_loss.avg: .3f}',
                f'Train Accuracy:{self.train_accuracy.avg: .3f}%',
                f'Test Loss:{self.test_loss.avg: .3f}',
                f'Test Accuracy:{test_result["accuracy"]: .3f}%',
                f'Val AUC:{val_result["auc"]:.4f}',
                f'Test AUC:{test_result["auc"]:.4f}',
                f'Test Sen:{test_result["sensitivity"]:.4f}',
                f'Thr:{test_result["threshold"]:.3f}',
                f'LR:{self.lr_schedulers[0].lr:.4f}'
            ]))

            wandb.log({
                "Train Loss": self.train_loss.avg,
                "Train Accuracy": self.train_accuracy.avg,
                "Test Loss": self.test_loss.avg,
                "Test Accuracy": test_result["accuracy"],
                "Val AUC": val_result["auc"],
                "Test AUC": test_result["auc"],
                'Test Sensitivity': test_result["sensitivity"],
                'Test Specificity': test_result["specificity"],
                'micro F1': test_result["f1"],
                'micro recall': test_result["recall"],
                'micro precision': test_result["precision"],
            })

            is_best = val_result["auc"] > best_val_auc
            if is_best:
                best_val_auc = val_result["auc"]
                best_epoch = epoch
                self.save_path.mkdir(exist_ok=True, parents=True)
                torch.save(self.model.state_dict(), self.save_path/"best_model.pt")

            training_process.append({
                "Epoch": epoch,
                "Train Loss": self.train_loss.avg,
                "Train Accuracy": self.train_accuracy.avg,
                "Test Loss": self.test_loss.avg,
                "Test Accuracy": test_result["accuracy"],
                "Test AUC": test_result["auc"],
                'Test Sensitivity': test_result["sensitivity"],
                'Test Specificity': test_result["specificity"],
                'micro F1': test_result["f1"],
                'micro recall': test_result["recall"],
                'micro precision': test_result["precision"],
                'TN': test_result["tn"],
                'FP': test_result["fp"],
                'FN': test_result["fn"],
                'TP': test_result["tp"],
                'Confusion Matrix': test_result["confusion_matrix"],
                'Threshold': test_result["threshold"],
                'Val Threshold Score': val_result["threshold_score"],
                "Val AUC": val_result["auc"],
                "Val Loss": self.val_loss.avg,
                "Is Best Val Epoch": is_best,
                "Best Val AUC So Far": best_val_auc,
            })

        if self.save_learnable_graph:
            self.generate_save_learnable_matrix()
        self.save_result(training_process)
