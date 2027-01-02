import datetime
import json
import logging
import os
from torchvision.models import resnet18, ResNet18_Weights
import numpy as np
import torch as tc
from sklearn.metrics import roc_auc_score, f1_score
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from config.config import (INPUT_CHANNELS, CHANNEL_SIZES, IMG_SIZE, EPOCHS, BATCH_SIZE, PATH_MODEL,
                           PATH_HISTORY, PATH_CKPT, LABELS, NUM_WORKERS, SEED)


class XrayAgent(tc.nn.Module):

    def __init__(self, lr: float = 1e-3, patience: int = 5, min_delta: float = 1e-3, labels=None):
        super().__init__()
        self.labels = list(labels or LABELS)
        self.num_labels = len(self.labels)
        self.input_channels = INPUT_CHANNELS
        self.channel_sizes = CHANNEL_SIZES
        self.size = IMG_SIZE
        self.epochs = EPOCHS
        self.device = tc.device("cuda" if tc.cuda.is_available() else "cpu")
        self.pool_size = 1
        self.feature_extractor = self._build_feature_extractor()
        self.classifier = self._build_classifier()
        self.batch_size = BATCH_SIZE
        self.path = PATH_MODEL
        self.path_ckpt = PATH_CKPT
        self.path_history = PATH_HISTORY
        self.num_workers = NUM_WORKERS
        self.to(self.device)

        self.lr = lr
        self.patience = patience
        self.min_delta = min_delta

        self.hparams = {
            "lr": self.lr,
            "optimizer": "Adam",
            "batch_size": self.batch_size,
            "epochs_limit": self.epochs,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "channel_sizes": str(self.channel_sizes),
            "dropout": 0.3,
            "img_size": self.size,
            "num_labels": self.num_labels,
            "model": "resnet18",
        }
        self.tb_dir = None

    def _build_feature_extractor(self):
        net = resnet18(weights=ResNet18_Weights.DEFAULT)
        conv = tc.nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        conv.weight.data = net.conv1.weight.data.sum(dim=1, keepdim=True)  # RGB -> 1 kanał
        net.conv1 = conv
        return tc.nn.Sequential(*list(net.children())[:-2],
                                tc.nn.AdaptiveAvgPool2d(self.pool_size))

    def _build_classifier(self):
        flattened_size = self.channel_sizes[-1] * self.pool_size ** 2
        return tc.nn.Sequential(tc.nn.Flatten(), tc.nn.Dropout(0.3),
                                tc.nn.Linear(flattened_size, self.num_labels))

    def forward(self, x):
        return self.classifier(self.feature_extractor(x))

    @staticmethod
    def compute_pos_weight(counts: dict, labels) -> tc.Tensor:
        n = counts["n"]
        weights = [(n - counts[l]) / max(counts[l], 1) for l in labels]
        return tc.tensor(weights, dtype=tc.float32)

    def _make_loader(self, dataset, shuffle):
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle,
                          num_workers=self.num_workers, pin_memory=self.device.type == "cuda")

    def fit(self, train_ds, val_ds, pos_weight) -> dict:
        tc.manual_seed(SEED)
        pos_weight = pos_weight.to(self.device)
        criterion = tc.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = tc.optim.Adam(self.parameters(), lr=self.lr)
        train_loader = self._make_loader(train_ds, True)
        val_loader = self._make_loader(val_ds, False)
        self.hparams.update({"train_size": len(train_ds), "val_size": len(val_ds)})
        logging.info(f"Hyperparameters: {self.hparams}")
        writer = self._create_writer()

        history = self._empty_history()
        best = {"loss": float("inf"), "auroc": 0.0, "epoch": 0}
        patience_counter = 0
        try:
            for epoch in range(self.epochs):
                train = self._train_one_epoch(train_loader, criterion, optimizer)
                val = self._evaluate_loader(val_loader, criterion)
                self._record_epoch(history, writer, train, val, epoch)

                if best["loss"] - val["loss"] > self.min_delta:
                    best.update(loss=val["loss"], auroc=val["auroc_macro"], epoch=epoch + 1)
                    self._save_checkpoint(self.path, epoch, optimizer, best)   # best model -> disk
                    patience_counter = 0
                else:
                    patience_counter += 1
                self._save_checkpoint(self.path_ckpt, epoch, optimizer, best)  # last state -> disk (resume)

                logging.info(f"Epoch [{epoch + 1}/{self.epochs}] - train loss: {train['loss']:.4f} | "
                             f"train AUROC: {train['auroc_macro']:.4f} | val loss: {val['loss']:.4f} | "
                             f"val AUROC: {val['auroc_macro']:.4f} | val F1: {val['f1_macro']:.4f}")
                if patience_counter >= self.patience:
                    logging.info(f"Early stopping at epoch {epoch + 1}")
                    break
            self._finish_training(best, history, writer)
        finally:
            writer.close()
        return history

    def _train_one_epoch(self, loader, criterion, optimizer) -> dict:
        self.train()
        total, n, probs, targets = 0.0, 0, [], []
        for batch_X, batch_y in loader:
            batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
            optimizer.zero_grad()
            logits = self.forward(batch_X)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            total += loss.item() * batch_X.size(0)
            n += batch_X.size(0)
            probs.append(tc.sigmoid(logits).detach().cpu().numpy())
            targets.append(batch_y.cpu().numpy())
        result = self._score(np.vstack(targets), np.vstack(probs), self.labels)
        result["loss"] = total / max(n, 1)
        return result

    def _evaluate_loader(self, loader, criterion=None) -> dict:
        self.eval()
        probs, targets, total, n = [], [], 0.0, 0
        with tc.no_grad():
            for batch_X, batch_y in loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                logits = self.forward(batch_X)
                if criterion is not None:
                    total += criterion(logits, batch_y).item() * batch_X.size(0)
                n += batch_X.size(0)
                probs.append(tc.sigmoid(logits).cpu().numpy())
                targets.append(batch_y.cpu().numpy())
        probs, targets = np.vstack(probs), np.vstack(targets)
        result = self._score(targets, probs, self.labels)
        result["loss"] = total / max(n, 1)
        return result

    @staticmethod
    def _score(targets, probs, labels) -> dict:
        preds = (probs > 0.5).astype(int)
        auroc, f1 = {}, {}
        for i, label in enumerate(labels):
            y = targets[:, i]
            auroc[label] = float(roc_auc_score(y, probs[:, i])) if len(np.unique(y)) == 2 else float("nan")
            f1[label] = float(f1_score(y, preds[:, i], zero_division=0))
        valid = [v for v in auroc.values() if not np.isnan(v)]
        return {
            "auroc": auroc,
            "f1": f1,
            "auroc_macro": float(np.mean(valid)) if valid else 0.0,
            "f1_macro": float(np.mean(list(f1.values()))),
        }

    def _create_writer(self):
        run_name = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.tb_dir = os.path.join(self.path_history, "tb", run_name)
        return SummaryWriter(log_dir=self.tb_dir)

    @staticmethod
    def _empty_history() -> dict:
        keys = ["loss", "auroc_macro", "f1_macro"]
        return {**{k: [] for k in keys}, **{f"val_{k}": [] for k in keys}}

    @staticmethod
    def _record_epoch(history, writer, train, val, epoch):
        for k in ("loss", "auroc_macro", "f1_macro"):
            history[k].append(train[k])
            history[f"val_{k}"].append(val[k])
            writer.add_scalars(k, {"train": train[k], "val": val[k]}, epoch)  # train vs val on one plot
        for label, value in val["auroc"].items():
            if not np.isnan(value):
                writer.add_scalar(f"val_auroc/{label}", value, epoch)

    def _save_checkpoint(self, path, epoch, optimizer, best):
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            tc.save({"model": self.state_dict(), "optimizer": optimizer.state_dict(),
                     "epoch": epoch + 1, "best": best}, path)
        except Exception as e:
            logging.error(f"We cannot save the checkpoint {path}: {e}")

    def _finish_training(self, best, history, writer):
        self.load_model()  # go back to the best weights saved on disk
        self.hparams.update({"best_epoch": best["epoch"], "best_val_loss": float(best["loss"]),
                             "stopped_at_epoch": len(history["loss"])})
        logging.info(f"Best epoch: {best['epoch']}, best val loss: {best['loss']:.4f}, "
                     f"best val AUROC: {best['auroc']:.4f}")
        result_keys = ("best_epoch", "best_val_loss", "stopped_at_epoch")
        settings = {k: (v if isinstance(v, (int, float, str, bool)) else str(v))
                    for k, v in self.hparams.items() if k not in result_keys}
        writer.add_hparams(settings, {"hparam/val_loss": float(best["loss"]),
                                      "hparam/val_auroc": float(best["auroc"]),
                                      "hparam/best_epoch": best["epoch"]})

    def save_model(self):
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            tc.save({"model": self.state_dict()}, self.path)
            logging.info(f"Saved model to {self.path}")
        except Exception as e:
            logging.error(f"We cannot save the model (xray_agent) {e}")

    def load_model(self):
        try:
            state = tc.load(self.path, map_location=self.device, weights_only=True)
            self.load_state_dict(state["model"])
            logging.info(f"Loaded model from {self.path}")
            self.eval()
            return True
        except Exception as e:
            logging.warning(f"We cannot load the model (xray_agent) {e}")
            return False

    def predict(self, X) -> np.ndarray:
        self.eval()
        if not tc.is_tensor(X):
            X = tc.tensor(X, dtype=tc.float32)
        with tc.no_grad():
            return tc.sigmoid(self.forward(X.to(self.device))).cpu().numpy()

    def evaluate(self, dataset) -> dict:
        return self._evaluate_loader(self._make_loader(dataset, False))

    def save_history_and_results(self, history, results):
        try:
            os.makedirs(self.path_history, exist_ok=True)
            timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            with open(os.path.join(self.path_history, f"history_{timestamp}.json"), "w") as f:
                json.dump(history, f, indent=4)
            with open(os.path.join(self.path_history, f"results_agent_{timestamp}.json"), "w") as f:
                json.dump({"hyperparameters": self.hparams, "test_results": results}, f, indent=4)
            return True
        except Exception as e:
            logging.error(f"We cannot save the history ({e}) to {self.path_history}")
            return False

    def run(self, train_ds, val_ds, test_ds, pos_weight):
        try:
            history = self.fit(train_ds, val_ds, pos_weight)
            results = self.evaluate(test_ds)
            logging.info(f"Test results: macro AUROC {results['auroc_macro']:.4f}, macro F1 {results['f1_macro']:.4f}")
            return history, results
        except Exception as e:
            logging.error(f"We have a problem with our neural network (method run in XrayAgent) {e}")
            return None, None