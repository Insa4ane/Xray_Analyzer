import datetime
import json
import logging
import os
import joblib
import numpy as np
import torch as tc
import xgboost as xgb
from sklearn.metrics import roc_auc_score, f1_score
from torch.utils.data import DataLoader

from config.config import BATCH_SIZE, PATH_XGB, PATH_HISTORY, NUM_WORKERS, SEED


class XGBoostAgent:

    def __init__(self, agent, **xgb_params):
        self.agent = agent
        self.labels = agent.labels
        self.xgb_params = {"eval_metric": "logloss", "random_state": SEED, **xgb_params}
        self.classifiers = {}          # label -> fitted XGBClassifier (None if the label had one class only)
        self.batch_size = BATCH_SIZE
        self.path = PATH_XGB
        self.path_history = PATH_HISTORY

    def _features(self, X) -> np.ndarray:
        self.agent.eval()
        with tc.no_grad():
            f = self.agent.feature_extractor(X.to(self.agent.device))
            return f.view(f.size(0), -1).cpu().numpy()

    def extract_features(self, X) -> np.ndarray:
        parts = [self._features(X[i:i + self.batch_size]) for i in range(0, len(X), self.batch_size)]
        return np.vstack(parts)

    def extract_from_dataset(self, dataset):
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False, num_workers=NUM_WORKERS)
        feats, ys = [], []
        for batch_X, batch_y in loader:
            feats.append(self._features(batch_X))
            ys.append(batch_y.numpy())
        return np.vstack(feats), np.vstack(ys)

    def train(self, features, y):
        for i, label in enumerate(self.labels):
            col = y[:, i]
            if len(np.unique(col)) < 2:
                logging.warning(f"Label '{label}' has one class in train set, XGBoost skipped for it")
                self.classifiers[label] = None
                continue
            clf = xgb.XGBClassifier(**self.xgb_params)
            clf.fit(features, col)
            self.classifiers[label] = clf
        logging.info("Trained XGBoost models (one per label)")

    def predict_features(self, features) -> np.ndarray:
        probs = np.zeros((len(features), len(self.labels)), dtype=np.float32)
        for i, label in enumerate(self.labels):
            clf = self.classifiers.get(label)
            if clf is not None:
                probs[:, i] = clf.predict_proba(features)[:, 1]
        return probs

    def predict(self, X) -> np.ndarray:
        try:
            return self.predict_features(self.extract_features(X))
        except Exception as e:
            logging.error(f"Something's gone wrong with predict. {e}")
            return None

    def evaluate(self, features, y) -> dict:
        probs = self.predict_features(features)
        preds = (probs > 0.5).astype(int)
        auroc, f1 = {}, {}
        for i, label in enumerate(self.labels):
            auroc[label] = (float(roc_auc_score(y[:, i], probs[:, i]))
                            if len(np.unique(y[:, i])) == 2 else float("nan"))
            f1[label] = float(f1_score(y[:, i], preds[:, i], zero_division=0))
        valid = [v for v in auroc.values() if not np.isnan(v)]
        return {"auroc": auroc, "f1": f1,
                "auroc_macro": float(np.mean(valid)) if valid else 0.0,
                "f1_macro": float(np.mean(list(f1.values())))}

    def save_model(self):
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            joblib.dump(self.classifiers, self.path)
            logging.info("Saved XGBoost models")
        except Exception as e:
            logging.error(f"Something's gone wrong with save model (XGBOOST) {e}")

    def load_model(self):
        try:
            self.classifiers = joblib.load(self.path)
            return True
        except Exception as e:
            logging.warning(f"Something's gone wrong with load model XGB. {e}")
            return False

    def save_results(self, results):
        try:
            os.makedirs(self.path_history, exist_ok=True)
            stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            with open(os.path.join(self.path_history, f"results_xgb_{stamp}.json"), "w") as f:
                json.dump(results, f, indent=4)
            return True
        except Exception as e:
            logging.error(f"Something's gone wrong with save results. {e} in {self.path_history}")
            return False

    def run(self, train_ds, test_ds):
        try:
            X_train, y_train = self.extract_from_dataset(train_ds)
            X_test, y_test = self.extract_from_dataset(test_ds)
            self.train(X_train, y_train)
            results = self.evaluate(X_test, y_test)
            logging.info(f"XGB test results: macro AUROC {results['auroc_macro']:.4f}")
            return results
        except Exception as e:
            logging.error(f"Something's gone wrong with train xgb. {e}")
            return None