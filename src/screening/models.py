"""Candidate models, calibration and the decision threshold."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "brier": "neg_brier_score"}


def candidates(seed: int = 42, trees: int = 150) -> dict:
    """No class weighting or resampling: it distorts probabilities.

    The imbalance is handled by choosing the decision threshold instead.
    """
    return {
        "baseline_prevalence": DummyClassifier(strategy="prior"),
        "logistic_regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000)),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=trees, min_samples_leaf=40, n_jobs=-1, random_state=seed),
        "boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=60,
            l2_regularization=1.0, early_stopping=False, random_state=seed),
    }


def compare(models: dict, X: pd.DataFrame, y: pd.Series, folds: int = 5, seed: int = 42
            ) -> pd.DataFrame:
    """Cross-validate every model on the same folds, keeping duplicates together."""
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    rows = []
    for name, model in models.items():
        result = cross_validate(model, X, y, groups=groups, cv=splitter, scoring=SCORING)
        rows.append({
            "model": name,
            "pr_auc": result["test_pr_auc"].mean(),
            "pr_auc_std": result["test_pr_auc"].std(),
            "roc_auc": result["test_roc_auc"].mean(),
            "brier": -result["test_brier"].mean(),
        })
    return pd.DataFrame(rows).sort_values("pr_auc", ascending=False, ignore_index=True)


class CalibratedModel:
    """A fitted classifier followed by sigmoid (Platt) calibration on separate data.

    Isotonic regression was tried first. It collapsed the scores into fewer than a
    hundred distinct values, which lowered precision-recall AUC and made different
    sensitivity targets resolve to the same threshold. A sigmoid keeps the order of
    the scores and was equally well calibrated on validation data.
    """

    def __init__(self, model):
        self.model = model

    def _log_odds(self, X: pd.DataFrame) -> np.ndarray:
        raw = np.clip(self.model.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        return np.log(raw / (1 - raw)).reshape(-1, 1)

    def calibrate(self, X: pd.DataFrame, y: pd.Series):
        # A very large C switches regularisation off in effect.
        self.map_ = LogisticRegression(C=1e6, max_iter=1000).fit(self._log_odds(X), y)
        return self

    def probability(self, X: pd.DataFrame) -> np.ndarray:
        return self.map_.predict_proba(self._log_odds(X))[:, 1]


def threshold_for_sensitivity(y: np.ndarray, probability: np.ndarray, target: float) -> float:
    """The highest cut-off that still finds at least ``target`` of true cases."""
    if not 0 < target <= 1:
        raise ValueError("target sensitivity must be between 0 and 1")
    positives = np.sort(np.asarray(probability)[np.asarray(y) == 1])
    if positives.size == 0:
        raise ValueError("no positive cases to choose a threshold from")
    needed = int(np.ceil(target * positives.size - 1e-9))
    return float(positives[positives.size - needed])
