"""Performance, uncertainty, fairness and charts."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

MIN_GROUP = 100
MIN_CASES = 30
GAP = 0.10


def _ratio(top: float, bottom: float) -> float:
    return float(top / bottom) if bottom else float("nan")


def at_threshold(y: np.ndarray, probability: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y).astype(bool)
    flagged = np.asarray(probability) >= threshold
    tp = int(np.sum(flagged & y))
    fp = int(np.sum(flagged & ~y))
    fn = int(np.sum(~flagged & y))
    tn = int(np.sum(~flagged & ~y))
    return {
        "sensitivity": _ratio(tp, tp + fn),
        "specificity": _ratio(tn, tn + fp),
        "ppv": _ratio(tp, tp + fp),
        "npv": _ratio(tn, tn + fn),
        "referral_rate": _ratio(tp + fp, len(y)),
        "accuracy": _ratio(tp + tn, len(y)),
        "true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn,
    }


def overall(y, probability, threshold: float) -> dict:
    return {
        "rows": int(len(y)),
        "prevalence": float(np.mean(y)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "pr_auc": float(average_precision_score(y, probability)),
        "brier": float(brier_score_loss(y, probability)),
        **at_threshold(y, probability, threshold),
    }


def bootstrap_intervals(y, probability, threshold: float, rounds: int = 200,
                        seed: int = 42) -> dict[str, list[float]]:
    """95% percentile intervals from resampling the test set."""
    y, probability = np.asarray(y), np.asarray(probability)
    rng = np.random.default_rng(seed)
    names = ("roc_auc", "pr_auc", "brier", "sensitivity", "specificity", "ppv")
    values: dict[str, list[float]] = {name: [] for name in names}
    for _ in range(rounds):
        pick = rng.integers(0, len(y), len(y))
        if y[pick].min() == y[pick].max():
            continue
        result = overall(y[pick], probability[pick], threshold)
        for name in names:
            values[name].append(result[name])
    return {name: [float(v) for v in np.nanpercentile(values[name], [2.5, 97.5])]
            for name in names}


def operating_points(y, probability, targets=(0.7, 0.75, 0.8, 0.85, 0.9, 0.95)) -> pd.DataFrame:
    """What each sensitivity target costs in referrals, for choosing a policy."""
    from .models import threshold_for_sensitivity

    rows = []
    for target in targets:
        threshold = threshold_for_sensitivity(y, probability, target)
        result = at_threshold(y, probability, threshold)
        rows.append({"target_sensitivity": target, "threshold": threshold,
                     **{k: result[k] for k in
                        ("sensitivity", "specificity", "ppv", "referral_rate")}})
    return pd.DataFrame(rows)


def groups(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Population groups used in the audit."""
    result = {
        "Sex": frame["Sex"].map({0: "Female", 1: "Male"}),
        "Age": pd.cut(frame["Age"], [0, 4, 7, 9, 13],
                      labels=["18-39", "40-54", "55-64", "65 or older"]),
    }
    if "Income" in frame:
        result["Income"] = pd.cut(frame["Income"], [0, 3, 6, 8],
                                  labels=["lower (1-3)", "middle (4-6)", "higher (7-8)"])
    if "Education" in frame:
        result["Education"] = pd.cut(frame["Education"], [0, 3, 5, 6],
                                     labels=["no high school diploma",
                                             "high school or some college", "college graduate"])
    return result


def fairness(frame: pd.DataFrame, y, probability, threshold: float) -> pd.DataFrame:
    y, probability = np.asarray(y), np.asarray(probability)
    rows = []
    for attribute, labels in groups(frame).items():
        for label in labels.dropna().unique():
            mask = (labels == label).to_numpy()
            cases = int(y[mask].sum())
            reliable = mask.sum() >= MIN_GROUP and cases >= MIN_CASES and cases < mask.sum()
            result = at_threshold(y[mask], probability[mask], threshold)
            rows.append({
                "attribute": attribute,
                "group": str(label),
                "rows": int(mask.sum()),
                "cases": cases,
                "prevalence": float(y[mask].mean()),
                "mean_predicted": float(probability[mask].mean()),
                "sensitivity": result["sensitivity"],
                "specificity": result["specificity"],
                "ppv": result["ppv"],
                "referral_rate": result["referral_rate"],
                "reliable": bool(reliable),
            })
    order = pd.DataFrame(rows)
    return order.sort_values(["attribute", "group"], ignore_index=True)


def fairness_findings(table: pd.DataFrame) -> list[str]:
    findings = []
    for attribute, part in table[table["reliable"]].groupby("attribute"):
        if len(part) < 2:
            continue
        for measure in ("sensitivity", "specificity"):
            low = part.loc[part[measure].idxmin()]
            high = part.loc[part[measure].idxmax()]
            gap = high[measure] - low[measure]
            if gap > GAP:
                findings.append(
                    f"{attribute}: {measure} ranges from {low[measure]:.0%} ({low['group']}) "
                    f"to {high[measure]:.0%} ({high['group']}), a gap of {gap * 100:.0f} points.")
    return findings


def _save(figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def charts(folder: Path, y, probability, threshold: float, importance: pd.DataFrame,
           audit: pd.DataFrame) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    y, probability = np.asarray(y), np.asarray(probability)
    point = at_threshold(y, probability, threshold)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    false_positive, true_positive, _ = roc_curve(y, probability)
    axes[0].plot(false_positive, true_positive, color="#0072B2")
    axes[0].plot([0, 1], [0, 1], "--", color="grey")
    axes[0].scatter(1 - point["specificity"], point["sensitivity"], color="#D55E00", zorder=3,
                    label="chosen threshold")
    axes[0].set(xlabel="false positive rate", ylabel="sensitivity", title="ROC curve")
    precision, recall, _ = precision_recall_curve(y, probability)
    axes[1].plot(recall, precision, color="#0072B2")
    axes[1].axhline(y.mean(), linestyle="--", color="grey", label="prevalence")
    axes[1].scatter(point["sensitivity"], point["ppv"], color="#D55E00", zorder=3,
                    label="chosen threshold")
    axes[1].set(xlabel="sensitivity (recall)", ylabel="positive predictive value",
                title="Precision-recall curve")
    for axis in axes:
        axis.legend()
    _save(figure, folder / "curves.png")

    bins = pd.qcut(probability, 10, duplicates="drop")
    table = pd.DataFrame({"p": probability, "y": y, "bin": bins}).groupby("bin", observed=True)
    means = table[["p", "y"]].mean()
    figure, axis = plt.subplots(figsize=(5.5, 5))
    limit = max(means.to_numpy().max() * 1.1, 0.05)
    axis.plot([0, limit], [0, limit], "--", color="grey", label="perfect calibration")
    axis.plot(means["p"], means["y"], marker="o", color="#0072B2", label="model")
    axis.set(xlabel="mean predicted probability", ylabel="observed share with diabetes",
             title="Calibration (test set)")
    axis.legend()
    _save(figure, folder / "calibration.png")

    figure, axis = plt.subplots(figsize=(7, 5))
    top = importance.head(10)[::-1]
    axis.barh(top["feature"], top["pr_auc_drop"], xerr=top["std"], color="#009E73")
    axis.set(xlabel="drop in PR-AUC when shuffled", title="Permutation importance (test set)")
    _save(figure, folder / "importance.png")

    shown = audit[audit["reliable"]]
    positions = np.arange(len(shown))
    figure, axis = plt.subplots(figsize=(8, 0.45 * len(shown) + 1.8))
    axis.barh(positions - 0.2, shown["sensitivity"], 0.4, label="sensitivity", color="#0072B2")
    axis.barh(positions + 0.2, shown["specificity"], 0.4, label="specificity", color="#E69F00")
    axis.set_yticks(positions, shown["attribute"] + ": " + shown["group"])
    axis.invert_yaxis()
    axis.set_xlim(0, 1)
    axis.set_title("Performance by group at the chosen threshold")
    axis.legend(loc="lower right")
    _save(figure, folder / "fairness.png")
