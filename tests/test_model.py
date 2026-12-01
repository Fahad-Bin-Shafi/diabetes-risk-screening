import json

import numpy as np
import pandas as pd
import pytest

from screening import evaluate
from screening.cli import main
from screening.models import threshold_for_sensitivity
from screening.predict import Screener
from screening.schema import INPUTS, DataError
from screening.train import MODEL_FILE


def test_threshold_meets_target():
    y = np.array([1] * 10 + [0] * 10)
    p = np.concatenate([np.linspace(0.1, 1.0, 10), np.linspace(0, 0.5, 10)])
    threshold = threshold_for_sensitivity(y, p, 0.8)
    assert evaluate.at_threshold(y, p, threshold)["sensitivity"] == 0.8
    assert evaluate.at_threshold(y, p, threshold + 1e-6)["sensitivity"] < 0.8
    assert threshold_for_sensitivity(y, p, 1.0) == pytest.approx(0.1)


@pytest.mark.parametrize("target", [0, 1.5])
def test_threshold_rejects_bad_target(target):
    with pytest.raises(ValueError):
        threshold_for_sensitivity(np.array([1]), np.array([0.5]), target)


def test_threshold_needs_positive_cases():
    with pytest.raises(ValueError, match="positive"):
        threshold_for_sensitivity(np.zeros(3), np.zeros(3), 0.8)


def test_confusion_measures():
    result = evaluate.at_threshold([1, 1, 0, 0, 0], [0.9, 0.1, 0.8, 0.2, 0.1], 0.5)
    assert (result["true_positive"], result["false_positive"],
            result["false_negative"], result["true_negative"]) == (1, 1, 1, 2)
    assert result["sensitivity"] == 0.5 and result["ppv"] == 0.5
    assert result["specificity"] == pytest.approx(2 / 3)


def test_fairness_marks_small_groups_and_finds_gaps():
    n = 600
    frame = pd.DataFrame({"Sex": [0] * 300 + [1] * 300, "Age": [10] * 595 + [1] * 5})
    y = np.tile([1, 0], n // 2)
    probability = np.where(np.arange(n) < 300, y, 0.0)  # useless for the second group
    table = evaluate.fairness(frame, y, probability, 0.5)
    young = table[table["group"] == "18-39"].iloc[0]
    assert not young["reliable"]
    findings = evaluate.fairness_findings(table)
    assert any(f.startswith("Sex: sensitivity") for f in findings)
    assert not any(f.startswith("Age") for f in findings)


def test_artifacts_and_quality(trained):
    folder, results = trained
    for name in ("metrics.json", "model_card.md", "model_comparison.csv", "fairness.csv",
                 "operating_points.csv", "feature_importance.csv", MODEL_FILE):
        assert (folder / name).stat().st_size > 0, name
    assert len(list((folder / "figures").glob("*.png"))) == 4
    assert json.loads((folder / "metrics.json").read_text()) == results
    test = results["test"]
    assert test["roc_auc"] > 0.75
    assert test["pr_auc"] > 1.5 * test["prevalence"]
    assert 0.65 <= test["sensitivity"] <= 0.95
    for name, (low, high) in results["intervals"].items():
        assert low <= high, name


def test_scoring_and_explanation(trained, frame):
    folder, _ = trained
    screener = Screener(folder / MODEL_FILE)
    scores = screener.score(frame.head(100))
    assert scores["probability"].between(0, 1).all()
    assert (scores["refer_for_test"] == (scores["probability"] >= screener.threshold)).all()
    unwell = {name: float(frame[name].iloc[0]) for name in INPUTS}
    unwell.update(Age=11, BMI=42, HighBP=1, HighChol=1, GenHlth=5)
    factors = screener.explain(unwell)
    assert not factors.empty and (factors["estimate_difference"] > 0).all()
    healthy = dict(unwell, **{n: v.reference for n, v in INPUTS.items()
                              if v.reference is not None})
    assert screener.explain(healthy).empty


def test_higher_risk_profile_scores_higher(trained, frame):
    folder, _ = trained
    screener = Screener(folder / MODEL_FILE)
    base = {name: float(frame[name].iloc[0]) for name in INPUTS}
    low = dict(base, Age=2, BMI=21, HighBP=0, HighChol=0, GenHlth=1)
    high = dict(base, Age=11, BMI=40, HighBP=1, HighChol=1, GenHlth=5)
    scores = screener.score(pd.DataFrame([low, high]))["probability"]
    assert scores.iloc[1] > scores.iloc[0]


def test_calibration_keeps_the_order_of_scores(trained, frame):
    folder, _ = trained
    calibrated = Screener(folder / MODEL_FILE).bundle["model"]
    rows = frame.head(500)[list(INPUTS)]
    raw = calibrated.model.predict_proba(rows)[:, 1]
    adjusted = calibrated.probability(rows)
    assert (np.diff(adjusted[np.argsort(raw)]) >= -1e-12).all()
    assert len(np.unique(adjusted)) >= 0.9 * len(np.unique(raw))


def test_missing_model(tmp_path):
    with pytest.raises(DataError, match="train"):
        Screener(tmp_path / "none.joblib")


def test_command_line(trained, frame, tmp_path):
    folder, _ = trained
    source, target = tmp_path / "in.csv", tmp_path / "out.csv"
    frame.head(10).to_csv(source, index=False)
    model = str(folder / MODEL_FILE)
    assert main(["score", str(source), "--model", model, "--output", str(target)]) == 0
    assert "refer_for_test" in pd.read_csv(target)
    assert main(["train", "--synthetic", "2000", "--quick", "--output",
                 str(tmp_path / "a")]) == 0
    assert main(["train", "--synthetic", "2000", "--target-sensitivity", "2"]) == 1
    assert main(["score", str(tmp_path / "missing.csv"), "--model", model]) == 1
