"""Train, calibrate, evaluate and save the screening model."""

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance

from . import __version__, evaluate, models
from .data import split
from .schema import AUDIT_ONLY, INPUTS, TARGET

MODEL_FILE = "model.joblib"


@dataclass(frozen=True)
class Settings:
    target_sensitivity: float = 0.80
    folds: int = 5
    trees: int = 150
    bootstrap_rounds: int = 200
    importance_repeats: int = 3
    seed: int = 42


def _table(frame: pd.DataFrame, formats: dict | None = None) -> str:
    shown = frame.copy()
    for column, pattern in (formats or {}).items():
        shown[column] = shown[column].map(pattern.format)
    header = "| " + " | ".join(shown.columns) + " |"
    rule = "|" + "|".join("---" for _ in shown.columns) + "|"
    rows = ["| " + " | ".join(str(v) for v in row) + " |"
            for row in shown.itertuples(index=False)]
    return "\n".join([header, rule, *rows])


def model_card(results: dict, comparison: pd.DataFrame, points: pd.DataFrame,
               audit: pd.DataFrame, importance: pd.DataFrame) -> str:
    test, ci = results["test"], results["intervals"]

    def measured(name: str, pattern: str = "{:.3f}") -> str:
        low, high = ci[name]
        return f"{pattern.format(test[name])} ({pattern.format(low)} to {pattern.format(high)})"

    findings = "\n".join(f"- {f}" for f in results["fairness_findings"]) or (
        f"- No gap above {evaluate.GAP:.0%} among groups large enough to compare.")
    comparison_with = results["with_social_variables"]
    return f"""# Model card: diabetes risk screening

> **Not a medical device.** This is a study project. It does not diagnose anything and
> must not be used to make decisions about anyone's health.

## Intended use

Demonstrating how a screening model could rank survey respondents for a follow-up
blood test. The outcome is **self-reported** prediabetes or diabetes.

## Data

{results['source']}. {results['rows']:,} responses. Split by distinct answer set:
{', '.join(f"{name} {n:,}" for name, n in results['split'].items())}.

## Inputs

{len(INPUTS)} questions on age, sex, body mass index, health history and habits. Income,
education and access to care are **not** inputs; they are used only to audit the model.
Adding them would change cross-validated PR-AUC from {comparison_with['without']:.4f} to
{comparison_with['with']:.4f}.

## Model comparison (cross-validation on the training part)

{_table(comparison, {'pr_auc': '{:.4f}', 'pr_auc_std': '{:.4f}', 'roc_auc': '{:.4f}',
                     'brier': '{:.4f}'})}

Selected: **{results['selected']}** (highest PR-AUC), then calibrated with a sigmoid
(Platt) fit on separate data.

## Test results (95% bootstrap intervals)

| Measure | Value |
|---|---|
| Prevalence | {test['prevalence']:.1%} |
| ROC-AUC | {measured('roc_auc')} |
| PR-AUC | {measured('pr_auc')} |
| Brier score | {measured('brier', '{:.4f}')} |
| Decision threshold | {results['threshold']:.3f} |
| Sensitivity | {measured('sensitivity', '{:.1%}')} |
| Specificity | {measured('specificity', '{:.1%}')} |
| Positive predictive value | {measured('ppv', '{:.1%}')} |
| Negative predictive value | {test['npv']:.1%} |
| Share referred for testing | {test['referral_rate']:.1%} |

![ROC and precision-recall curves](figures/curves.png)
![Calibration](figures/calibration.png)

**Why not accuracy:** answering "no diabetes" for everyone is {1 - test['prevalence']:.1%}
accurate and finds nobody. At the chosen threshold accuracy is {test['accuracy']:.1%},
lower on purpose, in exchange for finding {test['sensitivity']:.1%} of cases.

## Choosing the threshold

The threshold was set on validation data for {results['settings']['target_sensitivity']:.0%}
sensitivity. Alternatives (validation data):

{_table(points, {'target_sensitivity': '{:.0%}', 'threshold': '{:.3f}',
                 'sensitivity': '{:.1%}', 'specificity': '{:.1%}', 'ppv': '{:.1%}',
                 'referral_rate': '{:.1%}'})}

## Fairness audit (test set)

{findings}

{_table(audit, {'prevalence': '{:.1%}', 'mean_predicted': '{:.1%}', 'sensitivity': '{:.1%}',
                'specificity': '{:.1%}', 'ppv': '{:.1%}', 'referral_rate': '{:.1%}'})}

![Performance by group](figures/fairness.png)

Groups differ in how common diabetes is, so one threshold produces different sensitivity
and specificity. Age is the clearest case: a single cut-off misses more cases among
younger people. Any real use would need a decision, made with clinicians and the people
affected, about which differences are acceptable.

## What the model relies on

{_table(importance.head(8), {'pr_auc_drop': '{:.4f}', 'std': '{:.4f}'})}

![Feature importance](figures/importance.png)

Importance shows association, not cause. For example, poor general health may follow
from diabetes rather than lead to it.

## Limitations

- Self-reported telephone survey from the United States; undiagnosed cases are
  labelled as healthy.
- Not validated on any other population, country or period.
- Survey weights are not available in this version of the data.
"""


def train(frame: pd.DataFrame, output: Path, settings: Settings | None = None,
          source: str = "supplied data", log=lambda message: None) -> dict:
    settings = settings or Settings()
    parts = split(frame, settings.seed)
    inputs = list(INPUTS)
    train_part, test_part = parts["train"], parts["test"]
    X_train, y_train = train_part[inputs], train_part[TARGET]

    log("Comparing models with cross-validation...")
    options = models.candidates(settings.seed, settings.trees)
    comparison = models.compare(options, X_train, y_train, settings.folds, settings.seed)
    selected = comparison.iloc[0]["model"]

    log("Measuring the effect of adding social variables...")
    extra = inputs + [c for c in AUDIT_ONLY if c in train_part]
    wider = models.compare({selected: options[selected]}, train_part[extra], y_train,
                           settings.folds, settings.seed)

    log(f"Fitting and calibrating {selected}...")
    fitted = options[selected].fit(X_train, y_train)
    calibrated = models.CalibratedModel(fitted).calibrate(
        parts["calibration"][inputs], parts["calibration"][TARGET])

    validation_probability = calibrated.probability(parts["validation"][inputs])
    validation_y = parts["validation"][TARGET].to_numpy()
    threshold = models.threshold_for_sensitivity(
        validation_y, validation_probability, settings.target_sensitivity)
    points = evaluate.operating_points(validation_y, validation_probability)

    log("Evaluating on the test set...")
    y_test = test_part[TARGET].to_numpy()
    probability = calibrated.probability(test_part[inputs])
    audit = evaluate.fairness(test_part, y_test, probability, threshold)
    ranked = permutation_importance(
        fitted, test_part[inputs], y_test, scoring="average_precision",
        n_repeats=settings.importance_repeats, random_state=settings.seed)
    importance = pd.DataFrame({
        "feature": inputs, "pr_auc_drop": ranked.importances_mean,
        "std": ranked.importances_std,
    }).sort_values("pr_auc_drop", ascending=False, ignore_index=True)

    results = {
        "version": __version__,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": source,
        "rows": int(len(frame)),
        "split": {name: int(len(part)) for name, part in parts.items()},
        "settings": asdict(settings),
        "selected": selected,
        "threshold": threshold,
        "test": evaluate.overall(y_test, probability, threshold),
        "intervals": evaluate.bootstrap_intervals(
            y_test, probability, threshold, settings.bootstrap_rounds, settings.seed),
        "with_social_variables": {
            "without": float(comparison.iloc[0]["pr_auc"]),
            "with": float(wider.iloc[0]["pr_auc"]),
        },
        "fairness_findings": evaluate.fairness_findings(audit),
    }

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output / "model_comparison.csv", index=False)
    points.to_csv(output / "operating_points.csv", index=False)
    audit.to_csv(output / "fairness.csv", index=False)
    importance.to_csv(output / "feature_importance.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    evaluate.charts(output / "figures", y_test, probability, threshold, importance, audit)
    (output / "model_card.md").write_text(
        model_card(results, comparison, points, audit, importance), encoding="utf-8")
    joblib.dump({"model": calibrated, "threshold": threshold, "inputs": inputs,
                 "info": results}, output / MODEL_FILE, compress=3)
    return results
