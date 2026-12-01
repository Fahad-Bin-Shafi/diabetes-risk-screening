# Diabetes Risk Screening

A screening model built from health survey answers, designed around the questions that
matter for screening: are the probabilities trustworthy, how many cases are missed, how
many people are sent for testing, and does it work equally well for different groups?

**Author:** Fahad Bin Shafi

> **Not a medical device.** A study project. It does not diagnose anything. For health
> concerns, see a qualified clinician.

## Objectives

- Train on imbalanced data without distorting probabilities.
- Prevent identical survey responses leaking between training and test data.
- Choose the decision threshold from a stated sensitivity target.
- Report uncertainty and audit performance by sex, age, income and education.
- Explain each estimate honestly, as model behaviour rather than medical cause.

## Method

| Step | Choice | Reason |
|---|---|---|
| Split | 60 / 10 / 10 / 20, grouped by identical answers | Calibration and threshold need unseen data |
| Inputs | 17 health and habit questions | Income, education and care access are audit-only |
| Candidates | Prevalence baseline, logistic regression, random forest, gradient boosting | Compare against no skill |
| Selection | Highest cross-validated PR-AUC | Suited to an uncommon outcome |
| Calibration | Sigmoid (Platt) fit | Match observed rates without reordering scores |
| Threshold | Highest cut-off reaching 80% sensitivity | Missing cases costs more than extra tests |
| Evaluation | Test set with bootstrap 95% intervals | Show uncertainty |

## Quick start

Requires Python 3.11 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate        # Linux or macOS: source .venv/bin/activate
pip install -e ".[app]"

screening download            # once
screening train               # writes artifacts/
streamlit run app.py
```

Without downloading: `screening train --synthetic 5000 --quick`. The app then says clearly
that the model was trained on generated data.

```bash
screening train --target-sensitivity 0.9      # a different screening policy
screening score people.csv --output scored.csv
```

<!-- RESULTS -->
## Results

Cross-validation on the training part:

| Model | PR-AUC | ROC-AUC | Brier |
|---|---|---|---|
| boosting | 0.4297 | 0.8272 | 0.0975 |
| random_forest | 0.4282 | 0.8252 | 0.0979 |
| logistic_regression | 0.4049 | 0.8206 | 0.0996 |
| baseline_prevalence | 0.1400 | 0.5000 | 0.1204 |

Selected model **boosting**, test set of 50,736 responses
(prevalence 13.8%), with 95% bootstrap intervals:

| Measure | Value |
|---|---|
| ROC-AUC | 0.825 (0.821 to 0.830) |
| PR-AUC | 0.420 (0.410 to 0.431) |
| Brier score | 0.0966 (0.0950 to 0.0982) |
| Sensitivity | 80.3% (79.3% to 81.1%) |
| Specificity | 69.7% (69.2% to 70.2%) |
| Positive predictive value | 29.7% (29.1% to 30.3%) |
| Share referred | 37.2% |

Predicting "no diabetes" for everyone would be 86.2% accurate and
find no cases, which is why accuracy is not the target.

### Fairness findings

- Age: sensitivity ranges from 32% (18-39) to 87% (65 or older), a gap of 55 points.
- Age: specificity ranges from 49% (65 or older) to 97% (18-39), a gap of 48 points.
- Education: sensitivity ranges from 74% (college graduate) to 89% (no high school diploma), a gap of 15 points.
- Education: specificity ranges from 46% (no high school diploma) to 78% (college graduate), a gap of 32 points.
- Income: sensitivity ranges from 72% (higher (7-8)) to 88% (lower (1-3)), a gap of 16 points.
- Income: specificity ranges from 52% (lower (1-3)) to 79% (higher (7-8)), a gap of 26 points.

Full details: [model card](docs/MODEL_CARD.md).

![ROC and precision-recall curves](docs/images/curves.png)
![Performance by group](docs/images/fairness.png)
<!-- /RESULTS -->

## Testing

```bash
pip install -e ".[dev]"
ruff check .
pytest --cov=screening
```

Last local run on 1 December 2026 (Windows, Python 3.14): 30 tests passed, 95% line coverage, Ruff reported no problems.

## Data

CDC Diabetes Health Indicators, UCI Machine Learning Repository (id 891):
<https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators>, derived from the
CDC Behavioral Risk Factor Surveillance System survey. Downloaded by the user; not included
in this repository. See the dataset page for its terms.

## Technology

Python, pandas, NumPy, scikit-learn, matplotlib, Streamlit, pytest, Ruff, GitHub Actions.

## Limitations

- Self-reported survey answers from one country and one survey period; undiagnosed cases look healthy.
- No external or clinical validation.
- The calibration method was changed after the first full run, based on validation data,
  so the test set has been evaluated twice.
- A single threshold treats age groups very differently; see the model card.
- Load only model files you trained yourself; they are Python pickles.

## Development note

Developed with AI assistance (Claude Code).

## Licence

Code: [MIT](LICENSE) © 2026 Fahad Bin Shafi. The dataset keeps its own terms.
