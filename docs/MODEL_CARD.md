# Model card: diabetes risk screening

> **Not a medical device.** This is a study project. It does not diagnose anything and
> must not be used to make decisions about anyone's health.

## Intended use

Demonstrating how a screening model could rank survey respondents for a follow-up
blood test. The outcome is **self-reported** prediabetes or diabetes.

## Data

CDC Diabetes Health Indicators, UCI Machine Learning Repository (id 891), derived from the CDC Behavioral Risk Factor Surveillance System survey. 253,680 responses. Split by distinct answer set:
train 152,208, calibration 25,368, validation 25,368, test 50,736.

## Inputs

17 questions on age, sex, body mass index, health history and habits. Income,
education and access to care are **not** inputs; they are used only to audit the model.
Adding them would change cross-validated PR-AUC from 0.4297 to
0.4319.

## Model comparison (cross-validation on the training part)

| model | pr_auc | pr_auc_std | roc_auc | brier |
|---|---|---|---|---|
| boosting | 0.4297 | 0.0037 | 0.8272 | 0.0975 |
| random_forest | 0.4282 | 0.0045 | 0.8252 | 0.0979 |
| logistic_regression | 0.4049 | 0.0036 | 0.8206 | 0.0996 |
| baseline_prevalence | 0.1400 | 0.0000 | 0.5000 | 0.1204 |

Selected: **boosting** (highest PR-AUC), then calibrated with a sigmoid
(Platt) fit on separate data.

## Test results (95% bootstrap intervals)

| Measure | Value |
|---|---|
| Prevalence | 13.8% |
| ROC-AUC | 0.825 (0.821 to 0.830) |
| PR-AUC | 0.420 (0.410 to 0.431) |
| Brier score | 0.0966 (0.0950 to 0.0982) |
| Decision threshold | 0.132 |
| Sensitivity | 80.3% (79.3% to 81.1%) |
| Specificity | 69.7% (69.2% to 70.2%) |
| Positive predictive value | 29.7% (29.1% to 30.3%) |
| Negative predictive value | 95.7% |
| Share referred for testing | 37.2% |

![ROC and precision-recall curves](images/curves.png)
![Calibration](images/calibration.png)

**Why not accuracy:** answering "no diabetes" for everyone is 86.2%
accurate and finds nobody. At the chosen threshold accuracy is 71.2%,
lower on purpose, in exchange for finding 80.3% of cases.

## Choosing the threshold

The threshold was set on validation data for 80%
sensitivity. Alternatives (validation data):

| target_sensitivity | threshold | sensitivity | specificity | ppv | referral_rate |
|---|---|---|---|---|---|
| 70% | 0.182 | 70.0% | 79.0% | 35.0% | 27.8% |
| 75% | 0.159 | 75.0% | 75.4% | 33.0% | 31.6% |
| 80% | 0.132 | 80.0% | 70.4% | 30.4% | 36.6% |
| 85% | 0.109 | 85.0% | 65.2% | 28.3% | 41.8% |
| 90% | 0.082 | 90.0% | 58.5% | 25.9% | 48.2% |
| 95% | 0.050 | 95.0% | 47.8% | 22.7% | 58.2% |

## Fairness audit (test set)

- Age: sensitivity ranges from 32% (18-39) to 87% (65 or older), a gap of 55 points.
- Age: specificity ranges from 49% (65 or older) to 97% (18-39), a gap of 48 points.
- Education: sensitivity ranges from 74% (college graduate) to 89% (no high school diploma), a gap of 15 points.
- Education: specificity ranges from 46% (no high school diploma) to 78% (college graduate), a gap of 32 points.
- Income: sensitivity ranges from 72% (higher (7-8)) to 88% (lower (1-3)), a gap of 16 points.
- Income: specificity ranges from 52% (lower (1-3)) to 79% (higher (7-8)), a gap of 26 points.

| attribute | group | rows | cases | prevalence | mean_predicted | sensitivity | specificity | ppv | referral_rate | reliable |
|---|---|---|---|---|---|---|---|---|---|---|
| Age | 18-39 | 7369 | 241 | 3.3% | 3.0% | 31.5% | 96.5% | 23.4% | 4.4% | True |
| Age | 40-54 | 12051 | 1144 | 9.5% | 9.6% | 69.3% | 80.8% | 27.4% | 24.0% | True |
| Age | 55-64 | 13183 | 1937 | 14.7% | 14.9% | 80.3% | 68.7% | 30.7% | 38.5% | True |
| Age | 65 or older | 18133 | 3658 | 20.2% | 20.0% | 86.9% | 48.9% | 30.1% | 58.3% | True |
| Education | college graduate | 21330 | 2067 | 9.7% | 10.2% | 73.8% | 78.1% | 26.5% | 27.0% | True |
| Education | high school or some college | 26711 | 4214 | 15.8% | 15.6% | 82.1% | 64.7% | 30.3% | 42.7% | True |
| Education | no high school diploma | 2695 | 699 | 25.9% | 23.4% | 88.7% | 45.7% | 36.4% | 63.2% | True |
| Income | higher (7-8) | 26628 | 2446 | 9.2% | 9.9% | 72.0% | 78.5% | 25.3% | 26.1% | True |
| Income | lower (1-3) | 7590 | 1818 | 24.0% | 21.5% | 88.4% | 52.1% | 36.8% | 57.6% | True |
| Income | middle (4-6) | 16518 | 2716 | 16.4% | 16.3% | 82.4% | 61.5% | 29.6% | 45.7% | True |
| Sex | Female | 28339 | 3590 | 12.7% | 12.9% | 79.9% | 72.2% | 29.5% | 34.4% | True |
| Sex | Male | 22397 | 3390 | 15.1% | 14.8% | 80.6% | 66.4% | 30.0% | 40.7% | True |

![Performance by group](images/fairness.png)

Groups differ in how common diabetes is, so one threshold produces different sensitivity
and specificity. Age is the clearest case: a single cut-off misses more cases among
younger people. Any real use would need a decision, made with clinicians and the people
affected, about which differences are acceptable.

## What the model relies on

| feature | pr_auc_drop | std |
|---|---|---|
| GenHlth | 0.0863 | 0.0026 |
| BMI | 0.0782 | 0.0020 |
| Age | 0.0374 | 0.0017 |
| HighBP | 0.0308 | 0.0007 |
| HighChol | 0.0250 | 0.0007 |
| HvyAlcoholConsump | 0.0078 | 0.0006 |
| HeartDiseaseorAttack | 0.0052 | 0.0003 |
| PhysHlth | 0.0041 | 0.0005 |

![Feature importance](images/importance.png)

Importance shows association, not cause. For example, poor general health may follow
from diabetes rather than lead to it.

## Limitations

- Self-reported telephone survey from the United States; undiagnosed cases are
  labelled as healthy.
- Not validated on any other population, country or period.
- Survey weights are not available in this version of the data.
