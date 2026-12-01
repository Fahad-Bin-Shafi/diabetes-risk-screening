"""The survey variables: meaning, allowed values and how they are used.

Source data: CDC Behavioral Risk Factor Surveillance System (BRFSS) survey, as
published in the UCI "CDC Diabetes Health Indicators" dataset.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

TARGET = "Diabetes_binary"  # 1 = reported prediabetes or diabetes


class DataError(ValueError):
    """The input data cannot be used."""


@dataclass(frozen=True)
class Variable:
    question: str
    low: int
    high: int
    labels: tuple[str, ...] = ()  # for categorical answers, from ``low`` upward
    reference: int | None = None  # healthier value used to explain a result


def _yes_no(question: str, reference: int | None = None) -> Variable:
    return Variable(question, 0, 1, ("No", "Yes"), reference)


AGE_BANDS = ("18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59",
             "60-64", "65-69", "70-74", "75-79", "80 or older")

# Inputs of the model: things a person can answer at a screening desk.
INPUTS: dict[str, Variable] = {
    "Age": Variable("Age group", 1, 13, AGE_BANDS),
    "Sex": Variable("Sex recorded in the survey", 0, 1, ("Female", "Male")),
    "BMI": Variable("Body mass index", 10, 99, reference=24),
    "HighBP": _yes_no("Told you have high blood pressure", 0),
    "HighChol": _yes_no("Told you have high cholesterol", 0),
    "CholCheck": _yes_no("Cholesterol checked in the last 5 years"),
    "GenHlth": Variable("General health", 1, 5,
                        ("Excellent", "Very good", "Good", "Fair", "Poor"), reference=2),
    "PhysHlth": Variable("Days of poor physical health in the last 30", 0, 30, reference=0),
    "MentHlth": Variable("Days of poor mental health in the last 30", 0, 30, reference=0),
    "DiffWalk": _yes_no("Serious difficulty walking or climbing stairs", 0),
    "Stroke": _yes_no("Ever had a stroke"),
    "HeartDiseaseorAttack": _yes_no("Coronary heart disease or heart attack"),
    "Smoker": _yes_no("Smoked at least 100 cigarettes in your life", 0),
    "PhysActivity": _yes_no("Physical activity in the last 30 days (outside work)", 1),
    "Fruits": _yes_no("Eat fruit at least once a day", 1),
    "Veggies": _yes_no("Eat vegetables at least once a day", 1),
    "HvyAlcoholConsump": _yes_no("Heavy alcohol consumption"),
}

# Recorded in the data but deliberately not used to predict: they describe social
# circumstances and access to care. They are used to audit fairness.
AUDIT_ONLY: dict[str, Variable] = {
    "Income": Variable("Household income band", 1, 8),
    "Education": Variable("Education level", 1, 6),
    "AnyHealthcare": _yes_no("Has any health care coverage"),
    "NoDocbcCost": _yes_no("Could not see a doctor because of cost"),
}


def validate(frame: pd.DataFrame, require: tuple[str, ...] = (), require_target: bool = False
             ) -> pd.DataFrame:
    """Check model inputs (plus any extra columns asked for) and return them as numbers."""
    columns = list(INPUTS) + list(require) + ([TARGET] if require_target else [])
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise DataError(f"missing column(s): {', '.join(missing)}")
    if frame.empty:
        raise DataError("there are no rows")
    result = frame[columns].apply(pd.to_numeric, errors="coerce").astype(float)
    problems = []
    for column in columns:
        values = result[column]
        if column == TARGET:
            low, high = 0, 1
        else:
            variable = INPUTS.get(column) or AUDIT_ONLY[column]
            low, high = variable.low, variable.high
        bad = ~np.isfinite(values) | ~values.between(low, high)
        # BMI may be fractional; every other answer is a whole number.
        if column != "BMI":
            bad |= values.notna() & (values % 1 != 0)
        if bad.any():
            kind = "a number" if column == "BMI" else "a whole number"
            problems.append(f"{column}: {int(bad.sum())} value(s) not {kind} from {low} to {high}")
    if problems:
        raise DataError("; ".join(problems))
    return result
