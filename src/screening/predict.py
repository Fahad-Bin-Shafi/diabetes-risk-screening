"""Score people with a saved model and explain individual results."""

from pathlib import Path

import joblib
import pandas as pd
import sklearn

from .schema import INPUTS, DataError, validate


class Screener:
    """Model files are Python pickles. Only load files you trained yourself."""

    def __init__(self, path: Path):
        path = Path(path)
        if not path.exists():
            raise DataError(f"no model at {path}; run 'screening train' first")
        self.bundle = joblib.load(path)
        trained_with = self.info["sklearn_version"]
        if trained_with != sklearn.__version__:
            raise DataError(
                f"model was trained with scikit-learn {trained_with}, but "
                f"{sklearn.__version__} is installed; train it again")

    @property
    def info(self) -> dict:
        return self.bundle["info"]

    @property
    def threshold(self) -> float:
        return self.bundle["threshold"]

    def score(self, frame: pd.DataFrame) -> pd.DataFrame:
        data = validate(frame)[self.bundle["inputs"]]
        probability = self.bundle["model"].probability(data)
        return pd.DataFrame({
            "probability": probability,
            "refer_for_test": probability >= self.threshold,
        }, index=frame.index)

    def explain(self, answers: dict) -> pd.DataFrame:
        """How the estimate would differ if one answer were the healthier one.

        This describes the model, not the body: it does not show that changing a
        habit would change anyone's risk by that amount.
        """
        person = validate(pd.DataFrame([answers]))[self.bundle["inputs"]]
        base = float(self.bundle["model"].probability(person)[0])
        rows = []
        for name, variable in INPUTS.items():
            if variable.reference is None:
                continue
            value = person.iloc[0][name]
            worse = (value < variable.reference) if name == "PhysActivity" \
                or name in ("Fruits", "Veggies") else (value > variable.reference)
            if not worse:
                continue
            changed = person.assign(**{name: float(variable.reference)})
            difference = base - float(self.bundle["model"].probability(changed)[0])
            if difference > 0.0005:
                rows.append({"factor": variable.question, "estimate_difference": difference})
        columns = ["factor", "estimate_difference"]
        return pd.DataFrame(rows, columns=columns).sort_values(
            "estimate_difference", ascending=False, ignore_index=True)
