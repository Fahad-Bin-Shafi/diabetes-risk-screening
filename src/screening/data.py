"""Download, generate and split the survey data."""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import AUDIT_ONLY, INPUTS, TARGET, DataError, validate

DATASET_URL = "https://archive.ics.uci.edu/static/public/891/data.csv"
DATASET_PAGE = "https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators"
DATASET_SOURCE = (
    "CDC Diabetes Health Indicators, UCI Machine Learning Repository (id 891), "
    "derived from the CDC Behavioral Risk Factor Surveillance System survey"
)
MAX_DOWNLOAD = 60_000_000
FILE_NAME = "cdc_diabetes.csv"
# Share of rows in each part. Calibration and threshold selection each need data
# the model has not been fitted on, and the test set is used once.
SPLITS = (("train", 0.6), ("calibration", 0.1), ("validation", 0.1), ("test", 0.2))


def download(folder: Path, url: str = DATASET_URL) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / FILE_NAME
    if target.exists():
        return target
    request = urllib.request.Request(url, headers={"User-Agent": "screening-project"})
    with urllib.request.urlopen(request, timeout=180) as response:
        payload = response.read(MAX_DOWNLOAD + 1)
    if len(payload) > MAX_DOWNLOAD:
        raise DataError("download is larger than expected; stopped")
    if TARGET.encode() not in payload[:2000]:
        raise DataError("the downloaded file does not look like the expected dataset")
    partial = target.with_suffix(".part")
    partial.write_bytes(payload)
    partial.replace(target)
    return target


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise DataError(f"{path} does not exist; run 'screening download' first")
    return validate(pd.read_csv(path), require=tuple(AUDIT_ONLY), require_target=True)


def synthetic(rows: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Generated survey answers for tests and demonstrations. Not real people."""
    if rows < 500:
        raise DataError("use at least 500 synthetic rows")
    rng = np.random.default_rng(seed)
    age = rng.integers(1, 14, rows)
    bmi = np.clip(rng.normal(28, 6, rows), 14, 70).round()
    high_bp = rng.binomial(1, 1 / (1 + np.exp(-(-2.6 + 0.22 * age + 0.07 * (bmi - 28)))))
    high_chol = rng.binomial(1, 0.2 + 0.03 * age)
    general = np.clip(np.round(rng.normal(2.3 + 0.05 * (bmi - 28) + 0.5 * high_bp, 0.9)), 1, 5)
    logit = (-5.2 + 0.17 * age + 0.09 * (bmi - 28) + 0.9 * high_bp + 0.6 * high_chol
             + 0.55 * (general - 2))
    data = {
        "Age": age, "BMI": bmi, "HighBP": high_bp, "HighChol": high_chol, "GenHlth": general,
        "Sex": rng.binomial(1, 0.44, rows),
        "PhysHlth": np.clip(rng.poisson(general * 1.3) - 1, 0, 30),
        "MentHlth": np.clip(rng.poisson(3, rows), 0, 30),
        "Income": rng.integers(1, 9, rows),
        "Education": rng.integers(1, 7, rows),
        TARGET: rng.binomial(1, 1 / (1 + np.exp(-logit))),
    }
    rates = {"CholCheck": 0.96, "DiffWalk": 0.17, "Stroke": 0.04, "HeartDiseaseorAttack": 0.09,
             "Smoker": 0.44, "PhysActivity": 0.75, "Fruits": 0.63, "Veggies": 0.81,
             "HvyAlcoholConsump": 0.06, "AnyHealthcare": 0.95, "NoDocbcCost": 0.08}
    for name, rate in rates.items():
        data[name] = rng.binomial(1, rate, rows)
    return validate(pd.DataFrame(data), require=tuple(AUDIT_ONLY), require_target=True)


def split(frame: pd.DataFrame, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Divide rows so that identical answer sets never fall in two parts.

    Survey data has many people with exactly the same answers. A plain random
    split would put copies in both training and test data and flatter the model.
    Each distinct answer set is therefore assigned to one part as a whole.
    """
    keys = pd.util.hash_pandas_object(frame[list(INPUTS)], index=False)
    unique = keys.unique()
    rng = np.random.default_rng(seed)
    unique = rng.permutation(unique)
    counts = keys.value_counts().reindex(unique).to_numpy()
    # Position of each group's midpoint along the rows decides its part.
    midpoint = (np.cumsum(counts) - counts / 2) / counts.sum()
    edges = np.cumsum([share for _, share in SPLITS])[:-1]
    part_of_group = pd.Series(np.searchsorted(edges, midpoint), index=unique)
    part = keys.map(part_of_group).to_numpy()
    pieces = {name: frame[part == i] for i, (name, _) in enumerate(SPLITS)}
    for name, piece in pieces.items():
        if piece[TARGET].nunique() < 2:
            raise DataError(f"the {name} part has only one outcome; more data is needed")
    return pieces
