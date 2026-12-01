import io

import numpy as np
import pandas as pd
import pytest

from screening import data
from screening.schema import INPUTS, TARGET, DataError, validate


def test_synthetic_is_repeatable_and_imbalanced(frame):
    pd.testing.assert_frame_equal(frame, data.synthetic(rows=6000, seed=1))
    assert 0.03 < frame[TARGET].mean() < 0.4
    with pytest.raises(DataError):
        data.synthetic(10)


@pytest.mark.parametrize(
    "column, value",
    [("Age", 0), ("Age", 14), ("BMI", 5), ("HighBP", 2), ("HighBP", 0.5),
     ("GenHlth", np.nan), ("PhysHlth", 31), ("Sex", "x")],
)
def test_invalid_answers_are_rejected(frame, column, value):
    row = frame.head(1).astype(object)
    row.iloc[0, row.columns.get_loc(column)] = value
    with pytest.raises(DataError, match=column):
        validate(row)


def test_fractional_bmi_is_allowed(frame):
    assert validate(frame.head(1).assign(BMI=27.4))["BMI"].iloc[0] == 27.4


def test_missing_column(frame):
    with pytest.raises(DataError, match="Smoker"):
        validate(frame.drop(columns="Smoker"))


def test_audit_variables_are_not_model_inputs():
    assert not {"Income", "Education", "NoDocbcCost", "AnyHealthcare", TARGET} & set(INPUTS)


def test_split_never_shares_identical_answers(frame):
    # Make many exact duplicates, as real survey data has.
    doubled = pd.concat([frame, frame.sample(2000, random_state=0)], ignore_index=True)
    parts = data.split(doubled)
    keys = [set(pd.util.hash_pandas_object(p[list(INPUTS)], index=False)) for p in parts.values()]
    for index, first in enumerate(keys):
        for second in keys[index + 1:]:
            assert not first & second
    assert sum(len(p) for p in parts.values()) == len(doubled)
    for name, share in data.SPLITS:
        assert len(parts[name]) / len(doubled) == pytest.approx(share, abs=0.02)


def test_split_is_repeatable(frame):
    first, second = data.split(frame, seed=5), data.split(frame, seed=5)
    pd.testing.assert_frame_equal(first["test"], second["test"])


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def test_download_checks_content(tmp_path, monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _Response(b"<html>error"))
    with pytest.raises(DataError, match="does not look like"):
        data.download(tmp_path, url="https://example.invalid/data.csv")
    assert not (tmp_path / data.FILE_NAME).exists()


def test_download_and_load(tmp_path, monkeypatch, frame):
    payload = frame.to_csv(index=False).encode()
    header = payload.split(b"\n")[0]
    assert TARGET.encode() in header
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _Response(payload))
    path = data.download(tmp_path, url="https://example.invalid/data.csv")
    assert len(data.load(path)) == len(frame)
    with pytest.raises(DataError, match="download"):
        data.load(tmp_path / "none.csv")
