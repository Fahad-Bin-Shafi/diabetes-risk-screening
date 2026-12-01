import pytest

from screening import data, train

FAST = train.Settings(folds=3, trees=20, bootstrap_rounds=30, importance_repeats=1)


@pytest.fixture(scope="session")
def frame():
    return data.synthetic(rows=6000, seed=1)


@pytest.fixture(scope="session")
def trained(tmp_path_factory, frame):
    folder = tmp_path_factory.mktemp("artifacts")
    results = train.train(frame, folder, FAST, source="Generated sample data")
    return folder, results
