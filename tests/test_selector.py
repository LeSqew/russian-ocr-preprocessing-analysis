import joblib
import pandas as pd
import numpy as np
from scripts.train import FEATURES, METHODS, fit, select


def test_policy(tmp_path):
    assert not set(FEATURES) & {"group_id", "coverage", "f1_50", "annotation_count", "sample_id"}
    x = pd.DataFrame(np.random.default_rng(12).random((20, len(FEATURES))), columns=FEATURES)
    y = pd.DataFrame(np.zeros((20, len(METHODS))), columns=METHODS)
    y["P02"] = 0.5
    model = fit(x, y)
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    scores = joblib.load(path).predict(x)
    assert (select(scores, METHODS) == "P02").all()
    scores[:, 0] = 0.499
    assert (select(scores, METHODS) == "P00").all()
