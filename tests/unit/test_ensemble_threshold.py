import numpy as np
import pandas as pd
import sys
import types
import pytest

# Provide lightweight mlflow stub for unit tests on host environments
# where mlflow is not installed.
if "mlflow" not in sys.modules:
    mlflow_stub = types.ModuleType("mlflow")
    pyfunc_stub = types.ModuleType("mlflow.pyfunc")

    class _PythonModel:
        pass

    pyfunc_stub.PythonModel = _PythonModel
    mlflow_stub.pyfunc = pyfunc_stub
    sys.modules["mlflow"] = mlflow_stub
    sys.modules["mlflow.pyfunc"] = pyfunc_stub

pytest.importorskip("sklearn")

from batch.build_ensemble import FraudEnsembleModel


class DummySupervisedModel:
    def predict_proba(self, x):
        n = len(x)
        p = np.linspace(0.1, 0.9, n)
        return np.column_stack([1 - p, p])


class DummyAutoencoder:
    def predict(self, arr, verbose=0):
        return arr * 0.95


def test_ensemble_uses_decision_threshold():
    model = FraudEnsembleModel(
        supervised_model=DummySupervisedModel(),
        autoencoder_model=DummyAutoencoder(),
        autoencoder_threshold=0.1,
        meta_learner=None,
        feature_engineer=None,
        feature_columns=["a", "b"],
        decision_threshold=0.8,
    )
    df = pd.DataFrame({"a": [0.1, 0.2, 0.3], "b": [0.4, 0.5, 0.6]})
    pred = model.predict(None, df)
    assert set(pred.columns) == {"fraud_score", "predicted_label", "supervised_score", "autoencoder_score"}
    assert pred["predicted_label"].isin([0, 1]).all()
    assert pred["predicted_label"].sum() <= 1

