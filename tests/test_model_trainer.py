import os
import json
from contextlib import contextmanager
from unittest.mock import MagicMock

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.components.model_trainer import ModelTrainer
from src.entity.config_entity import ModelTrainerConfig
from src.entity.artifact_entity import DataTransformationArtifact
from src.exception import CustomException


@pytest.fixture(autouse=True)
def stub_mlflow(monkeypatch):
    """
    Every test in this file stubs mlflow out entirely - unit tests for
    training logic shouldn't depend on a real ./mlruns directory, and
    stubbing removes several seconds of real logging I/O per test.
    """
    import mlflow

    monkeypatch.setattr(mlflow, "set_experiment", MagicMock())
    monkeypatch.setattr(mlflow, "log_params", MagicMock())
    monkeypatch.setattr(mlflow, "log_metrics", MagicMock())

    @contextmanager
    def fake_start_run(run_name=None):
        yield MagicMock()

    monkeypatch.setattr(mlflow, "start_run", fake_start_run)


@pytest.fixture
def transformed_data_artifact(tmp_path):
    """
    200-row synthetic classification dataset saved as the .npy files
    ModelTrainer expects - decoupled from data_transformation entirely,
    since model_trainer only cares about numeric arrays with the target
    as the last column.
    """
    X, y = make_classification(
        n_samples=200, n_features=6, n_informative=4, weights=[0.7, 0.3], random_state=42
    )
    train_arr = np.c_[X[:160], y[:160]]
    test_arr = np.c_[X[160:], y[160:]]

    train_path = os.path.join(tmp_path, "train.npy")
    test_path = os.path.join(tmp_path, "test.npy")
    np.save(train_path, train_arr)
    np.save(test_path, test_arr)

    return DataTransformationArtifact(
        preprocessor_obj_file_path="",  # not used by model_trainer
        transformed_train_file_path=train_path,
        transformed_test_file_path=test_path,
    )


def _make_trainer(tmp_path, expected_f1_score=0.5):
    mt_dir = os.path.join(tmp_path, "model_trainer")
    config = ModelTrainerConfig(
        model_trainer_dir=mt_dir,
        trained_model_file_path=os.path.join(mt_dir, "model.pkl"),
        metrics_file_path=os.path.join(mt_dir, "metrics.json"),
        expected_f1_score=expected_f1_score,
    )
    return ModelTrainer(model_trainer_config=config)


def _use_lightweight_model(trainer):
    """
    Swaps the real 5-model x RandomizedSearchCV(n_iter=8) sweep for a
    single fast Logistic Regression with a 1-point grid - keeps these
    tests running in under a second instead of the ~30s a full sweep
    takes, while still exercising the real evaluate_models/tune_model
    code path.
    """
    trainer.get_base_models = lambda: {"Logistic Regression": LogisticRegression(max_iter=200, random_state=42)}
    trainer.get_param_grids = lambda: {"Logistic Regression": {"C": [1.0]}}


class TestLogModelByFlavor:
    def test_routes_xgboost_to_xgboost_flavor(self, tmp_path, monkeypatch):
        trainer = _make_trainer(tmp_path)
        xgb_mock = MagicMock()
        sklearn_mock = MagicMock()
        monkeypatch.setattr("mlflow.xgboost.log_model", xgb_mock)
        monkeypatch.setattr("mlflow.sklearn.log_model", sklearn_mock)

        trainer._log_model_by_flavor(XGBClassifier())

        xgb_mock.assert_called_once()
        sklearn_mock.assert_not_called()

    def test_routes_lightgbm_to_lightgbm_flavor(self, tmp_path, monkeypatch):
        trainer = _make_trainer(tmp_path)
        lgbm_mock = MagicMock()
        sklearn_mock = MagicMock()
        monkeypatch.setattr("mlflow.lightgbm.log_model", lgbm_mock)
        monkeypatch.setattr("mlflow.sklearn.log_model", sklearn_mock)

        trainer._log_model_by_flavor(LGBMClassifier())

        lgbm_mock.assert_called_once()
        sklearn_mock.assert_not_called()

    def test_routes_sklearn_model_to_sklearn_flavor(self, tmp_path, monkeypatch):
        trainer = _make_trainer(tmp_path)
        sklearn_mock = MagicMock()
        monkeypatch.setattr("mlflow.sklearn.log_model", sklearn_mock)

        trainer._log_model_by_flavor(LogisticRegression())

        sklearn_mock.assert_called_once()

    def test_logging_failure_does_not_crash_training(self, tmp_path, monkeypatch):
        """A broken MLflow server/logging call should log a warning, not fail the run."""
        trainer = _make_trainer(tmp_path)
        monkeypatch.setattr("mlflow.sklearn.log_model", MagicMock(side_effect=RuntimeError("mlflow down")))

        trainer._log_model_by_flavor(LogisticRegression())  # should not raise


class TestInitiateModelTrainer:
    def test_accepts_model_above_threshold(self, tmp_path, transformed_data_artifact):
        trainer = _make_trainer(tmp_path, expected_f1_score=0.3)
        _use_lightweight_model(trainer)

        artifact = trainer.initiate_model_trainer(transformed_data_artifact)

        assert artifact.f1_score >= 0.3
        assert os.path.exists(artifact.trained_model_file_path)
        assert os.path.exists(artifact.metrics_file_path)

        with open(artifact.metrics_file_path) as f:
            report = json.load(f)
        assert report["best_model_name"] == "Logistic Regression"

    def test_rejects_when_below_threshold(self, tmp_path, transformed_data_artifact):
        """
        expected_f1_score set unreasonably high (0.999) - even a
        well-fit model on this dataset can't hit it, so training should
        raise rather than silently save an underperforming model.
        """
        trainer = _make_trainer(tmp_path, expected_f1_score=0.999)
        _use_lightweight_model(trainer)

        with pytest.raises(CustomException):
            trainer.initiate_model_trainer(transformed_data_artifact)