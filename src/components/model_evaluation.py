import os
import sys
import shutil

import numpy as np
from sklearn.metrics import f1_score

from src.exception import CustomException
from src.logger import logging
from src.config.configuration import AppConfiguration
from src.entity.artifact_entity import (
    DataTransformationArtifact,
    ModelTrainerArtifact,
    ModelEvaluationArtifact,
)
from src.utils import load_object


class ModelEvaluation:
    """
    Guards production from regressions. A freshly trained model only
    replaces the one in artifacts/production/ if it actually beats it on
    F1 against the current test set - otherwise the old model stays live
    and this run is logged as rejected. Without this, a bad retrain (bad
    data, unlucky hyperparameter search) could silently push a worse
    model to serving.
    """

    def __init__(self):
        self.app_config = AppConfiguration()

    def initiate_model_evaluation(
        self,
        data_transformation_artifact: DataTransformationArtifact,
        model_trainer_artifact: ModelTrainerArtifact,
    ) -> ModelEvaluationArtifact:
        try:
            current_model_path = self.app_config.get_model_registry_config()["current_model_path"]

            if not os.path.exists(current_model_path):
                logging.info("No production model found yet - accepting first trained model")
                return self._promote(model_trainer_artifact, current_model_path, improved_f1_score=None)

            test_array = np.load(data_transformation_artifact.transformed_test_file_path)
            X_test, y_test = test_array[:, :-1], test_array[:, -1]

            current_model = load_object(current_model_path)
            new_model = load_object(model_trainer_artifact.trained_model_file_path)

            current_f1 = f1_score(y_test, current_model.predict(X_test))
            new_f1 = f1_score(y_test, new_model.predict(X_test))

            logging.info(f"Production model F1: {current_f1:.4f} | New model F1: {new_f1:.4f}")

            if new_f1 > current_f1:
                return self._promote(model_trainer_artifact, current_model_path, improved_f1_score=new_f1 - current_f1)

            logging.info("New model did not beat production - keeping existing model live")
            return ModelEvaluationArtifact(
                is_model_accepted=False,
                improved_f1_score=new_f1 - current_f1,
                best_model_path=current_model_path,
            )

        except Exception as e:
            raise CustomException(e, sys)

    def _promote(self, model_trainer_artifact: ModelTrainerArtifact, current_model_path: str, improved_f1_score):
        os.makedirs(os.path.dirname(current_model_path), exist_ok=True)
        shutil.copy(model_trainer_artifact.trained_model_file_path, current_model_path)
        logging.info(f"New model promoted to production at {current_model_path}")
        return ModelEvaluationArtifact(
            is_model_accepted=True,
            improved_f1_score=improved_f1_score,
            best_model_path=current_model_path,
        )