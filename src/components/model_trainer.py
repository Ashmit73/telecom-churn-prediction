import os
import sys
import json

import numpy as np
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.lightgbm

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.exception import CustomException
from src.logger import logging
from src.config.configuration import AppConfiguration
from src.entity.config_entity import ModelTrainerConfig
from src.entity.artifact_entity import DataTransformationArtifact, ModelTrainerArtifact
from src.utils import save_object


class ModelTrainer:
    def __init__(self, model_trainer_config: ModelTrainerConfig = None):
        self.app_config = AppConfiguration()
        self.model_trainer_config = model_trainer_config or self.app_config.get_model_trainer_config()

    def get_param_grids(self):
        return {
            "Logistic Regression": {
                "C": [0.01, 0.1, 1, 10],
                "class_weight": ["balanced"],
                "solver": ["lbfgs", "liblinear"],
            },
            "Random Forest": {
                "n_estimators": [100, 200, 300],
                "max_depth": [4, 6, 8, None],
                "min_samples_split": [2, 5, 10],
                "class_weight": ["balanced"],
            },
            "Gradient Boosting": {
                "n_estimators": [100, 200],
                "learning_rate": [0.01, 0.05, 0.1],
                "max_depth": [3, 4, 5],
            },
            "XGBoost": {
                "n_estimators": [100, 200, 300],
                "max_depth": [3, 4, 6],
                "learning_rate": [0.01, 0.05, 0.1],
                "scale_pos_weight": [1, 2, 3],
            },
            "LightGBM": {
                "n_estimators": [100, 200, 300],
                "num_leaves": [15, 31, 63],
                "learning_rate": [0.01, 0.05, 0.1],
                "class_weight": ["balanced"],
            },
        }

    def get_base_models(self):
        return {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Random Forest": RandomForestClassifier(random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(random_state=42),
            "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42),
            "LightGBM": LGBMClassifier(random_state=42, verbose=-1),
        }

    def tune_model(self, model, param_grid, X_train, y_train):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=param_grid,
            n_iter=8,
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            random_state=42,
            verbose=0,
        )
        search.fit(X_train, y_train)
        return search.best_estimator_, search.best_params_, search.best_score_

    def _log_model_by_flavor(self, tuned_model):
        try:
            if isinstance(tuned_model, XGBClassifier):
                mlflow.xgboost.log_model(tuned_model, name="model")
            elif isinstance(tuned_model, LGBMClassifier):
                mlflow.lightgbm.log_model(tuned_model, name="model")
            else:
                mlflow.sklearn.log_model(tuned_model, name="model")
        except Exception as e:
            logging.warning(f"MLflow model logging failed for this model: {e}")

    def evaluate_models(self, X_train, y_train, X_test, y_test, models, param_grids):
        try:
            report = {}
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

            for model_name, base_model in models.items():
                logging.info(f"Tuning + training model: {model_name}")

                tuned_model, best_params, cv_f1 = self.tune_model(
                    base_model, param_grids[model_name], X_train, y_train
                )

                cv_acc_scores = cross_val_score(tuned_model, X_train, y_train, cv=cv, scoring="accuracy")
                tuned_model.fit(X_train, y_train)

                y_test_pred = tuned_model.predict(X_test)
                y_test_proba = tuned_model.predict_proba(X_test)[:, 1]

                metrics = {
                    "accuracy": accuracy_score(y_test, y_test_pred),
                    "f1_score": f1_score(y_test, y_test_pred),
                    "precision": precision_score(y_test, y_test_pred),
                    "recall": recall_score(y_test, y_test_pred),
                    "roc_auc": roc_auc_score(y_test, y_test_proba),
                    "cv_f1_mean": cv_f1,
                    "cv_accuracy_mean": float(np.mean(cv_acc_scores)),
                    "best_params": best_params,
                }

                report[model_name] = {"metrics": metrics, "model_obj": tuned_model}

                with mlflow.start_run(run_name=model_name):
                    mlflow.log_params(best_params)
                    mlflow.log_metrics({k: v for k, v in metrics.items() if k != "best_params"})
                    self._log_model_by_flavor(tuned_model)

                logging.info(f"{model_name} -> F1: {metrics['f1_score']:.4f}, ROC-AUC: {metrics['roc_auc']:.4f}")

            return report

        except Exception as e:
            raise CustomException(e, sys)

    def initiate_model_trainer(self, data_transformation_artifact: DataTransformationArtifact) -> ModelTrainerArtifact:
        try:
            train_array = np.load(data_transformation_artifact.transformed_train_file_path)
            test_array = np.load(data_transformation_artifact.transformed_test_file_path)

            X_train, y_train = train_array[:, :-1], train_array[:, -1]
            X_test, y_test = test_array[:, :-1], test_array[:, -1]

            unique, counts = np.unique(y_train, return_counts=True)
            logging.info(f"Class distribution in training data: {dict(zip(unique.tolist(), counts.tolist()))}")

            models = self.get_base_models()
            param_grids = self.get_param_grids()

            mlflow_cfg = self.app_config.get_mlflow_config()
            mlflow.set_experiment(mlflow_cfg["experiment_name"])

            model_report = self.evaluate_models(X_train, y_train, X_test, y_test, models, param_grids)

            best_model_name = max(model_report, key=lambda x: model_report[x]["metrics"]["f1_score"])
            best_model = model_report[best_model_name]["model_obj"]
            best_metrics = model_report[best_model_name]["metrics"]

            if best_metrics["f1_score"] < self.model_trainer_config.expected_f1_score:
                raise CustomException(
                    f"No acceptable model found (best F1 {best_metrics['f1_score']:.4f} "
                    f"< threshold {self.model_trainer_config.expected_f1_score})", sys
                )

            os.makedirs(self.model_trainer_config.model_trainer_dir, exist_ok=True)

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model,
            )

            feature_importance = None
            if hasattr(best_model, "feature_importances_"):
                feature_importance = best_model.feature_importances_.tolist()

            final_report = {
                "best_model_name": best_model_name,
                "metrics": {k: v for k, v in best_metrics.items() if k != "best_params"},
                "best_params": best_metrics["best_params"],
                "feature_importance": feature_importance,
                "all_models_summary": {
                    name: {k: v for k, v in res["metrics"].items() if k != "best_params"}
                    for name, res in model_report.items()
                },
            }

            with open(self.model_trainer_config.metrics_file_path, "w") as f:
                json.dump(final_report, f, indent=4)

            logging.info(
                f"Best model: {best_model_name} | F1: {best_metrics['f1_score']:.4f} "
                f"| ROC-AUC: {best_metrics['roc_auc']:.4f}"
            )

            return ModelTrainerArtifact(
                trained_model_file_path=self.model_trainer_config.trained_model_file_path,
                metrics_file_path=self.model_trainer_config.metrics_file_path,
                f1_score=best_metrics["f1_score"],
                roc_auc=best_metrics["roc_auc"],
            )

        except Exception as e:
            raise CustomException(e, sys)