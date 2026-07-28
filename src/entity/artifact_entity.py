from dataclasses import dataclass
from typing import Optional


@dataclass
class DataIngestionArtifact:
    train_file_path: str
    test_file_path: str


@dataclass
class DataTransformationArtifact:
    preprocessor_obj_file_path: str
    transformed_train_file_path: str
    transformed_test_file_path: str


@dataclass
class ModelTrainerArtifact:
    trained_model_file_path: str
    metrics_file_path: str
    f1_score: float
    roc_auc: float


@dataclass
class ModelEvaluationArtifact:
    # is_model_accepted stays False if the new model doesn't beat the
    # previously deployed one - stops a worse model from overwriting
    # production silently
    is_model_accepted: bool
    improved_f1_score: Optional[float]
    best_model_path: str