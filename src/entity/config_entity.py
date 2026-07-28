import os
from dataclasses import dataclass

from src.constants import (
    ARTIFACT_DIR,
    TIMESTAMP,
    DATA_INGESTION_DIR_NAME,
    RAW_DATA_FILE_NAME,
    TRAIN_FILE_NAME,
    TEST_FILE_NAME,
    TRAIN_TEST_SPLIT_RATIO,
    DATA_TRANSFORMATION_DIR_NAME,
    PREPROCESSOR_FILE_NAME,
    TRANSFORMED_TRAIN_FILE_NAME,
    TRANSFORMED_TEST_FILE_NAME,
    MODEL_TRAINER_DIR_NAME,
    MODEL_FILE_NAME,
    METRICS_FILE_NAME,
    MODEL_F1_MIN_SCORE,
)


@dataclass
class TrainingPipelineConfig:
    # every run gets its own timestamped folder under artifacts/, so old
    # runs never get clobbered and mlflow / metrics can be cross-checked
    # against the exact artifacts that produced them
    artifact_dir: str = os.path.join(ARTIFACT_DIR, TIMESTAMP)


training_pipeline_config = TrainingPipelineConfig()


@dataclass
class DataIngestionConfig:
    data_ingestion_dir: str = os.path.join(training_pipeline_config.artifact_dir, DATA_INGESTION_DIR_NAME)
    raw_file_path: str = os.path.join(data_ingestion_dir, RAW_DATA_FILE_NAME)
    train_file_path: str = os.path.join(data_ingestion_dir, TRAIN_FILE_NAME)
    test_file_path: str = os.path.join(data_ingestion_dir, TEST_FILE_NAME)
    train_test_split_ratio: float = TRAIN_TEST_SPLIT_RATIO


@dataclass
class DataTransformationConfig:
    data_transformation_dir: str = os.path.join(training_pipeline_config.artifact_dir, DATA_TRANSFORMATION_DIR_NAME)
    preprocessor_obj_file_path: str = os.path.join(data_transformation_dir, PREPROCESSOR_FILE_NAME)
    transformed_train_file_path: str = os.path.join(data_transformation_dir, TRANSFORMED_TRAIN_FILE_NAME)
    transformed_test_file_path: str = os.path.join(data_transformation_dir, TRANSFORMED_TEST_FILE_NAME)


@dataclass
class ModelTrainerConfig:
    model_trainer_dir: str = os.path.join(training_pipeline_config.artifact_dir, MODEL_TRAINER_DIR_NAME)
    trained_model_file_path: str = os.path.join(model_trainer_dir, MODEL_FILE_NAME)
    metrics_file_path: str = os.path.join(model_trainer_dir, METRICS_FILE_NAME)
    expected_f1_score: float = MODEL_F1_MIN_SCORE