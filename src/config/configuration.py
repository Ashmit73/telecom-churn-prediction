import os
import sys
import yaml

from src.exception import CustomException
from src.logger import logging
from src.constants import CONFIG_FILE_PATH, SCHEMA_FILE_PATH
from src.entity.config_entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    ModelTrainerConfig,
)


def read_yaml(file_path: str) -> dict:
    try:
        with open(file_path, "rb") as f:
            return yaml.safe_load(f)
    except Exception as e:
        raise CustomException(e, sys)


class AppConfiguration:
    """
    Thin wrapper around config.yaml / schema.yaml. Components call the
    get_*_config() methods instead of reading yaml themselves - keeps the
    yaml parsing in one place so if the file layout changes later, only
    this class needs updating.
    """

    def __init__(self, config_file_path: str = CONFIG_FILE_PATH, schema_file_path: str = SCHEMA_FILE_PATH):
        self.config = read_yaml(config_file_path)
        self.schema = read_yaml(schema_file_path)
        logging.info("Loaded config.yaml and schema.yaml")

    def get_schema(self) -> dict:
        return self.schema

    def get_raw_data_path(self) -> str:
        # resolve relative to the project root (two levels up from this
        # file: src/config/configuration.py -> src/config -> src -> root)
        # instead of the current working directory - avoids the classic
        # "works when I run it from the root, breaks from anywhere else"
        # bug
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        raw_path = os.path.join(project_root, self.config["data_source"]["raw_data_path"])

        if not os.path.exists(raw_path):
            data_dir = os.path.dirname(raw_path)
            available = os.listdir(data_dir) if os.path.isdir(data_dir) else []
            raise FileNotFoundError(
                f"Raw data file not found at: {raw_path}\n"
                f"Files actually present in {data_dir}: {available}\n"
                f"Fix: update 'data_source.raw_data_path' in src/config/config.yaml "
                f"to match the real filename, or place the CSV at that path."
            )

        return raw_path

    def get_training_params(self) -> dict:
        return self.config["training"]

    def get_mlflow_config(self) -> dict:
        return self.config["mlflow"]

    def get_model_registry_config(self) -> dict:
        return self.config["model_registry"]

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        return DataIngestionConfig()

    def get_data_transformation_config(self) -> DataTransformationConfig:
        return DataTransformationConfig()

    def get_model_trainer_config(self) -> ModelTrainerConfig:
        cfg = ModelTrainerConfig()
        cfg.expected_f1_score = self.config["training"]["f1_min_threshold"]
        return cfg