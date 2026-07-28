import os
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

from src.exception import CustomException
from src.logger import logging
from src.config.configuration import AppConfiguration
from src.entity.config_entity import DataIngestionConfig
from src.entity.artifact_entity import DataIngestionArtifact


class DataIngestion:
    def __init__(self, data_ingestion_config: DataIngestionConfig = None):
        self.data_ingestion_config = data_ingestion_config or DataIngestionConfig()
        self.app_config = AppConfiguration()

    def _validate_schema(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Checks the raw file actually has the columns schema.yaml expects
        before anything downstream touches it. Cheap check, saves a lot of
        confusing errors three components later if a column got renamed
        upstream (this has happened to me before with the TotalCharges
        column specifically - source exports it as 'Total Charges' sometimes).
        """
        schema = self.app_config.get_schema()
        df.columns = df.columns.str.strip()

        expected_columns = set(schema["columns"].keys())
        actual_columns = set(df.columns)
        missing = expected_columns - actual_columns

        if missing:
            raise CustomException(f"Missing expected columns in raw data: {missing}", sys)

        return df

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        try:
            logging.info("Data ingestion started")

            raw_data_path = self.app_config.get_raw_data_path()
            df = pd.read_csv(raw_data_path)
            df = self._validate_schema(df)

            os.makedirs(self.data_ingestion_config.data_ingestion_dir, exist_ok=True)
            df.to_csv(self.data_ingestion_config.raw_file_path, index=False)

            train_df, test_df = train_test_split(
                df,
                test_size=self.data_ingestion_config.train_test_split_ratio,
                random_state=42,
                stratify=df[self.app_config.get_schema()["target_column"]],
            )

            train_df.to_csv(self.data_ingestion_config.train_file_path, index=False)
            test_df.to_csv(self.data_ingestion_config.test_file_path, index=False)

            logging.info(
                f"Ingestion done - train: {train_df.shape}, test: {test_df.shape}"
            )

            return DataIngestionArtifact(
                train_file_path=self.data_ingestion_config.train_file_path,
                test_file_path=self.data_ingestion_config.test_file_path,
            )

        except Exception as e:
            raise CustomException(e, sys)