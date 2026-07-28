import os
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from src.exception import CustomException
from src.logger import logging
from src.config.configuration import AppConfiguration
from src.entity.config_entity import DataTransformationConfig
from src.entity.artifact_entity import DataIngestionArtifact, DataTransformationArtifact
from src.utils import save_object


class DataTransformation:
    def __init__(self, data_transformation_config: DataTransformationConfig = None):
        self.data_transformation_config = data_transformation_config or DataTransformationConfig()
        self.app_config = AppConfiguration()

    def get_data_transformer_object(self, num_cols, cat_cols):
        try:
            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]
            )

            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("one_hot_encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
                ]
            )

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num_pipeline", num_pipeline, num_cols),
                    ("cat_pipeline", cat_pipeline, cat_cols)
                ]
            )

            return preprocessor

        except Exception as e:
            raise CustomException(e, sys)

    def _clean_total_charges(self, df: pd.DataFrame) -> pd.DataFrame:
        # TotalCharges arrives as a string with blanks for customers who
        # just signed up (tenure=0) - coerce to numeric, blanks become NaN
        # and get handled by the median imputer in the pipeline anyway
        if "TotalCharges" in df.columns:
            df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        return df

    def initiate_data_transformation(self, data_ingestion_artifact: DataIngestionArtifact) -> DataTransformationArtifact:
        try:
            train_df = pd.read_csv(data_ingestion_artifact.train_file_path)
            test_df = pd.read_csv(data_ingestion_artifact.test_file_path)

            logging.info("Data Transformation started")

            train_df.columns = train_df.columns.str.strip()
            test_df.columns = test_df.columns.str.strip()

            train_df = self._clean_total_charges(train_df)
            test_df = self._clean_total_charges(test_df)

            schema = self.app_config.get_schema()
            target_column_name = schema["target_column"]
            drop_cols = schema.get("drop_columns", []) + [target_column_name]
            drop_cols = [c for c in drop_cols if c in train_df.columns]

            input_feature_train_df = train_df.drop(columns=drop_cols, axis=1)
            target_feature_train_df = train_df[target_column_name].apply(
                lambda x: 1 if str(x).strip().lower() == "yes" else 0)

            input_feature_test_df = test_df.drop(columns=drop_cols, axis=1)
            target_feature_test_df = test_df[target_column_name].apply(
                lambda x: 1 if str(x).strip().lower() == "yes" else 0)

            # use schema-declared columns rather than auto-detecting dtypes -
            # auto-detect broke silently before when TotalCharges came in as
            # object dtype (string) and got bucketed as categorical instead
            # of numerical
            numerical_columns = [c for c in schema["numerical_columns"] if c in input_feature_train_df.columns]
            categorical_columns = [c for c in schema["categorical_columns"] if c in input_feature_train_df.columns]

            logging.info(f"Numerical columns: {numerical_columns}")
            logging.info(f"Categorical columns: {categorical_columns}")

            preprocessing_obj = self.get_data_transformer_object(numerical_columns, categorical_columns)

            input_feature_train_arr = preprocessing_obj.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessing_obj.transform(input_feature_test_df)

            train_arr = np.c_[input_feature_train_arr, np.array(target_feature_train_df)]
            test_arr = np.c_[input_feature_test_arr, np.array(target_feature_test_df)]

            os.makedirs(self.data_transformation_config.data_transformation_dir, exist_ok=True)
            np.save(self.data_transformation_config.transformed_train_file_path, train_arr)
            np.save(self.data_transformation_config.transformed_test_file_path, test_arr)

            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj
            )

            logging.info("Saved preprocessor object successfully")

            return DataTransformationArtifact(
                preprocessor_obj_file_path=self.data_transformation_config.preprocessor_obj_file_path,
                transformed_train_file_path=self.data_transformation_config.transformed_train_file_path,
                transformed_test_file_path=self.data_transformation_config.transformed_test_file_path,
            )

        except Exception as e:
            raise CustomException(e, sys)