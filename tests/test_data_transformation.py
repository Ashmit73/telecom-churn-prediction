import os

import numpy as np
import pandas as pd
import pytest

from src.components.data_transformation import DataTransformation
from src.entity.config_entity import DataTransformationConfig
from src.entity.artifact_entity import DataIngestionArtifact


@pytest.fixture
def ingestion_artifact(tmp_path, sample_raw_df):
    # skip DataIngestion entirely here - transformation should be testable
    # on its own given a train/test csv, without needing a real ingestion run
    train_df = sample_raw_df.iloc[:15]
    test_df = sample_raw_df.iloc[15:]

    train_path = os.path.join(tmp_path, "train.csv")
    test_path = os.path.join(tmp_path, "test.csv")
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    return DataIngestionArtifact(train_file_path=train_path, test_file_path=test_path)


def _make_transformation(tmp_path):
    dt_dir = os.path.join(tmp_path, "data_transformation")
    config = DataTransformationConfig(
        data_transformation_dir=dt_dir,
        preprocessor_obj_file_path=os.path.join(dt_dir, "preprocessor.pkl"),
        transformed_train_file_path=os.path.join(dt_dir, "train.npy"),
        transformed_test_file_path=os.path.join(dt_dir, "test.npy"),
    )
    return DataTransformation(data_transformation_config=config)


def test_transformation_handles_blank_total_charges(tmp_path, ingestion_artifact):
    """
    sample_raw_df's first row has an intentionally blank TotalCharges
    (mirrors real zero-tenure customers in the actual dataset). This
    should get coerced to NaN and median-imputed rather than crashing
    ColumnTransformer with a dtype error.
    """
    transformation = _make_transformation(tmp_path)
    artifact = transformation.initiate_data_transformation(ingestion_artifact)

    train_arr = np.load(artifact.transformed_train_file_path)
    assert not np.isnan(train_arr).any(), "transformed output should have no NaNs after imputation"


def test_transformation_output_shapes_match(tmp_path, ingestion_artifact):
    transformation = _make_transformation(tmp_path)
    artifact = transformation.initiate_data_transformation(ingestion_artifact)

    train_arr = np.load(artifact.transformed_train_file_path)
    test_arr = np.load(artifact.transformed_test_file_path)

    # same number of columns (features + target) in both train and test,
    # even though row counts differ
    assert train_arr.shape[1] == test_arr.shape[1]

    # last column is the binary target (0/1) appended in initiate_data_transformation
    assert set(np.unique(train_arr[:, -1])).issubset({0.0, 1.0})


def test_transformation_saves_preprocessor_object(tmp_path, ingestion_artifact):
    transformation = _make_transformation(tmp_path)
    artifact = transformation.initiate_data_transformation(ingestion_artifact)

    assert os.path.exists(artifact.preprocessor_obj_file_path)
    assert os.path.getsize(artifact.preprocessor_obj_file_path) > 0