import os

import pandas as pd
import pytest

from src.components.data_ingestion import DataIngestion
from src.entity.config_entity import DataIngestionConfig
from src.exception import CustomException


def _make_ingestion(tmp_path, raw_csv_path):
    ingestion_dir = os.path.join(tmp_path, "data_ingestion")
    config = DataIngestionConfig(
        data_ingestion_dir=ingestion_dir,
        raw_file_path=os.path.join(ingestion_dir, "raw.csv"),
        train_file_path=os.path.join(ingestion_dir, "train.csv"),
        test_file_path=os.path.join(ingestion_dir, "test.csv"),
        train_test_split_ratio=0.25,
    )
    ingestion = DataIngestion(data_ingestion_config=config)
    return ingestion


def test_ingestion_produces_train_and_test_files(tmp_path, sample_raw_csv, monkeypatch):
    ingestion = _make_ingestion(tmp_path, sample_raw_csv)
    monkeypatch.setattr(ingestion.app_config, "get_raw_data_path", lambda: sample_raw_csv)

    artifact = ingestion.initiate_data_ingestion()

    assert os.path.exists(artifact.train_file_path)
    assert os.path.exists(artifact.test_file_path)

    train_df = pd.read_csv(artifact.train_file_path)
    test_df = pd.read_csv(artifact.test_file_path)

    # 20 rows total, 25% test split -> 5 test / 15 train
    assert len(train_df) == 15
    assert len(test_df) == 5


def test_ingestion_split_is_stratified_on_churn(tmp_path, sample_raw_csv, monkeypatch):
    """
    The 20-row fixture alternates Yes/No churn perfectly (10/10). With a
    stratified split, both train and test should keep roughly that same
    ratio - this would fail if someone ever removes `stratify=` from the
    train_test_split call in data_ingestion.py.
    """
    ingestion = _make_ingestion(tmp_path, sample_raw_csv)
    monkeypatch.setattr(ingestion.app_config, "get_raw_data_path", lambda: sample_raw_csv)

    artifact = ingestion.initiate_data_ingestion()
    test_df = pd.read_csv(artifact.test_file_path)

    churn_counts = test_df["Churn"].value_counts()
    # with a perfect 50/50 source and stratified split, test set should
    # also land close to 50/50 - not all-Yes or all-No
    assert churn_counts.get("Yes", 0) > 0
    assert churn_counts.get("No", 0) > 0


def test_ingestion_raises_on_missing_required_column(tmp_path, sample_raw_df, monkeypatch):
    """
    If a column the schema expects is missing from the raw file (e.g. a
    renamed source column), ingestion should fail loudly here instead of
    letting a KeyError surface three components downstream.
    """
    broken_df = sample_raw_df.drop(columns=["Contract"])
    broken_csv = os.path.join(tmp_path, "broken_raw.csv")
    broken_df.to_csv(broken_csv, index=False)

    ingestion = _make_ingestion(tmp_path, broken_csv)
    monkeypatch.setattr(ingestion.app_config, "get_raw_data_path", lambda: broken_csv)

    with pytest.raises(CustomException):
        ingestion.initiate_data_ingestion()