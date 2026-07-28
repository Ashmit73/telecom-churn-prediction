import os
from datetime import datetime

TIMESTAMP = datetime.now().strftime("%m_%d_%Y_%H_%M_%S")

# root dirs
ARTIFACT_DIR = "artifacts"
CONFIG_DIR = os.path.join("src", "config")
CONFIG_FILE_PATH = os.path.join(CONFIG_DIR, "config.yaml")
SCHEMA_FILE_PATH = os.path.join(CONFIG_DIR, "schema.yaml")

# data ingestion
DATA_INGESTION_DIR_NAME = "data_ingestion"
RAW_DATA_FILE_NAME = "raw.csv"
TRAIN_FILE_NAME = "train.csv"
TEST_FILE_NAME = "test.csv"
TRAIN_TEST_SPLIT_RATIO = 0.2

# data transformation
DATA_TRANSFORMATION_DIR_NAME = "data_transformation"
PREPROCESSOR_FILE_NAME = "preprocessor.pkl"
TRANSFORMED_TRAIN_FILE_NAME = "train.npy"
TRANSFORMED_TEST_FILE_NAME = "test.npy"

# model trainer
MODEL_TRAINER_DIR_NAME = "model_trainer"
MODEL_FILE_NAME = "model.pkl"
METRICS_FILE_NAME = "metrics.json"
MODEL_F1_MIN_SCORE = 0.5

TARGET_COLUMN = "Churn"