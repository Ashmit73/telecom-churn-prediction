import sys

import pandas as pd

from src.exception import CustomException
from src.logger import logging
from src.config.configuration import AppConfiguration
from src.utils import load_object


class PredictPipeline:
    """
    Loads whatever's currently in artifacts/production/ - this is
    deliberately separate from ModelTrainer's model. Training can run
    and produce a rejected model (see model_evaluation.py) without ever
    touching what this class serves. Model + preprocessor are loaded
    once in __init__ rather than per-request, since re-reading a pickle
    off disk on every API call is wasted latency.
    """

    def __init__(self):
        try:
            app_config = AppConfiguration()
            registry = app_config.get_model_registry_config()

            self.schema = app_config.get_schema()
            self.model = load_object(registry["current_model_path"])
            self.preprocessor = load_object(registry["current_preprocessor_path"])

            logging.info("PredictPipeline loaded production model + preprocessor")
        except Exception as e:
            raise CustomException(e, sys)

    def _clean_total_charges(self, df: pd.DataFrame) -> pd.DataFrame:
        if "TotalCharges" in df.columns:
            df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        return df

    def predict(self, input_df: pd.DataFrame) -> pd.DataFrame:
        """
        input_df: raw feature columns, same shape as one row of the
        original CSV minus customerID/Churn. Returns input_df with two
        new columns appended: churn_prediction (0/1) and
        churn_probability (float).
        """
        try:
            df = input_df.copy()
            df.columns = df.columns.str.strip()
            df = self._clean_total_charges(df)

            drop_cols = [c for c in self.schema.get("drop_columns", []) if c in df.columns]
            df = df.drop(columns=drop_cols, errors="ignore")

            transformed = self.preprocessor.transform(df)
            predictions = self.model.predict(transformed)
            probabilities = self.model.predict_proba(transformed)[:, 1]

            input_df["churn_prediction"] = predictions.astype(int)
            input_df["churn_probability"] = probabilities.round(4)

            return input_df

        except Exception as e:
            raise CustomException(e, sys)

    def predict_single(self, record: dict) -> dict:
        """Convenience wrapper for the API - one customer in, one result out."""
        try:
            df = pd.DataFrame([record])
            result_df = self.predict(df)
            row = result_df.iloc[0]
            return {
                "churn_prediction": bool(row["churn_prediction"]),
                "churn_probability": float(row["churn_probability"]),
            }
        except Exception as e:
            raise CustomException(e, sys)