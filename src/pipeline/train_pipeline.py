import sys
import json

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.components.model_evaluation import ModelEvaluation
from src.pipeline.promote_model import promote_model
from src.exception import CustomException
from src.logger import logging


class TrainPipeline:
    def __init__(self):
        pass

    def run_pipeline(self):
        try:
            logging.info("================ End-to-End Training Started ================")

            # Step 1: Data Ingestion
            data_ingestion = DataIngestion()
            ingestion_artifact = data_ingestion.initiate_data_ingestion()

            # Step 2: Data Transformation
            data_transformation = DataTransformation()
            transformation_artifact = data_transformation.initiate_data_transformation(ingestion_artifact)

            # Step 3: Model Training
            model_trainer = ModelTrainer()
            trainer_artifact = model_trainer.initiate_model_trainer(transformation_artifact)

            # Step 4: Model Evaluation - decides if this run's model is actually
            # allowed to replace whatever is currently in production
            model_evaluation = ModelEvaluation()
            evaluation_artifact = model_evaluation.initiate_model_evaluation(
                transformation_artifact, trainer_artifact
            )

            # Step 5: Promotion - copies model + preprocessor into
            # artifacts/production/ only if evaluation accepted it.
            # This is what the API actually loads at runtime.
            promote_model(evaluation_artifact, transformation_artifact.preprocessor_obj_file_path)

            with open(trainer_artifact.metrics_file_path) as f:
                final_report = json.load(f)

            logging.info(f"Training completed. Report: {final_report}")

            print("\n[SUCCESS] Pipeline Executed Successfully!")
            print(f"Best Model      : {final_report['best_model_name']}")
            print(f"Accuracy        : {final_report['metrics']['accuracy']:.4f}")
            print(f"F1-Score        : {final_report['metrics']['f1_score']:.4f}")
            print(f"Precision       : {final_report['metrics']['precision']:.4f}")
            print(f"Recall          : {final_report['metrics']['recall']:.4f}")
            print(f"ROC-AUC         : {final_report['metrics']['roc_auc']:.4f}")
            print(f"Model accepted  : {evaluation_artifact.is_model_accepted}")

            logging.info("================ End-to-End Training Finished ================")

            return final_report, evaluation_artifact

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    pipeline = TrainPipeline()
    pipeline.run_pipeline()