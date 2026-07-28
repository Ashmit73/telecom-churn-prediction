import os
import shutil
from datetime import datetime

from src.logger import logging
from src.entity.artifact_entity import ModelEvaluationArtifact

PRODUCTION_DIR = os.path.join("artifacts", "production")


def _safe_copy(src: str, dst: str) -> None:
    # guards against shutil.SameFileError if src and dst ever resolve to
    # the same path (e.g. re-running promotion on an already-promoted
    # model) - just a no-op in that case since the file is already there
    if os.path.abspath(src) == os.path.abspath(dst):
        logging.info(f"{src} already at destination - skipping copy")
        return
    shutil.copy(src, dst)


def promote_model(
    eval_artifact: ModelEvaluationArtifact,
    preprocessor_obj_file_path: str,
) -> None:
    """Copy the newly trained model + preprocessor into artifacts/production/
    only if model_evaluation.py accepted it. Called at the end of
    train_pipeline.run_pipeline().

    model_evaluation.py only decides accept/reject - it never touches
    production files itself. This function is the single place that
    actually writes to artifacts/production/, so there's no chance of
    two components racing to copy the same file.
    """

    if not eval_artifact.is_model_accepted:
        logging.info("Model rejected by evaluation — production artifacts unchanged")
        return

    os.makedirs(PRODUCTION_DIR, exist_ok=True)

    _safe_copy(eval_artifact.best_model_path, os.path.join(PRODUCTION_DIR, "model.pkl"))
    _safe_copy(preprocessor_obj_file_path, os.path.join(PRODUCTION_DIR, "preprocessor.pkl"))

    with open(os.path.join(PRODUCTION_DIR, "version.txt"), "w") as f:
        f.write(datetime.now().strftime("%m_%d_%Y_%H_%M_%S"))

    logging.info(
        f"Model promoted to production (improved_f1_score={eval_artifact.improved_f1_score})"
    )