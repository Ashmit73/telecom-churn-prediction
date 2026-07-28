import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from src.exception import CustomException
from src.logger import logging
from src.pipeline.predict_pipeline import PredictPipeline
from api.schemas import CustomerData, PredictionResponse, BatchPredictionRequest, HealthResponse

# loaded once at startup, reused across every request - see PredictPipeline
# docstring for why this matters for latency
pipeline: PredictPipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    try:
        pipeline = PredictPipeline()
        logging.info("API startup: production model loaded")
    except Exception as e:
        # don't crash the whole app if production model is missing -
        # /health will report it, /predict will return a clear 503
        # instead of the app failing to boot
        logging.warning(f"API startup: could not load production model - {e}")
        pipeline = None
    yield


app = FastAPI(
    title="Telecom Churn Prediction API",
    description="Serves the currently-promoted production model from artifacts/production/",
    version="1.0.0",
    lifespan=lifespan,
)


def _risk_level(probability: float) -> str:
    if probability >= 0.7:
        return "high"
    if probability >= 0.4:
        return "medium"
    return "low"


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", model_loaded=pipeline is not None)


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerData):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="No production model loaded - train and promote a model first")

    try:
        result = pipeline.predict_single(customer.model_dump())
        return PredictionResponse(
            churn_prediction=result["churn_prediction"],
            churn_probability=result["churn_probability"],
            risk_level=_risk_level(result["churn_probability"]),
        )
    except CustomException as e:
        logging.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=400, detail="Prediction failed - check input values")


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(request: BatchPredictionRequest):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="No production model loaded - train and promote a model first")

    try:
        results = []
        for customer in request.customers:
            result = pipeline.predict_single(customer.model_dump())
            results.append(
                PredictionResponse(
                    churn_prediction=result["churn_prediction"],
                    churn_probability=result["churn_probability"],
                    risk_level=_risk_level(result["churn_probability"]),
                )
            )
        return results
    except CustomException as e:
        logging.error(f"Batch prediction failed: {e}")
        raise HTTPException(status_code=400, detail="Batch prediction failed - check input values")