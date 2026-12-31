"""
FastAPI application for Movie Rating Prediction.
"""

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
import json
import logging

from app.config import (
    API_TITLE,
    API_DESCRIPTION,
    API_VERSION,
    MODEL_VERSION,
    MODEL_METADATA_PATH,
)
from app.model import MovieRatingModel
from app.schemas import (
    PredictionRequest,
    PredictionResponse,
    HealthResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    ErrorResponse,
    ModelInfoResponse,
    ModelMetricsResponse,
    RootResponse,
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =============================================================================
# Initialize FastAPI app
# =============================================================================
app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================================================================
# Load model at startup
# =============================================================================
model: MovieRatingModel = None
model_metadata: dict = None


@app.on_event("startup")
async def startup_event():
    """Load model when application starts."""
    global model, model_metadata
    try:
        model = MovieRatingModel()
        logger.info("Model loaded successfully at startup")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        # Model will be None, health check will report unhealthy

    try:
        with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as metadata_file:
            model_metadata = json.load(metadata_file)
        logger.info("Model metadata loaded successfully at startup")
    except Exception as e:
        model_metadata = None
        logger.error(f"Failed to load model metadata: {e}")


# =============================================================================
# Health Check Endpoint (PROVIDED - DO NOT MODIFY)
# =============================================================================
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint.
    
    Returns the health status of the API and whether the model is loaded.
    """
    return HealthResponse(
        status="healthy" if model and model.is_loaded() else "unhealthy",
        model_loaded=model is not None and model.is_loaded()
    )


# =============================================================================
# Prediction endpoints
# =============================================================================
# Error responses shown in Swagger; 422 is added by FastAPI
PREDICTION_ERRORS = {
    500: {"model": ErrorResponse, "description": "Prediction failed"},
    503: {"model": ErrorResponse, "description": "Model not loaded"},
}


async def _predict_pairs(pairs: list) -> list:
    """Predict ratings for (user_id, movie_id) pairs, turning failures into HTTP errors."""
    if model is None or not model.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        ratings = await run_in_threadpool(model.predict_batch, pairs)
        return [
            PredictionResponse(
                user_id=user_id,
                movie_id=movie_id,
                predicted_rating=rating,
                model_version=MODEL_VERSION,
            )
            for (user_id, movie_id), rating in zip(pairs, ratings)
        ]
    except Exception:
        # Details go to the log only, so internals are not exposed to clients
        logger.exception("Prediction error")
        raise HTTPException(status_code=500, detail="Prediction failed")


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses=PREDICTION_ERRORS,
    tags=["Prediction"],
)
async def predict(request: PredictionRequest):
    """
    Predict the rating a user would give to a movie.

    - **user_id**: user ID, for example "196"
    - **movie_id**: movie ID, for example "242"

    An unknown user or movie is not an error: the model falls back to average ratings.
    """
    return (await _predict_pairs([(request.user_id, request.movie_id)]))[0]


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    responses=PREDICTION_ERRORS,
    tags=["Prediction"],
)
async def predict_batch(request: BatchPredictionRequest):
    """
    Predict ratings for multiple user-movie pairs in one request.

    Results come back in the same order as the request. An empty list returns no predictions.
    """
    results = await _predict_pairs(
        [(item.user_id, item.movie_id) for item in request.predictions]
    )
    return BatchPredictionResponse(predictions=results, total_count=len(results))


# =============================================================================
# Root endpoint
# =============================================================================
@app.get("/", response_model=RootResponse, tags=["Info"])
async def root():
    """Root endpoint with API information."""
    return RootResponse(
        name=API_TITLE,
        version=API_VERSION,
        description=API_DESCRIPTION,
        docs="/docs",
        health="/health",
    )


# =============================================================================
# Model info endpoint
# =============================================================================
@app.get("/model/info", response_model=ModelInfoResponse, tags=["Info"])
async def model_info():
    """Get information about the loaded model."""
    metadata = model_metadata or {}
    metrics = metadata.get("metrics", {})
    return ModelInfoResponse(
        model_version=MODEL_VERSION,
        model_type="SVD (Collaborative Filtering)",
        dataset=metadata.get("dataset", "MovieLens 100K"),
        metrics=ModelMetricsResponse(
            rmse=metrics.get("rmse"),
            mae=metrics.get("mae"),
        ),
        metadata_loaded=model_metadata is not None,
        is_loaded=model is not None and model.is_loaded(),
    )


# =============================================================================
# Run with uvicorn (for development)
# =============================================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
