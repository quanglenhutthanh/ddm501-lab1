"""
Pydantic schemas for request/response validation.
"""

from typing import Annotated, List

from pydantic import BaseModel, ConfigDict, Field

# Surrounding spaces are removed before the length is checked (see _RequestModel),
# so an ID made only of spaces is rejected as empty.
UserId = Annotated[
    str,
    Field(min_length=1, max_length=50, description="User ID", examples=["196"]),
]
MovieId = Annotated[
    str,
    Field(min_length=1, max_length=50, description="Movie ID", examples=["242"]),
]

MAX_BATCH_SIZE = 1000


class _RequestModel(BaseModel):
    """Shared settings for request bodies."""

    model_config = ConfigDict(str_strip_whitespace=True)


class _ResponseModel(BaseModel):
    """Shared settings for responses."""

    # Allow field names that start with "model_", which Pydantic reserves by default
    model_config = ConfigDict(protected_namespaces=())


# =============================================================================
# Single prediction
# =============================================================================
class PredictionRequest(_RequestModel):
    """Request schema for prediction endpoint."""

    user_id: UserId
    movie_id: MovieId


class PredictionResponse(_ResponseModel):
    """Response schema for prediction endpoint."""

    user_id: str = Field(..., description="User ID from the request", examples=["196"])
    movie_id: str = Field(..., description="Movie ID from the request", examples=["242"])
    predicted_rating: float = Field(
        ..., ge=1.0, le=5.0, description="Predicted rating, from 1.0 to 5.0", examples=[3.58]
    )
    model_version: str = Field(
        ..., description="Version of the model that made the prediction", examples=["1.0.0"]
    )


# =============================================================================
# Health check
# =============================================================================
class HealthResponse(_ResponseModel):
    """Response schema for health check endpoint."""

    status: str = Field(..., description='"healthy" or "unhealthy"', examples=["healthy"])
    model_loaded: bool = Field(
        ..., description="Whether the model is ready to make predictions", examples=[True]
    )


# =============================================================================
# Batch prediction
# =============================================================================
class PredictionItem(_RequestModel):
    """Single prediction item for batch requests."""

    user_id: UserId
    movie_id: MovieId


class BatchPredictionRequest(BaseModel):
    """Request schema for batch prediction endpoint."""

    predictions: List[PredictionItem] = Field(
        ...,
        max_length=MAX_BATCH_SIZE,
        description=f"User-movie pairs to predict, at most {MAX_BATCH_SIZE}",
        examples=[[{"user_id": "196", "movie_id": "242"}, {"user_id": "186", "movie_id": "302"}]],
    )


class BatchPredictionResponse(BaseModel):
    """Response schema for batch prediction endpoint."""

    predictions: List[PredictionResponse] = Field(
        ..., description="Predictions, in the same order as the request"
    )
    total_count: int = Field(..., description="Number of predictions returned", examples=[2])


# =============================================================================
# Errors
# =============================================================================
class ErrorResponse(BaseModel):
    """Response schema for 500 and 503 errors."""

    detail: str = Field(..., description="What went wrong", examples=["Model not loaded"])
