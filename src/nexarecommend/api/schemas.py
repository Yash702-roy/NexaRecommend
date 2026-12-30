"""Validated request and response schemas for NexaRecommend's REST API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    status: str = Field(description="API health status")
    models_loaded: bool = Field(description="True when all recommendation models are ready")
    message: str | None = Field(default=None, description="Safe diagnostic summary when models are unavailable")


class PopularRecommendation(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    product_id: str = Field(description="Amazon parent product identifier")
    title: str | None
    score: float = Field(description="Bayesian popularity score")
    rank: int = Field(ge=1)


class SimilarRecommendation(BaseModel):
    product_id: str
    title: str | None
    similarity: float = Field(ge=0.0)
    rank: int = Field(ge=1)


class HybridRecommendation(BaseModel):
    product_id: str
    title: str | None
    hybrid_score: float
    rank: int = Field(ge=1)
    contributing_models: list[str]


class RatingPrediction(BaseModel):
    user_id: str
    product_id: str
    predicted_rating: float = Field(ge=1.0, le=5.0)
