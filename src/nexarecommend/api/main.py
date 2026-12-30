"""FastAPI application for the NexaRecommend recommender service."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Path as PathParam, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from nexarecommend.api.dependencies import get_service, require_models
from nexarecommend.api.exceptions import APIError, BadRequestError
from nexarecommend.api.schemas import (
    HealthResponse,
    HybridRecommendation,
    PopularRecommendation,
    RatingPrediction,
    SimilarRecommendation,
)
from nexarecommend.api.services import RecommendationService, load_recommendation_service

logger = logging.getLogger(__name__)
ServiceLoader = Callable[[], RecommendationService]


def create_app(service_loader: ServiceLoader | None = None) -> FastAPI:
    """Build the API; injectable loader keeps tests independent of the full dataset."""
    loader = service_loader or load_recommendation_service

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.recommendation_service = RecommendationService(startup_message="Models are loading")
        try:
            app.state.recommendation_service = loader()
            logger.info("NexaRecommend models loaded successfully")
        except Exception as error:
            logger.exception("NexaRecommend model initialization failed")
            app.state.recommendation_service = RecommendationService(
                startup_message=f"Model initialization failed ({type(error).__name__}); check server logs"
            )
        yield

    app = FastAPI(
        title="NexaRecommend API",
        description="REST API for popularity, content similarity, personalized hybrid recommendations, and SVD rating predictions.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.exception_handler(APIError)
    async def api_error_handler(_: Request, error: APIError) -> JSONResponse:
        return JSONResponse(status_code=error.status_code, content={"detail": error.detail})

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_: Request, error: RequestValidationError) -> JSONResponse:
        safe_errors = [
            {"location": list(item.get("loc", ())), "message": item.get("msg", "Invalid value")}
            for item in error.errors()
        ]
        return JSONResponse(
            status_code=400,
            content={"detail": "Invalid request parameters", "errors": safe_errors},
        )

    @app.exception_handler(Exception)
    async def unexpected_error_handler(_: Request, error: Exception) -> JSONResponse:
        logger.exception("Unhandled NexaRecommend API request error", exc_info=error)
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    def ready_service(request: Request) -> RecommendationService:
        return require_models(get_service(request))

    @app.get(
        "/health",
        response_model=HealthResponse,
        summary="Check API and model availability",
        description="Returns API health and whether all five recommender instances are fitted and available.",
        responses={200: {"description": "API is running; model readiness is included in the response"}},
    )
    def health(service: Annotated[RecommendationService, Depends(get_service)]) -> HealthResponse:
        loaded = service.models_loaded
        return HealthResponse(
            status="healthy" if loaded else "degraded",
            models_loaded=loaded,
            message=service.startup_message,
        )

    @app.get(
        "/recommendations/popular",
        response_model=list[PopularRecommendation],
        summary="Get globally popular products",
        description="Returns products ranked by the fitted Bayesian popularity recommender.",
        responses={
            200: {"description": "Ranked products", "content": {"application/json": {"example": [{"product_id": "B000123456", "title": "Example product", "score": 4.2, "rank": 1}]}}},
            400: {"description": "Limit must be a positive integer"},
            503: {"description": "Models are unavailable"},
        },
    )
    def popular(
        limit: Annotated[int, Query(gt=0, description="Maximum number of products to return")] = 10,
        service: RecommendationService = Depends(ready_service),
    ) -> list[dict]:
        return service.popular(limit)

    @app.get(
        "/recommendations/similar/{parent_asin}",
        response_model=list[SimilarRecommendation],
        summary="Find similar products",
        description="Returns positive TF-IDF cosine-similarity neighbours for a parent_asin product.",
        responses={
            200: {"description": "Similar products", "content": {"application/json": {"example": [{"product_id": "B000654321", "title": "Related product", "similarity": 0.81, "rank": 1}]}}},
            400: {"description": "Product ID is empty or limit is invalid"},
            404: {"description": "Product ID is unknown"},
            503: {"description": "Models are unavailable"},
        },
    )
    def similar(
        parent_asin: Annotated[str, PathParam(min_length=1, description="Source parent_asin product ID")],
        limit: Annotated[int, Query(gt=0, description="Maximum number of products to return")] = 10,
        service: RecommendationService = Depends(ready_service),
    ) -> list[dict]:
        if not parent_asin.strip():
            raise BadRequestError("parent_asin must not be empty")
        return service.similar(parent_asin.strip(), limit)

    @app.get(
        "/recommendations/users/{user_id}",
        response_model=list[HybridRecommendation],
        summary="Get personalized hybrid recommendations",
        description="Combines fitted popularity, content, collaborative, and SVD candidates. Products already rated by the user are excluded.",
        responses={
            200: {"description": "Personalized recommendations", "content": {"application/json": {"example": [{"product_id": "B000654321", "title": "Related product", "hybrid_score": 0.76, "rank": 1, "contributing_models": ["collaborative", "content_based"]}]}}},
            400: {"description": "User ID is empty or limit is invalid"},
            404: {"description": "User is unknown or has no usable history"},
            503: {"description": "Models are unavailable"},
        },
    )
    def personalized(
        user_id: Annotated[str, PathParam(min_length=1, description="Known user ID")],
        limit: Annotated[int, Query(gt=0, description="Maximum number of products to return")] = 10,
        service: RecommendationService = Depends(ready_service),
    ) -> list[dict]:
        if not user_id.strip():
            raise BadRequestError("user_id must not be empty")
        return service.personalized(user_id.strip(), limit)

    @app.get(
        "/ratings/predict",
        response_model=RatingPrediction,
        summary="Predict a user-product rating",
        description="Returns an SVD prediction only when both user and parent_asin have fitted interaction support.",
        responses={
            200: {"description": "Predicted rating", "content": {"application/json": {"example": {"user_id": "user-123", "product_id": "B000654321", "predicted_rating": 4.15}}}},
            400: {"description": "An ID is empty"},
            404: {"description": "User-product pair is unsupported"},
            503: {"description": "Models are unavailable"},
        },
    )
    def predict_rating(
        user_id: Annotated[str, Query(min_length=1, description="Known user ID")],
        parent_asin: Annotated[str, Query(min_length=1, description="Parent ASIN product ID")],
        service: RecommendationService = Depends(ready_service),
    ) -> dict:
        if not user_id.strip() or not parent_asin.strip():
            raise BadRequestError("user_id and parent_asin must not be empty")
        return service.predict(user_id.strip(), parent_asin.strip())

    return app


app = create_app()
