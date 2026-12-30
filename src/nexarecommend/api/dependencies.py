"""FastAPI dependency accessors."""

from fastapi import Request

from nexarecommend.api.exceptions import ModelsUnavailableError
from nexarecommend.api.services import RecommendationService


def get_service(request: Request) -> RecommendationService:
    return request.app.state.recommendation_service


def require_models(service: RecommendationService) -> RecommendationService:
    if not service.models_loaded:
        raise ModelsUnavailableError(service.startup_message or "Recommendation models are not ready")
    return service
