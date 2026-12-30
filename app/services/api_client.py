"""Typed HTTP client for the NexaRecommend FastAPI backend."""

from __future__ import annotations

import math
import os
from typing import Any
from urllib.parse import quote

import httpx


DEFAULT_API_URL = "http://127.0.0.1:8000"


class APIClientError(Exception):
    """Base class for errors safe to show in the frontend."""


class BackendUnavailableError(APIClientError):
    """The API could not be reached before a connection or read timeout."""


class APIHTTPError(APIClientError):
    """The API returned a non-success HTTP status."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class MalformedAPIResponseError(APIClientError):
    """The backend returned JSON that does not match the documented schema."""


class InvalidIdentifierError(ValueError):
    """A required user or product identifier is blank."""


class NexaRecommendAPIClient:
    """Small reusable client that validates the backend's documented JSON shapes."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float = 5.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        if timeout <= 0 or not math.isfinite(timeout):
            raise ValueError("timeout must be a positive finite number")
        configured_url = base_url or os.getenv("NEXARECOMM_API_URL", DEFAULT_API_URL)
        self.base_url = configured_url.rstrip("/")
        if not self.base_url:
            raise ValueError("API base URL must not be empty")
        self.timeout = timeout
        self._http = http_client or httpx.Client(base_url=self.base_url, timeout=timeout)

    def close(self) -> None:
        self._http.close()

    def health(self) -> dict[str, Any]:
        data = self._get("/health")
        if not isinstance(data, dict):
            raise MalformedAPIResponseError("Health response must be a JSON object")
        if not isinstance(data.get("status"), str) or not isinstance(data.get("models_loaded"), bool):
            raise MalformedAPIResponseError("Health response is missing status or models_loaded")
        if data.get("message") is not None and not isinstance(data["message"], str):
            raise MalformedAPIResponseError("Health response message must be text or null")
        return data

    def popular_products(self, limit: int = 10) -> list[dict[str, Any]]:
        data = self._get("/recommendations/popular", params={"limit": self._validate_limit(limit)})
        return self._recommendation_list(data, {"product_id", "title", "score", "rank"}, "popular")

    def similar_products(self, parent_asin: str, limit: int = 10) -> list[dict[str, Any]]:
        parent_asin = self._validate_identifier(parent_asin, "parent_asin")
        data = self._get(
            f"/recommendations/similar/{quote(parent_asin, safe='')}",
            params={"limit": self._validate_limit(limit)},
        )
        return self._recommendation_list(data, {"product_id", "title", "similarity", "rank"}, "similar")

    def personalized_recommendations(self, user_id: str, limit: int = 10) -> list[dict[str, Any]]:
        user_id = self._validate_identifier(user_id, "user_id")
        data = self._get(
            f"/recommendations/users/{quote(user_id, safe='')}",
            params={"limit": self._validate_limit(limit)},
        )
        rows = self._recommendation_list(
            data,
            {"product_id", "title", "hybrid_score", "rank", "contributing_models"},
            "personalized",
        )
        for row in rows:
            if not isinstance(row["contributing_models"], list) or not all(
                isinstance(model, str) for model in row["contributing_models"]
            ):
                raise MalformedAPIResponseError("Personalized recommendation contributing_models must be a string list")
        return rows

    def predict_rating(self, user_id: str, parent_asin: str) -> dict[str, Any]:
        user_id = self._validate_identifier(user_id, "user_id")
        parent_asin = self._validate_identifier(parent_asin, "parent_asin")
        data = self._get("/ratings/predict", params={"user_id": user_id, "parent_asin": parent_asin})
        if not isinstance(data, dict):
            raise MalformedAPIResponseError("Rating prediction response must be a JSON object")
        rating = data.get("predicted_rating")
        if (
            data.get("user_id") != user_id
            or data.get("product_id") != parent_asin
            or isinstance(rating, bool)
            or not isinstance(rating, (int, float))
            or not math.isfinite(float(rating))
            or not 1 <= float(rating) <= 5
        ):
            raise MalformedAPIResponseError("Rating prediction response does not match the documented schema")
        return data

    def _get(self, path: str, *, params: dict[str, Any] | None = None) -> Any:
        try:
            response = self._http.get(path, params=params, timeout=self.timeout)
        except httpx.RequestError as error:
            raise BackendUnavailableError(
                f"Cannot reach the NexaRecommend API at {self.base_url}. Check that FastAPI is running."
            ) from error
        if response.status_code >= 400:
            detail = "The recommendation backend returned an error."
            try:
                body = response.json()
                if isinstance(body, dict) and isinstance(body.get("detail"), str):
                    detail = body["detail"]
            except ValueError:
                pass
            raise APIHTTPError(response.status_code, detail)
        try:
            return response.json()
        except ValueError as error:
            raise MalformedAPIResponseError("The recommendation backend returned invalid JSON") from error

    @classmethod
    def _recommendation_list(
        cls, data: Any, required: set[str], label: str
    ) -> list[dict[str, Any]]:
        if not isinstance(data, list):
            raise MalformedAPIResponseError(f"{label.capitalize()} recommendations must be a JSON list")
        for row in data:
            if not isinstance(row, dict) or not required.issubset(row):
                raise MalformedAPIResponseError(f"A {label} recommendation is missing required fields")
            if not isinstance(row["product_id"], str) or not row["product_id"]:
                raise MalformedAPIResponseError("Recommendation product_id must be a non-empty string")
            if row["title"] is not None and not isinstance(row["title"], str):
                raise MalformedAPIResponseError("Recommendation title must be text or null")
            if isinstance(row["rank"], bool) or not isinstance(row["rank"], int) or row["rank"] < 1:
                raise MalformedAPIResponseError("Recommendation rank must be a positive integer")
            for field in required - {"product_id", "title", "rank", "contributing_models"}:
                value = row[field]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                    raise MalformedAPIResponseError(f"Recommendation {field} must be a finite number")
            if "similarity" in row and row["similarity"] < 0:
                raise MalformedAPIResponseError("Recommendation similarity must not be negative")
        return data

    @staticmethod
    def _validate_identifier(value: str, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise InvalidIdentifierError(f"Enter a non-empty {name}.")
        return value.strip()

    @staticmethod
    def _validate_limit(limit: int) -> int:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        return limit
