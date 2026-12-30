import os
import unittest
from unittest.mock import patch

import httpx

from app.services.api_client import (
    APIHTTPError,
    BackendUnavailableError,
    InvalidIdentifierError,
    MalformedAPIResponseError,
    NexaRecommendAPIClient,
)


class StreamlitAPIClientTests(unittest.TestCase):
    def make_client(self, handler, *, base_url="http://api.test"):
        transport = httpx.MockTransport(handler)
        http_client = httpx.Client(transport=transport, base_url=base_url)
        return NexaRecommendAPIClient(base_url, timeout=0.25, http_client=http_client)

    def test_all_successful_api_calls_use_documented_routes_and_fields(self):
        calls = []

        def handler(request):
            calls.append(request)
            if request.url.path == "/health":
                body = {"status": "healthy", "models_loaded": True, "message": None}
            elif request.url.path == "/recommendations/popular":
                body = [{"product_id": "p1", "title": None, "score": 4.1, "rank": 1}]
            elif request.url.path == "/recommendations/similar/p1":
                body = [{"product_id": "p2", "title": "Product", "similarity": 0.8, "rank": 1}]
            elif request.url.path == "/recommendations/users/u1":
                body = [{
                    "product_id": "p2", "title": "Product", "hybrid_score": 0.7,
                    "rank": 1, "contributing_models": ["collaborative", "svd"],
                }]
            else:
                body = {"user_id": "u1", "product_id": "p2", "predicted_rating": 4.2}
            return httpx.Response(200, json=body)

        client = self.make_client(handler)
        self.assertTrue(client.health()["models_loaded"])
        self.assertEqual(client.popular_products()[0]["product_id"], "p1")
        self.assertEqual(client.similar_products("p1")[0]["similarity"], 0.8)
        self.assertEqual(client.personalized_recommendations("u1")[0]["contributing_models"], ["collaborative", "svd"])
        self.assertEqual(client.predict_rating("u1", "p2")["predicted_rating"], 4.2)
        self.assertEqual([request.url.path for request in calls], [
            "/health", "/recommendations/popular", "/recommendations/similar/p1",
            "/recommendations/users/u1", "/ratings/predict",
        ])
        self.assertEqual(calls[-1].url.params["parent_asin"], "p2")
        client.close()

    def test_environment_url_is_used_by_default(self):
        with patch.dict(os.environ, {"NEXARECOMM_API_URL": "http://configured.test/"}):
            client = NexaRecommendAPIClient()
        self.assertEqual(client.base_url, "http://configured.test")
        client.close()

    def test_unavailable_backend_is_reported_clearly(self):
        def handler(request):
            raise httpx.ConnectError("connection refused", request=request)

        client = self.make_client(handler, base_url="http://127.0.0.1:8000")
        with self.assertRaisesRegex(BackendUnavailableError, "Check that FastAPI is running"):
            client.health()
        client.close()

    def test_backend_timeout_is_reported_as_unavailable(self):
        def handler(request):
            raise httpx.ReadTimeout("response timed out", request=request)

        client = self.make_client(handler)
        with self.assertRaises(BackendUnavailableError):
            client.health()
        client.close()

    def test_blank_ids_and_invalid_limits_are_rejected_before_http(self):
        calls = []
        client = self.make_client(lambda request: calls.append(request) or httpx.Response(200, json=[]))
        with self.assertRaises(InvalidIdentifierError):
            client.similar_products("   ")
        with self.assertRaises(InvalidIdentifierError):
            client.personalized_recommendations("")
        with self.assertRaises(InvalidIdentifierError):
            client.predict_rating("u1", " ")
        with self.assertRaises(ValueError):
            client.popular_products(0)
        self.assertEqual(calls, [])
        client.close()

    def test_http_404_and_503_keep_status_and_backend_detail(self):
        for status, detail in ((404, "Product not found"), (503, "Recommendation models are not available")):
            with self.subTest(status=status):
                client = self.make_client(lambda request: httpx.Response(status, json={"detail": detail}))
                with self.assertRaises(APIHTTPError) as raised:
                    client.similar_products("p1")
                self.assertEqual(raised.exception.status_code, status)
                self.assertEqual(raised.exception.detail, detail)
                client.close()

    def test_malformed_json_and_recommendation_shapes_are_rejected(self):
        client = self.make_client(lambda request: httpx.Response(200, content=b"not-json"))
        with self.assertRaises(MalformedAPIResponseError):
            client.health()
        client.close()

        client = self.make_client(lambda request: httpx.Response(200, json={"items": []}))
        with self.assertRaises(MalformedAPIResponseError):
            client.popular_products()
        client.close()

        client = self.make_client(lambda request: httpx.Response(200, json=[{"product_id": "p1", "title": None, "score": "high", "rank": 1}]))
        with self.assertRaises(MalformedAPIResponseError):
            client.popular_products()
        client.close()

    def test_empty_recommendation_lists_are_valid(self):
        client = self.make_client(lambda request: httpx.Response(200, json=[]))
        self.assertEqual(client.popular_products(), [])
        self.assertEqual(client.similar_products("p1"), [])
        self.assertEqual(client.personalized_recommendations("u1"), [])
        client.close()

    def test_malformed_rating_prediction_is_rejected(self):
        client = self.make_client(lambda request: httpx.Response(200, json={
            "user_id": "u1", "product_id": "p1", "predicted_rating": 7,
        }))
        with self.assertRaises(MalformedAPIResponseError):
            client.predict_rating("u1", "p1")
        client.close()


if __name__ == "__main__":
    unittest.main()
