import unittest

import pandas as pd
from fastapi.testclient import TestClient

from nexarecommend.api.main import create_app
from nexarecommend.api.services import RecommendationService


class FakeModel:
    is_fitted = True


class FakePopularity(FakeModel):
    def recommend(self, n=10):
        return pd.DataFrame(
            [(1, "p1", None, 4, 4.2, 4.05)],
            columns=["rank", "parent_asin", "title", "interaction_count", "average_rating", "popularity_score"],
        ).head(n)


class FakeContent(FakeModel):
    def recommend_similar(self, parent_asin, n=10):
        if parent_asin != "p1":
            raise KeyError(parent_asin)
        return pd.DataFrame([(1, "p2", "Product 2", 0.75)], columns=["rank", "parent_asin", "title", "similarity"]).head(n)


class FakeSVD(FakeModel):
    def predict_rating(self, user_id, parent_asin):
        if user_id != "u1" or parent_asin != "p2":
            raise KeyError((user_id, parent_asin))
        return 4.25


class FakeHybrid(FakeModel):
    def __init__(self):
        self.last_request = None

    def recommend(self, user_id, n=10, exclude_rated=True):
        self.last_request = (user_id, n, exclude_rated)
        return pd.DataFrame(
            [(1, "p2", None, 0.8, ["collaborative", "svd"])],
            columns=["rank", "parent_asin", "title", "hybrid_score", "contributing_models"],
        ).head(n)


def make_service():
    hybrid = FakeHybrid()
    return RecommendationService(
        popularity=FakePopularity(), content=FakeContent(), collaborative=FakeModel(),
        svd=FakeSVD(), hybrid=hybrid, known_user_ids={"u1"},
    )


class RecommendationAPITests(unittest.TestCase):
    def test_startup_stage_timing_is_recorded_and_logged(self):
        service = RecommendationService()
        with self.assertLogs("nexarecommend.api.services", level="INFO") as captured:
            result = service._run_startup_stage("synthetic startup stage", lambda: "ready")
        self.assertEqual(result, "ready")
        self.assertGreaterEqual(service.startup_timings_["synthetic startup stage"], 0.0)
        self.assertTrue(any("Startup stage started" in line for line in captured.output))
        self.assertTrue(any("Startup stage completed" in line for line in captured.output))

    def setUp(self):
        self.service = make_service()
        self.client = TestClient(create_app(lambda: self.service))
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)

    def test_health_and_model_readiness(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "healthy")
        self.assertTrue(response.json()["models_loaded"])

    def test_popular_recommendations_keep_missing_title_null(self):
        response = self.client.get("/recommendations/popular?limit=1")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()[0]["product_id"], "p1")
        self.assertIsNone(response.json()[0]["title"])

    def test_similar_recommendations_and_unknown_product(self):
        response = self.client.get("/recommendations/similar/p1")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()[0]["similarity"], 0.75)
        self.assertEqual(self.client.get("/recommendations/similar/missing").status_code, 404)

    def test_personalized_recommendations_exclude_rated_products(self):
        response = self.client.get("/recommendations/users/u1?limit=3")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()[0]["product_id"], "p2")
        self.assertEqual(self.service.hybrid.last_request, ("u1", 3, True))
        self.assertEqual(self.client.get("/recommendations/users/missing").status_code, 404)

    def test_rating_prediction_and_unsupported_pair(self):
        response = self.client.get("/ratings/predict?user_id=u1&parent_asin=p2")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["predicted_rating"], 4.25)
        self.assertEqual(self.client.get("/ratings/predict?user_id=u1&parent_asin=missing").status_code, 404)

    def test_invalid_limits_and_empty_identifiers_are_bad_requests(self):
        self.assertEqual(self.client.get("/recommendations/popular?limit=0").status_code, 400)
        self.assertEqual(self.client.get("/recommendations/similar/%20").status_code, 400)
        self.assertEqual(self.client.get("/ratings/predict?user_id=%20&parent_asin=p2").status_code, 400)

    def test_unavailable_models_return_degraded_health_and_503(self):
        with self.assertLogs("nexarecommend.api.main", level="ERROR"):
            with TestClient(create_app(lambda: (_ for _ in ()).throw(FileNotFoundError("missing data")))) as client:
                health = client.get("/health")
                self.assertEqual(health.status_code, 200)
                self.assertEqual(health.json()["status"], "degraded")
                self.assertEqual(client.get("/recommendations/popular").status_code, 503)

    def test_openapi_and_documentation_pages_are_available(self):
        spec = self.client.get("/openapi.json")
        self.assertEqual(spec.status_code, 200)
        self.assertIn("/recommendations/users/{user_id}", spec.json()["paths"])
        popular_response = spec.json()["paths"]["/recommendations/popular"]["get"]["responses"]["200"]["content"]["application/json"]
        self.assertIn("example", popular_response)
        self.assertIn("items", popular_response["schema"])
        self.assertEqual(self.client.get("/docs").status_code, 200)
        self.assertEqual(self.client.get("/redoc").status_code, 200)


if __name__ == "__main__":
    unittest.main()
