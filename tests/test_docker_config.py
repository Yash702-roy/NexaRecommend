import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class DockerConfigurationTests(unittest.TestCase):
    def test_compose_uses_backend_dns_and_read_only_processed_data_mount(self):
        compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("NEXARECOMM_API_URL: http://backend:8000", compose)
        self.assertIn("${NEXARECOMM_DATA_DIR:-./data/processed}", compose)
        self.assertIn("target: /app/data/processed", compose)
        self.assertIn("read_only: true", compose)
        self.assertIn("condition: service_healthy", compose)
        self.assertIn('${NEXARECOMM_BACKEND_PORT:-8000}:8000', compose)
        self.assertIn('${NEXARECOMM_FRONTEND_PORT:-8501}:8501', compose)

    def test_backend_image_copies_source_but_not_datasets(self):
        dockerfile = (ROOT / "Dockerfile.backend").read_text(encoding="utf-8")
        ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        self.assertIn("FROM python:3.12-slim", dockerfile)
        self.assertIn("COPY requirements.txt", dockerfile)
        self.assertIn("COPY src/ ./src/", dockerfile)
        self.assertIn("COPY configs/ ./configs/", dockerfile)
        self.assertNotIn("COPY data", dockerfile)
        self.assertIn("data", ignore)
        self.assertIn(".venv", ignore)
        self.assertIn(".git", ignore)

    def test_frontend_image_uses_minimal_dependencies_and_internal_api_url(self):
        dockerfile = (ROOT / "Dockerfile.frontend").read_text(encoding="utf-8")
        frontend_requirements = (ROOT / "requirements-frontend.txt").read_text(encoding="utf-8")
        self.assertIn("FROM python:3.12-slim", dockerfile)
        self.assertIn("http://backend:8000", dockerfile)
        self.assertIn("COPY requirements-frontend.txt", dockerfile)
        self.assertIn("streamlit", frontend_requirements)
        self.assertIn("httpx", frontend_requirements)
        self.assertNotIn("scikit-learn", frontend_requirements)


if __name__ == "__main__":
    unittest.main()
