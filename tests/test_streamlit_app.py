import os
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class StreamlitDashboardTests(unittest.TestCase):
    def test_homepage_renders_navigation_when_backend_is_unavailable(self):
        with patch.dict(os.environ, {"NEXARECOMM_API_URL": "http://127.0.0.1:1"}):
            script = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
            app = AppTest.from_file(str(script), default_timeout=15).run()

        self.assertEqual([title.value for title in app.title], ["NexaRecommend"])
        self.assertEqual(
            [link.label for link in app.get("page_link")],
            ["Popular products", "Similar products", "For you", "Rating prediction"],
        )
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("API is unavailable" in error.value for error in app.error))


if __name__ == "__main__":
    unittest.main()
