import io
import json
import sys
import threading
import time
import unittest
import urllib.request
import zipfile
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "web"))

import server as web_server  # noqa: E402
from geoplanner.geometry import validate_geometry  # noqa: E402


class WebServerIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), web_server.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _get_json(self, path: str) -> dict:
        with urllib.request.urlopen(self.base + path, timeout=10) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode("utf-8"))

    def _post_json(self, path: str, payload: dict) -> tuple[int, dict]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base + path,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_healthz_and_maps(self):
        health = self._get_json("/healthz")
        self.assertEqual(health["status"], "ok")
        maps = self._get_json("/api/maps")
        ids = [m["id"] for m in maps["maps"]]
        self.assertIn(web_server.DEFAULT_MAP_ID, ids)
        self.assertIn(web_server.SHOWCASE_RANDOM_MAP_ID, ids)

    def test_ssrf_guard_blocks_private_and_http_urls(self):
        for bad_url in (
            "http://127.0.0.1:8080",
            "https://127.0.0.1/v1",
            "https://localhost/v1",
            "https://169.254.169.254/latest/meta-data",
            "https://10.0.0.1/v1",
            "http://api.openai.com/v1",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {bad_url}"):
                web_server.validate_external_api_base(bad_url)

    def test_async_review_generate_vector_payload_and_zip_download(self):
        review_status, review = self._post_json(
            "/api/review",
            {
                "map_id": web_server.DEFAULT_MAP_ID,
                "round": 1,
                "layout": {
                    "center": [0.73, 0.50],
                    "width_m": 380,
                    "depth_m": 320,
                    "near": "main_town",
                    "max_slope": 0.36,
                },
                "player_text": "Build a compact frontier town with a market and green buffer.",
                "language": "en",
            },
        )
        self.assertEqual(review_status, 200)
        self.assertTrue(review["passed"])

        job_status, job_init = self._post_json(
            "/api/jobs/generate",
            {
                "map_id": web_server.DEFAULT_MAP_ID,
                "layout": review["local_review"]["layout"],
                "player_text": "Build a compact frontier town with a market and green buffer.",
                "language": "en",
                "review_history": [review],
            },
        )
        self.assertEqual(job_status, 202)
        job_id = job_init["job_id"]

        final_job = None
        deadline = time.time() + 30
        while time.time() < deadline:
            final_job = self._get_json(f"/api/jobs/{job_id}")
            if final_job["status"] in ("completed", "failed"):
                break
            time.sleep(0.2)

        self.assertIsNotNone(final_job)
        self.assertEqual(final_job["status"], "completed", final_job.get("error"))
        res = final_job["result"]
        self.assertEqual(res["status"], "accepted")
        self.assertGreaterEqual(res["summary"]["roads"], 5)
        self.assertGreaterEqual(res["summary"]["lots"], 8)
        self.assertGreaterEqual(res["summary"]["visual_buildings"], 8)
        self.assertIsNotNone(res["geometry"])
        self.assertTrue(res["geometry"]["buildings"])
        self.assertTrue(res["geometry"]["roads"])

        with urllib.request.urlopen(self.base + res["download_url"], timeout=15) as zresp:
            self.assertEqual(zresp.status, 200)
            zbytes = zresp.read()
        with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
            names = zf.namelist()
            self.assertTrue(any(n.endswith("data/CITYENGINE_V3_IMPORT.md") for n in names), names)
            self.assertTrue(any(n.endswith("data/geoplanner_buildings.cga") for n in names), names)
            self.assertTrue(any(n.endswith("city_program.json") for n in names), names)

    def test_terrain_only_map_with_mine_keyword_does_not_crash(self):
        review_status, review = self._post_json(
            "/api/review",
            {
                "map_id": web_server.TERRAIN_ONLY_MAP_ID,
                "round": 1,
                "layout": {
                    "center": [0.73, 0.50],
                    "width_m": 340,
                    "depth_m": 280,
                    "near": "none",
                    "max_slope": 0.36,
                },
                "player_text": "Build a small mining settlement near flat land.",
                "language": "en",
            },
        )
        self.assertEqual(review_status, 200)
        self.assertTrue(review["passed"])
        gen_status, gen = self._post_json(
            "/api/generate",
            {
                "map_id": web_server.TERRAIN_ONLY_MAP_ID,
                "layout": review["local_review"]["layout"],
                "player_text": "Build a small mining settlement near flat land.",
                "language": "en",
                "review_history": [review],
            },
        )
        self.assertEqual(gen_status, 200)
        self.assertIn(gen["status"], ("accepted", "failed_review"))
        self.assertIsNotNone(gen["validation"])


if __name__ == "__main__":
    unittest.main()
