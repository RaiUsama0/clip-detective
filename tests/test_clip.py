import io
import json
import unittest
from unittest.mock import patch

from app import app
from search import ROOT, connect, execute, parse, plan


class ClipTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_parser_temporal_words(self):
        self.assertEqual(
            parse("Find the reaction after the drop"),
            {"first": "drop", "second": "reaction", "gap": 2000},
        )
        self.assertEqual(parse("Show the reaction before the drop")["first"], "reaction")
        self.assertEqual(parse("reaction within 0.1 seconds after the drop")["gap"], 100)
        self.assertEqual(parse("Show the drop")["second"], None)

    def test_held_fixture_ranks_true_matches_first(self):
        expected = {
            r["id"] + ".mp4"
            for r in json.loads((ROOT / "reports" / "fixture_truth.json").read_text())
            if r["match"]
        }
        with connect(ROOT / "demo.sqlite3") as c:
            matches, counts, _ = execute(c, parse("drop then reaction"))
            self.assertEqual({x["name"] for x in matches[:5]}, expected)
            self.assertEqual(len(matches), 6)
            self.assertGreaterEqual(counts["reverse"], 4)
            for event in matches:
                self.assertGreaterEqual(event["second_start"], event["first_end"])
                self.assertLessEqual(event["gap_ms"], 2000)

    def test_impossible_window_abstains(self):
        result = self.client.post(
            "/api/search", json={"query": "reaction within 0.1 seconds after the drop"}
        )
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json["matches"], [])

    def test_media_seeks_with_range_without_serving_unknown_paths(self):
        r = self.client.get("/media/clip-25.mp4", headers={"Range": "bytes=0-63"})
        self.assertEqual(r.status_code, 206)
        self.assertEqual(len(r.data), 64)
        r.close()
        self.assertEqual(self.client.get("/media/demo.sqlite3").status_code, 404)
        self.assertEqual(self.client.get("/media/clip-99.mp4").status_code, 404)

    def test_genai_cannot_reverse_explicit_order(self):
        with patch("search.local_model", return_value="test"), patch(
            "search.llm_plan", return_value={"first": "reaction", "second": "drop", "gap": 2000}
        ):
            p, source = plan("drop then reaction", True)
        self.assertEqual(p["first"], "drop")
        self.assertIn("local rules used", source)

    def test_local_genai_schema_with_valid_plan(self):
        mock = json.dumps(
            {
                "message": {
                    "content": json.dumps({"first": "drop", "second": "reaction", "gap": 2000})
                }
            }
        ).encode()
        with patch("search.local_model", return_value="test"), patch(
            "search.urllib.request.urlopen", return_value=io.BytesIO(mock)
        ) as call:
            _, source = plan("drop then reaction", True)
            self.assertIn("GenAI plan", source)
            wire = call.call_args.args[0]
            self.assertEqual(wire.full_url, "http://127.0.0.1:11434/api/chat")
            self.assertFalse(json.loads(wire.data)["stream"])

    def test_unsupported_search_returns_error_not_guess(self):
        r = self.client.post("/api/search", json={"query": "Show the fireworks"})
        self.assertEqual(r.status_code, 400)


if __name__ == "__main__":
    unittest.main()
