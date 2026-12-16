import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import numpy as np

from app import app
from open_index import SCHEMA, sample_times
from open_search import db_open, paired, rank, verify_visual


def embedding(i):
    x = np.zeros(512, dtype="<f4")
    x[i] = 1
    return x


class OpenSearchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.index = Path(self.temp.name) / "test.sqlite3"
        with sqlite3.connect(self.index) as c:
            c.executescript(SCHEMA)
            c.executemany(
                "INSERT INTO videos VALUES(?,?,?,?,?,?,?)",
                [(1, "a.mov", 120000, 3840, 2160, 0, 100), (2, "b.webm", 5000, 960, 540, 1, 100)],
            )
            c.executemany(
                "INSERT INTO samples VALUES(?,?,?)",
                [
                    (1, 50000, embedding(1).tobytes()),
                    (1, 61000, embedding(2).tobytes()),
                    (2, 2300, embedding(2).tobytes()),
                    (2, 4200, embedding(1).tobytes()),
                ],
            )
            c.execute("INSERT INTO speech VALUES(2,200,1100,'the blue umbrella is here')")
            c.executemany(
                "INSERT INTO metadata VALUES(?,?)", [("speech", "true"), ("sampling", "mock")]
            )

    def tearDown(self):
        self.temp.cleanup()

    def test_sampling_spans_full_duration(self):
        times = sample_times(187000, 12, 2000)
        self.assertEqual(len(times), 12)
        self.assertGreater(times[-1], 175000)
        self.assertGreater(times[-1], 45000)
        self.assertEqual(sample_times(100, 8, 2000), [50])

    def test_rank_and_same_video_order_in_read_only_sqlite(self):
        with db_open(self.index) as c:
            first, second = rank(
                c,
                ["one", "two"],
                encoder=lambda mode, texts: np.stack([embedding(1), embedding(2)]),
            )
            result = paired(c, first, second, 15000)
            self.assertEqual(
                [(r["v"], r["first_ms"], r["second_ms"]) for r in result], [(1, 50000, 61000)]
            )
            self.assertEqual(paired(c, first, second, 4000), [])
            with self.assertRaises(sqlite3.OperationalError):
                c.execute("DELETE FROM videos")

    def test_speech_phrase_returns_timed_local_transcript(self):
        with patch("open_search.database", return_value=self.index):
            result = app.test_client().post(
                "/api/open/search", json={"mode": "speech", "query": "blue umbrella"}
            )
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json["results"][0]["at_ms"], 200)

    def test_vision_validator_only_allows_sampled_evidence(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(
            {
                "message": {
                    "content": json.dumps(
                        {"verdict": "visible", "frames": [9], "explanation": "There is the object."}
                    )
                }
            }
        ).encode()
        with patch("open_search.jpeg_frame", return_value=b"\xff\xd8demo"), patch(
            "open_search.urllib.request.urlopen", return_value=response
        ):
            with self.assertRaises(ValueError):
                verify_visual(Path("mock.mov"), 800, 1500, "umbrella", "local-model")

    def test_open_tab_exists(self):
        self.assertEqual(app.test_client().get("/open").status_code, 200)


if __name__ == "__main__":
    unittest.main()
