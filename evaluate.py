"""Evaluate known fixture labels, which the indexer never reads."""

import csv
import json
from pathlib import Path
from search import ROOT, connect, execute

QUERY = {"first": "drop", "second": "reaction", "gap": 2000}


def evaluate():
    truth = {
        f["id"] + ".mp4": f
        for f in json.loads((ROOT / "reports" / "fixture_truth.json").read_text())
    }
    gold = {k for k, v in truth.items() if v["match"]}
    with connect(ROOT / "demo.sqlite3") as db:
        predicted, counts, _ = execute(db, QUERY, limit=100)
        unordered = {r["name"] for r in db.execute("""
          SELECT c.name FROM clips c
          WHERE EXISTS(SELECT 1 FROM events WHERE clip_id=c.id AND kind='drop')
            AND EXISTS(SELECT 1 FROM events WHERE clip_id=c.id AND kind='reaction')""")}
        detections = {k: {} for k in truth}
        for r in db.execute(
            "SELECT c.name,e.kind,e.start_ms FROM events e JOIN clips c ON c.id=e.clip_id"
        ):
            detections[r["name"]][r["kind"]] = r["start_ms"]
    ranked = [r["name"] for r in predicted]
    pred = set(ranked)

    def score(s):
        return {
            "returned": len(s),
            "correct": len(s & gold),
            "false": len(s - gold),
            "missed": len(gold - s),
            "precision": round(len(s & gold) / max(1, len(s)), 3),
            "recall": round(len(s & gold) / max(1, len(gold)), 3),
        }

    result = {
        "clips": len(truth),
        "ground_truth_pairs": len(gold),
        "any_order": score(unordered),
        "ordered_sql": score(pred),
        "top5_correct": len(set(ranked[:5]) & gold),
        "rejection_counts": counts,
        "false_matches": sorted(pred - gold),
        "misses": sorted(gold - pred),
    }
    with (ROOT / "reports" / "benchmark.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "clip",
                "scenario",
                "true_match",
                "any_order",
                "ordered_match",
                "drop_ms",
                "reaction_ms",
            ]
        )
        for k, v in sorted(truth.items()):
            writer.writerow(
                [
                    k,
                    v["scenario"],
                    v["match"],
                    k in unordered,
                    k in pred,
                    detections[k].get("drop"),
                    detections[k].get("reaction"),
                ]
            )
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    evaluate()
