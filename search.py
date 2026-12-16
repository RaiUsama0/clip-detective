"""Bounded query planning and parameterized timeline joins."""

import json
import os
from pathlib import Path
import re
import sqlite3
import urllib.request

ROOT = Path(__file__).resolve().parent
EVENTS = {"drop", "reaction"}
ENDPOINT = "http://127.0.0.1:11434/api/chat"
DROP = re.compile(r"\b(?:drop(?:ped|s|ping)?|fell|fall(?:s|ing)?|spill(?:ed|s|ing)?)\b", re.I)
REACTION = re.compile(
    r"\b(?:react(?:ed|ion|s|ing)?|laugh(?:ed|s|ter|ing)?|gasp(?:ed|s|ing)?|whoa|surprise)\b", re.I
)
ORDER = re.compile(r"\b(before|after|then|followed by|next)\b", re.I)
GAP = re.compile(r"\b(?:within|under|less than)\s*(\d+(?:\.\d+)?)\s*(?:seconds?|secs?|s)\b", re.I)
SEQUENCE_SQL = """
SELECT c.name,c.title,c.length_ms,
 a.kind first_kind,a.start_ms first_start,a.end_ms first_end,a.model_score first_score,a.source first_source,
 b.kind second_kind,b.start_ms second_start,b.end_ms second_end,b.model_score second_score,b.source second_source,
 b.start_ms-a.end_ms gap_ms
FROM clips c
JOIN events a ON a.clip_id=c.id AND a.kind=:first
JOIN events b ON b.clip_id=c.id AND b.kind=:second
WHERE b.start_ms>=a.end_ms AND b.start_ms-a.end_ms<=:gap
ORDER BY MIN(a.model_score,b.model_score) DESC,gap_ms ASC,c.name ASC
LIMIT :limit
"""
REASONS_SQL = """
SELECT c.name,c.title,
 EXISTS(SELECT 1 FROM events WHERE clip_id=c.id AND kind=:first) AS has_first,
 EXISTS(SELECT 1 FROM events WHERE clip_id=c.id AND kind=:second) AS has_second,
 EXISTS(SELECT 1 FROM events a JOIN events b ON a.clip_id=b.clip_id
   WHERE a.clip_id=c.id AND a.kind=:first AND b.kind=:second AND b.start_ms>=a.end_ms AND b.start_ms-a.end_ms<=:gap) AS valid,
 EXISTS(SELECT 1 FROM events a JOIN events b ON a.clip_id=b.clip_id
   WHERE a.clip_id=c.id AND a.kind=:first AND b.kind=:second AND b.end_ms<=a.start_ms) AS backwards
FROM clips c ORDER BY c.name
"""


def parse(text):
    drop, reaction = DROP.search(text), REACTION.search(text)
    if not drop and not reaction:
        raise ValueError("Try a query about a prop drop or an audible reaction.")
    if not drop or not reaction:
        return {"first": "drop" if drop else "reaction", "second": None, "gap": 2000}
    a, b = sorted(
        [(drop.start(), drop.end(), "drop"), (reaction.start(), reaction.end(), "reaction")]
    )
    between = text[a[1] : b[0]]
    before = re.search(r"\bafter\b", between, re.I)
    first, second = (b[2], a[2]) if before else (a[2], b[2])
    g = GAP.search(text)
    gap = round(float(g[1]) * 1000) if g else 2000
    if not 100 <= gap <= 5000:
        raise ValueError("Use a time window between 0.1 and 5 seconds for this demo.")
    return {"first": first, "second": second, "gap": gap}


def local_model():
    return os.environ.get("CLIPDETECTIVE_OLLAMA_MODEL", "").strip() or None


def llm_plan(query, model):
    schema = {
        "type": "object",
        "properties": {
            "first": {"enum": ["drop", "reaction"]},
            "second": {"enum": ["drop", "reaction", None]},
            "gap": {"type": "integer"},
        },
        "additionalProperties": False,
        "required": ["first", "second", "gap"],
    }
    body = {
        "model": model,
        "stream": False,
        "format": schema,
        "options": {"temperature": 0, "num_predict": 80},
        "messages": [
            {
                "role": "system",
                "content": "Translate a clip search into two supported event kinds in chronological order. Event kinds are drop or reaction. If there is one event, use null for second. Gap is milliseconds, default 2000. Do not invent new event types. Example: reaction after drop means first drop, second reaction.",
            },
            {"role": "user", "content": query},
        ],
    }
    req = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(body).encode(),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=12) as response:
        raw = json.loads(response.read(64000))
    result = json.loads(raw["message"]["content"])
    if not isinstance(result, dict) or not set(result) == {"first", "second", "gap"}:
        raise ValueError("Invalid planner result")
    if (
        result["first"] not in ("drop", "reaction")
        or result["second"] not in ("drop", "reaction", None)
        or type(result["gap"]) is not int
    ):
        raise ValueError("Invalid planner categories")
    return result


def plan(text, genai=False):
    baseline = parse(text)
    model = local_model()
    if genai and model:
        try:
            drafted = llm_plan(text, model)
            if drafted == baseline:
                return (
                    baseline,
                    "local GenAI plan, checked against explicit event and time constraints",
                )
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return (
            baseline,
            "local rules used; model unavailable or plan did not match the stated constraints",
        )
    return baseline, "local rules; optional GenAI planner is off"


def connect(database):
    path = Path(database).resolve()
    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def execute(conn, p, limit=10):
    if p["second"]:
        bindings = {**p, "limit": limit}
        matches = [dict(r) for r in conn.execute(SEQUENCE_SQL, bindings)]
        counts = {"reverse": 0, "one_missing": 0, "gap": 0, "neither": 0, "matched": 0}
        decoys = []
        observed = {}
        for e in conn.execute(
            """SELECT c.name,c.length_ms,e.kind,e.start_ms,e.end_ms,e.source,e.model_score
                                FROM events e JOIN clips c ON c.id=e.clip_id ORDER BY c.name,e.start_ms"""
        ):
            observed.setdefault(e["name"], []).append(dict(e))
        for row in conn.execute(REASONS_SQL, bindings):
            if row["valid"]:
                counts["matched"] += 1
                continue
            if row["has_first"] and row["has_second"]:
                reason = "reverse" if row["backwards"] else "gap"
            elif row["has_first"] or row["has_second"]:
                reason = "one_missing"
            else:
                reason = "neither"
            counts[reason] += 1
            if reason in {"reverse", "one_missing", "gap"} and len(decoys) < 15:
                record = {
                    "title": row["title"],
                    "name": row["name"],
                    "reason": reason,
                    "second_kind": None,
                }
                for role, event in zip(("first", "second"), observed.get(row["name"], [])):
                    record.update(
                        {
                            role + "_kind": event["kind"],
                            role + "_start": event["start_ms"],
                            role + "_end": event["end_ms"],
                            role + "_source": event["source"],
                            role + "_score": event["model_score"],
                            "length_ms": event["length_ms"],
                        }
                    )
                decoys.append(record)
        return matches, counts, decoys
    matches = [
        dict(r)
        for r in conn.execute(
            """SELECT c.name,c.title,c.length_ms,e.kind first_kind,e.start_ms first_start,
                 e.end_ms first_end,e.model_score first_score,e.source first_source,NULL second_kind
        FROM events e JOIN clips c ON c.id=e.clip_id WHERE e.kind=?
        ORDER BY e.model_score DESC,c.name LIMIT ?""",
            (p["first"], limit),
        )
    ]
    return matches, {}, []
