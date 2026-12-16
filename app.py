from contextlib import closing
import os
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_from_directory
from index_clips import SAFE
from search import ROOT, connect, execute, local_model, plan
from open_search import bp as open_search

app = Flask(__name__, static_folder="web", static_url_path="/assets")
app.config["MAX_CONTENT_LENGTH"] = 4096
app.register_blueprint(open_search)


def db_path():
    return Path(os.environ.get("CLIPDETECTIVE_DB", ROOT / "demo.sqlite3"))


def clip_path():
    return Path(os.environ.get("CLIPDETECTIVE_CLIPS", ROOT / "clips")).resolve()


@app.after_request
def headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; connect-src 'self'; media-src 'self'; frame-ancestors 'none'; base-uri 'none'"
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
def home():
    return app.send_static_file("index.html")


@app.get("/api/status")
def status():
    with closing(connect(db_path())) as c:
        clips = c.execute("SELECT COUNT(*) FROM clips").fetchone()[0]
        ev = c.execute("SELECT kind,COUNT(*) n FROM events GROUP BY kind").fetchall()
    return jsonify(clips=clips, events={r["kind"]: r["n"] for r in ev}, model=local_model())


@app.post("/api/search")
def find():
    body = request.get_json(silent=True)
    if (
        not isinstance(body, dict)
        or not set(body) <= {"query", "genai"}
        or not isinstance(body.get("query"), str)
        or not 4 <= len(body["query"].strip()) <= 220
        or type(body.get("genai", False)) is not bool
    ):
        return jsonify(error="Enter a short clip search and an optional GenAI toggle."), 400
    try:
        query, planner = plan(body["query"].strip(), body.get("genai", False))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    with closing(connect(db_path())) as c:
        matches, counts, decoys = execute(c, query)
    return jsonify(query=query, planner=planner, matches=matches, counts=counts, decoys=decoys)


@app.get("/media/<name>")
def media(name):
    if not SAFE.fullmatch(name):
        abort(404)
    with closing(connect(db_path())) as conn:
        if not conn.execute("SELECT 1 FROM clips WHERE name=?", (name,)).fetchone():
            abort(404)
    return send_from_directory(clip_path(), name, conditional=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5062)
