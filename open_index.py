"""Index frame embeddings and optional spoken words from a local video folder."""

import argparse
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
EXTS = {
    ".mp4",
    ".mov",
    ".m4v",
    ".mkv",
    ".webm",
    ".avi",
    ".wmv",
    ".mpg",
    ".mpeg",
    ".ts",
    ".m2ts",
    ".3gp",
    ".ogv",
    ".flv",
}
ENCODER = "Xenova/clip-vit-base-patch32"
SCHEMA = """
CREATE TABLE videos(id INTEGER PRIMARY KEY,name TEXT UNIQUE NOT NULL,duration_ms INTEGER NOT NULL,
 width INTEGER NOT NULL,height INTEGER NOT NULL,has_audio INTEGER NOT NULL,bytes INTEGER NOT NULL);
CREATE TABLE samples(video_id INTEGER NOT NULL,at_ms INTEGER NOT NULL,embedding BLOB NOT NULL,
 PRIMARY KEY(video_id,at_ms),FOREIGN KEY(video_id) REFERENCES videos(id));
CREATE TABLE speech(video_id INTEGER NOT NULL,start_ms INTEGER NOT NULL,end_ms INTEGER NOT NULL,text TEXT NOT NULL,
 FOREIGN KEY(video_id) REFERENCES videos(id));
CREATE INDEX speech_time ON speech(video_id,start_ms);
CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
"""


def encode(mode, items):
    raw = subprocess.run(
        ["node", str(ROOT / "clip_worker.mjs")],
        input=json.dumps({"mode": mode, "items": items}),
        encoding="utf-8",
        capture_output=True,
        timeout=900,
    )
    if raw.returncode != 0:
        raise RuntimeError(
            "CLIP did not start. Run npm install, and make sure the first model download is available."
        )
    rows = np.asarray(json.loads(raw.stdout), dtype="<f4")
    if rows.ndim != 2 or rows.shape != (len(items), 512) or not np.isfinite(rows).all():
        raise RuntimeError("CLIP returned invalid embedding dimensions.")
    norm = np.linalg.norm(rows, axis=1)
    if (norm <= 0).any():
        raise RuntimeError("CLIP returned an empty embedding.")
    return rows / norm[:, None]


def probe(path):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,width,height,duration",
        "-of",
        "json",
        str(path),
    ]
    data = json.loads(subprocess.run(cmd, check=True, capture_output=True, timeout=15).stdout)
    stream = next((r for r in data.get("streams", []) if r.get("codec_type") == "video"), None)
    if not stream:
        raise ValueError("No video stream.")
    duration = 0
    for raw in (stream.get("duration"), data.get("format", {}).get("duration")):
        try:
            x = float(raw)
            if math.isfinite(x) and x > 0:
                duration = round(x * 1000)
                break
        except (ValueError, TypeError):
            pass
    if not 1 <= duration <= 86_400_000:
        raise ValueError("No reliable duration or exceeds 24 hours.")
    return (
        duration,
        int(stream["width"]),
        int(stream["height"]),
        int(any(s["codec_type"] == "audio" for s in data["streams"])),
    )


def sample_times(duration, budget, step_ms):
    count = min(budget, max(1, math.ceil(duration / step_ms)))
    return sorted({min(duration - 1, round(duration * (i + 0.5) / count)) for i in range(count)})


def jpeg_frame(path, at_ms, pixels=768):
    filter = f"scale={pixels}:{pixels}:force_original_aspect_ratio=decrease"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-threads",
        "1",
        "-ss",
        f"{at_ms/1000:.3f}",
        "-i",
        str(path),
        "-frames:v",
        "1",
        "-vf",
        filter,
        "-threads",
        "1",
        "-f",
        "image2pipe",
        "-c:v",
        "mjpeg",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, timeout=30)
    if not proc.stdout.startswith(b"\xff\xd8"):
        raise ValueError("Could not extract a frame at this timestamp.")
    return proc.stdout


def speeches(path, asr, limit_s):
    from vosk import KaldiRecognizer

    rec = KaldiRecognizer(asr, 16000)
    rec.SetWords(True)
    rows = []

    def add(out):
        words = json.loads(out).get("result", [])
        if words:
            rows.append(
                (
                    round(words[0]["start"] * 1000),
                    round(words[-1]["end"] * 1000),
                    " ".join(x["word"] for x in words),
                )
            )

    with tempfile.TemporaryDirectory() as temp:
        audio = Path(temp) / "speech.pcm"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-threads",
                "1",
                "-i",
                str(path),
                "-t",
                str(limit_s),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "s16le",
                str(audio),
            ],
            check=True,
            capture_output=True,
            timeout=360,
        )
        with audio.open("rb") as f:
            while data := f.read(8000):
                if rec.AcceptWaveform(data):
                    add(rec.Result())
    add(rec.FinalResult())
    return rows


def build(folder, database, budget=20, interval=2.0, vosk_path=None):
    folder = Path(folder).resolve()
    db = Path(database).resolve()
    if db.exists():
        raise FileExistsError("Pick a new index name. Existing databases are not overwritten.")
    files = sorted(
        p
        for p in folder.iterdir()
        if not p.is_symlink() and p.is_file() and p.suffix.lower() in EXTS
    )
    if not files:
        raise ValueError("No supported video files in that folder.")
    if not 1 <= budget <= 120 or not 0.2 <= interval <= 60 or len(files) * budget > 2400:
        raise ValueError(
            "Use 1–120 samples per clip, .2–60s interval, up to 2,400 samples per index."
        )
    supported = []
    skipped = []
    limit = 1800
    asr = None
    if vosk_path:
        from vosk import Model

        asr = Model(str(Path(vosk_path).resolve()))
    db.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=db.parent, prefix=".clip-index-") as temp:
        tmp = Path(temp)
        all_items = []
        temporary = tmp / "index.sqlite3"
        with sqlite3.connect(temporary) as c:
            c.executescript(SCHEMA)
            c.executemany(
                "INSERT INTO metadata VALUES(?,?)",
                [
                    ("encoder", ENCODER),
                    ("speech", str(bool(asr)).lower()),
                    ("speech_limit_ms", str(limit * 1000 if asr else 0)),
                    ("sampling", f"up to {budget} evenly distributed samples/clip"),
                ],
            )
            for i, path in enumerate(files):
                try:
                    duration, w, h, a = probe(path)
                    items = []
                    for j, t in enumerate(sample_times(duration, budget, round(interval * 1000))):
                        frame = tmp / f"{i}-{j}.jpg"
                        try:
                            frame.write_bytes(jpeg_frame(path, t))
                        except (OSError, ValueError, subprocess.SubprocessError):
                            continue
                        items.append((t, frame))
                    if not items:
                        raise ValueError("No frames could be decoded.")
                except (ValueError, OSError, subprocess.SubprocessError, KeyError):
                    skipped.append(path.name)
                    continue
                clip = c.execute(
                    "INSERT INTO videos(name,duration_ms,width,height,has_audio,bytes) VALUES(?,?,?,?,?,?)",
                    (path.name, duration, w, h, a, path.stat().st_size),
                ).lastrowid
                all_items.extend((clip, t, frame) for t, frame in items)
                if asr and a:
                    try:
                        c.executemany(
                            "INSERT INTO speech VALUES(?,?,?,?)",
                            [(clip, *r) for r in speeches(path, asr, limit)],
                        )
                    except (ValueError, OSError, subprocess.SubprocessError):
                        print("Speech could not be indexed:", path.name)
                supported.append((path.name, len(items), w, h))
                print(
                    f"{path.name}: {len(items)} samples across {duration/1000:.2f}s at source {w} × {h}.",
                    flush=True,
                )
            if not all_items:
                raise ValueError("None of the files could be decoded.")
            vectors = encode("images", [str(item[2]) for item in all_items])
            c.executemany(
                "INSERT INTO samples VALUES(?,?,?)",
                [(k, t, v.astype("<f4").tobytes()) for (k, t, _), v in zip(all_items, vectors)],
            )
        temporary.replace(db)
    print(
        f"Indexed {len(supported)} videos and {len(all_items)} frames. Skipped {len(skipped)} files."
    )
    for name in skipped:
        print("Could not decode:", name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--db", type=Path, default=ROOT / "open.sqlite3")
    p.add_argument("--samples", type=int, default=20)
    p.add_argument("--interval", type=float, default=2)
    p.add_argument("--vosk-model", type=Path)
    a = p.parse_args()
    try:
        build(a.clips, a.db, a.samples, a.interval, a.vosk_model)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        p.exit(1, f"Indexing stopped: {exc}\n")
