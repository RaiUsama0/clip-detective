"""Decode local clips, run real classifiers on the pixels/audio, index events."""

import argparse
import json
from pathlib import Path
import re
import sqlite3
import subprocess

import numpy as np
from signals import (
    ROOT,
    W,
    H,
    FPS,
    SR,
    active_audio,
    acoustic_features,
    load_models,
    motion_features,
    probability,
)

SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_. -]{0,100}\.mp4\Z", re.I)
SCHEMA = """
CREATE TABLE clips(id INTEGER PRIMARY KEY,name TEXT NOT NULL UNIQUE,title TEXT NOT NULL,length_ms INTEGER NOT NULL);
CREATE TABLE events(id INTEGER PRIMARY KEY,clip_id INTEGER NOT NULL REFERENCES clips(id),kind TEXT NOT NULL
 CHECK(kind IN ('drop','reaction')),start_ms INTEGER NOT NULL,end_ms INTEGER NOT NULL,
 model_score REAL NOT NULL,source TEXT NOT NULL);
CREATE TABLE recognitions(clip_id INTEGER NOT NULL REFERENCES clips(id), start_ms INTEGER NOT NULL,
 end_ms INTEGER NOT NULL, text TEXT NOT NULL);
CREATE INDEX ix_timeline ON events(kind,clip_id,start_ms);
"""
TIMEOUT = 30


def frames(path):
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "1",
        "-i",
        str(path),
        "-t",
        "45",
        "-an",
        "-vf",
        f"fps={FPS},scale={W}:{H}",
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    raw = subprocess.run(cmd, check=True, capture_output=True, timeout=TIMEOUT).stdout
    if not raw or len(raw) % (W * H * 3):
        raise ValueError("Clip decoder did not return complete video frames.")
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, H, W, 3)


def waveform(path):
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "1",
        "-i",
        str(path),
        "-t",
        "45",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SR),
        "-f",
        "s16le",
        "pipe:1",
    ]
    r = subprocess.run(cmd, check=False, capture_output=True, timeout=TIMEOUT)
    return np.frombuffer(r.stdout, dtype="<i2").astype(np.float32) / 32768


def track(video):
    trace = []
    for frame in video:
        # Locate the demo prop by its appearance; the trained model labels motion, not object identity.
        r = frame[:, :, 0].astype(np.int16)
        g = frame[:, :, 1].astype(np.int16)
        b = frame[:, :, 2].astype(np.int16)
        pix = (r > 155) & (b > 124) & (g < 136) & (r - g > 54) & (b - g > 40)
        ys, xs = np.where(pix)
        if 78 <= len(ys) <= 765 and (xs.max() - xs.min()) <= 43 and (ys.max() - ys.min()) <= 45:
            trace.append((float(ys.mean()), float(xs.mean())))
        else:
            trace.append(None)
    return trace


def find_drop(trace, model):
    candidates = []
    for i in range(len(trace) - 6):
        part = trace[i : i + 7]
        if None in part:
            continue
        y = [q[0] for q in part]
        x = [q[1] for q in part]
        if max(x) - min(x) > 35:
            continue
        score = probability(model, motion_features(y))
        if score >= 0.76 and y[-1] - y[0] >= 23:
            onset = i
            for j in range(i, i + 5):
                if trace[j + 1][0] - trace[j][0] > 3:
                    onset = j
                    break
            candidates.append((score, onset, i + 6))
    if not candidates:
        return None
    score, start, end = max(candidates)
    return (
        "drop",
        round(1000 * start / FPS),
        round(1000 * end / FPS),
        round(score, 4),
        "video · trained motion classifier",
    )


def find_reactions(wav, model):
    out = []
    for a, b in active_audio(wav):
        score = probability(model, acoustic_features(wav[a:b]))
        if score >= 0.74:
            out.append(
                (
                    "reaction",
                    round(1000 * a / SR),
                    round(1000 * b / SR),
                    round(score, 4),
                    "audio · trained acoustic classifier",
                )
            )
    return out


def speech(wav, asr):
    if asr is None or not len(wav):
        return []
    from vosk import KaldiRecognizer

    r = KaldiRecognizer(asr, SR)
    r.SetWords(True)
    data = np.rint(np.clip(wav, -1, 1) * 32767).astype("<i2").tobytes()
    items = []

    def add(raw):
        words = json.loads(raw).get("result", [])
        if words:
            items.append(
                (
                    int(words[0]["start"] * 1000),
                    int(words[-1]["end"] * 1000),
                    " ".join(x["word"] for x in words),
                )
            )

    for i in range(0, len(data), 8000):
        if r.AcceptWaveform(data[i : i + 8000]):
            add(r.Result())
    add(r.FinalResult())
    return items


def build(folder, database, asr_path=None):
    folder = Path(folder).resolve()
    database = Path(database).resolve()
    if database.exists():
        raise FileExistsError("Use a new database filename; existing indexes are not overwritten.")
    clips = sorted(p for p in folder.iterdir() if p.is_file() and SAFE.fullmatch(p.name))
    if not clips:
        raise ValueError("Use a folder containing local MP4 files with short, simple filenames.")
    models = load_models()
    asr = None
    if asr_path:
        from vosk import Model

        asr = Model(str(Path(asr_path).resolve()))
    temp = database.with_suffix(database.suffix + ".building")
    if temp.exists():
        raise FileExistsError("An incomplete index already exists.")
    database.parent.mkdir(parents=True, exist_ok=True)
    media_count = 0
    try:
        with sqlite3.connect(temp) as db:
            db.executescript(SCHEMA)
            for path in clips:
                video = frames(path)
                audio = waveform(path)
                title = (
                    f"Promenade {path.stem.split('-')[-1]}"
                    if re.fullmatch(r"clip-\d+", path.stem)
                    else path.stem
                )
                clip = db.execute(
                    "INSERT INTO clips(name,title,length_ms) VALUES(?,?,?)",
                    (path.name, title, round(1000 * len(video) / FPS)),
                ).lastrowid
                drop = find_drop(track(video), models["motion"])
                events = ([drop] if drop else []) + find_reactions(audio, models["reaction"])
                db.executemany(
                    "INSERT INTO events(clip_id,kind,start_ms,end_ms,model_score,source) VALUES(?,?,?,?,?,?)",
                    [(clip, *event) for event in events],
                )
                db.executemany(
                    "INSERT INTO recognitions(clip_id,start_ms,end_ms,text) VALUES(?,?,?,?)",
                    [(clip, *r) for r in speech(audio, asr)],
                )
                media_count += 1
        temp.replace(database)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    print("Indexed", media_count, "clips into", database.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", type=Path, default=ROOT / "clips")
    parser.add_argument("--db", type=Path, default=ROOT / "demo.sqlite3")
    parser.add_argument("--vosk-model", type=Path)
    a = parser.parse_args()
    build(a.clips, a.db, a.vosk_model)
