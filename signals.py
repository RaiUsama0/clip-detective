"""Small motion and audio feature extractors shared by training and indexing."""

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
W, H, FPS = 320, 192, 12
SR = 16000
SECONDS = 4
FRAME_COUNT = FPS * SECONDS


def cone_y(t, style, onset, delta):
    if style == "hold":
        return 94 + 2.3 * math.sin(t * 4)
    if style == "slow":
        return 94 + min(1, max(0, (t - onset) / 1.40)) * delta
    elapsed = max(0, t - onset)
    return 94 + min(1, (elapsed / 0.43) ** 2) * delta


def voice(kind, rng):
    duration = float(rng.uniform(0.64, 0.91))
    t = np.arange(round(SR * duration)) / SR
    u = t / duration
    base = float(rng.uniform(143, 207))
    if kind == "reaction":
        frequency = base + float(rng.uniform(168, 285)) * np.exp(-(((u - 0.52) / 0.20) ** 2))
        env = (0.36 + 0.64 * np.exp(-(((u - 0.53) / 0.27) ** 2))) * np.sin(np.pi * u) ** 0.65
    elif kind == "tone":
        frequency = base + float(rng.uniform(65, 130)) * u
        env = np.sin(np.pi * u) ** 0.85
    else:
        frequency = base + 18 * np.sin(u * 5)
        env = np.sin(np.pi * u) ** 1.1
    phase = np.cumsum(frequency) * 2 * np.pi / SR
    return (
        0.25 * env * (np.sin(phase) + 0.29 * np.sin(phase * 2) + 0.15 * np.sin(phase * 3))
    ).astype(np.float32)


def motion_features(points):
    values = np.asarray(points, dtype=float)
    dy = np.diff(values)
    return [
        float(values[-1] - values[0]),
        float(np.max(dy)),
        float(np.mean(dy > 3)),
        float(np.std(dy)),
        float(max(0, dy.max() - abs(dy.min()))),
    ]


def acoustic_features(x):
    x = np.asarray(x, dtype=float)
    length = len(x)
    if length < 1600:
        return [0] * 7
    chunks = np.array_split(x, 6)
    peaks = []
    for chunk in chunks:
        chunk = chunk * np.hanning(len(chunk))
        spec = np.abs(np.fft.rfft(chunk, n=4096))
        spec[:23] = 0
        spec[190:] = 0
        peaks.append(float(np.argmax(spec)) * SR / 4096)
    p = np.array(peaks)
    return [
        float(p[2:4].mean() - p[:2].mean()),
        float(p[2:4].mean() - p[-2:].mean()),
        float(p[-2:].mean() - p[:2].mean()),
        float(p.max() - p.min()),
        float(p.mean()),
        float(length / SR),
        float(np.sqrt(np.mean(x * x))),
    ]


def active_audio(x):
    stride = 320
    v = x[: len(x) // stride * stride].reshape(-1, stride)
    rms = np.sqrt(np.mean(v * v, axis=1))
    flags = rms > max(0.022, float(rms.max()) * 0.18)
    edges = np.diff(np.r_[False, flags, False].astype(int))
    runs = [
        (int(a) * stride, int(b) * stride)
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
        if b - a >= 5
    ]
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] < 0.12 * SR:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [(a, b) for a, b in merged if 0.30 * SR <= b - a <= 1.3 * SR]


def load_models():
    return json.loads((ROOT / "models.json").read_text(encoding="utf-8"))


def probability(model, features):
    z = model["intercept"] + sum(
        (v - m) / s * w
        for v, m, s, w in zip(features, model["mean"], model["scale"], model["weights"])
    )
    return 1 / (1 + math.exp(-max(-60, min(60, z))))
