"""Train two logistic classifiers on generated traces, not the 30 rendered test clips."""

import json
import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from signals import (
    FPS,
    FRAME_COUNT,
    ROOT,
    acoustic_features,
    active_audio,
    cone_y,
    motion_features,
    voice,
)

rng = np.random.default_rng(174)


def fit(x, y):
    scale = StandardScaler().fit(x)
    model = LogisticRegression(random_state=2, class_weight="balanced", max_iter=1000).fit(
        scale.transform(x), y
    )
    return dict(
        mean=scale.mean_.tolist(),
        scale=scale.scale_.tolist(),
        weights=model.coef_[0].tolist(),
        intercept=float(model.intercept_[0]),
        rows=len(y),
        positives=sum(y),
    )


def train():
    x, y = [], []
    for k in range(465):
        style = ("hold", "slow", "drop")[k % 3]
        onset = float(rng.uniform(0.66, 1.83))
        delta = float(rng.uniform(39, 56))
        trace = [
            cone_y(i / FPS, style, onset, delta) + float(rng.normal(0, 0.63))
            for i in range(FRAME_COUNT)
        ]
        for i in range(FRAME_COUNT - 6):
            t = i / FPS
            x.append(motion_features(trace[i : i + 7]))
            y.append(int(style == "drop" and t + 0.50 >= onset + 0.28 and t <= onset + 0.15))
    vs, vy = [], []
    for k in range(390):
        kind = ("reaction", "tone", "neutral")[k % 3]
        sig = voice(kind, rng) * float(rng.uniform(0.73, 1.20))
        sig = sig + np.asarray(rng.normal(0, 0.007, len(sig)))
        pad = np.r_[np.zeros(2000), sig, np.zeros(2000)]
        seg = max(active_audio(pad), key=lambda t: t[1] - t[0], default=(2000, 2000 + len(sig)))
        vs.append(acoustic_features(pad[seg[0] : seg[1]]))
        vy.append(int(kind == "reaction"))
    models = {"motion": fit(x, y), "reaction": fit(vs, vy), "training_seed": 174}
    (ROOT / "models.json").write_text(json.dumps(models, indent=2) + "\n")
    print(
        "Two models trained:",
        models["motion"]["rows"],
        "motion windows; ",
        len(vy),
        "audio snippets",
    )


if __name__ == "__main__":
    train()
