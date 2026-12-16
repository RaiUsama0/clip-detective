"""Render 30 fictional boardwalk clips. Truth is only used by evaluation."""

from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
from pathlib import Path
import random
import subprocess
import tempfile
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from signals import W, H, FPS, SR, SECONDS, FRAME_COUNT, ROOT, cone_y, voice

CLIPS = ROOT / "clips"
GROUPS = {
    "drop_then_react": ("drop", "reaction", "after", True),
    "hold_then_react": ("hold", "reaction", "after", False),
    "react_then_drop": ("drop", "reaction", "before", False),
    "drop_no_reaction": ("drop", "neutral", "after", False),
    "slow_move": ("slow", "tone", "after", False),
    "similar_prop": ("drop", "reaction", "after", False),
}


def font(sz):
    return ImageFont.load_default(size=sz)


def write_wav(path, x):
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, SR, 0, "NONE", "not compressed"))
        out.writeframes(np.rint(np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def render(spec):
    idx, name, seed = spec
    style, sound, order, truth = GROUPS[name]
    rng = np.random.default_rng(seed)
    onset = float(rng.uniform(0.90, 1.27))
    airtime = float(rng.uniform(39, 52))
    xbase = int(rng.integers(133, 169))
    pos = float(rng.uniform(0.14, 0.34)) if order == "before" else float(rng.uniform(2.06, 2.38))
    fx = voice(sound, rng)
    clip_audio = np.asarray(rng.normal(0, 0.006, SR * SECONDS), dtype=float)
    start = round(pos * SR)
    clip_audio[start : start + len(fx)] += fx
    sky, sea, wood = (
        ("#8bd2d0", "#5bb6ae", "#e5bb85"),
        ("#dbe8c9", "#8fbda9", "#d9af86"),
        ("#a3cfe2", "#66a6bd", "#efc58f"),
    )[idx % 3]
    title = f"Promenade {idx:02d}"
    with tempfile.TemporaryDirectory() as d:
        audiopath = Path(d) / "audio.wav"
        write_wav(audiopath, clip_audio)
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-i",
            str(audiopath),
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-preset",
            "veryfast",
            "-crf",
            "24",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "48k",
            "-movflags",
            "+faststart",
            str(CLIPS / f"clip-{idx:02d}.mp4"),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for f in range(FRAME_COUNT):
            t = f / FPS
            im = Image.new("RGB", (W, H), sky)
            g = ImageDraw.Draw(im)
            g.ellipse((249, 18, 288, 57), fill="#fff5b8")
            g.polygon(
                [
                    (0, 114),
                    (0, 59),
                    (51, 81),
                    (100, 63),
                    (145, 77),
                    (215, 61),
                    (320, 81),
                    (320, 114),
                ],
                fill=sea,
            )
            g.rectangle((0, 112, 320, 192), fill=wood)
            for wave_y in (79, 94, 106):
                g.line((12, wave_y, 308, wave_y), fill="#e9f1d4", width=1)
            for plank in (122, 143, 166, 189):
                g.line((0, plank, 320, plank), fill="#ad7c64", width=1)
            g.rounded_rectangle((11, 10, 132, 36), radius=7, fill="#15374a")
            g.text((20, 15), title, font=font(15), fill="white")
            g.text((19, 167), "STAGED DEMO", font=font(12), fill="#365563")
            g.ellipse((239, 59, 269, 94), fill="#e2ad7b")
            g.pieslice((238, 56, 270, 90), 180, 365, fill="#324351")
            g.rounded_rectangle((229, 91, 279, 147), radius=12, fill="#344e73")
            g.ellipse((247, 72, 250, 75), fill="#222f33")
            g.ellipse((259, 72, 262, 75), fill="#222f33")
            in_sound = pos <= t < pos + len(fx) / SR
            if in_sound and sound == "reaction":
                g.ellipse((251, 80, 259, 89), fill="#4a2737")
                g.rounded_rectangle((204, 14, 305, 42), radius=9, fill="#fff8e8")
                g.text((232, 20), "Whoa!", font=font(15), fill="#13384a")
            else:
                g.line((251, 83, 259, 83), fill="#4a2737", width=2)
            cy = round(cone_y(t, style, onset, airtime))
            cx = xbase + round(2 * math.sin(t * 3))
            if t < onset or style != "drop":
                g.line((77, 112, cx - 9, cy + 11), fill="#c08462", width=10)
                g.ellipse((cx - 15, cy + 6, cx - 2, cy + 16), fill="#e2ad7b")
            g.polygon([(cx - 9, cy + 4), (cx + 9, cy + 4), (cx, cy + 25)], fill="#b36132")
            topping = "#ea62b8" if name != "similar_prop" else "#566ddd"
            g.ellipse((cx - 11, cy - 12, cx + 11, cy + 8), fill=topping)
            g.ellipse((cx - 6, cy - 10, cx - 3, cy - 5), fill="#fff1d8")
            proc.stdin.write(im.tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("FFmpeg could not encode clip")
    return {
        "id": f"clip-{idx:02d}",
        "title": title,
        "scenario": name,
        "match": truth,
        "drop_onset": onset if style == "drop" and name != "similar_prop" else None,
        "reaction_onset": pos if sound == "reaction" else None,
    }


def main():
    CLIPS.mkdir(exist_ok=True)
    names = [kind for kind in GROUPS for _ in range(5)]
    random.Random(823).shuffle(names)
    specs = [(i, name, 2100 + i * 9) for i, name in enumerate(names, 1)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        cases = list(pool.map(render, specs))
    (ROOT / "reports" / "fixture_truth.json").write_text(json.dumps(cases, indent=2) + "\n")
    print("Rendered", len(cases), "fictional clips.")


if __name__ == "__main__":
    main()
