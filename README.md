# ClipDetective

ClipDetective finds moments in video and gives you timestamps you can play back. The demo starts with one question: **“Find where I dropped the ice cream, then show my friend’s reaction.”** It also shows why clips with a reaction first, a late reaction, or no drop were rejected.

[Watch the 34 KB demo clip](docs/clip-detective-demo.mp4)

## Run the demo

Clone the repository, then run these commands from its root with Python 3.12:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open [localhost:5062](http://127.0.0.1:5062). Try the default search, then reverse the order or set an impossibly short gap. The 30 staged clips, model coefficients, and SQLite index are included. Once dependencies are installed, the demo runs offline without FFmpeg or an API key.

## What the timing check changes

Two small logistic models score cone motion and a synthetic audio cue. SQLite then checks that the events appear in the same clip, in the requested order, within two seconds. The baseline uses the exact same model detections without the timing check.

| Search rule | Returned | Correct | False matches |
| --- | ---: | ---: | ---: |
| Both events, any order | 11 | 5 | 6 |
| Drop followed by reaction within two seconds | 6 | 5 | 1 |

All five correct matches ranked first. The remaining false match was a neutral synthetic sound that the audio model labelled as a reaction. Ground truth is kept separate from indexing. These [results](reports/benchmark.csv) are from 30 synthetic fixtures, not a benchmark on real-world footage.

## Search your own videos

The second search mode uses pretrained CLIP to rank frames against a text description. With Node.js 20+, FFmpeg and FFprobe on PATH, run `npm ci`, start the app, and visit [localhost:5062/open](http://127.0.0.1:5062/open). Try **an ice cream cone** for visual search or **umbrella** for a bundled speech example. The first visual search downloads the CLIP model.

To build an index for your own footage (PowerShell example):

```powershell
python open_index.py --clips "C:\Videos" --db local-videos.sqlite3
$env:CLIPDETECTIVE_OPEN_CLIPS = "C:\Videos"
$env:CLIPDETECTIVE_OPEN_DB = "local-videos.sqlite3"
python app.py
```

FFmpeg handles common containers including MP4, MOV, MKV, WebM and AVI. The index samples across the video duration; `--samples` raises the per-video budget. Brief actions and small objects can still be missed. Similarity scores are not detection probabilities, and a match across two timestamps does not establish that they show the same object.

For optional speech search, install Vosk and pass a local [language model](https://alphacephei.com/vosk/models) with `--vosk-model`. The resulting index may contain private transcripts. Keep personal videos and indexes out of the repository.

## Verify or rebuild

```bash
python -m unittest discover -s tests -v
python evaluate.py
```

To regenerate the staged fixtures, install FFmpeg and `requirements-train.txt`, then run `python train_models.py`, `python make_demo.py`, and `python index_clips.py --db rebuilt.sqlite3`. Set `CLIPDETECTIVE_DB` to the rebuilt index to use it in the app.

An optional local [Ollama](https://docs.ollama.com/) planner can be enabled with `CLIPDETECTIVE_OLLAMA_MODEL`. It receives the query text, not the footage. Plans that disagree with the supported event order or time bound fall back to the local rules. The experimental vision check uses `CLIPDETECTIVE_VISION_MODEL` and passes nearby frames to a local model. It is not a continuous video tracker.

The bundled videos are fictional fixtures generated for this project. The external CLIP, speech and Ollama model weights are not included.
