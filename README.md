# Voice X AI

Say anything in another voice. Record or upload your speech, choose a voice, and get the same words back in that voice a few seconds later, with your timing and expression kept.

![Voice X with a finished conversion](docs/images/app.png)

There is **no training step**. A 10 to 30 second sample is enough to add a voice, and everything runs on your own computer.

## Quick start (Windows)

You need [Python 3.11+](https://www.python.org/) and [Node.js 18+](https://nodejs.org/).

```powershell
git clone https://github.com/KSRAKUL/VoiceX--Voice-Clone-AI-.git
cd VoiceX--Voice-Clone-AI-
.\start.ps1
```

Then open <http://localhost:5180>. The first run installs the packages and downloads the voice model (131 MB). If Windows blocks the script, use `powershell -ExecutionPolicy Bypass -File start.ps1`.

<details>
<summary>macOS, Linux or manual setup</summary>

```bash
python -m venv backend/venv
source backend/venv/bin/activate        # Windows: backend\venv\Scripts\activate
pip install -r backend/requirements.txt
python scripts/download_models.py

cd backend
python -m uvicorn main:app --port 8765
```

In a second terminal:

```bash
cd frontend
npm ci
npm run dev
```

</details>

## Output

The same 10 second recording before and after conversion. The words, pauses and timing stay the same; the voice changes. You can switch between the two while they play.

| Original | Converted |
| :-: | :-: |
| ![Original recording in the player](docs/images/output-original.png) | ![Converted recording in the player](docs/images/output-converted.png) |

## Using it

1. **Your speech**: record, choose a file or drop one in. WAV, MP3, M4A, FLAC, OGG, AAC and WebM work, up to 10 minutes.
2. **Voice**: pick a saved voice, or add one from a clear sample of a single speaker without music.
3. **Adjust** (optional): change the pitch, how closely to match the voice, or remove background noise.
4. **Convert**, then switch between the result and the original while it plays, and download the WAV.

Past conversions stay in the history until you delete them. Only add a voice if its owner has agreed.

<img src="docs/images/add-voice.png" alt="Adding a voice from a short sample" width="420">

## How it works

![Your speech is encoded, your voice is removed, the chosen voice is added and the vocoder produces the result](docs/images/workflow.png)

The model is the tone-colour converter from [OpenVoice V2](https://github.com/myshell-ai/OpenVoice). It converts in a single pass, so it is fast without a graphics card: a 10 second clip takes about 6 seconds on a 16-thread laptop CPU. Long recordings are converted in 20 second segments that are cut at pauses. An NVIDIA GPU is used if PyTorch supports it.

## Project structure

```
docs/images/               README images
start.ps1                  Set up and run everything
scripts/download_models.py Download and verify the voice model
backend/
  main.py                  FastAPI app
  config.py                Settings (see .env.example)
  routers/                 voices.py, conversions.py: the HTTP API
  core/
    converter.py           Voice embedding and conversion
    library.py             Saved voices and conversions on disk
    audio/                 codec.py (read, write), effects.py (clean-up, pitch)
    openvoice/             The neural network
  tests/
frontend/src/
  App.tsx                  Page and state
  components/              One file per part of the page
  hooks/                   Microphone recording, backend status
  lib/                     API client, audio helpers
```

## API

Interactive documentation is at <http://localhost:8765/docs> while the app runs.

| Method | Path | Purpose |
| :-- | :-- | :-- |
| `GET` | `/api/health` | Status, device and whether the model is present |
| `GET`, `POST` | `/api/voices` | List voices, or add one (`file`, `name`) |
| `DELETE` | `/api/voices/{id}` | Delete a voice |
| `GET`, `POST` | `/api/conversions` | List conversions, or convert (`file`, `voice_id`, `pitch`, `strength`, `denoise`) |
| `DELETE` | `/api/conversions/{id}` | Delete a conversion |

## Development

```bash
cd backend && pip install -r requirements-dev.txt && python -m pytest
cd frontend && npm run build
```

## License

MIT, see [LICENSE](LICENSE). OpenVoice V2 is also MIT licensed.
