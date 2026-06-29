# Clippi — AI Auto Shorts Generator

Turn long YouTube videos into ready-to-post **9:16 vertical Shorts** automatically:
download → transcribe → let an LLM pick the most viral moments → auto-reframe with
face tracking → burn animated captions → add a spoken **hook** intro and a
**conclusion** outro. Built with FastAPI + FFmpeg + MediaPipe.

> ⚠️ **Use responsibly.** Clipping other people's videos can violate YouTube's
> *reused/inauthentic content* policy and trigger *Content ID* claims. Only clip
> content you **own** or have **explicit permission** to reuse. See
> [Monetization notes](#monetization-notes).

---

## Features

- **Smart highlight detection** — sends the transcript to an LLM (OpenRouter or
  Gemini) and asks for the top viral 30–90s segments, each with a punchy spoken
  hook, a conclusion, an on-screen title, a social caption, and a virality score.
- **Auto-reframe to 9:16** — OpenCV DNN face detection + MediaPipe lip tracking.
  Single-speaker zoom, plus an automatic **dynamic split-screen** when two people
  talk back-and-forth.
- **Punch-in zoom** — subtle automatic zoom punches at phrase starts for retention.
- **Animated captions** — word-level synced subtitles with 3 presets:
  - `word` — one big word at a time, pop-in (TikTok/Hormozi style) — default
  - `hype` — same, with cycling accent colors
  - `karaoke` — 3-word lines with the spoken word highlighted
- **Spoken hook + conclusion** — TTS intro card (strong hook) and outro card
  (payoff), in casual/"gaul" Indonesian or English.
- **Multiple TTS engines** — Piper (local/free/offline), Edge (free, no key),
  Gemini, or ElevenLabs.
- **GPU acceleration** — uses NVIDIA **NVENC** (`h264_nvenc`) automatically when
  available, falls back to CPU `libx264`.
- **Parallel rendering** — renders multiple selected clips concurrently.
- **Job persistence** — jobs survive a server restart; a history panel lets you
  re-open or delete old jobs and clean up disk.

---

## How it works

```
YouTube URL
   │  yt-dlp (+ Node EJS solver)
   ▼
Download video ──► Extract audio ──► Transcribe (Groq Whisper)
   │
   ▼
LLM analysis (OpenRouter / Gemini) ──► top N clip candidates
   │  (you pick which to render in the UI)
   ▼
Per clip (parallel):
   TTS hook + conclusion  ─┐
   Face-track reframe 9:16 ─┼─► burn captions + title ─► intro/outro cards ─► MP4
   Punch-in zoom          ─┘
   │
   ▼
Rendered Shorts (downloadable)
```

---

## Requirements

### System tools (installed separately, must be on `PATH`)
- **Python 3.11–3.13**
- **FFmpeg + FFprobe** — with `libx264`. For GPU encoding, an NVENC-enabled build.
- **Node.js 18+** — required by `yt-dlp` to solve YouTube's JavaScript (`nsig`)
  challenge via the **EJS** remote solver. Without it, many videos fail with
  *"Requested format is not available"*.
- *(Optional)* **NVIDIA GPU + drivers** for `h264_nvenc` hardware encoding
  (≈3–5× faster). The app auto-detects and falls back to CPU if absent.

### API keys (entered in the web UI, saved to `keys_config.json` locally)
| Key | Required? | Used for |
|-----|-----------|----------|
| **Groq** | ✅ Required | Whisper transcription (free at console.groq.com) |
| **OpenRouter** *or* **Gemini** | ✅ One required | LLM highlight analysis |
| **Gemini** | Optional | Gemini TTS voiceover |
| **ElevenLabs** | Optional | ElevenLabs TTS voiceover |

> Piper and Edge TTS need **no key**. `keys_config.json` is git-ignored and never
> committed.

---

## Installation (Windows)

```powershell
# 1. Clone
git clone https://github.com/anunnaki13/akhirjaman.git
cd akhirjaman

# 2. Create & activate a virtual environment
python -m venv venv
venv\Scripts\Activate.ps1

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Install system tools (if not already present)
#    - FFmpeg:  https://www.gyan.dev/ffmpeg/builds/  (add bin/ to PATH)
#    - Node.js: https://nodejs.org/                  (LTS)
#    Verify:
ffmpeg -version
node --version
```

On Linux/macOS the steps are the same; activate with `source venv/bin/activate`,
and install FFmpeg/Node via your package manager (e.g. `apt install ffmpeg
fonts-liberation nodejs`). On Linux a **bold font** (e.g. `fonts-liberation`) must
be installed or the on-screen title bar will be skipped.

---

## Running

```powershell
python run_server.py
```

Then open **http://127.0.0.1:8080** in your browser.

> `run_server.py` forces the Windows **Proactor** event loop (required for the
> async subprocess calls to yt-dlp/FFmpeg) and runs with `reload=False`.
> Keep the terminal open while using the app.

### Usage
1. Paste a YouTube URL and your API keys (saved for next time).
2. Pick language (ID/EN), caption style, and TTS engine/voice.
3. Click **Generate** — the app downloads, transcribes, and proposes clip candidates.
4. Review the candidates (you'll see the spoken **hook** and **conclusion**), select
   the ones you want, and **Render**.
5. Download the finished Shorts. Use the **🗂️ Riwayat Job** panel to re-open or
   delete past jobs.

---

## Project structure

```
app.py            FastAPI server: download, transcribe, LLM analysis, render
                  orchestration, job persistence, REST endpoints
reframe.py        Video engine: cut, face-track reframe, split-screen, punch-in
                  zoom, caption (ASS) generation, intro/outro cards, NVENC/x264
run_server.py     Launcher (Windows Proactor loop, uvicorn)
templates/        index.html single-page UI
models/           Face-detection + landmark models (auto-downloaded if missing)
requirements.txt  Python dependencies
keys_config.json  Local API keys (git-ignored)
static/<task_id>/ Per-job working dir + rendered clips + state.json (git-ignored)
```

---

## Configuration notes

- **First run** downloads the yt-dlp EJS solver from GitHub once (then cached) and,
  if missing, the MediaPipe face-landmarker model.
- **Caption / TTS / language** choices are remembered in `keys_config.json`.
- **NVENC** is probed at startup; you'll see
  `[reframe] Video encoder: h264_nvenc (GPU)` or `libx264 (CPU)` in the logs.

---

## Monetization notes

This tool transforms video (reframe, captions, TTS hook/outro) but YouTube's
**Inauthentic/Reused Content** policy and **Content ID** still apply:

- Prefer clipping **your own** content, **licensed/Creative-Commons** sources, or
  creators who **explicitly permit** clipping.
- Even with permission, third-party music/footage inside a clip can still trigger
  Content ID claims — pick "clean" clips.
- Add genuine value (your hook/take/curation); avoid mass-produced, repetitive output.

---

## Roadmap

- Local file upload (clip your own long-form content)
- Automation: channel watchlist → scheduled crawl → auto-clip into a "video bank"
  → rate-limited auto/assisted upload

---

## Disclaimer

For educational use. You are responsible for complying with YouTube's Terms of
Service, copyright law, and the policies of any content you process.
