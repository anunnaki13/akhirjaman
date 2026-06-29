import os
import sys
import json
import asyncio
import httpx
import uuid
import subprocess
import base64
import tempfile
import shutil

# Force UTF-8 stdout/stderr so log lines with characters like ✓, 🇮🇩, emoji
# don't crash on Windows (default Windows console codepage is cp1252).
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from typing import Optional, List
from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from reframe import reframe_video_clip

app = FastAPI(title="AI Auto Clipper Studio")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
KEYS_FILE = os.path.join(BASE_DIR, "keys_config.json")
TMP_DIR = tempfile.gettempdir()

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(TEMPLATES_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

tasks_progress = {}
active_processes = {}

def register_process(task_id: str, proc):
    if task_id not in active_processes:
        active_processes[task_id] = set()
    active_processes[task_id].add(proc)

def unregister_process(task_id: str, proc):
    if task_id in active_processes:
        active_processes[task_id].discard(proc)

def check_cancelled(task_id: str):
    if tasks_progress.get(task_id, {}).get("status") == "Cancelled":
        raise Exception("Task cancelled by user.")

OPENROUTER_MODEL = "google/gemini-2.5-pro"

class GenerateRequest(BaseModel):
    youtube_url: str
    openrouter_api_key: str
    groq_api_key: str
    gemini_api_key: Optional[str] = ""
    elevenlabs_api_key: Optional[str] = ""
    youtube_cookies: Optional[str] = ""
    tts_engine: Optional[str] = "piper"
    voice_id: Optional[str] = "id_ID-news_tts-medium"
    language: Optional[str] = "id"
    caption_style: Optional[str] = "word"

def load_keys():
    if os.path.exists(KEYS_FILE):
        try:
            with open(KEYS_FILE, 'r') as f:
                data = json.load(f)
                defaults = {
                    "openrouter_api_key": "",
                    "groq_api_key": "",
                    "gemini_api_key": "",
                    "elevenlabs_api_key": "",
                    "youtube_cookies": "",
                    "tts_engine": "piper",
                    "voice_id": "id_ID-news_tts-medium",
                    "language": "id",
                    "caption_style": "word"
                }
                for k, v in defaults.items():
                    if k not in data:
                        data[k] = v
                return data
        except:
            pass
    return {
        "openrouter_api_key": "",
        "groq_api_key": "",
        "gemini_api_key": "",
        "elevenlabs_api_key": "",
        "youtube_cookies": "",
        "tts_engine": "piper",
        "voice_id": "id_ID-news_tts-medium",
        "language": "id",
        "caption_style": "word"
    }

def save_keys(data: dict):
    with open(KEYS_FILE, 'w') as f:
        json.dump(data, f)


# ── Task State Persistence ───────────────────────────────────────────────────
# tasks_progress lives only in memory, so a server restart wipes in-flight jobs
# (including the post-analysis WaitingForSelection state — forcing a full
# re-download + re-transcribe). We snapshot the durable parts of each job to
# <job_dir>/state.json and restore them on startup.

def save_task_state(task_id: str):
    t = tasks_progress.get(task_id)
    if not t:
        return
    job_dir = os.path.join(STATIC_DIR, task_id)
    try:
        os.makedirs(job_dir, exist_ok=True)
        state = {
            "status":     t.get("status"),
            "progress":   t.get("progress", 0),
            "results":    t.get("results", []),
            "candidates": t.get("candidates", []),
            "all_words":  t.get("all_words", []),
            "logs":       t.get("logs", [])[-100:],  # keep a tail, not everything
        }
        tmp = os.path.join(job_dir, "state.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f)
        os.replace(tmp, os.path.join(job_dir, "state.json"))  # atomic
    except Exception as e:
        print(f"[{task_id}] save_task_state failed: {e}")


def restore_tasks_from_disk():
    """Reload persisted job states into memory on startup."""
    if not os.path.isdir(STATIC_DIR):
        return
    restored = 0
    for name in os.listdir(STATIC_DIR):
        state_path = os.path.join(STATIC_DIR, name, "state.json")
        if not os.path.exists(state_path):
            continue
        try:
            # utf-8-sig tolerates a stray BOM (e.g. if hand-edited on Windows)
            with open(state_path, encoding="utf-8-sig") as f:
                state = json.load(f)
            st = state.get("status")
            # Jobs that were mid-work when the server died can't be resumed
            # (their worker is gone) — mark Failed so the UI doesn't hang.
            # WaitingForSelection IS resumable: video + candidates are on disk.
            if st not in ("Completed", "Failed", "Cancelled", "WaitingForSelection"):
                st = "Failed"
            tasks_progress[name] = {
                "status":     st,
                "progress":   state.get("progress", 0),
                "logs":       state.get("logs", []),
                "results":    state.get("results", []),
                "candidates": state.get("candidates", []),
                "all_words":  state.get("all_words", []),
            }
            restored += 1
        except Exception as e:
            print(f"[startup] failed to restore {name}: {e}")
    if restored:
        print(f"[startup] restored {restored} job(s) from disk")


@app.on_event("startup")
def _on_startup():
    restore_tasks_from_disk()

def timestamp_to_seconds(ts: str) -> float:
    ts = ts.strip()
    parts = ts.split(':')
    try:
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        elif len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        else:
            return float(parts[0])
    except ValueError:
        return 0.0

async def update_task(task_id: str, status: str, progress: int, log_line: str, result_clips: List = None):
    if task_id in tasks_progress:
        if tasks_progress[task_id].get("status") == "Cancelled":
            tasks_progress[task_id]["logs"].append(log_line)
            return
        tasks_progress[task_id]["status"] = status
        tasks_progress[task_id]["progress"] = progress
        tasks_progress[task_id]["logs"].append(log_line)
        if result_clips is not None:
            tasks_progress[task_id]["results"] = result_clips
        print(f"[{task_id}] {progress}%: {log_line}")


async def transcribe_with_groq(audio_path: str, groq_api_key: str, task_id: str):
    """
    Transcribe via Groq Whisper using segment granularity (most reliable).
    Word timestamps are approximated by evenly distributing each segment's
    time window across its words — accurate enough for animated captions.
    Returns: (transcript_text: str, all_words: list[dict])
    """
    url     = "https://api.groq.com/openai/v1/audio/transcriptions"
    headers = {"Authorization": f"Bearer {groq_api_key}"}
    CHUNK_SECONDS = 600

    def fmt_time(t: float) -> str:
        m, s = int(t) // 60, int(t) % 60
        return f"{m:02d}:{s:02d}"

    check_cancelled(task_id)

    dur_proc = await asyncio.create_subprocess_exec(
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", audio_path,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    register_process(task_id, dur_proc)
    try:
        stdout, _ = await dur_proc.communicate()
    finally:
        unregister_process(task_id, dur_proc)

    check_cancelled(task_id)
    total_dur = float(stdout.strip() or "0")

    chunk_starts: list = list(range(0, max(1, int(total_dur)), CHUNK_SECONDS))
    all_lines: list   = []
    all_words: list   = []
    last_http_error: str = ""

    for chunk_idx, chunk_start in enumerate(chunk_starts):
        check_cancelled(task_id)
        chunk_path = os.path.join(TMP_DIR, f"chunk_{uuid.uuid4().hex[:8]}.mp3")
        try:
            chunk_proc = await asyncio.create_subprocess_exec(
                "ffmpeg", "-y",
                "-ss", str(chunk_start), "-t", str(CHUNK_SECONDS),
                "-i", audio_path,
                "-acodec", "libmp3lame", "-ar", "16000", "-ac", "1", "-q:a", "7",
                chunk_path,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            register_process(task_id, chunk_proc)
            try:
                await chunk_proc.wait()
            finally:
                unregister_process(task_id, chunk_proc)

            check_cancelled(task_id)

            if not os.path.exists(chunk_path):
                continue

            # Read into memory so the multipart body is an in-memory bytes
            # stream (httpx 0.28+ rejects sync file handles inside AsyncClient).
            with open(chunk_path, "rb") as f:
                file_bytes = f.read()
            files = {"file": (os.path.basename(chunk_path), file_bytes, "audio/mp3")}
            # Request BOTH word- and segment-level timestamps. Words drive
            # karaoke caption sync; segments give human-readable transcript
            # blocks for the AI analyzer prompt. List value ⇒ repeated form key.
            data = {
                "model": "whisper-large-v3",
                "response_format": "verbose_json",
                "timestamp_granularities[]": ["word", "segment"],
            }
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(url, headers=headers, files=files, data=data)

            check_cancelled(task_id)

            if resp.status_code != 200:
                last_http_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                print(f"Groq chunk {chunk_idx} error {last_http_error}")
                continue

            body = resp.json()
            segments = body.get("segments") or []
            for seg in segments:
                seg_start = (seg.get("start") or 0.0) + chunk_start
                seg_end   = (seg.get("end")   or 0.0) + chunk_start
                seg_text  = (seg.get("text")  or "").strip()
                if not seg_text:
                    continue
                all_lines.append(f"[{fmt_time(seg_start)} - {fmt_time(seg_end)}] {seg_text}")

            # Use Whisper's REAL word timestamps when available — much tighter
            # caption sync than evenly distributing across segments.
            words = body.get("words") or []
            if words:
                for w in words:
                    w_text = (w.get("word") or "").strip()
                    w_start = w.get("start")
                    w_end = w.get("end")
                    if not w_text or w_start is None or w_end is None:
                        continue
                    all_words.append({
                        "word": w_text,
                        "start": float(w_start) + chunk_start,
                        "end": float(w_end) + chunk_start,
                    })
            else:
                # Fallback: API didn't return word-level. Distribute evenly per segment.
                for seg in segments:
                    seg_start = (seg.get("start") or 0.0) + chunk_start
                    seg_end   = (seg.get("end")   or 0.0) + chunk_start
                    seg_words = (seg.get("text") or "").strip().split()
                    if seg_words:
                        dur_per_word = max(0.05, (seg_end - seg_start) / len(seg_words))
                        for i, w in enumerate(seg_words):
                            ws = seg_start + i * dur_per_word
                            all_words.append({"word": w, "start": ws, "end": ws + dur_per_word})
        finally:
            if os.path.exists(chunk_path):
                os.remove(chunk_path)

    if not all_lines and last_http_error:
        # Surface API error to caller rather than the misleading "empty transcript"
        raise Exception(f"Groq Whisper API rejected all chunks. {last_http_error}")
    return "\n".join(all_lines), all_words

async def tts_with_gemini(text: str, api_key: str, voice_name: str = "kore") -> bytes:
    """
    Generate TTS audio via Gemini 2.5 Flash TTS.
    Returns raw PCM bytes (s16le, 24000 Hz, mono).
    """
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash-preview-tts:generateContent?key={api_key}"
    )
    payload = {
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": voice_name}
                }
            }
        }
    }
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(url, json=payload,
                                 headers={"Content-Type": "application/json"})
    if resp.status_code != 200:
        raise Exception(f"Gemini TTS {resp.status_code}: {resp.text[:300]}")
    parts = resp.json()["candidates"][0]["content"]["parts"]
    return base64.b64decode(parts[0]["inlineData"]["data"])


async def tts_with_elevenlabs(text: str, api_key: str, voice_id: str) -> bytes:
    """
    Generate TTS audio via ElevenLabs API.
    Returns raw MP3 bytes.
    """
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    headers = {
        "xi-api-key": api_key,
        "Content-Type": "application/json",
        "accept": "audio/mpeg"
    }
    payload = {
        "text": text,
        "model_id": "eleven_multilingual_v2",
        "voice_settings": {
            "stability": 0.5,
            "similarity_boost": 0.75
        }
    }
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(url, json=payload, headers=headers)
        
    if resp.status_code != 200:
        raise Exception(f"ElevenLabs TTS {resp.status_code}: {resp.text[:300]}")
        
    return resp.content


# ── Piper TTS (Local, Free, ID + EN) ───────────────────────────────────────
PIPER_VOICES_DIR = os.path.join(BASE_DIR, "voices")
_PIPER_VOICE_CACHE = {}

def _piper_voice_paths(voice_id: str):
    onnx = os.path.join(PIPER_VOICES_DIR, f"{voice_id}.onnx")
    cfg  = os.path.join(PIPER_VOICES_DIR, f"{voice_id}.onnx.json")
    return onnx, cfg

def _piper_voice_url_base(voice_id: str) -> str:
    """voice_id like 'id_ID-news_tts-medium' → HF directory URL."""
    parts = voice_id.split("-")
    if len(parts) != 3:
        raise ValueError(f"Invalid piper voice id: {voice_id}")
    locale, name, quality = parts
    lang = locale.split("_")[0]
    return f"https://huggingface.co/rhasspy/piper-voices/resolve/main/{lang}/{locale}/{name}/{quality}"

async def ensure_piper_voice(voice_id: str):
    """Download Piper ONNX + JSON config on first use; cached on disk afterwards."""
    onnx_path, cfg_path = _piper_voice_paths(voice_id)
    if os.path.exists(onnx_path) and os.path.exists(cfg_path):
        return onnx_path, cfg_path
    os.makedirs(PIPER_VOICES_DIR, exist_ok=True)
    base = _piper_voice_url_base(voice_id)
    async with httpx.AsyncClient(timeout=300.0, follow_redirects=True) as client:
        for url, dest in [(f"{base}/{voice_id}.onnx", onnx_path),
                          (f"{base}/{voice_id}.onnx.json", cfg_path)]:
            if os.path.exists(dest):
                continue
            r = await client.get(url)
            r.raise_for_status()
            with open(dest, "wb") as f:
                f.write(r.content)
    return onnx_path, cfg_path

async def tts_with_piper(text: str, voice_id: str = "id_ID-news_tts-medium",
                         use_cuda: bool = False) -> bytes:
    """
    Generate TTS via Piper (local ONNX inference). Returns WAV bytes.
    Auto-downloads ~25-60MB voice file once, then runs fully offline.
    Voice ids follow Piper convention: `<locale>-<name>-<quality>`.
    """
    onnx_path, cfg_path = await ensure_piper_voice(voice_id)

    if voice_id not in _PIPER_VOICE_CACHE:
        from piper import PiperVoice
        _PIPER_VOICE_CACHE[voice_id] = await asyncio.to_thread(
            PiperVoice.load, onnx_path, cfg_path, use_cuda
        )
    voice = _PIPER_VOICE_CACHE[voice_id]

    def _synth():
        import wave, io
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)  # int16
            wav.setframerate(voice.config.sample_rate)
            for chunk in voice.synthesize(text):
                wav.writeframes(chunk.audio_int16_bytes)
        buf.seek(0)
        return buf.read()

    audio = await asyncio.to_thread(_synth)
    if not audio:
        raise RuntimeError(f"Piper returned empty audio for voice '{voice_id}'")
    return audio


async def tts_with_edge(text: str, voice: str = "id-ID-ArdiNeural") -> bytes:
    """
    Generate TTS audio via Microsoft Edge TTS (free, no API key).
    Returns MP3 bytes ready to save and use with FFmpeg.

    Best Indonesian voices:
      id-ID-ArdiNeural   — Male, natural & clear (recommended)
      id-ID-GadisNeural  — Female, warm & natural

    Best English voices:
      en-US-AndrewNeural — Male, very natural (top-rated)
      en-US-EmmaNeural   — Female, very natural (top-rated)
      en-GB-RyanNeural   — British Male, clear
      en-US-BrianNeural  — Male, deep & professional
    """
    import edge_tts
    import io

    communicate = edge_tts.Communicate(text, voice)
    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    buf.seek(0)
    data = buf.read()
    if not data:
        raise RuntimeError(f"Edge TTS returned empty audio for voice '{voice}'")
    return data


def build_analysis_prompt(transcript: str, clip_count: int = 3, language: str = "id") -> str:
    """Single source of truth for the highlight-analysis prompt (shared by the
    OpenRouter and Gemini paths). Produces a spoken HOOK for the intro card and
    a spoken CONCLUSION for the outro card — the two TTS lines that bracket the
    original-audio clip."""
    if language == "id":
        lang_instruction = "Indonesian"
        style = (
            "GAYA BAHASA (WAJIB): Semua teks berbahasa Indonesia yang SANTAI & GAUL "
            "ala kreator TikTok/Shorts anak muda. Pakai sapaan akrab ('lo/gue' atau "
            "'kalian'), kalimat pendek, energik, dan natural diucapkan. Hindari bahasa "
            "formal/kaku/baku berita. Tetap jelas dan JUJUR — dilarang clickbait bohong.\n\n"
        )
    else:
        lang_instruction = "English"
        style = ""

    return (
        "You are a professional short-form video editor and viral growth specialist.\n"
        "Below is the video transcript (with timestamps) for analysis:\n\n"
        f"{transcript}\n\n"
        f"Find the TOP {clip_count} most engaging, mind-blowing, or highly informative segments that would make "
        "excellent 9:16 vertical short-form videos (TikTok / Reels / YouTube Shorts).\n\n"
        + style +
        "CRITICAL INSTRUCTIONS FOR HIGHLIGHT CLIPS:\n"
        "1. PRIORITIZE SUBSTANCE OVER BANTER: Focus on core intellectual topics, mind-bending concepts, "
        "academic/business insights, and real facts or stories. Avoid casual joking, off-topic banter, or setup talk.\n"
        "2. CAPTURE COMPLETE COHERENT THOUGHTS: Each clip must be self-contained. Start where the idea hooks the "
        "viewer; end where the thought fully wraps up — never mid-sentence.\n"
        "3. VIRAL VALUE: Pick segments that reveal something shocking, deeply interesting, or counter-intuitive.\n\n"
        f"For each segment provide the following (all text fields in {lang_instruction}):\n"
        f"1. title — a short punchy on-screen title (max 7 words). SHOWN AS TEXT ONLY, not spoken.\n"
        "2. intro_hook — THE SPOKEN HOOK for the first 3 seconds (voiceover on the frozen intro card). "
        "ONE punchy sentence, MAX 14 words, built to STOP THE SCROLL with a curiosity gap or bold claim. "
        "It must NOT just repeat the title. This is THE most important field for retention. "
        "Example vibe: 'Ternyata selama ini kita salah total soal ini...'\n"
        "3. description — short analysis of why it goes viral.\n"
        "4. start_time (MM:SS).\n"
        "5. end_time (MM:SS).\n"
        "6. hook_script — THE SPOKEN CONCLUSION at the very end (voiceover on the frozen outro card). "
        "Max 2 sentences, UNDER 20 words (spoken under 10 seconds): land a satisfying payoff, takeaway, or punchline.\n"
        "7. clip_intro — on-screen intro label (≤10 words). Example: 'Joe Rogan | Dr. Andrew Huberman'.\n"
        "8. social_caption — full social caption with engaging copy and trending hashtags.\n"
        "9. virality_score — predicted 1-100.\n\n"
        "IMPORTANT: Each clip must be 30-90 seconds long.\n\n"
        "Reply ONLY with pure JSON — no markdown, no explanation — matching this schema exactly:\n"
        "{\n"
        "  \"clips\": [\n"
        "    {\n"
        "      \"title\": \"string\",\n"
        "      \"intro_hook\": \"string\",\n"
        "      \"description\": \"string\",\n"
        "      \"start_time\": \"MM:SS\",\n"
        "      \"end_time\": \"MM:SS\",\n"
        "      \"hook_script\": \"string\",\n"
        "      \"clip_intro\": \"string\",\n"
        "      \"social_caption\": \"string\",\n"
        "      \"virality_score\": 85\n"
        "    }\n"
        "  ]\n"
        "}"
    )


async def analyze_with_openrouter(transcript: str, openrouter_api_key: str, clip_count: int = 3, language: str = "id") -> list:
    """Send transcript to OpenRouter with best available model and get highlight clips."""

    prompt = build_analysis_prompt(transcript, clip_count, language)

    payload = {
        "model": OPENROUTER_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {"type": "json_object"},
        "temperature": 0.7,
    }
    
    headers = {
        "Authorization": f"Bearer {openrouter_api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://103.150.197.225:8080",
        "X-Title": "AI Auto Clipper Studio"
    }
    
    async with httpx.AsyncClient(timeout=180.0) as client:
        resp = await client.post(
            "https://openrouter.ai/api/v1/chat/completions",
            json=payload,
            headers=headers
        )
    
    if resp.status_code != 200:
        raise Exception(f"OpenRouter API error {resp.status_code}: {resp.text}")
    
    result = resp.json()
    content = result["choices"][0]["message"]["content"]
    
    parsed = json.loads(content)
    return parsed.get("clips", [])


async def analyze_with_gemini_direct(transcript: str, gemini_api_key: str, clip_count: int = 3, language: str = "id") -> list:
    """Send transcript directly to Google Gemini API and get highlight clips."""

    prompt = build_analysis_prompt(transcript, clip_count, language)

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.7
        }
    }

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent?key={gemini_api_key}"
    
    async with httpx.AsyncClient(timeout=180.0) as client:
        resp = await client.post(url, json=payload, headers={"Content-Type": "application/json"})
        
        if resp.status_code != 200:
            # Fallback 1: gemini-1.5-pro
            fallback_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-pro:generateContent?key={gemini_api_key}"
            resp = await client.post(fallback_url, json=payload, headers={"Content-Type": "application/json"})
            
            if resp.status_code != 200:
                # Fallback 2: gemini-2.5-flash
                flash_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gemini_api_key}"
                resp = await client.post(flash_url, json=payload, headers={"Content-Type": "application/json"})
                
                if resp.status_code != 200:
                    raise Exception(f"Gemini API error {resp.status_code}: {resp.text}")

    result = resp.json()
    content = result["candidates"][0]["content"]["parts"][0]["text"]
    parsed = json.loads(content)
    return parsed.get("clips", [])

async def run_analysis_pipeline(task_id: str, req: GenerateRequest):
    job_dir = os.path.join(STATIC_DIR, task_id)
    os.makedirs(job_dir, exist_ok=True)

    input_video_path = os.path.join(job_dir, "input_video.mp4")
    extracted_audio_path = os.path.join(job_dir, "extracted_audio.mp3")
    cookies_path = os.path.join(job_dir, "cookies.txt")

    try:
        check_cancelled(task_id)

        # ── Step 1: Download YouTube Video ──────────────────────────────────
        await update_task(task_id, "Downloading Video", 5, "Starting YouTube download...")

        # Locate yt-dlp: prefer project venv (cross-platform), fall back to PATH
        if os.name == "nt":
            ytdlp_path = os.path.join(BASE_DIR, "venv", "Scripts", "yt-dlp.exe")
        else:
            ytdlp_path = os.path.join(BASE_DIR, "venv", "bin", "yt-dlp")
        if not os.path.exists(ytdlp_path):
            ytdlp_path = shutil.which("yt-dlp") or "yt-dlp"

        # Node.js (used by yt-dlp --js-runtimes when available)
        node_path = shutil.which("node") or ""

        base_args = [
            ytdlp_path,
            "--merge-output-format", "mp4",
            "-o", input_video_path,
        ]
        if node_path:
            base_args += ["--js-runtimes", f"node:{node_path}"]
            # YouTube DASH formats now require solving an obfuscated `nsig` JS
            # challenge. yt-dlp ships the solver ("EJS") as a separately-fetched
            # remote component that is OFF by default; without it every video/
            # audio format is skipped and only storyboard images remain
            # ("Requested format is not available"). This downloads the solver
            # lib from GitHub once, then caches it. Requires a JS runtime (node).
            base_args += ["--remote-components", "ejs:github"]

        if req.youtube_cookies and req.youtube_cookies.strip():
            with open(cookies_path, "w") as f:
                f.write(req.youtube_cookies)
            base_args += ["--cookies", cookies_path]

        # Attempt 1: best video ≤720p + best audio
        stderr2 = None
        dl_cmd = base_args + ["-f", "bestvideo[height<=720]+bestaudio/best[height<=720]/best", req.youtube_url]
        
        check_cancelled(task_id)
        dl_proc = await asyncio.create_subprocess_exec(
            *dl_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
        )
        register_process(task_id, dl_proc)
        try:
            _, stderr1 = await dl_proc.communicate()
        finally:
            unregister_process(task_id, dl_proc)

        check_cancelled(task_id)

        if not os.path.exists(input_video_path):
            # Attempt 2: just "best" — no format constraints at all
            err_msg = stderr1.decode(errors="ignore")[-300:] if stderr1 else ""
            await update_task(task_id, "Downloading Video", 7,
                f"Format 1 failed ({err_msg.strip()[-120:]}). Trying fallback format...")
            dl_cmd2 = base_args + ["-f", "best", req.youtube_url]
            
            check_cancelled(task_id)
            dl_proc2 = await asyncio.create_subprocess_exec(
                *dl_cmd2, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
            )
            register_process(task_id, dl_proc2)
            try:
                _, stderr2 = await dl_proc2.communicate()
            finally:
                unregister_process(task_id, dl_proc2)

        check_cancelled(task_id)

        if not os.path.exists(input_video_path):
            err = (stderr2.decode(errors="ignore")[-400:] if stderr2 else "unknown error")
            raise Exception(f"Download failed after 2 attempts. Last error: {err}")

        await update_task(task_id, "Extracting Audio", 20, "Video downloaded ✓. Extracting audio for transcription...")

        # ── Step 2: Extract compressed mono audio for Groq Whisper ──────────
        check_cancelled(task_id)
        ext_proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-y",
            "-i", input_video_path,
            "-vn",
            "-acodec", "libmp3lame",
            "-ar", "16000",   # 16kHz is ideal for Whisper
            "-ac", "1",
            "-q:a", "7",
            extracted_audio_path,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        register_process(task_id, ext_proc)
        try:
            await ext_proc.wait()
        finally:
            unregister_process(task_id, ext_proc)

        check_cancelled(task_id)

        if not os.path.exists(extracted_audio_path):
            raise Exception("Failed to extract audio from the downloaded video.")

        # ── Step 3: Transcribe with Groq Whisper ────────────────────────────
        await update_task(task_id, "Transcribing Audio", 35, "Transcribing audio via Groq Whisper Large-v3 (ultra-fast, word-level)...")

        transcript, all_words = await transcribe_with_groq(extracted_audio_path, req.groq_api_key, task_id)

        check_cancelled(task_id)

        if not transcript:
            raise Exception("Groq Whisper returned an empty transcript. The video may have no speech.")

        word_count = len(all_words) if all_words else len(transcript.split())

        # ── Step 4: Analyze and get 10 highlight clips ───────────────────────────
        # Always request 10 candidates from the AI to give the user a good selection
        clip_count = 10
        if req.openrouter_api_key and req.openrouter_api_key.strip():
            await update_task(task_id, "Analyzing with AI", 50,
                f"Transcript ready ({word_count} words). Analyzing with OpenRouter ({OPENROUTER_MODEL})...")
            try:
                clips = await analyze_with_openrouter(transcript, req.openrouter_api_key, clip_count, req.language)
            except Exception as ore:
                if req.gemini_api_key and req.gemini_api_key.strip():
                    await update_task(task_id, "Analyzing with AI", 52,
                        f"OpenRouter analysis failed: {ore}. Falling back to Gemini API directly...")
                    clips = await analyze_with_gemini_direct(transcript, req.gemini_api_key, clip_count, req.language)
                else:
                    raise ore
        elif req.gemini_api_key and req.gemini_api_key.strip():
            await update_task(task_id, "Analyzing with AI", 50,
                f"Transcript ready ({word_count} words). Analyzing with Gemini API directly...")
            clips = await analyze_with_gemini_direct(transcript, req.gemini_api_key, clip_count, req.language)
        else:
            raise Exception("Neither OpenRouter API Key nor Gemini API Key was provided.")

        check_cancelled(task_id)

        if not clips:
            raise Exception("AI did not identify any qualifying highlight clips.")

        # Save state in memory for selection step
        tasks_progress[task_id]["candidates"] = clips
        tasks_progress[task_id]["all_words"] = all_words

        await update_task(task_id, "WaitingForSelection", 55,
            f"AI found {len(clips)} viral highlight candidates! Please choose which videos to render in the UI.")
        save_task_state(task_id)  # survive restart: candidates + words on disk

    except Exception as e:
        # Cleanup on failure
        import traceback
        tb = traceback.format_exc()
        print(f"[{task_id}] ANALYSIS FAILED:\n{tb}")
        for p in [input_video_path, extracted_audio_path, cookies_path]:
            if os.path.exists(p):
                try: os.remove(p)
                except: pass
        if tasks_progress.get(task_id, {}).get("status") == "Cancelled":
            await update_task(task_id, "Cancelled", 100, "Task cancelled.")
        else:
            err_repr = f"{type(e).__name__}: {e}" if str(e) else f"{type(e).__name__} (empty message)"
            await update_task(task_id, "Failed", 100, f"Error occurred during analysis: {err_repr}")
        save_task_state(task_id)


async def run_rendering_pipeline(task_id: str, selected_indices: list, req: GenerateRequest):
    job_dir = os.path.join(STATIC_DIR, task_id)
    input_video_path = os.path.join(job_dir, "input_video.mp4")
    extracted_audio_path = os.path.join(job_dir, "extracted_audio.mp3")
    cookies_path = os.path.join(job_dir, "cookies.txt")

    try:
        check_cancelled(task_id)
        
        # Load pre-saved candidates and word timestamps
        candidates = tasks_progress[task_id].get("candidates", [])
        all_words = tasks_progress[task_id].get("all_words", [])

        if not candidates:
            raise Exception("No candidate clips found in task cache.")

        # Filter candidates based on selected indices
        clips_to_render = []
        for idx in selected_indices:
            if 0 <= idx < len(candidates):
                clips_to_render.append((idx, candidates[idx]))

        if not clips_to_render:
            raise Exception("No valid candidate indices were selected.")

        num_clips = len(clips_to_render)
        await update_task(task_id, "Processing Clips", 60,
            f"Starting render pipeline for {num_clips} selected clips...")

        result_clips = []
        completed = 0
        # Cap concurrent clips: the RTX-class NVENC session limit is ~3, and
        # each clip already saturates CPU (face tracking) + GPU (encode), so 3
        # in flight is the sweet spot. Higher just thrashes.
        MAX_PARALLEL = 3
        render_sem = asyncio.Semaphore(MAX_PARALLEL)

        def cur_prog():
            # Progress reflects clips finished (parallel ⇒ not strictly ordered)
            return 60 + int((completed / num_clips) * 38)

        # ── Step 5: Per-clip: TTS + Reframe ─────────────────────────────────
        # Each clip is an independent coroutine; render_sem bounds how many run
        # at once. TTS awaits + reframe (in a worker thread) overlap across clips.
        async def render_clip(render_idx, orig_idx, clip):
            nonlocal completed
            check_cancelled(task_id)
            clip_title      = clip.get("title", f"Clip {orig_idx + 1}")
            clip_intro_text = clip.get("clip_intro", "")
            start_str       = clip.get("start_time", "00:00")
            end_str         = clip.get("end_time", "00:30")
            hook_text       = clip.get("hook_script", "")
            
            # Progress reflects overall completion (clips run concurrently)
            base_prog = cur_prog()

            # Intro TTS speaks the strong HOOK (falls back to the title for
            # older candidates that predate the intro_hook field). The title bar
            # still shows `clip_title`.
            intro_voice_text = (clip.get("intro_hook") or "").strip() or clip_title

            start_sec = timestamp_to_seconds(start_str)
            end_sec   = timestamp_to_seconds(end_str)
            clip_filename    = f"clip_{orig_idx + 1}.mp4"
            clip_output_path = os.path.join(job_dir, clip_filename)
            intro_audio_path = None
            outro_audio_path = None

            # --- 5a. TTS Voiceover via Gemini, ElevenLabs, or Edge ------------
            tts_engine = req.tts_engine or "gemini"
            # Legacy alias: "kokoro" UI value now maps to local Piper TTS
            if tts_engine == "kokoro":
                tts_engine = "piper"
            
            if tts_engine == "elevenlabs" and req.elevenlabs_api_key:
                voice_name = req.voice_id or "pNInz6obpgDQGcFmaJgB"
                
                # Intro Voiceover (reads clip_title)
                if intro_voice_text:
                    await update_task(task_id, "Generating Voiceover", base_prog,
                        f"[Clip {orig_idx+1}] Generating ElevenLabs TTS Hook ({voice_name}): \"{intro_voice_text}\"")
                    try:
                        mp3_bytes = await tts_with_elevenlabs(intro_voice_text, req.elevenlabs_api_key, voice_name)
                        check_cancelled(task_id)
                        intro_audio_path = os.path.join(job_dir, f"intro_{orig_idx+1}.mp3")
                        with open(intro_audio_path, "wb") as f:
                            f.write(mp3_bytes)
                    except Exception as te:
                        await update_task(task_id, "Generating Voiceover", base_prog,
                            f"[Clip {orig_idx+1}] Intro ElevenLabs TTS failed: {te}")
                        intro_audio_path = None

                # Outro Voiceover (reads hook_text)
                if hook_text:
                    await update_task(task_id, "Generating Voiceover", base_prog + 1,
                        f"[Clip {orig_idx+1}] Generating ElevenLabs TTS Outro ({voice_name}): \"{hook_text[:55]}...\"")
                    try:
                        mp3_bytes = await tts_with_elevenlabs(hook_text, req.elevenlabs_api_key, voice_name)
                        check_cancelled(task_id)
                        outro_audio_path = os.path.join(job_dir, f"outro_{orig_idx+1}.mp3")
                        with open(outro_audio_path, "wb") as f:
                            f.write(mp3_bytes)
                    except Exception as te:
                        await update_task(task_id, "Generating Voiceover", base_prog,
                            f"[Clip {orig_idx+1}] Outro ElevenLabs TTS failed: {te}")
                        outro_audio_path = None
                        
            elif tts_engine == "gemini" and req.gemini_api_key:
                voice_name = (req.voice_id or "kore").lower()
                
                # Intro Voiceover (reads clip_title)
                if intro_voice_text:
                    await update_task(task_id, "Generating Voiceover", base_prog,
                        f"[Clip {orig_idx+1}] Generating Gemini TTS Hook ({voice_name}): \"{intro_voice_text}\"")
                    try:
                        pcm_bytes = await tts_with_gemini(intro_voice_text, req.gemini_api_key, voice_name)
                        check_cancelled(task_id)
                        pcm_path  = os.path.join(job_dir, f"intro_{orig_idx+1}.pcm")
                        intro_audio_path = os.path.join(job_dir, f"intro_{orig_idx+1}.mp3")
                        with open(pcm_path, "wb") as f:
                            f.write(pcm_bytes)
                        
                        tts_proc = await asyncio.create_subprocess_exec(
                            "ffmpeg", "-y",
                            "-f", "s16le", "-ar", "24000", "-ac", "1",
                            "-i", pcm_path, intro_audio_path,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                        )
                        register_process(task_id, tts_proc)
                        try:
                            await tts_proc.wait()
                        finally:
                            unregister_process(task_id, tts_proc)

                        check_cancelled(task_id)

                        if os.path.exists(pcm_path):
                            os.remove(pcm_path)
                        if not os.path.exists(intro_audio_path):
                            intro_audio_path = None
                    except Exception as te:
                        await update_task(task_id, "Generating Voiceover", base_prog,
                            f"[Clip {orig_idx+1}] Intro TTS failed: {te}")
                        intro_audio_path = None

                # Outro Voiceover (reads hook_text)
                if hook_text:
                    await update_task(task_id, "Generating Voiceover", base_prog + 1,
                        f"[Clip {orig_idx+1}] Generating Gemini TTS Outro ({voice_name}): \"{hook_text[:55]}...\"")
                    try:
                        pcm_bytes = await tts_with_gemini(hook_text, req.gemini_api_key, voice_name)
                        check_cancelled(task_id)
                        pcm_path  = os.path.join(job_dir, f"outro_{orig_idx+1}.pcm")
                        outro_audio_path = os.path.join(job_dir, f"outro_{orig_idx+1}.mp3")
                        with open(pcm_path, "wb") as f:
                            f.write(pcm_bytes)
                        
                        tts_proc = await asyncio.create_subprocess_exec(
                            "ffmpeg", "-y",
                            "-f", "s16le", "-ar", "24000", "-ac", "1",
                            "-i", pcm_path, outro_audio_path,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                        )
                        register_process(task_id, tts_proc)
                        try:
                            await tts_proc.wait()
                        finally:
                            unregister_process(task_id, tts_proc)

                        check_cancelled(task_id)

                        if os.path.exists(pcm_path):
                            os.remove(pcm_path)
                        if not os.path.exists(outro_audio_path):
                            outro_audio_path = None
                    except Exception as te:
                        await update_task(task_id, "Generating Voiceover", base_prog,
                            f"[Clip {orig_idx+1}] Outro TTS failed: {te}")
                        outro_audio_path = None

            elif tts_engine == "piper":
                # Local ONNX inference — no API key, no internet (after voice download)
                voice_name = req.voice_id or "id_ID-news_tts-medium"

                # Intro Voiceover
                if intro_voice_text:
                    await update_task(task_id, "Generating Voiceover", base_prog,
                        f"[Clip {orig_idx+1}] Generating Piper TTS Hook ({voice_name}): \"{intro_voice_text}\"")
                    try:
                        wav_bytes = await tts_with_piper(intro_voice_text, voice_id=voice_name)
                        check_cancelled(task_id)
                        intro_audio_path = os.path.join(job_dir, f"intro_{orig_idx+1}.wav")
                        with open(intro_audio_path, "wb") as f:
                            f.write(wav_bytes)
                        if not os.path.exists(intro_audio_path):
                            intro_audio_path = None
                    except Exception as te:
                        await update_task(task_id, "Generating Voiceover", base_prog,
                            f"[Clip {orig_idx+1}] Intro Piper TTS failed: {te}")
                        intro_audio_path = None

                # Outro Voiceover
                if hook_text:
                    await update_task(task_id, "Generating Voiceover", base_prog + 1,
                        f"[Clip {orig_idx+1}] Generating Piper TTS Outro ({voice_name}): \"{hook_text[:55]}...\"")
                    try:
                        wav_bytes = await tts_with_piper(hook_text, voice_id=voice_name)
                        check_cancelled(task_id)
                        outro_audio_path = os.path.join(job_dir, f"outro_{orig_idx+1}.wav")
                        with open(outro_audio_path, "wb") as f:
                            f.write(wav_bytes)
                        if not os.path.exists(outro_audio_path):
                            outro_audio_path = None
                    except Exception as te:
                        await update_task(task_id, "Generating Voiceover", base_prog,
                            f"[Clip {orig_idx+1}] Outro Piper TTS failed: {te}")
                        outro_audio_path = None

            elif tts_engine == "edge":
                # Free online Edge TTS — no API key needed
                voice_name = req.voice_id or "id-ID-ArdiNeural"

                # Intro Voiceover
                if intro_voice_text:
                    await update_task(task_id, "Generating Voiceover", base_prog,
                        f"[Clip {orig_idx+1}] Generating Edge TTS Hook ({voice_name}): \"{intro_voice_text}\"")
                    try:
                        mp3_bytes = await tts_with_edge(intro_voice_text, voice=voice_name)
                        check_cancelled(task_id)
                        intro_audio_path = os.path.join(job_dir, f"intro_{orig_idx+1}.mp3")
                        with open(intro_audio_path, "wb") as f:
                            f.write(mp3_bytes)
                        if not os.path.exists(intro_audio_path):
                            intro_audio_path = None
                    except Exception as te:
                        await update_task(task_id, "Generating Voiceover", base_prog,
                            f"[Clip {orig_idx+1}] Intro Edge TTS failed: {te}")
                        intro_audio_path = None

                # Outro Voiceover
                if hook_text:
                    await update_task(task_id, "Generating Voiceover", base_prog + 1,
                        f"[Clip {orig_idx+1}] Generating Edge TTS Outro ({voice_name}): \"{hook_text[:55]}...\"")
                    try:
                        mp3_bytes = await tts_with_edge(hook_text, voice=voice_name)
                        check_cancelled(task_id)
                        outro_audio_path = os.path.join(job_dir, f"outro_{orig_idx+1}.mp3")
                        with open(outro_audio_path, "wb") as f:
                            f.write(mp3_bytes)
                        if not os.path.exists(outro_audio_path):
                            outro_audio_path = None
                    except Exception as te:
                        await update_task(task_id, "Generating Voiceover", base_prog,
                            f"[Clip {orig_idx+1}] Outro Edge TTS failed: {te}")
                        outro_audio_path = None

            # --- 5b. Face-Detect Auto-Reframe + Subtitles + Audio Duck ------
            # Filter word timestamps to only those within this clip's range
            clip_words = [
                w for w in all_words
                if w["start"] >= start_sec - 0.5 and w["end"] <= end_sec + 0.5
            ] if all_words else []

            check_cancelled(task_id)
            await update_task(task_id, "Reframing Video", base_prog + 2,
                f"[Clip {orig_idx+1}] Face-tracking & reframing {start_str}→{end_str} "
                f"({len(clip_words)} caption words)...")
            try:
                await asyncio.to_thread(
                    reframe_video_clip,
                    input_path=input_video_path,
                    output_path=clip_output_path,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    target_width=720,
                    target_height=1280,
                    intro_audio_path=intro_audio_path,
                    outro_audio_path=outro_audio_path,
                    subtitle_words=clip_words if clip_words else None,
                    clip_title=clip_title,
                    clip_intro=clip_intro_text,
                    caption_style=req.caption_style or "word",
                    check_cancelled=lambda: tasks_progress.get(task_id, {}).get("status") == "Cancelled",
                    register_proc=lambda p: register_process(task_id, p),
                    unregister_proc=lambda p: unregister_process(task_id, p)
                )

                check_cancelled(task_id)

                if os.path.exists(clip_output_path):
                    result_clips.append({
                        "id": orig_idx + 1,
                        "title": clip_title,
                        "description": clip.get("description", ""),
                        "start_time": start_str,
                        "end_time": end_str,
                        "social_caption": clip.get("social_caption", ""),
                        "virality_score": clip.get("virality_score", 50),
                        "hook_script": hook_text,
                        "url": f"/static/{task_id}/{clip_filename}"
                    })
                    completed += 1
                    await update_task(task_id, "Reframing Video", cur_prog(),
                        f"[Clip {orig_idx+1}] Rendered successfully ✓ ({completed}/{num_clips})")
                else:
                    await update_task(task_id, "Reframing Video", cur_prog(),
                        f"[Clip {orig_idx+1}] Render produced no output file.")
            except Exception as re_err:
                await update_task(task_id, "Reframing Video", base_prog + 3,
                    f"[Clip {orig_idx+1}] Reframe error: {re_err}")
                if str(re_err) == "Task cancelled by user.":
                    raise

            # Cleanup hook audio
            for p in [intro_audio_path, outro_audio_path]:
                if p and os.path.exists(p):
                    try: os.remove(p)
                    except: pass

        # Dispatch all clips concurrently, bounded by render_sem.
        async def _guarded(render_idx, orig_idx, clip):
            async with render_sem:
                await render_clip(render_idx, orig_idx, clip)

        await asyncio.gather(*[
            _guarded(render_idx, orig_idx, clip)
            for render_idx, (orig_idx, clip) in enumerate(clips_to_render)
        ])

        # Cleanup source assets
        for p in [input_video_path, extracted_audio_path, cookies_path]:
            if os.path.exists(p):
                try: os.remove(p)
                except: pass

        await update_task(task_id, "Completed", 100,
            f"Done! {len(result_clips)}/{num_clips} clips rendered.", result_clips)
        save_task_state(task_id)  # persist final results so they survive restart

    except Exception as e:
        for p in [input_video_path, extracted_audio_path, cookies_path]:
            if os.path.exists(p):
                try: os.remove(p)
                except: pass
        if tasks_progress.get(task_id, {}).get("status") == "Cancelled":
            await update_task(task_id, "Cancelled", 100, "Task cancelled.")
        else:
            await update_task(task_id, "Failed", 100, f"Error occurred during rendering: {e}")
        save_task_state(task_id)


# ── API Routes ─────────────────────────────────────────────────────────────

class RenderRequest(BaseModel):
    selected_indices: List[int]
    tts_engine: Optional[str] = "piper"
    voice_id: Optional[str] = "id_ID-news_tts-medium"
    elevenlabs_api_key: Optional[str] = ""
    gemini_api_key: Optional[str] = ""
    caption_style: Optional[str] = "word"

@app.post("/generate")
def start_generation(req: GenerateRequest, background_tasks: BackgroundTasks):
    task_id = str(uuid.uuid4())
    tasks_progress[task_id] = {
        "status": "Initializing",
        "progress": 0,
        "logs": ["Job queued. Worker starting..."],
        "results": []
    }
    save_keys({
        "openrouter_api_key": req.openrouter_api_key,
        "groq_api_key": req.groq_api_key,
        "gemini_api_key": req.gemini_api_key,
        "elevenlabs_api_key": req.elevenlabs_api_key,
        "youtube_cookies": req.youtube_cookies,
        "tts_engine": req.tts_engine,
        "voice_id": req.voice_id,
        "language": req.language,
        "caption_style": req.caption_style
    })
    background_tasks.add_task(run_analysis_pipeline, task_id, req)
    return {"task_id": task_id}

@app.post("/render/{task_id}")
def start_rendering(task_id: str, req: RenderRequest, background_tasks: BackgroundTasks):
    if task_id not in tasks_progress:
        raise HTTPException(status_code=404, detail="Task not found")

    tasks_progress[task_id]["status"] = "Processing Clips"
    tasks_progress[task_id]["progress"] = 60
    tasks_progress[task_id]["logs"].append("Render selection received. Preparing render pipeline...")

    # Load and merge keys config
    current_keys = load_keys()
    if req.elevenlabs_api_key:
        current_keys["elevenlabs_api_key"] = req.elevenlabs_api_key
    if req.gemini_api_key:
        current_keys["gemini_api_key"] = req.gemini_api_key
    if req.tts_engine:
        current_keys["tts_engine"] = req.tts_engine
    if req.voice_id:
        current_keys["voice_id"] = req.voice_id
    if req.caption_style:
        current_keys["caption_style"] = req.caption_style
    save_keys(current_keys)

    # Reconstruct GenerateRequest options for the render thread
    gen_req = GenerateRequest(
        youtube_url="",
        openrouter_api_key=current_keys["openrouter_api_key"],
        groq_api_key=current_keys["groq_api_key"],
        gemini_api_key=current_keys["gemini_api_key"],
        elevenlabs_api_key=current_keys["elevenlabs_api_key"],
        youtube_cookies=current_keys["youtube_cookies"],
        tts_engine=current_keys["tts_engine"],
        voice_id=current_keys["voice_id"],
        language=current_keys.get("language", "id"),
        caption_style=current_keys.get("caption_style", "word")
    )

    background_tasks.add_task(run_rendering_pipeline, task_id, req.selected_indices, gen_req)
    return {"status": "rendering_started", "task_id": task_id}

@app.get("/status/{task_id}")
async def get_status_stream(task_id: str):
    if task_id not in tasks_progress:
        raise HTTPException(status_code=404, detail="Task not found")

    async def generator():
        last = 0
        while True:
            task = tasks_progress.get(task_id)
            if not task:
                break
            logs = task["logs"]
            if len(logs) > last:
                for i in range(last, len(logs)):
                    yield f"data: {json.dumps({'status': task['status'], 'progress': task['progress'], 'log': logs[i], 'results': task['results'], 'candidates': task.get('candidates', [])})}\n\n"
                last = len(logs)
            if task["status"] in ("Completed", "Failed", "Cancelled"):
                break
            await asyncio.sleep(0.5)

    return StreamingResponse(generator(), media_type="text/event-stream")

@app.post("/cancel/{task_id}")
def cancel_task(task_id: str):
    if task_id not in tasks_progress:
        raise HTTPException(status_code=404, detail="Task not found")

    tasks_progress[task_id]["status"] = "Cancelled"
    tasks_progress[task_id]["logs"].append("Task cancelled by user.")

    if task_id in active_processes:
        procs = list(active_processes[task_id])
        for p in procs:
            try:
                p.kill()
            except Exception:
                pass
        active_processes[task_id].clear()

    return {"status": "cancelled", "task_id": task_id}

@app.get("/jobs")
def list_jobs():
    """Summaries of all known jobs (in-memory + restored from disk), for the
    history panel. Newest jobs are not time-tracked, so order is best-effort."""
    jobs = []
    for tid, t in tasks_progress.items():
        results = t.get("results", []) or []
        candidates = t.get("candidates", []) or []
        # A human-friendly label: first rendered clip title, else first candidate
        title = ""
        if results:
            title = results[0].get("title", "")
        elif candidates:
            title = candidates[0].get("title", "")
        jobs.append({
            "task_id": tid,
            "status": t.get("status", "Unknown"),
            "progress": t.get("progress", 0),
            "num_clips": len(results),
            "num_candidates": len(candidates),
            "title": title,
        })
    return {"jobs": jobs}

@app.post("/delete/{task_id}")
def delete_job(task_id: str):
    """Delete a job: kill any running processes, drop in-memory state, and
    remove its on-disk folder (clips + state.json)."""
    # Kill any running processes for this job first
    if task_id in active_processes:
        for p in list(active_processes[task_id]):
            try: p.kill()
            except Exception: pass
        active_processes.pop(task_id, None)

    tasks_progress.pop(task_id, None)

    # Remove the job folder — guard against path traversal (must stay in STATIC_DIR)
    job_dir = os.path.abspath(os.path.join(STATIC_DIR, task_id))
    if not job_dir.startswith(os.path.abspath(STATIC_DIR) + os.sep):
        raise HTTPException(status_code=400, detail="Invalid task id")
    removed = False
    if os.path.isdir(job_dir):
        shutil.rmtree(job_dir, ignore_errors=True)
        removed = not os.path.isdir(job_dir)

    return {"status": "deleted", "task_id": task_id, "folder_removed": removed}

@app.get("/keys")
def get_saved_keys():
    return load_keys()

@app.get("/", response_class=HTMLResponse)
def serve_index():
    index_file = os.path.join(TEMPLATES_DIR, "index.html")
    if os.path.exists(index_file):
        with open(index_file, encoding="utf-8") as f:
            return f.read()
    return "<h1>Frontend not found.</h1>"
