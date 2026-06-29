import os
import json
import asyncio
import httpx
import uuid
import subprocess
import base64
from typing import Optional, List
from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from reframe import reframe_video_clip

app = FastAPI(title="AI Auto Clipper Studio")

BASE_DIR = "/home/damnation/yt/clipper"
STATIC_DIR = os.path.join(BASE_DIR, "static")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
KEYS_FILE = os.path.join(BASE_DIR, "keys_config.json")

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
    tts_engine: Optional[str] = "gemini"
    voice_id: Optional[str] = "kore"
    language: Optional[str] = "id"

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
                    "tts_engine": "gemini",
                    "voice_id": "kore",
                    "language": "id"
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
        "tts_engine": "gemini",
        "voice_id": "kore",
        "language": "id"
    }

def save_keys(data: dict):
    with open(KEYS_FILE, 'w') as f:
        json.dump(data, f)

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

    for chunk_idx, chunk_start in enumerate(chunk_starts):
        check_cancelled(task_id)
        chunk_path = f"/tmp/chunk_{uuid.uuid4().hex[:8]}.mp3"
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

            with open(chunk_path, "rb") as f:
                files = {"file": (os.path.basename(chunk_path), f, "audio/mp3")}
                data  = {
                    "model": "whisper-large-v3",
                    "response_format": "verbose_json",
                    "timestamp_granularities[]": "segment",
                }
                async with httpx.AsyncClient(timeout=120.0) as client:
                    resp = await client.post(url, headers=headers, files=files, data=data)

            check_cancelled(task_id)

            if resp.status_code != 200:
                print(f"Groq chunk {chunk_idx} error {resp.status_code}: {resp.text}")
                continue

            segments = resp.json().get("segments") or []
            for seg in segments:
                seg_start = (seg.get("start") or 0.0) + chunk_start
                seg_end   = (seg.get("end")   or 0.0) + chunk_start
                seg_text  = (seg.get("text")  or "").strip()
                if not seg_text:
                    continue
                all_lines.append(f"[{fmt_time(seg_start)} - {fmt_time(seg_end)}] {seg_text}")
                # Distribute duration evenly across words for caption timing
                seg_words = seg_text.split()
                if seg_words:
                    dur_per_word = max(0.05, (seg_end - seg_start) / len(seg_words))
                    for i, w in enumerate(seg_words):
                        ws = seg_start + i * dur_per_word
                        all_words.append({"word": w, "start": ws, "end": ws + dur_per_word})
        finally:
            if os.path.exists(chunk_path):
                os.remove(chunk_path)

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


async def analyze_with_openrouter(transcript: str, openrouter_api_key: str, clip_count: int = 3, language: str = "id") -> list:
    """Send transcript to OpenRouter with best available model and get highlight clips."""

    lang_instruction = "Indonesian" if language == "id" else "English"

    prompt = (
        "You are a professional video editor and viral social media growth specialist.\n"
        "Below is the video transcript (with timestamps) for analysis:\n\n"
        f"{transcript}\n\n"
        f"Find the TOP {clip_count} most engaging, mind-blowing, or highly informative segments that would make "
        "excellent 9:16 vertical short-form videos (TikTok / Reels / YouTube Shorts).\n\n"
        "CRITICAL INSTRUCTIONS FOR HIGHLIGHT CLIPS:\n"
        "1. PRIORITIZE SUBSTANCE OVER BANTER: Focus heavily on core intellectual topics, mind-bending concepts (like simulation theory, alternate universes, science), "
        "academic/business insights, and real facts or stories. Avoid clipping casual joking, off-topic banter, or setup talk.\n"
        "2. CAPTURE COMPLETE COHERENT THOUGHTS: Ensure each clip is a self-contained story or explanation. "
        "The start timestamp must hook the viewer directly with the mind-blowing statement/question, and the end timestamp must wrap up the explanation fully "
        "without cutting the speaker off mid-sentence or mid-idea.\n"
        "3. VIRAL VALUE: Pick segments where the speakers reveal something shock-inducing, deeply interesting, or counter-intuitive.\n\n"
        f"For each segment provide the following in {lang_instruction} language:\n"
        f"1. A short punchy title (max 7 words, in {lang_instruction}) — for on-screen text overlay and intro voiceover\n"
        f"2. Brief analysis of why it will go viral (in {lang_instruction})\n"
        "3. Start timestamp (MM:SS format)\n"
        "4. End timestamp (MM:SS format)\n"
        f"5. Explanatory narrator outro (max 2 sentences, in {lang_instruction}, MUST be under 20 words so it can be spoken in under 10 seconds): "
        "Briefly summarize the resolution, context, or key takeaway of this clip. This will be spoken at the very end of the video.\n"
        f"6. On-screen intro label (≤10 words, in {lang_instruction}): A brief identifier shown as text on the frozen intro card. "
        "Example: 'Joe Rogan Experience | Dr. Andrew Huberman'\n"
        f"7. Full social media caption with engaging {lang_instruction} copy and trending hashtags\n"
        "8. Predicted virality score 1-100\n\n"
        "IMPORTANT: Each clip must be 30-90 seconds long.\n\n"
        "Reply ONLY with pure JSON — no markdown, no explanation — matching this schema exactly:\n"
        "{\n"
        "  \"clips\": [\n"
        "    {\n"
        "      \"title\": \"string\",\n"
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
    
    lang_instruction = "Indonesian" if language == "id" else "English"

    prompt = (
        "You are a professional video editor and viral social media growth specialist.\n"
        "Below is the video transcript (with timestamps) for analysis:\n\n"
        f"{transcript}\n\n"
        f"Find the TOP {clip_count} most engaging, mind-blowing, or highly informative segments that would make "
        "excellent 9:16 vertical short-form videos (TikTok / Reels / YouTube Shorts).\n\n"
        "CRITICAL INSTRUCTIONS FOR HIGHLIGHT CLIPS:\n"
        "1. PRIORITIZE SUBSTANCE OVER BANTER: Focus heavily on core intellectual topics, mind-bending concepts (like simulation theory, alternate universes, science), "
        "academic/business insights, and real facts or stories. Avoid clipping casual joking, off-topic banter, or setup talk.\n"
        "2. CAPTURE COMPLETE COHERENT THOUGHTS: Ensure each clip is a self-contained story or explanation. "
        "The start timestamp must hook the viewer directly with the mind-blowing statement/question, and the end timestamp must wrap up the explanation fully "
        "without cutting the speaker off mid-sentence or mid-idea.\n"
        "3. VIRAL VALUE: Pick segments where the speakers reveal something shock-inducing, deeply interesting, or counter-intuitive.\n\n"
        f"For each segment provide the following in {lang_instruction} language:\n"
        f"1. A short punchy title (max 7 words, in {lang_instruction}) — for on-screen text overlay and intro voiceover\n"
        f"2. Brief analysis of why it will go viral (in {lang_instruction})\n"
        "3. Start timestamp (MM:SS format)\n"
        "4. End timestamp (MM:SS format)\n"
        f"5. Explanatory narrator outro (max 2 sentences, in {lang_instruction}, MUST be under 20 words so it can be spoken in under 10 seconds): "
        "Briefly summarize the resolution, context, or key takeaway of this clip. This will be spoken at the very end of the video.\n"
        f"6. On-screen intro label (≤10 words, in {lang_instruction}): A brief identifier shown as text on the frozen intro card. "
        "Example: 'Joe Rogan Experience | Dr. Andrew Huberman'\n"
        f"7. Full social media caption with engaging {lang_instruction} copy and trending hashtags\n"
        "8. Predicted virality score 1-100\n\n"
        "IMPORTANT: Each clip must be 30-90 seconds long.\n\n"
        "Reply ONLY with pure JSON matching this schema:\n"
        "{\n"
        "  \"clips\": [\n"
        "    {\n"
        "      \"title\": \"string\",\n"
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

        ytdlp_path = os.path.join(BASE_DIR, "venv", "bin", "yt-dlp")
        # Find Node.js — check known mise path first, then PATH
        node_path = "/home/damnation/.local/share/mise/installs/node/lts/bin/node"
        if not os.path.exists(node_path):
            node_path = subprocess.run(["which", "node"], capture_output=True, text=True).stdout.strip()

        base_args = [
            ytdlp_path, 
            "--merge-output-format", "mp4", 
            "-o", input_video_path,
            "--remote-components", "ejs:github"
        ]
        if node_path and os.path.exists(node_path):
            base_args += ["--js-runtimes", f"node:{node_path}"]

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

    except Exception as e:
        # Cleanup on failure
        for p in [input_video_path, extracted_audio_path, cookies_path]:
            if os.path.exists(p):
                try: os.remove(p)
                except: pass
        if tasks_progress.get(task_id, {}).get("status") == "Cancelled":
            await update_task(task_id, "Cancelled", 100, "Task cancelled.")
        else:
            await update_task(task_id, "Failed", 100, f"Error occurred during analysis: {e}")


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

        # ── Step 5: Per-clip: TTS + Reframe ─────────────────────────────────
        for render_idx, (orig_idx, clip) in enumerate(clips_to_render):
            check_cancelled(task_id)
            clip_title      = clip.get("title", f"Clip {orig_idx + 1}")
            clip_intro_text = clip.get("clip_intro", "")
            start_str       = clip.get("start_time", "00:00")
            end_str         = clip.get("end_time", "00:30")
            hook_text       = clip.get("hook_script", "")
            
            # Progress calculation based on current render clip
            base_prog = 60 + int((render_idx / num_clips) * 38)

            start_sec = timestamp_to_seconds(start_str)
            end_sec   = timestamp_to_seconds(end_str)
            clip_filename    = f"clip_{orig_idx + 1}.mp4"
            clip_output_path = os.path.join(job_dir, clip_filename)
            intro_audio_path = None
            outro_audio_path = None

            # --- 5a. TTS Voiceover via Gemini, ElevenLabs, or Edge ------------
            tts_engine = req.tts_engine or "gemini"
            if tts_engine == "kokoro":
                tts_engine = "edge"
            
            if tts_engine == "elevenlabs" and req.elevenlabs_api_key:
                voice_name = req.voice_id or "pNInz6obpgDQGcFmaJgB"
                
                # Intro Voiceover (reads clip_title)
                if clip_title:
                    await update_task(task_id, "Generating Voiceover", base_prog,
                        f"[Clip {orig_idx+1}] Generating ElevenLabs TTS Intro ({voice_name}): \"{clip_title}\"")
                    try:
                        mp3_bytes = await tts_with_elevenlabs(clip_title, req.elevenlabs_api_key, voice_name)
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
                if clip_title:
                    await update_task(task_id, "Generating Voiceover", base_prog,
                        f"[Clip {orig_idx+1}] Generating Gemini TTS Intro ({voice_name}): \"{clip_title}\"")
                    try:
                        pcm_bytes = await tts_with_gemini(clip_title, req.gemini_api_key, voice_name)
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

            elif tts_engine == "edge":
                # Free online Edge TTS — no API key needed
                voice_name = req.voice_id or "id-ID-ArdiNeural"

                # Intro Voiceover
                if clip_title:
                    await update_task(task_id, "Generating Voiceover", base_prog,
                        f"[Clip {orig_idx+1}] Generating Edge TTS Intro ({voice_name}): \"{clip_title}\"")
                    try:
                        mp3_bytes = await tts_with_edge(clip_title, voice=voice_name)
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
                    await update_task(task_id, "Reframing Video", base_prog + 3,
                        f"[Clip {orig_idx+1}] Rendered successfully ✓")
                else:
                    await update_task(task_id, "Reframing Video", base_prog + 3,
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

        # Cleanup source assets
        for p in [input_video_path, extracted_audio_path, cookies_path]:
            if os.path.exists(p):
                try: os.remove(p)
                except: pass

        await update_task(task_id, "Completed", 100,
            f"Done! {len(result_clips)}/{num_clips} clips rendered.", result_clips)

    except Exception as e:
        for p in [input_video_path, extracted_audio_path, cookies_path]:
            if os.path.exists(p):
                try: os.remove(p)
                except: pass
        if tasks_progress.get(task_id, {}).get("status") == "Cancelled":
            await update_task(task_id, "Cancelled", 100, "Task cancelled.")
        else:
            await update_task(task_id, "Failed", 100, f"Error occurred during rendering: {e}")


# ── API Routes ─────────────────────────────────────────────────────────────

class RenderRequest(BaseModel):
    selected_indices: List[int]
    tts_engine: Optional[str] = "gemini"
    voice_id: Optional[str] = "kore"
    elevenlabs_api_key: Optional[str] = ""
    gemini_api_key: Optional[str] = ""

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
        "language": req.language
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
        language=current_keys.get("language", "id")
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

@app.get("/keys")
def get_saved_keys():
    return load_keys()

@app.get("/", response_class=HTMLResponse)
def serve_index():
    index_file = os.path.join(TEMPLATES_DIR, "index.html")
    if os.path.exists(index_file):
        with open(index_file) as f:
            return f.read()
    return "<h1>Frontend not found.</h1>"
