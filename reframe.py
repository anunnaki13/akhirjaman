import os
import re
import cv2
import numpy as np
import shutil
import subprocess
import uuid
import tempfile
import urllib.request
from collections import deque

import mediapipe as mp
from mediapipe.tasks import python as _mp_tasks
from mediapipe.tasks.python import vision as _mp_vision

# ── OpenCV DNN Face Detector ─────────────────────────────────────────────────
MODEL_DIR  = os.path.join(os.path.dirname(__file__), "models")
PROTOTXT   = os.path.join(MODEL_DIR, "deploy.prototxt")
CAFFEMODEL = os.path.join(MODEL_DIR, "res10_300x300_ssd_iter_140000.caffemodel")

PROTOTXT_URL   = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
CAFFEMODEL_URL = "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"

# Mediapipe Tasks API — face landmarker model (~7 MB) downloaded on first use
FACE_LANDMARKER_PATH = os.path.join(MODEL_DIR, "face_landmarker.task")
FACE_LANDMARKER_URL  = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)

def ensure_face_landmarker_model():
    if not os.path.exists(FACE_LANDMARKER_PATH):
        os.makedirs(MODEL_DIR, exist_ok=True)
        print("Downloading Mediapipe face_landmarker model...")
        urllib.request.urlretrieve(FACE_LANDMARKER_URL, FACE_LANDMARKER_PATH)
    return FACE_LANDMARKER_PATH

def create_face_landmarker(num_faces: int = 2):
    """Build a Mediapipe FaceLandmarker for still-image inference."""
    ensure_face_landmarker_model()
    options = _mp_vision.FaceLandmarkerOptions(
        base_options=_mp_tasks.BaseOptions(model_asset_path=FACE_LANDMARKER_PATH),
        num_faces=num_faces,
        running_mode=_mp_vision.RunningMode.IMAGE,
    )
    return _mp_vision.FaceLandmarker.create_from_options(options)

# Bold font for drawtext title bar — pick first one that exists for current OS.
def _find_font_bold():
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf",          # Windows
        "C:/Windows/Fonts/seguibl.ttf",          # Windows (Segoe UI Black)
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",  # Ubuntu/Debian
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",         # macOS
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return ""

FONT_BOLD = _find_font_bold()
# Pre-escaped form for embedding inside FFmpeg drawtext `fontfile=` parameter.
# Colons separate filter params, so a Windows path like "C:/..." must have its
# drive-letter colon escaped. NOTE: escaping alone is NOT enough — the value
# must ALSO be single-quoted at the use site (fontfile='{font}'), otherwise the
# filtergraph parser still splits on the colon and the title/caption burn fails.
FONT_BOLD_FF = (FONT_BOLD.replace("\\", "/").replace(":", "\\:") if FONT_BOLD else "")

TMP_DIR = tempfile.gettempdir()


# ── Hardware Video Encoder Selection ──────────────────────────────────────────
# Prefer NVIDIA NVENC (h264_nvenc) when both the GPU and an NVENC-enabled FFmpeg
# are present — roughly 3-5x faster than CPU libx264 for our transcode steps.
# Falls back to libx264 transparently otherwise. Detected once at import.
def _detect_nvenc() -> bool:
    try:
        r = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        if "h264_nvenc" not in (r.stdout or ""):
            return False
        # Encoder is listed; confirm it actually initialises (driver/session can
        # still fail). Probe with a realistic size — NVENC rejects very small
        # frames (e.g. 64x64 → "Invalid argument"), so use 256x144.
        probe = subprocess.run(
            ["ffmpeg", "-hide_banner", "-y", "-f", "lavfi",
             "-i", "color=c=black:s=256x144:d=0.2:r=10",
             "-c:v", "h264_nvenc", "-frames:v", "3", "-f", "null", "-"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        return probe.returncode == 0
    except Exception:
        return False

USE_NVENC = _detect_nvenc()
print(f"[reframe] Video encoder: {'h264_nvenc (GPU)' if USE_NVENC else 'libx264 (CPU)'}")

def venc(cq: int = 23) -> list:
    """FFmpeg video-encoder args. NVENC when available, else libx264.
    `cq` is the quality target (lower = better, ~18-28 sensible)."""
    if USE_NVENC:
        return ["-c:v", "h264_nvenc", "-preset", "p4",
                "-rc", "vbr", "-cq", str(cq), "-b:v", "0"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(cq)]


# ── Face Detector Helpers ─────────────────────────────────────────────────────

def ensure_models():
    os.makedirs(MODEL_DIR, exist_ok=True)
    if not os.path.exists(PROTOTXT):
        print("Downloading face detector prototxt...")
        urllib.request.urlretrieve(PROTOTXT_URL, PROTOTXT)
    if not os.path.exists(CAFFEMODEL):
        print("Downloading face detector caffemodel...")
        urllib.request.urlretrieve(CAFFEMODEL_URL, CAFFEMODEL)

def load_face_net():
    ensure_models()
    return cv2.dnn.readNetFromCaffe(PROTOTXT, CAFFEMODEL)

def detect_faces(net, frame, threshold=0.5):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                                  (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    dets = net.forward()
    faces = []
    for i in range(dets.shape[2]):
        conf = dets[0, 0, i, 2]
        if conf > threshold:
            box = dets[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)
            faces.append(((x1 + x2) // 2, (y1 + y2) // 2))
    return faces


def detect_faces_and_lips(net, mesh, frame, threshold=0.5):
    """
    Returns list of dicts sorted by x-center:
        [{'cx': int, 'cy': int, 'mouth': float}, ...]
    `mouth` is the lip-open ratio (~0 closed, ~0.05+ talking), normalised by
    face height so it is roughly invariant to subject distance from camera.
    Combines OpenCV DNN bounding-box detection with Mediapipe FaceMesh
    landmarks; matches landmark sets to DNN boxes by nose-tip proximity.
    """
    h, w = frame.shape[:2]
    boxes = detect_faces(net, frame, threshold)
    if not boxes:
        return []

    landmark_sets = []
    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = mesh.detect(mp_image)
        landmark_sets = result.face_landmarks or []
    except Exception:
        landmark_sets = []

    enriched = []
    for cx, cy in boxes:
        mouth = 0.0
        if landmark_sets:
            best_lm = None
            best_dist = float("inf")
            for lm_set in landmark_sets:
                nose = lm_set[1]  # nose tip
                lcx, lcy = nose.x * w, nose.y * h
                d = (lcx - cx) ** 2 + (lcy - cy) ** 2
                if d < best_dist:
                    best_dist = d
                    best_lm = lm_set
            if best_lm is not None:
                upper  = best_lm[13]    # inner upper lip
                lower  = best_lm[14]    # inner lower lip
                top    = best_lm[10]    # forehead
                bottom = best_lm[152]   # chin
                lip_gap = abs(upper.y - lower.y)
                face_h  = abs(top.y - bottom.y)
                if face_h > 0.01:
                    mouth = float(lip_gap / face_h)
        enriched.append({"cx": int(cx), "cy": int(cy), "mouth": mouth})

    enriched.sort(key=lambda d: d["cx"])
    return enriched

def safe_subprocess_run(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check_cancelled=None, register_proc=None, unregister_proc=None):
    if check_cancelled and check_cancelled():
        raise RuntimeError("Task cancelled by user.")
    
    proc = subprocess.Popen(args, stdout=stdout, stderr=stderr)
    if register_proc:
        register_proc(proc)
        
    try:
        stdout_data, stderr_data = proc.communicate()
    finally:
        if unregister_proc:
            unregister_proc(proc)
            
    if check_cancelled and check_cancelled():
        raise RuntimeError("Task cancelled by user.")
        
    return subprocess.CompletedProcess(args, proc.returncode, stdout_data, stderr_data)

def get_audio_duration(path, check_cancelled=None, register_proc=None, unregister_proc=None):
    try:
        r = safe_subprocess_run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                                 '-of', 'default=noprint_wrappers=1:nokey=1', path],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                check_cancelled=check_cancelled,
                                register_proc=register_proc,
                                unregister_proc=unregister_proc)
        return float(r.stdout.decode().strip())
    except Exception:
        return 3.0


# ── Title Bar / Overlay Helpers ───────────────────────────────────────────────

def safe_drawtext(s: str, maxlen: int = 80) -> str:
    """Strip chars that break FFmpeg drawtext and truncate."""
    s = str(s).strip()
    # Remove characters that would break the filter string
    s = re.sub(r"[\\:'\"\[\]<>|{}]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s[:maxlen].strip()


def wrap_text(text: str, max_chars: int) -> list:
    """
    Word-wrap text into lines of at most max_chars characters.
    Returns a list of line strings.
    """
    words = text.split()
    lines = []
    current = ""
    for word in words:
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= max_chars:
            current += " " + word
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def build_title_vf(title: str, hook_label: str = "",
                   target_width: int = 720, target_height: int = 1280) -> str:
    """
    Returns an FFmpeg vf filter chain (for -vf) that renders:
      • A full-width dark gradient bar at the top
      • Clip title in bold yellow (uppercase), auto-wrapped to multiple lines
      • Optional hook_label in white below (e.g. "Joe Rogan #1234")
    Returns "" if font is missing or no title.
    """
    if not title or not os.path.exists(FONT_BOLD):
        return ""

    # Use conservative font size and char-width to prevent text overflowing
    # frame boundaries. At fontsize 38, average char width ~21px on Liberation.
    FONTSIZE = 38
    approx_char_width = 22  # pixels per character at fontsize 38 (conservative)
    # Leave 60px total margin (30px each side) so text stays safely inside
    max_chars_per_line = max(8, int((target_width - 60) / approx_char_width))

    title_clean = safe_drawtext(title.upper(), maxlen=120)
    if not title_clean:
        return ""

    title_lines = wrap_text(title_clean, max_chars_per_line)
    # Cap at 3 lines maximum
    title_lines = title_lines[:3]

    # Use the pre-escaped form so Windows drive-letter colons survive FFmpeg
    # drawtext parameter parsing.
    font = FONT_BOLD_FF or FONT_BOLD
    LINE_H   = FONTSIZE + 10  # vertical spacing between text lines

    # Bar height: accommodate all title lines + optional label row + padding
    has_label = bool(hook_label and hook_label.strip())
    n_lines   = len(title_lines)
    label_height = 32 if has_label else 0
    bar_h = 24 + n_lines * LINE_H + label_height + 14  # top/bottom padding
    bar_h = max(bar_h, 80)  # never smaller than 80px

    # Shift down from very top by 65 pixels so it clears UI chrome
    y_offset = 65

    parts = [
        # Semi-transparent dark bar spanning full width, 65% opacity
        f"drawbox=x=0:y={y_offset}:w=iw:h={bar_h}:color=0x000000@0.65:t=fill",
        # Thin accent line at bottom of bar
        f"drawbox=x=0:y={y_offset + bar_h - 3}:w=iw:h=3:color=0xFFE600@0.80:t=fill",
    ]

    # Draw each title line centred vertically in the bar
    title_block_h = n_lines * LINE_H
    label_reserve = label_height if has_label else 0
    # Centre the title block (plus label) inside the bar
    title_y_start = y_offset + (bar_h - title_block_h - label_reserve) // 2

    for i, line in enumerate(title_lines):
        line_y = title_y_start + i * LINE_H
        parts.append(
            f"drawtext=fontfile='{font}'"
            f":text='{line}'"
            f":fontsize={FONTSIZE}:fontcolor=0xFFE600"
            f":x=(w-text_w)/2:y={line_y}"
            f":borderw=3:bordercolor=0x000000@0.95"
        )

    if has_label:
        label_safe = safe_drawtext(hook_label, maxlen=60)
        if label_safe:
            label_y = title_y_start + title_block_h + 4
            parts.append(
                f"drawtext=fontfile='{font}'"
                f":text='{label_safe}'"
                f":fontsize=24:fontcolor=0xFFFFFF@0.85"
                f":x=(w-text_w)/2:y={label_y}"
                f":borderw=2:bordercolor=0x000000@0.9"
            )

    return ",".join(parts)


# ── Karaoke Caption Generator ─────────────────────────────────────────────────

def generate_karaoke_ass(words, clip_start_sec, output_path,
                          video_width=720, video_height=1280,
                          clip_duration=60.0, style="word"):
    """
    Build an ASS subtitle file with tight word-level sync. `style` picks the look:
      • "word"    — ONE big word at a time, all-caps, yellow, pop-in scale anim
                    (classic TikTok/Hormozi look). Default.
      • "hype"    — like "word" but the accent colour cycles white→yellow→green.
      • "karaoke" — 3-word lines, the spoken word highlighted yellow & bigger.
    words: list of {word, start, end} with absolute timestamps; clip_start_sec is
    subtracted to make them relative.
    """
    style = (style or "word").lower()

    rel = []
    for w in words:
        rs   = w["start"] - clip_start_sec
        re_t = w["end"]   - clip_start_sec
        text = w["word"].strip()
        # Only include words that are within the clip's playback range
        if re_t > 0 and rs < clip_duration and text:
            rel.append({
                "word": text,
                "start": max(0.0, rs),
                "end": min(clip_duration, max(0.02, re_t))
            })

    if not rel:
        return None

    def ts(t):
        t = max(0.0, t)
        h  = int(t // 3600)
        m  = int((t % 3600) // 60)
        sc = t % 60
        return f"{h}:{m:02d}:{sc:05.2f}"

    COL_WHITE   = r"&H00FFFFFF&"
    COL_YELLOW  = r"&H0000FFFF&"   # ASS is &H00BBGGRR
    COL_GREEN   = r"&H0000FF00&"
    COL_OUTLINE = r"&H00000000&"
    FONT = "Liberation Sans"

    def header(fs, outline, shadow, align, mv, primary):
        return (
            "[Script Info]\n"
            "ScriptType: v4.00+\n"
            "WrapStyle: 2\n"
            "ScaledBorderAndShadow: yes\n"
            f"PlayResX: {video_width}\n"
            f"PlayResY: {video_height}\n\n"
            "[V4+ Styles]\n"
            "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,"
            "OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,"
            "ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,"
            "Alignment,MarginL,MarginR,MarginV,Encoding\n"
            f"Style: Default,{FONT},{fs},{primary},{COL_WHITE},"
            f"{COL_OUTLINE},&H64000000,"
            f"-1,0,0,0,100,100,1.5,0,1,{outline},{shadow},"
            f"{align},40,40,{mv},1\n\n"
            "[Events]\n"
            "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
        )

    events = []

    if style == "karaoke":
        # ── Legacy 3-word karaoke: highlighted word yellow + bigger ──────────
        fs, fs_h = 58, 66
        mv = int(video_height * 0.08)
        head = header(fs, 5, 0, 2, mv, COL_WHITE)

        MAX_W, MAX_S = 3, 1.5
        groups, cur = [], []
        for w in rel:
            if cur and (len(cur) >= MAX_W or w["start"] - cur[0]["start"] > MAX_S):
                groups.append(cur); cur = []
            cur.append(w)
        if cur:
            groups.append(cur)

        for group in groups:
            group_end = group[-1]["end"]
            for ai, aw in enumerate(group):
                word_start = aw["start"]
                word_end = group[ai + 1]["start"] if ai + 1 < len(group) else group_end
                if word_end - word_start < 0.06:
                    word_end = word_start + 0.06
                parts = []
                for i, w in enumerate(group):
                    if i == ai:
                        parts.append(r"{\c" + COL_YELLOW + r"\fs" + str(fs_h) + r"}"
                                     + w["word"] + r"{\c" + COL_WHITE + r"\fs" + str(fs) + r"}")
                    else:
                        parts.append(w["word"])
                events.append(f"Dialogue: 0,{ts(word_start)},{ts(word_end)},"
                              f"Default,,0,0,0,,{' '.join(parts)}")
    else:
        # ── "word" / "hype": one big all-caps word at a time, pop-in ─────────
        fs = max(60, int(video_height * 0.064))  # ~82 at 1280
        mv = int(video_height * 0.24)            # sit in the lower third
        primary = COL_WHITE if style == "hype" else COL_YELLOW
        head = header(fs, 7, 3, 2, mv, primary)

        MAX_HOLD = 1.2  # don't let a word linger across long pauses
        for i, w in enumerate(rel):
            ws = w["start"]
            we = rel[i + 1]["start"] if i + 1 < len(rel) else w["end"]
            if we - ws < 0.06:
                we = ws + 0.06
            if we - ws > MAX_HOLD:
                we = ws + MAX_HOLD
            word = w["word"].upper()
            color = ""
            if style == "hype":
                color = r"\c" + [COL_WHITE, COL_YELLOW, COL_GREEN][i % 3]
            # pop-in: scale 80%→100% over 100ms
            tag = r"{\fscx80\fscy80\t(0,100,\fscx100\fscy100)" + color + "}"
            events.append(f"Dialogue: 0,{ts(ws)},{ts(we)},Default,,0,0,0,,{tag}{word}")

    if not events:
        return None

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(head + "\n".join(events) + "\n")

    return output_path


# ── Intro Card Builder ────────────────────────────────────────────────────────

def build_frozen_intro(reframed_path: str, hook_audio_path: str,
                       clip_title: str, clip_intro: str,
                       tw: int, th: int, fps: float, job_id: str,
                       check_cancelled=None, register_proc=None, unregister_proc=None) -> tuple:
    """
    Create a frozen-frame intro segment:
      - Still frame extracted from the reframed clip (slight blur = "paused" effect)
      - Narration audio (hook_script) plays over it
      - Title bar + intro subtitle shown
    Returns (intro_seg_path, hook_dur) or (None, 0).
    """
    hook_dur = get_audio_duration(hook_audio_path, check_cancelled, register_proc, unregister_proc)

    # Extract a still frame ~2 s into the reframed clip
    still = os.path.join(TMP_DIR, f"still_{job_id}.jpg")
    safe_subprocess_run([
        "ffmpeg", "-y",
        "-ss", "2", "-i", reframed_path,
        "-vframes", "1", "-q:v", "2", still
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
       check_cancelled=check_cancelled, register_proc=register_proc, unregister_proc=unregister_proc)

    if not os.path.exists(still):
        # fallback: grab very first frame
        safe_subprocess_run([
            "ffmpeg", "-y", "-i", reframed_path,
            "-vframes", "1", "-q:v", "2", still
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
           check_cancelled=check_cancelled, register_proc=register_proc, unregister_proc=unregister_proc)

    if not os.path.exists(still):
        return None, 0.0

    intro_seg = os.path.join(TMP_DIR, f"intro_{job_id}.mp4")

    # Build drawtext overlays for the frozen frame
    title_vf = build_title_vf(clip_title, hook_label=clip_intro, target_width=tw, target_height=th)

    base_vf = (
        f"[0:v]scale={tw}:{th}:force_original_aspect_ratio=increase,"
        f"crop={tw}:{th}:exact=1,setsar=1,boxblur=3:1"  # slight blur = "paused" cue
    )
    if title_vf:
        full_vf = f"{base_vf},{title_vf},format=yuv420p[v]"
    else:
        full_vf = f"{base_vf},format=yuv420p[v]"

    try:
        safe_subprocess_run([
            "ffmpeg", "-y",
            "-loop", "1", "-framerate", str(fps), "-i", still,
            "-i", hook_audio_path,
            "-filter_complex", full_vf,
            "-map", "[v]", "-map", "1:a",
            "-t", str(hook_dur + 0.35),          # slight tail after audio ends
            *venc(22),
            "-c:a", "aac", "-ar", "44100", "-ac", "2", "-shortest",
            intro_seg
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
           check_cancelled=check_cancelled, register_proc=register_proc, unregister_proc=unregister_proc)
    finally:
        if os.path.exists(still):
            os.remove(still)

    if not os.path.exists(intro_seg):
        return None, 0.0

    return intro_seg, hook_dur


# ── Outro Card Builder ────────────────────────────────────────────────────────

def build_frozen_outro(reframed_path: str, outro_audio_path: str,
                       clip_title: str, tw: int, th: int, fps: float, job_id: str,
                       check_cancelled=None, register_proc=None, unregister_proc=None) -> tuple:
    """
    Create a frozen-frame outro segment:
      - Still frame extracted from the very end of the reframed clip
      - Outro audio (explanation) plays over it
      - Title bar + static outro text
    Returns (outro_seg_path, outro_dur) or (None, 0).
    """
    outro_dur = get_audio_duration(outro_audio_path, check_cancelled, register_proc, unregister_proc)

    still = os.path.join(TMP_DIR, f"outro_still_{job_id}.jpg")
    # Extract last frame of the reframed path
    safe_subprocess_run([
        "ffmpeg", "-y",
        "-sseof", "-1", "-i", reframed_path,
        "-vframes", "1", "-q:v", "2", still
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
       check_cancelled=check_cancelled, register_proc=register_proc, unregister_proc=unregister_proc)

    if not os.path.exists(still):
        # fallback: grab a frame near start/middle
        safe_subprocess_run([
            "ffmpeg", "-y", "-i", reframed_path,
            "-ss", "2", "-vframes", "1", "-q:v", "2", still
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
           check_cancelled=check_cancelled, register_proc=register_proc, unregister_proc=unregister_proc)

    if not os.path.exists(still):
        return None, 0.0

    outro_seg = os.path.join(TMP_DIR, f"outro_{job_id}.mp4")

    # Build drawtext overlays for the outro frame
    title_vf = build_title_vf(clip_title, hook_label="SUMMARY & CONTEXT", target_width=tw, target_height=th)

    base_vf = (
        f"[0:v]scale={tw}:{th}:force_original_aspect_ratio=increase,"
        f"crop={tw}:{th}:exact=1,setsar=1,boxblur=4:1"
    )
    if title_vf:
        full_vf = f"{base_vf},{title_vf},format=yuv420p[v]"
    else:
        full_vf = f"{base_vf},format=yuv420p[v]"

    try:
        safe_subprocess_run([
            "ffmpeg", "-y",
            "-loop", "1", "-framerate", str(fps), "-i", still,
            "-i", outro_audio_path,
            "-filter_complex", full_vf,
            "-map", "[v]", "-map", "1:a",
            "-t", str(outro_dur + 0.35),
            *venc(22),
            "-c:a", "aac", "-ar", "44100", "-ac", "2", "-shortest",
            outro_seg
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
           check_cancelled=check_cancelled, register_proc=register_proc, unregister_proc=unregister_proc)
    finally:
        if os.path.exists(still):
            os.remove(still)

    if not os.path.exists(outro_seg):
        return None, 0.0

    return outro_seg, outro_dur


# ── Main Reframe Function ─────────────────────────────────────────────────────

def reframe_video_clip(input_path, output_path, start_sec, end_sec,
                        target_width=720, target_height=1280,
                        intro_audio_path=None, outro_audio_path=None,
                        subtitle_words=None, clip_title=None, clip_intro=None,
                        caption_style="word", punch_zoom=True,
                        check_cancelled=None, register_proc=None, unregister_proc=None):
    job_id  = str(uuid.uuid4())[:8]
    tmp     = lambda name: os.path.join(TMP_DIR, f"{name}_{job_id}.mp4")
    tmp_ass = os.path.join(TMP_DIR, f"subs_{job_id}.ass")

    tw, th = target_width, target_height
    if tw % 2: tw += 1
    if th % 2: th += 1

    raw_clip = tmp("raw_clip")
    reframed = tmp("reframed")

    # ── 1. Cut segment ────────────────────────────────────────────────────────
    print(f"[{job_id}] Cutting {start_sec:.1f}s → {end_sec:.1f}s ...")
    safe_subprocess_run([
        "ffmpeg", "-y",
        "-ss", str(start_sec), "-to", str(end_sec),
        "-i", input_path,
        *venc(23), "-c:a", "aac",
        raw_clip
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
       check_cancelled=check_cancelled, register_proc=register_proc, unregister_proc=unregister_proc)

    if not os.path.exists(raw_clip):
        raise RuntimeError("FFmpeg failed to cut clip segment.")

    # ── 2. Open clip + face detector ─────────────────────────────────────────
    cap = cv2.VideoCapture(raw_clip)
    if not cap.isOpened():
        raise RuntimeError("Cannot open cut clip.")

    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    cw  = min(int(h * 9 / 16), w); cw  += cw  % 2

    net = load_face_net()

    # Mediapipe FaceLandmarker (Tasks API) — used for lip-movement detection
    # so we can identify the active speaker per frame. Created per-call so it
    # is not shared across threads.
    face_mesh = create_face_landmarker(num_faces=2)

    # ── 3. Pipe reframed frames → FFmpeg ─────────────────────────────────────
    proc = subprocess.Popen([
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{tw}x{th}", "-r", str(fps),
        "-i", "-",
        "-i", raw_clip,
        "-map", "0:v", "-map", "1:a?",
        *venc(22),
        "-c:a", "aac", "-ar", "44100", "-ac", "2", "-pix_fmt", "yuv420p", "-shortest",
        reframed
    ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if register_proc:
        register_proc(proc)

    # ── Tracking state ───────────────────────────────────────────────────────
    # Single-speaker zoom smoothing
    sx = w / 2
    A  = 0.08

    # L/R split panel smoothing (sx1/sy1 = left panel, sx2/sy2 = right panel)
    sx1, sy1 = w / 3,     h / 2
    sx2, sy2 = 2 * w / 3, h / 2
    AD = 0.07
    SPLIT_SEP = 0.18    # min horizontal separation (% of w) before two faces qualify

    # Per-face rolling lip-open history (last ~0.25s @ 30fps)
    LIP_WIN = 8
    lip_history = [deque(maxlen=LIP_WIN), deque(maxlen=LIP_WIN)]

    # Active-speaker change tracking over a rolling 3-second window
    SPEAKER_WIN = max(int(fps * 3), 60)
    speaker_history = deque(maxlen=SPEAKER_WIN)

    # Intense-conversation hysteresis to avoid mode flicker
    intense_mode = False
    mode_hold = 0
    MODE_MIN_HOLD = max(int(fps * 0.6), 15)   # ≥0.6s before mode can flip again
    INTENSE_IN  = 4    # ≥ this many speaker swaps in 3s ⇒ enter L/R split
    INTENSE_OUT = 1    # ≤ this many ⇒ leave L/R split back to single-speaker

    # Pre-compute L/R panel + source crop geometry
    half_w = tw // 2
    half_w -= half_w % 2
    split_panel_w = half_w
    split_panel_h = th
    # Match source-crop aspect to output panel aspect so face isn't stretched
    src_crop_h = int(h * 0.92)
    src_crop_w = int(src_crop_h * split_panel_w / max(split_panel_h, 1))
    if src_crop_h % 2: src_crop_h -= 1
    if src_crop_w % 2: src_crop_w -= 1
    src_crop_h = max(2, min(src_crop_h, h))
    src_crop_w = max(2, min(src_crop_w, w))

    def _crop_around(frame_, cx, cy, crop_w, crop_h, head_top_ratio=0.35):
        x0 = max(0, min(w - crop_w, int(cx - crop_w / 2)))
        y0 = max(0, min(h - crop_h, int(cy - crop_h * head_top_ratio)))
        return frame_[y0:y0 + crop_h, x0:x0 + crop_w]

    # ── Punch-in zoom triggers (subtle energy at phrase starts) ──────────────
    # Trigger on the first word and any word after a pause > 0.45s (a natural
    # new phrase), throttled to ≥2.2s apart. Each trigger snaps the zoom in,
    # then it eases back to 1.0 — a quick "punch" that adds motion/retention.
    punch_frames = set()
    if punch_zoom and subtitle_words:
        rel_starts = sorted(max(0.0, sw["start"] - start_sec) for sw in subtitle_words)
        MIN_GAP, last_t, prev = 2.2, -999.0, None
        for t in rel_starts:
            phrase_start = (prev is None) or (t - prev > 0.45)
            if phrase_start and (t - last_t) >= MIN_GAP:
                punch_frames.add(int(t * fps))
                last_t = t
            prev = t
    zoom = 1.0
    PUNCH_Z   = 1.12   # how far each punch zooms in
    ZOOM_EASE = 0.12   # how fast it settles back to 1.0

    last_faces_data, fi = [], 0

    print(f"[{job_id}] Processing frames (DNN faces + MP lip tracking, dynamic L/R split)...")
    try:
        while cap.isOpened():
            if check_cancelled and check_cancelled():
                raise RuntimeError("Task cancelled by user.")
            ret, frame = cap.read()
            if not ret:
                break

            # Re-detect every 3rd frame to amortise cost
            if fi % 3 == 0:
                last_faces_data = detect_faces_and_lips(net, face_mesh, frame)
            fi += 1

            two_faces_separated = (
                len(last_faces_data) >= 2 and
                abs(last_faces_data[0]["cx"] - last_faces_data[1]["cx"]) > w * SPLIT_SEP
            )

            if two_faces_separated:
                left_face  = last_faces_data[0]
                right_face = last_faces_data[1]

                lip_history[0].append(left_face["mouth"])
                lip_history[1].append(right_face["mouth"])

                avg_l = sum(lip_history[0]) / len(lip_history[0]) if lip_history[0] else 0.0
                avg_r = sum(lip_history[1]) / len(lip_history[1]) if lip_history[1] else 0.0

                # Don't toggle on silence — both mouths closed = keep last active
                if max(avg_l, avg_r) < 0.012:
                    active = speaker_history[-1] if speaker_history else 0
                else:
                    active = 0 if avg_l > avg_r else 1
                speaker_history.append(active)

                # Count speaker swaps in the rolling window
                changes = 0
                for i in range(1, len(speaker_history)):
                    if speaker_history[i] != speaker_history[i - 1]:
                        changes += 1

                mode_hold += 1
                if mode_hold >= MODE_MIN_HOLD:
                    if not intense_mode and changes >= INTENSE_IN:
                        intense_mode = True
                        mode_hold = 0
                    elif intense_mode and changes <= INTENSE_OUT:
                        intense_mode = False
                        mode_hold = 0
            else:
                # Reset 2-face state when conditions no longer met
                lip_history[0].clear()
                lip_history[1].clear()
                speaker_history.clear()
                intense_mode = False
                mode_hold = 0

            # ── Compose output frame ─────────────────────────────────────────
            if intense_mode and two_faces_separated:
                sx1 = AD * left_face["cx"]  + (1 - AD) * sx1
                sy1 = AD * left_face["cy"]  + (1 - AD) * sy1
                sx2 = AD * right_face["cx"] + (1 - AD) * sx2
                sy2 = AD * right_face["cy"] + (1 - AD) * sy2

                left_crop  = _crop_around(frame, sx1, sy1, src_crop_w, src_crop_h)
                right_crop = _crop_around(frame, sx2, sy2, src_crop_w, src_crop_h)

                left_panel  = cv2.resize(left_crop,  (split_panel_w, split_panel_h))
                right_panel = cv2.resize(right_crop, (split_panel_w, split_panel_h))

                final = np.hstack([left_panel, right_panel])
                # Vertical cyan divider line so the split reads as intentional
                if split_panel_w * 2 == tw:
                    final[:, split_panel_w - 1:split_panel_w + 1] = (30, 200, 255)
                # Pad horizontally if rounding left an odd column
                if final.shape[1] != tw:
                    final = cv2.resize(final, (tw, th))
            else:
                # Single-speaker zoom — follow the currently active face if 2 are
                # visible (non-intense), otherwise the first/dominant face
                if last_faces_data:
                    if len(last_faces_data) >= 2 and two_faces_separated:
                        active = speaker_history[-1] if speaker_history else (
                            0 if last_faces_data[0]["mouth"] >= last_faces_data[1]["mouth"] else 1
                        )
                        target_x = last_faces_data[active]["cx"]
                    else:
                        target_x = last_faces_data[0]["cx"]
                else:
                    target_x = w / 2
                sx = A * target_x + (1 - A) * sx
                # Punch-in: a trigger snaps zoom to PUNCH_Z; it eases back to 1.0.
                # At zoom=1.0 the crop equals the original (full height, width cw).
                if fi in punch_frames:
                    zoom = PUNCH_Z
                zoom += (1.0 - zoom) * ZOOM_EASE
                cw_z = max(2, int(cw / zoom)); cw_z -= cw_z % 2
                ch_z = max(2, int(h  / zoom)); ch_z -= ch_z % 2
                x0 = max(0, min(w - cw_z, int(sx - cw_z / 2)))
                y0 = max(0, min(h - ch_z, int((h - ch_z) / 2)))
                final = cv2.resize(frame[y0:y0 + ch_z, x0:x0 + cw_z], (tw, th))

            try:
                proc.stdin.write(final.tobytes())
            except (IOError, ValueError):
                break
    finally:
        cap.release()
        try:
            face_mesh.close()
        except Exception:
            pass
        try:
            proc.stdin.close()
        except:
            pass
        proc.wait()
        if unregister_proc:
            unregister_proc(proc)

    current = reframed

    # ── 4. Build title bar filter string (for main clip) ─────────────────────
    main_title_vf = build_title_vf(clip_title, hook_label="",
                                    target_width=tw, target_height=th)

    # ── 5. Burn karaoke captions + title bar onto main clip ──────────────────
    clip_duration = max(1.0, end_sec - start_sec)

    if subtitle_words:
        print(f"[{job_id}] Burning karaoke captions + title bar...")
        ass_ok = generate_karaoke_ass(
            subtitle_words, start_sec, tmp_ass,
            video_width=tw, video_height=th,
            clip_duration=clip_duration, style=caption_style
        )
        if ass_ok:
            # FFmpeg filter paths on Windows need the drive-letter colon escaped
            # AND the whole path single-quoted, or the filtergraph parser splits
            # on the colon ("No option name near ..."). Single-quoting is also
            # harmless on POSIX paths.
            ass_escaped = tmp_ass.replace("\\", "/").replace(":", "\\:")
            # Combine: ASS captions THEN title bar on top (order matters)
            if main_title_vf:
                vf = f"ass='{ass_escaped}',{main_title_vf}"
            else:
                vf = f"ass='{ass_escaped}'"

            captioned = tmp("captioned")
            ret = safe_subprocess_run([
                "ffmpeg", "-y", "-i", current,
                "-vf", vf, *venc(22), "-c:a", "copy", captioned
            ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
               check_cancelled=check_cancelled, register_proc=register_proc, unregister_proc=unregister_proc)

            if ret.returncode == 0 and os.path.exists(captioned):
                os.remove(current)
                current = captioned
                print(f"[{job_id}] Captions + title bar burned ✓")
            else:
                stderr_text = ret.stderr.decode() if ret.stderr else "unknown error"
                print(f"[{job_id}] Caption burn failed: {stderr_text[-200:]}")
        if os.path.exists(tmp_ass):
            os.remove(tmp_ass)

    elif main_title_vf:
        # No captions but we still want the title bar
        titled = tmp("titled")
        ret = safe_subprocess_run([
            "ffmpeg", "-y", "-i", current,
            "-vf", main_title_vf, *venc(22), "-c:a", "copy", titled
        ], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
           check_cancelled=check_cancelled, register_proc=register_proc, unregister_proc=unregister_proc)
        if ret.returncode == 0 and os.path.exists(titled):
            os.remove(current)
            current = titled

    # ── 6. Build frozen intro and outro, then concatenate ────────────────────
    intro_seg = None
    outro_seg = None

    if intro_audio_path and os.path.exists(intro_audio_path):
        print(f"[{job_id}] Building frozen-frame intro with title voiceover...")
        intro_seg, intro_dur = build_frozen_intro(
            reframed_path=reframed if os.path.exists(reframed) else current,
            hook_audio_path=intro_audio_path,
            clip_title=clip_title or "",
            clip_intro=clip_intro or "",
            tw=tw, th=th, fps=fps, job_id=job_id,
            check_cancelled=check_cancelled,
            register_proc=register_proc,
            unregister_proc=unregister_proc
        )

    if outro_audio_path and os.path.exists(outro_audio_path):
        print(f"[{job_id}] Building frozen-frame outro with explanation voiceover...")
        outro_seg, outro_dur = build_frozen_outro(
            reframed_path=reframed if os.path.exists(reframed) else current,
            outro_audio_path=outro_audio_path,
            clip_title=clip_title or "",
            tw=tw, th=th, fps=fps, job_id=job_id,
            check_cancelled=check_cancelled,
            register_proc=register_proc,
            unregister_proc=unregister_proc
        )

    if intro_seg or outro_seg:
        # Helper to ensure target has an audio stream so concat filter doesn't error
        def ensure_audio_stream(filepath, duration):
            import json
            has_audio = False
            try:
                cmd = ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", filepath]
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                data = json.loads(res.stdout)
                for s in data.get("streams", []):
                    if s.get("codec_type") == "audio":
                        has_audio = True
                        break
            except Exception as e:
                print(f"[{job_id}] ffprobe error: {e}")

            if not has_audio:
                print(f"[{job_id}] Video {filepath} has no audio stream. Adding silent audio...")
                temp_out = filepath + ".silent.mp4"
                safe_subprocess_run([
                    "ffmpeg", "-y",
                    "-i", filepath,
                    "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                    "-c:v", "copy",
                    "-c:a", "aac", "-shortest", "-t", str(duration),
                    temp_out
                ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   check_cancelled=check_cancelled, register_proc=register_proc, unregister_proc=unregister_proc)
                if os.path.exists(temp_out):
                    os.replace(temp_out, filepath)

        combined = tmp("combined")
        inputs = []
        filter_str = ""
        idx = 0

        if intro_seg and os.path.exists(intro_seg):
            inputs.append(intro_seg)
            filter_str += f"[{idx}:v][{idx}:a]"
            idx += 1

        ensure_audio_stream(current, clip_duration)
        inputs.append(current)
        filter_str += f"[{idx}:v][{idx}:a]"
        idx += 1

        if outro_seg and os.path.exists(outro_seg):
            inputs.append(outro_seg)
            filter_str += f"[{idx}:v][{idx}:a]"
            idx += 1

        filter_str += f"concat=n={idx}:v=1:a=1[outv][outa]"

        cmd = ["ffmpeg", "-y"]
        for inp in inputs:
            cmd.extend(["-i", inp])
        cmd.extend([
            "-filter_complex", filter_str,
            "-map", "[outv]", "-map", "[outa]",
            *venc(22),
            "-c:a", "aac", "-ar", "44100", "-ac", "2",
            combined
        ])

        print(f"[{job_id}] Concatenating {idx} segments via filter_complex...")
        safe_subprocess_run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           check_cancelled=check_cancelled, register_proc=register_proc, unregister_proc=unregister_proc)

        # Cleanup segments
        for p in [intro_seg, outro_seg]:
            if p and os.path.exists(p):
                try: os.remove(p)
                except: pass

        if os.path.exists(combined):
            if os.path.exists(current): os.remove(current)
            current = combined
            print(f"[{job_id}] Intro/Outro prepended/appended successfully ✓")

    # ── 7. Move to final output ───────────────────────────────────────────────
    # shutil.move falls back to copy+delete for cross-drive moves (Windows: temp
    # often lives on C: while project static/ may be on D:).
    if os.path.exists(output_path):
        os.remove(output_path)
    shutil.move(current, output_path)
    if os.path.exists(raw_clip):
        os.remove(raw_clip)
    print(f"[{job_id}] Done → {output_path}")
