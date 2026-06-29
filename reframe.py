import os
import re
import cv2
import numpy as np
import subprocess
import uuid
import urllib.request

# ── OpenCV DNN Face Detector ─────────────────────────────────────────────────
MODEL_DIR  = os.path.join(os.path.dirname(__file__), "models")
PROTOTXT   = os.path.join(MODEL_DIR, "deploy.prototxt")
CAFFEMODEL = os.path.join(MODEL_DIR, "res10_300x300_ssd_iter_140000.caffemodel")

PROTOTXT_URL   = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
CAFFEMODEL_URL = "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"

# Liberation Sans Bold — always on Ubuntu; used for drawtext title bar
FONT_BOLD = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"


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

    font = FONT_BOLD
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
            f"drawtext=fontfile={font}"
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
                f"drawtext=fontfile={font}"
                f":text='{label_safe}'"
                f":fontsize=24:fontcolor=0xFFFFFF@0.85"
                f":x=(w-text_w)/2:y={label_y}"
                f":borderw=2:bordercolor=0x000000@0.9"
            )

    return ",".join(parts)


# ── Karaoke Caption Generator ─────────────────────────────────────────────────

def generate_karaoke_ass(words, clip_start_sec, output_path,
                          video_width=720, video_height=1280,
                          clip_duration=60.0):
    """
    Build an ASS subtitle file with tight word-level sync.
    Each word appears highlighted in yellow exactly at its spoken timestamp,
    while the surrounding context words (same group) are shown in white.
    groups: max 3 words per line, max 1.5 s per group — for tight sync.
    words: list of {word, start, end} with absolute timestamps.
    clip_start_sec is subtracted to make timestamps relative.
    """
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

    # ── Group into display lines (max 3 words or 1.5 s window) ───────────────
    # Tighter grouping = captions more closely follow spoken words
    MAX_W, MAX_S = 3, 1.5
    groups, cur = [], []
    for w in rel:
        if cur and (len(cur) >= MAX_W or w["start"] - cur[0]["start"] > MAX_S):
            groups.append(cur)
            cur = []
        cur.append(w)
    if cur:
        groups.append(cur)

    def ts(t):
        t = max(0.0, t)
        h  = int(t // 3600)
        m  = int((t % 3600) // 60)
        sc = t % 60
        return f"{h}:{m:02d}:{sc:05.2f}"

    fs   = 58   # slightly smaller so text doesn't overflow width
    fs_h = fs + 8  # highlighted word stands out more
    mv   = int(video_height * 0.08)  # margin from bottom

    COL_WHITE  = r"&H00FFFFFF&"
    COL_YELLOW = r"&H0000FFFF&"
    COL_OUTLINE= r"&H00000000&"
    FONT = "Liberation Sans"

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "WrapStyle: 2\n"   # soft-wrap so long lines don't overflow
        "ScaledBorderAndShadow: yes\n"
        f"PlayResX: {video_width}\n"
        f"PlayResY: {video_height}\n\n"
        "[V4+ Styles]\n"
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,"
        "OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,"
        "ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,"
        "Alignment,MarginL,MarginR,MarginV,Encoding\n"
        f"Style: Default,{FONT},{fs},{COL_WHITE},{COL_WHITE},"
        f"{COL_OUTLINE},&HAA000000,"
        f"-1,0,0,0,100,100,1.5,0,1,5,0,"
        f"2,40,40,{mv},1\n\n"
        "[Events]\n"
        "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
    )

    events = []
    for group in groups:
        # Group display window: from first word start to last word end
        group_start = group[0]["start"]
        group_end   = group[-1]["end"]

        for ai, aw in enumerate(group):
            # Each word's dialogue event spans only that word's exact timestamp
            # so the highlight tracks speech precisely
            word_start = aw["start"]
            word_end   = aw["end"]

            parts = []
            for i, w in enumerate(group):
                if i == ai:
                    # Highlighted word: bigger + yellow
                    parts.append(
                        r"{\c" + COL_YELLOW + r"\fs" + str(fs_h) + r"}"
                        + w["word"]
                        + r"{\c" + COL_WHITE + r"\fs" + str(fs) + r"}"
                    )
                else:
                    parts.append(w["word"])

            text = " ".join(parts)
            events.append(
                f"Dialogue: 0,{ts(word_start)},{ts(word_end)},"
                f"Default,,0,0,0,,{text}"
            )

    if not events:
        return None

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(events) + "\n")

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
    still = f"/tmp/still_{job_id}.jpg"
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

    intro_seg = f"/tmp/intro_{job_id}.mp4"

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
            "-c:v", "libx264", "-crf", "22", "-preset", "ultrafast",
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

    still = f"/tmp/outro_still_{job_id}.jpg"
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

    outro_seg = f"/tmp/outro_{job_id}.mp4"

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
            "-c:v", "libx264", "-crf", "22", "-preset", "ultrafast",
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
                        check_cancelled=None, register_proc=None, unregister_proc=None):
    job_id  = str(uuid.uuid4())[:8]
    tmp     = lambda name: f"/tmp/{name}_{job_id}.mp4"
    tmp_ass = f"/tmp/subs_{job_id}.ass"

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
        "-c:v", "libx264", "-crf", "23", "-c:a", "aac",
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
    cwd = min(int(h * 9 / 8),  w); cwd += cwd % 2

    net = load_face_net()

    # ── 3. Pipe reframed frames → FFmpeg ─────────────────────────────────────
    proc = subprocess.Popen([
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{tw}x{th}", "-r", str(fps),
        "-i", "-",
        "-i", raw_clip,
        "-map", "0:v", "-map", "1:a?",
        "-c:v", "libx264", "-crf", "22", "-preset", "ultrafast",
        "-c:a", "aac", "-ar", "44100", "-ac", "2", "-pix_fmt", "yuv420p", "-shortest",
        reframed
    ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if register_proc:
        register_proc(proc)

    # Single-person tracking state
    sx = w / 2
    A  = 0.08   # smoothing factor for single-speaker mode

    # Split-screen tracking state
    # sx1/sy1 = speaker 1 (top), sx2/sy2 = speaker 2 (bottom)
    sx1, sy1 = w / 3,     h / 2
    sx2, sy2 = 2 * w / 3, h / 2
    AD     = 0.07    # smoothing for split-screen face tracking
    SPLIT  = 0.18    # min horizontal separation to trigger split (18% of w)

    # Speaker identity persistence: once assigned, top speaker stays top.
    # speaker_order[0] = face index for top, speaker_order[1] = index for bottom
    speaker_order = None

    last_faces, fi = [], 0

    # Pre-compute crop dimensions for each mode
    half_h = th // 2
    # For split-screen each half output is tw × half_h.
    # Source crop must have same aspect ratio: crop_w / crop_h = tw / half_h.
    # Use 80% of frame height so there is some headroom around each face.
    split_crop_h = int(h * 0.80)
    split_crop_w = int(split_crop_h * tw / half_h)
    split_crop_h = min(split_crop_h, h)
    split_crop_w = min(split_crop_w, w)
    if split_crop_h % 2: split_crop_h -= 1
    if split_crop_w % 2: split_crop_w -= 1

    def _crop_face(frame, cx, cy, crop_w, crop_h):
        """Crop a region centred on (cx, cy) with given dimensions."""
        x0 = max(0, min(w - crop_w, int(cx - crop_w / 2)))
        # Place face at ~35% from top of crop (gives natural head-room)
        y0 = max(0, min(h - crop_h, int(cy - crop_h * 0.35)))
        return frame[y0:y0 + crop_h, x0:x0 + crop_w]

    print(f"[{job_id}] Processing frames with OpenCV DNN face detector...")
    try:
        while cap.isOpened():
            if check_cancelled and check_cancelled():
                raise RuntimeError("Task cancelled by user.")
            ret, frame = cap.read()
            if not ret:
                break
            if fi % 3 == 0:
                last_faces = detect_faces(net, frame)
            fi += 1

            dets = sorted(last_faces, key=lambda d: d[0])
            # Trigger split only when two faces are horizontally well separated
            do_split = (len(dets) >= 2 and
                        abs(dets[0][0] - dets[1][0]) > w * SPLIT)

            if do_split:
                # Assign speaker identities consistently:
                # whichever face is further LEFT is always speaker 1 (top).
                if speaker_order is None:
                    speaker_order = [0, 1]  # left face = top, right face = bottom

                i1, i2 = speaker_order
                # Guard against fewer detections than expected
                if i1 >= len(dets): i1 = 0
                if i2 >= len(dets): i2 = min(1, len(dets) - 1)

                # Smooth face positions independently
                sx1 = AD * dets[i1][0] + (1 - AD) * sx1
                sy1 = AD * dets[i1][1] + (1 - AD) * sy1
                sx2 = AD * dets[i2][0] + (1 - AD) * sx2
                sy2 = AD * dets[i2][1] + (1 - AD) * sy2

                # Crop a tight 9:8 region around each face
                top_crop    = _crop_face(frame, sx1, sy1, split_crop_w, split_crop_h)
                bottom_crop = _crop_face(frame, sx2, sy2, split_crop_w, split_crop_h)

                top_half    = cv2.resize(top_crop,    (tw, half_h))
                bottom_half = cv2.resize(bottom_crop, (tw, half_h))

                # Thin cyan divider line so the split looks intentional
                top_half[-2:, :] = (30, 200, 255)   # BGR: cyan

                final = np.vstack([top_half, bottom_half])

            else:
                # Single-speaker mode: full 9:16 crop
                speaker_order = None   # reset assignment when split ends
                fx  = dets[0][0] if dets else w / 2
                sx  = A * fx + (1 - A) * sx
                x0  = max(0, min(w - cw, int(sx - cw / 2)))
                final = cv2.resize(frame[0:h, x0:x0 + cw], (tw, th))

            try:
                proc.stdin.write(final.tobytes())
            except (IOError, ValueError):
                break
    finally:
        cap.release()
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
            clip_duration=clip_duration
        )
        if ass_ok:
            ass_escaped = tmp_ass.replace("\\", "/").replace(":", "\\:")
            # Combine: ASS captions THEN title bar on top (order matters)
            if main_title_vf:
                vf = f"ass={ass_escaped},{main_title_vf}"
            else:
                vf = f"ass={ass_escaped}"

            captioned = tmp("captioned")
            ret = safe_subprocess_run([
                "ffmpeg", "-y", "-i", current,
                "-vf", vf, "-c:a", "copy", captioned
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
            "-vf", main_title_vf, "-c:a", "copy", titled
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
            "-c:v", "libx264", "-crf", "22", "-preset", "ultrafast",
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
    os.replace(current, output_path)
    if os.path.exists(raw_clip):
        os.remove(raw_clip)
    print(f"[{job_id}] Done → {output_path}")
