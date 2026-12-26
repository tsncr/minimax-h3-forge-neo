"""Extract and apply MiniMax H3 infotext from MP4 comments and JSON sidecars (no Forge/Gradio imports)."""

import functools
import json
import math
import re
import struct

from . import upscale
from .contracts import AUDIO_SHIFT, MAX_FRAMES, align_frames

MAX_JSON_BYTES = 2 * 1024 * 1024
MAX_MP4_BOXES = 256
# Matches the Audio shift Gradio slider bounds in forge_h3/ui_media.py
SLIDER_AUDIO_SHIFT_MIN = 1.0
SLIDER_AUDIO_SHIFT_MAX = 20.0
# Matches the 2-Stage Refine steps and strength Gradio slider bounds in forge_h3/ui_accel.py
SLIDER_HIRES_STEPS_MIN = 1
SLIDER_HIRES_STEPS_MAX = 6
SLIDER_HIRES_STRENGTH_MIN = 0.20
SLIDER_HIRES_STRENGTH_MAX = 0.91

_HIRES_STEPS_RE = re.compile(r"(?:^|[\s,])([+-]?\d+)\s+steps?(?=$|[\s,@(])", re.IGNORECASE)
_HIRES_STRENGTH_RE = re.compile(
    r"@\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?nan|[+-]?inf)(?=$|[\s,(])",
    re.IGNORECASE,
)
_HIRES_REFINER_RE = re.compile(r"\(([^()]+)\)\s*$")
_DESMEAR_STEPS_RE = re.compile(r"^([+-]?\d+)\s+steps?$", re.IGNORECASE)
_DESMEAR_48FPS_RE = re.compile(r"^48\s*fps$", re.IGNORECASE)
_CONT_WINDOWS_RE = re.compile(r"^([+-]?\d+)\s+windows?$", re.IGNORECASE)
_CONT_OVERLAP_RE = re.compile(r"^overlap\s+(\d+)f?$", re.IGNORECASE)
_CONT_FADE_RE = re.compile(r"^fade\s+([+-]?\d+)f?$", re.IGNORECASE)
_CONT_FIXED_TOKENS = frozenset({"bridged", "resumed", "resumed backward", "save latent", "off"})

_MP4_TOP_BOXES = (b"ftyp", b"moov", b"free", b"wide", b"mdat")
_RECONSTRUCT_KEYS = ("frames", "seed", "steps", "width", "height", "sampler", "include_audio")
_TRUE_VALUES = {"true", "1", "yes", "on"}
_FALSE_VALUES = {"false", "0", "no", "off"}
_INFOTEXT_MARKERS = ("Steps: ", "H3 Frames: ", "Negative prompt: ")


def _iter_mp4_boxes(buf: memoryview, start: int, end: int, *, budget: list[int] | None = None):
    """Yield (box_type, data_start, box_end) for valid ISO BMFF / QuickTime boxes in [start, end)."""
    pos = max(0, start)
    limit = min(len(buf), end)
    count = 0
    while pos + 8 <= limit and count < MAX_MP4_BOXES:
        if budget is not None:
            if budget[0] <= 0:
                return
            budget[0] -= 1
        size = struct.unpack_from(">I", buf, pos)[0]
        box_type = bytes(buf[pos + 4:pos + 8])
        if size == 0:
            header_len = 8
            box_end = limit
        elif size == 1:
            if pos + 16 > limit:
                return
            large_size = struct.unpack_from(">Q", buf, pos + 8)[0]
            if large_size < 16:
                return
            header_len = 16
            box_end = pos + large_size
        else:
            if size < 8:
                return
            header_len = 8
            box_end = pos + size
        if box_end > limit or box_end <= pos:
            return
        data_start = pos + header_len
        yield box_type, data_start, box_end
        pos = box_end
        count += 1


def _decode_ilst_data(buf: memoryview, start: int, end: int, *, budget: list[int]) -> str | None:
    """Decode an iTunes ilst item's child 'data' box (type 1 = UTF-8, type 2 = UTF-16BE)."""
    for box_type, data_start, box_end in _iter_mp4_boxes(buf, start, end, budget=budget):
        if box_type != b"data":
            continue
        if box_end - data_start < 8:
            continue
        payload_len = box_end - (data_start + 8)
        if payload_len <= 0 or payload_len > MAX_JSON_BYTES:
            continue
        type_indicator = struct.unpack_from(">I", buf, data_start)[0]
        payload = bytes(buf[data_start + 8:box_end])
        if type_indicator == 1:
            text = payload.decode("utf-8", "replace").strip()
        elif type_indicator == 2:
            text = payload.decode("utf-16-be", "replace").strip()
        else:
            continue
        if text:
            return text
    return None


def _decode_qt_string(buf: memoryview, start: int, end: int) -> str | None:
    """Decode a QuickTime udta/©cmt direct string (2-byte BE length, 2-byte lang, UTF-8 text)."""
    if end - start < 4:
        return None
    length = struct.unpack_from(">H", buf, start)[0]
    text_start = start + 4
    text_end = text_start + length
    if length == 0 or length > MAX_JSON_BYTES or text_end > end:
        return None
    text = bytes(buf[text_start:text_end]).decode("utf-8", "replace").strip()
    return text or None


def _scan_ilst(buf: memoryview, start: int, end: int, *, budget: list[int]) -> tuple[str | None, str | None]:
    comment = None
    description = None
    for item_type, item_start, item_end in _iter_mp4_boxes(buf, start, end, budget=budget):
        if item_type == b"\xa9cmt" and comment is None:
            comment = _decode_ilst_data(buf, item_start, item_end, budget=budget)
        elif item_type == b"\xa9des" and description is None:
            description = _decode_ilst_data(buf, item_start, item_end, budget=budget)
    return comment, description


def _scan_meta(buf: memoryview, start: int, end: int, *, budget: list[int]) -> tuple[str | None, str | None]:
    # Try ISO BMFF FullBox layout (4-byte version+flags) first, then raw QuickTime meta without FullBox header.
    offsets = [start + 4, start] if end - start >= 4 else [start]
    desc_fallback = None
    for offset in offsets:
        saw_ilst = False
        for box_type, data_start, box_end in _iter_mp4_boxes(buf, offset, end, budget=budget):
            if box_type != b"ilst":
                continue
            saw_ilst = True
            cmt, des = _scan_ilst(buf, data_start, box_end, budget=budget)
            if cmt:
                return cmt, des or desc_fallback
            if des and desc_fallback is None:
                desc_fallback = des
        if saw_ilst:
            return None, desc_fallback
    return None, desc_fallback


def read_mp4_comment(data: bytes | bytearray | memoryview) -> str | None:
    """Read the Forge infotext comment from an MP4 byte buffer (moov/udta/meta/ilst/©cmt, with fallbacks)."""
    if not isinstance(data, (bytes, bytearray, memoryview)) or not data:
        return None
    buf = memoryview(data)
    budget = [MAX_MP4_BOXES * 4]
    desc_fallback = None
    qt_fallback = None
    for top_type, moov_start, moov_end in _iter_mp4_boxes(buf, 0, len(buf), budget=budget):
        if top_type != b"moov":
            continue
        for moov_child, udta_start, udta_end in _iter_mp4_boxes(buf, moov_start, moov_end, budget=budget):
            if moov_child != b"udta":
                continue
            for udta_child, child_start, child_end in _iter_mp4_boxes(buf, udta_start, udta_end, budget=budget):
                if udta_child == b"meta":
                    cmt, des = _scan_meta(buf, child_start, child_end, budget=budget)
                    if cmt:
                        return cmt
                    if des and desc_fallback is None:
                        desc_fallback = des
                elif udta_child == b"\xa9cmt" and qt_fallback is None:
                    qt_fallback = _decode_qt_string(buf, child_start, child_end)
    return desc_fallback or qt_fallback


def looks_like_infotext(text: str | None) -> bool:
    """True when text appears to be Forge/H3 generation infotext rather than an arbitrary MP4 comment."""
    return isinstance(text, str) and any(marker in text for marker in _INFOTEXT_MARKERS)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _single_line(value: str) -> str:
    return " ".join(value.replace("\r", " ").replace("\n", " ").split())


def reconstruct_infotext(obj: dict) -> str | None:
    """Reconstruct a Forge infotext string from a structured H3 JSON sidecar dict lacking 'infotext'."""
    if not isinstance(obj, dict):
        return None
    prompt = obj.get("prompt")
    if not isinstance(prompt, str):
        return None
    if not any(key in obj for key in _RECONSTRUCT_KEYS):
        return None

    parts: list[str] = []
    if _is_number(obj.get("steps")):
        parts.append(f"Steps: {obj['steps']:g}" if isinstance(obj["steps"], float) else f"Steps: {obj['steps']}")
    if isinstance(obj.get("sampler"), str):
        sampler = _single_line(obj["sampler"])
        if sampler:
            parts.append(f"Sampler: {sampler}")
    if isinstance(obj.get("scheduler"), str):
        scheduler = _single_line(obj["scheduler"])
        if scheduler:
            parts.append(f"Schedule type: {scheduler}")
    if _is_number(obj.get("cfg")):
        parts.append(f"CFG scale: {obj['cfg']:g}" if isinstance(obj["cfg"], float) else f"CFG scale: {obj['cfg']}")
    if _is_int(obj.get("seed")):
        parts.append(f"Seed: {obj['seed']}")
    if _is_int(obj.get("width")) and _is_int(obj.get("height")) and obj["width"] > 0 and obj["height"] > 0:
        parts.append(f"Size: {obj['width']}x{obj['height']}")
    frames = obj.get("frames")
    if _is_int(frames) and frames > 0:
        parts.append(f"H3 Frames: {frames}")
    if _is_int(obj.get("fps")) and obj["fps"] > 0:
        parts.append(f"H3 FPS: {obj['fps']}")
    if isinstance(obj.get("include_audio"), bool):
        parts.append(f"H3 Audio: {obj['include_audio']}")
    if _is_int(frames) and frames > 1:
        parts.append("H3 Output: Video")
    elif _is_int(frames) and frames == 1:
        parts.append("H3 Output: Still image")
    for json_key, info_key in (
        ("video_hires", "H3 2-Stage"),
        ("temporal_desmear", "H3 De-Smear"),
        ("attention_mode", "H3 Attention"),
        ("continuation", "H3 Continuation"),
    ):
        val = obj.get(json_key)
        if isinstance(val, str):
            cleaned = _single_line(val)
            if cleaned:
                if any(ch in cleaned for ch in (",", ":", '"')):
                    cleaned = json.dumps(cleaned, ensure_ascii=False)
                parts.append(f"{info_key}: {cleaned}")

    if not parts:
        return None
    lines = [prompt]
    neg = obj.get("negative_prompt")
    if isinstance(neg, str) and neg.strip():
        lines.append(f"Negative prompt: {neg}")
    lines.append(", ".join(parts))
    return "\n".join(lines)


def extract_json_infotext(data: bytes | bytearray | memoryview | str) -> str | None:
    """Extract infotext from an H3 JSON sidecar (prefers 'infotext', falls back to reconstruction)."""
    if isinstance(data, str):
        if len(data) > MAX_JSON_BYTES:
            return None
        if len(data.encode("utf-8", "ignore")) > MAX_JSON_BYTES:
            return None
        text = data.lstrip("\ufeff")
    elif isinstance(data, (bytes, bytearray, memoryview)):
        if len(data) > MAX_JSON_BYTES:
            return None
        try:
            text = bytes(data).decode("utf-8-sig")
        except UnicodeDecodeError:
            return None
    else:
        return None
    try:
        obj = json.loads(text)
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(obj, dict):
        return None
    raw = obj.get("infotext")
    if isinstance(raw, str) and raw.strip():
        return raw
    return reconstruct_infotext(obj)


def extract_h3_infotext(data: bytes | bytearray | memoryview) -> str | None:
    """Extract Forge infotext from H3 MP4 or JSON sidecar bytes; return None for anything else."""
    if not isinstance(data, (bytes, bytearray, memoryview)) or not data:
        return None
    mv = memoryview(data)
    if len(mv) >= 8 and bytes(mv[4:8]) in _MP4_TOP_BOXES:
        comment = read_mp4_comment(mv)
        return comment if looks_like_infotext(comment) else None
    head = bytes(mv[:256]).lstrip()
    if head.startswith(b"\xef\xbb\xbf"):
        head = head[3:].lstrip()
    if head.startswith(b"{"):
        return extract_json_infotext(mv)
    return None


def _is_still_params(params: dict) -> bool:
    if pasted_output(params) == "Still image":
        return True
    if "H3 Output" in params:
        return False
    raw = params.get("H3 Frames")
    if raw in (None, ""):
        return False
    try:
        return int(float(str(raw).strip())) == 1
    except (TypeError, ValueError, OverflowError):
        return False


def pasted_output(params: dict) -> str | None:
    """Return 'Video' or 'Still image' from parsed infotext params, or None to skip."""
    raw = params.get("H3 Output")
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if text == "video":
        return "Video"
    if text == "still image":
        return "Still image"
    return None


def pasted_audio(params: dict) -> bool | None:
    """Return bool for 'Include generated audio' from parsed infotext params, or None to skip."""
    raw = params.get("H3 Audio")
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text in _TRUE_VALUES:
        return True
    if text in _FALSE_VALUES:
        return False
    return None


def _parse_clamped_float(raw, low: float, high: float) -> float | None:
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(value):
        return None
    return min(high, max(low, value))


def pasted_audio_shift(params: dict) -> float | None:
    """Return 'H3 Audio shift' clamped to the UI slider range, defaulting to AUDIO_SHIFT for H3 Video."""
    raw = params.get("H3 Audio shift")
    if raw not in (None, ""):
        return _parse_clamped_float(raw, SLIDER_AUDIO_SHIFT_MIN, SLIDER_AUDIO_SHIFT_MAX)
    if "H3 Frames" in params and not _is_still_params(params):
        return AUDIO_SHIFT
    return None


def pasted_upscaler(params: dict, choices) -> str | None:
    """Return matching upscaler name from choices, resetting to None for H3 Video infotext without one."""
    if "H3 Upscaler" in params:
        raw = str(params["H3 Upscaler"]).strip()
        if raw in choices:
            return raw
        return None
    if "H3 Frames" in params and not _is_still_params(params):
        return upscale.OFF
    return None


def pasted_upscale_by(params: dict, max_scale: float) -> float | None:
    """Return clamped 'H3 Upscale by' factor, or None to skip."""
    raw = params.get("H3 Upscale by")
    if raw in (None, ""):
        return None
    return _parse_clamped_float(raw, 1.0, float(max_scale))


def pasted_hires_scale(params: dict) -> str | None:
    """Restore '2-Stage' toggle from 'H3 2-Stage' infotext, defaulting to Off for H3 Video without it."""
    from . import video_hires

    raw = params.get(video_hires.INFOTEXT)
    if raw not in (None, ""):
        text = str(raw).strip()
        prefix = text.split(",", 1)[0].strip()
        if prefix == video_hires.SCALE_FROM_LATENT:
            return video_hires.SCALE_OFF
        if prefix in video_hires.SCALE_CHOICES:
            return prefix
        return None
    if "H3 Frames" in params and not _is_still_params(params):
        return video_hires.SCALE_OFF
    return None


def _hires_tail(params: dict) -> str | None:
    """Return the validated tail after the scale prefix of 'H3 2-Stage', or None for still/invalid/absent."""
    from . import video_hires

    if _is_still_params(params):
        return None
    raw = params.get(video_hires.INFOTEXT)
    if raw in (None, ""):
        return None
    text = str(raw).strip()
    parts = text.split(",", 1)
    if parts[0].strip() not in video_hires.SCALE_CHOICES:
        return None
    return parts[1].strip() if len(parts) > 1 else ""


def pasted_hires_refiner(params: dict) -> str | None:
    """Restore 'Stage 2 refiner' from 'H3 2-Stage' infotext, returning None when absent/unknown/still."""
    from . import video_hires

    tail = _hires_tail(params)
    if not tail:
        return None
    match = _HIRES_REFINER_RE.search(tail)
    if not match:
        return None
    token = match.group(1).strip().lower()
    if token == "regen2k":
        return video_hires.REFINER_REGEN_2K
    if token == "current":
        return video_hires.REFINER_CURRENT
    return None


def pasted_hires_steps(params: dict) -> int | None:
    """Restore 'Refine steps' clamped to UI slider bounds (1..6) from 'H3 2-Stage' infotext."""
    tail = _hires_tail(params)
    if not tail:
        return None
    match = _HIRES_STEPS_RE.search(tail)
    if not match:
        return None
    try:
        steps = int(match.group(1))
    except (TypeError, ValueError):
        return None
    return min(SLIDER_HIRES_STEPS_MAX, max(SLIDER_HIRES_STEPS_MIN, steps))


def pasted_hires_strength(params: dict) -> float | None:
    """Restore 'Refine strength' clamped to UI slider bounds (0.20..0.91) from 'H3 2-Stage' infotext."""
    tail = _hires_tail(params)
    if not tail:
        return None
    match = _HIRES_STRENGTH_RE.search(tail)
    if not match:
        return None
    return _parse_clamped_float(match.group(1), SLIDER_HIRES_STRENGTH_MIN, SLIDER_HIRES_STRENGTH_MAX)


def _desmear_parts(params: dict) -> tuple[str, list[str]] | None:
    """Parse validated `(mode, rest_tokens)` from 'H3 De-Smear' infotext, or None if invalid/absent/still."""
    from . import temporal_desmear

    if _is_still_params(params):
        return None
    raw = params.get(temporal_desmear.INFOTEXT)
    if raw in (None, ""):
        return None
    parts = [part.strip() for part in str(raw).split(",")]
    mode = parts[0]
    if mode not in temporal_desmear.MODE_CHOICES:
        return None
    return mode, [part for part in parts[1:] if part]


def pasted_desmear_mode(params: dict) -> str | None:
    """Restore 'De-Smear' mode, resetting to Off on H3 Video infotext lacking 'H3 De-Smear'."""
    from . import temporal_desmear

    if _is_still_params(params):
        return None
    parsed = _desmear_parts(params)
    if parsed is not None:
        return parsed[0]
    raw = params.get(temporal_desmear.INFOTEXT)
    if raw not in (None, ""):
        return None
    if "H3 Frames" in params:
        return temporal_desmear.MODE_OFF
    return None


def pasted_desmear_steps(params: dict) -> int | None:
    """Restore 'De-Smear repair steps' clamped to MIN_STEPS..MAX_STEPS from 'H3 De-Smear' infotext."""
    from . import temporal_desmear

    parsed = _desmear_parts(params)
    if parsed is None:
        return None
    for part in parsed[1]:
        match = _DESMEAR_STEPS_RE.match(part)
        if match:
            try:
                steps = int(match.group(1))
            except (TypeError, ValueError):
                return None
            return min(temporal_desmear.MAX_STEPS, max(temporal_desmear.MIN_STEPS, steps))
    return None


def pasted_desmear_48fps(params: dict) -> bool | None:
    """Restore 'Output 48 fps' checkbox from 'H3 De-Smear' infotext, defaulting to False on H3 Video."""
    from . import temporal_desmear

    if _is_still_params(params):
        return None
    parsed = _desmear_parts(params)
    if parsed is not None:
        return any(_DESMEAR_48FPS_RE.match(part) for part in parsed[1])
    raw = params.get(temporal_desmear.INFOTEXT)
    if raw not in (None, ""):
        return None
    if "H3 Frames" in params:
        return False
    return None


def _cont_tokens(params: dict) -> list[str] | None:
    """Parse non-empty comma tokens from 'H3 Continuation' infotext, or None when absent/still."""
    from . import extend

    if _is_still_params(params):
        return None
    raw = params.get(extend.INFOTEXT)
    if raw in (None, ""):
        return None
    return [part.strip() for part in str(raw).split(",") if part.strip()]


def _cont_token_recognized(token: str) -> bool:
    if token.lower() in _CONT_FIXED_TOKENS:
        return True
    return bool(
        _CONT_WINDOWS_RE.match(token)
        or _CONT_OVERLAP_RE.match(token)
        or _CONT_FADE_RE.match(token)
    )


def pasted_cont_windows(params: dict) -> int | None:
    """Restore continuation 'Windows' clamped to 1..MAX_WINDOWS, defaulting to 1 on H3 Video."""
    from . import extend

    if _is_still_params(params):
        return None
    tokens = _cont_tokens(params)
    if tokens is None:
        return 1 if "H3 Frames" in params else None
    if not tokens or not any(_cont_token_recognized(tok) for tok in tokens):
        return None
    for tok in tokens:
        match = _CONT_WINDOWS_RE.match(tok)
        if match:
            try:
                windows = int(match.group(1))
            except (TypeError, ValueError):
                return None
            return min(extend.MAX_WINDOWS, max(1, windows))
    return 1


def pasted_cont_overlap(params: dict) -> str | None:
    """Restore continuation 'Overlap' dropdown label matching `extend.OVERLAP_CHOICES`."""
    from . import extend

    tokens = _cont_tokens(params)
    if not tokens:
        return None
    for tok in tokens:
        match = _CONT_OVERLAP_RE.match(tok)
        if match:
            try:
                frames = int(match.group(1))
            except (TypeError, ValueError):
                return None
            if frames in extend.OVERLAP_CHOICES:
                return extend.overlap_label(frames)
            return None
    return None


def pasted_cont_crossfade(params: dict) -> int | None:
    """Restore continuation 'Crossfade' clamped to 0..parsed_overlap_or_default (0 when overlap lacks fade)."""
    from . import extend

    tokens = _cont_tokens(params)
    if not tokens:
        return None
    saw_overlap = False
    overlap_frames = extend.DEFAULT_OVERLAP_FRAMES
    fade_frames: int | None = None
    for tok in tokens:
        ov_match = _CONT_OVERLAP_RE.match(tok)
        if ov_match:
            try:
                parsed_ov = int(ov_match.group(1))
            except (TypeError, ValueError):
                parsed_ov = -1
            if parsed_ov in extend.OVERLAP_CHOICES:
                saw_overlap = True
                overlap_frames = parsed_ov
            continue
        fade_match = _CONT_FADE_RE.match(tok)
        if fade_match:
            try:
                fade_frames = int(fade_match.group(1))
            except (TypeError, ValueError):
                return None
            continue
        if tok.lower().startswith("fade "):
            return None
    if fade_frames is not None:
        return min(overlap_frames, max(0, fade_frames))
    if saw_overlap:
        return 0
    return None


def pasted_attention_mode(params: dict) -> str | None:
    """Restore 'Attention' toggle from 'H3 Attention' infotext, defaulting to Default for H3 Video without it."""
    from . import video_hires
    from .native.veda import bridge as veda_bridge

    raw = params.get(video_hires.ATTN_INFOTEXT)
    if raw not in (None, ""):
        text = str(raw).strip()
        if text in veda_bridge.ATTN_CHOICES:
            return text
        return None
    if "H3 Frames" in params and not _is_still_params(params):
        return veda_bridge.ATTN_DEFAULT
    return None


def apply_h3_pasted_params(params: dict, *, h3_video_active: bool) -> None:
    """Map 'H3 Frames' into Forge's 'Batch size' (Frames) field only while an H3 video model is active."""
    if not isinstance(params, dict) or "H3 Frames" not in params or not h3_video_active:
        return
    if _is_still_params(params):
        params["Batch size"] = "1"
        return
    try:
        value = float(str(params["H3 Frames"]).strip())
        if not math.isfinite(value):
            return
        frames = int(value)
    except (TypeError, ValueError, OverflowError):
        return
    if frames >= 1:
        aligned = min(MAX_FRAMES, align_frames(frames))
        params["Batch size"] = str(aligned)


def wrap_image_data(original):
    """Wrap modules.images.image_data so dropped H3 MP4/JSON files yield Forge infotext."""
    if getattr(original, "_h3_wrapped", False):
        return original

    @functools.wraps(original)
    def image_data(data):
        try:
            extracted = extract_h3_infotext(data)
        except Exception:
            extracted = None
        if extracted:
            return extracted, None
        return original(data)

    image_data._h3_wrapped = True
    return image_data
