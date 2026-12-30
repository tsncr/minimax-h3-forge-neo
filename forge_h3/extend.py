"""Clean-latent overlapping continuation for MiniMax H3 video generation.

H3's video VAE maps pixel frames F = 17k + 5 to latent frames L = 5k + 2 with temporal patch spans
FRAME_PER_TOKEN = (1, 4, 4, 4, 4). Any overlap length of 5m + 2 latent frames (17m + 5 pixel frames:
5, 22, 39, 56, ...) stays phase-aligned both for forward continuation (tail sliced from end, pinned at
frame 0) and backward continuation (head sliced from start, pinned at target_frames - overlap_frames).

All helpers here are plain Python / NumPy / PyTorch (no Forge imports), so CPU tests cover them directly.
"""

import atexit
import hashlib
import html
import json
import ntpath
import os
import re
import secrets
import tempfile
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path, PureWindowsPath

import numpy as np
import torch

from .contracts import FPS, MAX_AUDIO_CROSSFADE_SECONDS, SAMPLE_RATE, H3Error, integer
from .native.layout import FRAME_PER_TOKEN, FRAME_RESCALE

# Matches forge_h3/native/streams.py and forge_h3/native/video_vae.py without importing backend/comfy_kitchen.
AUDIO_LATENTS_PER_SECOND = 40
SPATIAL = 16


def latent_frames(frames: int) -> int:
    return max(1, (frames - 5) // 17 * 5 + 2) if frames > 1 else 1


def pixel_frames(latents: int) -> int:
    return max(1, (latents - 2) // 5 * 17 + 5)

FORMAT_TAG = "forge_h3_continuation_v1"
SUFFIX = ".h3cont.safetensors"
FULL_SUFFIX = ".h3full.safetensors"
ALL_LATENT_SUFFIXES = (SUFFIX, FULL_SUFFIX)
DEFAULT_OVERLAP_FRAMES = 22
DEFAULT_CROSSFADE_FRAMES = 6
MAX_WINDOWS = 12
OVERLAP_CHOICES = (5, 22, 39, 56)
DIRECTION_FORWARD = "Forward"
DIRECTION_BACKWARD = "Backward"
DIRECTION_BRIDGE = "Bridge"
DIRECTION_LOOP = "Loop"
DIRECTION_CHOICES = (DIRECTION_FORWARD, DIRECTION_BACKWARD, DIRECTION_BRIDGE, DIRECTION_LOOP)
ANCHOR_NONE = "None"
ANCHOR_FRAME = "Frame"
ANCHOR_LATENT = "Latent"
ANCHOR_LOOP = "Loop"
ANCHOR_CHOICES = (ANCHOR_NONE, ANCHOR_FRAME, ANCHOR_LATENT)
END_ANCHOR_CHOICES = (ANCHOR_NONE, ANCHOR_FRAME, ANCHOR_LATENT, ANCHOR_LOOP)
PROMPT_SEPARATOR = re.compile(r"^\s*---+\s*$", re.MULTILINE)
VIDEO_CHANNELS = 24
AUDIO_CHANNELS = 32
AUDIO_STEREO = 2
INFOTEXT = "H3 Continuation"
LATENT_INFOTEXT = "H3 Continuation latent"
LATENT_END_INFOTEXT = "H3 Continuation end latent"


def parse_anchor_mode(value) -> str:
    """Normalize an anchor selector to 'None', 'Frame', 'Latent', or 'Loop'."""
    if value is None or value == "":
        return ANCHOR_NONE
    raw = str(value).strip().lower()
    if raw == "none":
        return ANCHOR_NONE
    if raw == "frame":
        return ANCHOR_FRAME
    if raw == "latent":
        return ANCHOR_LATENT
    if raw == "loop":
        return ANCHOR_LOOP
    raise H3Error(f"H3 anchor mode must be None, Frame, Latent, or Loop; got {value!r}.")


def parse_direction(value) -> str:
    """Normalize a continuation direction label to 'Forward', 'Backward', 'Bridge', or 'Loop'."""
    if value is None or value == "":
        return DIRECTION_FORWARD
    raw = str(value).strip().lower()
    if raw == "forward":
        return DIRECTION_FORWARD
    if raw == "backward":
        return DIRECTION_BACKWARD
    if raw == "bridge":
        return DIRECTION_BRIDGE
    if raw == "loop":
        return DIRECTION_LOOP
    raise H3Error(f"H3 Continuation direction must be Forward, Backward, Bridge, or Loop; got {value!r}.")


def overlap_label(frames: int) -> str:
    return f"{frames} frames ({frames / FPS:.2f} s)"


OVERLAP_LABELS = tuple(overlap_label(n) for n in OVERLAP_CHOICES)
DEFAULT_OVERLAP_LABEL = overlap_label(DEFAULT_OVERLAP_FRAMES)


def parse_overlap_frames(value) -> int:
    """Parse an integer frame count or a UI dropdown label like '22 frames (0.92 s)'."""
    if value is None or value == "":
        return DEFAULT_OVERLAP_FRAMES
    if isinstance(value, str):
        match = re.match(r"^\s*(\d+)", value)
        if not match:
            raise H3Error(f"H3 Continuation overlap must be one of {OVERLAP_CHOICES} frames.")
        frames = int(match.group(1))
    else:
        frames = integer(value, "Continuation overlap frames")
    validate_overlap_frames(frames)
    return frames


def validate_overlap_frames(frames: int) -> int:
    """Ensure overlap pixel frames follow 17m + 5 so the overlap latent stays phase-aligned."""
    frames = integer(frames, "Continuation overlap frames")
    if frames < 5 or (frames - 5) % 17 != 0:
        choices = ", ".join(str(n) for n in OVERLAP_CHOICES)
        raise H3Error(f"H3 Continuation overlap must follow 17m + 5 frames (for example {choices}); got {frames}.")
    return frames


def overlap_latent_t(overlap_frames: int) -> int:
    """Exact latent frame count (5m + 2) for a validated overlap pixel frame count (17m + 5)."""
    validate_overlap_frames(overlap_frames)
    return latent_frames(overlap_frames)


def overlap_audio_t(overlap_frames: int) -> int:
    """Audio latent steps at 40 Hz matching stream_shapes rounding for the overlap duration."""
    validate_overlap_frames(overlap_frames)
    return round(overlap_frames / FPS * AUDIO_LATENTS_PER_SECOND)


def overlap_audio_samples(overlap_frames: int) -> int:
    """Waveform samples at 32 kHz matching overlap_frames at 24 FPS."""
    validate_overlap_frames(overlap_frames)
    return round(overlap_frames / FPS * SAMPLE_RATE)


def _check_phase_span(span_t: int, source_t: int, anchor_start: int, *, kind: str, mismatch_msg: str) -> None:
    if span_t < 2 or (span_t - 2) % 5 != 0:
        raise H3Error(f"Continuation {kind} latent must have 5m + 2 frames for temporal phase alignment; got {span_t}.")
    if source_t < span_t:
        raise H3Error(f"Source clip has {source_t} latent frames, fewer than the {span_t}-frame overlap.")
    period = len(FRAME_PER_TOKEN)
    for offset in range(span_t):
        if FRAME_PER_TOKEN[(anchor_start + offset) % period] != FRAME_PER_TOKEN[offset % period]:
            raise H3Error(mismatch_msg)


def check_phase_alignment(source_latent_t: int, tail_latent_t: int) -> None:
    """Verify slicing tail_latent_t from the end of source_latent_t keeps FRAME_PER_TOKEN phase aligned at 0."""
    _check_phase_span(
        tail_latent_t,
        source_latent_t,
        source_latent_t - tail_latent_t,
        kind="tail",
        mismatch_msg=f"Temporal phase mismatch when slicing {tail_latent_t} latent frames from a {source_latent_t}-frame clip.",
    )


def check_head_phase_alignment(source_latent_t: int, head_latent_t: int, target_latent_t: int) -> None:
    """Verify pinning head_latent_t at the end of target_latent_t keeps FRAME_PER_TOKEN phase aligned."""
    start = target_latent_t - head_latent_t
    _check_phase_span(
        head_latent_t,
        source_latent_t,
        start,
        kind="head",
        mismatch_msg=(
            f"Temporal phase mismatch when anchoring {head_latent_t} head latent frames at offset {start} "
            f"of a {target_latent_t}-frame clip."
        ),
    )
    if target_latent_t <= head_latent_t:
        raise H3Error(
            f"Target clip has {target_latent_t} latent frames; must be longer than the {head_latent_t}-frame overlap."
        )


def _to_cpu_float(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.device.type == "cpu" and tensor.dtype == torch.float32 and not tensor.requires_grad:
        return tensor
    return tensor.detach().cpu().float()


def _ensure_finite(tensor: torch.Tensor, label: str) -> None:
    if not tensor.numel():
        return
    if not (bool(torch.isfinite(tensor.amax())) and bool(torch.isfinite(tensor.amin()))):
        raise H3Error(f"{label} contains NaN or Inf values.")


# Linear crossfade widths for latent seam stitching (audio: 2 steps = 50 ms at 40 Hz).
VIDEO_LATENT_BLEND_FRAMES = 2
AUDIO_LATENT_BLEND_STEPS = 2
# Phase-aligned TAEH3 boundary warm-up slice lengths (5*1+2 and 5*3+2).
TAEH3_FIRST_SLICE_LATENTS = 7
TAEH3_LAST_SLICE_LATENTS = 17


def _validate_video_shape(shape: tuple[int, ...], label: str) -> None:
    if len(shape) != 5 or shape[0] != 1 or shape[1] != VIDEO_CHANNELS:
        raise H3Error(f"{label} must have shape [1, {VIDEO_CHANNELS}, T, H, W]; got {shape}.")
    if shape[2] < 2 or (shape[2] - 2) % 5 != 0:
        raise H3Error(f"{label} temporal length must follow 5k + 2; got {shape[2]}.")
    if shape[3] <= 0 or shape[4] <= 0:
        raise H3Error(f"{label} spatial size must be positive; got {shape}.")


def _validate_audio_shape(shape: tuple[int, ...], label: str) -> None:
    if len(shape) != 4 or shape[0] != 1 or shape[1] != AUDIO_CHANNELS or shape[2] != AUDIO_STEREO:
        raise H3Error(f"{label} must have shape [1, {AUDIO_CHANNELS}, {AUDIO_STEREO}, T]; got {shape}.")
    if shape[3] < 1:
        raise H3Error(f"{label} is empty.")


def validate_video_latent(video_latent: torch.Tensor, label: str = "Video latent") -> torch.Tensor:
    _validate_video_shape(tuple(video_latent.shape), label)
    _ensure_finite(video_latent, label)
    return video_latent


def validate_audio_latent(audio_latent: torch.Tensor | None, label: str = "Audio latent") -> torch.Tensor | None:
    if audio_latent is None:
        return None
    _validate_audio_shape(tuple(audio_latent.shape), label)
    _ensure_finite(audio_latent, label)
    return audio_latent


def _slice_overlap(video_latent: torch.Tensor, audio_latent: torch.Tensor | None, overlap_frames: int, *,
                   from_end: bool, anchor_frame: int, vt: int) -> dict:
    v_slice = video_latent[:, :, -vt:, :, :] if from_end else video_latent[:, :, :vt, :, :]
    result = {
        "resolved_frame_index": anchor_frame,
        "latent": v_slice.detach().cpu().float().contiguous(),
        "overlap_frames": int(overlap_frames),
    }
    if audio_latent is not None:
        at = overlap_audio_t(overlap_frames)
        if audio_latent.shape[-1] < at:
            raise H3Error(
                f"Source audio latent has {audio_latent.shape[-1]} steps, fewer than the {at} steps needed "
                f"for a {overlap_frames}-frame overlap."
            )
        if from_end:
            source_frames = pixel_frames(video_latent.shape[2])
            expected_tot_at = round(source_frames / FPS * AUDIO_LATENTS_PER_SECOND)
            if audio_latent.shape[-1] == expected_tot_at:
                start_at = round((source_frames - overlap_frames) / FPS * AUDIO_LATENTS_PER_SECOND)
                a_slice = audio_latent[:, :, :, start_at:]
            else:
                a_slice = audio_latent[:, :, :, -at:]
        else:
            a_slice = audio_latent[:, :, :, :at]
        result["audio_latent"] = a_slice.detach().cpu().float().contiguous()
    return result


def slice_tail(video_latent: torch.Tensor, audio_latent: torch.Tensor | None, overlap_frames: int) -> dict:
    """Slice a phase-aligned clean-latent tail (video + optional audio) to pin at frame 0 of the next window."""
    validate_video_latent(video_latent, "Source video latent")
    audio_latent = validate_audio_latent(audio_latent, "Source audio latent")
    vt = overlap_latent_t(overlap_frames)
    check_phase_alignment(video_latent.shape[2], vt)
    return _slice_overlap(video_latent, audio_latent, overlap_frames, from_end=True, anchor_frame=0, vt=vt)


def slice_head(video_latent: torch.Tensor, audio_latent: torch.Tensor | None, overlap_frames: int,
               target_frames: int) -> dict:
    """Slice a phase-aligned clean-latent head (video + optional audio) to pin at the end of a preceding window."""
    validate_video_latent(video_latent, "Source video latent")
    audio_latent = validate_audio_latent(audio_latent, "Source audio latent")
    vt = overlap_latent_t(overlap_frames)
    target_f = integer(target_frames, "Target frames")
    if target_f <= overlap_frames:
        raise H3Error(f"H3 Frames ({target_f}) must be greater than Continuation overlap ({overlap_frames}).")
    check_head_phase_alignment(video_latent.shape[2], vt, latent_frames(target_f))
    return _slice_overlap(
        video_latent, audio_latent, overlap_frames, from_end=False, anchor_frame=target_f - int(overlap_frames), vt=vt
    )


def pack_guide_latents(guide_latents: dict, shapes) -> dict:
    """Validate and shape a raw clean-latent guide dict for Generation.keyframes.

    Supports forward continuation (anchored at frame 0) and backward continuation
    (anchored at target_frames - overlap_frames).
    """
    video = validate_video_latent(guide_latents["latent"], "Continuation video latent")
    if video.shape[2] >= shapes.video[2]:
        raise H3Error(
            f"Continuation overlap ({pixel_frames(video.shape[2])} frames) must be shorter than the target clip "
            f"({pixel_frames(shapes.video[2])} frames)."
        )
    if video.shape[3:] != shapes.video[3:]:
        got_h, got_w = video.shape[3] * SPATIAL, video.shape[4] * SPATIAL
        exp_h, exp_w = shapes.video[3] * SPATIAL, shapes.video[4] * SPATIAL
        raise H3Error(f"Continuation latent size is {got_w}x{got_h}, but this generation is {exp_w}x{exp_h}.")
    index = integer(guide_latents.get("resolved_frame_index", 0), "Continuation guide frame")
    expected_tail_index = pixel_frames(shapes.video[2]) - pixel_frames(video.shape[2])
    if index not in (0, expected_tail_index):
        raise H3Error(
            f"Clean-latent continuation guides must anchor at frame 0 (forward) or {expected_tail_index} (backward); "
            f"got {index}."
        )
    if index == expected_tail_index:
        check_head_phase_alignment(video.shape[2], video.shape[2], shapes.video[2])
    packed = {"resolved_frame_index": index, "latent": video.detach().cpu().float().contiguous()}
    audio = validate_audio_latent(guide_latents.get("audio_latent"), "Continuation audio latent")
    if audio is not None and shapes.audio[-1] > 0:
        room = int(shapes.audio[-1] - FRAME_RESCALE * index)
        if room < 1:
            raise H3Error("Continuation guide is past the end of the target clip's audio.")
        packed["audio_latent"] = audio[..., :room].detach().cpu().float().contiguous()
    return packed


def pack_guide_latents_list(guide_latents: dict | list[dict] | tuple[dict, ...] | None, shapes) -> list[dict]:
    """Validate one or more clean-latent guides for Generation.keyframes (single, forward, backward, or bridge)."""
    if guide_latents is None:
        return []
    items = [guide_latents] if isinstance(guide_latents, dict) else list(guide_latents)
    if not items:
        return []
    packed = [pack_guide_latents(item, shapes) for item in items]
    if len(packed) > 1:
        indices = [g["resolved_frame_index"] for g in packed]
        if len(indices) != len(set(indices)):
            raise H3Error("Clean-latent continuation guides cannot anchor at the same frame index.")
        total_lat_t = sum(int(g["latent"].shape[2]) for g in packed)
        if total_lat_t >= shapes.video[2]:
            combined_f = sum(pixel_frames(int(g["latent"].shape[2])) for g in packed)
            raise H3Error(
                f"Combined continuation overlaps ({combined_f} frames) "
                f"must leave room inside the target clip ({pixel_frames(shapes.video[2])} frames)."
            )
    return packed


def parse_window_prompts(base_prompt: str, extra_prompts: str | None, windows: int) -> list[str]:
    """Return exactly `windows` prompts: Window 1 is base_prompt; later windows come from extra_prompts
    split on lines containing only '---' (repeating the last provided prompt if fewer blocks are given)."""
    base = base_prompt or ""
    if windows <= 1:
        return [base]
    blocks = [part.strip() for part in PROMPT_SEPARATOR.split(extra_prompts or "") if part.strip()]
    result = [base]
    for idx in range(1, windows):
        if idx - 1 < len(blocks):
            result.append(blocks[idx - 1])
        else:
            result.append(result[-1])
    return result


def split_inline_prompts(prompt: str | None) -> list[str]:
    """Split a main prompt on lone '---' lines into non-empty stripped window prompts."""
    if not prompt:
        return []
    return [part.strip() for part in PROMPT_SEPARATOR.split(prompt) if part.strip()]


LORA_TAG_RE = re.compile(r"<(?:lora|lyco):[^>]+>", re.IGNORECASE)


def _lora_tag_key(tag: str) -> str:
    """Return the lowercased LoRA name (second ':'-delimited field) for deduplication."""
    inner = tag[1:-1] if tag.startswith("<") and tag.endswith(">") else tag
    parts = inner.split(":")
    return parts[1].strip().lower() if len(parts) >= 2 else inner.strip().lower()


def extract_lora_tags(prompt: str | None) -> list[str]:
    """Extract deduplicated <lora:...>/<lyco:...> tags in first-seen key order (later tag wins)."""
    if not prompt:
        return []
    ordered: dict[str, str] = {}
    for match in LORA_TAG_RE.finditer(prompt):
        tag = match.group(0).strip()
        key = _lora_tag_key(tag)
        if key:
            ordered[key] = tag
    return list(ordered.values())


def strip_lora_tags(prompt: str | None) -> str:
    """Remove <lora:...>/<lyco:...> tags while preserving newlines, blank lines, and H3 tags like <Picture 1>."""
    if not prompt:
        return ""
    stripped = LORA_TAG_RE.sub("", prompt)
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in stripped.splitlines()]
    return "\n".join(lines).strip()


def merge_lora_tags(latent_tags: list[str], prompt_tags: list[str], *, override: bool = False) -> list[str]:
    """Combine latent and prompt LoRA tags; override=True ignores latent_tags completely."""
    if override:
        return extract_lora_tags(" ".join(prompt_tags))
    return extract_lora_tags(" ".join([*latent_tags, *prompt_tags]))


def prepend_lora_tags(tags: list[str], text: str) -> str:
    """Prepend LoRA tags cleanly before scene prompt text without stray whitespace."""
    tag_str = " ".join(tag.strip() for tag in tags if tag and tag.strip())
    body = (text or "").strip()
    if tag_str and body:
        return f"{tag_str} {body}"
    return tag_str or body


def attach_lora_tags_if_missing(prompt: str, reference_prompt: str) -> str:
    """Preserve Window-0 LoRA tags on a saved single-window .h3cont prompt when the window prompt omits them."""
    body = prompt or ""
    if extract_lora_tags(body):
        return body
    ref_tags = extract_lora_tags(reference_prompt)
    if not ref_tags:
        return body
    return prepend_lora_tags(ref_tags, body)


def resolve_inline_prompts(settings: "ContinuationSettings", main_prompt: str | None) -> tuple["ContinuationSettings", str, bool]:
    """If the user put '---' window separators directly in the main prompt (and left Next window prompts empty),
    split Window 1 out as the main prompt and promote Windows 2+ into ContinuationSettings.

    Returns (updated_settings, first_window_prompt, was_split).
    """
    raw = main_prompt or ""
    if (settings.window_prompts or "").strip():
        return settings, raw, False
    blocks = split_inline_prompts(raw)
    if len(blocks) <= 1:
        return settings, raw, False
    eff_windows = min(MAX_WINDOWS, len(blocks)) if settings.windows <= 1 else settings.windows
    updated = replace(
        settings,
        save_latent=True,
        windows=eff_windows,
        window_prompts="\n\n---\n\n".join(blocks[1:]),
    )
    return updated, blocks[0], True


def continuation_path_for(video_path: str | Path) -> Path:
    """Sidecar path for the saved clean-latent checkpoint next to an exported MP4."""
    target = Path(video_path)
    return target.with_name(target.stem + SUFFIX)


def full_latent_path_for(video_path: str | Path) -> Path:
    """Sidecar path for the full stitched multi-window latent checkpoint (accepts `.mp4` or `.h3cont`/`.h3full`)."""
    target = Path(video_path)
    name = target.name
    lower = name.lower()
    for suffix in ALL_LATENT_SUFFIXES:
        if lower.endswith(suffix.lower()):
            return target.with_name(name[:-len(suffix)] + FULL_SUFFIX)
    return target.with_name(target.stem + FULL_SUFFIX)


def extract_file_path(file_obj) -> str:
    """Normalize a Gradio File value (dict, PathLike, FileData/file-like, or str) into a path string."""
    if isinstance(file_obj, os.PathLike):
        return os.fsdecode(file_obj).strip()
    if isinstance(file_obj, dict):
        return str(file_obj.get("path") or file_obj.get("name") or "").strip()
    path_attr = getattr(file_obj, "path", None)
    if path_attr:
        return str(path_attr).strip()
    if hasattr(file_obj, "name"):
        return str(file_obj.name or "").strip()
    return str(file_obj or "").strip()


def _parse_meta_int(meta: dict, key: str, default: int, source_name: str) -> int:
    raw = meta.get(key)
    if raw in (None, ""):
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        raise H3Error(f"{source_name} has invalid metadata field '{key}': {raw!r}.") from None


def _parse_window_specs(raw: str | None) -> tuple[dict, ...]:
    """Safely parse optional window_specs JSON metadata from a checkpoint header."""
    if not raw:
        return ()
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return ()
    if not isinstance(data, list):
        return ()
    parsed: list[dict] = []
    for item in data:
        if not isinstance(item, dict):
            return ()
        try:
            start_lat = int(item["start_lat"])
            end_lat = int(item["end_lat"])
            frames = int(item["frames"])
            overlap = int(item.get("overlap_frames", 0))
            seed = int(item.get("seed", 0))
        except (KeyError, TypeError, ValueError):
            return ()
        if start_lat < 0 or end_lat <= start_lat or frames <= 0 or overlap < 0:
            return ()
        parsed.append({
            "start_lat": start_lat,
            "end_lat": end_lat,
            "frames": frames,
            "overlap_frames": overlap,
            "prompt": str(item.get("prompt") or ""),
            "seed": seed,
        })
    return tuple(parsed)


@dataclass
class ContinuationState:
    """A loaded clean-latent continuation checkpoint."""
    path: Path
    video_latent: torch.Tensor
    audio_latent: torch.Tensor | None
    frames: int
    width: int
    height: int
    seed: int = 0
    previous_video: str = ""
    window_index: int = 0
    total_frames: int = 0
    is_full: bool = False
    window_specs: tuple[dict, ...] = ()
    direction: str = DIRECTION_FORWARD


def is_loop_checkpoint(source_or_summary) -> bool:
    """Return True if a checkpoint was saved by a Loop run (explicit direction or legacy -loop.mp4 link)."""
    if source_or_summary is None:
        return False
    if str(getattr(source_or_summary, "direction", "") or "") == DIRECTION_LOOP:
        return True
    prev = str(getattr(source_or_summary, "previous_video", "") or "").strip().lower()
    return prev.endswith("-loop.mp4")


def is_partial_multiclip_checkpoint(source_or_summary) -> bool:
    """Return True when a single-window .h3cont only holds the tail of a longer stitched/multi-window clip."""
    if source_or_summary is None or bool(getattr(source_or_summary, "is_full", False)):
        return False
    frames = int(getattr(source_or_summary, "frames", 0) or 0)
    total = int(getattr(source_or_summary, "total_frames", 0) or 0)
    return total > frames > 0


_GRADIO_HASH_RE = re.compile(r"[0-9a-f]{8,64}")


def _is_windows_abs(raw: str) -> bool:
    norm = raw.replace("/", "\\")
    return raw.startswith("\\") or norm.startswith("\\\\") or bool(ntpath.splitdrive(norm)[0])


def _has_windows_drive(raw: str) -> bool:
    norm = raw.replace("/", "\\")
    return bool(ntpath.splitdrive(norm)[0]) and not norm.startswith("\\\\")


def _is_gradio_temp_path(raw: str) -> bool:
    parts = [p.lower() for p in re.split(r"[\\/]+", raw) if p]
    for idx, part in enumerate(parts):
        if part != "gradio":
            continue
        if idx > 0 and parts[idx - 1] in ("temp", "tmp", "t", "cache"):
            return True
        if idx + 1 < len(parts) and _GRADIO_HASH_RE.fullmatch(parts[idx + 1]):
            return True
    return False


def _safe_basename(raw: str) -> str:
    name = ntpath.basename(raw.replace("/", "\\")).strip()
    if not name or name in (".", "..") or "\x00" in name or ":" in name:
        return ""
    return name


def _normalize_relative_posix(raw: str) -> str:
    parts = [p for p in raw.replace("\\", "/").split("/") if p and p != "."]
    if not parts or any(p == ".." for p in parts):
        return ""
    return "/".join(parts)


def portable_video_path(
    video_path: str | Path | None,
    *,
    base_dir: str | Path | None = None,
    allowed_roots=(),
    relative: bool = True,
) -> str:
    """Format a video path for checkpoint/sidecar metadata as a portable POSIX relative path.

    When `relative=True` (default):
    - Gradio temp paths (`C:\\Users\\...\\Temp\\gradio\\...`, `/tmp/gradio/...`) are never stored raw; only
      the basename (or `""`) is returned.
    - Paths containing `..` traversal segments return `""`.
    - Paths inside `base_dir` (e.g. checkpoint/sidecar parent) or any root in `allowed_roots` are stored as a
      POSIX-style relative path (e.g. `00042-12345.mp4` or `2026-12-26/00042-12345.mp4`).
    - Any other absolute host/UNC/backslash-rooted path is redacted to its basename (or `""`) so drive letters
      and usernames never leak into `.h3cont`/`.h3full` headers or `.json` sidecars.
    When `relative=False`, returns the raw stripped string unchanged for legacy compatibility.
    """
    raw = str(video_path or "").strip()
    if not raw or "\x00" in raw:
        return ""
    if not relative:
        return raw
    if ".." in [p for p in re.split(r"[\\/]+", raw) if p]:
        return ""
    if _is_gradio_temp_path(raw):
        return _safe_basename(raw)

    is_win_abs = _is_windows_abs(raw)
    is_posix_abs = raw.startswith("/")
    if not is_win_abs and not is_posix_abs:
        return _normalize_relative_posix(raw)

    # UNC (`\\host\share\...`) or drive-less rooted Windows path (`\Users\Alice\...`) -> redact to basename.
    if raw.replace("/", "\\").startswith("\\\\") or raw.startswith("\\"):
        return _safe_basename(raw)

    # Cross-platform pure-Windows relative computation (works on Linux too when testing Windows paths).
    if _has_windows_drive(raw):
        win_candidate = PureWindowsPath(raw)
        if base_dir:
            base_str = str(base_dir).strip()
            if _has_windows_drive(base_str):
                try:
                    rel = win_candidate.relative_to(PureWindowsPath(base_str))
                    if rel.parts and ".." not in rel.parts:
                        return rel.as_posix()
                except ValueError:
                    pass
        win_matches: list[tuple[int, str]] = []
        for root in allowed_roots or ():
            root_str = str(root or "").strip()
            if not root_str or not _has_windows_drive(root_str):
                continue
            try:
                rel = win_candidate.relative_to(PureWindowsPath(root_str))
                if rel.parts and ".." not in rel.parts:
                    win_matches.append((len(rel.parts), rel.as_posix()))
            except ValueError:
                continue
        if win_matches:
            win_matches.sort(key=lambda item: item[0])
            return win_matches[0][1]

    if os.name == "nt" or not is_win_abs:
        try:
            candidate = Path(raw).resolve()
        except (OSError, ValueError):
            return _safe_basename(raw)
        if base_dir:
            try:
                base = Path(base_dir).resolve()
                if candidate.is_relative_to(base):
                    rel = candidate.relative_to(base)
                    if rel.parts and ".." not in rel.parts:
                        return rel.as_posix()
            except (OSError, ValueError):
                pass
        matches: list[tuple[int, str]] = []
        for root in allowed_roots or ():
            if not root:
                continue
            try:
                root_resolved = Path(root).resolve()
                if candidate.is_relative_to(root_resolved):
                    rel = candidate.relative_to(root_resolved)
                    if rel.parts and ".." not in rel.parts:
                        matches.append((len(rel.parts), rel.as_posix()))
            except (OSError, ValueError):
                continue
        if matches:
            matches.sort(key=lambda item: item[0])
            return matches[0][1]

    return _safe_basename(raw)


def resolve_previous_video(state: ContinuationState, allowed_roots=(),
                           label: str = "previous video") -> tuple[Path | None, str]:
    """Validate previous_video metadata from a checkpoint before passing it to FFmpeg.

    Supports portable POSIX/Windows relative paths (resolved against `state.path.parent` and every root in
    `allowed_roots`) as well as legacy absolute paths inside those roots, while rejecting `..` path traversal,
    symlinks escaping allowed roots, null bytes, and UNC network paths.
    """
    raw = (state.previous_video or "").strip()
    if not raw:
        return None, ""
    cap_label = label[:1].upper() + label[1:]
    if "\x00" in raw:
        return None, f"Skipped stitching {label} (invalid path)."
    if raw.replace("/", "\\").startswith("\\\\"):
        return None, f"Skipped stitching {label} (network path blocked)."
    raw_parts = [p for p in re.split(r"[\\/]+", raw) if p]
    if ".." in raw_parts:
        return None, f"Skipped stitching {label} (path traversal blocked)."

    roots: list[Path] = []
    seen_roots: set[Path] = set()
    for root in (state.path.parent, *(allowed_roots or ())):
        if not root:
            continue
        try:
            resolved_root = Path(root).resolve()
        except (OSError, ValueError):
            continue
        if resolved_root not in seen_roots:
            seen_roots.add(resolved_root)
            roots.append(resolved_root)

    is_win_abs = _is_windows_abs(raw)
    is_posix_abs = raw.startswith("/")
    if not is_win_abs and not is_posix_abs:
        rel_posix = "/".join(p for p in raw.replace("\\", "/").split("/") if p and p != ".")
        if not rel_posix:
            return None, f"Skipped stitching {label} (invalid path)."
        for root in roots:
            candidate = root / rel_posix
            try:
                resolved = candidate.resolve(strict=True)
            except (OSError, ValueError):
                continue
            if not any(resolved.is_relative_to(r) for r in roots):
                return None, f"Skipped stitching {label} outside checkpoint/output directory: {resolved.name}"
            if not resolved.is_file() or resolved.suffix.lower() != ".mp4":
                return None, f"Skipped stitching {label} (not an .mp4 file): {resolved.name}"
            return resolved, ""
        return None, f"{cap_label} not found for stitching: {_safe_basename(rel_posix) or rel_posix}"

    if os.name != "nt" and is_win_abs:
        return None, f"{cap_label} not found for stitching: {_safe_basename(raw) or raw}"

    candidate = Path(raw)
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, ValueError):
        return None, f"{cap_label} not found for stitching: {candidate.name}"
    if not resolved.is_file() or resolved.suffix.lower() != ".mp4":
        return None, f"Skipped stitching {label} (not an .mp4 file): {resolved.name}"
    if not any(resolved.is_relative_to(root) for root in roots):
        return None, f"Skipped stitching {label} outside checkpoint/output directory: {resolved.name}"
    return resolved, ""


def save_checkpoint(path: str | Path, video_latent: torch.Tensor, audio_latent: torch.Tensor | None = None, *,
                    frames: int, width: int, height: int, seed: int = 0, previous_video: str = "",
                    window_index: int = 0, total_frames: int = 0, is_full: bool = False,
                    window_specs: list[dict] | tuple[dict, ...] | None = None,
                    direction: str = DIRECTION_FORWARD) -> str:
    """Atomically write exact float32 video/audio latents via safetensors (no pickle)."""
    from safetensors.torch import save_file

    video_latent = validate_video_latent(video_latent, "Video latent").detach().cpu().float().contiguous()
    audio_latent = validate_audio_latent(audio_latent, "Audio latent")
    tensors = {"video_latent": video_latent}
    if audio_latent is not None:
        tensors["audio_latent"] = audio_latent.detach().cpu().float().contiguous()
    metadata = {
        "format": FORMAT_TAG,
        "fps": str(FPS),
        "frames": str(int(frames)),
        "width": str(int(width)),
        "height": str(int(height)),
        "has_audio": "1" if audio_latent is not None else "0",
        "seed": str(int(seed)),
        "previous_video": str(previous_video or ""),
        "window_index": str(int(window_index)),
        "total_frames": str(int(total_frames or frames)),
        "full_clip": "1" if is_full else "0",
        "direction": str(direction or DIRECTION_FORWARD),
    }
    if window_specs:
        metadata["window_specs"] = json.dumps(list(window_specs), ensure_ascii=False)
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        save_file(tensors, str(tmp), metadata=metadata)
        os.replace(tmp, target)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return str(target)


def save_single_window_checkpoint(
    path: str | Path,
    video_latent: torch.Tensor,
    audio_latent: torch.Tensor | None,
    *,
    width: int,
    height: int,
    prompt: str,
    seed: int = 0,
    reference_prompt: str = "",
    frames: int | None = None,
    previous_video: str = "",
    window_index: int = 0,
    total_frames: int = 0,
    direction: str = DIRECTION_FORWARD,
) -> str:
    """Save a single-window .h3cont checkpoint with 1-entry window_specs (preserving active LoRA tags)."""
    lat_t = int(video_latent.shape[2])
    win_frames = int(frames) if frames is not None else pixel_frames(lat_t)
    stored_prompt = attach_lora_tags_if_missing(prompt, reference_prompt)
    return save_checkpoint(
        path,
        video_latent,
        audio_latent,
        frames=win_frames,
        width=width,
        height=height,
        seed=seed,
        previous_video=previous_video,
        window_index=window_index,
        total_frames=total_frames or win_frames,
        window_specs=[window_spec_entry(0, lat_t, overlap_frames=0, prompt=stored_prompt, seed=seed)],
        direction=direction,
    )


def save_full_clip_checkpoint(
    path: str | Path,
    video_latent: torch.Tensor,
    audio_latent: torch.Tensor | None,
    *,
    width: int,
    height: int,
    seed: int = 0,
    window_specs: list[dict] | tuple[dict, ...],
    previous_video: str = "",
    window_index: int = 0,
    total_frames: int = 0,
    direction: str = DIRECTION_FORWARD,
) -> str:
    """Save a combined multi-window .h3full checkpoint with validated full pixel frame count."""
    clip_frames = pixel_frames(int(video_latent.shape[2]))
    return save_checkpoint(
        path,
        video_latent,
        audio_latent,
        frames=clip_frames,
        width=width,
        height=height,
        seed=seed,
        previous_video=previous_video,
        window_index=window_index,
        total_frames=total_frames or clip_frames,
        is_full=True,
        window_specs=window_specs,
        direction=direction,
    )


@dataclass(frozen=True)
class CheckpointSummary:
    """Header-only metadata for a continuation checkpoint (no tensor deserialization)."""
    path: Path
    frames: int
    width: int
    height: int
    has_audio: bool
    seed: int = 0
    previous_video: str = ""
    window_index: int = 0
    total_frames: int = 0
    is_full: bool = False
    window_specs: tuple[dict, ...] = ()
    direction: str = DIRECTION_FORWARD


def _read_checkpoint(path: str | Path, *, load_tensors: bool):
    """Validate a continuation checkpoint in a single safe_open pass; load tensors only when requested."""
    from safetensors import safe_open

    try:
        source = Path(path).expanduser().resolve()
    except (OSError, ValueError) as exc:
        raise H3Error(f"Could not resolve continuation latent path: {exc}") from None
    if not source.is_file():
        raise H3Error(f"Continuation latent file does not exist: {source.name}")
    try:
        with safe_open(str(source), framework="pt", device="cpu") as reader:
            meta = reader.metadata() or {}
            keys = set(reader.keys())
            if meta.get("format") != FORMAT_TAG:
                raise H3Error(f"{source.name} is not an H3 continuation latent file (missing {FORMAT_TAG} header).")
            fps = _parse_meta_int(meta, "fps", FPS, source.name)
            if fps != FPS:
                raise H3Error(f"{source.name} uses {fps} FPS, expected {FPS} FPS.")
            if "video_latent" not in keys:
                raise H3Error(f"{source.name} is missing 'video_latent'.")
            video_shape = tuple(reader.get_slice("video_latent").get_shape())
            has_audio = "audio_latent" in keys
            audio_shape = tuple(reader.get_slice("audio_latent").get_shape()) if has_audio else None

            _validate_video_shape(video_shape, f"{source.name} video_latent")
            if meta.get("has_audio") == "1" and not has_audio:
                raise H3Error(f"{source.name} declares audio, but 'audio_latent' is missing.")
            if meta.get("has_audio") == "0" and has_audio:
                raise H3Error(f"{source.name} declares no audio, but 'audio_latent' is present.")
            if audio_shape is not None:
                _validate_audio_shape(audio_shape, f"{source.name} audio_latent")
            expected_frames = pixel_frames(video_shape[2])
            frames = _parse_meta_int(meta, "frames", expected_frames, source.name)
            if frames != expected_frames:
                raise H3Error(f"{source.name} reports {frames} frames, but its latent holds {expected_frames}.")
            width = _parse_meta_int(meta, "width", video_shape[4] * SPATIAL, source.name)
            height = _parse_meta_int(meta, "height", video_shape[3] * SPATIAL, source.name)
            if width % SPATIAL or height % SPATIAL or (height // SPATIAL, width // SPATIAL) != video_shape[3:]:
                raise H3Error(f"{source.name} reports {width}x{height}, inconsistent with latent shape {video_shape}.")
            total_frames = max(frames, _parse_meta_int(meta, "total_frames", frames, source.name))
            seed = _parse_meta_int(meta, "seed", 0, source.name)
            previous_video = str(meta.get("previous_video") or "")
            window_index = _parse_meta_int(meta, "window_index", 0, source.name)
            is_full = meta.get("full_clip") == "1" or source.name.lower().endswith(FULL_SUFFIX.lower())
            window_specs = _parse_window_specs(meta.get("window_specs"))
            raw_direction = str(meta.get("direction") or DIRECTION_FORWARD)
            direction = raw_direction if raw_direction in DIRECTION_CHOICES else DIRECTION_FORWARD

            if not load_tensors:
                return CheckpointSummary(
                    path=source,
                    frames=frames,
                    width=width,
                    height=height,
                    has_audio=has_audio,
                    seed=seed,
                    previous_video=previous_video,
                    window_index=window_index,
                    total_frames=total_frames,
                    is_full=is_full,
                    window_specs=window_specs,
                    direction=direction,
                )
            video = reader.get_tensor("video_latent").float()
            audio = reader.get_tensor("audio_latent").float() if has_audio else None
    except H3Error:
        raise
    except Exception as exc:
        raise H3Error(f"Could not read continuation latent file {source.name}: {exc}") from None

    video = validate_video_latent(video, f"{source.name} video_latent")
    audio = validate_audio_latent(audio, f"{source.name} audio_latent")
    return ContinuationState(
        path=source,
        video_latent=video,
        audio_latent=audio,
        frames=frames,
        width=width,
        height=height,
        seed=seed,
        previous_video=previous_video,
        window_index=window_index,
        total_frames=total_frames,
        is_full=is_full,
        window_specs=window_specs,
        direction=direction,
    )


def inspect_checkpoint(path: str | Path) -> CheckpointSummary:
    """Validate and summarize a continuation checkpoint strictly from its safetensors header."""
    return _read_checkpoint(path, load_tensors=False)


def load_checkpoint(path: str | Path) -> ContinuationState:
    """Load and validate a clean-latent continuation safetensors checkpoint."""
    return _read_checkpoint(path, load_tensors=True)


def _mix_video_seam(
    prev_region: np.ndarray,
    next_region: np.ndarray,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    blend = len(prev_region)
    dst = out if out is not None else np.empty(prev_region.shape, dtype=np.uint8)
    denom = np.float32(blend + 1)
    for i in range(blend):
        # Interior linear ramp endpoints stay strictly inside (0, 1) so every blended frame contributes.
        a = np.float32(i + 1) / denom
        one_minus_a = np.float32(1.0) - a
        buf = prev_region[i].astype(np.float32)
        buf *= one_minus_a
        buf += next_region[i].astype(np.float32) * a
        np.rint(buf, out=buf)
        np.clip(buf, 0.0, 255.0, out=buf)
        dst[i] = buf.astype(np.uint8)
    return dst


def _mix_audio_seam(prev_region: np.ndarray, next_region: np.ndarray) -> np.ndarray:
    blend = prev_region.shape[1]
    theta = (np.arange(1, blend + 1, dtype=np.float32) / float(blend + 1)) * (np.pi * 0.5)
    return np.clip(prev_region * np.cos(theta)[None, :] + next_region * np.sin(theta)[None, :], -1.0, 1.0)


def _audio_blend_counts(overlap_frames: int, crossfade_frames: int) -> tuple[int, int]:
    overlap_samples = overlap_audio_samples(overlap_frames)
    raw_blend = round(max(0, min(crossfade_frames, overlap_frames)) / FPS * SAMPLE_RATE)
    max_blend = round(MAX_AUDIO_CROSSFADE_SECONDS * SAMPLE_RATE)
    blend_samples = min(raw_blend, max_blend) if raw_blend > 0 else 0
    return overlap_samples, blend_samples


def blend_video_append(accumulated: np.ndarray, next_frames: np.ndarray, overlap_frames: int,
                       crossfade_frames: int = 0) -> np.ndarray:
    """Append next_frames onto accumulated, trimming overlap_frames and optionally crossfading the seam.

    Both arrays are uint8 [T, H, W, 3]. When crossfade_frames > 0, the last `b` frames of `accumulated`
    blend linearly into `next_frames[overlap_frames - b : overlap_frames]`, keeping exact total length
    `len(accumulated) + len(next_frames) - overlap_frames`.
    """
    if accumulated.ndim != 4 or next_frames.ndim != 4 or accumulated.shape[1:] != next_frames.shape[1:]:
        raise H3Error("Cannot stitch H3 continuation windows with mismatched frame shapes.")
    if overlap_frames < 0 or overlap_frames >= len(next_frames):
        raise H3Error(f"Invalid overlap ({overlap_frames}) for window with {len(next_frames)} frames.")
    acc_len = len(accumulated)
    blend = max(0, min(int(crossfade_frames), overlap_frames, acc_len))
    tail_new = next_frames[overlap_frames:]
    total = acc_len + len(tail_new)
    out = np.empty((total, *accumulated.shape[1:]), dtype=accumulated.dtype)
    keep_prefix = acc_len - blend
    if keep_prefix > 0:
        out[:keep_prefix] = accumulated[:keep_prefix]
    if blend > 0:
        _mix_video_seam(
            accumulated[keep_prefix:acc_len],
            next_frames[overlap_frames - blend:overlap_frames],
            out=out[keep_prefix:acc_len],
        )
    if len(tail_new) > 0:
        out[acc_len:] = tail_new
    return out


def blend_audio_append(accumulated: np.ndarray | None, next_audio: np.ndarray | None, overlap_samples: int,
                       crossfade_samples: int = 0) -> np.ndarray | None:
    """Append stereo float32 [C, N] next_audio onto accumulated with an equal-power overlap crossfade."""
    if accumulated is None or next_audio is None:
        return None
    acc = np.asarray(accumulated, dtype=np.float32)
    nxt = np.asarray(next_audio, dtype=np.float32)
    if acc.ndim != 2 or nxt.ndim != 2 or acc.shape[0] != nxt.shape[0]:
        raise H3Error("Cannot stitch H3 continuation audio with mismatched channel layouts.")
    if overlap_samples < 0 or overlap_samples >= nxt.shape[1]:
        raise H3Error(f"Invalid audio overlap ({overlap_samples}) for clip with {nxt.shape[1]} samples.")
    blend = max(0, min(int(crossfade_samples), overlap_samples, acc.shape[1]))
    tail_new = nxt[:, overlap_samples:]
    if blend == 0:
        return np.concatenate([acc, tail_new], axis=1)
    mixed = _mix_audio_seam(acc[:, -blend:], nxt[:, overlap_samples - blend:overlap_samples])
    return np.concatenate([acc[:, :-blend], mixed, tail_new], axis=1)


def append_window(accumulated_frames: np.ndarray | None, accumulated_audio: np.ndarray | None,
                  window_frames: np.ndarray, window_audio: np.ndarray | None, *,
                  overlap_frames: int, crossfade_frames: int = 0,
                  fps_multiplier: int = 1) -> tuple[np.ndarray, np.ndarray | None]:
    """Append the first or a subsequent decoded continuation window."""
    if accumulated_frames is None:
        return window_frames, window_audio
    mult = max(1, int(fps_multiplier or 1))
    frames = blend_video_append(accumulated_frames, window_frames, overlap_frames * mult, crossfade_frames * mult)
    overlap_samples, blend_samples = _audio_blend_counts(overlap_frames, crossfade_frames)
    if accumulated_audio is None or window_audio is None:
        audio = None
    elif crossfade_frames > 0 and blend_samples > 0:
        from . import audio_seam

        if audio_seam.smart_audio_seam_enabled():
            audio = audio_seam.smart_weld_append(
                accumulated_audio, window_audio, overlap_samples, blend_samples
            )
        else:
            audio = blend_audio_append(accumulated_audio, window_audio, overlap_samples, blend_samples)
    else:
        audio = blend_audio_append(accumulated_audio, window_audio, overlap_samples, blend_samples)
    return frames, audio


def blend_video_prepend(prev_frames: np.ndarray, accumulated: np.ndarray, overlap_frames: int,
                        crossfade_frames: int = 0) -> np.ndarray:
    """Prepend an earlier window prev_frames before accumulated, trimming overlap_frames from the end of prev_frames.

    Both arrays are uint8 [T, H, W, 3]. When crossfade_frames > 0, the first `b` frames of the overlap region
    at the end of `prev_frames` blend linearly into `accumulated[:b]`, keeping exact total length
    `len(prev_frames) - overlap_frames + len(accumulated)`.
    """
    if prev_frames.ndim != 4 or accumulated.ndim != 4 or prev_frames.shape[1:] != accumulated.shape[1:]:
        raise H3Error("Cannot stitch H3 continuation windows with mismatched frame shapes.")
    if overlap_frames < 0 or overlap_frames >= len(prev_frames):
        raise H3Error(f"Invalid overlap ({overlap_frames}) for window with {len(prev_frames)} frames.")
    ov_start = len(prev_frames) - overlap_frames
    acc_len = len(accumulated)
    blend = max(0, min(int(crossfade_frames), overlap_frames, acc_len))
    out = np.empty((ov_start + acc_len, *accumulated.shape[1:]), dtype=accumulated.dtype)
    if ov_start > 0:
        out[:ov_start] = prev_frames[:ov_start]
    if blend > 0:
        _mix_video_seam(
            prev_frames[ov_start:ov_start + blend],
            accumulated[:blend],
            out=out[ov_start:ov_start + blend],
        )
    if acc_len > blend:
        out[ov_start + blend:] = accumulated[blend:]
    return out


def blend_audio_prepend(prev_audio: np.ndarray | None, accumulated: np.ndarray | None, overlap_samples: int,
                        crossfade_samples: int = 0) -> np.ndarray | None:
    """Prepend stereo float32 [C, N] prev_audio before accumulated with an equal-power overlap crossfade."""
    if prev_audio is None or accumulated is None:
        return None
    prev = np.asarray(prev_audio, dtype=np.float32)
    acc = np.asarray(accumulated, dtype=np.float32)
    if prev.ndim != 2 or acc.ndim != 2 or prev.shape[0] != acc.shape[0]:
        raise H3Error("Cannot stitch H3 continuation audio with mismatched channel layouts.")
    if overlap_samples < 0 or overlap_samples >= prev.shape[1]:
        raise H3Error(f"Invalid audio overlap ({overlap_samples}) for clip with {prev.shape[1]} samples.")
    ov_start = prev.shape[1] - overlap_samples
    head_new = prev[:, :ov_start]
    blend = max(0, min(int(crossfade_samples), overlap_samples, acc.shape[1]))
    if blend == 0:
        return np.concatenate([head_new, acc], axis=1)
    mixed = _mix_audio_seam(prev[:, ov_start:ov_start + blend], acc[:, :blend])
    return np.concatenate([head_new, mixed, acc[:, blend:]], axis=1)


def prepend_window(accumulated_frames: np.ndarray | None, accumulated_audio: np.ndarray | None,
                   prev_frames: np.ndarray, prev_audio: np.ndarray | None, *,
                   overlap_frames: int, crossfade_frames: int = 0,
                   fps_multiplier: int = 1) -> tuple[np.ndarray, np.ndarray | None]:
    """Prepend an earlier decoded continuation window before accumulated frames/audio."""
    if accumulated_frames is None:
        return prev_frames, prev_audio
    mult = max(1, int(fps_multiplier or 1))
    frames = blend_video_prepend(prev_frames, accumulated_frames, overlap_frames * mult, crossfade_frames * mult)
    overlap_samples, blend_samples = _audio_blend_counts(overlap_frames, crossfade_frames)
    if prev_audio is None or accumulated_audio is None:
        audio = None
    elif crossfade_frames > 0 and blend_samples > 0:
        from . import audio_seam

        if audio_seam.smart_audio_seam_enabled():
            audio = audio_seam.smart_weld_prepend(
                prev_audio, accumulated_audio, overlap_samples, blend_samples
            )
        else:
            audio = blend_audio_prepend(prev_audio, accumulated_audio, overlap_samples, blend_samples)
    else:
        audio = blend_audio_prepend(prev_audio, accumulated_audio, overlap_samples, blend_samples)
    return frames, audio


def _latent_blend_weights(count: int, device: torch.device, ndim: int) -> torch.Tensor:
    # Interior ramp endpoints stay strictly inside (0, 1) so every blended frame contributes.
    alpha = torch.arange(1, count + 1, dtype=torch.float32, device=device) / float(count + 1)
    shape = [1] * ndim
    shape[2 if ndim == 5 else 3] = count
    return alpha.view(shape)


def blend_video_latent_append(
    accumulated: torch.Tensor,
    next_latent: torch.Tensor,
    overlap_frames: int,
    *,
    validate_accumulated: bool = True,
) -> torch.Tensor:
    """Append next_latent [1, 24, T, H, W] onto accumulated, keeping 5K + 2 phase alignment."""
    if validate_accumulated:
        validate_video_latent(accumulated, "Accumulated video latent")
    else:
        _validate_video_shape(tuple(accumulated.shape), "Accumulated video latent")
    validate_video_latent(next_latent, "Next video latent")
    acc = _to_cpu_float(accumulated)
    nxt = _to_cpu_float(next_latent)
    if acc.shape[3:] != nxt.shape[3:]:
        raise H3Error(
            f"Cannot stitch video latents with mismatched spatial sizes: {tuple(acc.shape[3:])} vs {tuple(nxt.shape[3:])}."
        )
    ov_lat = overlap_latent_t(overlap_frames)
    check_phase_alignment(acc.shape[2], ov_lat)
    if nxt.shape[2] <= ov_lat:
        raise H3Error(f"Next video latent ({nxt.shape[2]} frames) must exceed overlap ({ov_lat} frames).")
    blend_lat = min(VIDEO_LATENT_BLEND_FRAMES, ov_lat)
    alpha = _latent_blend_weights(blend_lat, acc.device, 5)
    mixed = acc[:, :, -blend_lat:] * (1.0 - alpha) + nxt[:, :, ov_lat - blend_lat:ov_lat] * alpha
    return torch.cat([acc[:, :, :-blend_lat], mixed, nxt[:, :, ov_lat:]], dim=2).contiguous()


def blend_audio_latent_append(
    accumulated: torch.Tensor | None,
    next_audio: torch.Tensor | None,
    overlap_frames: int,
    *,
    validate_accumulated: bool = True,
    target_total_frames: int | None = None,
) -> torch.Tensor | None:
    """Append stereo audio latent [1, 32, 2, T] onto accumulated with a short linear seam blend."""
    if accumulated is None or next_audio is None:
        return None
    if validate_accumulated:
        validate_audio_latent(accumulated, "Accumulated audio latent")
    else:
        _validate_audio_shape(tuple(accumulated.shape), "Accumulated audio latent")
    validate_audio_latent(next_audio, "Next audio latent")
    acc = _to_cpu_float(accumulated)
    nxt = _to_cpu_float(next_audio)
    ov_at = overlap_audio_t(overlap_frames)
    if target_total_frames is not None:
        from . import audio_seam

        ov_at = audio_seam.cumulative_audio_latent_overlap(
            int(acc.shape[-1]), int(nxt.shape[-1]), int(target_total_frames), ov_at
        )
    if nxt.shape[-1] <= ov_at:
        raise H3Error(f"Next audio latent ({nxt.shape[-1]} steps) must exceed overlap ({ov_at} steps).")
    blend_at = min(ov_at, acc.shape[-1], AUDIO_LATENT_BLEND_STEPS)
    if blend_at <= 0:
        return torch.cat([acc, nxt[..., ov_at:]], dim=-1).contiguous()
    alpha = _latent_blend_weights(blend_at, acc.device, 4)
    mixed = acc[..., -blend_at:] * (1.0 - alpha) + nxt[..., ov_at - blend_at:ov_at] * alpha
    return torch.cat([acc[..., :-blend_at], mixed, nxt[..., ov_at:]], dim=-1).contiguous()


def blend_video_latent_prepend(
    prev_latent: torch.Tensor,
    accumulated: torch.Tensor,
    overlap_frames: int,
    *,
    validate_accumulated: bool = True,
) -> torch.Tensor:
    """Prepend prev_latent [1, 24, T, H, W] before accumulated, keeping 5K + 2 phase alignment."""
    validate_video_latent(prev_latent, "Previous video latent")
    if validate_accumulated:
        validate_video_latent(accumulated, "Accumulated video latent")
    else:
        _validate_video_shape(tuple(accumulated.shape), "Accumulated video latent")
    prev = _to_cpu_float(prev_latent)
    acc = _to_cpu_float(accumulated)
    if prev.shape[3:] != acc.shape[3:]:
        raise H3Error(
            f"Cannot stitch video latents with mismatched spatial sizes: {tuple(prev.shape[3:])} vs {tuple(acc.shape[3:])}."
        )
    ov_lat = overlap_latent_t(overlap_frames)
    check_phase_alignment(prev.shape[2], ov_lat)
    if acc.shape[2] <= ov_lat:
        raise H3Error(f"Accumulated video latent ({acc.shape[2]} frames) must exceed overlap ({ov_lat} frames).")
    ov_start = prev.shape[2] - ov_lat
    blend_lat = min(VIDEO_LATENT_BLEND_FRAMES, ov_lat)
    alpha = _latent_blend_weights(blend_lat, prev.device, 5)
    mixed = prev[:, :, ov_start:ov_start + blend_lat] * (1.0 - alpha) + acc[:, :, :blend_lat] * alpha
    return torch.cat([prev[:, :, :ov_start], mixed, acc[:, :, blend_lat:]], dim=2).contiguous()


def blend_audio_latent_prepend(
    prev_audio: torch.Tensor | None,
    accumulated: torch.Tensor | None,
    overlap_frames: int,
    *,
    validate_accumulated: bool = True,
    target_total_frames: int | None = None,
) -> torch.Tensor | None:
    """Prepend stereo audio latent [1, 32, 2, T] before accumulated with a short linear seam blend."""
    if prev_audio is None or accumulated is None:
        return None
    validate_audio_latent(prev_audio, "Previous audio latent")
    if validate_accumulated:
        validate_audio_latent(accumulated, "Accumulated audio latent")
    else:
        _validate_audio_shape(tuple(accumulated.shape), "Accumulated audio latent")
    prev = _to_cpu_float(prev_audio)
    acc = _to_cpu_float(accumulated)
    ov_at = overlap_audio_t(overlap_frames)
    if target_total_frames is not None:
        from . import audio_seam

        ov_at = audio_seam.cumulative_audio_latent_overlap(
            int(prev.shape[-1]), int(acc.shape[-1]), int(target_total_frames), ov_at
        )
    if prev.shape[-1] <= ov_at:
        raise H3Error(f"Previous audio latent ({prev.shape[-1]} steps) must exceed overlap ({ov_at} steps).")
    ov_start = prev.shape[-1] - ov_at
    blend_at = min(ov_at, acc.shape[-1], AUDIO_LATENT_BLEND_STEPS)
    if blend_at <= 0:
        return torch.cat([prev[..., :ov_start], acc], dim=-1).contiguous()
    alpha = _latent_blend_weights(blend_at, prev.device, 4)
    mixed = prev[..., ov_start:ov_start + blend_at] * (1.0 - alpha) + acc[..., :blend_at] * alpha
    return torch.cat([prev[..., :ov_start], mixed, acc[..., blend_at:]], dim=-1).contiguous()


def append_latent_window(
    acc_v: torch.Tensor | None,
    acc_a: torch.Tensor | None,
    next_v: torch.Tensor,
    next_a: torch.Tensor | None,
    *,
    overlap_frames: int,
    validate_accumulated: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Append a video/audio latent window onto an accumulated full-clip latent."""
    if acc_v is None:
        validate_video_latent(next_v, "Next video latent")
        out_v = _to_cpu_float(next_v).contiguous()
        out_a = None
        if next_a is not None:
            validate_audio_latent(next_a, "Next audio latent")
            out_a = _to_cpu_float(next_a).contiguous()
        return out_v, out_a
    video = blend_video_latent_append(acc_v, next_v, overlap_frames, validate_accumulated=validate_accumulated)
    audio = blend_audio_latent_append(
        acc_a, next_a, overlap_frames, validate_accumulated=validate_accumulated,
        target_total_frames=pixel_frames(video.shape[2]),
    )
    return video, audio


def prepend_latent_window(
    acc_v: torch.Tensor | None,
    acc_a: torch.Tensor | None,
    prev_v: torch.Tensor,
    prev_a: torch.Tensor | None,
    *,
    overlap_frames: int,
    validate_accumulated: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Prepend an earlier video/audio latent window before an accumulated full-clip latent."""
    if acc_v is None:
        validate_video_latent(prev_v, "Previous video latent")
        out_v = _to_cpu_float(prev_v).contiguous()
        out_a = None
        if prev_a is not None:
            validate_audio_latent(prev_a, "Previous audio latent")
            out_a = _to_cpu_float(prev_a).contiguous()
        return out_v, out_a
    video = blend_video_latent_prepend(prev_v, acc_v, overlap_frames, validate_accumulated=validate_accumulated)
    audio = blend_audio_latent_prepend(
        prev_a, acc_a, overlap_frames, validate_accumulated=validate_accumulated,
        target_total_frames=pixel_frames(video.shape[2]),
    )
    return video, audio


def window_spec_entry(start_lat: int, end_lat: int, *, overlap_frames: int = 0,
                      prompt: str = "", seed: int = 0) -> dict:
    """Build a serializable window metadata record for .h3full.safetensors."""
    s_lat = int(start_lat)
    e_lat = int(end_lat)
    return {
        "start_lat": s_lat,
        "end_lat": e_lat,
        "frames": pixel_frames(e_lat - s_lat),
        "overlap_frames": int(overlap_frames),
        "prompt": str(prompt or ""),
        "seed": int(seed),
    }


def shift_window_specs(specs, delta_lat: int) -> list[dict]:
    """Shift window_specs latent bounds by delta_lat when prepending or combining checkpoints."""
    delta = int(delta_lat)
    return [
        {**dict(item), "start_lat": int(item["start_lat"]) + delta, "end_lat": int(item["end_lat"]) + delta}
        for item in specs
    ]


def source_window_specs(source: ContinuationState) -> list[dict]:
    """Return validated window_specs covering [0, total_lat), or a single full-span fallback."""
    total_lat = int(source.video_latent.shape[2])
    specs = list(source.window_specs or ())
    if specs and int(specs[0]["start_lat"]) == 0 and int(specs[-1]["end_lat"]) == total_lat:
        return [dict(item) for item in specs]
    return [window_spec_entry(0, total_lat, overlap_frames=0, prompt="", seed=source.seed)]


def stitch_latent_and_specs(
    acc_v: torch.Tensor,
    acc_a: torch.Tensor | None,
    acc_specs: list[dict] | tuple[dict, ...],
    other_v: torch.Tensor,
    other_a: torch.Tensor | None,
    other_specs: list[dict] | tuple[dict, ...],
    *,
    overlap_frames: int,
    prepend: bool = False,
    validate_accumulated: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, list[dict]]:
    """Combine two overlapping video/audio latents and align their window_specs metadata."""
    acc_list = [dict(item) for item in acc_specs]
    other_list = [dict(item) for item in other_specs]
    if prepend:
        video, audio = prepend_latent_window(
            acc_v, acc_a, other_v, other_a,
            overlap_frames=overlap_frames,
            validate_accumulated=validate_accumulated,
        )
        # Derive delta from the stitched tensor in case prepend_latent_window clamped overlap.
        delta = int(video.shape[2]) - int(acc_v.shape[2])
        shifted = shift_window_specs(acc_list, delta)
        if shifted:
            shifted[0]["overlap_frames"] = int(overlap_frames)
        return video, audio, other_list + shifted
    video, audio = append_latent_window(
        acc_v, acc_a, other_v, other_a,
        overlap_frames=overlap_frames,
        validate_accumulated=validate_accumulated,
    )
    delta = int(video.shape[2]) - int(other_v.shape[2])
    shifted = shift_window_specs(other_list, delta)
    if shifted:
        shifted[0]["overlap_frames"] = int(overlap_frames)
    return video, audio, acc_list + shifted


@dataclass
class ContinuationSettings:
    """Validated continuation options from the H3 panel (or API)."""
    save_latent: bool = False
    continue_from: str = ""
    windows: int = 1
    overlap_frames: int = DEFAULT_OVERLAP_FRAMES
    crossfade_frames: int = DEFAULT_CROSSFADE_FRAMES
    stitch_previous: bool = True
    window_prompts: str = ""
    direction: str = DIRECTION_FORWARD
    continue_to: str = ""
    save_full_latent: bool = True
    auto_trim_frozen_tail: bool = False
    match_luma: bool = False
    pin_end_overlap: bool = False

    @property
    def is_backward(self) -> bool:
        return self.direction == DIRECTION_BACKWARD

    @property
    def is_bridge(self) -> bool:
        return self.direction == DIRECTION_BRIDGE

    @property
    def is_loop(self) -> bool:
        return self.direction == DIRECTION_LOOP

    @property
    def active(self) -> bool:
        return bool(self.save_latent or self.continue_from or self.continue_to or self.windows > 1 or self.is_loop)

    def label(self) -> str:
        parts = []
        if self.windows > 1:
            parts.append(f"{self.windows} windows")
        if self.is_loop:
            parts.append("latent loop" if self.continue_from else "frame loop")
        elif self.is_bridge and self.continue_from and self.continue_to:
            parts.append("bridged")
        elif self.continue_from:
            parts.append("resumed backward" if self.is_backward else "resumed")
        if self.windows > 1 or self.continue_from or self.continue_to:
            parts.append(f"overlap {self.overlap_frames}f")
            if self.crossfade_frames:
                parts.append(f"fade {self.crossfade_frames}f")
        elif self.save_latent and not self.is_loop:
            parts.append("save latent")
        return ", ".join(parts) if parts else "off"


def parse_settings(values) -> ContinuationSettings:
    """Build ContinuationSettings from the panel slice (defaults cleanly when API omits them)."""
    padded = (list(values) + [None] * 13)[:13]
    (save_latent, continue_from, windows, overlap, crossfade, stitch_previous,
     window_prompts, direction, continue_to, save_full_latent,
     auto_trim_frozen_tail, match_luma, pin_end_overlap) = padded
    continue_from = extract_file_path(continue_from)
    win = 1 if windows in (None, "") else integer(windows, "Continuation windows")
    if not 1 <= win <= MAX_WINDOWS:
        raise H3Error(f"H3 Continuation windows must be between 1 and {MAX_WINDOWS}; got {win}.")
    overlap_f = parse_overlap_frames(overlap)
    fade_f = DEFAULT_CROSSFADE_FRAMES if crossfade in (None, "") else integer(crossfade, "Continuation crossfade frames")
    if fade_f < 0:
        raise H3Error("H3 Continuation crossfade frames must be 0 or greater.")
    fade_f = min(fade_f, overlap_f)
    direction_norm = parse_direction(direction)
    continue_to = extract_file_path(continue_to) if direction_norm == DIRECTION_BRIDGE else ""
    save = bool(save_latent) or win > 1 or bool(continue_from) or bool(continue_to)
    save_full = True if save_full_latent is None else bool(save_full_latent)
    return ContinuationSettings(
        save_latent=save,
        continue_from=continue_from,
        windows=win,
        overlap_frames=overlap_f,
        crossfade_frames=fade_f,
        stitch_previous=stitch_previous is not False,
        window_prompts=str(window_prompts or ""),
        direction=direction_norm,
        continue_to=continue_to,
        save_full_latent=save_full,
        auto_trim_frozen_tail=bool(auto_trim_frozen_tail),
        match_luma=bool(match_luma),
        pin_end_overlap=bool(pin_end_overlap),
    )


def _infer_anchor_direction(s_mode: str, e_mode: str) -> str:
    if e_mode == ANCHOR_LOOP:
        return DIRECTION_LOOP
    if s_mode == ANCHOR_LATENT and e_mode == ANCHOR_LATENT:
        return DIRECTION_BRIDGE
    if e_mode == ANCHOR_LATENT:
        return DIRECTION_BACKWARD
    return DIRECTION_FORWARD


def _inspect_anchor_slot(slot_label: str, path: str, warnings: list[str]) -> CheckpointSummary | None:
    if not path:
        return None
    try:
        return inspect_checkpoint(path)
    except H3Error as exc:
        warnings.append(f"Invalid {slot_label} latent: {html.escape(str(exc))}")
        return None


def _collect_anchor_warnings(
    *,
    s_mode: str,
    e_mode: str,
    s_path: str,
    e_path: str,
    start_sum: CheckpointSummary | None,
    end_sum: CheckpointSummary | None,
    direction: str,
    settings: "ContinuationSettings",
    f_int: int,
    w_int: int,
    h_int: int,
    include_audio: bool,
    mode: str,
    is_img2img: bool,
    has_guide: bool,
    has_soundtrack: bool,
) -> list[str]:
    warnings: list[str] = []
    has_latent = bool(start_sum is not None or end_sum is not None)
    if mode == "ref2va" and ((not is_img2img and s_mode == ANCHOR_FRAME) or e_mode == ANCHOR_FRAME):
        warnings.append("Ref2VA checkpoints use reference pictures, not FL2VA Start/End frames.")
    if is_img2img and mode == "fl2va" and s_mode == ANCHOR_LATENT:
        warnings.append("img2img input image conflicts with Start latent in FL2VA; switch to txt2img (or use Ref2VA).")

    if start_sum is not None and end_sum is not None:
        if (start_sum.width, start_sum.height) != (end_sum.width, end_sum.height):
            warnings.append(
                f"Bridge size mismatch: Start is {start_sum.width}x{start_sum.height}, "
                f"End is {end_sum.width}x{end_sum.height}."
            )
        if start_sum.has_audio != end_sum.has_audio:
            warnings.append("Bridge audio mismatch: one latent has audio and the other is silent.")

    for slot_label, summary in (("Start", start_sum), ("End", end_sum)):
        if summary is None:
            continue
        if w_int > 0 and h_int > 0 and (summary.width, summary.height) != (w_int, h_int):
            warnings.append(
                f"Size mismatch: {slot_label} latent is {summary.width}x{summary.height}, "
                f"current size is {w_int}x{h_int}."
            )
        if summary.has_audio and not include_audio:
            warnings.append(f"{slot_label} latent has audio, but Include generated audio is off.")
        elif not summary.has_audio and include_audio:
            warnings.append(f"{slot_label} latent is silent, while Include generated audio is on.")

    if e_mode == ANCHOR_LOOP:
        if s_mode == ANCHOR_NONE:
            from .native import circular_loop

            if f_int < circular_loop.MIN_CIRCULAR_LOOP_FRAMES:
                warnings.append(
                    f"Native circular-padding loop needs at least {circular_loop.MIN_CIRCULAR_LOOP_FRAMES} frames."
                )
            elif f_int > circular_loop.MAX_CIRCULAR_LOOP_FRAMES:
                warnings.append(
                    f"Native circular-padding loop supports up to {circular_loop.MAX_CIRCULAR_LOOP_FRAMES} frames "
                    "(wrap padding adds 34 frames within H3's 362-frame max)."
                )
            if settings.windows > 1:
                warnings.append("Native circular-padding loop generates a single seamless clip; set Continuation windows to 1.")
            if has_guide:
                warnings.append("Clear Guide video/audio — cannot combine Guide with native circular-padding loop.")
        elif s_mode == ANCHOR_FRAME and mode == "ref2va":
            warnings.append("Single-frame Loop requires an FL2VA checkpoint; use a Start latent or switch to FL2VA.")
    if direction == DIRECTION_BRIDGE and (s_path or e_path) and f_int <= 2 * settings.overlap_frames:
        warnings.append(
            f"Frames ({f_int}) must be greater than twice the overlap ({2 * settings.overlap_frames}) in Bridge mode."
        )
    elif direction == DIRECTION_LOOP and s_path and f_int <= 2 * settings.overlap_frames:
        warnings.append(
            f"Frames ({f_int}) must be greater than twice the overlap ({2 * settings.overlap_frames}) in Loop mode."
        )
    elif (has_latent or settings.windows > 1) and f_int <= settings.overlap_frames:
        warnings.append(
            f"Frames ({f_int}) must be greater than overlap ({settings.overlap_frames})."
        )

    if start_sum is not None and is_loop_checkpoint(start_sum):
        warnings.append(
            "Start latent was saved by a Loop run: its trailing overlap wraps back to frame 0 and was trimmed "
            "out of -loop.mp4, so continuing forward from it will cut at the seam. Load a non-loop checkpoint, "
            "or Trim before the loop wrap first."
        )
    elif (
        direction == DIRECTION_LOOP
        and start_sum is not None
        and is_partial_multiclip_checkpoint(start_sum)
    ):
        warnings.append(
            "Start latent is a partial .h3cont (only the last window of a longer stitched clip), so its first "
            "frame is not frame 0 of the video. Load the matching .h3full.safetensors to loop the full clip."
        )
    if end_sum is not None and is_loop_checkpoint(end_sum) and not end_sum.is_full:
        warnings.append(
            "End latent is a single-window Loop .h3cont whose start is mid-clip, not frame 0 of -loop.mp4; "
            "load a non-loop checkpoint or a full .h3full instead."
        )

    if settings.windows > 1 and has_soundtrack:
        warnings.append("Multiple windows generate fresh audio per window; set Soundtrack to Generated.")
    if has_guide and has_latent:
        warnings.append("Clear Guide video/audio — cannot combine Guide with a continuation latent.")
    return warnings


def _format_anchor_ready(
    s_mode: str,
    e_mode: str,
    start_sum: CheckpointSummary | None,
    end_sum: CheckpointSummary | None,
    *,
    is_img2img: bool,
    plan_text: str,
    stitch_previous: bool,
) -> str:
    start_desc = {
        ANCHOR_NONE: "Text",
        ANCHOR_FRAME: "img2img frame" if is_img2img else "Start frame",
        ANCHOR_LATENT: f"Start latent `{html.escape(start_sum.path.name)}`" if start_sum else "Start latent",
    }[s_mode]
    end_desc = {
        ANCHOR_NONE: "Free end",
        ANCHOR_FRAME: "Last frame",
        ANCHOR_LATENT: f"End latent `{html.escape(end_sum.path.name)}`" if end_sum else "End latent",
        ANCHOR_LOOP: "Loop",
    }[e_mode]
    details = []
    if plan_text:
        details.append(plan_text)
    if start_sum is not None or end_sum is not None:
        details.append("auto-stitch" if stitch_previous else "no stitch")
    suffix = f": {', '.join(details)}" if details else ""
    return f"✓ {start_desc} → {end_desc}{suffix}"


def resolve_anchor_settings(start_mode, end_mode, save_latent, start_latent, end_latent,
                            windows, overlap, crossfade, stitch_previous, window_prompts="",
                            save_full_latent=True, auto_trim_frozen_tail=False,
                            match_luma=False, pin_end_overlap=False) -> ContinuationSettings:
    """Derive ContinuationSettings automatically from Start/End anchor selectors (None | Frame | Latent | Loop)."""
    s_mode = parse_anchor_mode(start_mode)
    e_mode = parse_anchor_mode(end_mode)
    direction = _infer_anchor_direction(s_mode, e_mode)
    if direction == DIRECTION_BRIDGE:
        continue_from, continue_to = start_latent, end_latent
    elif direction == DIRECTION_LOOP:
        continue_from = start_latent if s_mode == ANCHOR_LATENT else ""
        continue_to = ""
    elif direction == DIRECTION_BACKWARD:
        continue_from, continue_to = end_latent, ""
    elif s_mode == ANCHOR_LATENT:
        continue_from, continue_to = start_latent, ""
    else:
        continue_from, continue_to = "", ""
    return parse_settings([
        save_latent, continue_from, windows, overlap, crossfade, stitch_previous,
        window_prompts, direction, continue_to, save_full_latent,
        auto_trim_frozen_tail, match_luma, pin_end_overlap,
    ])


def evaluate_anchors(
    *,
    start_mode,
    end_mode,
    start_frame_present: bool = False,
    end_frame_present: bool = False,
    start_latent_path="",
    end_latent_path="",
    frames: int = 124,
    width: int = 0,
    height: int = 0,
    include_audio: bool = True,
    save_latent: bool = False,
    stitch_previous: bool = True,
    windows: int = 1,
    overlap=DEFAULT_OVERLAP_FRAMES,
    crossfade=DEFAULT_CROSSFADE_FRAMES,
    mode: str = "fl2va",
    is_img2img: bool = False,
    has_guide: bool = False,
    has_soundtrack: bool = False,
) -> tuple[str, str, str]:
    """Check Start/End anchor compatibility using header-only checkpoint inspection.

    Returns (inferred_direction, status_markdown, plan_markdown).
    """
    try:
        s_mode = parse_anchor_mode(start_mode)
        e_mode = parse_anchor_mode(end_mode)
    except H3Error as exc:
        msg = f"⚠️ {html.escape(str(exc))}"
        return DIRECTION_FORWARD, msg, f"**Plan:** {html.escape(str(exc))}"

    s_path = extract_file_path(start_latent_path) if s_mode == ANCHOR_LATENT else ""
    e_path = extract_file_path(end_latent_path) if e_mode == ANCHOR_LATENT else ""
    try:
        f_int = int(frames or 1)
        w_int = int(width or 0)
        h_int = int(height or 0)
        settings = resolve_anchor_settings(
            s_mode, e_mode, save_latent, s_path, e_path, windows, overlap, crossfade, stitch_previous
        )
        direction = settings.direction
        plan_text = format_plan(f_int, settings, start_mode=s_mode)
    except (H3Error, TypeError, ValueError) as exc:
        msg = f"⚠️ {html.escape(str(exc))}"
        return _infer_anchor_direction(s_mode, e_mode), msg, f"**Plan:** {html.escape(str(exc))}"

    warnings: list[str] = []
    start_sum = _inspect_anchor_slot("Start", s_path, warnings)
    end_sum = _inspect_anchor_slot("End", e_path, warnings)
    warnings.extend(
        _collect_anchor_warnings(
            s_mode=s_mode, e_mode=e_mode, s_path=s_path, e_path=e_path,
            start_sum=start_sum, end_sum=end_sum, direction=direction, settings=settings,
            f_int=f_int, w_int=w_int, h_int=h_int, include_audio=include_audio,
            mode=mode, is_img2img=is_img2img, has_guide=has_guide, has_soundtrack=has_soundtrack,
        )
    )

    plan_md = f"**Plan:** {plan_text}" if plan_text else ""
    if warnings:
        return direction, "  \n".join(f"⚠️ {w}" for w in warnings), plan_md

    hints: list[str] = []
    if s_mode == ANCHOR_LATENT and not s_path:
        if e_mode == ANCHOR_LOOP:
            hints.append("Drop a Start latent (.h3cont / .h3full.safetensors) to loop.")
        else:
            hints.append("Drop a Start latent (.h3cont.safetensors) to extend forward.")
    if e_mode == ANCHOR_LATENT and not e_path:
        hints.append("Drop an End latent (.h3cont.safetensors) to extend backward or bridge.")
    if s_mode == ANCHOR_FRAME and not is_img2img and not start_frame_present:
        hints.append("Drop a Start frame image.")
    if e_mode == ANCHOR_FRAME and not end_frame_present:
        hints.append("Drop a Last frame image.")
    if hints:
        return direction, "  \n".join(hints), plan_md

    if not settings.active and s_mode == ANCHOR_NONE and e_mode == ANCHOR_NONE:
        return direction, "", plan_md

    status_md = _format_anchor_ready(
        s_mode, e_mode, start_sum, end_sum,
        is_img2img=is_img2img, plan_text=plan_text, stitch_previous=settings.stitch_previous,
    )
    return direction, status_md, plan_md


def validate_request(settings: ContinuationSettings, request, *, is_img2img: bool, has_guide: bool,
                     has_soundtrack: bool = False) -> None:
    """Reject incompatible combinations early with actionable messages."""
    if not settings.active:
        return
    if request.output != "Video":
        if not settings.continue_from and not settings.continue_to and settings.windows <= 1:
            return
        raise H3Error("H3 Continuation is for Video output only: turn off Continuation or switch Output to Video.")
    if settings.is_bridge:
        if not settings.continue_from or not settings.continue_to:
            raise H3Error("H3 Bridge continuation requires both a Start latent and an End latent (.h3cont.safetensors).")
        if request.frames <= 2 * settings.overlap_frames:
            raise H3Error(
                f"H3 Frames ({request.frames}) must be greater than twice the Continuation overlap "
                f"({2 * settings.overlap_frames}) in Bridge mode."
            )
    elif settings.is_loop:
        if settings.continue_from:
            if request.frames <= 2 * settings.overlap_frames:
                raise H3Error(
                    f"H3 Frames ({request.frames}) must be greater than twice the Continuation overlap "
                    f"({2 * settings.overlap_frames}) in Loop mode."
                )
        elif is_img2img or request.first_frame:
            if request.mode != "fl2va":
                raise H3Error("H3 Single-frame Loop requires an FL2VA checkpoint (or use a Start latent).")
        else:
            from .native import circular_loop

            if request.frames < circular_loop.MIN_CIRCULAR_LOOP_FRAMES:
                raise H3Error(
                    f"H3 Native circular-padding loop needs at least {circular_loop.MIN_CIRCULAR_LOOP_FRAMES} frames; "
                    f"got {request.frames}."
                )
            if request.frames > circular_loop.MAX_CIRCULAR_LOOP_FRAMES:
                raise H3Error(
                    f"H3 Native circular-padding loop supports up to {circular_loop.MAX_CIRCULAR_LOOP_FRAMES} frames "
                    "(wrap padding adds 34 frames within H3's 362-frame max)."
                )
            if settings.windows > 1:
                raise H3Error("H3 Native circular-padding loop generates a single clip; set Continuation windows to 1.")
            if has_guide:
                raise H3Error("H3 Native circular-padding loop cannot be combined with Guide video/audio. Clear Guide.")
            if getattr(request, "control", False):
                raise H3Error("H3 Native circular-padding loop cannot be combined with Fun ControlNet. Clear Control.")
            if getattr(request, "last_frame", False):
                raise H3Error("H3 Native circular-padding loop cannot be combined with a Last frame. Clear Last frame.")
    elif (settings.continue_from or settings.windows > 1) and request.frames <= settings.overlap_frames:
        raise H3Error(
            f"H3 Frames ({request.frames}) must be greater than Continuation overlap ({settings.overlap_frames})."
        )
    if settings.windows > 1 and has_soundtrack:
        raise H3Error(
            "H3 Continuation with multiple windows generates fresh audio per window; set Soundtrack to Generated."
        )
    has_start_latent = bool(settings.continue_from and not settings.is_backward)
    has_end_latent = bool(settings.continue_to or (settings.continue_from and (settings.is_backward or settings.is_loop)))
    if has_start_latent and (is_img2img or request.first_frame) and request.mode == "fl2va":
        label = (
            "H3 Loop continuation"
            if settings.is_loop
            else ("H3 Bridge continuation" if settings.is_bridge else "H3 Continuation from a latent")
        )
        raise H3Error(
            f"{label} cannot also use a Start/img2img first frame. Clear Start frame or switch to txt2img "
            "(or use Ref2VA if you want reference pictures)."
        )
    if has_end_latent and request.last_frame:
        label = (
            "H3 Loop continuation"
            if settings.is_loop
            else ("H3 Bridge continuation" if settings.is_bridge else "H3 Backward continuation")
        )
        source_desc = (
            "Start latent"
            if settings.is_loop
            else ("End latent" if settings.is_bridge else "saved latent")
        )
        raise H3Error(f"{label} pins the end of the clip from the {source_desc}; clear Last frame.")
    if (settings.is_bridge or settings.continue_from) and has_guide:
        raise H3Error(
            "H3 Continuation from a latent cannot be combined with the Guide accordion. Clear Guide video/audio."
        )


def plan_infotext(settings: ContinuationSettings, source: ContinuationState | None = None,
                  end_source: ContinuationState | None = None) -> dict:
    if not settings.active:
        return {}
    params = {INFOTEXT: settings.label()}
    if source is not None:
        params[LATENT_INFOTEXT] = source.path.name
    if end_source is not None:
        params[LATENT_END_INFOTEXT] = end_source.path.name
    if settings.auto_trim_frozen_tail:
        params["H3 Auto-trim frozen tail"] = True
    if settings.match_luma:
        params["H3 Match luma"] = True
    if settings.pin_end_overlap:
        params["H3 Pin end overlap"] = True
    return params


def summarize_checkpoint(path: str | Path) -> str:
    """Standalone header-only checkpoint summary helper (the live UI uses `evaluate_anchors`)."""
    if not path:
        return ""
    try:
        summary = inspect_checkpoint(path)
    except H3Error as exc:
        return f"Invalid continuation file: {html.escape(str(exc))}"
    audio = "with audio" if summary.has_audio else "silent"
    return (f"Loaded `{summary.path.name}`: {summary.frames} frames ({summary.frames / FPS:.2f} s), "
            f"{summary.width}x{summary.height}, {audio}.")


def summarize_bridge_checkpoints(start_path: str | Path, end_path: str | Path) -> str:
    """Standalone Start + End bridge checkpoint summary helper (the live UI uses `evaluate_anchors`)."""
    lines = []
    start_sum = None
    end_sum = None
    for slot_label, slot_path in (("Start", start_path), ("End", end_path)):
        if not slot_path:
            lines.append(f"{slot_label} latent: not loaded.")
            continue
        try:
            summary = inspect_checkpoint(slot_path)
            audio = "with audio" if summary.has_audio else "silent"
            lines.append(f"{slot_label} `{summary.path.name}`: {summary.frames} frames "
                         f"({summary.frames / FPS:.2f} s), {summary.width}x{summary.height}, {audio}.")
            if slot_label == "Start":
                start_sum = summary
            else:
                end_sum = summary
        except H3Error as exc:
            lines.append(f"Invalid {slot_label} latent: {html.escape(str(exc))}")
    if start_sum is not None and end_sum is not None:
        if (start_sum.width, start_sum.height) != (end_sum.width, end_sum.height):
            lines.append(f"**Warning:** size mismatch ({start_sum.width}x{start_sum.height} vs "
                         f"{end_sum.width}x{end_sum.height}).")
        if start_sum.has_audio != end_sum.has_audio:
            lines.append("**Warning:** audio mismatch (one clip has audio and the other is silent).")
    return "  \n".join(lines)


def metadata_sidecar_text(previous_video: str, segment_frames: int, total_frames: int, window_index: int,
                          direction: str = DIRECTION_FORWARD, end_video: str = "") -> dict:
    entry = {
        "previous_video": str(previous_video or ""),
        "segment_frames": int(segment_frames),
        "total_frames": int(total_frames),
        "window_index": int(window_index),
    }
    if direction in (DIRECTION_BACKWARD, DIRECTION_BRIDGE, DIRECTION_LOOP):
        entry["direction"] = direction
    if end_video:
        entry["end_video"] = str(end_video)
    return {"continuation": entry}


def total_planned_frames(base_frames: int, overlap_frames: int, windows: int) -> int:
    """Total pixel frames produced by chaining `windows` overlapping windows of `base_frames`."""
    if windows <= 1:
        return int(base_frames)
    return int(base_frames) + (int(windows) - 1) * (int(base_frames) - int(overlap_frames))


def format_plan(base_frames: int, settings: ContinuationSettings, *, start_mode: str | None = None) -> str:
    if not settings.active:
        if settings.is_backward:
            return "load a .h3cont.safetensors file to extend backward"
        if settings.is_bridge:
            return "load both Start and End .h3cont.safetensors files to bridge"
        return ""
    fade_note = f", fade {settings.crossfade_frames}f" if settings.crossfade_frames else ", hard cut"
    if settings.is_loop:
        if not settings.continue_from:
            if start_mode == ANCHOR_NONE:
                from .native import circular_loop

                if base_frames < circular_loop.MIN_CIRCULAR_LOOP_FRAMES:
                    return (
                        f"native circular-padding loop needs at least {circular_loop.MIN_CIRCULAR_LOOP_FRAMES} frames"
                    )
                core_f = circular_loop.loop_core_frames(base_frames)
                note = f"native circular-padding loop ({core_f}f / {core_f / FPS:.2f} s seamless wrap, wrapped VAE decode)"
                if not circular_loop.is_exact_audio_loop_frames(base_frames):
                    note += "; exact audio grid: 56/107/158/209/260/311f"
                return note
            return "seamless frame loop (mirrors Start → Last frame, drops duplicate final frame)"
        if base_frames <= 2 * settings.overlap_frames:
            return (f"Frames ({base_frames}) must be greater than twice the overlap "
                    f"({2 * settings.overlap_frames}) for Loop.")
        end_note = "pinned end" if settings.pin_end_overlap else "overlap both ends"
        if settings.windows > 1:
            added = settings.windows * (base_frames - settings.overlap_frames) - settings.overlap_frames
            return (f"loop +{added} frames (+{added / FPS:.2f} s) across {settings.windows} windows, "
                    f"{settings.overlap_frames}f {end_note}{fade_note}")
        body = base_frames - settings.overlap_frames
        added = base_frames - 2 * settings.overlap_frames
        return (f"loop closing +{added}f (standalone {body}f / {body / FPS:.2f} s, "
                f"{settings.overlap_frames}f {end_note}{fade_note})")
    if settings.is_bridge:
        if not settings.continue_from or not settings.continue_to:
            return "load both Start and End .h3cont.safetensors files to bridge"
        if base_frames <= 2 * settings.overlap_frames:
            return (f"Frames ({base_frames}) must be greater than twice the overlap "
                    f"({2 * settings.overlap_frames}) for Bridge.")
        if settings.windows > 1:
            added = settings.windows * (base_frames - settings.overlap_frames) - settings.overlap_frames
            return (f"bridge +{added} frames (+{added / FPS:.2f} s) across {settings.windows} windows, "
                    f"{settings.overlap_frames}f overlap each side{fade_note} (latent auto-saved)")
        added = base_frames - 2 * settings.overlap_frames
        return (f"bridge +{added} frames (+{added / FPS:.2f} s) between {settings.overlap_frames}f "
                f"start/end overlaps{fade_note} (latent auto-saved)")
    if (settings.windows > 1 or settings.continue_from) and base_frames <= settings.overlap_frames:
        return f"Frames ({base_frames}) must be greater than overlap ({settings.overlap_frames})."
    if settings.continue_from and settings.is_backward:
        if settings.windows > 1:
            added = settings.windows * (base_frames - settings.overlap_frames)
            return (f"prepend -{added} frames (-{added / FPS:.2f} s) backward across {settings.windows} windows, "
                    f"{settings.overlap_frames}f overlap{fade_note} (leading latent auto-saved)")
        added = base_frames - settings.overlap_frames
        return (f"prepend -{added} frames (-{added / FPS:.2f} s) before {settings.overlap_frames}f overlap"
                f"{fade_note} (leading latent auto-saved)")
    if settings.continue_from and settings.windows > 1:
        added = settings.windows * (base_frames - settings.overlap_frames)
        return (f"extend +{added} frames (+{added / FPS:.2f} s) across {settings.windows} windows, "
                f"{settings.overlap_frames}f overlap{fade_note} (latent auto-saved)")
    if settings.windows > 1:
        total = total_planned_frames(base_frames, settings.overlap_frames, settings.windows)
        return (f"{settings.windows} windows, {settings.overlap_frames}f overlap{fade_note} → "
                f"{total} frames ({total / FPS:.2f} s, latent auto-saved)")
    if settings.continue_from:
        added = base_frames - settings.overlap_frames
        return (f"extend +{added} frames (+{added / FPS:.2f} s) after {settings.overlap_frames}f overlap"
                f"{fade_note} (latent auto-saved)")
    return "save continuation latent next to MP4"


_LATENT_PREVIEW_CACHE: dict[tuple[str, int, str], object] = {}
_LATENT_PREVIEW_CACHE_MAX = 8
_TAEH3_PREVIEW_CACHE: dict[str, object] = {}


def sibling_video_for(checkpoint_path: str | Path) -> Path | None:
    """Return the companion `.mp4` next to a `.h3cont` / `.h3full` checkpoint if it exists."""
    ckpt = Path(checkpoint_path)
    name = ckpt.name
    lower = name.lower()
    for suffix in ALL_LATENT_SUFFIXES:
        if lower.endswith(suffix.lower()):
            stem = name[:-len(suffix)]
            candidate = ckpt.with_name(f"{stem}.mp4")
            try:
                resolved = candidate.resolve(strict=True)
            except (OSError, ValueError):
                return None
            return resolved if resolved.is_file() else None
    return None


def _decode_latent_boundary_taeh3(ckpt_path: Path, which: str, taesd_folder: str, *, frame_index: int | None = None):
    """Best-effort CPU preview decode using an already-present `taeh3.safetensors` (never downloads)."""
    try:
        from PIL import Image
        from safetensors import safe_open

        from .native import taeh3

        taeh3_path = taeh3.path_in(taesd_folder)
        if not taeh3_path or not Path(taeh3_path).is_file():
            return None
        target_local_idx = None
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as reader:
            if "video_latent" not in reader.keys():
                return None
            lat_slice = reader.get_slice("video_latent")
            shape = lat_slice.get_shape()
            if len(shape) != 5 or shape[2] < 1:
                return None
            total_t = int(shape[2])
            if frame_index is not None:
                chunk = int(frame_index) // 17
                start = max(chunk - 2, 0) * 5
                end = min(total_t, (chunk + 1) * 5)
                if start >= total_t:
                    start = max(0, total_t - 5)
                    end = total_t
                lat = lat_slice[:, :, start:end, :, :]
                target_local_idx = max(0, int(frame_index) - (start // 5) * 17)
            elif which == "first":
                end = min(total_t, TAEH3_FIRST_SLICE_LATENTS)
                lat = lat_slice[:, :, :end, :, :]
            else:
                tail_t = min(total_t, TAEH3_LAST_SLICE_LATENTS)
                start = ((total_t - tail_t) // 5) * 5 if total_t > tail_t else 0
                lat = lat_slice[:, :, start:total_t, :, :]
        lat = lat.float().cpu()
        # Exit inference_mode so cached TAEH3 weights keep valid version counters if Gradio calls from inference_mode.
        with torch.inference_mode(False):
            model = _TAEH3_PREVIEW_CACHE.get(taeh3_path)
            if model is None:
                model = taeh3.load(taeh3_path, lambda: None, device="cpu")
                _TAEH3_PREVIEW_CACHE.clear()
                _TAEH3_PREVIEW_CACHE[taeh3_path] = model
            with torch.no_grad():
                if getattr(model, "temporal", True):
                    if target_local_idx is not None:
                        frame = taeh3._decode_frames_streaming(
                            model.decoder, lat, [target_local_idx], start_token=0
                        )[0][0]
                    else:
                        frames = taeh3.decode_video(model.decoder, lat)
                        frame = frames[0, 0 if which == "first" else -1]
                else:
                    if target_local_idx is not None:
                        tok = min(lat.shape[2] - 1, target_local_idx // 4)
                        frame = model.decoder(lat[:, :, tok]).clamp(0, 1)[0]
                    else:
                        frame = model.decoder(lat[:, :, 0 if which == "first" else -1]).clamp(0, 1)[0]
        arr = frame.clamp(0, 1).mul(255).round().to(torch.uint8).permute(1, 2, 0).contiguous().numpy()
        return Image.fromarray(arr, mode="RGB")
    except Exception:
        return None


def extract_latent_preview_frame(
    path_or_file,
    *,
    which: str = "last",
    frame_index: int | None = None,
    allowed_roots=(),
    ffmpeg: str = "",
    taesd_folder: str = "",
):
    """Extract the first, last, or arbitrary preview frame for a `.h3cont` / `.h3full` latent anchor.

    Prefers the companion MP4 (via `previous_video` within `allowed_roots` or sibling `.mp4`) using FFmpeg,
    resizes to the latent's `(width, height)` so crop overlay pixel counts stay exact, and falls back to an
    already-installed `taeh3.safetensors` when no MP4 is available. Returns a PIL Image or None.
    """
    if which not in ("first", "last"):
        return None
    raw = extract_file_path(path_or_file)
    if not raw:
        return None
    ckpt = Path(raw)
    try:
        mtime_ns = ckpt.stat().st_mtime_ns
    except OSError:
        return None
    try:
        summary = inspect_checkpoint(ckpt)
    except H3Error:
        return None

    clamped_idx = None
    if frame_index is not None:
        clamped_idx = max(0, min(int(frame_index), max(0, summary.frames - 1)))
        cache_key = (str(ckpt), mtime_ns, "frame", clamped_idx)
    else:
        cache_key = (str(ckpt), mtime_ns, which)
    cached = _LATENT_PREVIEW_CACHE.get(cache_key)
    if cached is not None:
        return cached

    img = None
    video_path, _note = resolve_previous_video(summary, allowed_roots=allowed_roots)
    if video_path is None:
        video_path = sibling_video_for(ckpt)
    if video_path is not None:
        if clamped_idx is not None:
            read_which = "first"
            if not summary.is_full and summary.total_frames > summary.frames and summary.direction != DIRECTION_BACKWARD:
                read_index = (summary.total_frames - summary.frames) + clamped_idx
            else:
                read_index = clamped_idx
        else:
            read_which = which
            read_index = None
            if not summary.is_full and summary.total_frames > summary.frames:
                if summary.direction == DIRECTION_BACKWARD:
                    # Backward checkpoints store the leading [0, summary.frames) window of the stitched MP4.
                    read_which = "first"
                    read_index = 0 if which == "first" else max(0, summary.frames - 1)
                elif which == "first":
                    read_index = max(0, summary.total_frames - summary.frames)
        try:
            from . import media

            img = media.read_frame(video_path, which=read_which, frame_index=read_index, ffmpeg=ffmpeg)
        except Exception:
            img = None
        if img is not None and summary.width > 0 and summary.height > 0 and img.size != (summary.width, summary.height):
            from PIL import Image

            resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.LANCZOS)
            img = img.resize((summary.width, summary.height), resample)

    if img is None and taesd_folder:
        img = _decode_latent_boundary_taeh3(ckpt, which, taesd_folder, frame_index=clamped_idx)

    if img is not None:
        if len(_LATENT_PREVIEW_CACHE) >= _LATENT_PREVIEW_CACHE_MAX:
            _LATENT_PREVIEW_CACHE.pop(next(iter(_LATENT_PREVIEW_CACHE)))
        _LATENT_PREVIEW_CACHE[cache_key] = img
    return img


MIN_TRIM_FRAMES = 22
MIN_SLICE_FRAMES = 5


def valid_trim_frame_counts(total_frames: int) -> list[int]:
    """Return all causal H3 `17k + 5` frame counts `>= 22` and strictly less than `total_frames`."""
    total = int(total_frames)
    out = []
    f = MIN_TRIM_FRAMES
    while f < total:
        out.append(f)
        f += 17
    return out


def valid_front_trim_starts(total_frames: int) -> list[int]:
    """Return all phase-aligned front-trim start offsets `17*m` (`m >= 1`) yielding a valid `17k + 5` tail `>= 22f`."""
    total = int(total_frames)
    if total < MIN_TRIM_FRAMES + 17 or (total - 5) % 17 != 0:
        return []
    out = []
    drop = 17
    while total - drop >= MIN_TRIM_FRAMES:
        out.append(drop)
        drop += 17
    return out


def valid_middle_slice_starts(total_frames: int) -> list[int]:
    """Return all phase-aligned slice start offsets `17*m` yielding at least `MIN_SLICE_FRAMES` frames."""
    total = int(total_frames)
    if total < MIN_TRIM_FRAMES or (total - 5) % 17 != 0:
        return []
    return list(range(0, total - MIN_SLICE_FRAMES + 1, 17))


def valid_middle_slice_ends(total_frames: int) -> list[int]:
    """Return all phase-aligned slice end offsets `17k + 5` (`>= MIN_SLICE_FRAMES`, `<= total_frames`)."""
    total = int(total_frames)
    if total < MIN_TRIM_FRAMES or (total - 5) % 17 != 0:
        return []
    return list(range(MIN_SLICE_FRAMES, total + 1, 17))


def _downsample_frames_for_freeze(frames: np.ndarray, sample_size: int) -> np.ndarray:
    arr = np.asarray(frames)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
        if np.asarray(frames).dtype != np.uint8 and float(np.max(arr)) <= 1.5:
            arr = arr * 255.0
    h, w = int(arr.shape[1]), int(arr.shape[2])
    longest = max(h, w)
    if sample_size > 0 and longest > sample_size:
        stride = max(1, (longest + sample_size - 1) // sample_size)
        arr = arr[:, ::stride, ::stride, :]
    return arr


def _snap_down_17k5(frame_idx: int, total_frames: int, *, min_keep_frames: int) -> int | None:
    if frame_idx < min_keep_frames or frame_idx >= total_frames:
        return None
    if frame_idx < 5:
        return None
    snapped = 5 + ((int(frame_idx) - 5) // 17) * 17
    if snapped < min_keep_frames or snapped >= total_frames:
        return None
    return snapped


def detect_frozen_tail(
    frames: np.ndarray,
    *,
    max_check_frames: int = 96,
    sample_size: int = 192,
    tail_window: int = 15,
    landed_thresh: float = 4.0,
    step_thresh: float = 2.0,
    min_keep_frames: int = 17,
) -> int | None:
    """Detect a stalled/frozen ending using two gates (landed median + frame-to-frame static).

    Returns a snapped H3 `17k + 5` pixel frame count to keep (matching `5k + 2` latents), or `None`.
    """
    if frames is None or getattr(frames, "ndim", 0) != 4:
        return None
    total = int(frames.shape[0])
    win = max(2, int(tail_window))
    if total <= max(int(min_keep_frames), win) + 1:
        return None
    start_off = max(0, total - max(win + 2, int(max_check_frames)))
    small = _downsample_frames_for_freeze(frames[start_off:], int(sample_size))
    n = int(small.shape[0])
    landed = np.median(small[-win:], axis=0)
    freeze_local = n - 1
    frozen_count = 0
    for i in range(n - 1, 0, -1):
        diff_landed = float(np.mean(np.abs(small[i] - landed)))
        diff_step = float(np.mean(np.abs(small[i] - small[i - 1])))
        if diff_landed <= landed_thresh and diff_step <= step_thresh:
            freeze_local = i
            frozen_count += 1
        else:
            break
    if frozen_count < 2:
        return None
    freeze_start = start_off + freeze_local
    return _snap_down_17k5(freeze_start, total, min_keep_frames=int(min_keep_frames))


def detect_frozen_tail_latent(
    video_latent: torch.Tensor,
    *,
    min_keep_lat: int = 4,
    landed_thresh: float = 0.08,
    step_thresh: float = 0.04,
) -> int | None:
    """Detect a stalled/frozen tail in a `[1, C, T_lat, H, W]` video latent on CPU.

    Returns a snapped H3 `17k + 5` pixel frame count (corresponding to `5k + 2` latents), or `None`.
    """
    if video_latent is None or video_latent.ndim != 5:
        return None
    lat = video_latent[:1].detach().float().cpu()
    t_lat = int(lat.shape[2])
    if t_lat <= max(int(min_keep_lat), 4):
        return None
    tail_k = min(3, t_lat)
    landed = lat[:, :, -tail_k:].median(dim=2).values
    freeze_lat = t_lat - 1
    frozen_count = 0
    for i in range(t_lat - 1, 0, -1):
        cur = lat[:, :, i]
        prev = lat[:, :, i - 1]
        diff_landed = float((cur - landed).abs().mean().item())
        diff_step = float((cur - prev).abs().mean().item())
        if diff_landed <= landed_thresh and diff_step <= step_thresh:
            freeze_lat = i
            frozen_count += 1
        else:
            break
    if frozen_count < 2:
        return None
    if freeze_lat < 2 or freeze_lat < int(min_keep_lat):
        return None
    snapped_lat = 2 + ((freeze_lat - 2) // 5) * 5
    if snapped_lat < int(min_keep_lat) or snapped_lat >= t_lat:
        return None
    return pixel_frames(snapped_lat)


def _mean_luma(frames: np.ndarray) -> float:
    arr = np.asarray(frames, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    if arr.shape[-1] >= 3:
        return float(np.mean(0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]))
    return float(np.mean(arr))


def level_match(
    prev_frames: np.ndarray,
    next_frames: np.ndarray,
    *,
    clamp: tuple[float, float] = (0.82, 1.22),
    tail_frames: int = 12,
    body_skip: int = 6,
) -> np.ndarray:
    """Scale `next_frames` luminance to match `prev_frames`' closing level, preventing exposure drift."""
    if prev_frames is None or next_frames is None or len(prev_frames) == 0 or len(next_frames) == 0:
        return next_frames
    tail = prev_frames[-max(1, int(tail_frames)):]
    skip = min(max(0, int(body_skip)), max(0, len(next_frames) - 1))
    body = next_frames[skip:skip + max(1, int(tail_frames))]
    prev_l = _mean_luma(tail)
    next_l = _mean_luma(body)
    if prev_l < 1.0 or next_l < 1.0:
        return next_frames
    gain = float(np.clip(prev_l / next_l, clamp[0], clamp[1]))
    if abs(gain - 1.0) < 1e-3:
        return next_frames
    scaled = np.clip(next_frames.astype(np.float32) * gain, 0.0, 255.0)
    return np.rint(scaled).astype(np.uint8)


def luma_match(
    frames: np.ndarray,
    *,
    settle_frames: int = 6,
    body_frames: int = 12,
    clamp: tuple[float, float] = (0.85, 1.18),
) -> np.ndarray:
    """Flatten the brief post-overlap exposure flash on `frames[:settle_frames]` onto its settled body level."""
    if frames is None or len(frames) <= 1:
        return frames
    settle = min(max(0, int(settle_frames)), len(frames) - 1)
    if settle == 0:
        return frames
    body_end = min(len(frames), settle + max(1, int(body_frames)))
    body_l = _mean_luma(frames[settle:body_end])
    if body_l < 1.0:
        return frames
    out = frames.copy()
    for i in range(settle):
        fl = _mean_luma(out[i:i + 1])
        if fl < 1.0:
            continue
        gain = float(np.clip(body_l / fl, clamp[0], clamp[1]))
        if abs(gain - 1.0) >= 1e-3:
            out[i] = np.rint(np.clip(out[i].astype(np.float32) * gain, 0.0, 255.0)).astype(np.uint8)
    return out


def _normalize_trimmed_window_specs(
    raw_specs,
    total_lat: int,
    *,
    fallback_prompt: str = "",
    fallback_seed: int = 0,
) -> list[dict]:
    """Drop subsumed/zero-progress specs, recompute overlaps, and validate coverage of [0, total_lat)."""
    total = int(total_lat)
    if total <= 0:
        return []
    period = len(FRAME_PER_TOKEN)
    cleaned: list[dict] = []
    for spec in raw_specs or ():
        s_lat = int(spec.get("start_lat", 0))
        e_lat = int(spec.get("end_lat", 0))
        length = e_lat - s_lat
        if s_lat < 0 or e_lat > total or length < 2 or s_lat % period != 0 or (length - 2) % period != 0:
            continue
        while cleaned and s_lat <= cleaned[-1]["start_lat"] and e_lat >= cleaned[-1]["end_lat"]:
            cleaned.pop()
        if cleaned and e_lat <= cleaned[-1]["end_lat"]:
            continue
        cleaned.append(
            {
                "start_lat": s_lat,
                "end_lat": e_lat,
                "prompt": str(spec.get("prompt", "") or ""),
                "seed": int(spec.get("seed", 0) or 0),
            }
        )

    valid = bool(cleaned) and cleaned[0]["start_lat"] == 0 and cleaned[-1]["end_lat"] == total
    result: list[dict] = []
    if valid:
        for idx, item in enumerate(cleaned):
            s_lat = item["start_lat"]
            e_lat = item["end_lat"]
            length = e_lat - s_lat
            if idx == 0:
                ov_frames = 0
            else:
                prev_end = cleaned[idx - 1]["end_lat"]
                prev_len = prev_end - cleaned[idx - 1]["start_lat"]
                ov_lat = prev_end - s_lat
                if ov_lat < 2 or ov_lat >= length or ov_lat >= prev_len or (ov_lat - 2) % period != 0:
                    valid = False
                    break
                ov_frames = pixel_frames(ov_lat)
            result.append(
                window_spec_entry(
                    s_lat,
                    e_lat,
                    overlap_frames=ov_frames,
                    prompt=item["prompt"],
                    seed=item["seed"],
                )
            )
    if valid:
        return result
    return [window_spec_entry(0, total, overlap_frames=0, prompt=fallback_prompt, seed=fallback_seed)]


def _trim_window_specs(window_specs, keep_lat_t: int) -> list[dict]:
    specs = list(window_specs or ())
    if not specs:
        return []
    keep = int(keep_lat_t)
    raw: list[dict] = []
    for spec in specs:
        start_lat = int(spec.get("start_lat", 0))
        end_lat = int(spec.get("end_lat", 0))
        if start_lat >= keep:
            break
        clamped_end = min(end_lat, keep)
        if clamped_end <= start_lat:
            continue
        raw.append(
            {
                "start_lat": start_lat,
                "end_lat": clamped_end,
                "prompt": str(spec.get("prompt", "") or ""),
                "seed": int(spec.get("seed", 0) or 0),
            }
        )
    fallback = raw[0] if raw else specs[0]
    return _normalize_trimmed_window_specs(
        raw,
        keep,
        fallback_prompt=str(fallback.get("prompt", "") or ""),
        fallback_seed=int(fallback.get("seed", 0) or 0),
    )


def _shift_and_trim_window_specs(window_specs, drop_lat_t: int) -> list[dict]:
    specs = list(window_specs or ())
    if not specs:
        return []
    drop = int(drop_lat_t)
    total_remaining = max((int(s.get("end_lat", 0)) for s in specs), default=0) - drop
    raw: list[dict] = []
    for spec in specs:
        start_lat = int(spec.get("start_lat", 0))
        end_lat = int(spec.get("end_lat", 0))
        if end_lat <= drop:
            continue
        new_start = max(0, start_lat - drop)
        new_end = end_lat - drop
        if new_end <= new_start:
            continue
        raw.append(
            {
                "start_lat": new_start,
                "end_lat": new_end,
                "prompt": str(spec.get("prompt", "") or ""),
                "seed": int(spec.get("seed", 0) or 0),
            }
        )
    if total_remaining <= 0:
        return []
    fallback = raw[0] if raw else specs[-1]
    return _normalize_trimmed_window_specs(
        raw,
        total_remaining,
        fallback_prompt=str(fallback.get("prompt", "") or ""),
        fallback_seed=int(fallback.get("seed", 0) or 0),
    )


def _trim_base_stem(ckpt: Path, prev_video: Path | None, clip_name: str | None = None) -> str:
    if clip_name:
        from . import clip_naming

        try:
            _subfolders, safe_stem = clip_naming.sanitize_clip_name(clip_name)
        except H3Error:
            safe_stem = ""
        if safe_stem:
            return safe_stem
    if prev_video is not None:
        return prev_video.stem
    name = ckpt.name
    lower = name.lower()
    for suffix in (*ALL_LATENT_SUFFIXES, ".safetensors"):
        if lower.endswith(suffix.lower()):
            return name[:-len(suffix)]
    return ckpt.stem


def _pick_trim_output_dir(
    ckpt: Path,
    prev_video: Path | None,
    output_dir: str | Path | None,
    allowed_roots=(),
) -> Path:
    if output_dir:
        return Path(output_dir).resolve()
    if prev_video is not None:
        return prev_video.parent
    ckpt_dir = ckpt.resolve().parent
    roots = [Path(r).resolve() for r in (allowed_roots or ()) if r]
    if not roots:
        return ckpt_dir
    for root in roots:
        try:
            ckpt_dir.relative_to(root)
            return ckpt_dir
        except ValueError:
            continue
    for root in roots:
        if root.is_dir():
            return root
    return ckpt_dir


def _unique_tagged_paths(out_dir: Path, stem: str, tag: str, suffix: str) -> tuple[Path, Path]:
    base = f"{stem}_{tag}"
    idx = 1
    while True:
        cur = base if idx == 1 else f"{base}_{idx}"
        out_ckpt = out_dir / f"{cur}{suffix}"
        out_mp4 = out_dir / f"{cur}.mp4"
        if not out_ckpt.exists() and not out_mp4.exists():
            return out_ckpt, out_mp4
        idx += 1


def _unique_trim_paths(out_dir: Path, stem: str, keep_frames: int, suffix: str) -> tuple[Path, Path]:
    return _unique_tagged_paths(out_dir, stem, f"trim{keep_frames}f", suffix)


def _video_prefix_frames(state: ContinuationState | CheckpointSummary) -> int:
    if state.is_full or state.total_frames <= state.frames or state.direction == DIRECTION_BACKWARD:
        return 0
    return max(0, int(state.total_frames) - int(state.frames))


def _default_relative_paths() -> bool:
    try:
        from modules import shared

        return bool(getattr(shared.opts, "h3_relative_paths", True))
    except Exception:
        return True


def _apply_clip_name_to_dir_and_stem(
    out_dir: Path,
    stem: str,
    clip_name: str | None,
    allowed_roots=(),
) -> tuple[Path, str]:
    if not clip_name:
        return out_dir, stem
    from . import clip_naming

    try:
        subfolders, safe_stem = clip_naming.sanitize_clip_name(clip_name)
    except H3Error:
        return out_dir, stem
    next_dir = out_dir
    if subfolders:
        safe_dir = clip_naming.safe_subfolder_path(out_dir, subfolders, allowed_roots)
        if safe_dir is not None:
            next_dir = safe_dir
            next_dir.mkdir(parents=True, exist_ok=True)
    return next_dir, (safe_stem or stem)


def _load_trim_context(
    path_or_file,
    *,
    output_dir: str | Path | None = None,
    allowed_roots=(),
    action_label: str = "trim",
    clip_name: str | None = None,
) -> tuple[ContinuationState, Path | None, Path, str, str]:
    raw = extract_file_path(path_or_file)
    if not raw:
        raise H3Error(f"Select a .h3cont.safetensors or .h3full.safetensors file to {action_label}.")
    ckpt = Path(raw)
    state = load_checkpoint(ckpt)
    prev_video, _note = resolve_previous_video(state, allowed_roots=allowed_roots)
    if prev_video is None:
        prev_video = sibling_video_for(ckpt)
    out_dir = _pick_trim_output_dir(ckpt, prev_video, output_dir, allowed_roots=allowed_roots)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = FULL_SUFFIX if state.is_full else SUFFIX
    stem = _trim_base_stem(ckpt, prev_video, clip_name=clip_name)
    out_dir, stem = _apply_clip_name_to_dir_and_stem(out_dir, stem, clip_name, allowed_roots=allowed_roots)
    return state, prev_video, out_dir, stem, suffix


def _record_recent_saved(path: str, *, is_full: bool) -> None:
    try:
        from . import recent_latents

        recent_latents.record_saved(path, is_full=is_full)
    except Exception:
        pass


def _save_sliced_checkpoint(
    state: ContinuationState,
    *,
    video_latent: torch.Tensor,
    audio_latent: torch.Tensor | None,
    frames: int,
    window_specs: list[dict],
    prev_video: Path | None,
    out_dir: Path,
    stem: str,
    tag: str,
    suffix: str,
    trim_mp4_fn,
    mp4_total_frames: int,
    allowed_roots=(),
    relative_paths: bool | None = None,
    log_label: str = "Trim latent",
    clip_name: str | None = None,
    direction: str | None = None,
) -> tuple[str, str]:
    out_dir, stem = _apply_clip_name_to_dir_and_stem(out_dir, stem, clip_name, allowed_roots=allowed_roots)
    out_ckpt, out_mp4 = _unique_tagged_paths(out_dir, stem, tag, suffix)
    trimmed_mp4 = ""
    if prev_video is not None and prev_video.is_file():
        try:
            trim_mp4_fn(prev_video, out_mp4)
            trimmed_mp4 = str(out_mp4)
        except Exception as exc:
            print(f"[MiniMax H3] {log_label}: companion MP4 could not be trimmed ({exc}); saving latent only.")

    use_relative = _default_relative_paths() if relative_paths is None else bool(relative_paths)
    stored_prev = portable_video_path(
        trimmed_mp4,
        base_dir=out_ckpt.parent,
        allowed_roots=allowed_roots,
        relative=use_relative,
    )
    saved_path = save_checkpoint(
        out_ckpt,
        video_latent,
        audio_latent,
        frames=frames,
        width=state.width,
        height=state.height,
        seed=state.seed,
        previous_video=stored_prev,
        window_index=state.window_index,
        total_frames=(mp4_total_frames if trimmed_mp4 else frames),
        is_full=state.is_full,
        window_specs=window_specs,
        direction=(state.direction if direction is None else direction),
    )
    _record_recent_saved(saved_path, is_full=state.is_full)
    return saved_path, trimmed_mp4


def _loop_mp4_frame_limit(state: ContinuationState, prev_video: Path | None, ffmpeg: str = "") -> int | None:
    """Return companion -loop.mp4 frame count for a Loop .h3full checkpoint, or None if unavailable."""
    if not (is_loop_checkpoint(state) and state.is_full and prev_video is not None and prev_video.is_file()):
        return None
    try:
        from . import media

        info = media.probe_video(prev_video, ffmpeg=ffmpeg)
        return max(1, round(info.seconds * FPS)) if info.seconds > 0 else None
    except Exception:
        return None


def _slice_head_tensors(state: ContinuationState, keep_frames: int) -> tuple[torch.Tensor, torch.Tensor | None, list[dict]]:
    keep_lat_t = latent_frames(keep_frames)
    trimmed_video = state.video_latent[:, :, :keep_lat_t].contiguous()
    trimmed_audio = None
    if state.audio_latent is not None:
        keep_aud_t = max(
            1,
            min(int(state.audio_latent.shape[-1]), round(keep_frames / float(FPS) * AUDIO_LATENTS_PER_SECOND)),
        )
        trimmed_audio = state.audio_latent[:, :, :, :keep_aud_t].contiguous()
    trimmed_specs = _trim_window_specs(state.window_specs, keep_lat_t)
    return trimmed_video, trimmed_audio, trimmed_specs


def _slice_tail_tensors(state: ContinuationState, start_frame: int) -> tuple[int, torch.Tensor, torch.Tensor | None, list[dict]]:
    remaining = state.frames - start_frame
    drop_lat_t = int(state.video_latent.shape[2]) - latent_frames(remaining)
    if drop_lat_t <= 0 or drop_lat_t % len(FRAME_PER_TOKEN) != 0:
        raise H3Error(
            f"Front-trim at frame {start_frame} is not phase-aligned for a {state.frames}f latent "
            f"(latent drop {drop_lat_t} must be a positive multiple of {len(FRAME_PER_TOKEN)})."
        )
    trimmed_video = state.video_latent[:, :, drop_lat_t:].contiguous()
    validate_video_latent(trimmed_video, "Trimmed tail video latent")
    trimmed_audio = None
    if state.audio_latent is not None:
        total_aud_t = int(state.audio_latent.shape[-1])
        keep_aud_t = max(1, min(total_aud_t, round(remaining / float(FPS) * AUDIO_LATENTS_PER_SECOND)))
        drop_aud_t = round(start_frame / float(FPS) * AUDIO_LATENTS_PER_SECOND)
        # Prevent rounding from starving the tail (e.g. 56f->22f: 93 - 57 = 36 < 37 steps).
        drop_aud_t = max(0, min(drop_aud_t, total_aud_t - keep_aud_t))
        trimmed_audio = state.audio_latent[:, :, :, drop_aud_t:].contiguous()
    trimmed_specs = _shift_and_trim_window_specs(state.window_specs, drop_lat_t)
    return remaining, trimmed_video, trimmed_audio, trimmed_specs


def trim_checkpoint(
    path_or_file,
    keep_frames: int,
    *,
    output_dir: str | Path | None = None,
    allowed_roots=(),
    ffmpeg: str = "",
    relative_paths: bool | None = None,
    clip_name: str | None = None,
) -> tuple[str, str]:
    """Slice a `.h3cont` or `.h3full` latent (and companion MP4, if found) to the first `keep_frames` (`17k + 5`).

    Returns `(trimmed_latent_path, trimmed_mp4_path)` where `trimmed_mp4_path` is `""` if no MP4 was trimmed.
    """
    state, prev_video, out_dir, stem, suffix = _load_trim_context(
        path_or_file,
        output_dir=output_dir,
        allowed_roots=allowed_roots,
        action_label="trim",
        clip_name=clip_name,
    )
    keep = int(keep_frames)
    valid = valid_trim_frame_counts(state.frames)
    if keep not in valid:
        choices = ", ".join(str(v) for v in valid) if valid else "none (already minimum length)"
        raise H3Error(f"Cannot trim {state.frames}f latent to {keep}f. Valid H3 grid targets: {choices}.")

    save_direction: str | None = None
    eff_prev_video = prev_video
    if is_loop_checkpoint(state):
        if state.is_full:
            mp4_limit = _loop_mp4_frame_limit(state, prev_video, ffmpeg=ffmpeg)
            if mp4_limit is not None and keep > mp4_limit:
                raise H3Error(
                    f"Cannot keep {keep}f from Loop checkpoint {state.path.name}: its companion -loop.mp4 is only "
                    f"{mp4_limit}f (the trailing wrap-around frames were trimmed). Choose a cut <= {mp4_limit}f."
                )
            save_direction = DIRECTION_FORWARD
        else:
            eff_prev_video = None
            if keep <= state.frames - DEFAULT_OVERLAP_FRAMES:
                save_direction = DIRECTION_FORWARD

    trimmed_video, trimmed_audio, trimmed_specs = _slice_head_tensors(state, keep)
    prefix = _video_prefix_frames(state)
    mp4_keep_frames = max(keep, prefix + keep) if prefix else keep

    def _trim_head_mp4(src: Path, dst: Path) -> None:
        from . import audio_seam, media

        media.trim_video(src, dst, mp4_keep_frames, ffmpeg=ffmpeg)
        audio_seam.trim_audio_sidecar(src, dst, 0, mp4_keep_frames)

    return _save_sliced_checkpoint(
        state,
        video_latent=trimmed_video,
        audio_latent=trimmed_audio,
        frames=keep,
        window_specs=trimmed_specs,
        prev_video=eff_prev_video,
        out_dir=out_dir,
        stem=stem,
        tag=f"trim{keep}f",
        suffix=suffix,
        trim_mp4_fn=_trim_head_mp4,
        mp4_total_frames=mp4_keep_frames,
        allowed_roots=allowed_roots,
        relative_paths=relative_paths,
        log_label="Trim latent",
        direction=save_direction,
    )


def trim_checkpoint_tail(
    path_or_file,
    start_frame: int,
    *,
    output_dir: str | Path | None = None,
    allowed_roots=(),
    ffmpeg: str = "",
    relative_paths: bool | None = None,
    clip_name: str | None = None,
) -> tuple[str, str]:
    """Drop the first `start_frame` frames (`17*m`) from a `.h3cont`/`.h3full` latent, keeping the phase-aligned tail.

    Returns `(trimmed_latent_path, trimmed_mp4_path)` where `trimmed_mp4_path` is `""` if no MP4 was trimmed.
    """
    state, prev_video, out_dir, stem, suffix = _load_trim_context(
        path_or_file,
        output_dir=output_dir,
        allowed_roots=allowed_roots,
        action_label="front-trim",
        clip_name=clip_name,
    )
    start = int(start_frame)
    valid = valid_front_trim_starts(state.frames)
    if start not in valid:
        choices = ", ".join(str(v) for v in valid) if valid else "none (already minimum length)"
        raise H3Error(f"Cannot front-trim {state.frames}f latent from frame {start}. Valid starts: {choices}.")

    remaining, trimmed_video, trimmed_audio, trimmed_specs = _slice_tail_tensors(state, start)
    mp4_start = _video_prefix_frames(state) + start

    def _trim_tail_mp4(src: Path, dst: Path) -> None:
        from . import audio_seam, media

        media.trim_video_range(src, dst, mp4_start, None, ffmpeg=ffmpeg)
        audio_seam.trim_audio_sidecar(src, dst, mp4_start, remaining)

    return _save_sliced_checkpoint(
        state,
        video_latent=trimmed_video,
        audio_latent=trimmed_audio,
        frames=remaining,
        window_specs=trimmed_specs,
        prev_video=prev_video,
        out_dir=out_dir,
        stem=stem,
        tag=f"tail{remaining}f",
        suffix=suffix,
        trim_mp4_fn=_trim_tail_mp4,
        mp4_total_frames=remaining,
        allowed_roots=allowed_roots,
        relative_paths=relative_paths,
        log_label="Front-trim latent",
    )


def excise_checkpoint_middle(
    path_or_file,
    cut_start: int,
    cut_end: int,
    *,
    output_dir: str | Path | None = None,
    allowed_roots=(),
    ffmpeg: str = "",
    relative_paths: bool | None = None,
    clip_name: str | None = None,
) -> tuple[tuple[str, str], tuple[str, str]]:
    """Excise `[cut_start, cut_end)` from a latent, saving both Left and Right Bridge-ready checkpoints + MP4s.

    Returns `((left_ckpt, left_mp4), (right_ckpt, right_mp4))`.
    """
    state, prev_video, out_dir, stem, suffix = _load_trim_context(
        path_or_file,
        output_dir=output_dir,
        allowed_roots=allowed_roots,
        action_label="excise",
        clip_name=clip_name,
    )
    c_start = int(cut_start)
    c_end = int(cut_end)
    valid_left = valid_trim_frame_counts(state.frames)
    valid_right = valid_front_trim_starts(state.frames)
    if not any(r > left for left in valid_left for r in valid_right):
        raise H3Error(f"Latent is too short ({state.frames}f) to excise a middle segment (minimum 56f).")
    if c_start not in valid_left:
        choices = ", ".join(str(v) for v in valid_left) if valid_left else "none"
        raise H3Error(f"Invalid cut start ({c_start}f) for {state.frames}f latent. Valid Left cuts: {choices}.")
    if c_end not in valid_right:
        choices = ", ".join(str(v) for v in valid_right) if valid_right else "none"
        raise H3Error(f"Invalid resume frame ({c_end}f) for {state.frames}f latent. Valid Right starts: {choices}.")
    if c_end <= c_start:
        raise H3Error(f"Resume frame ({c_end}f) must be greater than cut start ({c_start}f).")

    left_direction: str | None = None
    eff_prev_video = prev_video
    if is_loop_checkpoint(state):
        if state.is_full:
            mp4_limit = _loop_mp4_frame_limit(state, prev_video, ffmpeg=ffmpeg)
            if mp4_limit is not None and c_start > mp4_limit:
                raise H3Error(
                    f"Cannot cut left side at {c_start}f from Loop checkpoint {state.path.name}: its companion "
                    f"-loop.mp4 is only {mp4_limit}f (the trailing wrap-around frames were trimmed). "
                    f"Choose a cut <= {mp4_limit}f."
                )
            left_direction = DIRECTION_FORWARD
        else:
            eff_prev_video = None
            if c_start <= state.frames - DEFAULT_OVERLAP_FRAMES:
                left_direction = DIRECTION_FORWARD

    prefix = _video_prefix_frames(state)
    left_v, left_a, left_specs = _slice_head_tensors(state, c_start)
    left_mp4_keep = max(c_start, prefix + c_start) if prefix else c_start

    def _trim_left_mp4(src: Path, dst: Path) -> None:
        from . import audio_seam, media

        media.trim_video(src, dst, left_mp4_keep, ffmpeg=ffmpeg)
        audio_seam.trim_audio_sidecar(src, dst, 0, left_mp4_keep)

    left_result = _save_sliced_checkpoint(
        state,
        video_latent=left_v,
        audio_latent=left_a,
        frames=c_start,
        window_specs=left_specs,
        prev_video=eff_prev_video,
        out_dir=out_dir,
        stem=stem,
        tag=f"left{c_start}f",
        suffix=suffix,
        trim_mp4_fn=_trim_left_mp4,
        mp4_total_frames=left_mp4_keep,
        allowed_roots=allowed_roots,
        relative_paths=relative_paths,
        log_label="Excise latent (left)",
        direction=left_direction,
    )

    right_frames, right_v, right_a, right_specs = _slice_tail_tensors(state, c_end)
    right_mp4_start = prefix + c_end

    def _trim_right_mp4(src: Path, dst: Path) -> None:
        from . import audio_seam, media

        media.trim_video_range(src, dst, right_mp4_start, None, ffmpeg=ffmpeg)
        audio_seam.trim_audio_sidecar(src, dst, right_mp4_start, right_frames)

    right_result = _save_sliced_checkpoint(
        state,
        video_latent=right_v,
        audio_latent=right_a,
        frames=right_frames,
        window_specs=right_specs,
        prev_video=eff_prev_video,
        out_dir=out_dir,
        stem=stem,
        tag=f"right{right_frames}f",
        suffix=suffix,
        trim_mp4_fn=_trim_right_mp4,
        mp4_total_frames=right_frames,
        allowed_roots=allowed_roots,
        relative_paths=relative_paths,
        log_label="Excise latent (right)",
    )
    return left_result, right_result


def _slice_middle_tensors(
    state: ContinuationState,
    start_frame: int,
    end_frame: int,
) -> tuple[int, torch.Tensor, torch.Tensor | None, list[dict]]:
    start = int(start_frame)
    end = int(end_frame)
    length = end - start
    if start < 0 or start % 17 != 0 or length < MIN_SLICE_FRAMES or (length - 5) % 17 != 0:
        raise H3Error(
            f"Middle slice [{start}, {end}) is not phase-aligned for H3 "
            f"(start must be 17*m, length must be 17k + 5 >= {MIN_SLICE_FRAMES})."
        )
    drop_lat_t = (start // 17) * len(FRAME_PER_TOKEN)
    keep_lat_t = latent_frames(length)
    end_lat_t = drop_lat_t + keep_lat_t
    if end_lat_t > int(state.video_latent.shape[2]):
        raise H3Error(
            f"Middle slice [{start}, {end}) exceeds video latent length "
            f"({state.video_latent.shape[2]} tokens)."
        )
    trimmed_video = state.video_latent[:, :, drop_lat_t:end_lat_t].contiguous()
    validate_video_latent(trimmed_video, "Extracted middle video latent")
    trimmed_audio = None
    if state.audio_latent is not None:
        total_aud_t = int(state.audio_latent.shape[-1])
        keep_aud_t = max(1, min(total_aud_t, round(length / float(FPS) * AUDIO_LATENTS_PER_SECOND)))
        drop_aud_t = max(0, min(round(start / float(FPS) * AUDIO_LATENTS_PER_SECOND), total_aud_t - keep_aud_t))
        trimmed_audio = state.audio_latent[:, :, :, drop_aud_t:drop_aud_t + keep_aud_t].contiguous()
    specs = _shift_and_trim_window_specs(state.window_specs, drop_lat_t) if drop_lat_t > 0 else list(state.window_specs or ())
    trimmed_specs = _trim_window_specs(specs, keep_lat_t)
    return length, trimmed_video, trimmed_audio, trimmed_specs


def extract_checkpoint_middle(
    path_or_file,
    start_frame: int,
    end_frame: int,
    *,
    output_dir: str | Path | None = None,
    allowed_roots=(),
    ffmpeg: str = "",
    relative_paths: bool | None = None,
    clip_name: str | None = None,
) -> tuple[str, str]:
    """Extract `[start_frame, end_frame)` (`start=17m`, `end-start=17k+5`) from a latent (+ companion MP4)."""
    state, prev_video, out_dir, stem, suffix = _load_trim_context(
        path_or_file,
        output_dir=output_dir,
        allowed_roots=allowed_roots,
        action_label="extract middle slice",
        clip_name=clip_name,
    )
    start = int(start_frame)
    end = int(end_frame)
    valid_starts = valid_middle_slice_starts(state.frames)
    valid_ends = valid_middle_slice_ends(state.frames)
    if start not in valid_starts:
        choices = ", ".join(str(v) for v in valid_starts) if valid_starts else "none"
        raise H3Error(f"Invalid slice start ({start}f) for {state.frames}f latent. Valid starts: {choices}.")
    if end not in valid_ends:
        choices = ", ".join(str(v) for v in valid_ends) if valid_ends else "none"
        raise H3Error(f"Invalid slice end ({end}f) for {state.frames}f latent. Valid ends: {choices}.")
    if end <= start:
        raise H3Error(f"Slice end ({end}f) must be greater than slice start ({start}f).")
    if start == 0 and end == state.frames:
        raise H3Error(f"Slice [0, {state.frames}) matches the full latent; choose a narrower range.")

    save_direction: str | None = None
    eff_prev_video = prev_video
    if is_loop_checkpoint(state):
        if state.is_full:
            mp4_limit = _loop_mp4_frame_limit(state, prev_video, ffmpeg=ffmpeg)
            if mp4_limit is not None and end > mp4_limit:
                raise H3Error(
                    f"Cannot slice through frame {end}f from Loop checkpoint {state.path.name}: its companion "
                    f"-loop.mp4 is only {mp4_limit}f (the trailing wrap-around frames were trimmed). "
                    f"Choose an end <= {mp4_limit}f."
                )
            save_direction = DIRECTION_FORWARD
        else:
            eff_prev_video = None
            if end <= state.frames - DEFAULT_OVERLAP_FRAMES:
                save_direction = DIRECTION_FORWARD

    length, mid_v, mid_a, mid_specs = _slice_middle_tensors(state, start, end)
    prefix = _video_prefix_frames(state)
    mp4_start = prefix + start
    mp4_end = prefix + end

    def _trim_mid_mp4(src: Path, dst: Path) -> None:
        from . import audio_seam, media

        media.trim_video_range(src, dst, mp4_start, mp4_end, ffmpeg=ffmpeg)
        audio_seam.trim_audio_sidecar(src, dst, mp4_start, length)

    return _save_sliced_checkpoint(
        state,
        video_latent=mid_v,
        audio_latent=mid_a,
        frames=length,
        window_specs=mid_specs,
        prev_video=eff_prev_video,
        out_dir=out_dir,
        stem=stem,
        tag=f"slice{start}_{end}f",
        suffix=suffix,
        trim_mp4_fn=_trim_mid_mp4,
        mp4_total_frames=length,
        allowed_roots=allowed_roots,
        relative_paths=relative_paths,
        log_label="Extract middle slice",
        direction=save_direction,
    )


FILMSTRIP_MODE_FIRST = "first"
FILMSTRIP_MODE_SECOND = "second"
FILMSTRIP_MODE_EXCISE = "excise"
FILMSTRIP_MODE_MIDDLE = "middle"
_FILMSTRIP_TILE_CACHE: dict[tuple[str, int, int, str], dict[int, object]] = {}
_MAX_FILMSTRIP_CACHE_FILES = 8


def _normalize_filmstrip_mode(mode: str | None) -> str:
    raw = str(mode or "").strip().lower()
    if not raw or raw == FILMSTRIP_MODE_FIRST or "first" in raw:
        return FILMSTRIP_MODE_FIRST
    if raw == FILMSTRIP_MODE_EXCISE or raw == "both" or "excise" in raw or "bridge" in raw:
        return FILMSTRIP_MODE_EXCISE
    if raw == FILMSTRIP_MODE_MIDDLE or "middle" in raw or "extract slice" in raw:
        return FILMSTRIP_MODE_MIDDLE
    if raw == FILMSTRIP_MODE_SECOND or "second" in raw or "front" in raw or "tail" in raw:
        return FILMSTRIP_MODE_SECOND
    return FILMSTRIP_MODE_FIRST


def _filmstrip_cache_key(ckpt_path: Path, source: str) -> tuple[str, int, int, str] | None:
    try:
        resolved = ckpt_path.resolve()
        st = resolved.stat()
        return (str(resolved), int(st.st_mtime_ns), int(st.st_size), source)
    except OSError:
        return None


def _get_cached_filmstrip_tiles(key: tuple[str, int, int, str] | None) -> dict[int, object]:
    if key is None:
        return {}
    return _FILMSTRIP_TILE_CACHE.get(key, {})


def _store_cached_filmstrip_tiles(key: tuple[str, int, int, str] | None, tiles_by_idx: dict[int, object]) -> None:
    if key is None or not tiles_by_idx:
        return
    entry = _FILMSTRIP_TILE_CACHE.pop(key, None)
    if entry is None:
        entry = {}
    entry.update(tiles_by_idx)
    _FILMSTRIP_TILE_CACHE[key] = entry
    while len(_FILMSTRIP_TILE_CACHE) > _MAX_FILMSTRIP_CACHE_FILES:
        oldest = next(iter(_FILMSTRIP_TILE_CACHE))
        _FILMSTRIP_TILE_CACHE.pop(oldest, None)


def _sample_filmstrip_frames(total_frames: int, max_tiles: int, *, mode: str = FILMSTRIP_MODE_FIRST) -> list[int]:
    total = max(1, int(total_frames))
    last = total - 1
    norm_mode = _normalize_filmstrip_mode(mode)
    pts: set[int] = {0, last}
    if norm_mode in (FILMSTRIP_MODE_FIRST, FILMSTRIP_MODE_EXCISE):
        pts.update(valid_trim_frame_counts(total))
    if norm_mode in (FILMSTRIP_MODE_SECOND, FILMSTRIP_MODE_EXCISE):
        pts.update(valid_front_trim_starts(total))
    if norm_mode == FILMSTRIP_MODE_MIDDLE:
        pts.update(valid_middle_slice_starts(total))
        pts.update(valid_middle_slice_ends(total))
    candidates = sorted(pts)
    cap = max(2, int(max_tiles or 12))
    if len(candidates) <= cap:
        return candidates
    sampled: list[int] = []
    seen: set[int] = set()
    for i in range(cap):
        idx = round(i * (len(candidates) - 1) / (cap - 1))
        val = candidates[idx]
        if val not in seen:
            seen.add(val)
            sampled.append(val)
    return sampled


def _filmstrip_tiles_from_video(
    video_path: Path,
    sampled: list[int],
    *,
    prefix: int,
    ffmpeg: str = "",
    cached_tiles: dict[int, object] | None = None,
):
    try:
        from . import media

        media.find_ffmpeg(ffmpeg)
    except Exception:
        return None
    cache = cached_tiles or {}
    tiles = []
    for frame_idx in sampled:
        img = cache.get(frame_idx)
        if img is None:
            try:
                img = media.read_frame(video_path, which="first", frame_index=prefix + frame_idx, ffmpeg=ffmpeg)
            except Exception:
                return None
            if img is None:
                return None
        tiles.append(img)
    return tiles


def _filmstrip_tiles_from_taeh3(
    ckpt_path: Path,
    sampled: list[int],
    taesd_folder: str,
    *,
    cached_tiles: dict[int, object] | None = None,
):
    if not taesd_folder:
        return None
    try:
        from PIL import Image
        from safetensors import safe_open

        from .native import taeh3

        taeh3_path = taeh3.path_in(taesd_folder)
        if not taeh3_path or not Path(taeh3_path).is_file():
            return None
        cache = cached_tiles or {}
        missing = [idx for idx in sampled if idx not in cache]
        decoded: dict[int, object] = {}
        if missing:
            with safe_open(str(ckpt_path), framework="pt", device="cpu") as reader:
                if "video_latent" not in reader.keys():
                    return None
                lat = reader.get_tensor("video_latent").float().cpu()
            if lat.ndim != 5 or lat.shape[2] < 1:
                return None
            with torch.inference_mode(False):
                model = _TAEH3_PREVIEW_CACHE.get(taeh3_path)
                if model is None:
                    model = taeh3.load(taeh3_path, lambda: None, device="cpu")
                    _TAEH3_PREVIEW_CACHE.clear()
                    _TAEH3_PREVIEW_CACHE[taeh3_path] = model
                with torch.no_grad():
                    if getattr(model, "temporal", True):
                        raw_frames = taeh3._decode_frames_streaming(model.decoder, lat, missing, start_token=0)
                        tensors = [frame[0] for frame in raw_frames]
                    else:
                        tok_cache: dict[int, torch.Tensor] = {}
                        tensors = []
                        for idx in missing:
                            tok = min(int(lat.shape[2]) - 1, int(idx) // 4)
                            if tok not in tok_cache:
                                tok_cache[tok] = model.decoder(lat[:, :, tok]).clamp(0, 1)[0]
                            tensors.append(tok_cache[tok])
            for idx, frame in zip(missing, tensors, strict=True):
                arr = frame.clamp(0, 1).mul(255).round().to(torch.uint8).permute(1, 2, 0).contiguous().numpy()
                decoded[idx] = Image.fromarray(arr, mode="RGB")
        return [cache[idx] if idx in cache else decoded[idx] for idx in sampled]
    except Exception:
        return None


def _load_filmstrip_font(size: int = 20):
    from PIL import ImageFont

    target = max(10, int(size))
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "DejaVuSans-Bold.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, target)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=target)
    except TypeError:
        return ImageFont.load_default()


def _text_width(draw, text: str, font) -> float:
    try:
        return float(draw.textlength(text, font=font))
    except Exception:
        bbox = font.getbbox(text) if hasattr(font, "getbbox") else (0, 0, len(text) * 6, 10)
        return float(bbox[2] - bbox[0])


def _text_height(font, sample: str = "Ag|") -> int:
    try:
        bbox = font.getbbox(sample)
        return max(10, int(bbox[3] - bbox[1]))
    except Exception:
        return 12


def _filmstrip_grid_cols(count: int) -> int:
    if count <= 5:
        return max(1, count)
    if count == 6:
        return 3
    if count <= 8:
        return 4
    return 6


def _compose_filmstrip_sheet(
    tiles: list,
    sampled: list[int],
    *,
    tile_width: int = 224,
    mode: str = FILMSTRIP_MODE_FIRST,
    total_frames: int | None = None,
    selected_left: int | None = None,
    selected_right: int | None = None,
):
    from PIL import Image, ImageDraw

    if not tiles or len(tiles) != len(sampled):
        return None
    norm_mode = _normalize_filmstrip_mode(mode)
    total = int(total_frames) if total_frames and total_frames > 0 else (max(sampled) + 1)
    last_frame = max(0, total - 1)
    left_cuts = (
        set(valid_middle_slice_starts(total))
        if norm_mode == FILMSTRIP_MODE_MIDDLE
        else (set(valid_trim_frame_counts(total)) if norm_mode in (FILMSTRIP_MODE_FIRST, FILMSTRIP_MODE_EXCISE) else set())
    )
    right_starts = (
        set(valid_middle_slice_ends(total))
        if norm_mode == FILMSTRIP_MODE_MIDDLE
        else (
            set(valid_front_trim_starts(total)) if norm_mode in (FILMSTRIP_MODE_SECOND, FILMSTRIP_MODE_EXCISE) else set()
        )
    )

    tw = max(64, int(tile_width or 224))
    w0, h0 = tiles[0].size
    th = max(24, round(tw * h0 / max(1, w0)))
    cols = _filmstrip_grid_cols(len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    pad = 6
    accent_h = 4
    border_w = 3

    font_main = _load_filmstrip_font(max(12, min(22, round(tw * 0.095))))
    font_sub = _load_filmstrip_font(max(10, min(16, round(tw * 0.071))))
    font_badge = _load_filmstrip_font(max(10, min(13, round(tw * 0.056))))
    line1_h = _text_height(font_main, "f88 · 3.0s")
    line2_h = _text_height(font_sub, "f21 kept | f22 cut")
    footer_pad_y = 8
    line_gap = 5
    footer_h = accent_h + footer_pad_y + line1_h + line_gap + line2_h + footer_pad_y + 2
    cell_h = th + footer_h

    sheet_w = cols * tw + (cols + 1) * pad
    sheet_h = rows * cell_h + (rows + 1) * pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.LANCZOS)

    color_slate = (95, 102, 120)
    color_left = (74, 163, 255)
    color_right = (62, 207, 142)
    color_excised = (232, 92, 74)
    color_kept_mid = (62, 207, 142)
    color_footer_bg = (12, 13, 18)
    color_footer_excised = (38, 19, 21)
    color_footer_kept = (16, 36, 28)

    has_excise_span = (
        norm_mode == FILMSTRIP_MODE_EXCISE
        and selected_left is not None
        and selected_right is not None
        and selected_right > selected_left
    )
    has_middle_span = (
        norm_mode == FILMSTRIP_MODE_MIDDLE
        and selected_left is not None
        and selected_right is not None
        and selected_right > selected_left
    )

    for i, (tile, frame_idx) in enumerate(zip(tiles, sampled, strict=True)):
        row, col = divmod(i, cols)
        x = pad + col * (tw + pad)
        y = pad + row * (cell_h + pad)
        resized = tile.resize((tw, th), resample) if tile.size != (tw, th) else tile
        sheet.paste(resized, (x, y))

        is_left_cut = frame_idx in left_cuts
        is_right_start = frame_idx in right_starts
        is_sel_left = (
            norm_mode in (FILMSTRIP_MODE_FIRST, FILMSTRIP_MODE_EXCISE, FILMSTRIP_MODE_MIDDLE)
            and selected_left is not None
            and frame_idx == int(selected_left)
            and is_left_cut
        )
        is_sel_right = (
            norm_mode in (FILMSTRIP_MODE_SECOND, FILMSTRIP_MODE_EXCISE, FILMSTRIP_MODE_MIDDLE)
            and selected_right is not None
            and frame_idx == int(selected_right)
            and is_right_start
        )
        in_excised = (
            has_excise_span
            and int(selected_left) < frame_idx < int(selected_right)
        )
        in_kept_mid = (
            has_middle_span
            and int(selected_left) < frame_idx < int(selected_right)
        )

        # Dedicated dark footer band strictly BELOW the thumbnail (zero overlap with video imagery).
        fy = y + th
        footer_bg = color_footer_excised if in_excised else (color_footer_kept if in_kept_mid else color_footer_bg)
        draw.rectangle([x, fy, x + tw, fy + footer_h], fill=footer_bg)

        if is_sel_left:
            accent = color_left
        elif is_sel_right:
            accent = color_right
        elif in_excised:
            accent = color_excised
        elif in_kept_mid:
            accent = color_kept_mid
        elif is_left_cut:
            accent = color_left
        elif is_right_start:
            accent = color_right
        else:
            accent = color_slate
        draw.rectangle([x, fy, x + tw, fy + accent_h], fill=accent)

        secs = frame_idx / float(FPS)
        main_label = f"f{frame_idx} · {secs:.1f}s"
        if frame_idx == 0:
            sub_full = "start"
            sub_compact = "start"
        elif frame_idx == last_frame:
            sub_full = "end"
            sub_compact = "end"
        elif norm_mode == FILMSTRIP_MODE_MIDDLE:
            if is_left_cut and is_right_start:
                sub_full = "slice boundary"
                sub_compact = "bound"
            elif is_left_cut:
                sub_full = f"slice start (f{frame_idx}→)"
                sub_compact = f"start f{frame_idx}"
            elif is_right_start:
                sub_full = f"slice end (≤f{max(0, frame_idx - 1)})"
                sub_compact = f"end f{frame_idx}"
            else:
                sub_full = "preview"
                sub_compact = "prev"
        elif is_left_cut:
            sub_full = f"f{max(0, frame_idx - 1)} kept | f{frame_idx} cut"
            sub_compact = f"≤f{max(0, frame_idx - 1)} | f{frame_idx}→"
        elif is_right_start:
            sub_full = f"f{max(0, frame_idx - 1)} cut | f{frame_idx} kept"
            sub_compact = f"←f{max(0, frame_idx - 1)} | f{frame_idx}→"
        else:
            sub_full = "preview"
            sub_compact = "prev"

        max_text_w = max(40, tw - 14)
        sub_label = sub_full if _text_width(draw, sub_full, font_sub) <= max_text_w else sub_compact
        sub_color = (
            (255, 196, 186) if in_excised else ((192, 240, 218) if in_kept_mid else (196, 204, 218))
        )

        tx = x + 7
        ty1 = fy + accent_h + footer_pad_y
        ty2 = ty1 + line1_h + line_gap
        draw.text((tx, ty1), main_label, fill=(246, 248, 252), font=font_main)
        draw.text((tx, ty2), sub_label, fill=sub_color, font=font_sub)

        # Compact right-aligned badge inside the footer for selected cut points.
        badge_text = ""
        badge_bg = accent
        if is_sel_left:
            badge_text = (
                "START"
                if norm_mode == FILMSTRIP_MODE_MIDDLE
                else ("L CUT" if norm_mode == FILMSTRIP_MODE_EXCISE else "CUT")
            )
        elif is_sel_right:
            badge_text = (
                "END"
                if norm_mode == FILMSTRIP_MODE_MIDDLE
                else ("R KEEP" if norm_mode == FILMSTRIP_MODE_EXCISE else "KEEP")
            )
        elif in_excised:
            badge_text = "DROP"
            badge_bg = (165, 58, 48)
        elif in_kept_mid:
            badge_text = "KEEP"
            badge_bg = (42, 148, 102)
        if badge_text:
            try:
                b_left, b_top, b_right, b_bottom = font_badge.getbbox(badge_text)
                tw_b = int(b_right - b_left)
                th_b = int(b_bottom - b_top)
            except Exception:
                b_left, b_top = 0, 0
                tw_b = int(_text_width(draw, badge_text, font_badge))
                th_b = _text_height(font_badge, badge_text)
            bw = tw_b + 12
            bh = th_b + 8
            bx = x + tw - bw - 7
            if bx > tx + _text_width(draw, main_label, font_main) + 6:
                by = ty1 + max(0, (line1_h - bh) // 2) + 2
                draw.rounded_rectangle([bx, by, bx + bw, by + bh], radius=4, fill=badge_bg)
                draw.text(
                    (bx + 6 - b_left, by + 4 - b_top),
                    badge_text,
                    fill=(10, 12, 16) if (not in_excised and not in_kept_mid) else (245, 252, 248),
                    font=font_badge,
                )

        if is_sel_left or is_sel_right:
            outline = color_left if is_sel_left else color_right
            draw.rectangle([x, y, x + tw - 1, fy + footer_h - 1], outline=outline, width=border_w)
        elif in_excised:
            draw.rectangle([x, y, x + tw - 1, fy + footer_h - 1], outline=(145, 56, 48), width=2)
        elif in_kept_mid:
            draw.rectangle([x, y, x + tw - 1, fy + footer_h - 1], outline=(42, 148, 102), width=2)
    return sheet


def recompose_cached_trim_filmstrip(
    path_or_file,
    *,
    max_tiles: int = 12,
    tile_width: int = 224,
    mode: str = FILMSTRIP_MODE_FIRST,
    selected_left: int | None = None,
    selected_right: int | None = None,
) -> tuple[object | None, list[int]]:
    """Re-render a trim filmstrip sheet strictly from cached decoded tiles (no FFmpeg/TAEH3 work)."""
    try:
        raw = extract_file_path(path_or_file)
        if not raw:
            return None, []
        ckpt = Path(raw)
        if not ckpt.is_file():
            return None, []
        summary = inspect_checkpoint(ckpt)
        norm_mode = _normalize_filmstrip_mode(mode)
        sampled = _sample_filmstrip_frames(summary.frames, max_tiles=max_tiles, mode=norm_mode)
        if not sampled:
            return None, []
        for source in ("mp4", "taeh3"):
            cached = _get_cached_filmstrip_tiles(_filmstrip_cache_key(ckpt, source))
            if cached and all(idx in cached for idx in sampled):
                tiles = [cached[idx] for idx in sampled]
                sheet = _compose_filmstrip_sheet(
                    tiles,
                    sampled,
                    tile_width=tile_width,
                    mode=norm_mode,
                    total_frames=summary.frames,
                    selected_left=selected_left,
                    selected_right=selected_right,
                )
                if sheet is not None:
                    return sheet, sampled
        return None, []
    except Exception:
        return None, []


def extract_trim_filmstrip(
    path_or_file,
    *,
    allowed_roots=(),
    ffmpeg: str = "",
    taesd_folder: str = "",
    max_tiles: int = 12,
    tile_width: int = 224,
    mode: str = FILMSTRIP_MODE_FIRST,
    selected_left: int | None = None,
    selected_right: int | None = None,
) -> tuple[object | None, list[int]]:
    """Build a labeled contact-sheet PIL image sampling mode-aware grid cut points (plus frame 0 and last frame).

    `mode` selects which cut-point grid is sampled:
    - `'first'` (default): `17k + 5` left-cut points
    - `'second'`: `17·m` front-trim/right-resume points
    - `'excise'`: both `17k + 5` and `17·m` points

    Prefers the companion MP4 via FFmpeg when available; falls back to single-pass token-streaming TAEH3 decode.
    Returns `(image_or_none, sampled_frame_indices)` and degrades gracefully on missing decoder/video.
    """
    try:
        raw = extract_file_path(path_or_file)
        if not raw:
            return None, []
        ckpt = Path(raw)
        if not ckpt.is_file():
            return None, []
        summary = inspect_checkpoint(ckpt)
        norm_mode = _normalize_filmstrip_mode(mode)
        sampled = _sample_filmstrip_frames(summary.frames, max_tiles=max_tiles, mode=norm_mode)
        if not sampled:
            return None, []

        tiles = None
        video_path, _note = resolve_previous_video(summary, allowed_roots=allowed_roots)
        if video_path is None:
            video_path = sibling_video_for(ckpt)
        if video_path is not None and video_path.is_file():
            prefix = _video_prefix_frames(summary)
            mp4_key = _filmstrip_cache_key(ckpt, "mp4")
            mp4_cache = _get_cached_filmstrip_tiles(mp4_key)
            tiles = _filmstrip_tiles_from_video(
                video_path, sampled, prefix=prefix, ffmpeg=ffmpeg, cached_tiles=mp4_cache
            )
            if tiles is not None:
                _store_cached_filmstrip_tiles(mp4_key, dict(zip(sampled, tiles, strict=True)))

        if tiles is None and taesd_folder:
            tae_key = _filmstrip_cache_key(ckpt, "taeh3")
            tae_cache = _get_cached_filmstrip_tiles(tae_key)
            tiles = _filmstrip_tiles_from_taeh3(ckpt, sampled, taesd_folder, cached_tiles=tae_cache)
            if tiles is not None:
                _store_cached_filmstrip_tiles(tae_key, dict(zip(sampled, tiles, strict=True)))

        if not tiles:
            return None, []
        sheet = _compose_filmstrip_sheet(
            tiles,
            sampled,
            tile_width=tile_width,
            mode=norm_mode,
            total_frames=summary.frames,
            selected_left=selected_left,
            selected_right=selected_right,
        )
        if sheet is None:
            return None, []
        return sheet, sampled
    except Exception:
        return None, []


TRIM_PREVIEW_CONTEXT_SECONDS = 3
TRIM_PREVIEW_CONTEXT_FRAMES = TRIM_PREVIEW_CONTEXT_SECONDS * FPS
TRIM_PREVIEW_CLIP_SELECTION = "selection"
TRIM_PREVIEW_CLIP_PREV = "prev"
TRIM_PREVIEW_CLIP_NEXT = "next"
TRIM_PREVIEW_CLIP_AROUND = "around"

_TRIM_VIDEO_PREVIEW_CACHE: OrderedDict[tuple, tuple[Path, str]] = OrderedDict()
_TRIM_VIDEO_PREVIEW_CACHE_MAX = 12


def _cleanup_trim_video_previews() -> None:
    while _TRIM_VIDEO_PREVIEW_CACHE:
        _key, (path, _kind) = _TRIM_VIDEO_PREVIEW_CACHE.popitem(last=False)
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            pass


atexit.register(_cleanup_trim_video_previews)


def _normalize_trim_preview_mode(mode: str | None) -> str:
    raw = str(mode or "").strip()
    low = raw.lower()
    if low == FILMSTRIP_MODE_EXCISE or "excise" in low or "bridge splice" in low:
        return FILMSTRIP_MODE_EXCISE
    if low == FILMSTRIP_MODE_MIDDLE or "middle" in low or "extract slice" in low:
        return FILMSTRIP_MODE_MIDDLE
    if low == FILMSTRIP_MODE_SECOND or "second half" in low or "front-trim" in low:
        return FILMSTRIP_MODE_SECOND
    return FILMSTRIP_MODE_FIRST


def compute_trim_preview_range(
    total_frames: int,
    mode: str,
    keep: int,
    end_start: int,
    clip_kind: str,
    *,
    context_frames: int = TRIM_PREVIEW_CONTEXT_FRAMES,
) -> tuple[int, int, str]:
    """Compute `(start_frame, end_frame, label)` for Trim / Salvage / Splice playback preview."""
    total = max(1, int(total_frames))
    pad = max(1, int(context_frames))
    pad_label = f"{pad / float(FPS):g}s"
    k = max(0, min(int(keep), total))
    e = max(0, min(int(end_start), total))
    norm_mode = _normalize_trim_preview_mode(mode)
    kind = str(clip_kind or "").strip().lower()

    if norm_mode == FILMSTRIP_MODE_FIRST:
        if kind == TRIM_PREVIEW_CLIP_SELECTION:
            start, end, label = 0, k, f"Selection [0–{k}f]"
        elif kind == TRIM_PREVIEW_CLIP_PREV:
            start, end, label = max(0, k - pad), k, f"Prev {pad_label} before cut"
        elif kind == TRIM_PREVIEW_CLIP_NEXT:
            start, end, label = k, min(total, k + pad), f"Next {pad_label} after cut"
        elif kind == TRIM_PREVIEW_CLIP_AROUND:
            start, end, label = max(0, k - pad), min(total, k + pad), f"Across cut (±{pad_label})"
        else:
            raise H3Error(f"Unknown trim preview clip kind: {clip_kind!r}.")
    elif norm_mode == FILMSTRIP_MODE_SECOND:
        if kind == TRIM_PREVIEW_CLIP_SELECTION:
            start, end, label = e, total, f"Selection [{e}–{total}f]"
        elif kind == TRIM_PREVIEW_CLIP_PREV:
            start, end, label = max(0, e - pad), e, f"Prev {pad_label} before resume"
        elif kind == TRIM_PREVIEW_CLIP_NEXT:
            start, end, label = e, min(total, e + pad), f"Next {pad_label} after resume"
        elif kind == TRIM_PREVIEW_CLIP_AROUND:
            start, end, label = max(0, e - pad), min(total, e + pad), f"Across resume (±{pad_label})"
        else:
            raise H3Error(f"Unknown trim preview clip kind: {clip_kind!r}.")
    elif norm_mode == FILMSTRIP_MODE_MIDDLE:
        if kind in (TRIM_PREVIEW_CLIP_SELECTION, TRIM_PREVIEW_CLIP_AROUND) and e <= k:
            raise H3Error("Slice end must be greater than slice start.")
        if kind == TRIM_PREVIEW_CLIP_SELECTION:
            start, end, label = k, e, f"Middle slice [{k}–{e}f]"
        elif kind == TRIM_PREVIEW_CLIP_PREV:
            start, end, label = max(0, k - pad), k, f"Prev {pad_label} before slice start"
        elif kind == TRIM_PREVIEW_CLIP_NEXT:
            start, end, label = e, min(total, e + pad), f"Next {pad_label} after slice end"
        elif kind == TRIM_PREVIEW_CLIP_AROUND:
            start, end, label = max(0, k - pad), min(total, e + pad), f"Slice ±{pad_label} context"
        else:
            raise H3Error(f"Unknown trim preview clip kind: {clip_kind!r}.")
    else:
        if kind in (TRIM_PREVIEW_CLIP_SELECTION, TRIM_PREVIEW_CLIP_AROUND) and e <= k:
            raise H3Error("Resume frame must be greater than cut start.")
        if kind == TRIM_PREVIEW_CLIP_SELECTION:
            start, end, label = k, e, f"Excised middle [{k}–{e}f]"
        elif kind == TRIM_PREVIEW_CLIP_PREV:
            start, end, label = max(0, k - pad), k, f"Prev {pad_label} before left cut"
        elif kind == TRIM_PREVIEW_CLIP_NEXT:
            start, end, label = e, min(total, e + pad), f"Next {pad_label} after right resume"
        elif kind == TRIM_PREVIEW_CLIP_AROUND:
            start, end, label = max(0, k - pad), min(total, e + pad), f"Selection ±{pad_label} context"
        else:
            raise H3Error(f"Unknown trim preview clip kind: {clip_kind!r}.")

    if end <= start:
        raise H3Error("No frames available in that preview range.")
    return start, end, label


def render_trim_preview_video(
    path_or_file,
    start_frame: int,
    end_frame: int,
    *,
    allowed_roots=(),
    ffmpeg: str = "",
    taesd_folder: str = "",
    max_width: int = 640,
    cache_dir: str | Path | None = None,
) -> tuple[str, str]:
    """Render (with bounded LRU temp caching) a playable MP4 preview for `[start_frame, end_frame)`.

    Returns `(preview_mp4_path, source_kind)` where `source_kind` is `'mp4'` or `'taeh3'`.
    """
    raw = extract_file_path(path_or_file)
    if not raw:
        raise H3Error("Select a `.h3cont` or `.h3full` latent first.")
    ckpt = Path(raw)
    try:
        mtime_ns = ckpt.stat().st_mtime_ns
    except OSError as exc:
        raise H3Error(f"Latent file not found: {ckpt.name}") from exc
    summary = inspect_checkpoint(ckpt)
    s = max(0, min(int(start_frame), summary.frames))
    e = max(0, min(int(end_frame), summary.frames))
    if e <= s:
        raise H3Error("No frames available in that preview range.")

    video_path, _note = resolve_previous_video(summary, allowed_roots=allowed_roots)
    if video_path is None:
        video_path = sibling_video_for(ckpt)
    mp4_valid = video_path is not None and video_path.is_file()
    mp4_mtime_ns = video_path.stat().st_mtime_ns if mp4_valid else 0

    target_dir = (Path(cache_dir) if cache_dir is not None else Path(tempfile.gettempdir()) / "h3_trim_previews").resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    cache_key = (str(ckpt), mtime_ns, mp4_mtime_ns, s, e, int(max_width), str(target_dir))
    cached = _TRIM_VIDEO_PREVIEW_CACHE.get(cache_key)
    if cached is not None:
        cached_path, cached_kind = cached
        if Path(cached_path).is_file():
            _TRIM_VIDEO_PREVIEW_CACHE.move_to_end(cache_key)
            return str(cached_path), cached_kind
        _TRIM_VIDEO_PREVIEW_CACHE.pop(cache_key, None)

    digest = hashlib.sha1(repr(cache_key).encode("utf-8")).hexdigest()[:16]
    out_path = target_dir / f"trim_prev_{digest}.mp4"
    from . import media

    if mp4_valid:
        prefix = (
            summary.total_frames - summary.frames
            if (not summary.is_full and summary.total_frames > summary.frames and summary.direction != DIRECTION_BACKWARD)
            else 0
        )
        media.extract_preview_clip(
            video_path, out_path, prefix + s, prefix + e, ffmpeg=ffmpeg, max_width=max_width
        )
        kind = "mp4"
    elif taesd_folder:
        tiles = _filmstrip_tiles_from_taeh3(ckpt, list(range(s, e)), taesd_folder)
        if not tiles:
            raise H3Error("Video preview unavailable (needs companion MP4 + ffmpeg or TAEH3).")
        media.export_preview_frames(tiles, out_path, fps=FPS, ffmpeg=ffmpeg, max_width=max_width)
        kind = "taeh3"
    else:
        raise H3Error("Video preview unavailable (needs companion MP4 + ffmpeg or TAEH3).")

    _TRIM_VIDEO_PREVIEW_CACHE[cache_key] = (out_path, kind)
    _TRIM_VIDEO_PREVIEW_CACHE.move_to_end(cache_key)
    while len(_TRIM_VIDEO_PREVIEW_CACHE) > _TRIM_VIDEO_PREVIEW_CACHE_MAX:
        _old_key, (old_path, _old_kind) = _TRIM_VIDEO_PREVIEW_CACHE.popitem(last=False)
        try:
            Path(old_path).unlink(missing_ok=True)
        except OSError:
            pass
    return str(out_path), kind
