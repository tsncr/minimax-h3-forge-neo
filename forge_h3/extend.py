"""Clean-latent overlapping continuation for MiniMax H3 video generation.

H3's video VAE maps pixel frames F = 17k + 5 to latent frames L = 5k + 2 with temporal patch spans
FRAME_PER_TOKEN = (1, 4, 4, 4, 4). Any overlap length of 5m + 2 latent frames (17m + 5 pixel frames:
5, 22, 39, 56, ...) stays phase-aligned both for forward continuation (tail sliced from end, pinned at
frame 0) and backward continuation (head sliced from start, pinned at target_frames - overlap_frames).

All helpers here are plain Python / NumPy / PyTorch (no Forge imports), so CPU tests cover them directly.
"""

import html
import os
import re
import secrets
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .contracts import FPS, SAMPLE_RATE, H3Error, integer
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
DEFAULT_OVERLAP_FRAMES = 22
DEFAULT_CROSSFADE_FRAMES = 6
MAX_WINDOWS = 12
OVERLAP_CHOICES = (5, 22, 39, 56)
DIRECTION_FORWARD = "Forward"
DIRECTION_BACKWARD = "Backward"
DIRECTION_BRIDGE = "Bridge"
DIRECTION_CHOICES = (DIRECTION_FORWARD, DIRECTION_BACKWARD, DIRECTION_BRIDGE)
ANCHOR_NONE = "None"
ANCHOR_FRAME = "Frame"
ANCHOR_LATENT = "Latent"
ANCHOR_CHOICES = (ANCHOR_NONE, ANCHOR_FRAME, ANCHOR_LATENT)
PROMPT_SEPARATOR = re.compile(r"^\s*---+\s*$", re.MULTILINE)
VIDEO_CHANNELS = 24
AUDIO_CHANNELS = 32
AUDIO_STEREO = 2
INFOTEXT = "H3 Continuation"
LATENT_INFOTEXT = "H3 Continuation latent"
LATENT_END_INFOTEXT = "H3 Continuation end latent"


def parse_anchor_mode(value) -> str:
    """Normalize an anchor selector to 'None', 'Frame', or 'Latent'."""
    if value is None or value == "":
        return ANCHOR_NONE
    raw = str(value).strip().lower()
    if raw == "none":
        return ANCHOR_NONE
    if raw == "frame":
        return ANCHOR_FRAME
    if raw == "latent":
        return ANCHOR_LATENT
    raise H3Error(f"H3 anchor mode must be None, Frame, or Latent; got {value!r}.")


def parse_direction(value) -> str:
    """Normalize a continuation direction label to 'Forward', 'Backward', or 'Bridge'."""
    if value is None or value == "":
        return DIRECTION_FORWARD
    raw = str(value).strip().lower()
    if raw == "forward":
        return DIRECTION_FORWARD
    if raw == "backward":
        return DIRECTION_BACKWARD
    if raw == "bridge":
        return DIRECTION_BRIDGE
    raise H3Error(f"H3 Continuation direction must be Forward, Backward, or Bridge; got {value!r}.")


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


def check_phase_alignment(source_latent_t: int, tail_latent_t: int) -> None:
    """Verify slicing tail_latent_t from the end of source_latent_t keeps FRAME_PER_TOKEN phase aligned at 0."""
    if tail_latent_t < 2 or (tail_latent_t - 2) % 5 != 0:
        raise H3Error(f"Continuation tail latent must have 5m + 2 frames for temporal phase alignment; got {tail_latent_t}.")
    if source_latent_t < tail_latent_t:
        raise H3Error(f"Source clip has {source_latent_t} latent frames, fewer than the {tail_latent_t}-frame overlap.")
    start = source_latent_t - tail_latent_t
    period = len(FRAME_PER_TOKEN)
    for offset in range(tail_latent_t):
        if FRAME_PER_TOKEN[(start + offset) % period] != FRAME_PER_TOKEN[offset % period]:
            raise H3Error(
                f"Temporal phase mismatch when slicing {tail_latent_t} latent frames from a {source_latent_t}-frame clip."
            )


def check_head_phase_alignment(source_latent_t: int, head_latent_t: int, target_latent_t: int) -> None:
    """Verify pinning head_latent_t at the end of target_latent_t keeps FRAME_PER_TOKEN phase aligned."""
    if head_latent_t < 2 or (head_latent_t - 2) % 5 != 0:
        raise H3Error(f"Continuation head latent must have 5m + 2 frames for temporal phase alignment; got {head_latent_t}.")
    if source_latent_t < head_latent_t:
        raise H3Error(f"Source clip has {source_latent_t} latent frames, fewer than the {head_latent_t}-frame overlap.")
    if target_latent_t <= head_latent_t:
        raise H3Error(
            f"Target clip has {target_latent_t} latent frames; must be longer than the {head_latent_t}-frame overlap."
        )
    start = target_latent_t - head_latent_t
    period = len(FRAME_PER_TOKEN)
    for offset in range(head_latent_t):
        if FRAME_PER_TOKEN[(start + offset) % period] != FRAME_PER_TOKEN[offset % period]:
            raise H3Error(
                f"Temporal phase mismatch when anchoring {head_latent_t} head latent frames at offset {start} "
                f"of a {target_latent_t}-frame clip."
            )


def _ensure_finite(tensor: torch.Tensor, label: str) -> None:
    if tensor.numel() and not (bool(torch.isfinite(tensor.amax())) and bool(torch.isfinite(tensor.amin()))):
        raise H3Error(f"{label} contains NaN or Inf values.")


def validate_video_latent(video_latent: torch.Tensor, label: str = "Video latent") -> torch.Tensor:
    if video_latent.ndim != 5 or video_latent.shape[0] != 1 or video_latent.shape[1] != VIDEO_CHANNELS:
        raise H3Error(f"{label} must have shape [1, {VIDEO_CHANNELS}, T, H, W]; got {tuple(video_latent.shape)}.")
    if video_latent.shape[2] < 2 or (video_latent.shape[2] - 2) % 5 != 0:
        raise H3Error(f"{label} temporal length must follow 5k + 2; got {video_latent.shape[2]}.")
    _ensure_finite(video_latent, label)
    return video_latent


def validate_audio_latent(audio_latent: torch.Tensor | None, label: str = "Audio latent") -> torch.Tensor | None:
    if audio_latent is None:
        return None
    if (audio_latent.ndim != 4 or audio_latent.shape[0] != 1
            or audio_latent.shape[1] != AUDIO_CHANNELS or audio_latent.shape[2] != AUDIO_STEREO):
        raise H3Error(
            f"{label} must have shape [1, {AUDIO_CHANNELS}, {AUDIO_STEREO}, T]; got {tuple(audio_latent.shape)}."
        )
    if audio_latent.shape[-1] < 1:
        raise H3Error(f"{label} is empty.")
    _ensure_finite(audio_latent, label)
    return audio_latent


def slice_tail(video_latent: torch.Tensor, audio_latent: torch.Tensor | None, overlap_frames: int) -> dict:
    """Slice a phase-aligned clean-latent tail (video + optional audio) to pin at frame 0 of the next window."""
    validate_video_latent(video_latent, "Source video latent")
    audio_latent = validate_audio_latent(audio_latent, "Source audio latent")
    vt = overlap_latent_t(overlap_frames)
    check_phase_alignment(video_latent.shape[2], vt)
    tail_video = video_latent[:, :, -vt:, :, :].detach().cpu().float().contiguous()
    result = {"resolved_frame_index": 0, "latent": tail_video, "overlap_frames": int(overlap_frames)}
    if audio_latent is not None:
        at = overlap_audio_t(overlap_frames)
        if audio_latent.shape[-1] < at:
            raise H3Error(
                f"Source audio latent has {audio_latent.shape[-1]} steps, fewer than the {at} steps needed "
                f"for a {overlap_frames}-frame overlap."
            )
        result["audio_latent"] = audio_latent[:, :, :, -at:].detach().cpu().float().contiguous()
    return result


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
    anchor_frame = target_f - int(overlap_frames)
    head_video = video_latent[:, :, :vt, :, :].detach().cpu().float().contiguous()
    result = {"resolved_frame_index": anchor_frame, "latent": head_video, "overlap_frames": int(overlap_frames)}
    if audio_latent is not None:
        at = overlap_audio_t(overlap_frames)
        if audio_latent.shape[-1] < at:
            raise H3Error(
                f"Source audio latent has {audio_latent.shape[-1]} steps, fewer than the {at} steps needed "
                f"for a {overlap_frames}-frame overlap."
            )
        result["audio_latent"] = audio_latent[:, :, :, :at].detach().cpu().float().contiguous()
    return result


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
    updated = ContinuationSettings(
        save_latent=True,
        continue_from=settings.continue_from,
        windows=eff_windows,
        overlap_frames=settings.overlap_frames,
        crossfade_frames=settings.crossfade_frames,
        stitch_previous=settings.stitch_previous,
        window_prompts="\n\n---\n\n".join(blocks[1:]),
        direction=settings.direction,
        continue_to=settings.continue_to,
    )
    return updated, blocks[0], True


def continuation_path_for(video_path: str | Path) -> Path:
    """Sidecar path for the saved clean-latent checkpoint next to an exported MP4."""
    target = Path(video_path)
    return target.with_name(target.stem + SUFFIX)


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


def resolve_previous_video(state: ContinuationState, allowed_roots=(),
                           label: str = "previous video") -> tuple[Path | None, str]:
    """Validate previous_video metadata from a checkpoint before passing it to FFmpeg.

    Restricts the target to an existing `.mp4` file inside the checkpoint's parent directory or one of
    `allowed_roots`, preventing arbitrary path reads or UNC credential leaks from untrusted files.
    """
    raw = (state.previous_video or "").strip()
    if not raw:
        return None, ""
    cap_label = label[:1].upper() + label[1:]
    if raw.replace("/", "\\").startswith("\\\\"):
        return None, f"Skipped stitching {label} (network path blocked)."
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = state.path.parent / candidate
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return None, f"{cap_label} not found for stitching: {candidate.name}"
    if not resolved.is_file() or resolved.suffix.lower() != ".mp4":
        return None, f"Skipped stitching {label} (not an .mp4 file): {resolved.name}"
    roots = [state.path.parent.resolve()]
    for root in allowed_roots:
        if root:
            try:
                roots.append(Path(root).resolve())
            except OSError:
                continue
    if not any(resolved.is_relative_to(root) for root in roots):
        return None, f"Skipped stitching {label} outside checkpoint/output directory: {resolved.name}"
    return resolved, ""


def save_checkpoint(path: str | Path, video_latent: torch.Tensor, audio_latent: torch.Tensor | None = None, *,
                    frames: int, width: int, height: int, seed: int = 0, previous_video: str = "",
                    window_index: int = 0, total_frames: int = 0) -> str:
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
    }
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


def inspect_checkpoint(path: str | Path) -> CheckpointSummary:
    """Validate and summarize a continuation checkpoint strictly from its safetensors header."""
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
            if has_audio:
                audio_shape = tuple(reader.get_slice("audio_latent").get_shape())
            else:
                audio_shape = None
    except H3Error:
        raise
    except Exception as exc:
        raise H3Error(f"Could not read continuation latent file {source.name}: {exc}") from None

    if len(video_shape) != 5 or video_shape[0] != 1 or video_shape[1] != VIDEO_CHANNELS:
        raise H3Error(f"{source.name} video_latent must have shape [1, {VIDEO_CHANNELS}, T, H, W]; got {video_shape}.")
    if video_shape[2] < 2 or (video_shape[2] - 2) % 5 != 0:
        raise H3Error(f"{source.name} video_latent temporal length must follow 5k + 2; got {video_shape[2]}.")
    if video_shape[3] <= 0 or video_shape[4] <= 0:
        raise H3Error(f"{source.name} video_latent spatial size must be positive; got {video_shape}.")
    if meta.get("has_audio") == "1" and not has_audio:
        raise H3Error(f"{source.name} declares audio, but 'audio_latent' is missing.")
    if meta.get("has_audio") == "0" and has_audio:
        raise H3Error(f"{source.name} declares no audio, but 'audio_latent' is present.")
    if audio_shape is not None and (
        len(audio_shape) != 4 or audio_shape[0] != 1
        or audio_shape[1] != AUDIO_CHANNELS or audio_shape[2] != AUDIO_STEREO or audio_shape[3] <= 0
    ):
        raise H3Error(
            f"{source.name} audio_latent must have shape [1, {AUDIO_CHANNELS}, {AUDIO_STEREO}, T]; got {audio_shape}."
        )
    expected_frames = pixel_frames(video_shape[2])
    frames = _parse_meta_int(meta, "frames", expected_frames, source.name)
    if frames != expected_frames:
        raise H3Error(f"{source.name} reports {frames} frames, but its latent holds {expected_frames}.")
    width = _parse_meta_int(meta, "width", video_shape[4] * SPATIAL, source.name)
    height = _parse_meta_int(meta, "height", video_shape[3] * SPATIAL, source.name)
    if width % SPATIAL or height % SPATIAL or (height // SPATIAL, width // SPATIAL) != video_shape[3:]:
        raise H3Error(f"{source.name} reports {width}x{height}, inconsistent with latent shape {video_shape}.")
    total_frames = _parse_meta_int(meta, "total_frames", frames, source.name)
    return CheckpointSummary(
        path=source,
        frames=frames,
        width=width,
        height=height,
        has_audio=has_audio,
        seed=_parse_meta_int(meta, "seed", 0, source.name),
        previous_video=str(meta.get("previous_video") or ""),
        window_index=_parse_meta_int(meta, "window_index", 0, source.name),
        total_frames=max(frames, total_frames),
    )


def load_checkpoint(path: str | Path) -> ContinuationState:
    """Load and validate a clean-latent continuation safetensors checkpoint."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    try:
        source = Path(path).expanduser().resolve()
    except (OSError, ValueError) as exc:
        raise H3Error(f"Could not resolve continuation latent path: {exc}") from None
    if not source.is_file():
        raise H3Error(f"Continuation latent file does not exist: {source.name}")
    try:
        with safe_open(str(source), framework="pt", device="cpu") as reader:
            meta = reader.metadata() or {}
    except Exception as exc:
        raise H3Error(f"Could not read continuation latent file {source.name}: {exc}") from None
    if meta.get("format") != FORMAT_TAG:
        raise H3Error(f"{source.name} is not an H3 continuation latent file (missing {FORMAT_TAG} header).")
    fps = _parse_meta_int(meta, "fps", FPS, source.name)
    if fps != FPS:
        raise H3Error(f"{source.name} uses {fps} FPS, expected {FPS} FPS.")
    try:
        tensors = load_file(str(source), device="cpu")
    except Exception as exc:
        raise H3Error(f"Could not load continuation tensors from {source.name}: {exc}") from None
    if "video_latent" not in tensors:
        raise H3Error(f"{source.name} is missing 'video_latent'.")
    video = validate_video_latent(tensors["video_latent"].float(), f"{source.name} video_latent")
    audio = validate_audio_latent(tensors.get("audio_latent"), f"{source.name} audio_latent")
    if audio is not None:
        audio = audio.float()
    if meta.get("has_audio") == "1" and audio is None:
        raise H3Error(f"{source.name} declares audio, but 'audio_latent' is missing.")
    if meta.get("has_audio") == "0" and audio is not None:
        raise H3Error(f"{source.name} declares no audio, but 'audio_latent' is present.")
    expected_frames = pixel_frames(video.shape[2])
    frames = _parse_meta_int(meta, "frames", expected_frames, source.name)
    if frames != expected_frames:
        raise H3Error(f"{source.name} reports {frames} frames, but its latent holds {expected_frames}.")
    width = _parse_meta_int(meta, "width", video.shape[4] * SPATIAL, source.name)
    height = _parse_meta_int(meta, "height", video.shape[3] * SPATIAL, source.name)
    if width % SPATIAL or height % SPATIAL or (height // SPATIAL, width // SPATIAL) != tuple(video.shape[3:]):
        raise H3Error(f"{source.name} reports {width}x{height}, inconsistent with latent shape {tuple(video.shape)}.")
    total_frames = _parse_meta_int(meta, "total_frames", frames, source.name)
    return ContinuationState(
        path=source,
        video_latent=video,
        audio_latent=audio,
        frames=frames,
        width=width,
        height=height,
        seed=_parse_meta_int(meta, "seed", 0, source.name),
        previous_video=str(meta.get("previous_video") or ""),
        window_index=_parse_meta_int(meta, "window_index", 0, source.name),
        total_frames=max(frames, total_frames),
    )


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
    blend = max(0, min(int(crossfade_frames), overlap_frames, len(accumulated)))
    tail_new = next_frames[overlap_frames:]
    if blend == 0:
        return np.concatenate([accumulated, tail_new], axis=0)
    prev_region = accumulated[-blend:].astype(np.float32)
    next_region = next_frames[overlap_frames - blend:overlap_frames].astype(np.float32)
    # Interior linear ramp endpoints stay strictly inside (0, 1) so every blended frame contributes.
    alpha = (np.arange(1, blend + 1, dtype=np.float32) / float(blend + 1))[:, None, None, None]
    mixed = np.clip(np.rint(prev_region * (1.0 - alpha) + next_region * alpha), 0, 255).astype(np.uint8)
    head = accumulated[:-blend]
    return np.concatenate([head, mixed, tail_new], axis=0)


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
    theta = (np.arange(1, blend + 1, dtype=np.float32) / float(blend + 1)) * (np.pi * 0.5)
    fade_out = np.cos(theta)[None, :]
    fade_in = np.sin(theta)[None, :]
    mixed = np.clip(
        acc[:, -blend:] * fade_out + nxt[:, overlap_samples - blend:overlap_samples] * fade_in,
        -1.0,
        1.0,
    )
    return np.concatenate([acc[:, :-blend], mixed, tail_new], axis=1)


def append_window(accumulated_frames: np.ndarray | None, accumulated_audio: np.ndarray | None,
                  window_frames: np.ndarray, window_audio: np.ndarray | None, *,
                  overlap_frames: int, crossfade_frames: int = 0) -> tuple[np.ndarray, np.ndarray | None]:
    """Append the first or a subsequent decoded continuation window."""
    if accumulated_frames is None:
        return window_frames, window_audio
    frames = blend_video_append(accumulated_frames, window_frames, overlap_frames, crossfade_frames)
    overlap_samples = overlap_audio_samples(overlap_frames)
    blend_samples = round(max(0, min(crossfade_frames, overlap_frames)) / FPS * SAMPLE_RATE)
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
    head_new = prev_frames[:ov_start]
    blend = max(0, min(int(crossfade_frames), overlap_frames, len(accumulated)))
    if blend == 0:
        return np.concatenate([head_new, accumulated], axis=0)
    prev_region = prev_frames[ov_start:ov_start + blend].astype(np.float32)
    next_region = accumulated[:blend].astype(np.float32)
    alpha = (np.arange(1, blend + 1, dtype=np.float32) / float(blend + 1))[:, None, None, None]
    mixed = np.clip(np.rint(prev_region * (1.0 - alpha) + next_region * alpha), 0, 255).astype(np.uint8)
    tail = accumulated[blend:]
    return np.concatenate([head_new, mixed, tail], axis=0)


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
    theta = (np.arange(1, blend + 1, dtype=np.float32) / float(blend + 1)) * (np.pi * 0.5)
    fade_out = np.cos(theta)[None, :]
    fade_in = np.sin(theta)[None, :]
    mixed = np.clip(
        prev[:, ov_start:ov_start + blend] * fade_out + acc[:, :blend] * fade_in,
        -1.0,
        1.0,
    )
    return np.concatenate([head_new, mixed, acc[:, blend:]], axis=1)


def prepend_window(accumulated_frames: np.ndarray | None, accumulated_audio: np.ndarray | None,
                   prev_frames: np.ndarray, prev_audio: np.ndarray | None, *,
                   overlap_frames: int, crossfade_frames: int = 0) -> tuple[np.ndarray, np.ndarray | None]:
    """Prepend an earlier decoded continuation window before accumulated frames/audio."""
    if accumulated_frames is None:
        return prev_frames, prev_audio
    frames = blend_video_prepend(prev_frames, accumulated_frames, overlap_frames, crossfade_frames)
    overlap_samples = overlap_audio_samples(overlap_frames)
    blend_samples = round(max(0, min(crossfade_frames, overlap_frames)) / FPS * SAMPLE_RATE)
    audio = blend_audio_prepend(prev_audio, accumulated_audio, overlap_samples, blend_samples)
    return frames, audio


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

    @property
    def is_backward(self) -> bool:
        return self.direction == DIRECTION_BACKWARD

    @property
    def is_bridge(self) -> bool:
        return self.direction == DIRECTION_BRIDGE

    @property
    def active(self) -> bool:
        return bool(self.save_latent or self.continue_from or self.continue_to or self.windows > 1)

    def label(self) -> str:
        parts = []
        if self.windows > 1:
            parts.append(f"{self.windows} windows")
        if self.is_bridge and self.continue_from and self.continue_to:
            parts.append("bridged")
        elif self.continue_from:
            parts.append("resumed backward" if self.is_backward else "resumed")
        if self.windows > 1 or self.continue_from or self.continue_to:
            parts.append(f"overlap {self.overlap_frames}f")
            if self.crossfade_frames:
                parts.append(f"fade {self.crossfade_frames}f")
        elif self.save_latent:
            parts.append("save latent")
        return ", ".join(parts) if parts else "off"


def parse_settings(values) -> ContinuationSettings:
    """Build ContinuationSettings from the panel slice (defaults cleanly when API omits them)."""
    (save_latent, continue_from, windows, overlap, crossfade, stitch_previous,
     window_prompts, direction, continue_to) = (list(values) + [None] * 9)[:9]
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
    )


def resolve_anchor_settings(start_mode, end_mode, save_latent, start_latent, end_latent,
                            windows, overlap, crossfade, stitch_previous, window_prompts="") -> ContinuationSettings:
    """Derive ContinuationSettings automatically from Start/End anchor selectors (None | Frame | Latent)."""
    s_mode = parse_anchor_mode(start_mode)
    e_mode = parse_anchor_mode(end_mode)
    if s_mode == ANCHOR_LATENT and e_mode == ANCHOR_LATENT:
        direction = DIRECTION_BRIDGE
        continue_from = start_latent
        continue_to = end_latent
    elif s_mode == ANCHOR_LATENT:
        direction = DIRECTION_FORWARD
        continue_from = start_latent
        continue_to = ""
    elif e_mode == ANCHOR_LATENT:
        direction = DIRECTION_BACKWARD
        continue_from = end_latent
        continue_to = ""
    else:
        direction = DIRECTION_FORWARD
        continue_from = ""
        continue_to = ""
    return parse_settings([
        save_latent, continue_from, windows, overlap, crossfade, stitch_previous,
        window_prompts, direction, continue_to,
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
    if s_mode == ANCHOR_LATENT and e_mode == ANCHOR_LATENT:
        direction = DIRECTION_BRIDGE
    elif e_mode == ANCHOR_LATENT:
        direction = DIRECTION_BACKWARD
    else:
        direction = DIRECTION_FORWARD

    try:
        f_int = int(frames or 1)
        w_int = int(width or 0)
        h_int = int(height or 0)
        settings = resolve_anchor_settings(
            s_mode, e_mode, save_latent, s_path, e_path, windows, overlap, crossfade, stitch_previous
        )
        plan_text = format_plan(f_int, settings)
    except (H3Error, TypeError, ValueError) as exc:
        msg = f"⚠️ {html.escape(str(exc))}"
        return direction, msg, f"**Plan:** {html.escape(str(exc))}"

    warnings: list[str] = []
    start_sum: CheckpointSummary | None = None
    end_sum: CheckpointSummary | None = None
    if s_path:
        try:
            start_sum = inspect_checkpoint(s_path)
        except H3Error as exc:
            warnings.append(f"Invalid Start latent: {html.escape(str(exc))}")
    if e_path:
        try:
            end_sum = inspect_checkpoint(e_path)
        except H3Error as exc:
            warnings.append(f"Invalid End latent: {html.escape(str(exc))}")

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

    if w_int > 0 and h_int > 0:
        for slot_label, summary in (("Start", start_sum), ("End", end_sum)):
            if summary is not None and (summary.width, summary.height) != (w_int, h_int):
                warnings.append(
                    f"Size mismatch: {slot_label} latent is {summary.width}x{summary.height}, "
                    f"current size is {w_int}x{h_int}."
                )

    for slot_label, summary in (("Start", start_sum), ("End", end_sum)):
        if summary is None:
            continue
        if summary.has_audio and not include_audio:
            warnings.append(f"{slot_label} latent has audio, but Include generated audio is off.")
        elif not summary.has_audio and include_audio:
            warnings.append(f"{slot_label} latent is silent, while Include generated audio is on.")

    if direction == DIRECTION_BRIDGE and (s_path or e_path) and f_int <= 2 * settings.overlap_frames:
        warnings.append(
            f"Frames ({f_int}) must be greater than twice the overlap ({2 * settings.overlap_frames}) in Bridge mode."
        )
    elif (has_latent or settings.windows > 1) and f_int <= settings.overlap_frames:
        warnings.append(
            f"Frames ({f_int}) must be greater than overlap ({settings.overlap_frames})."
        )

    if settings.windows > 1 and has_soundtrack:
        warnings.append("Multiple windows generate fresh audio per window; set Soundtrack to Generated.")
    if has_guide and has_latent:
        warnings.append("Clear Guide video/audio — cannot combine Guide with a continuation latent.")

    plan_md = f"**Plan:** {plan_text}" if plan_text else ""
    if warnings:
        status_md = "  \n".join(f"⚠️ {w}" for w in warnings)
        return direction, status_md, plan_md

    hints: list[str] = []
    if s_mode == ANCHOR_LATENT and not s_path:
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

    start_desc = {
        ANCHOR_NONE: "Text",
        ANCHOR_FRAME: "img2img frame" if is_img2img else "Start frame",
        ANCHOR_LATENT: f"Start latent `{html.escape(start_sum.path.name)}`" if start_sum else "Start latent",
    }[s_mode]
    end_desc = {
        ANCHOR_NONE: "Free end",
        ANCHOR_FRAME: "Last frame",
        ANCHOR_LATENT: f"End latent `{html.escape(end_sum.path.name)}`" if end_sum else "End latent",
    }[e_mode]
    details = []
    if plan_text:
        details.append(plan_text)
    if has_latent:
        details.append("auto-stitch" if settings.stitch_previous else "no stitch")
    suffix = f": {', '.join(details)}" if details else ""
    return direction, f"✓ {start_desc} → {end_desc}{suffix}", plan_md


def validate_request(settings: ContinuationSettings, request, *, is_img2img: bool, has_guide: bool,
                     has_soundtrack: bool = False) -> None:
    """Reject incompatible combinations early with actionable messages."""
    if not settings.active:
        return
    if request.output != "Video":
        raise H3Error("H3 Continuation is for Video output only: turn off Continuation or switch Output to Video.")
    if settings.is_bridge:
        if not settings.continue_from or not settings.continue_to:
            raise H3Error("H3 Bridge continuation requires both a Start latent and an End latent (.h3cont.safetensors).")
        if request.frames <= 2 * settings.overlap_frames:
            raise H3Error(
                f"H3 Frames ({request.frames}) must be greater than twice the Continuation overlap "
                f"({2 * settings.overlap_frames}) in Bridge mode."
            )
        if settings.windows > 1 and has_soundtrack:
            raise H3Error(
                "H3 Continuation with multiple windows generates fresh audio per window; set Soundtrack to Generated."
            )
        if (is_img2img or request.first_frame) and request.mode == "fl2va":
            raise H3Error(
                "H3 Bridge continuation cannot also use a Start/img2img first frame. Clear Start frame or switch to txt2img "
                "(or use Ref2VA if you want reference pictures)."
            )
        if request.last_frame:
            raise H3Error(
                "H3 Bridge continuation pins the end of the clip from the End latent; clear Last frame."
            )
        if has_guide:
            raise H3Error(
                "H3 Continuation from a latent cannot be combined with the Guide accordion. Clear Guide video/audio."
            )
        return
    if settings.continue_from or settings.windows > 1:
        if request.frames <= settings.overlap_frames:
            raise H3Error(
                f"H3 Frames ({request.frames}) must be greater than Continuation overlap ({settings.overlap_frames})."
            )
    if settings.windows > 1 and has_soundtrack:
        raise H3Error(
            "H3 Continuation with multiple windows generates fresh audio per window; set Soundtrack to Generated."
        )
    if settings.continue_from:
        if settings.is_backward and request.last_frame:
            raise H3Error(
                "H3 Backward continuation pins the end of the clip from the saved latent; clear Last frame."
            )
        if not settings.is_backward and (is_img2img or request.first_frame) and request.mode == "fl2va":
            raise H3Error(
                "H3 Continuation from a latent cannot also use a Start/img2img first frame. Clear Start frame or switch to txt2img "
                "(or use Ref2VA if you want reference pictures)."
            )
        if has_guide:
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
    return params


def summarize_checkpoint(path: str | Path) -> str:
    """Short human-readable summary for the UI status line."""
    if not path:
        return ""
    try:
        state = load_checkpoint(path)
    except H3Error as exc:
        return f"Invalid continuation file: {exc}"
    audio = "with audio" if state.audio_latent is not None else "silent"
    return (f"Loaded `{state.path.name}`: {state.frames} frames ({state.frames / FPS:.2f} s), "
            f"{state.width}x{state.height}, {audio}.")


def summarize_bridge_checkpoints(start_path: str | Path, end_path: str | Path) -> str:
    """Short human-readable status summary for Start + End bridge checkpoints, flagging mismatches."""
    lines = []
    start_state = None
    end_state = None
    if start_path:
        try:
            start_state = load_checkpoint(start_path)
            s_audio = "with audio" if start_state.audio_latent is not None else "silent"
            lines.append(f"Start `{start_state.path.name}`: {start_state.frames} frames "
                         f"({start_state.frames / FPS:.2f} s), {start_state.width}x{start_state.height}, {s_audio}.")
        except H3Error as exc:
            lines.append(f"Invalid Start latent: {html.escape(str(exc))}")
    else:
        lines.append("Start latent: not loaded.")
    if end_path:
        try:
            end_state = load_checkpoint(end_path)
            e_audio = "with audio" if end_state.audio_latent is not None else "silent"
            lines.append(f"End `{end_state.path.name}`: {end_state.frames} frames "
                         f"({end_state.frames / FPS:.2f} s), {end_state.width}x{end_state.height}, {e_audio}.")
        except H3Error as exc:
            lines.append(f"Invalid End latent: {html.escape(str(exc))}")
    else:
        lines.append("End latent: not loaded.")
    if start_state is not None and end_state is not None:
        if (start_state.width, start_state.height) != (end_state.width, end_state.height):
            lines.append(f"**Warning:** size mismatch ({start_state.width}x{start_state.height} vs "
                         f"{end_state.width}x{end_state.height}).")
        if (start_state.audio_latent is not None) != (end_state.audio_latent is not None):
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
    if direction in (DIRECTION_BACKWARD, DIRECTION_BRIDGE):
        entry["direction"] = direction
    if end_video:
        entry["end_video"] = str(end_video)
    return {"continuation": entry}


def total_planned_frames(base_frames: int, overlap_frames: int, windows: int) -> int:
    """Total pixel frames produced by chaining `windows` overlapping windows of `base_frames`."""
    if windows <= 1:
        return int(base_frames)
    return int(base_frames) + (int(windows) - 1) * (int(base_frames) - int(overlap_frames))


def format_plan(base_frames: int, settings: ContinuationSettings) -> str:
    if not settings.active:
        if settings.is_backward:
            return "load a .h3cont.safetensors file to extend backward"
        if settings.is_bridge:
            return "load both Start and End .h3cont.safetensors files to bridge"
        return ""
    fade_note = f", fade {settings.crossfade_frames}f" if settings.crossfade_frames else ", hard cut"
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
