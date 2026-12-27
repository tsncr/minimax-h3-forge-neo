"""H3 Spot-Repair & Stretch Studio backend engine.

Provides thread-safe armed-job state, privacy-safe mask decoding & spatio-temporal compilation,
window-localized 3D latent spot-repair (reusing H3's masked Euler repair pattern), Bridge static
background-lock tensor construction, atomic mask MP4 export (FFmpeg with PyAV fallback), optional
lazy/fail-silent SAM3 segmentation & keyframe tracking, and single-frame PNG extraction.
"""

from __future__ import annotations

import base64
import importlib.util
import inspect
import io
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from . import clip_naming, extend, recent_latents, temporal_desmear, video_hires
from .contracts import FPS, H3Error

MODES = ("repair", "audio_repair", "bridge_bg_lock", "controlnet")
TRACKING_MODES = ("static", "keyframes", "sam3")
DEFAULT_FPS = int(FPS)


def is_in_place_repair_mode(mode: str | None) -> bool:
    """Return True for armed modes that run in-place latent repair instead of full generation."""
    return str(mode or "").strip().lower() in ("repair", "audio_repair")


MAX_MASK_BYTES = 16 * 1024 * 1024  # 16 MiB decoded or base64 payload limit
MAX_MASK_B64_CHARS = ((MAX_MASK_BYTES * 4) // 3) + 128
MAX_MASK_PIXELS = 4096 * 4096  # 16 MP DoS ceiling
MAX_SAM_TRACK_FRAMES = 12
INFOTEXT = "H3 Spot-Repair"

_DATA_URL_PREFIX_SEP = ","
_LOCK = threading.Lock()
_ARMED_JOBS: dict[str, ArmedSpotRepairJob] = {}
_MAX_MORPH_STEP = 15  # Max odd PIL MaxFilter/MinFilter radius per pass (size = 2*r + 1 <= 31).


class SAM3UnavailableError(H3Error):
    """Raised when optional SAM3 segmentation/tracking is requested but unavailable."""


@dataclass
class SpotRepairSpec:
    """Validated user specification for a Spot-Repair / Stretch / ControlNet job."""

    mode: str = "repair"
    in_frame: int = 0
    out_frame: int = 0
    target_frames: int | None = None
    strength: float = 0.75
    steps: int = 4
    grow_px: int = 0
    feather_px: int = 0
    temporal_fade: int = 0
    invert: bool = False
    pin_audio: bool = True
    lock_background: bool = False
    tracking_mode: str = "static"
    keyframes_b64: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        mode = str(self.mode or "repair").strip().lower()
        if mode not in MODES:
            raise H3Error(f"Unsupported spot-repair mode: {mode!r}.")
        self.mode = mode
        tracking = str(self.tracking_mode or "static").strip().lower()
        if tracking not in TRACKING_MODES:
            tracking = "static"
        self.tracking_mode = tracking
        self.in_frame = max(0, int(self.in_frame or 0))
        self.out_frame = max(0, int(self.out_frame or 0))
        self.target_frames = int(self.target_frames) if self.target_frames not in (None, "") else None
        self.strength = float(max(0.05, min(1.0, float(self.strength))))
        self.steps = max(1, min(16, int(self.steps or 4)))
        self.grow_px = max(-128, min(128, int(self.grow_px or 0)))
        self.feather_px = max(0, min(128, int(self.feather_px or 0)))
        self.temporal_fade = max(0, min(240, int(self.temporal_fade or 0)))
        self.invert = bool(self.invert)
        self.pin_audio = bool(self.pin_audio)
        self.lock_background = bool(self.lock_background)
        if self.keyframes_b64 is None:
            self.keyframes_b64 = {}
        else:
            self.keyframes_b64 = {str(k): str(v) for k, v in dict(self.keyframes_b64).items() if v}


@dataclass
class ArmedSpotRepairJob:
    """Thread-safe armed Spot-Repair job tied to either `txt2img` or `img2img`."""

    tab: str
    source_path: str
    spec: SpotRepairSpec
    basename: str
    width: int
    height: int
    frames: int
    area_pct: float
    left_ckpt: str = ""
    right_ckpt: str = ""
    mask_mp4: str = ""
    source_mp4: str = ""
    control_model: str = ""
    fallback_note: str = ""


# ---------------------------------------------------------------------------
# Thread-safe armed-job registry & privacy-safe formatters
# ---------------------------------------------------------------------------


def normalize_tab(tab: str | None) -> str:
    return "img2img" if str(tab or "").strip().lower() == "img2img" else "txt2img"


def _safe_name(path_str: str | None) -> str:
    if not path_str:
        return ""
    return Path(str(path_str)).name


def arm_job(tab: str, job: ArmedSpotRepairJob) -> ArmedSpotRepairJob:
    key = normalize_tab(tab)
    job.tab = key
    with _LOCK:
        _ARMED_JOBS[key] = job
    return job


def get_armed_job(tab: str) -> ArmedSpotRepairJob | None:
    key = normalize_tab(tab)
    with _LOCK:
        return _ARMED_JOBS.get(key)


def clear_job(tab: str) -> bool:
    key = normalize_tab(tab)
    with _LOCK:
        return _ARMED_JOBS.pop(key, None) is not None


clear_armed_job = clear_job


def clear_all_jobs() -> None:
    with _LOCK:
        _ARMED_JOBS.clear()


def job_summary(job: ArmedSpotRepairJob | None) -> str:
    """Return a privacy-safe basename-only human summary for UI badges & infotext."""
    if job is None:
        return ""
    spec = job.spec
    base = job.basename or _safe_name(job.source_path) or "latent"
    if spec.mode == "bridge_bg_lock":
        target = f" → {spec.target_frames}f" if spec.target_frames else ""
        lock_tag = " (bg locked)" if spec.lock_background else ""
        return f"Stretch Bridge {base} [f{spec.in_frame}→f{spec.out_frame}]{target}{lock_tag}"
    if spec.mode == "audio_repair":
        dur_s = max(1, int(spec.out_frame) - int(spec.in_frame) + 1) / float(FPS)
        return f"Audio Repair {base} [f{spec.in_frame}–f{spec.out_frame}] · {dur_s:.2f}s · str {spec.strength:.2f}"
    if spec.mode == "controlnet":
        model_tag = f" · {job.control_model}" if job.control_model else " · mask exported"
        return f"ControlNet Mask {base} [f{spec.in_frame}–f{spec.out_frame}] · {job.area_pct:.1f}%{model_tag}"
    return f"Spot-Repair {base} [f{spec.in_frame}–f{spec.out_frame}] · {job.area_pct:.1f}% · str {spec.strength:.2f}"


def job_public_dict(job: ArmedSpotRepairJob | None) -> dict | None:
    """Serialize an armed job for API responses with ZERO raw host paths."""
    if job is None:
        return None
    spec = job.spec
    return {
        "mode": spec.mode,
        "armed": True,
        "summary": job_summary(job),
        "basename": job.basename or _safe_name(job.source_path),
        "width": int(job.width),
        "height": int(job.height),
        "frames": int(job.frames),
        "in_frame": int(spec.in_frame),
        "out_frame": int(spec.out_frame),
        "target_frames": int(spec.target_frames) if spec.target_frames is not None else None,
        "strength": round(float(spec.strength), 4),
        "steps": int(spec.steps),
        "grow_px": int(spec.grow_px),
        "feather_px": int(spec.feather_px),
        "temporal_fade": int(spec.temporal_fade),
        "invert": bool(spec.invert),
        "pin_audio": bool(spec.pin_audio),
        "lock_background": bool(spec.lock_background),
        "tracking_mode": spec.tracking_mode,
        "area_pct": round(float(job.area_pct), 2),
        "left_ckpt": _safe_name(job.left_ckpt) or None,
        "right_ckpt": _safe_name(job.right_ckpt) or None,
        "mask_mp4_name": _safe_name(job.mask_mp4) or None,
        "source_mp4_name": _safe_name(job.source_mp4) or None,
        "control_model": job.control_model or None,
        "fallback_note": job.fallback_note or None,
    }


def job_status_dict(tab: str) -> dict:
    job = get_armed_job(tab)
    if job is None:
        return {"armed": False, "summary": "", "mode": None, "basename": None}
    return {
        "armed": True,
        "summary": job_summary(job),
        "mode": job.spec.mode,
        "basename": job.basename or _safe_name(job.source_path),
    }


# ---------------------------------------------------------------------------
# Mask decoding, refinement, spatio-temporal interpolation & latent compile
# ---------------------------------------------------------------------------


def _resample_bilinear():
    return getattr(getattr(Image, "Resampling", Image), "BILINEAR", Image.BILINEAR)


def decode_mask_b64(mask_b64: str, width: int, height: int) -> np.ndarray:
    """Decode a base64 mask PNG/image into `[H, W]` float32 in `[0, 1]` with strict DoS limits."""
    target_w = int(width)
    target_h = int(height)
    if target_w <= 0 or target_h <= 0:
        raise H3Error("Invalid target mask dimensions.")
    if target_w * target_h > MAX_MASK_PIXELS:
        raise H3Error("Target mask dimensions exceed safety limit.")
    raw_str = str(mask_b64 or "").strip()
    if not raw_str:
        raise H3Error("Empty mask payload.")
    if raw_str.lower().startswith("data:") and _DATA_URL_PREFIX_SEP in raw_str:
        raw_str = raw_str.split(_DATA_URL_PREFIX_SEP, 1)[1].strip()
    if len(raw_str) > MAX_MASK_B64_CHARS:
        raise H3Error("Mask payload exceeds maximum allowed size.")
    try:
        payload = base64.b64decode(raw_str, validate=True)
    except Exception:
        try:
            payload = base64.b64decode(raw_str)
        except Exception as exc:
            raise H3Error("Invalid base64 mask encoding.") from exc
    if not payload:
        raise H3Error("Empty decoded mask payload.")
    if len(payload) > MAX_MASK_BYTES:
        raise H3Error("Decoded mask exceeds 16 MiB safety limit.")
    try:
        with Image.open(io.BytesIO(payload)) as img:
            img_w, img_h = img.size
            if img_w <= 0 or img_h <= 0 or img_w * img_h > MAX_MASK_PIXELS:
                raise H3Error("Mask image dimensions exceed safety limit.")
            if img.mode == "RGBA":
                # Prefer alpha channel only when image is all-white/transparent mask, else luminance.
                luma = np.asarray(img.convert("L"), dtype=np.float32)
                alpha = np.asarray(img.getchannel("A"), dtype=np.float32)
                if np.min(alpha) < 250.0 and np.max(luma) > 250.0 and np.min(luma) > 250.0:
                    gray = Image.fromarray(alpha.astype(np.uint8), mode="L")
                else:
                    gray = img.convert("L")
            else:
                gray = img.convert("L")
            if gray.size != (target_w, target_h):
                gray = gray.resize((target_w, target_h), _resample_bilinear())
            arr = np.asarray(gray, dtype=np.float32) / 255.0
    except H3Error:
        raise
    except Exception as exc:
        raise H3Error("Could not decode mask image.") from exc
    return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)


def encode_mask_b64(mask_hw: np.ndarray) -> str:
    """Encode an `[H, W]` float/uint8 mask array as a compact grayscale PNG base64 string."""
    arr = np.asarray(mask_hw)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.dtype != np.uint8:
        arr = np.clip(arr.astype(np.float32) * 255.0, 0.0, 255.0).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def apply_spatial_refinement(
    mask_hw: np.ndarray,
    *,
    grow_px: int = 0,
    feather_px: int = 0,
    invert: bool = False,
) -> np.ndarray:
    """Apply morphological grow/shrink (PIL MaxFilter/MinFilter), Gaussian feather, and optional invert."""
    arr = np.asarray(mask_hw, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    arr = np.clip(arr, 0.0, 1.0)

    grow = int(grow_px or 0)
    feather = int(feather_px or 0)
    if grow != 0 or feather > 0:
        img = Image.fromarray(np.round(arr * 255.0).astype(np.uint8), mode="L")
        if grow != 0:
            rem = abs(grow)
            filt_cls = ImageFilter.MaxFilter if grow > 0 else ImageFilter.MinFilter
            while rem > 0:
                step = min(rem, _MAX_MORPH_STEP)
                img = img.filter(filt_cls(size=2 * step + 1))
                rem -= step
        if feather > 0:
            img = img.filter(ImageFilter.GaussianBlur(radius=float(feather)))
        arr = np.asarray(img, dtype=np.float32) / 255.0

    if invert:
        arr = 1.0 - arr
    return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)


def _mask_centroid(mask_hw: np.ndarray) -> tuple[float, float] | None:
    total = float(mask_hw.sum())
    if total <= 1e-6:
        return None
    h, w = mask_hw.shape
    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]
    cy = float((mask_hw * ys).sum()) / total
    cx = float((mask_hw * xs).sum()) / total
    return (cy, cx)


def _shift_mask(mask_hw: np.ndarray, dy: float, dx: float) -> np.ndarray:
    if abs(dy) < 0.25 and abs(dx) < 0.25:
        return mask_hw
    img = Image.fromarray(np.round(np.clip(mask_hw, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    affine = (1.0, 0.0, -float(dx), 0.0, 1.0, -float(dy))
    shifted = img.transform(
        img.size,
        Image.Transform.AFFINE,
        affine,
        resample=_resample_bilinear(),
        fillcolor=0,
    )
    return np.asarray(shifted, dtype=np.float32) / 255.0


def _morph_blend_masks(m0: np.ndarray, m1: np.ndarray, alpha: float) -> np.ndarray:
    """Blend two masks along their centroid displacement to avoid double-ghosting."""
    t = float(max(0.0, min(1.0, alpha)))
    if t <= 0.0:
        return m0
    if t >= 1.0:
        return m1
    c0 = _mask_centroid(m0)
    c1 = _mask_centroid(m1)
    if c0 is None or c1 is None:
        return ((1.0 - t) * m0 + t * m1).astype(np.float32, copy=False)
    dy = c1[0] - c0[0]
    dx = c1[1] - c0[1]
    s0 = _shift_mask(m0, dy * t, dx * t)
    s1 = _shift_mask(m1, -dy * (1.0 - t), -dx * (1.0 - t))
    return np.clip((1.0 - t) * s0 + t * s1, 0.0, 1.0).astype(np.float32, copy=False)


def _parse_keyframes(keyframes_map: dict | None, width: int, height: int) -> list[tuple[int, np.ndarray]]:
    parsed: dict[int, np.ndarray] = {}
    for raw_k, raw_v in (keyframes_map or {}).items():
        if raw_v in (None, ""):
            continue
        try:
            idx = int(str(raw_k).strip())
        except (TypeError, ValueError):
            continue
        parsed[idx] = decode_mask_b64(str(raw_v), width, height)
    return sorted(parsed.items(), key=lambda item: item[0])


def iter_mask_frames(
    keyframes_map: dict | None,
    total_frames: int,
    width: int,
    height: int,
    *,
    in_frame: int,
    out_frame: int,
    grow_px: int = 0,
    feather_px: int = 0,
    temporal_fade: int = 0,
    invert: bool = False,
):
    """Yield `(frame_idx, mask_hw_float32)` ONLY for active frames inside `[in_frame, out_frame]`.

    Materializes at most one refined `[H, W]` frame at a time instead of a full `[T, H, W]` volume.
    Yielded arrays must be treated as read-only by callers because static keyframes may be reused.
    """
    t_total = max(0, int(total_frames))
    h = max(1, int(height))
    w = max(1, int(width))
    if t_total == 0:
        return

    lo = max(0, min(t_total - 1, int(in_frame)))
    hi = max(0, min(t_total - 1, int(out_frame)))
    if hi < lo:
        return

    keyframes = _parse_keyframes(keyframes_map, w, h)
    if not keyframes:
        if invert:
            base = apply_spatial_refinement(
                np.zeros((h, w), dtype=np.float32), grow_px=0, feather_px=0, invert=True
            )
            for f in range(lo, hi + 1):
                yield f, base
        return

    fade = max(0, int(temporal_fade or 0))
    span_len = hi - lo + 1
    if len(keyframes) == 1:
        refined = apply_spatial_refinement(
            keyframes[0][1], grow_px=grow_px, feather_px=feather_px, invert=invert
        )
        for f in range(lo, hi + 1):
            weight = _temporal_fade_weight(f, lo, hi, fade, span_len)
            if weight > 0.0:
                yield f, (refined if weight == 1.0 else (refined * weight))
        return

    kf_indices = [idx for idx, _ in keyframes]
    first_refined: np.ndarray | None = None
    last_refined: np.ndarray | None = None
    for f in range(lo, hi + 1):
        weight = _temporal_fade_weight(f, lo, hi, fade, span_len)
        if weight <= 0.0:
            continue
        if f <= kf_indices[0]:
            if first_refined is None:
                first_refined = apply_spatial_refinement(
                    keyframes[0][1], grow_px=grow_px, feather_px=feather_px, invert=invert
                )
            refined = first_refined
        elif f >= kf_indices[-1]:
            if last_refined is None:
                last_refined = apply_spatial_refinement(
                    keyframes[-1][1], grow_px=grow_px, feather_px=feather_px, invert=invert
                )
            refined = last_refined
        else:
            raw_m = keyframes[-1][1]
            for pos in range(len(keyframes) - 1):
                i0, m0 = keyframes[pos]
                i1, m1 = keyframes[pos + 1]
                if i0 <= f <= i1:
                    if i1 == i0:
                        raw_m = m0
                    else:
                        alpha = (f - i0) / float(i1 - i0)
                        raw_m = _morph_blend_masks(m0, m1, alpha)
                    break
            refined = apply_spatial_refinement(raw_m, grow_px=grow_px, feather_px=feather_px, invert=invert)
        yield f, (refined if weight == 1.0 else (refined * weight))


def interpolate_mask_sequence(
    keyframes_map: dict | None,
    total_frames: int,
    width: int,
    height: int,
    *,
    in_frame: int,
    out_frame: int,
    grow_px: int = 0,
    feather_px: int = 0,
    temporal_fade: int = 0,
    invert: bool = False,
) -> np.ndarray:
    """Compile keyframe masks into `[T, H, W]` float32 in `[0, 1]`, strictly `0.0` outside `[in_frame, out_frame]`."""
    t_total = max(0, int(total_frames))
    h = max(1, int(height))
    w = max(1, int(width))
    seq = np.zeros((t_total, h, w), dtype=np.float32)
    if t_total == 0:
        return seq
    for f, mask_hw in iter_mask_frames(
        keyframes_map,
        t_total,
        w,
        h,
        in_frame=in_frame,
        out_frame=out_frame,
        grow_px=grow_px,
        feather_px=feather_px,
        temporal_fade=temporal_fade,
        invert=invert,
    ):
        seq[f] = mask_hw
    return seq


def _temporal_fade_weight(f: int, lo: int, hi: int, fade: int, span_len: int) -> float:
    if fade <= 0 or span_len <= 1:
        return 1.0
    in_dist = f - lo
    out_dist = hi - f
    w_in = min(1.0, (in_dist + 1) / float(fade + 1)) if in_dist < fade else 1.0
    w_out = min(1.0, (out_dist + 1) / float(fade + 1)) if out_dist < fade else 1.0
    return float(min(w_in, w_out))


def compute_mask_area_pct(pixel_masks_thw: np.ndarray, in_frame: int, out_frame: int) -> float:
    """Mean percentage of active pixels (`> 0.05`) across `[in_frame, out_frame]`."""
    if pixel_masks_thw.size == 0 or pixel_masks_thw.shape[0] == 0:
        return 0.0
    lo = max(0, min(pixel_masks_thw.shape[0] - 1, int(in_frame)))
    hi = max(lo, min(pixel_masks_thw.shape[0] - 1, int(out_frame)))
    window = pixel_masks_thw[lo : hi + 1]
    return float((window > 0.05).mean() * 100.0)


def compute_mask_area_pct_from_keyframes(
    keyframes_map: dict | None,
    total_frames: int,
    width: int,
    height: int,
    *,
    in_frame: int,
    out_frame: int,
    grow_px: int = 0,
    feather_px: int = 0,
    temporal_fade: int = 0,
    invert: bool = False,
) -> float:
    """Streaming equivalent of `compute_mask_area_pct` without allocating a `[T, H, W]` buffer."""
    t_total = max(0, int(total_frames))
    if t_total == 0:
        return 0.0
    lo = max(0, min(t_total - 1, int(in_frame)))
    hi = max(lo, min(t_total - 1, int(out_frame)))
    span = hi - lo + 1
    if span <= 0:
        return 0.0
    acc = 0.0
    for f, mask_hw in iter_mask_frames(
        keyframes_map,
        t_total,
        width,
        height,
        in_frame=in_frame,
        out_frame=out_frame,
        grow_px=grow_px,
        feather_px=feather_px,
        temporal_fade=temporal_fade,
        invert=invert,
    ):
        if lo <= f <= hi:
            acc += float((mask_hw > 0.05).mean())
    return float(acc / float(span) * 100.0)


def _downsample_frame_to_latent(mask_hw: np.ndarray, lh: int, lw: int) -> torch.Tensor:
    """Downsample a single `[H, W]` float32 mask to `[lh, lw]` via area pooling."""
    t_frame = torch.from_numpy(np.asarray(mask_hw, dtype=np.float32)).clamp(0.0, 1.0)
    if t_frame.shape[0] != lh or t_frame.shape[1] != lw:
        t_frame = F.interpolate(t_frame.unsqueeze(0).unsqueeze(0), size=(lh, lw), mode="area")[0, 0]
    return t_frame


def compile_latent_mask_from_keyframes(
    keyframes_map: dict | None,
    total_frames: int,
    width: int,
    height: int,
    latent_t: int,
    lat_h: int,
    lat_w: int,
    *,
    in_frame: int,
    out_frame: int,
    grow_px: int = 0,
    feather_px: int = 0,
    temporal_fade: int = 0,
    invert: bool = False,
) -> torch.Tensor:
    """Stream keyframe masks directly onto `[1, 1, latent_t, lat_h, lat_w]` without materializing `[T, H, W]`.

    Peak RAM stays bounded to a single `[H, W]` pixel mask plus the tiny `[1, 1, latent_t, lat_h, lat_w]`
    output (< 20 MiB at 2K), with numerical parity to `compile_latent_mask(interpolate_mask_sequence(...))`.
    """
    lt = max(1, int(latent_t))
    lh = max(1, int(lat_h))
    lw = max(1, int(lat_w))
    t_total = max(0, int(total_frames))
    out = torch.zeros((1, 1, lt, lh, lw), dtype=torch.float32)
    if t_total == 0:
        return out

    spans = temporal_desmear.token_frame_spans(lt)
    frame_to_tok: dict[int, int] = {}
    span_counts: list[int] = [0] * lt
    for tok_idx, (f_start, f_end) in enumerate(spans):
        if f_start >= t_total:
            continue
        hi = min(t_total - 1, f_end)
        if hi < f_start:
            continue
        span_counts[tok_idx] = hi - f_start + 1
        for f in range(f_start, hi + 1):
            frame_to_tok[f] = tok_idx

    if not frame_to_tok:
        return out

    tok_active = [False] * lt
    # Fast cache: hold a live reference so CPython cannot reuse the object's address across frames.
    last_src_ref: np.ndarray | None = None
    last_src_lat: torch.Tensor | None = None
    for f, mask_hw in iter_mask_frames(
        keyframes_map,
        t_total,
        width,
        height,
        in_frame=in_frame,
        out_frame=out_frame,
        grow_px=grow_px,
        feather_px=feather_px,
        temporal_fade=temporal_fade,
        invert=invert,
    ):
        tok_idx = frame_to_tok.get(f)
        if tok_idx is None:
            continue
        if mask_hw is last_src_ref and last_src_lat is not None:
            lat_frame = last_src_lat
        else:
            if float(mask_hw.max()) <= 0.0:
                continue
            lat_frame = _downsample_frame_to_latent(mask_hw, lh, lw)
            last_src_ref = mask_hw
            last_src_lat = lat_frame
        if float(lat_frame.max()) <= 0.0:
            continue
        out[0, 0, tok_idx].add_(lat_frame)
        tok_active[tok_idx] = True

    for tok_idx, is_active in enumerate(tok_active):
        if not is_active:
            continue
        denom = float(span_counts[tok_idx])
        if denom > 0.0:
            out[0, 0, tok_idx].div_(denom).clamp_(0.0, 1.0)
    return out


def compile_latent_mask(
    pixel_masks_thw: np.ndarray,
    latent_t: int,
    lat_h: int,
    lat_w: int,
) -> torch.Tensor:
    """Compile `[T, H, W]` pixel mask onto H3's `5k+2` temporal tokens and `[lat_h, lat_w]` spatial grid.

    Returns `[1, 1, latent_t, lat_h, lat_w]` float32 tensor in `[0, 1]`. Any latent token whose
    `FRAME_PER_TOKEN` pixel span is wholly zero remains exact `0.0`.
    """
    lt = max(1, int(latent_t))
    lh = max(1, int(lat_h))
    lw = max(1, int(lat_w))
    arr = np.asarray(pixel_masks_thw)
    if arr.ndim != 3 or arr.shape[0] == 0:
        return torch.zeros((1, 1, lt, lh, lw), dtype=torch.float32)

    t_pix = arr.shape[0]
    spans = temporal_desmear.token_frame_spans(lt)
    out = torch.zeros((1, 1, lt, lh, lw), dtype=torch.float32)
    for tok_idx, (f_start, f_end) in enumerate(spans):
        if f_start >= t_pix:
            # Wholly past available pixel frames -> stay exact 0.0.
            continue
        hi = min(t_pix - 1, f_end)
        if hi < f_start:
            continue
        chunk_np = arr[f_start : hi + 1]
        if float(chunk_np.max()) <= 0.0:
            # Wholly outside active [in_frame, out_frame] -> exact 0.0!
            continue
        chunk_t = torch.from_numpy(np.asarray(chunk_np, dtype=np.float32)).clamp(0.0, 1.0).unsqueeze(1)
        if chunk_t.shape[-2] != lh or chunk_t.shape[-1] != lw:
            chunk_t = F.interpolate(chunk_t, size=(lh, lw), mode="area")
        if float(chunk_t.max()) <= 0.0:
            continue
        out[0, 0, tok_idx] = chunk_t.mean(dim=0)[0].clamp(0.0, 1.0)
    return out


def build_bridge_bg_lock_tensors(
    left_video: torch.Tensor,
    right_video: torch.Tensor,
    target_lat_t: int,
    overlap_lat_t: int,
    spatial_mask_hw: np.ndarray | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `(pinned_video [1, C, target_lat_t, H, W], denoise_mask [1, 1, target_lat_t, H, W])`.

    Left (`:overlap_lat_t`) and Right (`-overlap_lat_t:`) overlaps are frozen bit-exact (`mask = 0.0`).
    Middle tokens linearly interpolate static background latent between `left_video[:, :, -1:]` and
    `right_video[:, :, :1]` where `spatial_mask == 0`, while using downsampled `spatial_mask` inside.
    """
    if left_video.ndim != 5 or right_video.ndim != 5:
        raise H3Error("Bridge bg-lock expects 5D video latents [B, C, T, H, W].")
    c = int(left_video.shape[1])
    h = int(left_video.shape[3])
    w = int(left_video.shape[4])
    tgt_t = int(target_lat_t)
    ov_t = max(0, int(overlap_lat_t))
    if tgt_t <= 0:
        raise H3Error("Bridge bg-lock target latent length must be positive.")

    left_f = left_video[:1].detach().float().cpu()
    right_f = right_video[:1].detach().float().cpu()
    if right_f.shape[3] != h or right_f.shape[4] != w:
        raise H3Error("Left and Right Bridge latents must share the same spatial dimensions.")

    pinned = torch.zeros((1, c, tgt_t, h, w), dtype=torch.float32)
    mask = torch.zeros((1, 1, tgt_t, h, w), dtype=torch.float32)

    if ov_t > 0:
        left_take = min(ov_t, int(left_f.shape[2]), tgt_t)
        if left_take > 0:
            pinned[:, :, :left_take] = left_f[:, :, -left_take:]
        right_take = min(ov_t, int(right_f.shape[2]), tgt_t - left_take)
        if right_take > 0:
            pinned[:, :, tgt_t - right_take :] = right_f[:, :, :right_take]
        mid_start = left_take
        mid_end = tgt_t - right_take
    else:
        mid_start = 0
        mid_end = tgt_t

    mid_len = mid_end - mid_start
    if mid_len > 0:
        if isinstance(spatial_mask_hw, torch.Tensor):
            sm = spatial_mask_hw.detach().float().cpu()
        else:
            sm = torch.from_numpy(np.asarray(spatial_mask_hw, dtype=np.float32))
        if sm.ndim == 3:
            sm = sm[0]
        if sm.ndim != 2:
            raise H3Error("Bridge bg-lock spatial mask must be 2D [H, W].")
        sm_4d = sm.clamp(0.0, 1.0).unsqueeze(0).unsqueeze(0)
        if sm_4d.shape[-2] != h or sm_4d.shape[-1] != w:
            sm_lat = F.interpolate(sm_4d, size=(h, w), mode="area")
        else:
            sm_lat = sm_4d
        sm_lat = sm_lat.clamp(0.0, 1.0)

        left_edge = left_f[:, :, -1:]
        right_edge = right_f[:, :, :1]
        for i in range(mid_len):
            alpha = (i + 1) / float(mid_len + 1)
            pinned[:, :, mid_start + i : mid_start + i + 1] = (1.0 - alpha) * left_edge + alpha * right_edge
            mask[:, :, mid_start + i : mid_start + i + 1] = sm_lat

    return pinned, mask


# ---------------------------------------------------------------------------
# Window-localized 3D latent spot-repair
# ---------------------------------------------------------------------------


def _snap_span_to_5k2(active_start: int, active_end: int, total_lat_t: int, max_lat: int) -> list[tuple[int, int]]:
    """Expand `[active_start, active_end)` with phase-aligned causal context into `5k+2` windows."""
    if total_lat_t <= 0 or active_end <= active_start:
        return []
    if total_lat_t < 7:
        return [(0, total_lat_t)]

    # Pad 1 full 5-token group on each side for clean causal temporal context.
    pad = 5
    raw_start = max(0, active_start - pad)
    raw_end = min(total_lat_t, active_end + pad)

    # Align start down to multiple of 5 so FRAME_PER_TOKEN phase stays aligned at 0.
    start = (raw_start // 5) * 5
    length = raw_end - start
    if length < 7:
        length = 7
    elif (length - 2) % 5 != 0:
        k = -(-(length - 2) // 5)
        length = 5 * k + 2

    if start + length > total_lat_t:
        # Clamp right edge back inside total_lat_t, pulling start left in multiples of 5.
        max_len = 5 * ((total_lat_t - 2) // 5) + 2
        length = min(length, max_len)
        max_start = max(0, ((total_lat_t - length) // 5) * 5)
        start = min(start, max_start)
        if start + length < raw_end:
            # Grow length up to max_len if needed to cover raw_end.
            needed_k = -(-(raw_end - start - 2) // 5)
            new_len = 5 * needed_k + 2
            if start + new_len <= total_lat_t:
                length = new_len

    end = min(total_lat_t, start + length)
    span = end - start

    eff_max = max(7, int(max_lat or 7))
    if (eff_max - 2) % 5 != 0:
        eff_max = 5 * max(1, (eff_max - 2) // 5) + 2

    if span <= eff_max:
        return [(start, end)]

    # Chunk into overlapping phase-aligned 5k+2 windows <= eff_max.
    ov = 7 if eff_max >= 12 else 2
    stride = max(5, ((eff_max - ov) // 5) * 5)
    windows: list[tuple[int, int]] = []
    pos = start
    while pos < end:
        win_end = min(end, pos + eff_max)
        w_len = win_end - pos
        if w_len < 7 or (w_len - 2) % 5 != 0:
            k = max(1, (w_len - 2) // 5)
            win_end = pos + 5 * k + 2
            if win_end > total_lat_t:
                pos = max(0, ((total_lat_t - eff_max) // 5) * 5)
                win_end = min(total_lat_t, pos + eff_max)
        if not windows or windows[-1] != (pos, win_end):
            windows.append((pos, win_end))
        if win_end >= end:
            break
        pos += stride
    return windows


def _plan_repair_windows(
    latent_mask: torch.Tensor,
    total_lat_t: int,
    width: int,
    height: int,
    *,
    max_lat_override: int | None = None,
) -> list[tuple[int, int]]:
    active_t = (latent_mask[0, 0] > 0).flatten(1).any(dim=1).nonzero(as_tuple=False).flatten()
    if active_t.numel() == 0:
        return []
    a_start = int(active_t[0].item())
    a_end = int(active_t[-1].item()) + 1
    max_lat = max_lat_override if max_lat_override is not None else video_hires.max_refine_latent_frames(width, height)
    return _snap_span_to_5k2(a_start, a_end, total_lat_t, max_lat)


def _slice_audio_for_latent_span(
    audio_latent: torch.Tensor | None,
    start_lat: int,
    end_lat: int,
    total_lat_t: int,
) -> torch.Tensor | None:
    if audio_latent is None or total_lat_t <= 0:
        return None
    total_a = int(audio_latent.shape[-1])
    if total_a <= 0:
        return None
    a_start = int(round(start_lat / float(total_lat_t) * total_a))
    a_end = int(round(end_lat / float(total_lat_t) * total_a))
    a_start = max(0, min(total_a - 1, a_start))
    a_end = max(a_start + 1, min(total_a, a_end))
    return audio_latent[:, :, :, a_start:a_end].contiguous()


def _run_masked_spot_repair_segment(
    seg_v: torch.Tensor,
    seg_m: torch.Tensor,
    seg_a: torch.Tensor | None,
    *,
    p,
    engine,
    spec: SpotRepairSpec,
    width: int,
    height: int,
    seed: int,
    cur_c,
    cur_uc,
    image_cond,
    setup_attention_fn,
    reserve_video_fn,
    reserve_low_rank_fn,
    init_dev,
    init_dtype,
) -> torch.Tensor:
    """Run one masked Euler repair segment matching `temporal_desmear._run_masked_repair_segment`."""
    from . import continuation_runner, sampler_hooks

    seg_frames = extend.pixel_frames(int(seg_v.shape[2]))
    shape = engine.prepare(seg_frames, width, height, seed)
    generation = engine.generation
    audio_scaled = video_hires._prepare_refine_audio(engine, seg_a, seg_v.dtype, keep_audio=spec.pin_audio)
    pdd_heads = engine.pdd_heads() if hasattr(engine, "pdd_heads") else 1
    sigmas = video_hires.build_stage2_sigmas(
        video_hires.REFINER_CURRENT, spec.steps, spec.strength, engine.video_shift, pdd_heads=pdd_heads
    )
    log_line = (
        f"[MiniMax H3] Spot-Repair: {seg_frames}f at {width}x{height}, {len(sigmas)} Euler steps, "
        f"sigmas {', '.join(f'{s:.4g}' for s in sigmas)}"
    )
    refined = sampler_hooks.run_masked_euler_pass(
        p,
        engine,
        video_latent=seg_v,
        audio_scaled=audio_scaled,
        video_mask=seg_m,
        width=width,
        height=height,
        seed=seed,
        shape=shape,
        sigmas=sigmas,
        cur_c=cur_c,
        cur_uc=cur_uc,
        image_cond=image_cond,
        setup_attention_fn=setup_attention_fn,
        reserve_video_fn=reserve_video_fn,
        reserve_low_rank_fn=reserve_low_rank_fn,
        init_dev=init_dev,
        init_dtype=init_dtype,
        phase_name="spot_repair",
        stage_name="spot_repair",
        log_line=log_line,
        schedule_override_fn=video_hires.stage2_schedule_override,
    )
    if refined is None or continuation_runner.is_interrupted():
        return seg_v
    refined_v, _ = generation.shapes.unpack(refined[:1].float())
    return refined_v.detach().cpu().float()


def _build_audio_repair_sigmas(spec: SpotRepairSpec, video_shift: float, pdd_heads: int) -> tuple[float, ...]:
    """Build Euler sigmas for audio repair; strength=1.0 on PDD allows full generation from sigma=1.0."""
    from .native.layout import time_shift_sigma

    total_blocks = video_hires.pdd_block_count(pdd_heads)
    if spec.strength >= 0.999 and total_blocks:
        shift = float(video_shift) if video_shift and video_shift > 0 else 12.0
        k = max(1, min(int(spec.steps), total_blocks))
        return tuple(float(time_shift_sigma((k - i) / total_blocks, 1.0, shift)) for i in range(k))
    return video_hires.build_stage2_sigmas(
        video_hires.REFINER_CURRENT, spec.steps, spec.strength, video_shift, pdd_heads=pdd_heads
    )


def _plan_audio_repair_windows(
    in_frame: int,
    out_frame: int,
    total_frames: int,
    total_lat_t: int,
    width: int,
    height: int,
    *,
    max_lat_override: int | None = None,
) -> list[tuple[int, int]]:
    """Plan phase-aligned 5K+2 video windows covering `[in_frame, out_frame]` with ~5-latent context."""
    if total_lat_t <= 0:
        return []
    a_start = max(0, min(total_lat_t - 1, (max(0, int(in_frame)) // 17) * 5))
    a_end = max(a_start + 1, min(total_lat_t, ((max(0, int(out_frame)) // 17) + 1) * 5 + 2))
    max_lat = max_lat_override if max_lat_override is not None else video_hires.max_refine_latent_frames(width, height)
    ctx = 5 if (a_end - a_start) + 10 <= int(max_lat) else 0
    return _snap_span_to_5k2(max(0, a_start - ctx), min(total_lat_t, a_end + ctx), total_lat_t, max_lat)


def _run_audio_repair_segment(
    seg_v: torch.Tensor,
    seg_a: torch.Tensor,
    audio_mask: torch.Tensor,
    *,
    p,
    engine,
    spec: SpotRepairSpec,
    width: int,
    height: int,
    seed: int,
    cur_c,
    cur_uc,
    image_cond,
    setup_attention_fn,
    reserve_video_fn,
    reserve_low_rank_fn,
    init_dev,
    init_dtype,
) -> torch.Tensor:
    """Run one audio-only masked Euler repair segment with 100% of video pinned at t=0."""
    from . import continuation_runner, sampler_hooks

    seg_frames = extend.pixel_frames(int(seg_v.shape[2]))
    shape = engine.prepare(seg_frames, width, height, seed)
    generation = engine.generation
    video_mask = torch.zeros_like(seg_v[:, :1], dtype=torch.float32)
    audio_scaled = video_hires._prepare_refine_audio(engine, seg_a, seg_v.dtype, keep_audio=True)
    pdd_heads = engine.pdd_heads() if hasattr(engine, "pdd_heads") else 1
    sigmas = _build_audio_repair_sigmas(spec, engine.video_shift, pdd_heads)
    log_line = (
        f"[MiniMax H3] Audio Repair: {seg_frames}f at {width}x{height}, {len(sigmas)} Euler steps, "
        f"sigmas {', '.join(f'{s:.4g}' for s in sigmas)}"
    )
    refined = sampler_hooks.run_masked_euler_pass(
        p,
        engine,
        video_latent=seg_v,
        audio_scaled=audio_scaled,
        video_mask=video_mask,
        audio_mask=audio_mask,
        width=width,
        height=height,
        seed=seed,
        shape=shape,
        sigmas=sigmas,
        cur_c=cur_c,
        cur_uc=cur_uc,
        image_cond=image_cond,
        setup_attention_fn=setup_attention_fn,
        reserve_video_fn=reserve_video_fn,
        reserve_low_rank_fn=reserve_low_rank_fn,
        init_dev=init_dev,
        init_dtype=init_dtype,
        phase_name="audio_repair",
        stage_name="audio_repair",
        log_line=log_line,
        schedule_override_fn=video_hires.stage2_schedule_override,
    )
    if refined is None or continuation_runner.is_interrupted():
        return seg_a.detach().cpu().float()
    _refined_v, refined_a_scaled = generation.shapes.unpack(refined[:1].float())
    audio_scale = float(getattr(generation, "audio_scale", 1.0) or 1.0)
    refined_a = refined_a_scaled.detach().cpu().float() / audio_scale
    src_a_cpu = seg_a.detach().cpu().float()
    mask_cpu = audio_mask.detach().cpu() > 0
    return torch.where(mask_cpu, refined_a, src_a_cpu)


def _save_repaired_checkpoint(
    job: ArmedSpotRepairJob,
    state: extend.ContinuationState,
    repaired_v: torch.Tensor,
    repaired_a: torch.Tensor | None,
    *,
    tag: str,
    seed: int,
    p=None,
    output_dir: str | Path | None = None,
    allowed_roots=(),
    relative_paths: bool = True,
    tab: str | None = None,
    clip_name: str | None = None,
) -> tuple[str, str]:
    ckpt_path = Path(job.source_path)
    out_dir = Path(output_dir).resolve() if output_dir else ckpt_path.resolve().parent
    raw_clip_name = clip_name
    if raw_clip_name is None:
        active_tab = tab
        if not active_tab and p is not None:
            from . import video_save

            active_tab = "img2img" if video_save.is_img2img(p) else "txt2img"
        if active_tab:
            raw_clip_name = clip_naming.get_clip_name(active_tab)
    stem_override: str | None = None
    if raw_clip_name:
        try:
            subfolders, safe_stem = clip_naming.sanitize_clip_name(raw_clip_name)
        except H3Error:
            subfolders, safe_stem = (), ""
        if subfolders:
            sub_dir = clip_naming.safe_subfolder_path(out_dir, subfolders, allowed_roots)
            if sub_dir is not None:
                out_dir = sub_dir
        if safe_stem:
            stem_override = safe_stem
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = extend._trim_base_stem(ckpt_path, None, clip_name=stem_override)
    suffix = extend.FULL_SUFFIX if state.is_full else extend.SUFFIX
    out_ckpt, out_mp4 = extend._unique_tagged_paths(out_dir, stem, tag, suffix)

    stored_prev = extend.portable_video_path(
        str(out_mp4) if out_mp4.is_file() else "",
        base_dir=out_ckpt.parent,
        allowed_roots=allowed_roots,
        relative=relative_paths,
    )
    saved_ckpt = extend.save_checkpoint(
        out_ckpt,
        repaired_v,
        repaired_a,
        frames=state.frames,
        width=state.width,
        height=state.height,
        seed=seed,
        previous_video=stored_prev,
        window_index=state.window_index,
        total_frames=state.frames,
        is_full=state.is_full,
        window_specs=state.window_specs or None,
        direction=state.direction,
    )
    recent_latents.record_saved(saved_ckpt, is_full=state.is_full)
    return saved_ckpt, str(out_mp4)


def run_audio_repair(
    job: ArmedSpotRepairJob,
    *,
    p=None,
    engine=None,
    cur_c=None,
    cur_uc=None,
    image_cond=None,
    setup_attention_fn=None,
    reserve_video_fn=None,
    reserve_low_rank_fn=None,
    init_dev=None,
    init_dtype=None,
    output_dir: str | Path | None = None,
    allowed_roots=(),
    ffmpeg: str = "",
    relative_paths: bool = True,
    max_lat_override: int | None = None,
    sampler_runner: Callable[..., torch.Tensor] | None = None,
    tab: str | None = None,
    clip_name: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, str, str]:
    """Run audio-only segment repair with 100% of video latent pinned bit-exact.

    Returns `(video_latent, repaired_audio_latent, saved_checkpoint_path, out_mp4_path)`.
    """
    state = extend.load_checkpoint(job.source_path)
    spec = job.spec
    courtesy_offload_sam3()

    repaired_v = state.video_latent.detach().cpu().float().clone()
    total_lat_t = int(repaired_v.shape[2])
    if state.audio_latent is not None:
        repaired_a = state.audio_latent.detach().cpu().float().clone()
        total_a = int(repaired_a.shape[-1])
    else:
        if not (spec.in_frame == 0 and spec.out_frame >= state.frames - 1):
            raise H3Error(
                "Source latent has no audio track for partial audio repair "
                "(select the full clip to generate new audio)."
            )
        total_a = max(1, round(state.frames / float(FPS) * extend.AUDIO_LATENTS_PER_SECOND))
        repaired_a = torch.zeros((1, 32, 2, total_a), dtype=torch.float32)
    state.video_latent = None
    state.audio_latent = None

    rep_a_start = max(0, min(total_a - 1, round(spec.in_frame / float(FPS) * extend.AUDIO_LATENTS_PER_SECOND)))
    rep_a_end = max(rep_a_start + 1, min(total_a, round((spec.out_frame + 1) / float(FPS) * extend.AUDIO_LATENTS_PER_SECOND)))
    windows = _plan_audio_repair_windows(
        spec.in_frame,
        spec.out_frame,
        state.frames,
        total_lat_t,
        state.width,
        state.height,
        max_lat_override=max_lat_override,
    )

    runner = sampler_runner or _run_audio_repair_segment
    seed = int(getattr(p, "seeds", [state.seed])[0]) if p is not None else int(state.seed)
    repaired_until = rep_a_start

    saved_first = getattr(engine, "first_frame", None) if engine is not None else None
    saved_last = getattr(engine, "last_frame", None) if engine is not None else None
    saved_guide_latents = getattr(engine, "guide_latents", None) if engine is not None else None
    has_guide = engine is not None and hasattr(engine, "guide")
    saved_guide = getattr(engine, "guide", None) if has_guide else None
    has_controls = engine is not None and hasattr(engine, "controls")
    saved_controls = getattr(engine, "controls", None) if has_controls else None
    try:
        if engine is not None:
            if hasattr(engine, "first_frame"):
                engine.first_frame = None
            if hasattr(engine, "last_frame"):
                engine.last_frame = None
            if hasattr(engine, "guide_latents"):
                engine.guide_latents = None
            if has_guide:
                engine.guide = None
            if has_controls:
                engine.controls = []
        for start_lat, end_lat in windows:
            seg_v = repaired_v[:, :, start_lat:end_lat].clone()
            seg_frames = extend.pixel_frames(end_lat - start_lat)
            win_start_px = (start_lat // 5) * 17
            win_a_start = max(0, min(total_a - 1, round(win_start_px / float(FPS) * extend.AUDIO_LATENTS_PER_SECOND)))
            win_a_len = max(1, round(seg_frames / float(FPS) * extend.AUDIO_LATENTS_PER_SECOND))
            loc_start = max(0, repaired_until - win_a_start)
            loc_end = min(win_a_len, rep_a_end - win_a_start)
            if loc_end <= loc_start:
                continue
            win_slice = repaired_a[:, :, :, win_a_start : min(total_a, win_a_start + win_a_len)].clone()
            if win_slice.shape[-1] < win_a_len:
                pad_n = win_a_len - int(win_slice.shape[-1])
                win_slice = torch.cat([win_slice, win_slice[..., -1:].expand(-1, -1, -1, pad_n)], dim=-1).contiguous()
            else:
                win_slice = win_slice.contiguous()
            audio_mask = torch.zeros((1, 1, 2, win_a_len), dtype=torch.float32)
            audio_mask[:, :, :, loc_start:loc_end] = 1.0
            out_a = runner(
                seg_v,
                win_slice,
                audio_mask,
                p=p,
                engine=engine,
                spec=spec,
                width=state.width,
                height=state.height,
                seed=seed,
                cur_c=cur_c,
                cur_uc=cur_uc,
                image_cond=image_cond,
                setup_attention_fn=setup_attention_fn,
                reserve_video_fn=reserve_video_fn,
                reserve_low_rank_fn=reserve_low_rank_fn,
                init_dev=init_dev,
                init_dtype=init_dtype,
            )
            out_a_cpu = out_a.detach().cpu().float()
            write_end = min(loc_end, total_a - win_a_start)
            if write_end > loc_start:
                repaired_a[:, :, :, win_a_start + loc_start : win_a_start + write_end] = out_a_cpu[
                    :, :, :, loc_start:write_end
                ]
                repaired_until = max(repaired_until, win_a_start + write_end)
            seg_v = win_slice = audio_mask = out_a = out_a_cpu = None
    finally:
        if engine is not None:
            if hasattr(engine, "first_frame"):
                engine.first_frame = saved_first
            if hasattr(engine, "last_frame"):
                engine.last_frame = saved_last
            if hasattr(engine, "guide_latents"):
                engine.guide_latents = saved_guide_latents
            if has_guide:
                engine.guide = saved_guide
            if has_controls:
                engine.controls = saved_controls

    saved_ckpt, out_mp4 = _save_repaired_checkpoint(
        job,
        state,
        repaired_v,
        repaired_a,
        tag="audiorepair",
        seed=seed,
        p=p,
        output_dir=output_dir,
        allowed_roots=allowed_roots,
        relative_paths=relative_paths,
        tab=tab,
        clip_name=clip_name,
    )
    return repaired_v, repaired_a, saved_ckpt, out_mp4


def run_spot_repair(
    job: ArmedSpotRepairJob,
    *,
    p=None,
    engine=None,
    cur_c=None,
    cur_uc=None,
    image_cond=None,
    setup_attention_fn=None,
    reserve_video_fn=None,
    reserve_low_rank_fn=None,
    init_dev=None,
    init_dtype=None,
    output_dir: str | Path | None = None,
    allowed_roots=(),
    ffmpeg: str = "",
    relative_paths: bool = True,
    max_lat_override: int | None = None,
    sampler_runner: Callable[..., torch.Tensor] | None = None,
    tab: str | None = None,
    clip_name: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, str, str]:
    """Run window-localized 3D latent spot-repair (or audio-only repair) and save a unique checkpoint.

    Returns `(repaired_video_latent, audio_latent, saved_checkpoint_path, out_mp4_path)`.
    Tokens where `latent_mask == 0` are preserved bit-exact from the source checkpoint.
    """
    if job.spec.mode == "audio_repair":
        return run_audio_repair(
            job,
            p=p,
            engine=engine,
            cur_c=cur_c,
            cur_uc=cur_uc,
            image_cond=image_cond,
            setup_attention_fn=setup_attention_fn,
            reserve_video_fn=reserve_video_fn,
            reserve_low_rank_fn=reserve_low_rank_fn,
            init_dev=init_dev,
            init_dtype=init_dtype,
            output_dir=output_dir,
            allowed_roots=allowed_roots,
            ffmpeg=ffmpeg,
            relative_paths=relative_paths,
            max_lat_override=max_lat_override,
            sampler_runner=sampler_runner,
            tab=tab,
            clip_name=clip_name,
        )
    state = extend.load_checkpoint(job.source_path)
    spec = job.spec
    courtesy_offload_sam3()

    repaired_v = state.video_latent.detach().cpu().float().clone()
    src_a = state.audio_latent.detach().cpu().float().clone() if state.audio_latent is not None else None
    state.video_latent = None
    state.audio_latent = None
    total_lat_t = int(repaired_v.shape[2])
    lat_h = int(repaired_v.shape[3])
    lat_w = int(repaired_v.shape[4])

    latent_mask = compile_latent_mask_from_keyframes(
        spec.keyframes_b64,
        state.frames,
        state.width,
        state.height,
        total_lat_t,
        lat_h,
        lat_w,
        in_frame=spec.in_frame,
        out_frame=spec.out_frame,
        grow_px=spec.grow_px,
        feather_px=spec.feather_px,
        temporal_fade=spec.temporal_fade,
        invert=spec.invert,
    )
    windows = _plan_repair_windows(
        latent_mask, total_lat_t, state.width, state.height, max_lat_override=max_lat_override
    )

    runner = sampler_runner or _run_masked_spot_repair_segment
    seed = int(getattr(p, "seeds", [state.seed])[0]) if p is not None else int(state.seed)

    saved_first = getattr(engine, "first_frame", None) if engine is not None else None
    saved_last = getattr(engine, "last_frame", None) if engine is not None else None
    saved_guide_latents = getattr(engine, "guide_latents", None) if engine is not None else None
    has_guide = engine is not None and hasattr(engine, "guide")
    saved_guide = getattr(engine, "guide", None) if has_guide else None
    has_controls = engine is not None and hasattr(engine, "controls")
    saved_controls = getattr(engine, "controls", None) if has_controls else None
    try:
        if engine is not None:
            if hasattr(engine, "first_frame"):
                engine.first_frame = None
            if hasattr(engine, "last_frame"):
                engine.last_frame = None
            if hasattr(engine, "guide_latents"):
                engine.guide_latents = None
            if has_guide:
                engine.guide = None
            if has_controls:
                engine.controls = []
        for start_lat, end_lat in windows:
            seg_v = repaired_v[:, :, start_lat:end_lat].clone()
            seg_m = latent_mask[:, :, start_lat:end_lat].clone()
            seg_a = _slice_audio_for_latent_span(src_a, start_lat, end_lat, total_lat_t)
            refined_v = runner(
                seg_v,
                seg_m,
                seg_a,
                p=p,
                engine=engine,
                spec=spec,
                width=state.width,
                height=state.height,
                seed=seed,
                cur_c=cur_c,
                cur_uc=cur_uc,
                image_cond=image_cond,
                setup_attention_fn=setup_attention_fn,
                reserve_video_fn=reserve_video_fn,
                reserve_low_rank_fn=reserve_low_rank_fn,
                init_dev=init_dev,
                init_dtype=init_dtype,
            )
            refined_cpu = refined_v.detach().cpu().float()
            blended = seg_m * refined_cpu + (1.0 - seg_m) * seg_v
            # Guarantee bit-exact identity wherever seg_m == 0.
            out_seg = torch.where(seg_m > 0, blended, seg_v)
            repaired_v[:, :, start_lat:end_lat] = out_seg
            seg_v = seg_m = seg_a = refined_v = refined_cpu = blended = out_seg = None
    finally:
        if engine is not None:
            if hasattr(engine, "first_frame"):
                engine.first_frame = saved_first
            if hasattr(engine, "last_frame"):
                engine.last_frame = saved_last
            if hasattr(engine, "guide_latents"):
                engine.guide_latents = saved_guide_latents
            if has_guide:
                engine.guide = saved_guide
            if has_controls:
                engine.controls = saved_controls

    saved_ckpt, out_mp4 = _save_repaired_checkpoint(
        job,
        state,
        repaired_v,
        src_a,
        tag="repair",
        seed=seed,
        p=p,
        output_dir=output_dir,
        allowed_roots=allowed_roots,
        relative_paths=relative_paths,
        tab=tab,
        clip_name=clip_name,
    )
    return repaired_v, src_a, saved_ckpt, out_mp4


def install_repair_sampler(
    p,
    request,
    job: ArmedSpotRepairJob,
    engine,
    *,
    setup_attention_fn,
    reserve_video_fn,
    reserve_low_rank_fn=None,
    allowed_roots=(),
    ffmpeg: str = "",
    relative_paths: bool = True,
    tab: str | None = None,
) -> None:
    """Wrap Forge's sampler so an armed `repair` job skips full generation and runs localized repair."""
    from . import sampler_hooks
    from .run_state import ensure_run_state

    sampler = getattr(p, "sampler", None)
    if sampler is None:
        raise H3Error("Spot-Repair could not access Forge's sampler.")
    sr_state = ensure_run_state(p).spot_repair

    def _handler(name, _orig, restore_all, *args, **kwargs):
        restore_all()
        if sr_state.sampler_restore is restore_all:
            sr_state.sampler_restore = None
        is_img2img = name == "sample_img2img"
        if is_img2img:
            cur_c = args[3] if len(args) > 3 else kwargs.get("conditioning")
            cur_uc = args[4] if len(args) > 4 else kwargs.get("unconditional_conditioning")
            image_cond = kwargs.get("image_conditioning")
            init_ref = args[2] if len(args) > 2 else kwargs.get("noise")
        else:
            cur_c = args[2] if len(args) > 2 else kwargs.get("conditioning")
            cur_uc = args[3] if len(args) > 3 else kwargs.get("unconditional_conditioning")
            image_cond = kwargs.get("image_conditioning")
            init_ref = args[1] if len(args) > 1 else kwargs.get("x")
        init_dev = getattr(init_ref, "device", torch.device("cpu"))
        init_dtype = getattr(init_ref, "dtype", torch.float32)

        repaired_v, src_a, saved_ckpt, _out_mp4 = run_spot_repair(
            job,
            p=p,
            engine=engine,
            cur_c=cur_c,
            cur_uc=cur_uc,
            image_cond=image_cond,
            setup_attention_fn=setup_attention_fn,
            reserve_video_fn=reserve_video_fn,
            reserve_low_rank_fn=reserve_low_rank_fn,
            init_dev=init_dev,
            init_dtype=init_dtype,
            allowed_roots=allowed_roots,
            ffmpeg=ffmpeg,
            relative_paths=relative_paths,
            tab=tab,
        )
        sr_state.saved_checkpoint = saved_ckpt
        p.extra_generation_params[INFOTEXT] = job_summary(job)
        engine.prepare(job.frames, job.width, job.height, int(p.seeds[0]))
        audio_scaled = video_hires._prepare_refine_audio(
            engine,
            src_a,
            repaired_v.dtype,
            keep_audio=(True if job.spec.mode == "audio_repair" else job.spec.pin_audio),
        )
        if job.spec.mode == "audio_repair":
            summary = extend.inspect_checkpoint(job.source_path)
            video_path, _note = extend.resolve_previous_video(summary, allowed_roots=allowed_roots)
            if video_path is None:
                video_path = extend.sibling_video_for(Path(job.source_path))
            if (
                video_path is not None
                and video_path.is_file()
                and extend._video_prefix_frames(summary) == 0
                and (summary.is_full or summary.total_frames == summary.frames)
            ):
                sr_state.remux_source_mp4 = str(video_path)
                engine.generation.skip_video_decode = True
                engine.generation.skip_audio_decode = False
        return engine.generation.shapes.pack(repaired_v, audio_scaled).to(device=init_dev, dtype=init_dtype)

    restore_all, originals = sampler_hooks.wrap_samplers(p, _handler, attrs=("sample", "sample_img2img"))
    if not originals:
        raise H3Error("Spot-Repair could not hook Forge's sampler.")
    sr_state.sampler_restore = restore_all


# ---------------------------------------------------------------------------
# Atomic mask MP4 exporter (FFmpeg primary, PyAV fallback)
# ---------------------------------------------------------------------------


def _find_ffmpeg_exe(ffmpeg: str = "") -> str:
    if ffmpeg and os.path.isfile(ffmpeg):
        return ffmpeg
    return shutil.which("ffmpeg") or ""


class _MaskSequenceStream:
    """Lazy `[T, H, W]` uint8 mask frame producer that materializes at most one frame at a time."""

    def __init__(
        self,
        keyframes_map: dict | None,
        total_frames: int,
        width: int,
        height: int,
        *,
        in_frame: int,
        out_frame: int,
        grow_px: int = 0,
        feather_px: int = 0,
        temporal_fade: int = 0,
        invert: bool = False,
    ) -> None:
        self.total_frames = max(0, int(total_frames))
        self.height = max(1, int(height))
        self.width = max(1, int(width))
        self.shape = (self.total_frames, self.height, self.width)
        self.ndim = 3
        self._kwargs = {
            "keyframes_map": keyframes_map,
            "total_frames": self.total_frames,
            "width": self.width,
            "height": self.height,
            "in_frame": in_frame,
            "out_frame": out_frame,
            "grow_px": grow_px,
            "feather_px": feather_px,
            "temporal_fade": temporal_fade,
            "invert": invert,
        }

    def iter_uint8_frames(self):
        zeros_u8 = np.zeros((self.height, self.width), dtype=np.uint8)
        active_iter = iter_mask_frames(**self._kwargs)
        next_active = next(active_iter, None)
        last_src_ref: np.ndarray | None = None
        last_u8: np.ndarray | None = None
        for f in range(self.total_frames):
            if next_active is not None and next_active[0] == f:
                mask_hw = next_active[1]
                if mask_hw is last_src_ref and last_u8 is not None:
                    frame_u8 = last_u8
                else:
                    frame_u8 = _mask_hw_to_uint8(mask_hw)
                    last_src_ref = mask_hw
                    last_u8 = frame_u8
                next_active = next(active_iter, None)
                yield frame_u8
            else:
                yield zeros_u8


def _mask_hw_to_uint8(mask_hw: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask_hw)
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    f32 = arr.astype(np.float32, copy=True)
    np.clip(f32, 0.0, 1.0, out=f32)
    f32 *= 255.0
    np.rint(f32, out=f32)
    return np.ascontiguousarray(f32.astype(np.uint8))


def _iter_uint8_mask_frames(frames_source):
    if isinstance(frames_source, _MaskSequenceStream):
        yield from frames_source.iter_uint8_frames()
        return
    arr = np.asarray(frames_source)
    for i in range(arr.shape[0]):
        yield _mask_hw_to_uint8(arr[i])


def export_mask_video(
    pixel_masks_thw: np.ndarray | _MaskSequenceStream,
    output_path: str | Path,
    *,
    fps: int = DEFAULT_FPS,
    ffmpeg: str = "",
) -> str:
    """Atomically write `[T, H, W]` masks (`[0, 1]` float or uint8) as an H.264 MP4 via streaming gray pipe."""
    if isinstance(pixel_masks_thw, _MaskSequenceStream):
        t_count, h, w = pixel_masks_thw.shape
        if t_count == 0:
            raise H3Error("Mask video export requires a non-empty [T, H, W] array.")
        source = pixel_masks_thw
    else:
        arr = np.asarray(pixel_masks_thw)
        if arr.ndim != 3 or arr.shape[0] == 0:
            raise H3Error("Mask video export requires a non-empty [T, H, W] array.")
        _t_count, h, w = arr.shape
        source = arr
    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fps_val = max(1, int(fps or DEFAULT_FPS))

    fd, tmp_name = tempfile.mkstemp(prefix=".h3_mask_", suffix=".mp4", dir=str(out_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        ff_exe = _find_ffmpeg_exe(ffmpeg)
        if ff_exe:
            _write_mask_mp4_ffmpeg(source, tmp_path, w=w, h=h, fps=fps_val, ffmpeg=ff_exe)
        else:
            _write_mask_mp4_pyav(source, tmp_path, w=w, h=h, fps=fps_val)
        os.replace(tmp_path, out_path)
        return str(out_path)
    except H3Error:
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise H3Error(f"Failed to export mask MP4 ({exc.__class__.__name__}).") from exc


def _write_mask_mp4_ffmpeg(
    frames_u8: np.ndarray | _MaskSequenceStream,
    tmp_path: Path,
    *,
    w: int,
    h: int,
    fps: int,
    ffmpeg: str,
) -> None:
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{w}x{h}",
        "-pix_fmt",
        "gray",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
    ]
    if w % 2 or h % 2:
        # H.264 yuv420p requires even dimensions; pad by 1px only if odd.
        cmd += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
    cmd += [
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp_path),
    ]
    fd_log, log_name = tempfile.mkstemp(prefix=".h3_mask_log_", suffix=".txt", dir=str(tmp_path.parent))
    os.close(fd_log)
    log_path = Path(log_name)
    proc = None
    try:
        with open(log_path, "wb") as log_file:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=log_file,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            assert proc.stdin is not None
            try:
                for frame_u8 in _iter_uint8_mask_frames(frames_u8):
                    proc.stdin.write(memoryview(frame_u8).cast("B"))
                proc.stdin.close()
                proc.wait(timeout=600)
            except BrokenPipeError:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
                proc.wait(timeout=30)
            except BaseException:
                proc.kill()
                proc.wait()
                try:
                    proc.stdin.close()
                except OSError:
                    pass
                raise
    finally:
        log_path.unlink(missing_ok=True)
    if proc is None or proc.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size == 0:
        raise H3Error("FFmpeg failed to encode mask MP4.")


def _write_mask_mp4_pyav(
    frames_u8: np.ndarray | _MaskSequenceStream,
    tmp_path: Path,
    *,
    w: int,
    h: int,
    fps: int,
) -> None:
    try:
        import av
    except ImportError as exc:
        raise H3Error("Mask MP4 export requires FFmpeg or PyAV (`av`), neither of which is available.") from exc

    # H.264 yuv420p requires even dimensions; pad by 1px only if odd.
    enc_w = w + (w % 2)
    enc_h = h + (h % 2)
    with av.open(str(tmp_path), mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = enc_w
        stream.height = enc_h
        stream.pix_fmt = "yuv420p"
        for gray in _iter_uint8_mask_frames(frames_u8):
            if enc_w != w or enc_h != h:
                padded = np.zeros((enc_h, enc_w), dtype=np.uint8)
                padded[:h, :w] = gray
                gray = padded
            rgb = np.repeat(gray[..., None], 3, axis=-1)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


# ---------------------------------------------------------------------------
# Optional SAM3 integration (lazy, fail-silent, zero hard dependency)
# ---------------------------------------------------------------------------


def courtesy_offload_sam3() -> bool:
    """Ask optional `photobash_core` to offload SAM/LaMa weights if already loaded; fail-silent."""
    try:
        mod = sys.modules.get("photobash_core")
        offload_fn = getattr(mod, "courtesy_offload_vram", None) if mod is not None else None
        if not callable(offload_fn):
            utils_mod = sys.modules.get("photobash_core.utils")
            offload_fn = getattr(utils_mod, "courtesy_offload_vram", None) if utils_mod is not None else None
        if not callable(offload_fn):
            return False
        res = offload_fn()
        return bool(res)
    except Exception:
        return False


def _get_sam_backend_module(*, allow_import: bool = False):
    mod = sys.modules.get("photobash_core.sam_backend")
    if mod is not None:
        return mod
    if not allow_import:
        return None
    try:
        if importlib.util.find_spec("photobash_core.sam_backend") is None:
            return None
        return importlib.import_module("photobash_core.sam_backend")
    except Exception:
        return None


def sam3_capabilities() -> dict:
    """Probe optional SAM3 availability without loading weights or importing torch when absent."""
    sam_mod = _get_sam_backend_module(allow_import=False)
    sam_avail = False
    sam_text = False
    if sam_mod is not None:
        try:
            snap_fn = getattr(sam_mod, "get_status_snapshot", None)
            if callable(snap_fn):
                snap = snap_fn() or {}
                mode = str(snap.get("sam_mode", "none") or "none").lower()
                sam_avail = mode != "none"
                sam_text = bool(snap.get("sam_text_supported", False))
            elif callable(getattr(sam_mod, "segment", None)):
                sam_avail = True
                sam_text = True
        except Exception:
            sam_avail = False
            sam_text = False
    return {
        "sam3_available": sam_avail,
        "sam3_text_available": sam_text,
    }


def list_fun_controlnet_models() -> list[str]:
    """Return installed Fun ControlNet model names if Forge is loaded, else `[]`."""
    try:
        from . import integration

        return sorted(integration.control_models().keys())
    except Exception:
        return []


def capabilities() -> dict:
    """Combined capabilities response for `GET /h3/spot_repair/capabilities`."""
    caps = sam3_capabilities()
    return {
        "sam3_available": bool(caps["sam3_available"]),
        "sam3_text_available": bool(caps["sam3_text_available"]),
        "fun_controlnet_models": list_fun_controlnet_models(),
        "default_fps": DEFAULT_FPS,
    }


def _normalize_sam_points(
    points: list | None,
    labels: list[int] | None,
    width: int,
    height: int,
) -> tuple[list[list[float]] | None, list[int] | None]:
    """Convert dict/`[x,y]`/`[x,y,label]` points (normalized 0..1 or pixel coords) to pixel `(points, labels)`."""
    if not points:
        return None, None
    parsed_xy: list[tuple[float, float]] = []
    parsed_labels: list[int] = []
    for idx, pt in enumerate(points):
        lbl_default = 1
        if labels is not None and idx < len(labels):
            lbl_default = 1 if int(labels[idx]) else 0
        if isinstance(pt, dict):
            x_raw = pt.get("x")
            y_raw = pt.get("y")
            l_raw = pt.get("label", lbl_default)
        elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
            x_raw, y_raw = pt[0], pt[1]
            l_raw = pt[2] if len(pt) >= 3 else lbl_default
        else:
            raise H3Error("Each SAM3 point must be {x, y[, label]} or [x, y[, label]].")
        try:
            xf = float(x_raw)
            yf = float(y_raw)
            lf = 1 if int(round(float(l_raw))) > 0 else 0
        except (TypeError, ValueError) as exc:
            raise H3Error("Invalid numeric values in SAM3 points.") from exc
        if not (np.isfinite(xf) and np.isfinite(yf)):
            raise H3Error("SAM3 point coordinates must be finite.")
        parsed_xy.append((xf, yf))
        parsed_labels.append(lf)

    max_x = max(1.0, float(width - 1))
    max_y = max(1.0, float(height - 1))
    is_norm = all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in parsed_xy)
    out_pts: list[list[float]] = []
    for x, y in parsed_xy:
        px = x * width if is_norm else x
        py = y * height if is_norm else y
        out_pts.append([float(max(0.0, min(max_x, px))), float(max(0.0, min(max_y, py)))])
    return out_pts, parsed_labels


def _normalize_sam_box(box: list | None, width: int, height: int) -> list[float] | None:
    """Convert normalized `0..1` or pixel `[x1, y1, x2, y2]` box to clamped pixel coordinates."""
    if not box:
        return None
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise H3Error("SAM3 box must contain 4 coordinates [x1, y1, x2, y2].")
    try:
        vals = [float(v) for v in box]
    except (TypeError, ValueError) as exc:
        raise H3Error("Invalid numeric values in SAM3 box.") from exc
    if not all(np.isfinite(v) for v in vals):
        raise H3Error("SAM3 box coordinates must be finite.")
    is_norm = all(0.0 <= v <= 1.0 for v in vals)
    x1, y1, x2, y2 = vals
    if is_norm:
        x1, x2 = x1 * width, x2 * width
        y1, y2 = y1 * height, y2 * height
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    max_x = max(1.0, float(width - 1))
    max_y = max(1.0, float(height - 1))
    return [
        float(max(0.0, min(max_x, x1))),
        float(max(0.0, min(max_y, y1))),
        float(max(0.0, min(max_x, x2))),
        float(max(0.0, min(max_y, y2))),
    ]


def _segment_accepts_labels(segment_fn) -> bool:
    try:
        sig = inspect.signature(segment_fn)
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if name == "labels" or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def segment_frame_with_sam3(
    image_rgb: np.ndarray,
    *,
    text: str | None = None,
    points: list | None = None,
    labels: list[int] | None = None,
    box: list | None = None,
    offload_after: bool = False,
) -> np.ndarray:
    """Run optional SAM3/SAM2.1 segmentation on an `[H, W, 3]` RGB image, returning `[H, W]` float32 `[0, 1]`."""
    sam_mod = _get_sam_backend_module(allow_import=True)
    seg_fn = getattr(sam_mod, "segment", None) if sam_mod is not None else None
    if not callable(seg_fn):
        raise SAM3UnavailableError("SAM3 segmentation extension is not available.")
    arr = np.asarray(image_rgb)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise H3Error("Expected RGB image [H, W, 3] for SAM3 segmentation.")
    rgb = arr[..., :3]
    if rgb.dtype != np.uint8:
        scale = 255.0 if float(rgb.max()) <= 1.0 else 1.0
        rgb = np.clip(rgb.astype(np.float32) * scale, 0.0, 255.0).round().astype(np.uint8)
    h, w = rgb.shape[:2]
    norm_pts, norm_labels = _normalize_sam_points(points, labels, w, h)
    norm_box = _normalize_sam_box(box, w, h)
    kwargs = {
        "text": (text.strip() if isinstance(text, str) and text.strip() else None),
        "points": norm_pts,
        "box": norm_box,
    }
    if norm_labels is not None and _segment_accepts_labels(seg_fn):
        kwargs["labels"] = norm_labels
    try:
        result = seg_fn(np.ascontiguousarray(rgb), **kwargs)
        mask = result[0] if isinstance(result, tuple) else result
        m = np.asarray(mask, dtype=np.float32)
        if m.ndim == 3:
            m = m[..., 0]
        if m.max() > 1.0:
            m = m / 255.0
        return np.clip(m, 0.0, 1.0).astype(np.float32, copy=False)
    except SAM3UnavailableError:
        raise
    except Exception as exc:
        if exc.__class__.__name__ == "SAMUnavailableError":
            raise SAM3UnavailableError("SAM3 weights or dependencies are unavailable.") from exc
        raise H3Error(f"SAM3 segmentation failed ({exc.__class__.__name__}).") from exc
    finally:
        if offload_after:
            courtesy_offload_sam3()


def _bbox_from_mask(mask_hw: np.ndarray, pad_frac: float = 0.08) -> list[float] | None:
    ys, xs = np.nonzero(mask_hw > 0.25)
    if ys.size == 0 or xs.size == 0:
        return None
    h, w = mask_hw.shape
    y1, y2 = int(ys.min()), int(ys.max())
    x1, x2 = int(xs.min()), int(xs.max())
    pad_y = max(4, int((y2 - y1 + 1) * pad_frac))
    pad_x = max(4, int((x2 - x1 + 1) * pad_frac))
    return [float(max(0, x1 - pad_x)), float(max(0, y1 - pad_y)), float(min(w - 1, x2 + pad_x)), float(min(h - 1, y2 + pad_y))]


def _pick_track_frames(in_frame: int, out_frame: int, step: int = 0) -> list[int]:
    lo = int(in_frame)
    hi = int(out_frame)
    if hi < lo:
        return []
    if hi == lo:
        return [lo]
    if step and int(step) > 0:
        cand = list(range(lo, hi + 1, int(step)))
        if cand[-1] != hi:
            cand.append(hi)
    else:
        cand = list(range(lo, hi + 1))
    if len(cand) <= MAX_SAM_TRACK_FRAMES:
        return cand
    idxs = np.linspace(0, len(cand) - 1, num=MAX_SAM_TRACK_FRAMES)
    out: list[int] = []
    for raw in idxs:
        f = cand[int(round(float(raw)))]
        if not out or out[-1] != f:
            out.append(f)
    if out[-1] != hi:
        out[-1] = hi
    return out


def track_range_with_sam3(
    path_or_file,
    *,
    in_frame: int,
    out_frame: int,
    text: str | None = None,
    seed_frame: int | None = None,
    seed_points: list | None = None,
    seed_box: list | None = None,
    step: int = 0,
    allowed_roots=(),
    ffmpeg: str = "",
    taesd_folder: str = "",
) -> tuple[dict[str, str], list[int], float]:
    """Sample up to 12 frames across `[in_frame, out_frame]`, track with SAM3, and ALWAYS offload in `finally`."""
    try:
        sam_mod = _get_sam_backend_module(allow_import=True)
        if sam_mod is None or not callable(getattr(sam_mod, "segment", None)):
            raise SAM3UnavailableError("SAM3 tracking extension is not available.")

        summary = extend.inspect_checkpoint(path_or_file)
        lo = max(0, min(summary.frames - 1, int(in_frame)))
        hi = max(lo, min(summary.frames - 1, int(out_frame)))
        sampled = _pick_track_frames(lo, hi, step=step)
        if not sampled:
            return {}, [], 0.0

        # Order starting from seed_frame if provided within sampled range.
        if seed_frame is not None:
            seed_clamped = max(lo, min(hi, int(seed_frame)))
            if seed_clamped not in sampled and len(sampled) < MAX_SAM_TRACK_FRAMES:
                sampled.append(seed_clamped)
                sampled.sort()
            pivot = min(range(len(sampled)), key=lambda idx: abs(sampled[idx] - seed_clamped))
        else:
            pivot = 0

        ordered_idx = [pivot] + list(range(pivot + 1, len(sampled))) + list(range(pivot - 1, -1, -1))
        keyframes_b64: dict[str, str] = {}
        coverages: list[float] = []
        last_box = _normalize_sam_box(list(seed_box), summary.width, summary.height) if seed_box else None
        has_text = bool(isinstance(text, str) and text.strip())

        for order_pos, s_idx in enumerate(ordered_idx):
            f_idx = sampled[s_idx]
            png_bytes = extract_single_frame_png(
                path_or_file, f_idx, allowed_roots=allowed_roots, ffmpeg=ffmpeg, taesd_folder=taesd_folder
            )
            with Image.open(io.BytesIO(png_bytes)) as img:
                rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
            pts = seed_points if (order_pos == 0 and seed_points) else None
            box = last_box if (order_pos == 0 or not has_text) else None
            if order_pos > 0 and pts is None and box is None and not has_text:
                box = last_box
            mask = segment_frame_with_sam3(rgb, text=text if has_text else None, points=pts, box=box)
            keyframes_b64[str(f_idx)] = encode_mask_b64(mask)
            coverages.append(float((mask > 0.25).mean() * 100.0))
            next_box = _bbox_from_mask(mask)
            if next_box is not None:
                last_box = next_box

        avg_cov = round(float(sum(coverages) / len(coverages)), 2) if coverages else 0.0
        return keyframes_b64, sampled, avg_cov
    finally:
        courtesy_offload_sam3()


# ---------------------------------------------------------------------------
# Single-frame PNG extraction & job preparation helpers
# ---------------------------------------------------------------------------


def _decode_mp4_frame_pyav(video_path: Path, frame_index: int) -> Image.Image | None:
    try:
        import av
    except ImportError:
        return None
    target = max(0, int(frame_index))
    try:
        with av.open(str(video_path), mode="r") as container:
            stream = next((s for s in container.streams if s.type == "video"), None)
            if stream is None:
                return None
            last_img = None
            for idx, frame in enumerate(container.decode(stream)):
                if idx == target:
                    return Image.fromarray(frame.to_ndarray(format="rgb24"), mode="RGB")
                last_img = frame
            if last_img is not None:
                return Image.fromarray(last_img.to_ndarray(format="rgb24"), mode="RGB")
    except Exception:
        return None
    return None


def extract_single_frame_png(
    path_or_file,
    frame: int,
    *,
    allowed_roots=(),
    ffmpeg: str = "",
    taesd_folder: str = "",
) -> bytes:
    """Decode a single frame from a latent's companion MP4 (FFmpeg/PyAV) or TAEH3 fallback as PNG bytes."""
    summary = extend.inspect_checkpoint(path_or_file)
    clamped = max(0, min(max(0, summary.frames - 1), int(frame)))
    img = extend.extract_latent_preview_frame(
        path_or_file,
        which="first",
        frame_index=clamped,
        allowed_roots=allowed_roots,
        ffmpeg=ffmpeg,
        taesd_folder=taesd_folder,
    )
    if img is None:
        ckpt = Path(str(path_or_file))
        video_path, _note = extend.resolve_previous_video(summary, allowed_roots=allowed_roots)
        if video_path is None:
            video_path = extend.sibling_video_for(ckpt)
        if video_path is not None and video_path.is_file():
            prefix = extend._video_prefix_frames(summary)
            img = _decode_mp4_frame_pyav(video_path, prefix + clamped)
            if img is not None and summary.width > 0 and summary.height > 0 and img.size != (summary.width, summary.height):
                img = img.resize((summary.width, summary.height), _resample_bilinear())
    if img is None:
        raise H3Error("Preview frame unavailable (no companion MP4 or TAEH3 decoder).")
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _filmstrip_tiles_from_pyav(
    video_path: Path,
    sampled: list[int],
    *,
    prefix: int = 0,
) -> list[Image.Image] | None:
    """Decode multiple frame indices from a companion MP4 in a single PyAV pass."""
    try:
        import av
    except Exception:
        return None
    if not sampled:
        return None
    wanted = sorted({max(0, int(prefix) + int(idx)) for idx in sampled})
    max_target = wanted[-1]
    wanted_set = set(wanted)
    captured: dict[int, Image.Image] = {}
    last_img: Image.Image | None = None
    try:
        with av.open(str(video_path)) as container:
            stream = next((s for s in container.streams if s.type == "video"), None)
            if stream is None:
                return None
            for idx, frame in enumerate(container.decode(stream)):
                if idx in wanted_set:
                    rgb = Image.fromarray(frame.to_ndarray(format="rgb24"), mode="RGB")
                    captured[idx] = rgb
                    last_img = rgb
                elif idx >= max_target:
                    break
                else:
                    last_img = frame
    except Exception:
        return None
    if not captured and last_img is None:
        return None
    fallback: Image.Image | None = None
    if not isinstance(last_img, Image.Image) and last_img is not None:
        try:
            fallback = Image.fromarray(last_img.to_ndarray(format="rgb24"), mode="RGB")
        except Exception:
            fallback = None
    elif isinstance(last_img, Image.Image):
        fallback = last_img
    tiles: list[Image.Image] = []
    for rel_idx in sampled:
        target = max(0, int(prefix) + int(rel_idx))
        img = captured.get(target)
        if img is None:
            img = fallback
        if img is None:
            return None
        tiles.append(img)
    return tiles


def extract_timeline_filmstrip(
    path_or_file,
    *,
    allowed_roots=(),
    ffmpeg: str = "",
    taesd_folder: str = "",
    num_tiles: int = 14,
    tile_height: int = 64,
) -> Image.Image | None:
    """Render a single-row linear horizontal timeline strip (`1 x N`, no text banners) for scrubbing.

    Uniformly samples frames from `0` to `total_frames - 1` so horizontal pixel position maps 1:1
    onto the `0%..100%` timeline track. Uses 3-tier extraction: (1) companion MP4 via FFmpeg,
    (2) companion MP4 via PyAV, (3) token-streaming TAEH3 decode from the latent.
    """
    from PIL import ImageOps

    summary = extend.inspect_checkpoint(path_or_file)
    total_frames = max(1, int(summary.frames))
    target_h = max(16, int(tile_height))
    count = 1 if total_frames == 1 else min(max(2, int(num_tiles)), total_frames)
    if count == 1:
        sampled = [0]
    else:
        sampled = [round(i * (total_frames - 1) / float(count - 1)) for i in range(count)]

    ckpt = Path(str(path_or_file))
    video_path, _note = extend.resolve_previous_video(summary, allowed_roots=allowed_roots)
    if video_path is None:
        video_path = extend.sibling_video_for(ckpt)
    prefix = extend._video_prefix_frames(summary)

    tiles = None
    if video_path is not None and video_path.is_file():
        tiles = extend._filmstrip_tiles_from_video(video_path, sampled, prefix=prefix, ffmpeg=ffmpeg)
        if tiles is None:
            tiles = _filmstrip_tiles_from_pyav(video_path, sampled, prefix=prefix)
    if tiles is None:
        tiles = extend._filmstrip_tiles_from_taeh3(ckpt, sampled, taesd_folder)
    if not tiles:
        return None

    first = tiles[0].convert("RGB")
    src_w = int(getattr(summary, "width", 0) or first.width or 16)
    src_h = int(getattr(summary, "height", 0) or first.height or 9)
    aspect = float(src_w) / float(max(1, src_h))
    tile_w = max(24, min(192, round(target_h * aspect)))
    sep = 1
    strip_w = len(tiles) * tile_w + max(0, len(tiles) - 1) * sep
    strip = Image.new("RGB", (strip_w, target_h), (11, 16, 24))
    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", _resample_bilinear())
    for idx, tile in enumerate(tiles):
        rgb = tile.convert("RGB")
        fitted = ImageOps.fit(rgb, (tile_w, target_h), method=resample)
        strip.paste(fitted, (idx * (tile_w + sep), 0))
    return strip


def inspect_latent_info(path_or_file, *, tab: str = "txt2img", allowed_roots=()) -> dict:
    """Return privacy-safe latent metadata and valid cut points (no raw host path)."""
    summary = extend.inspect_checkpoint(path_or_file)
    video_path, _note = extend.resolve_previous_video(summary, allowed_roots=allowed_roots)
    if video_path is None:
        video_path = extend.sibling_video_for(Path(str(path_or_file)))
    has_mp4 = bool(video_path is not None and video_path.is_file())
    has_audio = bool(getattr(summary, "has_audio", False))
    armed = get_armed_job(tab)
    return {
        "basename": Path(str(path_or_file)).name,
        "width": int(summary.width),
        "height": int(summary.height),
        "frames": int(summary.frames),
        "fps": DEFAULT_FPS,
        "valid_left_cuts": extend.valid_trim_frame_counts(summary.frames),
        "valid_right_starts": extend.valid_front_trim_starts(summary.frames),
        "has_mp4": has_mp4,
        "has_audio": has_audio,
        "armed_job": job_public_dict(armed),
    }


def prepare_repair_job(path_or_file, spec: SpotRepairSpec, *, tab: str) -> ArmedSpotRepairJob:
    """Validate and arm an in-place 3D latent spot-repair job."""
    summary = extend.inspect_checkpoint(path_or_file)
    area_pct = compute_mask_area_pct_from_keyframes(
        spec.keyframes_b64,
        summary.frames,
        summary.width,
        summary.height,
        in_frame=spec.in_frame,
        out_frame=spec.out_frame,
        grow_px=spec.grow_px,
        feather_px=spec.feather_px,
        temporal_fade=spec.temporal_fade,
        invert=spec.invert,
    )
    job = ArmedSpotRepairJob(
        tab=normalize_tab(tab),
        source_path=str(Path(str(path_or_file)).resolve()),
        spec=spec,
        basename=Path(str(path_or_file)).name,
        width=int(summary.width),
        height=int(summary.height),
        frames=int(summary.frames),
        area_pct=round(area_pct, 2),
    )
    return arm_job(tab, job)


def prepare_audio_repair_job(path_or_file, spec: SpotRepairSpec, *, tab: str) -> ArmedSpotRepairJob:
    """Validate and arm an audio-only segment repair job (no spatial mask needed)."""
    summary = extend.inspect_checkpoint(path_or_file)
    total_frames = max(1, int(summary.frames))
    if spec.in_frame < 0 or spec.out_frame < spec.in_frame or spec.out_frame >= total_frames:
        raise H3Error(
            f"Audio repair range [f{spec.in_frame}–f{spec.out_frame}] must lie within [0, {total_frames - 1}]."
        )
    full_clip = spec.in_frame == 0 and spec.out_frame >= total_frames - 1
    if not summary.has_audio and not full_clip:
        raise H3Error(
            "Source latent has no audio track for partial audio repair "
            "(select the full clip to generate new audio)."
        )
    spec.mode = "audio_repair"
    spec.keyframes_b64 = {}
    spec.pin_audio = False
    area_pct = round(100.0 * (spec.out_frame - spec.in_frame + 1) / float(total_frames), 2)
    job = ArmedSpotRepairJob(
        tab=normalize_tab(tab),
        source_path=str(Path(str(path_or_file)).resolve()),
        spec=spec,
        basename=Path(str(path_or_file)).name,
        width=int(summary.width),
        height=int(summary.height),
        frames=total_frames,
        area_pct=area_pct,
    )
    return arm_job(tab, job)


def prepare_bridge_bg_lock_job(
    path_or_file,
    spec: SpotRepairSpec,
    *,
    tab: str,
    allowed_roots=(),
    ffmpeg: str = "",
    output_dir: str | Path | None = None,
    relative_paths: bool = True,
) -> ArmedSpotRepairJob:
    """Excise `[in_frame, out_frame)` into Left/Right Bridge checkpoints and arm optional bg-lock job."""
    summary = extend.inspect_checkpoint(path_or_file)
    (left_ckpt, _left_mp4), (right_ckpt, _right_mp4) = extend.excise_checkpoint_middle(
        path_or_file,
        spec.in_frame,
        spec.out_frame,
        output_dir=output_dir,
        allowed_roots=allowed_roots,
        ffmpeg=ffmpeg,
        relative_paths=relative_paths,
    )
    area_pct = compute_mask_area_pct_from_keyframes(
        spec.keyframes_b64,
        summary.frames,
        summary.width,
        summary.height,
        in_frame=spec.in_frame,
        out_frame=spec.out_frame,
        grow_px=spec.grow_px,
        feather_px=spec.feather_px,
        temporal_fade=spec.temporal_fade,
        invert=spec.invert,
    )
    job = ArmedSpotRepairJob(
        tab=normalize_tab(tab),
        source_path=str(Path(str(path_or_file)).resolve()),
        spec=spec,
        basename=Path(str(path_or_file)).name,
        width=int(summary.width),
        height=int(summary.height),
        frames=int(summary.frames),
        area_pct=round(area_pct, 2),
        left_ckpt=str(left_ckpt),
        right_ckpt=str(right_ckpt),
    )
    return arm_job(tab, job)


def prepare_controlnet_job(
    path_or_file,
    spec: SpotRepairSpec,
    *,
    tab: str,
    allowed_roots=(),
    ffmpeg: str = "",
    output_dir: str | Path | None = None,
) -> ArmedSpotRepairJob:
    """Export mask MP4 for Fun ControlNet Union v2 inpainting and arm metadata job."""
    summary = extend.inspect_checkpoint(path_or_file)
    ckpt = Path(str(path_or_file)).resolve()
    area_pct = compute_mask_area_pct_from_keyframes(
        spec.keyframes_b64,
        summary.frames,
        summary.width,
        summary.height,
        in_frame=spec.in_frame,
        out_frame=spec.out_frame,
        grow_px=spec.grow_px,
        feather_px=spec.feather_px,
        temporal_fade=spec.temporal_fade,
        invert=spec.invert,
    )
    mask_stream = _MaskSequenceStream(
        spec.keyframes_b64,
        summary.frames,
        summary.width,
        summary.height,
        in_frame=spec.in_frame,
        out_frame=spec.out_frame,
        grow_px=spec.grow_px,
        feather_px=spec.feather_px,
        temporal_fade=spec.temporal_fade,
        invert=spec.invert,
    )

    video_path, _note = extend.resolve_previous_video(summary, allowed_roots=allowed_roots)
    if video_path is None:
        video_path = extend.sibling_video_for(ckpt)

    out_dir = Path(output_dir).resolve() if output_dir else ckpt.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = extend._trim_base_stem(ckpt, video_path)
    mask_ckpt, _ = extend._unique_tagged_paths(out_dir, stem, "mask", ".mp4")
    mask_mp4_path = out_dir / f"{mask_ckpt.stem}.mp4"
    exported_mask = export_mask_video(mask_stream, mask_mp4_path, fps=DEFAULT_FPS, ffmpeg=ffmpeg)

    models = list_fun_controlnet_models()
    chosen_model = models[0] if models else ""
    fallback_note = ""
    if not chosen_model:
        fallback_note = "No Fun ControlNet Union v2 model found; mask MP4 exported for manual ControlNet use."

    job = ArmedSpotRepairJob(
        tab=normalize_tab(tab),
        source_path=str(ckpt),
        spec=spec,
        basename=ckpt.name,
        width=int(summary.width),
        height=int(summary.height),
        frames=int(summary.frames),
        area_pct=round(area_pct, 2),
        mask_mp4=exported_mask,
        source_mp4=(str(video_path) if video_path is not None and video_path.is_file() else ""),
        control_model=chosen_model,
        fallback_note=fallback_note,
    )
    return arm_job(tab, job)
