"""2-stage video latent upscale + refine pipeline for MiniMax H3 ("Video Hires Fix").

Stage 1 drafts the full clip at a smaller spatial grid (0.5x or 0.6x of Width x Height,
keeping Width x Height as the final output resolution on both txt2img and img2img).
After Stage 1 sampling completes (without decoding pixels), LBH-123-AI's 3D temporal
latent upscaler enlarges the video latent to the full latent grid, Stage 1's audio
latent is pinned untouched, and Stage 2 runs a short Euler refine pass at full resolution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import detail, extend
from .contracts import FPS, H3Error
from .native.layout import time_shift_sigma

SCALE_OFF = "Off"
SCALE_HALF = "0.5x"
SCALE_06 = "0.6x"
SCALE_FROM_LATENT = "From latent"
SCALE_CHOICES = (SCALE_OFF, SCALE_HALF, SCALE_06, SCALE_FROM_LATENT)
SCALE_FACTORS = {SCALE_HALF: 0.5, SCALE_06: 0.6}

REFINER_CURRENT = "Current model / LoRA"
REFINER_REGEN_2K = "Open-H3 Regenerate 2K LoRA"
REFINER_CHOICES = (REFINER_CURRENT, REFINER_REGEN_2K)

DEFAULT_STEPS = 2
DEFAULT_STRENGTH_CURRENT = 0.55
DEFAULT_STRENGTH_REGEN_2K = 0.75
MIN_DRAFT_SIDE = 256
GRID_MULTIPLE = 32
MIN_STEPS = 1
MAX_STEPS = 12
MIN_STRENGTH = 0.05
MAX_STRENGTH = 0.98
# 24 GiB baseline token ceiling for Stage-2 refine (~73f @ 1920x1152, ~90f @ 1664x1152, ~192f @ 1280x768).
MAX_REFINE_VIDEO_TOKENS = 56_000
MIN_REFINE_VIDEO_TOKENS = 20_000
MAX_ADAPTIVE_REFINE_VIDEO_TOKENS = 256_000
# Throttle expensive full-clip .h3full.safetensors rewrites during multi-window loops; .h3cont stays per-window.
FULL_CHECKPOINT_INTERVAL = 4


def detect_total_vram_bytes(device=None) -> int | None:
    """Return total CUDA VRAM in bytes for `device` (or current device), or None off CUDA."""
    try:
        if not torch.cuda.is_available():
            return None
        dev = device if (isinstance(device, torch.device) and device.type == "cuda") else torch.cuda.current_device()
        return int(torch.cuda.get_device_properties(dev).total_memory)
    except Exception:
        return None


def refine_token_budget(vram_bytes: int | None = None) -> int:
    """Scale Stage-2 refine video-token budget to GPU VRAM (56k @ 24 GiB, 88k @ 32 GiB, 152k @ 48 GiB)."""
    if vram_bytes is None:
        vram_bytes = detect_total_vram_bytes()
    if vram_bytes is None or vram_bytes <= 0:
        return MAX_REFINE_VIDEO_TOKENS
    vram_gib = float(vram_bytes) / float(1024 ** 3)
    if vram_gib <= 24.0:
        tokens = int(round(MAX_REFINE_VIDEO_TOKENS - (24.0 - vram_gib) * 2_000))
    else:
        tokens = int(round(MAX_REFINE_VIDEO_TOKENS + (vram_gib - 24.0) * 4_000))
    return max(MIN_REFINE_VIDEO_TOKENS, min(MAX_ADAPTIVE_REFINE_VIDEO_TOKENS, tokens))


# Empirically measured non-DiT VRAM on Forge Neo + Windows (~1.75 GiB OS/DWM/CUDA + ~2.65 GiB Forge base/reserve).
RESIDENT_OVERHEAD_BYTES = int(4.4 * 1024 ** 3)
NON_VIDEO_SEQUENCE_TOKENS = 1300
_SPARSE_BYTES_PER_TOKEN = 64 * 1024
_SPARSE_FIXED_BYTES = 1024 * 1024 * 1024
_DENSE_BYTES_PER_TOKEN = 88 * 1024
_DENSE_FIXED_BYTES = 1280 * 1024 * 1024
_ASSUMED_DIT_BYTES = 15 * 1024 ** 3
MIN_MULTIDIFFUSION_STEPS = 6
PREFETCH_RESIDENT_DIT_BYTES = int(2.5 * 1024 ** 3)
PREFETCH_MAX_TOKENS_SPARSE = 110_000
PREFETCH_MAX_TOKENS_DENSE = 80_000


def detect_loaded_dit_bytes(engine=None) -> int | None:
    """Return the loaded H3 DiT weight size in bytes, or None if unavailable."""
    if engine is None:
        try:
            from modules import shared

            engine = getattr(shared, "sd_model", None)
        except Exception:
            return None
    unet = getattr(getattr(engine, "forge_objects", None), "unet", None)
    size_fn = getattr(unet, "model_size", None)
    if not callable(size_fn):
        return None
    try:
        size = int(size_fn())
    except Exception:
        return None
    return size if size > 0 else None


def resident_video_token_budget(
    vram_bytes: int | None = None,
    *,
    attention_mode: str | None = None,
    model_bytes: int | None = None,
    async_prefetch: bool = False,
) -> int:
    """Compute the largest video-token budget that keeps the loaded DiT resident (or prefetched) in VRAM."""
    vram = detect_total_vram_bytes() if vram_bytes is None else vram_bytes
    mbytes = detect_loaded_dit_bytes() if model_bytes is None else model_bytes
    if vram is None or vram <= 0:
        return refine_token_budget(vram)
    if async_prefetch:
        effective_dit = (
            min(int(mbytes), PREFETCH_RESIDENT_DIT_BYTES)
            if (mbytes is not None and mbytes > 0)
            else PREFETCH_RESIDENT_DIT_BYTES
        )
        overhead = min(RESIDENT_OVERHEAD_BYTES, int(vram * 0.22))
        avail_for_sampling = int(vram) - effective_dit - overhead
        mode = (attention_mode or "default").lower()
        is_sparse = "sparse" in mode or "veda" in mode
        bytes_per_tok = _SPARSE_BYTES_PER_TOKEN if is_sparse else _DENSE_BYTES_PER_TOKEN
        fixed_bytes = _SPARSE_FIXED_BYTES if is_sparse else _DENSE_FIXED_BYTES
        if avail_for_sampling <= fixed_bytes + 512 * 1024 * 1024:
            return refine_token_budget(vram)
        max_total_tok = (avail_for_sampling - fixed_bytes) // bytes_per_tok
        video_tok = max_total_tok - NON_VIDEO_SEQUENCE_TOKENS
        base_cap = PREFETCH_MAX_TOKENS_SPARSE if is_sparse else PREFETCH_MAX_TOKENS_DENSE
        if vram > 24 * 1024 ** 3:
            prefetch_cap = min(
                MAX_ADAPTIVE_REFINE_VIDEO_TOKENS,
                int(base_cap * (float(vram) / float(24 * 1024 ** 3))),
            )
        else:
            prefetch_cap = base_cap
        return max(MIN_REFINE_VIDEO_TOKENS, min(prefetch_cap, int(video_tok)))
    if mbytes is None or mbytes <= 0:
        if vram >= 20 * 1024 ** 3 and attention_mode is not None:
            mbytes = _ASSUMED_DIT_BYTES
        else:
            return refine_token_budget(vram)
    overhead = min(RESIDENT_OVERHEAD_BYTES, int(vram * 0.22))
    avail_for_sampling = int(vram) - int(mbytes) - overhead
    mode = (attention_mode or "default").lower()
    if "sparse" in mode or "veda" in mode:
        bytes_per_tok = _SPARSE_BYTES_PER_TOKEN
        fixed_bytes = _SPARSE_FIXED_BYTES
    else:
        bytes_per_tok = _DENSE_BYTES_PER_TOKEN
        fixed_bytes = _DENSE_FIXED_BYTES
    if avail_for_sampling <= fixed_bytes + 512 * 1024 * 1024:
        return refine_token_budget(vram)
    max_total_tok = (avail_for_sampling - fixed_bytes) // bytes_per_tok
    video_tok = max_total_tok - NON_VIDEO_SEQUENCE_TOKENS
    return max(MIN_REFINE_VIDEO_TOKENS, min(MAX_ADAPTIVE_REFINE_VIDEO_TOKENS, int(video_tok)))


FROM_LATENT_FACTOR_MIN = 1.0
FROM_LATENT_FACTOR_MAX = 4.0
FROM_LATENT_FACTOR_STEP = 0.05
FROM_LATENT_FACTOR_DEFAULT = 2.0

# Wan2GP "H3 Regenerate 2K 2 Phases" curve at video flow shift 12.
VIDEO_REGEN_SIGMAS = (0.909375, 0.857143, 0.666667)

INFOTEXT = "H3 2-Stage"
ATTN_INFOTEXT = "H3 Attention"


@dataclass(frozen=True)
class VideoHiresSettings:
    """Validated user settings for 2-stage video latent upscale + refine."""

    scale: str = SCALE_OFF
    refiner: str = REFINER_CURRENT
    steps: int = DEFAULT_STEPS
    strength: float = DEFAULT_STRENGTH_CURRENT
    keep_audio: bool = True
    source_latent: str = ""
    override_loras: bool = False

    @property
    def is_from_latent(self) -> bool:
        return self.scale == SCALE_FROM_LATENT

    @property
    def active(self) -> bool:
        return self.scale in SCALE_FACTORS or self.is_from_latent

    def label(self) -> str:
        ref = "regen2k" if self.refiner == REFINER_REGEN_2K else "current"
        return f"{self.scale}, {self.steps} steps @ {self.strength:g} ({ref})"


def default_strength_for(refiner: str) -> float:
    return DEFAULT_STRENGTH_REGEN_2K if refiner == REFINER_REGEN_2K else DEFAULT_STRENGTH_CURRENT


def parse_settings(values) -> VideoHiresSettings:
    """Parse UI/API 2-stage settings `(scale, refiner, steps, strength, keep_audio[, source_latent[, override_loras]])`."""
    padded = (list(values) + [None] * 7)[:7]
    (
        scale_raw,
        refiner_raw,
        steps_raw,
        strength_raw,
        keep_audio_raw,
        source_latent_raw,
        override_loras_raw,
    ) = padded
    scale = str(scale_raw or SCALE_OFF)
    if scale not in SCALE_CHOICES:
        scale = SCALE_OFF
    refiner = str(refiner_raw or REFINER_CURRENT)
    if refiner not in REFINER_CHOICES:
        refiner = REFINER_CURRENT
    try:
        steps = max(MIN_STEPS, min(MAX_STEPS, int(steps_raw if steps_raw not in (None, "") else DEFAULT_STEPS)))
    except (TypeError, ValueError):
        steps = DEFAULT_STEPS
    default_s = default_strength_for(refiner)
    try:
        strength = float(strength_raw if strength_raw not in (None, "") else default_s)
    except (TypeError, ValueError):
        strength = default_s
    strength = max(MIN_STRENGTH, min(MAX_STRENGTH, strength))
    keep_audio = True if keep_audio_raw is None else bool(keep_audio_raw)
    source_latent = extend.extract_file_path(source_latent_raw)
    override_loras = bool(override_loras_raw)
    return VideoHiresSettings(
        scale=scale,
        refiner=refiner,
        steps=steps,
        strength=strength,
        keep_audio=keep_audio,
        source_latent=source_latent,
        override_loras=override_loras,
    )


def draft_size(width: int, height: int, scale_label: str) -> tuple[int, int] | None:
    """Return `(draft_w, draft_h)` on the 32-pixel grid, or None when 2-stage is off or no smaller."""
    factor = SCALE_FACTORS.get(scale_label)
    if factor is None:
        return None
    w, h = int(width or 0), int(height or 0)
    if w <= 0 or h <= 0:
        return None

    def _snap(side: int) -> int:
        raw = int(round((side * factor) / GRID_MULTIPLE)) * GRID_MULTIPLE
        return max(MIN_DRAFT_SIDE, min(side - GRID_MULTIPLE, raw)) if side > MIN_DRAFT_SIDE else side

    dw, dh = _snap(w), _snap(h)
    if dw == w and dh == h:
        return None
    return dw, dh


def scaled_latent_size(
    source_w: int,
    source_h: int,
    factor: float,
    *,
    max_width: int | None = None,
    max_height: int | None = None,
) -> tuple[int, int] | None:
    """Return `(width, height)` scaled by `factor`, snapped to 32px and aspect-ratio-capped to slider maxes."""
    try:
        sw, sh = int(source_w or 0), int(source_h or 0)
        eff_factor = float(factor)
    except (TypeError, ValueError):
        return None
    if sw <= 0 or sh <= 0 or not math.isfinite(eff_factor) or eff_factor <= 0:
        return None
    if max_width is not None and max_width > 0 and sw * eff_factor > max_width:
        eff_factor = min(eff_factor, max_width / sw)
    if max_height is not None and max_height > 0 and sh * eff_factor > max_height:
        eff_factor = min(eff_factor, max_height / sh)

    def _snap(raw: float, limit: int | None) -> int:
        snapped = int(round(raw / GRID_MULTIPLE)) * GRID_MULTIPLE
        if limit is not None and limit > 0 and snapped > limit:
            snapped = (int(limit) // GRID_MULTIPLE) * GRID_MULTIPLE
        floor = (
            min(MIN_DRAFT_SIDE, (int(limit) // GRID_MULTIPLE) * GRID_MULTIPLE)
            if (limit is not None and limit > 0)
            else MIN_DRAFT_SIDE
        )
        return max(max(GRID_MULTIPLE, floor), snapped)

    return _snap(sw * eff_factor, max_width), _snap(sh * eff_factor, max_height)


def from_latent_target_size(
    source_latent,
    factor: float,
    *,
    max_width: int | None = None,
    max_height: int | None = None,
) -> tuple[int, int] | None:
    """Inspect a `.h3cont`/`.h3full` latent header and compute its scaled `(width, height)` target."""
    path = extend.extract_file_path(source_latent)
    if not path:
        return None
    try:
        summary = extend.inspect_checkpoint(path)
    except (H3Error, OSError):
        return None
    return scaled_latent_size(summary.width, summary.height, factor, max_width=max_width, max_height=max_height)


def _interpolate_curve(curve: tuple[float, ...], steps: int, start_sigma: float) -> tuple[float, ...]:
    return detail.interpolate_sigma_curve(curve, start_sigma, steps)


def pdd_block_count(pdd_heads: int) -> int:
    """Return trained PDD step count (8 for a 32-head bank of 4-step blocks), or 0 for non-PDD models."""
    heads = int(pdd_heads or 0)
    if heads <= 1:
        return 0
    if heads >= 16 and heads % 4 == 0:
        return heads // 4
    return heads


def build_stage2_sigmas(
    refiner: str,
    steps: int,
    strength: float,
    video_shift: float = 12.0,
    *,
    pdd_heads: int = 1,
) -> tuple[float, ...]:
    """Build strictly decreasing Stage-2 video sigmas (without trailing 0.0)."""
    n = max(MIN_STEPS, min(MAX_STEPS, int(steps)))
    start = max(MIN_STRENGTH, min(MAX_STRENGTH, float(strength)))
    if refiner == REFINER_REGEN_2K:
        sigmas = _interpolate_curve(VIDEO_REGEN_SIGMAS, n, start)
    elif (total_blocks := pdd_block_count(pdd_heads)):
        shift = float(video_shift) if video_shift and video_shift > 0 else 12.0
        k = max(1, min(n, total_blocks - 1))
        return tuple(
            float(time_shift_sigma((k - i) / total_blocks, 1.0, shift))
            for i in range(k)
        )
    else:
        shift = float(video_shift) if video_shift and video_shift > 0 else 12.0
        t_start = float(time_shift_sigma(start, shift, 1.0))
        sigmas = tuple(
            float(time_shift_sigma(t_start * (n - i) / n, 1.0, shift))
            for i in range(n)
        )
    # Guarantee strict monotonic decrease even under tight rounding.
    cleaned = [sigmas[0]]
    for val in sigmas[1:]:
        cleaned.append(min(val, cleaned[-1] * 0.9999))
    return tuple(cleaned)


def stage2_schedule_override(sigmas: tuple[float, ...]):
    """Return Forge's `sampler_noise_scheduler_override` delivering `(*sigmas, 0.0)` as the active tail."""
    return detail.tail_schedule_override(sigmas)


def stage2_single_step_override(sigma_cur: float, sigma_next: float):
    """Return Forge's `sampler_noise_scheduler_override` delivering `[sigma_cur, sigma_next]` as the active tail."""
    tail = [float(sigma_cur), float(sigma_next)]

    def override(n):
        count = int(n) + 1
        if count <= len(tail):
            return torch.tensor(tail[-count:], dtype=torch.float32)
        head = count - len(tail)
        start = tail[0]
        return torch.tensor([1.0 - (1.0 - start) * i / head for i in range(head)] + tail, dtype=torch.float32)

    return override


def can_use_multidiffusion(
    windows: list[LatentUpscaleWindow],
    *,
    max_lat: int | None = None,
    is_bridge: bool = False,
    steps: int | None = None,
) -> bool:
    """Return True when all windows can step together via overlapping MultiDiffusion."""
    if is_bridge or len(windows) <= 1:
        return False
    if steps is not None and int(steps) < MIN_MULTIDIFFUSION_STEPS:
        return False
    for i, win in enumerate(windows):
        length = int(win.end_lat) - int(win.start_lat)
        if length <= 0:
            return False
        if max_lat is not None and length > int(max_lat):
            return False
        if i > 0:
            prev = windows[i - 1]
            if int(win.start_lat) <= int(prev.start_lat):
                return False
            if int(prev.end_lat) <= int(win.start_lat) or int(win.end_lat) <= int(prev.end_lat):
                return False
    return True


def compute_window_blend_weights(
    windows: list[LatentUpscaleWindow],
    upscaled_offset: int,
    total_lat: int,
) -> list[torch.Tensor]:
    """Build raised-cosine temporal blend weights `[1, 1, L_i, 1, 1]` with exact partition of unity."""
    offset = int(upscaled_offset)
    count = len(windows)
    raw_weights: list[tuple[int, int, torch.Tensor]] = []
    span_len = max(1, int(total_lat))
    coverage = torch.zeros(span_len, dtype=torch.float32)
    for i, win in enumerate(windows):
        a = int(win.start_lat) - offset
        b = int(win.end_lat) - offset
        length = max(0, b - a)
        w = torch.ones(length, dtype=torch.float32)
        if i > 0 and length > 0:
            prev_b = int(windows[i - 1].end_lat) - offset
            ov_left = min(length, max(0, prev_b - a))
            if ov_left > 0:
                u = (torch.arange(ov_left, dtype=torch.float32) + 0.5) / float(ov_left)
                ramp = 0.5 - 0.5 * torch.cos(math.pi * u)
                w[:ov_left] = torch.minimum(w[:ov_left], ramp)
        if i < count - 1 and length > 0:
            next_a = int(windows[i + 1].start_lat) - offset
            ov_right = min(length, max(0, b - next_a))
            if ov_right > 0:
                u = (torch.arange(ov_right, dtype=torch.float32) + 0.5) / float(ov_right)
                ramp = 0.5 + 0.5 * torch.cos(math.pi * u)
                w[length - ov_right:] = torch.minimum(w[length - ov_right:], ramp)
        raw_weights.append((a, b, w))
        if length > 0:
            coverage[a:b] += w
    weights: list[torch.Tensor] = []
    for a, b, w in raw_weights:
        length = b - a
        if length > 0:
            w = w / coverage[a:b].clamp_min(1e-6)
        weights.append(w.view(1, 1, length, 1, 1))
    return weights


def resize_frame_tensor(frame: torch.Tensor | None, width: int, height: int) -> torch.Tensor | None:
    """Spatially resize an H3 keyframe/reference tensor `(1, H, W, 3)` in [0, 1] to `(1, height, width, 3)`."""
    if frame is None:
        return None
    if frame.shape[1] == height and frame.shape[2] == width:
        return frame
    chw = frame.movedim(-1, 1).float()
    resized = F.interpolate(chw, size=(height, width), mode="area" if height < frame.shape[1] else "bicubic",
                            align_corners=None if height < frame.shape[1] else False)
    return resized.clamp(0.0, 1.0).movedim(1, -1).to(device=frame.device, dtype=frame.dtype)


def downsample_guide_latents(guide_latents, target_h_lat: int, target_w_lat: int):
    """Spatially downsample continuation overlap video latents for Stage 1 while leaving audio untouched."""
    if guide_latents is None:
        return None

    def _resize_one(entry: dict) -> dict:
        out = dict(entry)
        video = entry.get("latent")
        if video is not None and (video.shape[-2] != target_h_lat or video.shape[-1] != target_w_lat):
            v = video.float()
            resized = F.interpolate(
                v, size=(v.shape[2], target_h_lat, target_w_lat), mode="trilinear", align_corners=False
            )
            out["latent"] = resized.to(dtype=video.dtype, device=video.device)
        return out

    if isinstance(guide_latents, (list, tuple)):
        return [_resize_one(item) for item in guide_latents]
    return _resize_one(guide_latents)


def estimate_draft_tokens(frames: int, draft_w: int, draft_h: int) -> int:
    """Approximate DiT token count for a Stage-1 draft (video + audio + ~1024 text)."""
    n_frames = max(1, int(frames))
    vt = extend.latent_frames(n_frames)
    vh = int(draft_h) // extend.SPATIAL
    vw = int(draft_w) // extend.SPATIAL
    video_tok = vt * ((vh + 1) // 2) * ((vw + 1) // 2)
    audio_tok = 2 * round(n_frames / FPS * extend.AUDIO_LATENTS_PER_SECOND)
    return video_tok + audio_tok + 1024


@dataclass(frozen=True)
class LatentUpscaleWindow:
    """One phase-aligned refine window sliced from a saved .h3cont / .h3full latent."""

    start_lat: int
    end_lat: int
    frames: int
    overlap_frames: int = 0
    prompt: str = ""
    seed: int = 0
    source_window_index: int = 0


def max_refine_latent_frames(
    target_w: int,
    target_h: int,
    token_budget: int | None = None,
    *,
    overlap_frames: int = 0,
    min_latent_frames: int = 12,
) -> int:
    """Maximum 5k + 2 latent frame length fitting within token_budget (including overlap guide tokens)."""
    budget = refine_token_budget() if token_budget is None else int(token_budget)
    w = max(32, int(target_w or 0))
    h = max(32, int(target_h or 0))
    tokens_per_lat = max(1, (h // 32) * (w // 32))
    ov_lat = extend.overlap_latent_t(overlap_frames) if overlap_frames > 0 else 0
    floor_lat = max(int(min_latent_frames), ov_lat + 10) if ov_lat > 0 else int(min_latent_frames)
    raw_t = max(floor_lat, budget // tokens_per_lat - ov_lat)
    k = max(2, (raw_t - 2) // 5)
    return 5 * k + 2


def _chunk_latent_span(start_lat: int, end_lat: int, max_lat: int, overlap_frames: int, *,
                       first_overlap_frames: int = 0, first_max_lat: int | None = None,
                       prompt: str = "", seed: int = 0,
                       source_window_index: int = 0) -> list[LatentUpscaleWindow]:
    """Split [start_lat, end_lat) into phase-aligned 5k + 2 windows (chunk 0 <= first_max_lat, rest <= max_lat)."""
    eff_first_max = int(first_max_lat) if first_max_lat is not None else int(max_lat)
    span = end_lat - start_lat
    if span <= eff_first_max:
        return [
            LatentUpscaleWindow(
                start_lat=start_lat,
                end_lat=end_lat,
                frames=extend.pixel_frames(span),
                overlap_frames=first_overlap_frames,
                prompt=prompt,
                seed=seed,
                source_window_index=source_window_index,
            )
        ]
    ov_lat = extend.overlap_latent_t(overlap_frames)
    if ov_lat >= max_lat:
        ov_lat = 7 if max_lat > 7 else 2
    chunks: list[LatentUpscaleWindow] = []
    pos = start_lat
    chunk_idx = 0
    while True:
        cap = eff_first_max if chunk_idx == 0 else max_lat
        chunk_end = min(end_lat, pos + cap)
        length = chunk_end - pos
        if length < 2 or (length - 2) % 5 != 0:
            # Clamp back onto 5k + 2 boundary.
            k = max(2, (length - 2) // 5)
            chunk_end = pos + 5 * k + 2
            length = chunk_end - pos
        chunks.append(
            LatentUpscaleWindow(
                start_lat=pos,
                end_lat=chunk_end,
                frames=extend.pixel_frames(length),
                overlap_frames=(
                    first_overlap_frames
                    if chunk_idx == 0
                    else extend.pixel_frames(chunks[-1].end_lat - pos)
                ),
                prompt=prompt,
                seed=seed + chunk_idx,
                source_window_index=source_window_index,
            )
        )
        if chunk_end >= end_lat:
            break
        next_pos = chunk_end - ov_lat
        if next_pos <= pos:
            next_pos = pos + 5
        pos = (next_pos // 5) * 5
        chunk_idx += 1
    return chunks


def _sanitize_stored_specs(specs, total_lat: int) -> list[dict]:
    """Drop subsumed/zero-progress/bad-phase specs and recompute overlaps (fixes already-saved trimmed files)."""
    total = int(total_lat)
    cleaned: list[dict] = []
    for item in specs or ():
        s_lat = int(item.get("start_lat", 0))
        e_lat = int(item.get("end_lat", 0))
        length = e_lat - s_lat
        if s_lat < 0 or e_lat > total or length < 2 or s_lat % 5 != 0 or (length - 2) % 5 != 0:
            continue
        while cleaned and s_lat <= int(cleaned[-1]["start_lat"]) and e_lat >= int(cleaned[-1]["end_lat"]):
            cleaned.pop()
        if cleaned and e_lat <= int(cleaned[-1]["end_lat"]):
            continue
        ov_frames = 0 if not cleaned else extend.pixel_frames(int(cleaned[-1]["end_lat"]) - s_lat)
        cleaned.append(
            extend.window_spec_entry(
                s_lat,
                e_lat,
                overlap_frames=ov_frames,
                prompt=str(item.get("prompt") or ""),
                seed=int(item.get("seed", 0) or 0),
            )
        )
    return cleaned


def _valid_stored_specs(specs, total_lat: int) -> bool:
    """Validate stored window_specs satisfy H3's 5k + 2 temporal phase alignment and strict overlap bounds."""
    if not specs:
        return False
    total = int(total_lat)
    if int(specs[0]["start_lat"]) != 0 or int(specs[-1]["end_lat"]) != total:
        return False
    prev_end = None
    prev_length = None
    for idx, item in enumerate(specs):
        s_lat = int(item["start_lat"])
        e_lat = int(item["end_lat"])
        length = e_lat - s_lat
        if s_lat < 0 or e_lat > total or s_lat % 5 != 0 or length < 2 or (length - 2) % 5 != 0:
            return False
        if idx > 0 and prev_end is not None and prev_length is not None:
            if e_lat <= prev_end:
                return False
            ov = prev_end - s_lat
            if ov < 2 or ov >= length or ov >= prev_length or (ov - 2) % 5 != 0:
                return False
        prev_end = e_lat
        prev_length = length
    return True


def _merge_adjacent_specs(raw_specs: list[dict], max_lat: int) -> list[dict]:
    """Merge contiguous/overlapping same-prompt specs when their combined span fits in max_lat."""
    if len(raw_specs) <= 1:
        return list(raw_specs)
    merged: list[dict] = []
    for nxt in raw_specs:
        if not merged:
            merged.append(dict(nxt))
            continue
        cur = merged[-1]
        cur_prompt = extend.strip_lora_tags(str(cur.get("prompt") or ""))
        nxt_prompt = extend.strip_lora_tags(str(nxt.get("prompt") or ""))
        cur_start = int(cur["start_lat"])
        cur_end = int(cur["end_lat"])
        nxt_start = int(nxt["start_lat"])
        nxt_end = int(nxt["end_lat"])
        combined_len = nxt_end - cur_start
        if (
            cur_prompt == nxt_prompt
            and nxt_start <= cur_end
            and nxt_end > cur_end
            and combined_len <= int(max_lat)
            and combined_len >= 2
            and (combined_len - 2) % 5 == 0
        ):
            cur["end_lat"] = nxt_end
            cur["frames"] = extend.pixel_frames(combined_len)
        else:
            merged.append(dict(nxt))
    return merged


def plan_latent_upscale_windows(
    source,
    target_w: int,
    target_h: int,
    *,
    overlap_frames: int = extend.DEFAULT_OVERLAP_FRAMES,
    token_budget: int | None = None,
    attention_mode: str | None = None,
    model_bytes: int | None = None,
    async_prefetch: bool = False,
) -> list[LatentUpscaleWindow]:
    """Plan phase-aligned Stage-2 refine windows for a ContinuationState or CheckpointSummary."""
    if hasattr(source, "video_latent"):
        total_lat = int(source.video_latent.shape[2])
        raw_specs = extend.source_window_specs(source)
    else:
        total_lat = extend.latent_frames(int(source.frames))
        raw_specs = list(getattr(source, "window_specs", ()) or ())

    raw_specs = _sanitize_stored_specs(raw_specs, total_lat)
    if not _valid_stored_specs(raw_specs, total_lat):
        raw_specs = [extend.window_spec_entry(0, total_lat, overlap_frames=0, prompt="", seed=source.seed)]

    use_resident = token_budget is None and (
        attention_mode is not None or model_bytes is not None or async_prefetch
    )
    if use_resident:
        eff_budget = resident_video_token_budget(
            attention_mode=attention_mode,
            model_bytes=model_bytes,
            async_prefetch=async_prefetch,
        )
        ov_floor = (extend.overlap_latent_t(overlap_frames) + 10) if overlap_frames > 0 else 12
        # Phase 2 pins overlap frames in-place inside the target video stream (no extra cond tokens).
        sub_max_lat = max_refine_latent_frames(
            target_w, target_h, eff_budget, overlap_frames=0, min_latent_frames=ov_floor
        )
    else:
        eff_budget = token_budget
        sub_max_lat = max_refine_latent_frames(target_w, target_h, token_budget)

    raw_specs = _merge_adjacent_specs(raw_specs, sub_max_lat)

    planned: list[LatentUpscaleWindow] = []
    for idx, spec in enumerate(raw_specs):
        s_lat = int(spec["start_lat"])
        e_lat = int(spec["end_lat"])
        if not planned:
            first_ov = 0
        else:
            prev_end = planned[-1].end_lat
            prev_len = planned[-1].end_lat - planned[-1].start_lat
            if e_lat <= prev_end:
                continue
            raw_ov_lat = prev_end - s_lat
            max_ov_lat = min(sub_max_lat, prev_len) - 5
            max_ov_lat = max(2, ((max_ov_lat - 2) // 5) * 5 + 2)
            if raw_ov_lat > max_ov_lat:
                s_lat = prev_end - max_ov_lat
            first_ov = extend.pixel_frames(prev_end - s_lat)
        if use_resident:
            first_floor = (extend.overlap_latent_t(first_ov) + 10) if first_ov > 0 else 12
            spec_first_max_lat = max_refine_latent_frames(
                target_w, target_h, eff_budget, overlap_frames=0, min_latent_frames=first_floor
            )
        else:
            spec_first_max_lat = sub_max_lat
        planned.extend(
            _chunk_latent_span(
                s_lat,
                e_lat,
                sub_max_lat,
                overlap_frames,
                first_overlap_frames=first_ov,
                first_max_lat=spec_first_max_lat,
                prompt=str(spec.get("prompt") or ""),
                seed=int(spec.get("seed", source.seed)),
                source_window_index=idx,
            )
        )
    return planned


def resolve_from_latent_prompts(
    main_prompt: str,
    windows: list[LatentUpscaleWindow],
    *,
    override_loras: bool = False,
) -> list[str]:
    """Resolve per-window prompts for From latent mode.

    Precedence:
      1. Inline `---` blocks override per original draft window when auto-chunking splits windows
         and `len(inline) <= num_source_windows`, else per planned sub-window (prompt-box LoRAs
         attach to Window 0 only).
      2. Empty prompt text (blank or LoRA-tags-only) restores stored per-window prompts;
         `override_loras=False` merges prompt-box LoRAs onto latent LoRAs, `True` uses prompt-box LoRAs only.
      3. Prompt text matching Window 0's stripped text (e.g. after ↙️) restores Windows 1+ with prompt-box LoRAs.
      4. Any other single prompt applies to all windows with prompt-box LoRAs on Window 0.

    Invariant: `<lora:...>` tags are attached to Window 0 ONLY because Forge parses/loads LoRAs once from
    `p.prompt` before sampling; Windows 1+ are encoded via `encode_window_conditioning`, which strips tags.
    """
    if not windows:
        return [main_prompt or ""]
    prompt_tags = extend.extract_lora_tags(main_prompt)
    prompt_text = extend.strip_lora_tags(main_prompt)

    inline = extend.split_inline_prompts(main_prompt)
    if len(inline) > 1:
        n_sources = max(w.source_window_index for w in windows) + 1
        use_source_idx = n_sources < len(windows) and len(inline) <= n_sources
        texts = [
            extend.strip_lora_tags(
                inline[min(w.source_window_index if use_source_idx else idx, len(inline) - 1)]
            )
            for idx, w in enumerate(windows)
        ]
        return [extend.prepend_lora_tags(prompt_tags, texts[0]), *texts[1:]]

    latent_tags = extend.extract_lora_tags(" ".join(w.prompt for w in windows if w.prompt))
    raw_stored_texts = [extend.strip_lora_tags(w.prompt) for w in windows]
    has_stored_text = any(raw_stored_texts)
    stored_texts: list[str] = []
    last = ""
    for text in raw_stored_texts:
        chosen = text or last
        stored_texts.append(chosen)
        if chosen:
            last = chosen

    if not prompt_text:
        active_tags = extend.merge_lora_tags(latent_tags, prompt_tags, override=override_loras)
        if has_stored_text:
            return [extend.prepend_lora_tags(active_tags, stored_texts[0]), *stored_texts[1:]]
        return [extend.prepend_lora_tags(active_tags, ""), *([""] * (len(windows) - 1))]

    if has_stored_text and raw_stored_texts[0] and prompt_text == raw_stored_texts[0]:
        return [extend.prepend_lora_tags(prompt_tags, stored_texts[0]), *stored_texts[1:]]

    return [extend.prepend_lora_tags(prompt_tags, prompt_text), *([prompt_text] * (len(windows) - 1))]


def _pad_or_trim_audio_latent(audio: torch.Tensor, target_t: int) -> torch.Tensor:
    """Trim or edge-pad a 4D stereo audio latent `[1, C, 2, T]` to exactly `target_t` steps."""
    if audio.shape[-1] > target_t:
        return audio[..., :target_t]
    if audio.shape[-1] < target_t:
        pad = target_t - audio.shape[-1]
        return torch.cat([audio, audio[..., -1:].expand(-1, -1, -1, pad)], dim=-1)
    return audio


def slice_source_audio_latent(audio_latent: torch.Tensor | None, start_lat: int,
                              win_frames: int) -> torch.Tensor | None:
    """Slice a window's stereo audio latent aligned to start_lat (5 latents = 17 px frames) and win_frames."""
    if audio_latent is None:
        return None
    # Each 5-latent temporal block covers 1+4+4+4+4 = 17 pixel frames (FRAME_PER_TOKEN).
    start_px = (int(start_lat) // 5) * 17
    start_at = round(start_px / FPS * extend.AUDIO_LATENTS_PER_SECOND)
    win_at = round(int(win_frames) / FPS * extend.AUDIO_LATENTS_PER_SECOND)
    if win_at <= 0:
        return None
    end_at = min(int(audio_latent.shape[-1]), start_at + win_at)
    sliced = audio_latent[:, :, :, start_at:end_at].detach().cpu().float()
    if sliced.shape[-1] == 0:
        return audio_latent[:, :, :, -1:].detach().cpu().float().repeat(1, 1, 1, win_at).contiguous()
    return _pad_or_trim_audio_latent(sliced, win_at).contiguous()


def _check_anchor_size_for_from_latent(slot_label: str, path: str, target_w: int, target_h: int,
                                       warnings: list[str]) -> None:
    if not path:
        return
    try:
        anchor = extend.inspect_checkpoint(path)
    except H3Error as exc:
        warnings.append(f"Invalid {slot_label} latent: {exc}")
        return
    if target_w > 0 and target_h > 0 and (anchor.width, anchor.height) != (target_w, target_h):
        warnings.append(
            f"{slot_label} latent ({anchor.width}×{anchor.height}) must match target size "
            f"{target_w}×{target_h} to pin a high-res seam; to upscale both windows together, "
            "load the combined `.h3full.safetensors` with Start anchor: None."
        )


def format_planned_windows_summary(windows: list[LatentUpscaleWindow], *, max_shown: int = 8) -> str:
    """Format compact time-range labels for planned From latent refine windows (empty for 0–1 windows)."""
    if len(windows) <= 1:
        return ""
    counts: dict[int, int] = {}
    for w in windows:
        counts[w.source_window_index] = counts.get(w.source_window_index, 0) + 1
    seen: dict[int, int] = {}
    entries: list[str] = []
    for w in windows:
        src = w.source_window_index
        sub = seen.get(src, 0)
        seen[src] = sub + 1
        if counts[src] == 1:
            label = f"W{src + 1}"
        else:
            suffix = chr(ord("a") + sub) if sub < 26 else f".{sub + 1}"
            label = f"W{src + 1}{suffix}"
        start_px = (int(w.start_lat) // 5) * 17
        end_px = start_px + int(w.frames)
        entries.append(f"{label} {start_px / FPS:.1f}–{end_px / FPS:.1f}s")
    if len(entries) > max_shown:
        entries = [*entries[: max(1, max_shown - 2)], "…", entries[-1]]
    if len(windows) > len(counts):
        return f"Split ({len(counts)}→{len(windows)}): {', '.join(entries)}"
    return f"Windows: {', '.join(entries)}"


def format_status_line(
    settings: VideoHiresSettings,
    frames: int,
    width: int,
    height: int,
    *,
    has_control: bool = False,
    has_guide: bool = False,
    regen_lora_found: bool | None = None,
    has_start_latent: bool = False,
    has_end_latent: bool = False,
    start_latent_path: str = "",
    end_latent_path: str = "",
    overlap_frames: int = extend.DEFAULT_OVERLAP_FRAMES,
    attention_mode: str | None = None,
    model_bytes: int | None = None,
    async_prefetch: bool = False,
) -> tuple[str, list[str]]:
    """Build compact status summary and warnings for the prompt bar."""
    parts: list[str] = []
    warnings: list[str] = []
    try:
        n_frames = max(1, int(frames or 1))
    except (TypeError, ValueError):
        n_frames = 1
    try:
        w, h = int(width or 0), int(height or 0)
    except (TypeError, ValueError):
        w, h = 0, 0
    if settings.is_from_latent:
        if not settings.source_latent:
            warnings.append("Select a `.h3full.safetensors` or `.h3cont.safetensors` file to upscale")
        else:
            try:
                summary = extend.inspect_checkpoint(settings.source_latent)
                planned = plan_latent_upscale_windows(
                    summary,
                    w,
                    h,
                    overlap_frames=overlap_frames,
                    attention_mode=attention_mode,
                    model_bytes=model_bytes,
                    async_prefetch=async_prefetch,
                )
                audio_label = "audio" if summary.has_audio else "silent"
                win_label = "1 window" if len(planned) == 1 else f"{len(planned)} windows"
                parts.append(
                    f"Source: {summary.width}×{summary.height}, {summary.frames}f "
                    f"({summary.frames / FPS:.1f}s, {win_label}, {audio_label}) → "
                    f"{settings.steps}-step refine @ {w}×{h}"
                )
                win_breakdown = format_planned_windows_summary(planned)
                if win_breakdown:
                    parts.append(win_breakdown)
                if w > 0 and h > 0 and (summary.width, summary.height) == (w, h):
                    parts.append("same size — will refine without spatial upscale")
            except H3Error as exc:
                warnings.append(str(exc))
        if settings.override_loras:
            parts.append("LoRAs: prompt only")
        if has_control:
            warnings.append("2-Stage is not compatible with Fun ControlNet")
        if has_guide:
            warnings.append("2-Stage is not compatible with Guide video/audio")
        if has_start_latent:
            _check_anchor_size_for_from_latent("Start", start_latent_path, w, h, warnings)
        if has_end_latent:
            _check_anchor_size_for_from_latent("End", end_latent_path, w, h, warnings)
        if settings.refiner == REFINER_REGEN_2K and regen_lora_found is False:
            warnings.append(f"Missing `{detail.LORA_STEM}.safetensors` (6.2 GB) in `models/Lora`")
        return " · ".join(parts), warnings
    if w > 0 and h > 0:
        parts.append(f"{n_frames}f ({n_frames / FPS:.1f}s) @ {w}×{h}")
    if not settings.active:
        if w > 0 and h > 0:
            tok = estimate_draft_tokens(n_frames, w, h)
            parts.append(f"~{tok / 1000:.1f}k tok")
        return " · ".join(parts), warnings
    dsize = draft_size(w, h, settings.scale)
    if dsize is None:
        warnings.append(f"2-Stage {settings.scale} skipped (resolution too small to shrink further)")
        return " · ".join(parts), warnings
    dw, dh = dsize
    draft_tok = estimate_draft_tokens(n_frames, dw, dh)
    full_tok = estimate_draft_tokens(n_frames, w, h)
    parts.append(f"Draft {dw}×{dh} ({draft_tok / 1000:.1f}k vs {full_tok / 1000:.1f}k tok) → {settings.steps}-step refine")
    if has_control:
        warnings.append("2-Stage is not compatible with Fun ControlNet")
    if has_guide:
        warnings.append("2-Stage is not compatible with Guide video/audio")
    if has_start_latent:
        parts.append("overlap auto-downsampled for Stage 1, exact full-res restored for Stage 2")
    if settings.refiner == REFINER_REGEN_2K and regen_lora_found is False:
        warnings.append(f"Missing `{detail.LORA_STEM}.safetensors` (6.2 GB) in `models/Lora`")
    return " · ".join(parts), warnings


def validate_request(settings: VideoHiresSettings, request, *, has_control: bool, has_guide: bool) -> tuple[int, int] | None:
    """Validate 2-stage video settings and return `(draft_w, draft_h)` or None if disabled/no-op."""
    if not settings.active or settings.is_from_latent:
        return None
    if request.output != "Video":
        return None
    if has_control:
        raise H3Error("2-Stage video upscale is not compatible with Fun ControlNet. Set 2-Stage to Off.")
    if has_guide:
        raise H3Error("2-Stage video upscale is not compatible with Guide video/audio. Set 2-Stage to Off.")
    return draft_size(request.width, request.height, settings.scale)


def validate_from_latent_request(
    settings: VideoHiresSettings,
    request,
    *,
    has_control: bool,
    has_guide: bool,
    overlap_frames: int = extend.DEFAULT_OVERLAP_FRAMES,
    attention_mode: str | None = None,
    model_bytes: int | None = None,
    async_prefetch: bool = False,
) -> tuple[extend.ContinuationState, list[LatentUpscaleWindow]]:
    """Validate `2-Stage: From latent`, load source checkpoint, and plan refine windows."""
    if has_control:
        raise H3Error("2-Stage From latent is not compatible with Fun ControlNet. Set 2-Stage to Off.")
    if has_guide:
        raise H3Error("2-Stage From latent is not compatible with Guide video/audio. Set 2-Stage to Off.")
    if not settings.source_latent:
        raise H3Error("2-Stage From latent requires a .h3full.safetensors or .h3cont.safetensors file.")
    source = extend.load_checkpoint(settings.source_latent)
    planned = plan_latent_upscale_windows(
        source,
        request.width,
        request.height,
        overlap_frames=overlap_frames,
        attention_mode=attention_mode,
        model_bytes=model_bytes,
        async_prefetch=async_prefetch,
    )
    return source, planned

