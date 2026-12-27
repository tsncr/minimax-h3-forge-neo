"""2-stage video latent upscale + refine pipeline for MiniMax H3 ("Video Hires Fix").

Stage 1 drafts the full clip at a smaller spatial grid (0.5x or 0.6x of Width x Height,
keeping Width x Height as the final output resolution on both txt2img and img2img).
After Stage 1 sampling completes (without decoding pixels), LBH-123-AI's 3D temporal
latent upscaler enlarges the video latent to the full latent grid, Stage 1's audio
latent is pinned untouched, and Stage 2 runs a short Euler refine pass at full resolution.
"""

from __future__ import annotations

import copy
import inspect
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from . import detail, extend
from .contracts import FPS, H3, H3_IMAGE, SAMPLE_RATE, H3Error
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
) -> int:
    """Compute the largest video-token budget that keeps the loaded DiT resident in VRAM."""
    vram = detect_total_vram_bytes() if vram_bytes is None else vram_bytes
    mbytes = detect_loaded_dit_bytes() if model_bytes is None else model_bytes
    if vram is None or vram <= 0:
        return refine_token_budget(vram)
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

    use_resident = token_budget is None and (attention_mode is not None or model_bytes is not None)
    if use_resident:
        eff_budget = resident_video_token_budget(attention_mode=attention_mode, model_bytes=model_bytes)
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
    )
    return source, planned


def prepare_stage1_state(engine, p, draft_w: int, draft_h: int):
    """Snapshot full-res keyframes/references/guides onto `p` and install draft-sized copies on `engine`."""
    saved = {
        "first_frame": engine.first_frame,
        "last_frame": engine.last_frame,
        "references": list(engine.references),
        "guide_latents": engine.guide_latents,
    }
    p.h3_video_hires_saved = saved
    engine.first_frame = resize_frame_tensor(saved["first_frame"], draft_w, draft_h)
    engine.last_frame = resize_frame_tensor(saved["last_frame"], draft_w, draft_h)
    if saved["references"]:
        scale_w = draft_w / max(1, p.width)
        scale_h = draft_h / max(1, p.height)
        engine.references = [
            resize_frame_tensor(
                ref,
                max(32, round(ref.shape[2] * scale_w / 16) * 16),
                max(32, round(ref.shape[1] * scale_h / 16) * 16),
            )
            for ref in saved["references"]
        ]
    if saved["guide_latents"] is not None:
        engine.guide_latents = downsample_guide_latents(saved["guide_latents"], draft_h // 16, draft_w // 16)
    return saved


def restore_full_res_state(engine, saved: dict) -> None:
    engine.first_frame = saved["first_frame"]
    engine.last_frame = saved["last_frame"]
    engine.references = list(saved["references"])
    engine.guide_latents = saved["guide_latents"]


def _extract_captured_conditioning(call: dict):
    from . import continuation_runner

    _is_i2i, _args, _kwargs, _x, cur_c, cur_uc, image_cond = continuation_runner.extract_captured_call(call)
    return cur_c, cur_uc, image_cond


def _upscale_or_copy(video_latent: torch.Tensor, target_h_lat: int, target_w_lat: int,
                     upscaler_path: str) -> torch.Tensor:
    """Upscale video_latent via LatentUpscaler3D, or return a float32 CPU copy if already at target size."""
    if video_latent.shape[-2] == target_h_lat and video_latent.shape[-1] == target_w_lat:
        return video_latent.detach().cpu().float().contiguous()
    from .native import oom_diag

    with oom_diag.phase("latent_upscale"):
        return detail.upscale_latent(video_latent, target_h_lat, target_w_lat, upscaler_path)


def _accepts_kwarg(fn, name: str) -> bool:
    """Return True when `fn` accepts keyword argument `name` (explicitly or via **kwargs)."""
    if not callable(fn):
        return False
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        or (
            param.name == name
            and param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        )
        for param in params
    )


def _end_sampling(patches_mod, *, evict_lora: bool = True) -> None:
    """Call `patches.end_sampling(evict_lora=...)`, tolerating older/mock signatures without `evict_lora`."""
    fn = getattr(patches_mod, "end_sampling", None)
    if not callable(fn):
        return
    if _accepts_kwarg(fn, "evict_lora"):
        fn(evict_lora=evict_lora)
    else:
        fn()


def _unload_upscaler() -> None:
    """Offload the cached LatentUpscaler3D patcher from VRAM before DiT Phase 2 loads."""
    patcher = detail._upscaler.get("patcher")
    if patcher is not None:
        try:
            from backend import memory_management

            loaded = getattr(memory_management, "current_loaded_models", None)
            if loaded is not None:
                for idx in range(len(loaded) - 1, -1, -1):
                    lm = loaded[idx]
                    if getattr(lm, "model", None) is patcher:
                        try:
                            lm.model_unload()
                        except Exception:
                            pass
                        try:
                            loaded.pop(idx)
                        except Exception:
                            pass
        except Exception:
            pass
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _build_persistent_refine_unet(engine, settings: VideoHiresSettings, base_unet, regen_lora: str | None):
    """Build (or select) the UNet patcher reused across all decoupled Phase-2 refine windows."""
    if settings.refiner == REFINER_REGEN_2K:
        if not regen_lora:
            raise detail.missing_lora()
        orig_unet = getattr(getattr(engine, "forge_objects_original", None), "unet", None)
        target = orig_unet if orig_unet is not None else (
            base_unet if base_unet is not None else getattr(getattr(engine, "forge_objects", None), "unet", None)
        )
        if target is None:
            return None
        patched, _count = detail.apply_lora_to_unet(target, regen_lora)
        return patched
    return base_unet if base_unet is not None else getattr(getattr(engine, "forge_objects", None), "unet", None)


def _preencode_window_prompts(
    p,
    engine,
    windows: list[LatentUpscaleWindow],
    prompts: list[str],
    cond_cache: dict[tuple[str, bool, bool], object],
    uc_cache: dict[tuple[str, bool, bool], object],
    *,
    start_idx: int,
    deferred_last,
    neg_prompt_text: str,
    use_cfg: bool,
) -> None:
    """Batch-encode all remaining unique window prompts in one text-encoder residency pass."""
    from . import continuation_runner
    from .native import oom_recovery

    missing_cond: list[tuple[str, bool, bool]] = []
    seen_c = set(cond_cache)
    missing_uc: list[tuple[str, bool, bool]] = []
    seen_uc = set(uc_cache)
    for j in range(start_idx, len(windows)):
        j_is_last = j == len(windows) - 1
        j_prompt_text = extend.strip_lora_tags(prompts[j])
        j_has_first = False
        j_has_last = deferred_last is not None if j_is_last else False
        ck = (j_prompt_text, j_has_first, j_has_last)
        if ck not in seen_c:
            seen_c.add(ck)
            missing_cond.append(ck)
        if use_cfg:
            uk = (neg_prompt_text, j_has_first, j_has_last)
            if uk not in seen_uc:
                seen_uc.add(uk)
                missing_uc.append(uk)
    if not missing_cond and not missing_uc:
        return
    saved_first = engine.first_frame
    saved_last = engine.last_frame
    try:
        for p_text, _w_first, w_last in missing_cond:
            engine.first_frame = None
            engine.last_frame = deferred_last if w_last else None
            cond_cache[(p_text, _w_first, w_last)] = oom_recovery.run_window_stage(
                "text_encode",
                lambda pt=p_text: continuation_runner.encode_window_conditioning(p, engine, pt, negative=False),
            )
        for n_text, _w_first, w_last in missing_uc:
            engine.first_frame = None
            engine.last_frame = deferred_last if w_last else None
            uc_cache[(n_text, _w_first, w_last)] = oom_recovery.run_window_stage(
                "text_encode",
                lambda nt=n_text: continuation_runner.encode_window_conditioning(p, engine, nt, negative=True),
            )
    finally:
        engine.first_frame = saved_first
        engine.last_frame = saved_last
    if len(missing_cond) > 1:
        print(
            f"[MiniMax H3] Pre-encoded {len(missing_cond)} unique prompt(s) for remaining windows "
            "(avoids reloading text encoder)"
        )


def _chunk_to_tchw(chunk: torch.Tensor) -> torch.Tensor:
    """Normalize an emitted VAE pixel chunk (`[1, 3, T, H, W]` or `[T, 3, H, W]`) to `[T, 3, H, W]` float32."""
    if chunk.ndim == 5:
        return chunk[0].float().movedim(1, 0)
    if chunk.ndim == 4:
        return chunk.float()
    raise H3Error(f"Unexpected VAE pixel chunk shape: {tuple(chunk.shape)}")


def _noop_mm():
    import types

    return types.SimpleNamespace(
        load_models_gpu=lambda *_a, **_k: None,
        load_model_gpu=lambda *_a, **_k: None,
        unload_all_models=lambda: None,
    )


def _truncate_holds(holds: list[int], max_dilated_frames: int) -> list[int]:
    """Return the longest prefix of `holds` whose dilated pixel frame count fits within `max_dilated_frames`."""
    budget = max(0, int(max_dilated_frames))
    out: list[int] = []
    acc = 0
    for h in holds:
        h_int = max(1, int(h))
        if acc + h_int > budget:
            break
        out.append(h_int)
        acc += h_int
    if not out and holds and budget > 0:
        out.append(budget)
    return out


def _is_desmear_only_same_size(
    settings: VideoHiresSettings,
    source_w: int,
    source_h: int,
    final_w: int,
    final_h: int,
    holds: list[int] | None,
) -> bool:
    """True when 1.0x De-Smear already repaired bursts at native size so redundant spatial re-noising should be skipped."""
    return bool(
        holds is not None
        and (int(source_w), int(source_h)) == (int(final_w), int(final_h))
        and settings.refiner != REFINER_REGEN_2K
    )


def _plan_dilated_windows(
    orig_windows: list[LatentUpscaleWindow],
    orig_prompts: list[str],
    holds: list[int],
    dilated_total_lat: int,
    target_w: int,
    target_h: int,
    *,
    overlap_frames: int = extend.DEFAULT_OVERLAP_FRAMES,
    attention_mode: str | None = None,
    model_bytes: int | None = None,
) -> tuple[list[LatentUpscaleWindow], list[str]]:
    """Re-plan phase-aligned Stage-2 refine windows over a full-clip De-Smear dilated latent."""
    from .temporal_desmear import LEGAL_STEP

    dil_total = int(dilated_total_lat)
    if attention_mode is not None or model_bytes is not None:
        eff_budget = resident_video_token_budget(attention_mode=attention_mode, model_bytes=model_bytes)
        sub_max_lat = max_refine_latent_frames(target_w, target_h, eff_budget, overlap_frames=overlap_frames)
    else:
        sub_max_lat = max_refine_latent_frames(target_w, target_h)

    prompts_list = list(orig_prompts) if orig_prompts else [""]
    first_tags = extend.extract_lora_tags(prompts_list[0])
    stripped = [extend.strip_lora_tags(pr) for pr in prompts_list]
    base_seed = int(orig_windows[0].seed) if orig_windows and orig_windows[0].seed else 0

    # Group contiguous original windows sharing the same stripped prompt.
    groups: list[tuple[int, int, str, int]] = []
    if len(set(stripped)) <= 1 or len(orig_windows) <= 1:
        groups.append((0, dil_total, stripped[0] if stripped else "", base_seed))
    else:
        raw_groups: list[tuple[int, int, str, int]] = []
        for idx, win in enumerate(orig_windows):
            pr = stripped[min(idx, len(stripped) - 1)]
            w_seed = int(win.seed) if win.seed else (base_seed + idx)
            if raw_groups and raw_groups[-1][2] == pr:
                ps, _pe, pp, psd = raw_groups[-1]
                raw_groups[-1] = (ps, int(win.end_lat), pp, psd)
            else:
                raw_groups.append((int(win.start_lat), int(win.end_lat), pr, w_seed))
        orig_offset = int(orig_windows[0].start_lat)
        prev_start = 0
        for g_idx, (gs, ge, g_prompt, g_seed) in enumerate(raw_groups):
            if g_idx == len(raw_groups) - 1:
                dil_end = dil_total
            else:
                end_px = min(len(holds), ((max(0, ge - orig_offset)) // 5) * LEGAL_STEP)
                dil_px = sum(holds[:end_px])
                dil_end = ((dil_px // LEGAL_STEP) * 5) + 2
                dil_end = max(prev_start + 7, min(dil_total - 5, dil_end))
            groups.append((prev_start, dil_end, g_prompt, g_seed))
            if g_idx < len(raw_groups) - 1:
                ov_lat = max(2, ((extend.latent_frames(overlap_frames) - 2) // 5) * 5 + 2)
                next_s = max(0, ((dil_end - ov_lat) // 5) * 5)
                if next_s <= prev_start:
                    next_s = prev_start + 5
                prev_start = next_s

    planned: list[LatentUpscaleWindow] = []
    out_prompts: list[str] = []
    for g_idx, (gs, ge, g_prompt, g_seed) in enumerate(groups):
        first_ov = 0 if not planned else extend.pixel_frames(planned[-1].end_lat - gs)
        chunks = _chunk_latent_span(
            gs, ge, sub_max_lat, overlap_frames,
            first_overlap_frames=first_ov,
            prompt=g_prompt,
            seed=g_seed,
            source_window_index=g_idx,
        )
        for ch in chunks:
            planned.append(ch)
            out_prompts.append(extend.prepend_lora_tags(first_tags, g_prompt) if not out_prompts else g_prompt)
    return planned, out_prompts


def _decode_decoupled_phase3(
    p,
    request,
    engine,
    full_video_latent: torch.Tensor,
    full_audio_latent: torch.Tensor | None,
    *,
    stream_output_path: str | Path | None = None,
    stream_ffmpeg: str = "",
    stream_infotext: str = "",
    stream_fps: int = FPS,
    was_interrupted: bool = False,
    hold_map: list[int] | None = None,
    fps_mult: int = 1,
):
    """Phase 3 of decoupled From latent: unload KModel once, single-pass Video VAE decode (+ streaming FFmpeg),
    and single-pass Audio VAE decode."""
    from . import continuation_runner, media, temporal_desmear
    from .native import oom_diag, oom_recovery
    from .native import progress as h3_progress

    try:
        from .native import patches as _patches
    except ImportError:
        _patches = None
    _end_sampling(_patches, evict_lora=True)
    try:
        from backend import memory_management as mm
    except ImportError:
        mm = None
    with oom_recovery.match_inference_mode(getattr(getattr(engine, "forge_objects", None), "unet", None)):
        oom_recovery.unload_all_models(mm=mm)

    video_vae = engine.forge_objects.vae
    vae_model = video_vae.first_stage_model
    vae_device = getattr(video_vae, "device", torch.device("cpu"))
    vae_dtype = getattr(video_vae, "vae_dtype", torch.float32)
    vae_patcher = getattr(video_vae, "patcher", None)
    vae_mm = mm if (mm is not None and vae_patcher is not None) else _noop_mm()

    eff_mult = max(1, int(fps_mult or 1))
    _, _, lat_t, h_lat, w_lat = full_video_latent.shape
    keep_indices: list[int] | None = None
    if hold_map:
        decoded_dilated_frames = extend.pixel_frames(int(lat_t))
        eff_holds = _truncate_holds(hold_map, decoded_dilated_frames)
        if eff_holds:
            keep_indices = temporal_desmear.hold_map_frame_indices(eff_holds, multiplier=eff_mult)
            if keep_indices and keep_indices[-1] >= decoded_dilated_frames:
                keep_indices = [i for i in keep_indices if i < decoded_dilated_frames]
    expected_frames = max(
        1,
        len(keep_indices) if keep_indices is not None else extend.pixel_frames(int(lat_t)) * eff_mult,
    )

    is_sol = False
    try:
        from .native import sol_vae as _sol_mod

        is_sol = isinstance(vae_model, _sol_mod.SolVideoVAE)
    except ImportError:
        pass

    try:
        from .native import engine as _eng_mod

        base_video_mem = (
            3 * 28 * (h_lat * 16) * (w_lat * 16) * 4 * 2
            + _eng_mod.VIDEO_DECODE_TILES
            + _eng_mod.VIDEO_DECODE_FIXED
        )
        audio_decode_mem = _eng_mod.AUDIO_DECODE_MEMORY
    except ImportError:
        base_video_mem = 3 * 28 * (h_lat * 16) * (w_lat * 16) * 4 * 2 + 1280 * 1024 * 1024 + 512 * 1024 * 1024
        audio_decode_mem = 320 * 1024 * 1024

    if is_sol and hasattr(vae_model, "decode_memory"):
        base_video_mem = max(base_video_mem, int(vae_model.decode_memory(full_video_latent.shape, vae_dtype)))

    accepts_keep = _accepts_kwarg(vae_model.decode, "keep_frame_indices")
    can_stream = (
        stream_output_path is not None
        and _accepts_kwarg(vae_model.decode, "emit_chunk")
        and not is_sol
        and (keep_indices is None or accepts_keep)
    )
    writer_cancelled = (lambda: False) if was_interrupted else continuation_runner.is_interrupted

    def _decode_audio_once():
        if not getattr(request, "include_audio", True):
            return None
        soundtrack = getattr(p, "h3_soundtrack", None)
        if soundtrack is not None:
            return soundtrack
        audio_vae = getattr(engine, "audio_vae", None)
        if full_audio_latent is None or audio_vae is None:
            return None
        a_patcher = getattr(audio_vae, "patcher", None)
        a_dev = getattr(audio_vae, "device", torch.device("cpu"))
        a_mm = mm if (mm is not None and a_patcher is not None) else _noop_mm()

        h3_progress.set_stage("Audio VAE decode")

        def _do_audio():
            with oom_diag.phase("audio_vae_decode"):
                audio_in = oom_recovery.move_for_current_mode(full_audio_latent, a_dev, torch.float32)
                return audio_vae.first_stage_model.decode(audio_in)

        with oom_recovery.match_inference_mode(audio_vae.first_stage_model):
            waveform = oom_recovery.run_vae_decode(
                "audio_vae_decode",
                a_patcher,
                audio_decode_mem,
                _do_audio,
                allow_tile_cap=False,
                mm=a_mm,
            )
        return continuation_runner.waveform_to_numpy(waveform[0].float().cpu())

    try:
        if can_stream:
            target_path = Path(stream_output_path)
            writer = None
            finalized = False
            preview_thumb = None
            written_frames = 0
            try:
                def _do_stream_decode():
                    nonlocal writer, preview_thumb, written_frames
                    # Abort any partially written attempt on OOM retry so zero frames are duplicated.
                    if writer is not None:
                        writer.abort()
                        writer = None
                    preview_thumb = None
                    written_frames = 0
                    h3_progress.update_phase_progress(
                        0, expected_frames, label=f"VAE decode 0/{expected_frames}f"
                    )
                    writer = media.StreamingVideoWriter(
                        fps=stream_fps,
                        ffmpeg=stream_ffmpeg,
                        scratch_parent=target_path.resolve().parent,
                        cancelled=writer_cancelled,
                    )

                    def _on_chunk(chunk):
                        nonlocal preview_thumb, written_frames
                        tchw = _chunk_to_tchw(chunk)
                        if tchw.shape[0] == 0:
                            return
                        if not bool(torch.isfinite(tchw.amax()) and torch.isfinite(tchw.amin())):
                            advice = " Start Forge Neo with --fp32-vae." if vae_dtype != torch.float32 else ""
                            raise H3Error(
                                f"The H3 video VAE produced NaN or Inf values: the video would come out black.{advice}"
                            )
                        if keep_indices is None and eff_mult > 1:
                            tchw = tchw.repeat_interleave(eff_mult, dim=0)
                        chunk_u8 = continuation_runner.frames_to_uint8(tchw)
                        if preview_thumb is None and len(chunk_u8) > 0:
                            preview_thumb = chunk_u8[:1].copy()
                        written_frames += writer.write_frames(chunk_u8)
                        h3_progress.update_phase_progress(
                            written_frames,
                            expected_frames,
                            label=f"VAE decode {written_frames}/{expected_frames}f",
                        )

                    with oom_diag.phase("video_vae_decode"):
                        video_in = oom_recovery.move_for_current_mode(full_video_latent, vae_device, vae_dtype)
                        if keep_indices is not None:
                            vae_model.decode(video_in, keep_frame_indices=keep_indices, emit_chunk=_on_chunk)
                        else:
                            vae_model.decode(video_in, emit_chunk=_on_chunk)

                with oom_recovery.match_inference_mode(vae_model):
                    oom_recovery.run_vae_decode(
                        "video_vae_decode",
                        vae_patcher,
                        base_video_mem,
                        _do_stream_decode,
                        allow_tile_cap=not is_sol,
                        mm=vae_mm,
                    )
                decoded_audio = _decode_audio_once()
                assert writer is not None
                out_path_str = writer.finalize(
                    target_path,
                    audio=decoded_audio,
                    sample_rate=SAMPLE_RATE,
                    metadata=stream_infotext,
                )
                finalized = True
                return preview_thumb, decoded_audio, Path(out_path_str), int(written_frames), True
            finally:
                if writer is not None and not finalized:
                    writer.abort()

        # Non-streaming single-pass decode (e.g. unit tests with stream_output_path=None, cont_source stitch, or SolVideoVAE).
        pass_keep_full = keep_indices is not None and accepts_keep
        h3_progress.set_stage("VAE decode")

        def _do_full_decode():
            with oom_diag.phase("video_vae_decode"):
                video_in = oom_recovery.move_for_current_mode(full_video_latent, vae_device, vae_dtype)
                if pass_keep_full:
                    return vae_model.decode(video_in, keep_frame_indices=keep_indices)
                return vae_model.decode(video_in)

        with oom_recovery.match_inference_mode(vae_model):
            pixels = oom_recovery.run_vae_decode(
                "video_vae_decode",
                vae_patcher,
                base_video_mem,
                _do_full_decode,
                allow_tile_cap=not is_sol,
                mm=vae_mm,
            )
        if not bool(torch.isfinite(pixels.amax()) and torch.isfinite(pixels.amin())):
            advice = " Start Forge Neo with --fp32-vae." if vae_dtype != torch.float32 else ""
            raise H3Error(f"The H3 video VAE produced NaN or Inf values: the video would come out black.{advice}")
        frames_tchw = pixels[0].float().cpu().movedim(1, 0)
        del pixels
        if keep_indices is not None and not pass_keep_full:
            valid_keep = [i for i in keep_indices if 0 <= i < frames_tchw.shape[0]]
            frames_tchw = frames_tchw[valid_keep].contiguous()
        elif keep_indices is None and eff_mult > 1:
            frames_tchw = frames_tchw.repeat_interleave(eff_mult, dim=0).contiguous()
        acc_frames = continuation_runner.frames_to_uint8(frames_tchw)
        del frames_tchw
        decoded_audio = _decode_audio_once()
        return acc_frames, decoded_audio, None, int(len(acc_frames)), False
    finally:
        h3_progress.set_stage(None)


def _select_refine_unet(engine, settings: VideoHiresSettings, base_unet) -> None:
    if settings.refiner == REFINER_REGEN_2K:
        orig_unet = getattr(getattr(engine, "forge_objects_original", None), "unet", None)
        if orig_unet is not None:
            engine.forge_objects.unet = orig_unet
        elif base_unet is not None:
            engine.forge_objects.unet = base_unet
    elif base_unet is not None:
        engine.forge_objects.unet = base_unet


def _prepare_refine_audio(engine, win_audio: torch.Tensor | None, dtype: torch.dtype,
                          keep_audio: bool) -> torch.Tensor:
    audio_shape = engine.generation.shapes.audio
    if win_audio is None or not win_audio.numel() or len(audio_shape) < 4 or audio_shape[-1] <= 0:
        return torch.zeros(audio_shape, dtype=dtype)
    audio = _pad_or_trim_audio_latent(win_audio.detach().cpu().float(), int(audio_shape[-1]))
    if keep_audio:
        engine.generation.pinned_audio = audio
    return (audio * engine.generation.audio_scale).to(dtype)


def _run_single_stage2_refine(
    p,
    engine,
    settings: VideoHiresSettings,
    *,
    upscaled_video: torch.Tensor,
    win_audio: torch.Tensor | None,
    frames: int,
    final_w: int,
    final_h: int,
    seed: int,
    regen_lora: str | None,
    base_unet,
    cur_c,
    cur_uc,
    image_cond,
    setup_attention_fn,
    reserve_video_fn,
    reserve_low_rank_fn=None,
    init_dev,
    init_dtype,
    prepare_engine: bool = True,
    shape=None,
    patched_unet=None,
    evict_lora_on_end: bool = True,
    unet_holder: list | None = None,
    pinned_prefix_lat: int = 0,
):
    """Run one Stage-2 Euler refine pass on an upscaled video latent (shared by 2-Stage & From latent)."""
    from modules import sd_samplers

    from . import continuation_runner
    from .native import patches
    from .native.veda import bridge as veda_bridge

    prev_unet = engine.forge_objects.unet
    prev_shift_v, prev_shift_a = engine.video_shift, engine.audio_shift
    video_mask: torch.Tensor | None = None
    try:
        if patched_unet is not None:
            engine.forge_objects.unet = patched_unet
        else:
            _select_refine_unet(engine, settings, base_unet)
        if prepare_engine:
            shape = engine.prepare(frames, final_w, final_h, seed)
        else:
            dm = getattr(getattr(engine.forge_objects.unet, "model", None), "diffusion_model", None)
            if dm is not None:
                dm.generation = engine.generation
            if shape is None:
                shape = (1, 1, engine.generation.shapes.video_size + (
                    math.prod(engine.generation.shapes.audio[1:])
                    if len(engine.generation.shapes.audio) >= 4 else 0
                ))

        p_s2 = copy.copy(p)
        if settings.refiner == REFINER_REGEN_2K:
            p_s2.cfg_scale = 1.0

        audio_scaled = _prepare_refine_audio(engine, win_audio, upscaled_video.dtype, settings.keep_audio)
        pin_prefix = int(pinned_prefix_lat or 0)
        if 0 < pin_prefix < int(upscaled_video.shape[2]):
            video_mask = torch.ones_like(upscaled_video[:, :1], dtype=torch.float32)
            video_mask[:, :, :pin_prefix] = 0.0
            engine.generation.pinned_video = upscaled_video.to(device=init_dev, dtype=init_dtype)
            engine.generation.video_denoise_mask = video_mask.to(device=init_dev, dtype=torch.float32)

        def _build_stage2_noise(raw_noise: torch.Tensor) -> torch.Tensor:
            if video_mask is None:
                return raw_noise
            # Keep pinned prefix frames bit-exact under Flow Matching CONST.noise_scaling.
            noise_v, noise_a = engine.generation.shapes.unpack(raw_noise[:1])
            mask_dev = video_mask.to(device=init_dev, dtype=init_dtype)
            pin_dev = upscaled_video.to(device=init_dev, dtype=init_dtype)
            masked_noise_v = torch.where(mask_dev > 0, noise_v, pin_dev)
            return engine.generation.shapes.pack(masked_noise_v, noise_a).to(device=init_dev, dtype=init_dtype)

        setup_attention_fn(p)
        if settings.refiner == REFINER_REGEN_2K and patched_unet is None:
            if not regen_lora:
                raise detail.missing_lora()
            detail.apply_lora(engine, regen_lora)
        if reserve_low_rank_fn is not None:
            reserve_low_rank_fn(p_s2)
        reserve_video_fn(p_s2)
        if unet_holder is not None:
            unet_holder[:] = [engine.forge_objects.unet]

        packed_init = engine.generation.shapes.pack(upscaled_video, audio_scaled)
        pdd_heads = engine.pdd_heads() if hasattr(engine, "pdd_heads") else 1
        sigmas = build_stage2_sigmas(
            settings.refiner, settings.steps, settings.strength, engine.video_shift, pdd_heads=pdd_heads
        )
        s2_steps = len(sigmas)

        p_s2.width = final_w
        p_s2.height = final_h
        p_s2.steps = s2_steps
        # 0.99 (not 1.0) ensures Forge's sample_img2img invokes stage2_schedule_override with tail len(sigmas) + 1.
        p_s2.denoising_strength = 0.99
        p_s2.sampler_name = "Euler"
        p_s2.sampler_noise_scheduler_override = stage2_schedule_override(sigmas)
        p_s2.seeds = [seed]
        p_s2.rng = continuation_runner.build_window_rng(p, shape, seed)
        stage2_noise = _build_stage2_noise(p_s2.rng.next().to(device=init_dev, dtype=init_dtype))
        packed_dev = packed_init.to(device=init_dev, dtype=init_dtype)
        p_s2.init_latent = packed_dev

        sampler = sd_samplers.create_sampler("Euler", engine)
        if settings.refiner == REFINER_CURRENT and pdd_block_count(pdd_heads):
            prefix = f"[MiniMax H3] 2-Stage refine (PDD {pdd_heads}-head, last {s2_steps} trained blocks):"
        else:
            prefix = "[MiniMax H3] 2-Stage refine:"
        audio_tag = " (audio pinned)" if (settings.keep_audio and getattr(engine.generation, "pinned_audio", None) is not None) else ""
        pin_tag = f" (prefix {pin_prefix} lat pinned)" if video_mask is not None else ""
        print(
            f"{prefix} {s2_steps} Euler steps at {final_w}x{final_h}, "
            f"sigmas {', '.join(f'{s:.4g}' for s in sigmas)}{audio_tag}{pin_tag}"
        )
        from .native import oom_diag, oom_recovery

        def _re_reserve(_attempt: int) -> None:
            nonlocal stage2_noise
            reserve_video_fn(p_s2)
            if unet_holder is not None:
                unet_holder[:] = [engine.forge_objects.unet]
            p_s2.rng = continuation_runner.build_window_rng(p, shape, seed)
            stage2_noise = _build_stage2_noise(p_s2.rng.next().to(device=init_dev, dtype=init_dtype))

        def _sample():
            if continuation_runner.is_interrupted():
                return None
            patches.begin_sampling()
            try:
                with oom_diag.phase("stage2_refine"):
                    return sampler.sample_img2img(
                        p_s2, packed_dev, stage2_noise, cur_c, cur_uc,
                        steps=s2_steps, image_conditioning=image_cond,
                    )
            finally:
                _end_sampling(patches, evict_lora=evict_lora_on_end)

        refined = oom_recovery.run_window_stage("stage2_refine", _sample, on_retry=_re_reserve)
        if continuation_runner.is_interrupted():
            return None
        return refined
    finally:
        if video_mask is not None and getattr(engine, "generation", None) is not None:
            engine.generation.pinned_video = None
            engine.generation.video_denoise_mask = None
        engine.forge_objects.unet = prev_unet
        engine.set_flow_shifts(prev_shift_v, prev_shift_a)
        veda_bridge.finish_if_active(engine.generation)
        # Keep pinned_audio on engine.generation until decode_first_stage finishes reading it.


def _refine_video_chunked(
    p,
    engine,
    settings: VideoHiresSettings,
    *,
    upscaled_video: torch.Tensor,
    win_audio: torch.Tensor | None,
    frames: int,
    final_w: int,
    final_h: int,
    seed: int,
    regen_lora: str | None,
    base_unet,
    cur_c,
    cur_uc,
    image_cond,
    setup_attention_fn,
    reserve_video_fn,
    reserve_low_rank_fn,
    init_dev,
    init_dtype,
    prepare_engine: bool = True,
    shape=None,
    patched_unet=None,
    evict_lora_on_end: bool = True,
    unet_holder: list | None = None,
    pinned_prefix_lat: int = 0,
):
    """Run `_run_single_stage2_refine`, auto-chunking when a dilated clip exceeds MAX_REFINE_VIDEO_TOKENS."""
    budget = resident_video_token_budget(attention_mode=getattr(p, "h3_attention_mode", None))
    max_lat = max_refine_latent_frames(final_w, final_h, token_budget=budget)
    lat_t = int(upscaled_video.shape[2])
    if lat_t <= max_lat:
        return _run_single_stage2_refine(
            p, engine, settings,
            upscaled_video=upscaled_video, win_audio=win_audio,
            frames=frames, final_w=final_w, final_h=final_h, seed=seed,
            regen_lora=regen_lora, base_unet=base_unet,
            cur_c=cur_c, cur_uc=cur_uc, image_cond=image_cond,
            setup_attention_fn=setup_attention_fn,
            reserve_video_fn=reserve_video_fn,
            reserve_low_rank_fn=reserve_low_rank_fn,
            init_dev=init_dev, init_dtype=init_dtype,
            prepare_engine=prepare_engine, shape=shape,
            patched_unet=patched_unet,
            evict_lora_on_end=evict_lora_on_end,
            unet_holder=unet_holder,
            pinned_prefix_lat=pinned_prefix_lat,
        )
    chunks = _chunk_latent_span(0, lat_t, max_lat, extend.DEFAULT_OVERLAP_FRAMES, seed=seed)
    saved_first, saved_last, saved_guide = engine.first_frame, engine.last_frame, engine.guide_latents
    has_pixel_guide = hasattr(engine, "guide")
    saved_pixel_guide = getattr(engine, "guide", None) if has_pixel_guide else None
    has_controls = hasattr(engine, "controls")
    saved_controls = getattr(engine, "controls", None) if has_controls else None
    acc_v = None
    cur_patched = patched_unet
    try:
        if has_pixel_guide:
            engine.guide = None
        if has_controls:
            engine.controls = []
        for idx, ch in enumerate(chunks):
            engine.first_frame = saved_first if idx == 0 else None
            engine.last_frame = saved_last if idx == len(chunks) - 1 else None
            sv = upscaled_video[:, :, ch.start_lat:ch.end_lat]
            ch_pin = 0
            if idx == 0:
                if 0 < int(pinned_prefix_lat or 0) < int(sv.shape[2]):
                    ch_pin = int(pinned_prefix_lat)
            elif acc_v is not None and ch.overlap_frames > 0:
                ch_ov_lat = extend.overlap_latent_t(ch.overlap_frames)
                if (
                    0 < ch_ov_lat < int(sv.shape[2])
                    and int(acc_v.shape[2]) >= ch_ov_lat
                    and acc_v.shape[3:] == sv.shape[3:]
                ):
                    sv = sv.clone()
                    sv[:, :, :ch_ov_lat] = acc_v[:, :, -ch_ov_lat:].to(device=sv.device, dtype=sv.dtype)
                    ch_pin = ch_ov_lat
            engine.guide_latents = saved_guide if (idx == 0 and ch_pin == 0) else None
            sa = slice_source_audio_latent(win_audio, ch.start_lat, ch.frames) if win_audio is not None else None
            chunk_holder: list = []
            ref = _run_single_stage2_refine(
                p, engine, settings,
                upscaled_video=sv, win_audio=sa,
                frames=ch.frames, final_w=final_w, final_h=final_h, seed=seed + idx,
                regen_lora=regen_lora, base_unet=base_unet,
                cur_c=cur_c, cur_uc=cur_uc, image_cond=image_cond,
                setup_attention_fn=setup_attention_fn,
                reserve_video_fn=reserve_video_fn,
                reserve_low_rank_fn=reserve_low_rank_fn,
                init_dev=init_dev, init_dtype=init_dtype,
                prepare_engine=True,
                patched_unet=cur_patched,
                evict_lora_on_end=(evict_lora_on_end if idx == len(chunks) - 1 else False),
                unet_holder=chunk_holder,
                pinned_prefix_lat=ch_pin,
            )
            if chunk_holder and cur_patched is not None:
                cur_patched = chunk_holder[0]
            if ref is None:
                return None
            rv, _ = engine.generation.shapes.unpack(ref[:1].float())
            rv_cpu = rv.detach().cpu().float()
            if acc_v is None:
                acc_v = rv_cpu
            else:
                acc_v, _ = extend.append_latent_window(acc_v, None, rv_cpu, None, overlap_frames=ch.overlap_frames)
    finally:
        if unet_holder is not None and cur_patched is not None:
            unet_holder[:] = [cur_patched]
        engine.first_frame = saved_first
        engine.last_frame = saved_last
        engine.guide_latents = saved_guide
        if has_pixel_guide:
            engine.guide = saved_pixel_guide
        if has_controls:
            engine.controls = saved_controls
    if acc_v is None:
        return None
    from .native.streams import Generation, stream_shapes

    gen = Generation(
        shapes=stream_shapes(frames, final_w, final_h, audio=getattr(engine, "variant", H3) != H3_IMAGE),
        seed=seed,
        audio_scale=engine.video_shift / engine.audio_shift,
    )
    engine.generation = gen
    dm = getattr(getattr(getattr(engine, "forge_objects", None), "unet", None), "model", None)
    dm = getattr(dm, "diffusion_model", None)
    if dm is not None:
        dm.generation = gen
    audio_out = _prepare_refine_audio(engine, win_audio, acc_v.dtype, keep_audio=(win_audio is not None))
    return gen.shapes.pack(acc_v, audio_out).to(device=init_dev, dtype=init_dtype)


def _apply_desmear_if_active(
    video: torch.Tensor,
    audio: torch.Tensor | None,
    *,
    desmear,
    desmear_model: str | None,
    p,
    engine,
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
) -> tuple[torch.Tensor, list[int] | None]:
    if desmear is None or not desmear.active or not desmear_model:
        return video, None
    from . import temporal_desmear

    return temporal_desmear.desmear_latent(
        video, audio,
        p=p, engine=engine, settings=desmear, model_path=desmear_model,
        width=width, height=height, seed=seed,
        cur_c=cur_c, cur_uc=cur_uc, image_cond=image_cond,
        setup_attention_fn=setup_attention_fn,
        reserve_video_fn=reserve_video_fn,
        reserve_low_rank_fn=reserve_low_rank_fn,
        init_dev=init_dev, init_dtype=init_dtype,
    )


def _reconfigure_from_latent_progress(engine, settings: VideoHiresSettings, n_windows: int, *, reset_job_no: bool = False) -> None:
    """Refresh Forge's job_count/total_tqdm after De-Smear replans From-latent windows."""
    from .native import progress as h3_progress

    n_win = max(1, int(n_windows))
    try:
        pdd_heads = engine.pdd_heads() if hasattr(engine, "pdd_heads") else 1
        s2_steps = len(
            build_stage2_sigmas(
                settings.refiner,
                settings.steps,
                settings.strength,
                getattr(engine, "video_shift", 7.0),
                pdd_heads=pdd_heads,
            )
        )
    except Exception:
        s2_steps = max(1, int(getattr(settings, "steps", 1) or 1))
    h3_progress.configure_jobs(n_win + 1, total_steps=n_win * max(1, s2_steps))
    if reset_job_no:
        h3_progress.advance_job(0)


def make_stage2_hook(
    p,
    request,
    settings: VideoHiresSettings,
    *,
    draft_w: int,
    draft_h: int,
    upscaler_path: str,
    regen_lora: str | None,
    seed: int,
    saved_state: dict,
    setup_attention_fn,
    reserve_video_fn,
    reserve_low_rank_fn=None,
    base_unet=None,
    cond_override: tuple | None = None,
    desmear=None,
    desmear_model: str | None = None,
):
    """Build the single-shot `engine.stage2_hook(engine, stage1_samples)` callback for Stage 2 refine."""

    def hook(engine, stage1_samples):
        from . import continuation_runner, temporal_desmear
        from .native import progress as h3_progress
        from .native.veda import bridge as veda_bridge

        if continuation_runner.is_interrupted():
            restore_full_res_state(engine, saved_state)
            return None

        stage1_gen = engine.generation
        if stage1_gen is None:
            restore_full_res_state(engine, saved_state)
            raise H3Error("2-Stage refine: Stage 1 generation state was lost.")

        if int(getattr(p, "h3_progress_jobs_per_window", 1) or 1) >= 2:
            h3_progress.advance_job()
        cur_stage = h3_progress.current_stage()
        refine_label = f"{cur_stage} · Refine" if cur_stage else "Stage 2 refine"

        draft_video, draft_audio = stage1_gen.shapes.unpack(stage1_samples[:1].float().cpu())
        draft_audio = draft_audio / stage1_gen.audio_scale
        orig_draft_audio = draft_audio

        if cond_override is not None:
            cur_c, cur_uc, image_cond = cond_override
        else:
            call = getattr(p, "h3_continuation_sample_call", None)
            if not call:
                raise H3Error("2-Stage refine could not capture Forge's conditioning from Stage 1.")
            cur_c, cur_uc, image_cond = _extract_captured_conditioning(call)

        veda_bridge.finish_if_active(stage1_gen)
        draft_video, holds = _apply_desmear_if_active(
            draft_video,
            orig_draft_audio if request.include_audio else None,
            desmear=desmear, desmear_model=desmear_model,
            p=p, engine=engine, width=draft_w, height=draft_h, seed=seed,
            cur_c=cur_c, cur_uc=cur_uc, image_cond=image_cond,
            setup_attention_fn=setup_attention_fn,
            reserve_video_fn=reserve_video_fn,
            reserve_low_rank_fn=reserve_low_rank_fn,
            init_dev=stage1_samples.device, init_dtype=stage1_samples.dtype,
        )

        final_w, final_h = request.width, request.height
        target_h_lat, target_w_lat = final_h // 16, final_w // 16
        print(
            f"[MiniMax H3] 2-Stage upscale: {draft_w}x{draft_h} -> {final_w}x{final_h} "
            f"({draft_video.shape[2]} latent frames)"
        )
        with h3_progress.stage(f"{cur_stage} · Upscaling" if cur_stage else "Upscaling latents"):
            upscaled_video = _upscale_or_copy(draft_video, target_h_lat, target_w_lat, upscaler_path)
        restore_full_res_state(engine, saved_state)

        refine_frames = sum(holds) if holds is not None else request.frames
        refine_audio = (
            temporal_desmear.stretch_audio_latent(
                orig_draft_audio, holds, round(refine_frames / FPS * extend.AUDIO_LATENTS_PER_SECOND)
            )
            if (holds is not None and request.include_audio)
            else orig_draft_audio
        )
        saved_guide = engine.guide_latents
        try:
            if holds is not None:
                engine.guide_latents = None
            with h3_progress.stage(refine_label):
                refined = _refine_video_chunked(
                    p, engine, settings,
                    upscaled_video=upscaled_video, win_audio=refine_audio,
                    frames=refine_frames, final_w=final_w, final_h=final_h, seed=seed,
                    regen_lora=regen_lora, base_unet=base_unet,
                    cur_c=cur_c, cur_uc=cur_uc, image_cond=image_cond,
                    setup_attention_fn=setup_attention_fn,
                    reserve_video_fn=reserve_video_fn,
                    reserve_low_rank_fn=reserve_low_rank_fn,
                    init_dev=stage1_samples.device, init_dtype=stage1_samples.dtype,
                    prepare_engine=True,
                )
        finally:
            engine.guide_latents = saved_guide

        if refined is not None:
            fps_mult = desmear.frame_multiplier if (desmear is not None and desmear.active and desmear_model) else 1
            if holds is not None:
                engine.generation.hold_map = holds
                engine.generation.pinned_audio = orig_draft_audio if request.include_audio else None
                engine.generation.skip_latent_capture = True
            if fps_mult > 1:
                engine.generation.output_fps_multiplier = fps_mult
        return refined

    return hook


def install_from_latent_sampler(
    p,
    request,
    settings: VideoHiresSettings,
    *,
    source_state: extend.ContinuationState,
    win0: LatentUpscaleWindow,
    upscaler_path: str,
    regen_lora: str | None,
    seed: int,
    setup_attention_fn,
    reserve_video_fn,
    reserve_low_rank_fn=None,
    base_unet=None,
    desmear=None,
    desmear_model: str | None = None,
) -> None:
    """Wrap Forge's sampler for Window 0 so Stage 1 is skipped and Stage 2 refines source_state directly."""
    sampler = getattr(p, "sampler", None)
    if sampler is None:
        raise H3Error("2-Stage From latent could not access Forge's sampler.")
    originals = {name: getattr(sampler, name) for name in ("sample", "sample_img2img") if hasattr(sampler, name)}
    if not originals:
        raise H3Error("2-Stage From latent could not hook Forge's sampler.")

    def _restore_all():
        for name, orig in originals.items():
            setattr(sampler, name, orig)

    def _make_wrapper(name):
        def wrapped(*args, **kwargs):
            from . import temporal_desmear
            from .native import progress as h3_progress

            _restore_all()
            call = {
                "kind": name, "fn": originals[name], "args": args, "kwargs": kwargs,
                "sampler": sampler, "restore": None, "restore_map": None,
            }
            p.h3_continuation_sample_call = call
            cur_c, cur_uc, image_cond = _extract_captured_conditioning(call)
            is_img2img = name == "sample_img2img"
            init_ref = (
                (args[2] if len(args) > 2 else kwargs.get("noise"))
                if is_img2img
                else (args[1] if len(args) > 1 else kwargs.get("x"))
            )
            if init_ref is None:
                init_ref = getattr(p, "modified_noise", None)
            if init_ref is None:
                raise H3Error("2-Stage From latent could not read device/dtype from Forge's sampler.")
            engine = p.sd_model
            final_w, final_h = request.width, request.height
            target_h_lat, target_w_lat = final_h // 16, final_w // 16
            cur_win0 = win0
            win_video = source_state.video_latent[:, :, cur_win0.start_lat:cur_win0.end_lat]
            win_audio = slice_source_audio_latent(source_state.audio_latent, cur_win0.start_lat, cur_win0.frames)
            orig_win_audio = win_audio

            vh_windows = list(getattr(p, "h3_video_hires_windows", None) or ())
            vh_prompts = list(getattr(p, "h3_video_hires_prompts", None) or ())
            decoupled = bool(getattr(p, "h3_video_hires_decoupled", False))
            desmear_active = bool(desmear is not None and desmear.active and desmear_model)
            fps_mult = desmear.frame_multiplier if desmear_active else 1
            holds = None
            dilated_replanned = False

            if not (decoupled and len(vh_windows) > 1):
                with h3_progress.stage("De-Smear"):
                    win_video, holds = _apply_desmear_if_active(
                        win_video,
                        orig_win_audio if request.include_audio else None,
                        desmear=desmear, desmear_model=desmear_model,
                        p=p, engine=engine, width=source_state.width, height=source_state.height, seed=seed,
                        cur_c=cur_c, cur_uc=cur_uc, image_cond=image_cond,
                        setup_attention_fn=setup_attention_fn,
                        reserve_video_fn=reserve_video_fn,
                        reserve_low_rank_fn=reserve_low_rank_fn,
                        init_dev=init_ref.device, init_dtype=init_ref.dtype,
                    )
                if _is_desmear_only_same_size(settings, source_state.width, source_state.height, final_w, final_h, holds):
                    print(
                        "[MiniMax H3] From latent 1.0x + De-Smear: motion bursts repaired; "
                        "skipping redundant same-size spatial refine"
                    )
                    temporal_desmear.prepare_hold_decode(
                        engine, holds, final_w, final_h, seed,
                        orig_video_latent=None,
                        orig_audio_latent=orig_win_audio,
                        include_audio=request.include_audio,
                        output_fps_multiplier=fps_mult,
                    )
                    engine.generation.skip_latent_capture = True
                    zeros_a = torch.zeros(engine.generation.shapes.audio, dtype=torch.float32)
                    return engine.generation.shapes.pack(win_video, zeros_a).to(
                        device=init_ref.device, dtype=init_ref.dtype
                    )

            patched_unet = None
            unet_holder: list | None = None
            orig_gen = getattr(engine, "generation", None)
            prev_skip_v = getattr(orig_gen, "skip_video_decode", False)
            prev_skip_a = getattr(orig_gen, "skip_audio_decode", False)

            def _cleanup_decoupled_window1() -> None:
                try:
                    from .native import patches as _patches
                except ImportError:
                    _patches = None
                _end_sampling(_patches, evict_lora=True)
                p.h3_video_hires_decoupled = False
                p.h3_video_hires_upscaled_source = None
                p.h3_video_hires_regen_unet = None
                p.h3_video_hires_cond_cache = None
                p.h3_video_hires_uc_cache = None
                p.h3_video_hires_desmear_holds = None
                p.h3_video_hires_desmear_only_latent = None
                p.h3_video_hires_desmear_orig_audio = None
                p.h3_video_hires_desmear_stretched_audio = None
                try:
                    detail.clear_lora_cache()
                except Exception:
                    pass

            try:
                if decoupled and len(vh_windows) > 1:
                    # Phase 0: Pre-encode remaining unique prompts while JointTextEncoder is still resident from Window 0.
                    if len(vh_prompts) == len(vh_windows):
                        prev_prompt_text = extend.strip_lora_tags(vh_prompts[0])
                        prev_has_first = engine.first_frame is not None
                        prev_has_last = engine.last_frame is not None
                        neg_prompt_text = getattr(p, "negative_prompt", "")
                        cond_cache: dict[tuple[str, bool, bool], object] = {
                            (prev_prompt_text, prev_has_first, prev_has_last): cur_c
                        }
                        uc_cache: dict[tuple[str, bool, bool], object] = {
                            (neg_prompt_text, prev_has_first, prev_has_last): cur_uc
                        }
                        _preencode_window_prompts(
                            p, engine, vh_windows, vh_prompts, cond_cache, uc_cache,
                            start_idx=1,
                            deferred_last=getattr(p, "h3_continuation_deferred_last", None),
                            neg_prompt_text=neg_prompt_text,
                            use_cfg=(getattr(p, "cfg_scale", 1.0) != 1.0 and settings.refiner != REFINER_REGEN_2K),
                        )
                        if desmear_active and getattr(p, "h3_continuation_deferred_last", None) is not None:
                            # De-Smear can replan window count/boundaries: pre-encode final prompt without last_frame too.
                            _preencode_window_prompts(
                                p, engine, vh_windows, vh_prompts, cond_cache, uc_cache,
                                start_idx=1,
                                deferred_last=None,
                                neg_prompt_text=neg_prompt_text,
                                use_cfg=(getattr(p, "cfg_scale", 1.0) != 1.0 and settings.refiner != REFINER_REGEN_2K),
                            )
                        p.h3_video_hires_cond_cache = cond_cache
                        p.h3_video_hires_uc_cache = uc_cache

                    full_start = min(w.start_lat for w in vh_windows)
                    full_end = max(w.end_lat for w in vh_windows)
                    src_span = source_state.video_latent[:, :, full_start:full_end]
                    span_offset = full_start
                    eff_win0 = cur_win0

                    # Phase 0.5: Run Temporal De-Smear ONCE across the full clip so window seams are never broken.
                    if desmear_active:
                        full_px = extend.pixel_frames(int(src_span.shape[2]))
                        full_audio = slice_source_audio_latent(source_state.audio_latent, full_start, full_px)
                        print(
                            f"[MiniMax H3] From latent full-clip De-Smear ({source_state.width}x{source_state.height}, "
                            f"{src_span.shape[2]} latent frames)"
                        )
                        with h3_progress.stage("De-Smear"):
                            src_span, full_holds = _apply_desmear_if_active(
                                src_span,
                                full_audio if request.include_audio else None,
                                desmear=desmear, desmear_model=desmear_model,
                                p=p, engine=engine, width=source_state.width, height=source_state.height, seed=seed,
                                cur_c=cur_c, cur_uc=cur_uc, image_cond=image_cond,
                                setup_attention_fn=setup_attention_fn,
                                reserve_video_fn=reserve_video_fn,
                                reserve_low_rank_fn=reserve_low_rank_fn,
                                init_dev=init_ref.device, init_dtype=init_ref.dtype,
                            )
                        p.h3_video_hires_desmear_holds = full_holds
                        p.h3_video_hires_desmear_orig_audio = full_audio
                        if _is_desmear_only_same_size(
                            settings, source_state.width, source_state.height, final_w, final_h, full_holds
                        ):
                            print(
                                "[MiniMax H3] From latent 1.0x + De-Smear: motion bursts repaired across full clip; "
                                "skipping redundant same-size spatial refine"
                            )
                            p.h3_video_hires_desmear_only_latent = src_span.detach().cpu().float().contiguous()
                            if orig_gen is not None and getattr(engine, "generation", None) is not orig_gen:
                                temporal_desmear.restore_engine_generation(engine, orig_gen)
                            if getattr(engine, "generation", None) is not None:
                                engine.generation.skip_video_decode = True
                                engine.generation.skip_audio_decode = True
                                engine.generation.skip_latent_capture = True
                            if int(getattr(p, "n_iter", 1) or 1) == 1:
                                h3_progress.configure_jobs(2)
                            return torch.zeros_like(init_ref)
                        if full_holds is not None:
                            dilated_replanned = True
                            span_offset = 0
                            continuation = getattr(p, "h3_continuation", None)
                            ov_frames = (
                                continuation.overlap_frames
                                if continuation is not None
                                else extend.DEFAULT_OVERLAP_FRAMES
                            )
                            vh_windows, vh_prompts = _plan_dilated_windows(
                                vh_windows, vh_prompts, full_holds, int(src_span.shape[2]),
                                final_w, final_h,
                                overlap_frames=ov_frames,
                                attention_mode=getattr(p, "h3_attention_mode", None),
                            )
                            p.h3_video_hires_windows = vh_windows
                            p.h3_video_hires_prompts = vh_prompts
                            _reconfigure_from_latent_progress(engine, settings, len(vh_windows))
                            eff_win0 = vh_windows[0]
                            dilated_px = sum(full_holds)
                            stretched_a = (
                                temporal_desmear.stretch_audio_latent(
                                    full_audio, full_holds, round(dilated_px / FPS * extend.AUDIO_LATENTS_PER_SECOND)
                                )
                                if request.include_audio
                                else None
                            )
                            p.h3_video_hires_desmear_stretched_audio = stretched_a
                            orig_win_audio = slice_source_audio_latent(stretched_a, eff_win0.start_lat, eff_win0.frames)

                    # Phase 1: Upscale the full source latent span ONCE on CPU and offload LatentUpscaler3D before DiT.
                    action = "refine (same size)" if src_span.shape[-2:] == (target_h_lat, target_w_lat) else "upscale"
                    print(
                        f"[MiniMax H3] From latent upfront {action} ({len(vh_windows)} windows): "
                        f"{source_state.width}x{source_state.height} -> {final_w}x{final_h} "
                        f"({src_span.shape[2]} latent frames)"
                    )
                    with h3_progress.stage("Upscaling latents"):
                        upscaled_source = _upscale_or_copy(src_span, target_h_lat, target_w_lat, upscaler_path)
                    _unload_upscaler()
                    p.h3_video_hires_upscaled_source = (span_offset, upscaled_source)
                    upscaled_video = upscaled_source[
                        :, :, eff_win0.start_lat - span_offset : eff_win0.end_lat - span_offset
                    ]

                    # Phase 2 (Window 1): Build persistent patched UNet once and keep KModel + LoRA cache resident.
                    patched_unet = _build_persistent_refine_unet(engine, settings, base_unet, regen_lora)
                    unet_holder = []
                    cur_win0 = eff_win0
                else:
                    action = "refine (same size)" if win_video.shape[-2:] == (target_h_lat, target_w_lat) else "upscale"
                    print(
                        f"[MiniMax H3] From latent {action} window 1: "
                        f"{source_state.width}x{source_state.height} -> {final_w}x{final_h} "
                        f"({win_video.shape[2]} latent frames)"
                    )
                    with h3_progress.stage("Upscaling latents"):
                        upscaled_video = _upscale_or_copy(win_video, target_h_lat, target_w_lat, upscaler_path)

                refine_frames = sum(holds) if holds is not None else cur_win0.frames
                refine_audio = (
                    temporal_desmear.stretch_audio_latent(
                        orig_win_audio, holds, round(refine_frames / FPS * extend.AUDIO_LATENTS_PER_SECOND)
                    )
                    if (holds is not None and request.include_audio)
                    else orig_win_audio
                )
                need_prepare = (holds is not None) or dilated_replanned
                shape = None
                if not need_prepare:
                    shape = (1, 1, engine.generation.shapes.video_size + (
                        math.prod(engine.generation.shapes.audio[1:])
                        if len(engine.generation.shapes.audio) >= 4 else 0
                    ))
                win1_label = f"Window 1/{len(vh_windows)}" if len(vh_windows) > 1 else "Refine"
                saved_guide = engine.guide_latents
                try:
                    if holds is not None or dilated_replanned:
                        engine.guide_latents = None
                    with h3_progress.stage(win1_label):
                        refined = _refine_video_chunked(
                            p, engine, settings,
                            upscaled_video=upscaled_video, win_audio=refine_audio,
                            frames=refine_frames, final_w=final_w, final_h=final_h, seed=seed,
                            regen_lora=regen_lora, base_unet=base_unet,
                            cur_c=cur_c, cur_uc=cur_uc, image_cond=image_cond,
                            setup_attention_fn=setup_attention_fn,
                            reserve_video_fn=reserve_video_fn,
                            reserve_low_rank_fn=reserve_low_rank_fn,
                            init_dev=init_ref.device, init_dtype=init_ref.dtype,
                            prepare_engine=need_prepare, shape=shape,
                            patched_unet=patched_unet,
                            evict_lora_on_end=not decoupled,
                            unet_holder=unet_holder,
                        )
                finally:
                    engine.guide_latents = saved_guide
            except BaseException:
                if decoupled:
                    _cleanup_decoupled_window1()
                raise

            if refined is None:
                if orig_gen is not None and getattr(engine, "generation", None) is not orig_gen:
                    temporal_desmear.restore_engine_generation(engine, orig_gen)
                if getattr(engine, "generation", None) is not None:
                    if prev_skip_v:
                        engine.generation.skip_video_decode = True
                    if prev_skip_a:
                        engine.generation.skip_audio_decode = True
                if decoupled:
                    _cleanup_decoupled_window1()
                return torch.zeros_like(init_ref)

            if decoupled:
                p.h3_video_hires_regen_unet = unet_holder[0] if unet_holder else patched_unet
            if prev_skip_v:
                engine.generation.skip_video_decode = True
            if prev_skip_a:
                engine.generation.skip_audio_decode = True
            if holds is not None:
                engine.generation.hold_map = holds
                engine.generation.pinned_audio = orig_win_audio if request.include_audio else None
                engine.generation.skip_latent_capture = True
            if fps_mult > 1:
                engine.generation.output_fps_multiplier = fps_mult
            return refined

        return wrapped

    p.h3_continuation_sample_call = {
        "kind": None, "fn": None, "args": (), "kwargs": {},
        "sampler": sampler, "restore": originals.get("sample"), "restore_map": originals,
    }
    for name in originals:
        setattr(sampler, name, _make_wrapper(name))


def _relative_paths_enabled() -> bool:
    try:
        from modules import shared

        return bool(getattr(getattr(shared, "opts", None), "h3_relative_paths", True))
    except Exception:
        return True


def run_from_latent_windows(
    p,
    request,
    settings: VideoHiresSettings,
    engine,
    *,
    source_state: extend.ContinuationState,
    windows: list[LatentUpscaleWindow],
    prompts: list[str],
    first_frames,
    first_audio,
    first_video_latent,
    first_audio_latent,
    upscaler_path: str,
    regen_lora: str | None,
    crossfade_frames: int,
    checkpoint_path: str | Path,
    full_checkpoint_path: str | Path,
    save_latent: bool,
    save_full_latent: bool,
    prev_video_path: str = "",
    prev_total_frames: int = 0,
    setup_attention_fn,
    reserve_video_fn,
    reserve_low_rank_fn=None,
    desmear=None,
    desmear_model: str | None = None,
    stream_output_path: str | Path | None = None,
    stream_ffmpeg: str = "",
    stream_infotext: str = "",
    stream_fps: int = FPS,
    stream_result: dict | None = None,
):
    """Refine and chain Windows 2..N of a `2-Stage: From latent` job, pinning each refined high-res tail.

    When eligible (no Temporal De-Smear, no Better Sound, source video latent + direct Video VAE available),
    runs the 4-phase decoupled pipeline:
      - Phase 0: upfront unique-prompt pre-encoding
      - Phase 1: upfront full-clip LatentUpscaler3D + unload once
      - Phase 2: persistent KModel & single patched regen_unet latent-only DiT refine loop
      - Phase 3: unload KModel once + single-pass Video VAE decode (streaming directly to FFmpeg when
                 `stream_output_path` is provided) + single-pass Audio VAE decode
    """
    from . import continuation_runner, temporal_desmear
    from .native import latent_upscaler

    desmear_active = bool(desmear is not None and desmear.active and desmear_model)
    fps_mult = desmear.frame_multiplier if desmear_active else 1

    call = getattr(p, "h3_continuation_sample_call", None)
    if not call:
        raise H3Error("2-Stage From latent could not capture conditioning from Window 1.")
    cur_c, cur_uc, image_cond = _extract_captured_conditioning(call)
    is_img2img = call.get("kind") == "sample_img2img"
    orig_args = list(call.get("args") or ())
    orig_kwargs = dict(call.get("kwargs") or {})
    init_ref = (
        (orig_args[2] if len(orig_args) > 2 else orig_kwargs.get("noise"))
        if is_img2img
        else (orig_args[1] if len(orig_args) > 1 else orig_kwargs.get("x"))
    )
    if init_ref is None:
        init_ref = getattr(p, "modified_noise", None)
    if init_ref is None:
        raise H3Error("2-Stage From latent could not read device/dtype from Window 1.")

    base_seed = int(engine.generation.seed)
    acc_frames, acc_audio = first_frames, first_audio
    last_video_latent, last_audio_latent = first_video_latent, first_audio_latent
    full_video_latent = first_video_latent.detach().cpu().float().contiguous() if first_video_latent is not None else None
    full_audio_latent = first_audio_latent.detach().cpu().float().contiguous() if first_audio_latent is not None else None
    first_lat_t = int(first_video_latent.shape[2]) if first_video_latent is not None else (windows[0].end_lat - windows[0].start_lat)
    refined_specs = [extend.window_spec_entry(0, first_lat_t, overlap_frames=0, prompt=prompts[0], seed=base_seed)]

    completed = 1
    was_interrupted = False
    last_seed = base_seed
    deferred_last = getattr(p, "h3_continuation_deferred_last", None)
    deferred_end_head = getattr(p, "h3_continuation_end_head", None)
    cont_source = getattr(p, "h3_continuation_source", None)
    continuation = getattr(p, "h3_continuation", None)
    cont_overlap = continuation.overlap_frames if (cont_source is not None and continuation is not None) else 0
    base_window_index = cont_source.window_index if cont_source is not None else 0
    prev_prompt_text = extend.strip_lora_tags(prompts[0])
    prev_has_first = engine.first_frame is not None
    prev_has_last = engine.last_frame is not None
    neg_prompt_text = getattr(p, "negative_prompt", "")
    cached_cond = getattr(p, "h3_video_hires_cond_cache", None)
    cached_uc = getattr(p, "h3_video_hires_uc_cache", None)
    cond_cache: dict[tuple[str, bool, bool], object] = (
        dict(cached_cond) if isinstance(cached_cond, dict) else {(prev_prompt_text, prev_has_first, prev_has_last): cur_c}
    )
    uc_cache: dict[tuple[str, bool, bool], object] = (
        dict(cached_uc) if isinstance(cached_uc, dict) else {(neg_prompt_text, prev_has_first, prev_has_last): cur_uc}
    )
    cond_cache.setdefault((prev_prompt_text, prev_has_first, prev_has_last), cur_c)
    uc_cache.setdefault((neg_prompt_text, prev_has_first, prev_has_last), cur_uc)

    orig_guide = getattr(engine, "guide", None)
    base_unet = (
        engine.forge_objects.unet
        if getattr(engine, "forge_objects", None) is not None and getattr(engine.forge_objects, "unet", None) is not None
        else None
    )
    final_w, final_h = request.width, request.height
    target_h_lat, target_w_lat = final_h // 16, final_w // 16

    better_sound_active = bool(getattr(engine, "better_sound", False))
    video_vae = getattr(getattr(engine, "forge_objects", None), "vae", None)
    can_direct_vae = (
        video_vae is not None
        and callable(getattr(getattr(video_vae, "first_stage_model", None), "decode", None))
    )
    decoupled_eligible = bool(
        not better_sound_active
        and getattr(source_state, "video_latent", None) is not None
        and can_direct_vae
    )
    if first_frames is None and not decoupled_eligible:
        raise H3Error("2-Stage From latent decoupled mode requires Video VAE decode support.")

    full_holds = getattr(p, "h3_video_hires_desmear_holds", None)
    desmear_only_latent = getattr(p, "h3_video_hires_desmear_only_latent", None)
    desmear_orig_audio = getattr(p, "h3_video_hires_desmear_orig_audio", None)
    desmear_stretched_audio = getattr(p, "h3_video_hires_desmear_stretched_audio", None)
    can_save_latents = full_holds is None

    full_ckpt_dirty = False
    last_running_total = prev_total_frames
    last_trailing_ov = 0

    def _clear_desmear_attrs() -> None:
        p.h3_video_hires_desmear_holds = None
        p.h3_video_hires_desmear_only_latent = None
        p.h3_video_hires_desmear_orig_audio = None
        p.h3_video_hires_desmear_stretched_audio = None

    def _flush_full_checkpoint(video_ref: str, total_f: int) -> bool:
        nonlocal full_ckpt_dirty
        if not can_save_latents:
            full_ckpt_dirty = False
            return False
        if not (save_latent and save_full_latent and full_video_latent is not None):
            return False
        if completed <= 1 and len(refined_specs) <= 1:
            return False
        extend.save_full_clip_checkpoint(
            full_checkpoint_path, full_video_latent, full_audio_latent,
            width=final_w, height=final_h, seed=last_seed,
            window_specs=refined_specs, previous_video=video_ref,
            window_index=base_window_index + completed, total_frames=total_f,
        )
        full_ckpt_dirty = False
        return True

    if decoupled_eligible:
        # ------------------------------------------------------------------
        # 4-Phase Decoupled Multi-Window From-Latent Pipeline
        # ------------------------------------------------------------------
        upscaled_source = None
        upscaled_offset = 0
        regen_unet = None
        try:
            if desmear_only_latent is not None:
                # 1.0x De-Smear-only path completed during Window 1 hook: jump straight to Phase 3 decode.
                full_video_latent = desmear_only_latent
                completed = len(windows)
                can_save_latents = False
                full_ckpt_dirty = False
            else:
                # Phase 0: Upfront unique-prompt pre-encoding (instant if already cached by Window 1).
                _preencode_window_prompts(
                    p, engine, windows, prompts, cond_cache, uc_cache,
                    start_idx=1,
                    deferred_last=deferred_last,
                    neg_prompt_text=neg_prompt_text,
                    use_cfg=(getattr(p, "cfg_scale", 1.0) != 1.0 and settings.refiner != REFINER_REGEN_2K),
                )

                # Phase 0.5 (standalone callers): run full-clip De-Smear once if Window 1 didn't already run it.
                standalone_desmear_src = None
                if full_holds is None and desmear_active and len(windows) > 1:
                    span_start_all = min(w.start_lat for w in windows)
                    span_end_all = max(w.end_lat for w in windows)
                    full_src_v = source_state.video_latent[:, :, span_start_all:span_end_all]
                    full_px = extend.pixel_frames(int(full_src_v.shape[2]))
                    full_src_a = slice_source_audio_latent(source_state.audio_latent, span_start_all, full_px)
                    print(
                        f"[MiniMax H3] From latent full-clip De-Smear ({source_state.width}x{source_state.height}, "
                        f"{full_src_v.shape[2]} latent frames)"
                    )
                    from .native import progress as _h3_progress

                    with _h3_progress.stage("De-Smear"):
                        repaired_v, full_holds = _apply_desmear_if_active(
                            full_src_v,
                            full_src_a if request.include_audio else None,
                            desmear=desmear, desmear_model=desmear_model,
                            p=p, engine=engine, width=source_state.width, height=source_state.height, seed=base_seed,
                            cur_c=cur_c, cur_uc=cur_uc, image_cond=image_cond,
                            setup_attention_fn=setup_attention_fn,
                            reserve_video_fn=reserve_video_fn,
                            reserve_low_rank_fn=reserve_low_rank_fn,
                            init_dev=init_ref.device, init_dtype=init_ref.dtype,
                        )
                    desmear_orig_audio = full_src_a
                    if _is_desmear_only_same_size(
                        settings, source_state.width, source_state.height, final_w, final_h, full_holds
                    ):
                        print(
                            "[MiniMax H3] From latent 1.0x + De-Smear: motion bursts repaired across full clip; "
                            "skipping redundant same-size spatial refine"
                        )
                        desmear_only_latent = repaired_v.detach().cpu().float().contiguous()
                        full_video_latent = desmear_only_latent
                        completed = len(windows)
                        can_save_latents = False
                        full_ckpt_dirty = False
                        if int(getattr(p, "n_iter", 1) or 1) == 1:
                            _h3_progress.configure_jobs(2)
                    elif full_holds is not None:
                        can_save_latents = False
                        standalone_desmear_src = repaired_v
                        windows, prompts = _plan_dilated_windows(
                            windows, prompts, full_holds, int(repaired_v.shape[2]),
                            final_w, final_h,
                            overlap_frames=(
                                continuation.overlap_frames
                                if continuation is not None
                                else extend.DEFAULT_OVERLAP_FRAMES
                            ),
                            attention_mode=getattr(p, "h3_attention_mode", None),
                        )
                        _reconfigure_from_latent_progress(engine, settings, len(windows), reset_job_no=True)
                        dilated_px = sum(full_holds)
                        desmear_stretched_audio = (
                            temporal_desmear.stretch_audio_latent(
                                full_src_a, full_holds, round(dilated_px / FPS * extend.AUDIO_LATENTS_PER_SECOND)
                            )
                            if request.include_audio
                            else None
                        )
                        # Re-seed cond_cache for replanned prompts if needed.
                        _preencode_window_prompts(
                            p, engine, windows, prompts, cond_cache, uc_cache,
                            start_idx=0,
                            deferred_last=deferred_last,
                            neg_prompt_text=neg_prompt_text,
                            use_cfg=(getattr(p, "cfg_scale", 1.0) != 1.0 and settings.refiner != REFINER_REGEN_2K),
                        )
                        # Reset loop to refine dilated windows cleanly from Window 0.
                        full_video_latent = None
                        full_audio_latent = None
                        last_video_latent = None
                        last_audio_latent = None
                        refined_specs = []
                        completed = 0

                if desmear_only_latent is None:
                    from .native import progress as h3_progress

                    start_loop_idx = 0 if standalone_desmear_src is not None else 1
                    # Phase 1: Upfront full-clip LatentUpscaler3D ONCE, then unload upscaler before DiT.
                    if len(windows) > start_loop_idx:
                        span_start = min(w.start_lat for w in windows[start_loop_idx:])
                        span_end = max(w.end_lat for w in windows[start_loop_idx:])
                        cached_up = getattr(p, "h3_video_hires_upscaled_source", None)
                        if (
                            standalone_desmear_src is None
                            and isinstance(cached_up, tuple)
                            and len(cached_up) == 2
                            and cached_up[1] is not None
                            and span_start >= int(cached_up[0])
                            and span_end <= int(cached_up[0]) + int(cached_up[1].shape[2])
                            and cached_up[1].shape[-2:] == (target_h_lat, target_w_lat)
                        ):
                            upscaled_offset, upscaled_source = int(cached_up[0]), cached_up[1]
                        else:
                            if standalone_desmear_src is not None:
                                halo_start = 0
                                src_span = standalone_desmear_src
                            else:
                                halo_start = max(0, span_start - latent_upscaler.TEMPORAL_CHUNK_HALO)
                                src_span = source_state.video_latent[:, :, halo_start:span_end]
                            action = (
                                "refine (same size)"
                                if src_span.shape[-2:] == (target_h_lat, target_w_lat)
                                else "upscale"
                            )
                            print(
                                f"[MiniMax H3] From latent Phase 1 upfront {action}: "
                                f"{source_state.width}x{source_state.height} -> {final_w}x{final_h} "
                                f"({src_span.shape[2]} latent frames for windows {start_loop_idx + 1}..{len(windows)})"
                            )
                            with h3_progress.stage("Upscaling latents"):
                                upscaled_source = _upscale_or_copy(src_span, target_h_lat, target_w_lat, upscaler_path)
                            upscaled_offset = halo_start
                            _unload_upscaler()

                    # Save Window 1 lightweight .h3cont checkpoint before Phase 2 starts.
                    if full_video_latent is not None:
                        last_running_total = prev_total_frames + max(
                            0, extend.pixel_frames(int(full_video_latent.shape[2])) - cont_overlap
                        )
                    if can_save_latents and save_latent and last_video_latent is not None:
                        extend.save_single_window_checkpoint(
                            checkpoint_path, last_video_latent, last_audio_latent,
                            width=final_w, height=final_h,
                            prompt=prompts[0], seed=base_seed, reference_prompt=prompts[0],
                            frames=windows[0].frames, previous_video=prev_video_path,
                            window_index=base_window_index + 1, total_frames=last_running_total,
                        )

                    # Phase 2: Persistent KModel + single patched regen_unet latent-only DiT refine loop.
                    regen_unet = getattr(p, "h3_video_hires_regen_unet", None)
                    if regen_unet is None and len(windows) > start_loop_idx:
                        regen_unet = _build_persistent_refine_unet(engine, settings, base_unet, regen_lora)
                    audio_cond_source = (
                        desmear_stretched_audio
                        if (full_holds is not None and desmear_stretched_audio is not None)
                        else source_state.audio_latent
                    )
                    try:
                        for idx in range(start_loop_idx, len(windows)):
                            if continuation_runner.is_interrupted():
                                was_interrupted = True
                                print(f"[MiniMax H3] From latent stopped after {completed}/{len(windows)} windows.")
                                break
                            h3_progress.advance_job(idx)
                            win = windows[idx]
                            is_last = idx == len(windows) - 1
                            win_prompt = prompts[idx]
                            win_prompt_text = extend.strip_lora_tags(win_prompt)
                            win_seed = int(win.seed) if win.seed else (base_seed + idx)

                            is_bridge = bool(
                                continuation is not None and continuation.is_bridge and deferred_end_head is not None
                            )
                            upscaled_video = upscaled_source[
                                :, :, win.start_lat - upscaled_offset : win.end_lat - upscaled_offset
                            ]
                            ov_lat = (
                                extend.overlap_latent_t(win.overlap_frames)
                                if (last_video_latent is not None and win.overlap_frames > 0)
                                else 0
                            )
                            pin_prefix = (
                                ov_lat
                                if (
                                    ov_lat > 0
                                    and ov_lat < int(upscaled_video.shape[2])
                                    and int(last_video_latent.shape[2]) >= ov_lat
                                    and last_video_latent.shape[3:] == upscaled_video.shape[3:]
                                )
                                else 0
                            )
                            if pin_prefix > 0:
                                # Clone before splicing so upscaled_source is never mutated in-place.
                                upscaled_video = upscaled_video.clone()
                                upscaled_video[:, :, :pin_prefix] = last_video_latent[:, :, -pin_prefix:].to(
                                    device=upscaled_video.device, dtype=upscaled_video.dtype
                                )
                                guide_latents = deferred_end_head if (is_bridge and is_last) else None
                            else:
                                tail_guide = (
                                    extend.slice_tail(last_video_latent, last_audio_latent, win.overlap_frames)
                                    if (last_video_latent is not None and win.overlap_frames > 0)
                                    else None
                                )
                                guide_latents = (
                                    ([tail_guide, deferred_end_head] if tail_guide is not None else deferred_end_head)
                                    if (is_bridge and is_last)
                                    else tail_guide
                                )
                            engine.first_frame = None
                            engine.last_frame = deferred_last if is_last else None
                            continuation_runner.set_engine_guide(engine, None)
                            engine.set_guide_latents(guide_latents)
                            engine.set_capture_latents(True)

                            has_first = engine.first_frame is not None
                            has_last = engine.last_frame is not None
                            cur_c = cond_cache[(win_prompt_text, has_first, has_last)]
                            if getattr(p, "cfg_scale", 1.0) != 1.0 and settings.refiner != REFINER_REGEN_2K:
                                cur_uc = uc_cache.get((neg_prompt_text, has_first, has_last), cur_uc)

                            win_audio = slice_source_audio_latent(audio_cond_source, win.start_lat, win.frames)
                            pin_note = " (pinned)" if pin_prefix > 0 else ""
                            print(
                                f"[MiniMax H3] From latent Phase 2 refine window {idx + 1}/{len(windows)}: "
                                f"{final_w}x{final_h}, {win.frames}f, overlap {win.overlap_frames}f{pin_note}"
                            )
                            unet_holder: list = []
                            with h3_progress.stage(f"Window {idx + 1}/{len(windows)}"):
                                refined = _refine_video_chunked(
                                    p, engine, settings,
                                    upscaled_video=upscaled_video, win_audio=win_audio,
                                    frames=win.frames, final_w=final_w, final_h=final_h, seed=win_seed,
                                    regen_lora=regen_lora, base_unet=base_unet,
                                    cur_c=cur_c, cur_uc=cur_uc, image_cond=image_cond,
                                    setup_attention_fn=setup_attention_fn,
                                    reserve_video_fn=reserve_video_fn,
                                    reserve_low_rank_fn=reserve_low_rank_fn,
                                    init_dev=init_ref.device, init_dtype=init_ref.dtype,
                                    prepare_engine=True,
                                    patched_unet=regen_unet,
                                    evict_lora_on_end=False,
                                    unet_holder=unet_holder,
                                    pinned_prefix_lat=pin_prefix,
                                )
                            if unet_holder:
                                regen_unet = unet_holder[0]
                            if refined is None or continuation_runner.is_interrupted():
                                was_interrupted = True
                                print(f"[MiniMax H3] From latent stopped after {completed}/{len(windows)} windows.")
                                break

                            # Unpack refined latent directly to CPU (skip per-window VAE decode!).
                            gen = engine.generation
                            ref_v, ref_a = gen.shapes.unpack(refined[:1].float())
                            if not bool(torch.isfinite(ref_v.amax()) and torch.isfinite(ref_v.amin())):
                                raise H3Error(
                                    "H3 sampling produced NaN or Inf values: the video would come out black or as noise. "
                                    "Try another sampler, scheduler or attention option."
                                )
                            last_video_latent = ref_v.detach().cpu().float().contiguous()
                            pinned = getattr(gen, "pinned_audio", None)
                            if pinned is not None:
                                last_audio_latent = pinned.detach().cpu().float().contiguous()
                            elif len(gen.shapes.audio) >= 4 and gen.shapes.audio[-1] > 0:
                                last_audio_latent = (ref_a / gen.audio_scale).detach().cpu().float().contiguous()
                            else:
                                last_audio_latent = None
                            last_seed = win_seed
                            completed += 1

                            # Release per-window GPU intermediates while keeping KModel + LoRA cache resident.
                            refined = None
                            ref_v = None
                            ref_a = None
                            upscaled_video = None
                            gen.pinned_audio = None
                            try:
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                            except Exception:
                                pass

                            win_spec = [
                                extend.window_spec_entry(
                                    0, int(last_video_latent.shape[2]),
                                    overlap_frames=win.overlap_frames, prompt=win_prompt, seed=win_seed,
                                )
                            ]
                            if full_video_latent is None:
                                full_video_latent = last_video_latent
                                full_audio_latent = last_audio_latent
                                refined_specs = win_spec
                            else:
                                full_video_latent, full_audio_latent, refined_specs = extend.stitch_latent_and_specs(
                                    full_video_latent, full_audio_latent, refined_specs,
                                    last_video_latent, last_audio_latent, win_spec,
                                    overlap_frames=win.overlap_frames, prepend=False,
                                    validate_accumulated=(idx == start_loop_idx),
                                )
                            full_ckpt_dirty = can_save_latents
                            last_trailing_ov = (
                                continuation.overlap_frames
                                if (is_bridge and is_last and deferred_end_head is not None)
                                else 0
                            )
                            completed_px = extend.pixel_frames(int(full_video_latent.shape[2]))
                            last_running_total = prev_total_frames + max(
                                0, completed_px - cont_overlap - last_trailing_ov
                            )
                            if can_save_latents and save_latent:
                                extend.save_single_window_checkpoint(
                                    checkpoint_path, last_video_latent, last_audio_latent,
                                    width=final_w, height=final_h,
                                    prompt=win_prompt, seed=win_seed, reference_prompt=prompts[0],
                                    frames=win.frames, previous_video=prev_video_path,
                                    window_index=base_window_index + completed, total_frames=last_running_total,
                                )
                            # Throttle expensive .h3full rewrites (final flushed after Phase 3).
                            if (
                                can_save_latents
                                and completed % FULL_CHECKPOINT_INTERVAL == 0
                                and idx < len(windows) - 1
                            ):
                                _flush_full_checkpoint(prev_video_path, last_running_total)
                    finally:
                        try:
                            from .native import patches as _patches
                        except ImportError:
                            _patches = None
                        _end_sampling(_patches, evict_lora=True)
                        if base_unet is not None:
                            engine.forge_objects.unet = base_unet
                        upscaled_source = None
                        regen_unet = None
                        p.h3_video_hires_upscaled_source = None
                        p.h3_video_hires_regen_unet = None
                        p.h3_video_hires_cond_cache = None
                        p.h3_video_hires_uc_cache = None

            # Phase 3: Unload KModel once + single-pass Video VAE decode (+ streaming FFmpeg) + single-pass Audio VAE.
            # Always runs for the completed partial clip even when interrupted mid-loop!
            if full_video_latent is not None:
                from .native import progress as _h3_progress

                completed_px = extend.pixel_frames(int(full_video_latent.shape[2]))
                if full_holds is not None:
                    eff_holds = _truncate_holds(full_holds, completed_px)
                    audio_src = desmear_orig_audio if desmear_orig_audio is not None else source_state.audio_latent
                    if settings.keep_audio and audio_src is not None and eff_holds:
                        full_audio_latent = slice_source_audio_latent(audio_src, 0, len(eff_holds))
                elif settings.keep_audio and source_state.audio_latent is not None:
                    full_audio_latent = slice_source_audio_latent(
                        source_state.audio_latent, windows[0].start_lat, completed_px
                    )
                phase3_job = (
                    1
                    if (desmear_only_latent is not None and int(getattr(p, "n_iter", 1) or 1) == 1)
                    else len(windows)
                )
                _h3_progress.advance_job(phase3_job)
                acc_frames, acc_audio, out_path, written_frames, wrote_video = _decode_decoupled_phase3(
                    p, request, engine, full_video_latent, full_audio_latent,
                    stream_output_path=stream_output_path,
                    stream_ffmpeg=stream_ffmpeg,
                    stream_infotext=stream_infotext,
                    stream_fps=stream_fps,
                    was_interrupted=was_interrupted,
                    hold_map=full_holds,
                    fps_mult=fps_mult,
                )
                if wrote_video:
                    final_total_frames = prev_total_frames + max(
                        0, written_frames // fps_mult - cont_overlap - last_trailing_ov
                    )
                    final_prev_video = extend.portable_video_path(
                        out_path,
                        base_dir=Path(full_checkpoint_path).parent,
                        relative=_relative_paths_enabled(),
                    )
                    wrote_final_full = _flush_full_checkpoint(final_prev_video, final_total_frames)
                    if stream_result is not None:
                        stream_result["wrote_video"] = True
                        stream_result["output_path"] = out_path
                        stream_result["total_frames"] = int(written_frames)
                        stream_result["wrote_final_full"] = bool(wrote_final_full)
                elif stream_result is not None:
                    stream_result["wrote_video"] = False
                    stream_result["wrote_final_full"] = False
        finally:
            if full_ckpt_dirty:
                _flush_full_checkpoint(prev_video_path, last_running_total)
            if base_unet is not None:
                engine.forge_objects.unet = base_unet
            if orig_guide is not None:
                continuation_runner.set_engine_guide(engine, orig_guide)
            p.h3_video_hires_upscaled_source = None
            p.h3_video_hires_regen_unet = None
            p.h3_video_hires_cond_cache = None
            p.h3_video_hires_uc_cache = None
            _clear_desmear_attrs()
            try:
                from .native import progress as _h3_progress

                _h3_progress.set_stage(None)
            except Exception:
                pass
            try:
                detail.clear_lora_cache()
            except Exception:
                pass

        if full_holds is not None:
            # Never persist dilated De-Smear latents as 24 fps continuation checkpoints.
            return (
                acc_frames, acc_audio, None, None,
                None, None, [],
                completed, last_seed, was_interrupted,
            )
        return (
            acc_frames, acc_audio, last_video_latent, last_audio_latent,
            full_video_latent, full_audio_latent, refined_specs,
            completed, last_seed, was_interrupted,
        )

    # ------------------------------------------------------------------
    # Per-window pixel fallback (De-Smear, Better Sound, or mock engine)
    # ------------------------------------------------------------------
    if stream_result is not None:
        stream_result["wrote_video"] = False
        stream_result["wrote_final_full"] = False

    def _preencode_remaining_prompts(start_idx: int) -> None:
        _preencode_window_prompts(
            p, engine, windows, prompts, cond_cache, uc_cache,
            start_idx=start_idx,
            deferred_last=deferred_last,
            neg_prompt_text=neg_prompt_text,
            use_cfg=(getattr(p, "cfg_scale", 1.0) != 1.0),
        )

    if save_latent and last_video_latent is not None:
        last_running_total = prev_total_frames + max(0, len(acc_frames) // fps_mult - cont_overlap)
        extend.save_single_window_checkpoint(
            checkpoint_path, last_video_latent, last_audio_latent,
            width=final_w, height=final_h,
            prompt=prompts[0], seed=base_seed, reference_prompt=prompts[0],
            frames=windows[0].frames, previous_video=prev_video_path,
            window_index=base_window_index + 1, total_frames=last_running_total,
        )

    from .native import progress as _fb_progress

    try:
        for idx in range(1, len(windows)):
            if continuation_runner.is_interrupted():
                was_interrupted = True
                print(f"[MiniMax H3] From latent stopped after {completed}/{len(windows)} windows.")
                break
            _fb_progress.advance_job(idx)
            win = windows[idx]
            is_last = idx == len(windows) - 1
            win_prompt = prompts[idx]
            win_prompt_text = extend.strip_lora_tags(win_prompt)
            win_seed = int(win.seed) if win.seed else (base_seed + idx)
            if base_unet is not None:
                engine.forge_objects.unet = base_unet

            tail_guide = extend.slice_tail(last_video_latent, last_audio_latent, win.overlap_frames) if last_video_latent is not None else None
            is_bridge = bool(continuation is not None and continuation.is_bridge and deferred_end_head is not None)
            guide_latents = (
                ([tail_guide, deferred_end_head] if tail_guide is not None else deferred_end_head)
                if (is_bridge and is_last)
                else tail_guide
            )
            engine.first_frame = None
            engine.last_frame = deferred_last if is_last else None
            continuation_runner.set_engine_guide(engine, None)
            engine.set_guide_latents(guide_latents)
            engine.set_capture_latents(True)

            has_first = engine.first_frame is not None
            has_last = engine.last_frame is not None
            c_key = (win_prompt_text, has_first, has_last)
            if c_key not in cond_cache:
                _preencode_remaining_prompts(idx)
            cur_c = cond_cache[c_key]
            if getattr(p, "cfg_scale", 1.0) != 1.0:
                uc_key = (neg_prompt_text, has_first, has_last)
                if uc_key not in uc_cache:
                    _preencode_remaining_prompts(idx)
                cur_uc = uc_cache.get(uc_key, cur_uc)

            win_video = source_state.video_latent[:, :, win.start_lat:win.end_lat]
            win_audio = slice_source_audio_latent(source_state.audio_latent, win.start_lat, win.frames)
            orig_win_audio = win_audio
            with _fb_progress.stage(f"Window {idx + 1}/{len(windows)}"):
                win_video, holds = _apply_desmear_if_active(
                    win_video,
                    orig_win_audio if request.include_audio else None,
                    desmear=desmear, desmear_model=desmear_model,
                    p=p, engine=engine, width=source_state.width, height=source_state.height, seed=win_seed,
                    cur_c=cur_c, cur_uc=cur_uc, image_cond=image_cond,
                    setup_attention_fn=setup_attention_fn,
                    reserve_video_fn=reserve_video_fn,
                    reserve_low_rank_fn=reserve_low_rank_fn,
                    init_dev=init_ref.device, init_dtype=init_ref.dtype,
                )

                action = "refine (same size)" if win_video.shape[-2:] == (target_h_lat, target_w_lat) else "upscale"
                print(
                    f"[MiniMax H3] From latent {action} window {idx + 1}/{len(windows)}: "
                    f"{source_state.width}x{source_state.height} -> {final_w}x{final_h}, "
                    f"{win.frames}f, overlap {win.overlap_frames}f"
                )
                upscaled_video = _upscale_or_copy(win_video, target_h_lat, target_w_lat, upscaler_path)
                refine_frames = sum(holds) if holds is not None else win.frames
                refine_audio = (
                    temporal_desmear.stretch_audio_latent(
                        orig_win_audio, holds, round(refine_frames / FPS * extend.AUDIO_LATENTS_PER_SECOND)
                    )
                    if (holds is not None and request.include_audio)
                    else orig_win_audio
                )
                saved_guide = engine.guide_latents
                try:
                    if holds is not None:
                        engine.guide_latents = None
                    refined = _refine_video_chunked(
                        p, engine, settings,
                        upscaled_video=upscaled_video, win_audio=refine_audio,
                        frames=refine_frames, final_w=final_w, final_h=final_h, seed=win_seed,
                        regen_lora=regen_lora, base_unet=base_unet,
                        cur_c=cur_c, cur_uc=cur_uc, image_cond=image_cond,
                        setup_attention_fn=setup_attention_fn,
                        reserve_video_fn=reserve_video_fn,
                        reserve_low_rank_fn=reserve_low_rank_fn,
                        init_dev=init_ref.device, init_dtype=init_ref.dtype,
                        prepare_engine=True,
                    )
                finally:
                    engine.guide_latents = saved_guide
                if refined is not None:
                    if holds is not None:
                        engine.generation.hold_map = holds
                        engine.generation.pinned_audio = orig_win_audio if request.include_audio else None
                        engine.generation.skip_latent_capture = True
                    if fps_mult > 1:
                        engine.generation.output_fps_multiplier = fps_mult
                if refined is None or continuation_runner.is_interrupted():
                    was_interrupted = True
                    print(f"[MiniMax H3] From latent stopped after {completed}/{len(windows)} windows.")
                    break
                engine.decode_first_stage(refined)
            gen = engine.generation
            if continuation_runner.is_interrupted() or gen.frames is None:
                was_interrupted = True
                print(f"[MiniMax H3] From latent stopped after {completed}/{len(windows)} windows.")
                break
            win_frames = continuation_runner.frames_to_uint8(gen.frames)
            win_audio_np = continuation_runner.waveform_to_numpy(gen.waveform) if request.include_audio else None
            acc_frames, acc_audio = extend.append_window(
                acc_frames, acc_audio, win_frames, win_audio_np,
                overlap_frames=win.overlap_frames,
                crossfade_frames=crossfade_frames,
                fps_multiplier=fps_mult,
            )
            if gen.video_latent is not None:
                last_video_latent, last_audio_latent = gen.video_latent, gen.audio_latent
            elif last_video_latent is None and upscaled_video is not None:
                last_video_latent = upscaled_video.detach().cpu().float().contiguous()
                last_audio_latent = orig_win_audio
            last_seed = win_seed
            completed += 1
            # Release per-window intermediates before the next window loads models.
            refined = None
            upscaled_video = None
            gen.frames = None
            gen.waveform = None
            gen.pinned_audio = None
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            if last_video_latent is not None:
                win_spec = [
                    extend.window_spec_entry(
                        0, int(last_video_latent.shape[2]),
                        overlap_frames=win.overlap_frames, prompt=win_prompt, seed=win_seed,
                    )
                ]
                full_video_latent, full_audio_latent, refined_specs = extend.stitch_latent_and_specs(
                    full_video_latent, full_audio_latent, refined_specs,
                    last_video_latent, last_audio_latent, win_spec,
                    overlap_frames=win.overlap_frames, prepend=False,
                )
                full_ckpt_dirty = True
                trailing_ov = (
                    continuation.overlap_frames
                    if (is_bridge and is_last and deferred_end_head is not None)
                    else 0
                )
                last_running_total = prev_total_frames + max(0, len(acc_frames) // fps_mult - cont_overlap - trailing_ov)
                if save_latent:
                    extend.save_single_window_checkpoint(
                        checkpoint_path, last_video_latent, last_audio_latent,
                        width=final_w, height=final_h,
                        prompt=win_prompt, seed=win_seed, reference_prompt=prompts[0],
                        frames=win.frames, previous_video=prev_video_path,
                        window_index=base_window_index + completed, total_frames=last_running_total,
                    )
                if completed % FULL_CHECKPOINT_INTERVAL == 0 and idx < len(windows) - 1:
                    _flush_full_checkpoint(prev_video_path, last_running_total)
    finally:
        if full_ckpt_dirty:
            _flush_full_checkpoint(prev_video_path, last_running_total)
        if base_unet is not None:
            engine.forge_objects.unet = base_unet
        if orig_guide is not None:
            continuation_runner.set_engine_guide(engine, orig_guide)
        try:
            _fb_progress.set_stage(None)
        except Exception:
            pass
        try:
            detail.clear_lora_cache()
        except Exception:
            pass

    return (
        acc_frames, acc_audio, last_video_latent, last_audio_latent,
        full_video_latent, full_audio_latent, refined_specs,
        completed, last_seed, was_interrupted,
    )
