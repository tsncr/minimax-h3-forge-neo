"""2-stage video latent upscale + refine pipeline for MiniMax H3 ("Video Hires Fix").

Stage 1 drafts the full clip at a smaller spatial grid (0.5x or 0.6x of Width x Height,
keeping Width x Height as the final output resolution on both txt2img and img2img).
After Stage 1 sampling completes (without decoding pixels), LBH-123-AI's 3D temporal
latent upscaler enlarges the video latent to the full latent grid, Stage 1's audio
latent is pinned untouched, and Stage 2 runs a short Euler refine pass at full resolution.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import detail
from .contracts import FPS, H3Error
from .native.layout import time_shift_sigma

SCALE_OFF = "Off"
SCALE_HALF = "0.5x"
SCALE_06 = "0.6x"
SCALE_CHOICES = (SCALE_OFF, SCALE_HALF, SCALE_06)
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

    @property
    def active(self) -> bool:
        return self.scale in SCALE_FACTORS

    def label(self) -> str:
        ref = "regen2k" if self.refiner == REFINER_REGEN_2K else "current"
        return f"{self.scale}, {self.steps} steps @ {self.strength:g} ({ref})"


def default_strength_for(refiner: str) -> float:
    return DEFAULT_STRENGTH_REGEN_2K if refiner == REFINER_REGEN_2K else DEFAULT_STRENGTH_CURRENT


def parse_settings(values) -> VideoHiresSettings:
    """Parse UI/API 2-stage settings tuple `(scale, refiner, steps, strength, keep_audio)`."""
    scale_raw, refiner_raw, steps_raw, strength_raw, keep_audio_raw = (list(values) + [None] * 5)[:5]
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
    return VideoHiresSettings(scale=scale, refiner=refiner, steps=steps, strength=strength, keep_audio=keep_audio)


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


def _interpolate_curve(curve: tuple[float, ...], steps: int, start_sigma: float) -> tuple[float, ...]:
    scaled = [s * start_sigma / curve[0] for s in curve]
    if steps == len(scaled):
        return tuple(scaled)
    if steps == 1:
        return (scaled[0],)
    out = []
    for i in range(steps):
        pos = i * (len(scaled) - 1) / (steps - 1)
        lo = min(int(pos), len(scaled) - 2)
        out.append(scaled[lo] + (scaled[lo + 1] - scaled[lo]) * (pos - lo))
    return tuple(out)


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
    tail = [float(s) for s in sigmas] + [0.0]

    def override(n):
        count = int(n) + 1
        if count <= len(tail):
            return torch.tensor(tail[-count:], dtype=torch.float32)
        head = count - len(tail)
        first = tail[0]
        prefix = [1.0 - (1.0 - first) * i / head for i in range(head)]
        return torch.tensor(prefix + tail, dtype=torch.float32)

    return override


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
    if n_frames == 1:
        vt = 1
    else:
        # Matches video_vae.latent_frames: max(1, (frames - 5) // 17 * 5 + 2)
        vt = max(1, (n_frames - 5) // 17 * 5 + 2)
    vh = int(draft_h) // 16
    vw = int(draft_w) // 16
    video_tok = vt * ((vh + 1) // 2) * ((vw + 1) // 2)
    audio_tok = 2 * round(n_frames / FPS * 40)
    return video_tok + audio_tok + 1024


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
    if not settings.active:
        return None
    if request.output != "Video":
        return None
    if has_control:
        raise H3Error("2-Stage video upscale is not compatible with Fun ControlNet. Set 2-Stage to Off.")
    if has_guide:
        raise H3Error("2-Stage video upscale is not compatible with Guide video/audio. Set 2-Stage to Off.")
    return draft_size(request.width, request.height, settings.scale)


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
    orig_args = list(call.get("args") or ())
    orig_kwargs = dict(call.get("kwargs") or {})
    is_img2img = call.get("kind") == "sample_img2img"
    if is_img2img:
        cur_c = orig_args[3] if len(orig_args) > 3 else orig_kwargs.get("conditioning")
        cur_uc = orig_args[4] if len(orig_args) > 4 else orig_kwargs.get("unconditional_conditioning")
    else:
        cur_c = orig_args[2] if len(orig_args) > 2 else orig_kwargs.get("conditioning")
        cur_uc = orig_args[3] if len(orig_args) > 3 else orig_kwargs.get("unconditional_conditioning")
    image_cond = orig_kwargs.get("image_conditioning")
    return cur_c, cur_uc, image_cond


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
):
    """Build the single-shot `engine.stage2_hook(engine, stage1_samples)` callback for Stage 2 refine."""

    def hook(engine, stage1_samples):
        from modules import rng, sd_samplers, shared

        from .native import patches

        if getattr(shared.state, "interrupted", False) or getattr(shared.state, "skipped", False):
            restore_full_res_state(engine, saved_state)
            return None

        stage1_gen = engine.generation
        if stage1_gen is None:
            restore_full_res_state(engine, saved_state)
            raise H3Error("2-Stage refine: Stage 1 generation state was lost.")

        draft_video, draft_audio = stage1_gen.shapes.unpack(stage1_samples[:1].float().cpu())
        draft_audio = draft_audio / stage1_gen.audio_scale

        final_w, final_h = request.width, request.height
        target_h_lat, target_w_lat = final_h // 16, final_w // 16
        print(
            f"[MiniMax H3] 2-Stage upscale: {draft_w}x{draft_h} -> {final_w}x{final_h} "
            f"({draft_video.shape[2]} latent frames)"
        )
        upscaled_video = detail.upscale_latent(draft_video, target_h_lat, target_w_lat, upscaler_path)

        stage1_veda = getattr(stage1_gen, "veda", None)
        if stage1_veda is not None and hasattr(stage1_veda, "finish"):
            stage1_veda.finish()

        prev_unet = engine.forge_objects.unet
        prev_shift_v, prev_shift_a = engine.video_shift, engine.audio_shift
        try:
            restore_full_res_state(engine, saved_state)
            if settings.refiner == REFINER_REGEN_2K:
                orig_unet = getattr(getattr(engine, "forge_objects_original", None), "unet", None)
                if orig_unet is not None:
                    engine.forge_objects.unet = orig_unet
                elif base_unet is not None:
                    engine.forge_objects.unet = base_unet
            elif base_unet is not None:
                engine.forge_objects.unet = base_unet
            shape = engine.prepare(request.frames, final_w, final_h, seed)
            if settings.keep_audio and draft_audio.numel():
                engine.generation.pinned_audio = draft_audio.detach().cpu().float()

            p_s2 = copy.copy(p)
            if settings.refiner == REFINER_REGEN_2K:
                p_s2.cfg_scale = 1.0

            setup_attention_fn(p)
            if settings.refiner == REFINER_REGEN_2K:
                if not regen_lora:
                    raise detail.missing_lora()
                detail.apply_lora(engine, regen_lora)
            if reserve_low_rank_fn is not None:
                reserve_low_rank_fn(p_s2)
            reserve_video_fn(p_s2)

            audio_scaled = (draft_audio * engine.generation.audio_scale).to(upscaled_video.dtype)
            packed_init = engine.generation.shapes.pack(upscaled_video, audio_scaled)

            pdd_heads = engine.pdd_heads() if hasattr(engine, "pdd_heads") else 1
            sigmas = build_stage2_sigmas(
                settings.refiner, settings.steps, settings.strength, engine.video_shift, pdd_heads=pdd_heads
            )
            s2_steps = len(sigmas)
            if cond_override is not None:
                cur_c, cur_uc, image_cond = cond_override
            else:
                call = getattr(p, "h3_continuation_sample_call", None)
                if not call:
                    raise H3Error("2-Stage refine could not capture Forge's conditioning from Stage 1.")
                cur_c, cur_uc, image_cond = _extract_captured_conditioning(call)

            p_s2.width = final_w
            p_s2.height = final_h
            p_s2.steps = s2_steps
            p_s2.denoising_strength = 0.99
            p_s2.sampler_name = "Euler"
            p_s2.sampler_noise_scheduler_override = stage2_schedule_override(sigmas)
            p_s2.seeds = [seed]
            p_s2.rng = rng.ImageRNG(
                shape, [seed],
                subseeds=getattr(p, "subseeds", None),
                subseed_strength=getattr(p, "subseed_strength", 0.0),
                seed_resize_from_h=getattr(p, "seed_resize_from_h", -1),
                seed_resize_from_w=getattr(p, "seed_resize_from_w", -1),
            )
            init_dev = stage1_samples.device
            init_dtype = stage1_samples.dtype
            stage2_noise = p_s2.rng.next().to(device=init_dev, dtype=init_dtype)
            packed_dev = packed_init.to(device=init_dev, dtype=init_dtype)
            p_s2.init_latent = packed_dev

            sampler = sd_samplers.create_sampler("Euler", engine)
            if settings.refiner == REFINER_CURRENT and pdd_block_count(pdd_heads):
                prefix = f"[MiniMax H3] 2-Stage refine (PDD {pdd_heads}-head, last {s2_steps} trained blocks):"
            else:
                prefix = "[MiniMax H3] 2-Stage refine:"
            print(
                f"{prefix} {s2_steps} Euler steps at {final_w}x{final_h}, "
                f"sigmas {', '.join(f'{s:.4g}' for s in sigmas)}"
                + (" (audio pinned)" if settings.keep_audio else "")
            )
            patches.begin_sampling()
            try:
                refined = sampler.sample_img2img(
                    p_s2, packed_dev, stage2_noise, cur_c, cur_uc,
                    steps=s2_steps, image_conditioning=image_cond,
                )
            finally:
                patches.end_sampling()
            if getattr(shared.state, "interrupted", False) or getattr(shared.state, "skipped", False):
                return None
            return refined
        finally:
            engine.forge_objects.unet = prev_unet
            engine.set_flow_shifts(prev_shift_v, prev_shift_a)
            if engine.generation is not None:
                veda = getattr(engine.generation, "veda", None)
                if veda is not None and hasattr(veda, "finish"):
                    veda.finish()
            # Note: keep pinned_audio on engine.generation until decode_first_stage finishes reading it.

    return hook
