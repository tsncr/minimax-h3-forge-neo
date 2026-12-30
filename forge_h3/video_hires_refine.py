"""Stage-2 video refine primitives, persistent refine UNet, and inline 0.5x/0.6x hook."""

from __future__ import annotations

import inspect
import math

import torch

from . import detail, extend
from .contracts import FPS, H3, H3_IMAGE, H3Error
from .video_hires_plan import (
    REFINER_CURRENT,
    REFINER_REGEN_2K,
    VideoHiresSettings,
    _chunk_latent_span,
    _pad_or_trim_audio_latent,
    build_stage2_sigmas,
    downsample_guide_latents,
    max_refine_latent_frames,
    pdd_block_count,
    resident_video_token_budget,
    resize_frame_tensor,
    slice_source_audio_latent,
    stage2_schedule_override,
)


def prepare_stage1_state(engine, p, draft_w: int, draft_h: int):
    """Snapshot full-res keyframes/references/guides onto `p` and install draft-sized copies on `engine`."""
    saved = {
        "first_frame": engine.first_frame,
        "last_frame": engine.last_frame,
        "references": list(engine.references),
        "guide_latents": engine.guide_latents,
    }
    from .run_state import ensure_run_state
    ensure_run_state(p).video_hires.saved_full_res = saved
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


def build_feathered_prefix_mask(video_latent: torch.Tensor, pin_prefix: int) -> torch.Tensor | None:
    """Build a `[1, 1, T, H, W]` float32 mask pinning `pin_prefix` frames with a soft feather ramp at the tail."""
    pin = int(pin_prefix or 0)
    if pin <= 0 or pin >= int(video_latent.shape[2]):
        return None
    mask = torch.ones_like(video_latent[:, :1], dtype=torch.float32)
    feather = min(3, max(0, pin - 2))
    hard_pin = pin - feather
    mask[:, :, :hard_pin] = 0.0
    if feather > 0:
        ramp = torch.linspace(
            1.0 / float(feather + 1),
            float(feather) / float(feather + 1),
            feather,
            dtype=torch.float32,
            device=mask.device,
        )
        mask[:, :, hard_pin:pin] = ramp.view(1, 1, feather, 1, 1)
    return mask


def build_refine_pin_mask(
    video_latent: torch.Tensor,
    pinned_prefix_lat: int = 0,
    pinned_suffix_lat: int = 0,
) -> torch.Tensor | None:
    """Build a `[1, 1, T, H, W]` float32 mask pinning prefix (feathered) and/or suffix (hard) latent frames."""
    lat_t = int(video_latent.shape[2])
    pre = max(0, int(pinned_prefix_lat or 0))
    suf = max(0, int(pinned_suffix_lat or 0))
    if pre >= lat_t or suf >= lat_t or pre + suf >= lat_t:
        return None
    if pre <= 0 and suf <= 0:
        return None
    mask = build_feathered_prefix_mask(video_latent, pre) if pre > 0 else torch.ones_like(
        video_latent[:, :1], dtype=torch.float32
    )
    if mask is None:
        mask = torch.ones_like(video_latent[:, :1], dtype=torch.float32)
    if suf > 0:
        mask[:, :, -suf:] = 0.0
    return mask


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
    pinned_suffix_lat: int = 0,
    init_noise_video: torch.Tensor | None = None,
):
    """Run one Stage-2 Euler refine pass on an upscaled video latent (shared by 2-Stage & From latent)."""
    from . import sampler_hooks

    prev_unet = engine.forge_objects.unet
    video_mask: torch.Tensor | None = None
    try:
        if patched_unet is not None:
            engine.forge_objects.unet = patched_unet
        else:
            _select_refine_unet(engine, settings, base_unet)
        if prepare_engine:
            shape = engine.prepare(frames, final_w, final_h, seed)
        else:
            if hasattr(engine, "set_generation"):
                engine.set_generation(engine.generation)
            else:
                dm = getattr(getattr(engine.forge_objects.unet, "model", None), "diffusion_model", None)
                if dm is not None:
                    dm.generation = engine.generation
            if shape is None:
                shape = (1, 1, engine.generation.shapes.video_size + (
                    math.prod(engine.generation.shapes.audio[1:])
                    if len(engine.generation.shapes.audio) >= 4 else 0
                ))

        audio_scaled = _prepare_refine_audio(engine, win_audio, upscaled_video.dtype, settings.keep_audio)
        pin_prefix = int(pinned_prefix_lat or 0)
        pin_suffix = int(pinned_suffix_lat or 0)
        video_mask = build_refine_pin_mask(upscaled_video, pin_prefix, pin_suffix)

        pdd_heads = engine.pdd_heads() if hasattr(engine, "pdd_heads") else 1
        sigmas = build_stage2_sigmas(
            settings.refiner, settings.steps, settings.strength, engine.video_shift, pdd_heads=pdd_heads
        )
        s2_steps = len(sigmas)
        if settings.refiner == REFINER_CURRENT and pdd_block_count(pdd_heads):
            prefix = f"[MiniMax H3] 2-Stage refine (PDD {pdd_heads}-head, last {s2_steps} trained blocks):"
            if s2_steps >= 2:
                print(
                    f"[MiniMax H3] Note: 32-head PDD snaps to trained 4-head blocks (sigma={sigmas[0]:.2f}, "
                    "ignoring Strength); for minimal multi-window object drift use the unbaked base checkpoint "
                    "at Strength 0.40-0.50 (or 1 step on Acc-8Step)."
                )
        else:
            prefix = "[MiniMax H3] 2-Stage refine:"
        audio_tag = " (audio pinned)" if (settings.keep_audio and getattr(engine.generation, "pinned_audio", None) is not None) else ""
        pin_parts = []
        if pin_prefix > 0:
            pin_parts.append(f"prefix {pin_prefix} lat")
        if pin_suffix > 0:
            pin_parts.append(f"suffix {pin_suffix} lat")
        pin_tag = f" ({' + '.join(pin_parts)} pinned)" if (video_mask is not None and pin_parts) else ""
        log_line = (
            f"{prefix} {s2_steps} Euler steps at {final_w}x{final_h}, "
            f"sigmas {', '.join(f'{s:.4g}' for s in sigmas)}{audio_tag}{pin_tag}"
        )

        def _prepare_unet() -> None:
            if settings.refiner == REFINER_REGEN_2K and patched_unet is None:
                if not regen_lora:
                    raise detail.missing_lora()
                detail.apply_lora(engine, regen_lora)

        return sampler_hooks.run_masked_euler_pass(
            p,
            engine,
            video_latent=upscaled_video,
            audio_scaled=audio_scaled,
            video_mask=video_mask,
            width=final_w,
            height=final_h,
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
            phase_name="stage2_refine",
            stage_name="stage2_refine",
            log_line=log_line,
            force_cfg_one=(settings.refiner == REFINER_REGEN_2K),
            evict_lora_on_end=evict_lora_on_end,
            unet_holder=unet_holder,
            prepare_unet_fn=_prepare_unet,
            schedule_override_fn=stage2_schedule_override,
            end_sampling_fn=_end_sampling,
            init_noise_video=init_noise_video,
        )
    finally:
        engine.forge_objects.unet = prev_unet
        # Keep pinned_audio on engine.generation until decode_first_stage finishes reading it.


def _chunk_guide_latents(saved_guide, idx: int, num_chunks: int, chunk_frames: int, ch_pin: int, ch_suf: int):
    """Route start/end cond guides onto the matching chunk of a temporally chunked Stage 2 refine."""
    if saved_guide is None:
        return None
    items = [saved_guide] if isinstance(saved_guide, dict) else list(saved_guide)
    routed = []
    for g in items:
        if not isinstance(g, dict) or g.get("latent") is None:
            continue
        anchor = int(g.get("resolved_frame_index", 0) or 0)
        ov_frames = extend.pixel_frames(int(g["latent"].shape[2]))
        if anchor == 0:
            if idx == 0 and ch_pin == 0 and chunk_frames > ov_frames:
                routed.append(g)
        else:
            if idx == num_chunks - 1 and ch_suf == 0 and chunk_frames > ov_frames:
                routed.append({**g, "resolved_frame_index": chunk_frames - ov_frames})
    if not routed:
        return None
    return routed[0] if isinstance(saved_guide, dict) and len(routed) == 1 else routed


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
    pinned_suffix_lat: int = 0,
    init_noise_video: torch.Tensor | None = None,
):
    """Run `_run_single_stage2_refine`, auto-chunking when a dilated clip exceeds MAX_REFINE_VIDEO_TOKENS."""
    from .run_state import get_run_state
    state = get_run_state(p)
    budget = resident_video_token_budget(
        attention_mode=(state.attention_mode if state is not None else None),
        async_prefetch=bool(state.async_prefetch if state is not None else False),
    )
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
            pinned_suffix_lat=pinned_suffix_lat,
            init_noise_video=init_noise_video,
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
            ch_noise = (
                init_noise_video[:, :, ch.start_lat:ch.end_lat]
                if init_noise_video is not None
                else None
            )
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
            ch_suf = (
                int(pinned_suffix_lat or 0)
                if (idx == len(chunks) - 1 and 0 < int(pinned_suffix_lat or 0) < int(sv.shape[2]) - ch_pin)
                else 0
            )
            engine.guide_latents = _chunk_guide_latents(saved_guide, idx, len(chunks), ch.frames, ch_pin, ch_suf)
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
                pinned_suffix_lat=ch_suf,
                init_noise_video=ch_noise,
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
    if hasattr(engine, "set_generation"):
        engine.set_generation(gen)
    else:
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

        from .run_state import get_run_state
        state = get_run_state(p)
        if int((state.progress_jobs_per_window if state is not None else 1) or 1) >= 2:
            h3_progress.advance_job()
        cur_stage = h3_progress.current_stage()
        refine_label = f"{cur_stage} · Refine" if cur_stage else "Stage 2 refine"

        draft_video, draft_audio = stage1_gen.shapes.unpack(stage1_samples[:1].float().cpu())
        draft_audio = draft_audio / stage1_gen.audio_scale
        orig_draft_audio = draft_audio

        if cond_override is not None:
            cur_c, cur_uc, image_cond = cond_override
        else:
            call = state.captured_sample_call if state is not None else None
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
        stage2_prefix_lat = 0
        stage2_suffix_lat = 0
        stage2_guide = saved_guide
        continuation = state.continuation.settings if state is not None else None
        if (
            holds is None
            and continuation is not None
            and getattr(continuation, "pin_end_overlap", False)
            and saved_state.get("guide_latents") is not None
        ):
            from .sampling_setup import select_end_overlap_pin_guides

            s_guide, e_guide, rem_guides = select_end_overlap_pin_guides(continuation, saved_state["guide_latents"])
            e_v = e_guide.get("latent") if isinstance(e_guide, dict) else None
            s_v = s_guide.get("latent") if isinstance(s_guide, dict) else None
            tgt_t = int(upscaled_video.shape[2])
            s_ov = int(s_v.shape[2]) if (s_v is not None and s_v.shape[3:] == upscaled_video.shape[3:]) else 0
            e_ov = int(e_v.shape[2]) if (e_v is not None and e_v.shape[3:] == upscaled_video.shape[3:]) else 0
            if e_ov > 0 and s_ov + e_ov < tgt_t:
                upscaled_video = upscaled_video.clone()
                upscaled_video[:, :, -e_ov:] = e_v.to(device=upscaled_video.device, dtype=upscaled_video.dtype)
                stage2_suffix_lat = e_ov
                if s_ov > 0 and s_v is not None:
                    upscaled_video[:, :, :s_ov] = s_v.to(device=upscaled_video.device, dtype=upscaled_video.dtype)
                    stage2_prefix_lat = s_ov
                stage2_guide = rem_guides
                if refine_audio is not None and refine_audio.numel():
                    e_a = e_guide.get("audio_latent") if isinstance(e_guide, dict) else None
                    s_a = s_guide.get("audio_latent") if isinstance(s_guide, dict) else None
                    total_a = int(refine_audio.shape[-1])
                    end_at = 0
                    if e_a is not None or s_a is not None:
                        refine_audio = refine_audio.clone()
                        if e_a is not None:
                            end_at = min(int(e_a.shape[-1]), max(0, total_a - 1))
                            if end_at > 0:
                                refine_audio[..., -end_at:] = e_a[..., :end_at].to(
                                    device=refine_audio.device, dtype=refine_audio.dtype
                                )
                        if s_a is not None:
                            max_start_at = max(0, total_a - end_at - 1)
                            start_at = min(int(s_a.shape[-1]), max_start_at)
                            if start_at > 0:
                                refine_audio[..., :start_at] = s_a[..., -start_at:].to(
                                    device=refine_audio.device, dtype=refine_audio.dtype
                                )
        try:
            engine.guide_latents = None if holds is not None else stage2_guide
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
                    pinned_prefix_lat=stage2_prefix_lat,
                    pinned_suffix_lat=stage2_suffix_lat,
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

