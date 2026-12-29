"""4-phase decoupled From-latent video hires pipeline (Phase 0..3)."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from . import detail, extend
from .contracts import FPS, SAMPLE_RATE, H3Error
from .run_state import ensure_run_state, get_run_state
from .video_hires_plan import (
    FULL_CHECKPOINT_INTERVAL,
    REFINER_REGEN_2K,
    LatentUpscaleWindow,
    VideoHiresSettings,
    _chunk_latent_span,
    build_stage2_sigmas,
    can_use_multidiffusion,
    compute_window_blend_weights,
    detect_loaded_dit_bytes,
    max_refine_latent_frames,
    resident_video_token_budget,
    slice_source_audio_latent,
    stage2_single_step_override,
)
from .video_hires_refine import (
    _accepts_kwarg,
    _apply_desmear_if_active,
    _build_persistent_refine_unet,
    _end_sampling,
    _extract_captured_conditioning,
    _prepare_refine_audio,
    _reconfigure_from_latent_progress,
    _refine_video_chunked,
    _unload_upscaler,
    _upscale_or_copy,
)


def _shared_clip_noise(upscaled_source: torch.Tensor, base_seed: int) -> torch.Tensor:
    """Generate a single deterministic CPU noise field matching `upscaled_source.shape`."""
    dtype = torch.float32 if int(upscaled_source.numel()) <= 30_000_000 else torch.bfloat16
    gen = torch.Generator("cpu").manual_seed(int(base_seed))
    return torch.randn(upscaled_source.shape, generator=gen, dtype=dtype)


def _run_multidiffusion_phase2(
    p,
    engine,
    settings: VideoHiresSettings,
    *,
    windows: list[LatentUpscaleWindow],
    prompts: list[str],
    upscaled_source: torch.Tensor,
    upscaled_offset: int,
    audio_cond_source: torch.Tensor | None,
    cond_cache: dict[tuple[str, bool, bool], object],
    uc_cache: dict[tuple[str, bool, bool], object],
    neg_prompt_text: str,
    deferred_last,
    cur_uc_default,
    image_cond,
    final_w: int,
    final_h: int,
    base_seed: int,
    regen_unet,
    base_unet,
    setup_attention_fn,
    reserve_video_fn,
    reserve_low_rank_fn,
    init_dev,
    init_dtype,
):
    """Step all overlapping From-latent windows together per Euler sigma with cosine-feathered velocity blending."""
    from modules import sd_samplers

    from . import continuation_runner, temporal_desmear
    from .native import oom_diag, oom_recovery, patches
    from .native import progress as h3_progress
    from .native.veda import bridge as veda_bridge

    def _bind_generation(gen) -> None:
        if hasattr(engine, "set_generation"):
            engine.set_generation(gen)
        else:
            temporal_desmear.restore_engine_generation(engine, gen)

    total_lat = int(upscaled_source.shape[2])
    weights = compute_window_blend_weights(windows, upscaled_offset, total_lat)
    prev_unet = engine.forge_objects.unet
    prev_shift_v = getattr(engine, "video_shift", 12.0)
    prev_shift_a = getattr(engine, "audio_shift", 3.0)
    win_states: list[SimpleNamespace] = []
    was_interrupted = False
    full_video_latent: torch.Tensor | None = None
    last_video_latent: torch.Tensor | None = None
    last_audio_latent: torch.Tensor | None = None
    refined_specs: list[dict] = []
    completed = 0
    last_seed = base_seed

    saved_first = engine.first_frame
    saved_last = engine.last_frame
    saved_guide = getattr(engine, "guide", None)
    saved_guide_latents = engine.guide_latents

    try:
        if regen_unet is not None:
            engine.forge_objects.unet = regen_unet
        pdd_heads = engine.pdd_heads() if hasattr(engine, "pdd_heads") else 1
        sigmas = build_stage2_sigmas(
            settings.refiner,
            settings.steps,
            settings.strength,
            getattr(engine, "video_shift", 12.0),
            pdd_heads=pdd_heads,
        )
        s2_steps = len(sigmas)
        full_sigmas = [float(s) for s in sigmas] + [0.0]
        full_sigmas_t = torch.tensor(full_sigmas, dtype=torch.float32)

        # Pre-build per-window Generation objects once before DiT residency (encodes any deferred_last once).
        try:
            for idx, win in enumerate(windows):
                is_last = idx == len(windows) - 1
                a = int(win.start_lat) - int(upscaled_offset)
                b = int(win.end_lat) - int(upscaled_offset)
                win_seed = int(win.seed) if win.seed else (base_seed + idx)
                win_prompt_text = extend.strip_lora_tags(prompts[idx])

                engine.first_frame = saved_first if idx == 0 else None
                engine.last_frame = deferred_last if is_last else None
                continuation_runner.set_engine_guide(engine, None)
                engine.set_guide_latents(None)
                engine.set_capture_latents(True)

                shape = engine.prepare(win.frames, final_w, final_h, win_seed)
                gen = engine.generation
                gen.sample_sigmas_override = full_sigmas_t
                gen.video_denoise_mask = None
                gen.pinned_video = None
                win_audio = slice_source_audio_latent(audio_cond_source, win.start_lat, win.frames)
                audio_scaled = _prepare_refine_audio(engine, win_audio, upscaled_source.dtype, settings.keep_audio)

                has_first = engine.first_frame is not None
                has_last = engine.last_frame is not None
                cur_c = cond_cache[(win_prompt_text, has_first, has_last)]
                cur_uc = cur_uc_default
                if getattr(p, "cfg_scale", 1.0) != 1.0 and settings.refiner != REFINER_REGEN_2K:
                    cur_uc = uc_cache.get((neg_prompt_text, has_first, has_last), cur_uc_default)

                win_states.append(
                    SimpleNamespace(
                        win=win,
                        prompt=prompts[idx],
                        a=a,
                        b=b,
                        win_seed=win_seed,
                        shape=shape,
                        gen=gen,
                        audio_scaled=audio_scaled,
                        cur_c=cur_c,
                        cur_uc=cur_uc,
                        weight=weights[idx],
                    )
                )
        finally:
            engine.first_frame = saved_first
            engine.last_frame = saved_last
            continuation_runner.set_engine_guide(engine, saved_guide)
            engine.set_guide_latents(saved_guide_latents)

        # Configure attention and UNet VRAM reserve once using the largest window.
        largest = max(win_states, key=lambda st: st.b - st.a)
        _bind_generation(largest.gen)
        setup_attention_fn(p)
        shared_veda = getattr(largest.gen, "veda", None)
        shared_sparse = getattr(largest.gen, "sparse", None)
        for entry in win_states:
            entry.gen.sparse = shared_sparse
            if shared_veda is not None:
                vtok = veda_bridge.generation_video_tokens(entry.gen)
                entry.gen.veda = shared_veda if (vtok == 0 or vtok >= veda_bridge.MIN_VIDEO_TOKENS) else None
            else:
                entry.gen.veda = None
        p_reserve = copy.copy(p)
        if settings.refiner == REFINER_REGEN_2K:
            p_reserve.cfg_scale = 1.0
        p_reserve.width = final_w
        p_reserve.height = final_h
        if reserve_low_rank_fn is not None:
            reserve_low_rank_fn(p_reserve)
        reserve_video_fn(p_reserve)

        # Single continuous noise field across the entire upscaled clip on CPU.
        z_clean = upscaled_source.detach().cpu().float()
        gen_rng = torch.Generator("cpu").manual_seed(int(base_seed))
        full_noise = torch.randn(z_clean.shape, generator=gen_rng, dtype=torch.float32)
        sigma_0 = full_sigmas[0]
        z_cur = (1.0 - sigma_0) * z_clean + sigma_0 * full_noise
        del full_noise
        z_clean_est: torch.Tensor | None = None

        print(
            f"[MiniMax H3] From latent Phase 2 MultiDiffusion: {len(windows)} overlapping windows x "
            f"{s2_steps} Euler steps at {final_w}x{final_h}, "
            f"sigmas {', '.join(f'{s:.4g}' for s in sigmas)}"
        )

        n_win = len(win_states)
        for s_idx in range(s2_steps):
            sigma_cur = full_sigmas[s_idx]
            sigma_next = full_sigmas[s_idx + 1]
            z_acc = torch.zeros_like(z_cur)
            w_acc = torch.zeros((1, 1, total_lat, 1, 1), dtype=torch.float32)
            step_override = stage2_single_step_override(sigma_cur, sigma_next)

            for idx, entry in enumerate(win_states):
                if continuation_runner.is_interrupted():
                    was_interrupted = True
                    print(
                        f"[MiniMax H3] From latent MultiDiffusion stopped at step {s_idx + 1}/{s2_steps}, "
                        f"window {idx + 1}/{n_win}."
                    )
                    break
                h3_progress.advance_job(min(n_win - 1, (s_idx * n_win + idx) // max(1, s2_steps)))
                _bind_generation(entry.gen)
                z_in = z_cur[:, :, entry.a : entry.b]
                packed_in = entry.gen.shapes.pack(z_in, entry.audio_scaled).to(device=init_dev, dtype=init_dtype)

                p_step = copy.copy(p)
                if settings.refiner == REFINER_REGEN_2K:
                    p_step.cfg_scale = 1.0
                p_step.width = final_w
                p_step.height = final_h
                p_step.steps = 1
                p_step.denoising_strength = 0.99
                p_step.sampler_name = "Euler"
                p_step.sampler_noise_scheduler_override = step_override
                p_step.seeds = [entry.win_seed]
                p_step.init_latent = packed_in

                sampler = sd_samplers.create_sampler("Euler", engine)

                def _re_reserve(_attempt: int, _ps=p_step) -> None:
                    reserve_video_fn(_ps)

                def _sample_one(_ps=p_step, _pk=packed_in, _s=sampler, _e=entry):
                    if continuation_runner.is_interrupted():
                        return None
                    patches.begin_sampling()
                    try:
                        with oom_diag.phase("stage2_refine"):
                            return _s.sample_img2img(
                                _ps, _pk, _pk, _e.cur_c, _e.cur_uc,
                                steps=1, image_conditioning=image_cond,
                            )
                    finally:
                        _end_sampling(patches, evict_lora=False)

                with h3_progress.stage(f"Step {s_idx + 1}/{s2_steps} · Win {idx + 1}/{n_win}"):
                    step_out = oom_recovery.run_window_stage("stage2_refine", _sample_one, on_retry=_re_reserve)
                if step_out is None or continuation_runner.is_interrupted():
                    was_interrupted = True
                    print(
                        f"[MiniMax H3] From latent MultiDiffusion stopped at step {s_idx + 1}/{s2_steps}, "
                        f"window {idx + 1}/{n_win}."
                    )
                    break

                v_next, _ = entry.gen.shapes.unpack(step_out[:1].float())
                if not bool(torch.isfinite(v_next.amax()) and torch.isfinite(v_next.amin())):
                    raise H3Error(
                        "H3 sampling produced NaN or Inf values: the video would come out black or as noise. "
                        "Try another sampler, scheduler or attention option."
                    )
                z_acc[:, :, entry.a : entry.b] += v_next.detach().cpu().float() * entry.weight
                w_acc[:, :, entry.a : entry.b] += entry.weight
                del step_out, packed_in, v_next

            if was_interrupted:
                break
            z_next = z_acc / w_acc.clamp(min=1e-6)
            if sigma_next <= 1e-6:
                z_clean_est = z_next
            else:
                denom = max(1e-6, sigma_cur - sigma_next)
                z_clean_est = (sigma_cur * z_next - sigma_next * z_cur) / denom
            z_cur = z_next

        if not was_interrupted:
            full_video_latent = z_cur.contiguous()
            completed = len(windows)
        elif z_clean_est is not None:
            full_video_latent = z_clean_est.contiguous()
            completed = len(windows)
        else:
            full_video_latent = None
            completed = 0

        if full_video_latent is not None:
            refined_specs = [
                extend.window_spec_entry(
                    entry.a,
                    entry.b,
                    overlap_frames=entry.win.overlap_frames,
                    prompt=entry.prompt,
                    seed=entry.win_seed,
                )
                for entry in win_states
            ]
            last_entry = win_states[-1]
            last_video_latent = full_video_latent[:, :, last_entry.a : last_entry.b].contiguous()
            last_audio_latent = slice_source_audio_latent(
                audio_cond_source, last_entry.win.start_lat, last_entry.win.frames
            )
            last_seed = last_entry.win_seed
    finally:
        seen_veda: set[int] = set()
        for entry in win_states:
            entry.gen.sample_sigmas_override = None
            entry.gen.pinned_audio = None
            runner = getattr(entry.gen, "veda", None)
            if runner is not None and id(runner) not in seen_veda:
                seen_veda.add(id(runner))
                veda_bridge.finish_if_active(entry.gen)
            entry.gen.veda = None
        engine.forge_objects.unet = prev_unet
        if hasattr(engine, "set_flow_shifts"):
            engine.set_flow_shifts(prev_shift_v, prev_shift_a)

    return (
        full_video_latent,
        last_video_latent,
        last_audio_latent,
        refined_specs,
        completed,
        last_seed,
        was_interrupted,
    )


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
    from . import sampler_hooks

    sampler_hooks.preencode_window_prompts(
        p,
        engine,
        len(windows),
        prompts,
        cond_cache,
        uc_cache,
        start_idx=start_idx,
        deferred_last=deferred_last,
        is_backward=False,
        neg_prompt_text=neg_prompt_text,
        use_cfg=use_cfg,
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
    async_prefetch: bool = False,
) -> tuple[list[LatentUpscaleWindow], list[str]]:
    """Re-plan phase-aligned Stage-2 refine windows over a full-clip De-Smear dilated latent."""
    from .temporal_desmear import LEGAL_STEP

    dil_total = int(dilated_total_lat)
    if attention_mode is not None or model_bytes is not None or async_prefetch:
        eff_budget = resident_video_token_budget(
            attention_mode=attention_mode,
            model_bytes=model_bytes,
            async_prefetch=async_prefetch,
        )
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
    soundtrack = (_st.media.soundtrack if (_st := get_run_state(p)) is not None else None)
    want_better_sound = bool(
        getattr(request, "include_audio", True)
        and soundtrack is None
        and full_audio_latent is not None
        and getattr(engine, "better_sound", False)
    )
    proxy_chunks: list[torch.Tensor] = []
    proxy_hw: tuple[int, int] | None = None
    if want_better_sound:
        from .native import better_sound as _better_sound_mod

        sw, sh = _better_sound_mod.small_size(int(w_lat) * 16, int(h_lat) * 16)
        proxy_hw = (sh, sw)

    def _collect_proxy(tchw: torch.Tensor) -> None:
        if not want_better_sound or proxy_hw is None or tchw.shape[0] == 0:
            return
        from .resize import area_resize_to

        sh, sw = proxy_hw
        proxy_chunks.append(area_resize_to(tchw.detach().float().cpu(), sh, sw).contiguous())

    def _maybe_redo_audio():
        nonlocal full_audio_latent
        if not want_better_sound or not proxy_chunks or full_audio_latent is None:
            return
        from .native import better_sound as _better_sound_mod

        proxy_3thw = torch.cat(proxy_chunks, dim=0).movedim(0, 1).contiguous()
        proxy_chunks.clear()
        h3_progress.set_stage("Better sound")
        full_audio_latent = _better_sound_mod.redo_with_engine(engine, proxy_3thw, full_audio_latent)

    def _decode_audio_once():
        if not getattr(request, "include_audio", True):
            return None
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
                    proxy_chunks.clear()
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
                        if want_better_sound:
                            _collect_proxy(tchw[::eff_mult] if (keep_indices is not None and eff_mult > 1) else tchw)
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
                _maybe_redo_audio()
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
        if want_better_sound:
            _collect_proxy(frames_tchw)
        if keep_indices is None and eff_mult > 1:
            frames_tchw = frames_tchw.repeat_interleave(eff_mult, dim=0).contiguous()
        acc_frames = continuation_runner.frames_to_uint8(frames_tchw)
        del frames_tchw
        _maybe_redo_audio()
        decoded_audio = _decode_audio_once()
        return acc_frames, decoded_audio, None, int(len(acc_frames)), False
    finally:
        proxy_chunks.clear()
        h3_progress.set_stage(None)




def prepare_decoupled_phases(
    p,
    request,
    settings: VideoHiresSettings,
    engine,
    *,
    source_state: extend.ContinuationState,
    windows: list[LatentUpscaleWindow],
    prompts: list[str],
    cond_cache: dict[tuple[str, bool, bool], object],
    uc_cache: dict[tuple[str, bool, bool], object],
    neg_prompt_text: str,
    deferred_last,
    cur_c,
    cur_uc,
    image_cond,
    upscaler_path: str,
    final_w: int,
    final_h: int,
    seed: int,
    desmear,
    desmear_model: str | None,
    setup_attention_fn,
    reserve_video_fn,
    reserve_low_rank_fn,
    init_dev,
    init_dtype,
    full_holds=None,
    desmear_orig_audio=None,
    desmear_stretched_audio=None,
    cached_upscaled=None,
    start_idx: int = 1,
    standalone: bool = False,
) -> dict:
    """Unified Phase 0 (prompt pre-encode), Phase 0.5 (full-clip De-Smear), and Phase 1 (upfront upscale)."""
    from . import temporal_desmear
    from .native import latent_upscaler
    from .native import progress as h3_progress

    target_h_lat, target_w_lat = final_h // 16, final_w // 16
    desmear_active = bool(desmear is not None and desmear.active and desmear_model)
    use_cfg = getattr(p, "cfg_scale", 1.0) != 1.0 and settings.refiner != REFINER_REGEN_2K

    # Phase 0: Pre-encode remaining unique prompts in one text-encoder pass.
    if len(prompts) == len(windows):
        _preencode_window_prompts(
            p, engine, windows, prompts, cond_cache, uc_cache,
            start_idx=start_idx,
            deferred_last=deferred_last,
            neg_prompt_text=neg_prompt_text,
            use_cfg=use_cfg,
        )
        if not standalone and desmear_active and deferred_last is not None:
            # De-Smear can replan window count/boundaries: pre-encode final prompt without last_frame too.
            _preencode_window_prompts(
                p, engine, windows, prompts, cond_cache, uc_cache,
                start_idx=start_idx,
                deferred_last=None,
                neg_prompt_text=neg_prompt_text,
                use_cfg=use_cfg,
            )

    dilated_replanned = False
    desmear_only_latent = None
    src_span = None
    span_offset = 0
    standalone_desmear_src = None
    start_loop_idx = start_idx

    # Phase 0.5: Run Temporal De-Smear ONCE across the full clip so window seams are never broken.
    should_desmear = desmear_active and (not standalone or (full_holds is None and len(windows) > 1))
    if should_desmear:
        full_start = min(w.start_lat for w in windows)
        full_end = max(w.end_lat for w in windows)
        raw_span = source_state.video_latent[:, :, full_start:full_end]
        span_offset = full_start
        full_px = extend.pixel_frames(int(raw_span.shape[2]))
        full_audio = slice_source_audio_latent(source_state.audio_latent, full_start, full_px)
        print(
            f"[MiniMax H3] From latent full-clip De-Smear ({source_state.width}x{source_state.height}, "
            f"{raw_span.shape[2]} latent frames)"
        )
        with h3_progress.stage("De-Smear"):
            repaired_v, full_holds = _apply_desmear_if_active(
                raw_span,
                full_audio if request.include_audio else None,
                desmear=desmear, desmear_model=desmear_model,
                p=p, engine=engine, width=source_state.width, height=source_state.height, seed=seed,
                cur_c=cur_c, cur_uc=cur_uc, image_cond=image_cond,
                setup_attention_fn=setup_attention_fn,
                reserve_video_fn=reserve_video_fn,
                reserve_low_rank_fn=reserve_low_rank_fn,
                init_dev=init_dev, init_dtype=init_dtype,
            )
        desmear_orig_audio = full_audio
        if _is_desmear_only_same_size(
            settings, source_state.width, source_state.height, final_w, final_h, full_holds
        ):
            print(
                "[MiniMax H3] From latent 1.0x + De-Smear: motion bursts repaired across full clip; "
                "skipping redundant same-size spatial refine"
            )
            desmear_only_latent = repaired_v.detach().cpu().float().contiguous()
            if int(getattr(p, "n_iter", 1) or 1) == 1:
                h3_progress.configure_jobs(2)
            return {
                "windows": windows,
                "prompts": prompts,
                "full_holds": full_holds,
                "desmear_only_latent": desmear_only_latent,
                "desmear_orig_audio": desmear_orig_audio,
                "desmear_stretched_audio": desmear_stretched_audio,
                "dilated_replanned": False,
                "upscaled_offset": 0,
                "upscaled_source": None,
                "start_loop_idx": start_loop_idx,
            }
        src_span = repaired_v
        if full_holds is not None:
            dilated_replanned = True
            span_offset = 0
            continuation = (_st.continuation.settings if (_st := get_run_state(p)) is not None else None)
            ov_frames = (
                continuation.overlap_frames
                if continuation is not None
                else extend.DEFAULT_OVERLAP_FRAMES
            )
            _st_dil = get_run_state(p)
            windows, prompts = _plan_dilated_windows(
                windows, prompts, full_holds, int(repaired_v.shape[2]),
                final_w, final_h,
                overlap_frames=ov_frames,
                attention_mode=(_st_dil.attention_mode if _st_dil is not None else None),
                async_prefetch=bool(_st_dil.async_prefetch if _st_dil is not None else False),
            )
            _reconfigure_from_latent_progress(
                engine, settings, len(windows), reset_job_no=standalone
            )
            dilated_px = sum(full_holds)
            desmear_stretched_audio = (
                temporal_desmear.stretch_audio_latent(
                    full_audio, full_holds, round(dilated_px / FPS * extend.AUDIO_LATENTS_PER_SECOND)
                )
                if request.include_audio
                else None
            )
            if standalone:
                standalone_desmear_src = repaired_v
                start_loop_idx = 0
                _preencode_window_prompts(
                    p, engine, windows, prompts, cond_cache, uc_cache,
                    start_idx=0,
                    deferred_last=deferred_last,
                    neg_prompt_text=neg_prompt_text,
                    use_cfg=use_cfg,
                )

    # Phase 1: Upfront full-clip LatentUpscaler3D ONCE, then unload upscaler before DiT.
    upscaled_offset = 0
    upscaled_source = None
    if not standalone:
        if src_span is None:
            full_start = min(w.start_lat for w in windows)
            full_end = max(w.end_lat for w in windows)
            src_span = source_state.video_latent[:, :, full_start:full_end]
            span_offset = full_start
        action = "refine (same size)" if src_span.shape[-2:] == (target_h_lat, target_w_lat) else "upscale"
        print(
            f"[MiniMax H3] From latent upfront {action} ({len(windows)} windows): "
            f"{source_state.width}x{source_state.height} -> {final_w}x{final_h} "
            f"({src_span.shape[2]} latent frames)"
        )
        with h3_progress.stage("Upscaling latents"):
            upscaled_source = _upscale_or_copy(src_span, target_h_lat, target_w_lat, upscaler_path)
        _unload_upscaler()
        upscaled_offset = span_offset
    elif len(windows) > start_loop_idx:
        span_start = min(w.start_lat for w in windows[start_loop_idx:])
        span_end = max(w.end_lat for w in windows[start_loop_idx:])
        if (
            standalone_desmear_src is None
            and isinstance(cached_upscaled, tuple)
            and len(cached_upscaled) == 2
            and cached_upscaled[1] is not None
            and span_start >= int(cached_upscaled[0])
            and span_end <= int(cached_upscaled[0]) + int(cached_upscaled[1].shape[2])
            and cached_upscaled[1].shape[-2:] == (target_h_lat, target_w_lat)
        ):
            upscaled_offset, upscaled_source = int(cached_upscaled[0]), cached_upscaled[1]
        else:
            if standalone_desmear_src is not None:
                halo_start = 0
                up_span = standalone_desmear_src
            else:
                halo_start = max(0, span_start - latent_upscaler.TEMPORAL_CHUNK_HALO)
                up_span = source_state.video_latent[:, :, halo_start:span_end]
            action = "refine (same size)" if up_span.shape[-2:] == (target_h_lat, target_w_lat) else "upscale"
            print(
                f"[MiniMax H3] From latent Phase 1 upfront {action}: "
                f"{source_state.width}x{source_state.height} -> {final_w}x{final_h} "
                f"({up_span.shape[2]} latent frames for windows {start_loop_idx + 1}..{len(windows)})"
            )
            with h3_progress.stage("Upscaling latents"):
                upscaled_source = _upscale_or_copy(up_span, target_h_lat, target_w_lat, upscaler_path)
            upscaled_offset = halo_start
            _unload_upscaler()

    return {
        "windows": windows,
        "prompts": prompts,
        "full_holds": full_holds,
        "desmear_only_latent": None,
        "desmear_orig_audio": desmear_orig_audio,
        "desmear_stretched_audio": desmear_stretched_audio,
        "dilated_replanned": dilated_replanned,
        "upscaled_offset": upscaled_offset,
        "upscaled_source": upscaled_source,
        "start_loop_idx": start_loop_idx,
    }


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
    from . import sampler_hooks

    sampler = getattr(p, "sampler", None)
    if sampler is None:
        raise H3Error("2-Stage From latent could not access Forge's sampler.")

    def _handler(name, orig_fn, restore_all, *args, **kwargs):
        from . import temporal_desmear
        from .native import progress as h3_progress

        restore_all()
        call = {
            "kind": name, "fn": orig_fn, "args": args, "kwargs": kwargs,
            "sampler": sampler, "restore": None, "restore_map": None,
        }
        ensure_run_state(p).captured_sample_call = call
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

        vh_windows = list((_st.video_hires.windows if (_st := get_run_state(p)) is not None else None) or ())
        vh_prompts = list((_st.video_hires.prompts if (_st := get_run_state(p)) is not None else None) or ())
        decoupled = bool((_st.video_hires.decoupled if (_st := get_run_state(p)) is not None else False))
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
            ensure_run_state(p).video_hires.decoupled = False
            ensure_run_state(p).video_hires.cache.upscaled_source = None
            ensure_run_state(p).video_hires.cache.regen_unet = None
            ensure_run_state(p).video_hires.cache.cond_cache = None
            ensure_run_state(p).video_hires.cache.uc_cache = None
            ensure_run_state(p).video_hires.cache.desmear_holds = None
            ensure_run_state(p).video_hires.cache.desmear_only_latent = None
            ensure_run_state(p).video_hires.cache.desmear_orig_audio = None
            ensure_run_state(p).video_hires.cache.desmear_stretched_audio = None
            ensure_run_state(p).video_hires.cache.multidiffusion_pending = False
            ensure_run_state(p).video_hires.cache.shared_noise = None
            try:
                detail.clear_lora_cache()
            except Exception:
                pass

        try:
            win0_noise: torch.Tensor | None = None
            if decoupled and len(vh_windows) > 1:
                prev_prompt_text = extend.strip_lora_tags(vh_prompts[0]) if vh_prompts else ""
                prev_has_first = engine.first_frame is not None
                prev_has_last = engine.last_frame is not None
                neg_prompt_text = getattr(p, "negative_prompt", "")
                cond_cache: dict[tuple[str, bool, bool], object] = {
                    (prev_prompt_text, prev_has_first, prev_has_last): cur_c
                }
                uc_cache: dict[tuple[str, bool, bool], object] = {
                    (neg_prompt_text, prev_has_first, prev_has_last): cur_uc
                }
                prep = prepare_decoupled_phases(
                    p, request, settings, engine,
                    source_state=source_state,
                    windows=vh_windows,
                    prompts=vh_prompts,
                    cond_cache=cond_cache,
                    uc_cache=uc_cache,
                    neg_prompt_text=neg_prompt_text,
                    deferred_last=(_st.continuation.deferred_last if (_st := get_run_state(p)) is not None else None),
                    cur_c=cur_c,
                    cur_uc=cur_uc,
                    image_cond=image_cond,
                    upscaler_path=upscaler_path,
                    final_w=final_w,
                    final_h=final_h,
                    seed=seed,
                    desmear=desmear,
                    desmear_model=desmear_model,
                    setup_attention_fn=setup_attention_fn,
                    reserve_video_fn=reserve_video_fn,
                    reserve_low_rank_fn=reserve_low_rank_fn,
                    init_dev=init_ref.device,
                    init_dtype=init_ref.dtype,
                    start_idx=1,
                    standalone=False,
                )
                if len(vh_prompts) == len(vh_windows):
                    ensure_run_state(p).video_hires.cache.cond_cache = cond_cache
                    ensure_run_state(p).video_hires.cache.uc_cache = uc_cache
                ensure_run_state(p).video_hires.cache.desmear_holds = prep["full_holds"]
                ensure_run_state(p).video_hires.cache.desmear_orig_audio = prep["desmear_orig_audio"]
                if prep["desmear_only_latent"] is not None:
                    ensure_run_state(p).video_hires.cache.desmear_only_latent = prep["desmear_only_latent"]
                    if orig_gen is not None and getattr(engine, "generation", None) is not orig_gen:
                        temporal_desmear.restore_engine_generation(engine, orig_gen)
                    if getattr(engine, "generation", None) is not None:
                        engine.generation.skip_video_decode = True
                        engine.generation.skip_audio_decode = True
                        engine.generation.skip_latent_capture = True
                    return torch.zeros_like(init_ref)
                dilated_replanned = prep["dilated_replanned"]
                if dilated_replanned:
                    vh_windows = prep["windows"]
                    vh_prompts = prep["prompts"]
                    ensure_run_state(p).video_hires.windows = vh_windows
                    ensure_run_state(p).video_hires.prompts = vh_prompts
                    ensure_run_state(p).video_hires.cache.desmear_stretched_audio = prep["desmear_stretched_audio"]
                    eff_win0 = vh_windows[0]
                    orig_win_audio = slice_source_audio_latent(
                        prep["desmear_stretched_audio"], eff_win0.start_lat, eff_win0.frames
                    )
                else:
                    eff_win0 = cur_win0
                span_offset = prep["upscaled_offset"]
                upscaled_source = prep["upscaled_source"]
                ensure_run_state(p).video_hires.cache.upscaled_source = (span_offset, upscaled_source)
                upscaled_video = upscaled_source[
                    :, :, eff_win0.start_lat - span_offset : eff_win0.end_lat - span_offset
                ]

                # Phase 2 (Window 1): Build persistent patched UNet once and keep KModel + LoRA cache resident.
                patched_unet = _build_persistent_refine_unet(engine, settings, base_unet, regen_lora)
                unet_holder = []
                cur_win0 = eff_win0

                _st_md = get_run_state(p)
                _cont_md = _st_md.continuation.settings if _st_md is not None else None
                _end_head_md = _st_md.continuation.end_head if _st_md is not None else None
                _is_bridge_md = bool(_cont_md is not None and _cont_md.is_bridge and _end_head_md is not None)
                _attn_md = _st_md.attention_mode if _st_md is not None else None
                _prefetch_md = bool(_st_md.async_prefetch if _st_md is not None else False)
                _ov_floor_md = max(
                    (extend.overlap_latent_t(w.overlap_frames) + 10 for w in vh_windows if w.overlap_frames > 0),
                    default=12,
                )
                _max_lat_md = max_refine_latent_frames(
                    final_w,
                    final_h,
                    resident_video_token_budget(
                        attention_mode=_attn_md,
                        model_bytes=detect_loaded_dit_bytes(engine),
                        async_prefetch=_prefetch_md,
                    ),
                    min_latent_frames=_ov_floor_md,
                )
                _pdd_md = engine.pdd_heads() if hasattr(engine, "pdd_heads") else 1
                _s2_steps_md = len(
                    build_stage2_sigmas(
                        settings.refiner,
                        settings.steps,
                        settings.strength,
                        getattr(engine, "video_shift", 12.0),
                        pdd_heads=_pdd_md,
                    )
                )
                if can_use_multidiffusion(
                    vh_windows, max_lat=_max_lat_md, is_bridge=_is_bridge_md, steps=_s2_steps_md
                ):
                    ensure_run_state(p).video_hires.cache.regen_unet = patched_unet
                    ensure_run_state(p).video_hires.cache.multidiffusion_pending = True
                    if orig_gen is not None and getattr(engine, "generation", None) is not orig_gen:
                        temporal_desmear.restore_engine_generation(engine, orig_gen)
                    cur_gen = getattr(engine, "generation", None)
                    if cur_gen is not None:
                        cur_gen.skip_video_decode = True
                        cur_gen.skip_audio_decode = True
                        cur_gen.skip_latent_capture = True
                        packed_size = cur_gen.shapes.video_size + (
                            math.prod(cur_gen.shapes.audio[1:])
                            if len(cur_gen.shapes.audio) >= 4 else 0
                        )
                        return torch.zeros((1, 1, packed_size), device=init_ref.device, dtype=init_ref.dtype)
                    return torch.zeros_like(init_ref)
                shared_noise = _shared_clip_noise(upscaled_source, seed)
                ensure_run_state(p).video_hires.cache.shared_noise = (span_offset, shared_noise)
                win0_noise = shared_noise[
                    :, :, cur_win0.start_lat - span_offset : cur_win0.end_lat - span_offset
                ]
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
                        init_noise_video=win0_noise,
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
            ensure_run_state(p).video_hires.cache.regen_unet = unet_holder[0] if unet_holder else patched_unet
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

    _restore_all, originals = sampler_hooks.wrap_samplers(p, _handler, attrs=("sample", "sample_img2img"))
    if not originals:
        raise H3Error("2-Stage From latent could not hook Forge's sampler.")
    ensure_run_state(p).captured_sample_call = {
        "kind": None, "fn": None, "args": (), "kwargs": {},
        "sampler": sampler, "restore": originals.get("sample"), "restore_map": originals,
    }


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
    from . import continuation_runner

    desmear_active = bool(desmear is not None and desmear.active and desmear_model)
    fps_mult = desmear.frame_multiplier if desmear_active else 1

    call = (_st.captured_sample_call if (_st := get_run_state(p)) is not None else None)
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
    deferred_last = (_st.continuation.deferred_last if (_st := get_run_state(p)) is not None else None)
    deferred_end_head = (_st.continuation.end_head if (_st := get_run_state(p)) is not None else None)
    cont_source = (_st.continuation.source if (_st := get_run_state(p)) is not None else None)
    continuation = (_st.continuation.settings if (_st := get_run_state(p)) is not None else None)
    cont_overlap = continuation.overlap_frames if (cont_source is not None and continuation is not None) else 0
    base_window_index = cont_source.window_index if cont_source is not None else 0
    prev_prompt_text = extend.strip_lora_tags(prompts[0])
    prev_has_first = engine.first_frame is not None
    prev_has_last = engine.last_frame is not None
    neg_prompt_text = getattr(p, "negative_prompt", "")
    cached_cond = (_st.video_hires.cache.cond_cache if (_st := get_run_state(p)) is not None else None)
    cached_uc = (_st.video_hires.cache.uc_cache if (_st := get_run_state(p)) is not None else None)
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

    video_vae = getattr(getattr(engine, "forge_objects", None), "vae", None)
    can_direct_vae = (
        video_vae is not None
        and callable(getattr(getattr(video_vae, "first_stage_model", None), "decode", None))
    )
    decoupled_eligible = bool(
        getattr(source_state, "video_latent", None) is not None
        and can_direct_vae
    )
    if not decoupled_eligible:
        raise H3Error("2-Stage From latent decoupled mode requires Video VAE decode support.")

    full_holds = (_st.video_hires.cache.desmear_holds if (_st := get_run_state(p)) is not None else None)
    desmear_only_latent = (_st.video_hires.cache.desmear_only_latent if (_st := get_run_state(p)) is not None else None)
    desmear_orig_audio = (_st.video_hires.cache.desmear_orig_audio if (_st := get_run_state(p)) is not None else None)
    desmear_stretched_audio = (_st.video_hires.cache.desmear_stretched_audio if (_st := get_run_state(p)) is not None else None)
    can_save_latents = full_holds is None

    full_ckpt_dirty = False
    last_running_total = prev_total_frames
    last_trailing_ov = 0

    def _clear_desmear_attrs() -> None:
        ensure_run_state(p).video_hires.cache.desmear_holds = None
        ensure_run_state(p).video_hires.cache.desmear_only_latent = None
        ensure_run_state(p).video_hires.cache.desmear_orig_audio = None
        ensure_run_state(p).video_hires.cache.desmear_stretched_audio = None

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
                # Phase 0 / 0.5 / 1 via unified helper (no-op if already cached by Window 1).
                prep = prepare_decoupled_phases(
                    p, request, settings, engine,
                    source_state=source_state,
                    windows=windows,
                    prompts=prompts,
                    cond_cache=cond_cache,
                    uc_cache=uc_cache,
                    neg_prompt_text=neg_prompt_text,
                    deferred_last=deferred_last,
                    cur_c=cur_c,
                    cur_uc=cur_uc,
                    image_cond=image_cond,
                    upscaler_path=upscaler_path,
                    final_w=final_w,
                    final_h=final_h,
                    seed=base_seed,
                    desmear=desmear,
                    desmear_model=desmear_model,
                    setup_attention_fn=setup_attention_fn,
                    reserve_video_fn=reserve_video_fn,
                    reserve_low_rank_fn=reserve_low_rank_fn,
                    init_dev=init_ref.device,
                    init_dtype=init_ref.dtype,
                    full_holds=full_holds,
                    desmear_orig_audio=desmear_orig_audio,
                    desmear_stretched_audio=desmear_stretched_audio,
                    cached_upscaled=(_st.video_hires.cache.upscaled_source if (_st := get_run_state(p)) is not None else None),
                    start_idx=1,
                    standalone=True,
                )
                full_holds = prep["full_holds"]
                desmear_orig_audio = prep["desmear_orig_audio"]
                desmear_stretched_audio = prep["desmear_stretched_audio"]
                if prep["desmear_only_latent"] is not None:
                    desmear_only_latent = prep["desmear_only_latent"]
                    full_video_latent = desmear_only_latent
                    completed = len(windows)
                    can_save_latents = False
                    full_ckpt_dirty = False
                elif prep["dilated_replanned"]:
                    can_save_latents = False
                    windows = prep["windows"]
                    prompts = prep["prompts"]
                    full_video_latent = None
                    full_audio_latent = None
                    last_video_latent = None
                    last_audio_latent = None
                    refined_specs = []
                    completed = 0

                if desmear_only_latent is None:
                    from .native import progress as h3_progress

                    start_loop_idx = prep["start_loop_idx"]
                    upscaled_offset = prep["upscaled_offset"]
                    upscaled_source = prep["upscaled_source"]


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
                    md_pending = bool(
                        (_st.video_hires.cache.multidiffusion_pending if (_st := get_run_state(p)) is not None else False)
                    )
                    ensure_run_state(p).video_hires.cache.multidiffusion_pending = False
                    regen_unet = (_st.video_hires.cache.regen_unet if (_st := get_run_state(p)) is not None else None)
                    if regen_unet is None and (md_pending or len(windows) > start_loop_idx):
                        regen_unet = _build_persistent_refine_unet(engine, settings, base_unet, regen_lora)
                    audio_cond_source = (
                        desmear_stretched_audio
                        if (full_holds is not None and desmear_stretched_audio is not None)
                        else source_state.audio_latent
                    )
                    try:
                        if md_pending and first_video_latent is None:
                            (
                                full_video_latent,
                                last_video_latent,
                                last_audio_latent,
                                refined_specs,
                                completed,
                                last_seed,
                                was_interrupted,
                            ) = _run_multidiffusion_phase2(
                                p,
                                engine,
                                settings,
                                windows=windows,
                                prompts=prompts,
                                upscaled_source=upscaled_source,
                                upscaled_offset=upscaled_offset,
                                audio_cond_source=audio_cond_source,
                                cond_cache=cond_cache,
                                uc_cache=uc_cache,
                                neg_prompt_text=neg_prompt_text,
                                deferred_last=deferred_last,
                                cur_uc_default=cur_uc,
                                image_cond=image_cond,
                                final_w=final_w,
                                final_h=final_h,
                                base_seed=base_seed,
                                regen_unet=regen_unet,
                                base_unet=base_unet,
                                setup_attention_fn=setup_attention_fn,
                                reserve_video_fn=reserve_video_fn,
                                reserve_low_rank_fn=reserve_low_rank_fn,
                                init_dev=init_ref.device,
                                init_dtype=init_ref.dtype,
                            )
                            full_ckpt_dirty = bool(can_save_latents and full_video_latent is not None)
                            if full_video_latent is not None:
                                completed_px = extend.pixel_frames(int(full_video_latent.shape[2]))
                                last_running_total = prev_total_frames + max(0, completed_px - cont_overlap)
                            if can_save_latents and save_latent and last_video_latent is not None:
                                extend.save_single_window_checkpoint(
                                    checkpoint_path, last_video_latent, last_audio_latent,
                                    width=final_w, height=final_h,
                                    prompt=prompts[-1], seed=last_seed, reference_prompt=prompts[0],
                                    frames=windows[-1].frames, previous_video=prev_video_path,
                                    window_index=base_window_index + completed, total_frames=last_running_total,
                                )
                        else:
                            _cached_sn = (
                                _st_sn.video_hires.cache.shared_noise
                                if (_st_sn := get_run_state(p)) is not None
                                else None
                            )
                            if (
                                isinstance(_cached_sn, tuple)
                                and len(_cached_sn) == 2
                                and _cached_sn[1] is not None
                                and int(_cached_sn[0]) == int(upscaled_offset)
                                and tuple(_cached_sn[1].shape) == tuple(upscaled_source.shape)
                            ):
                                shared_noise = _cached_sn[1]
                            else:
                                shared_noise = _shared_clip_noise(upscaled_source, base_seed)
                                ensure_run_state(p).video_hires.cache.shared_noise = (upscaled_offset, shared_noise)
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
                                win_noise = shared_noise[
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
                                        init_noise_video=win_noise,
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
                        ensure_run_state(p).video_hires.cache.upscaled_source = None
                        ensure_run_state(p).video_hires.cache.regen_unet = None
                        ensure_run_state(p).video_hires.cache.cond_cache = None
                        ensure_run_state(p).video_hires.cache.uc_cache = None
                        ensure_run_state(p).video_hires.cache.multidiffusion_pending = False
                        ensure_run_state(p).video_hires.cache.shared_noise = None
                        shared_noise = None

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
            ensure_run_state(p).video_hires.cache.upscaled_source = None
            ensure_run_state(p).video_hires.cache.regen_unet = None
            ensure_run_state(p).video_hires.cache.cond_cache = None
            ensure_run_state(p).video_hires.cache.uc_cache = None
            ensure_run_state(p).video_hires.cache.multidiffusion_pending = False
            ensure_run_state(p).video_hires.cache.shared_noise = None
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
