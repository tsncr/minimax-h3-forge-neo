"""Shared sampler wrapping, prompt pre-encoding, and masked Euler execution helpers."""

from __future__ import annotations

import copy
from typing import Callable

import torch

from . import extend
from .run_state import ensure_run_state


def wrap_sampler(p, handler: Callable, *, attr: str = "sample") -> Callable[[], None]:
    """Wrap `p.sampler.<attr>` with `handler(original, *args, **kwargs)` and register restore on `H3RunState`."""
    sampler = getattr(p, "sampler", None)
    if sampler is None or not hasattr(sampler, attr):
        return lambda: None
    original = getattr(sampler, attr)
    restored = {"done": False}

    def _restore() -> None:
        if not restored["done"]:
            restored["done"] = True
            setattr(sampler, attr, original)

    def _wrapped(*args, **kwargs):
        return handler(original, _restore, *args, **kwargs)

    setattr(sampler, attr, _wrapped)
    ensure_run_state(p).register_sampler_restore(_restore)
    return _restore


def wrap_samplers(
    p,
    handler: Callable,
    *,
    attrs: tuple[str, ...] = ("sample", "sample_img2img"),
) -> tuple[Callable[[], None], dict[str, Callable]]:
    """Wrap multiple `p.sampler.<attr>` methods with a single shared restore handle on `H3RunState`."""
    sampler = getattr(p, "sampler", None)
    if sampler is None:
        return (lambda: None), {}
    originals = {name: getattr(sampler, name) for name in attrs if hasattr(sampler, name)}
    if not originals:
        return (lambda: None), {}
    restored = {"done": False}

    def _restore_all() -> None:
        if not restored["done"]:
            restored["done"] = True
            for name, orig in originals.items():
                setattr(sampler, name, orig)

    for name, orig in originals.items():
        def _make_wrapper(attr_name: str, orig_fn: Callable):
            def _wrapped(*args, **kwargs):
                return handler(attr_name, orig_fn, _restore_all, *args, **kwargs)
            return _wrapped

        setattr(sampler, name, _make_wrapper(name, orig))
    ensure_run_state(p).register_sampler_restore(_restore_all)
    return _restore_all, originals


def preencode_window_prompts(
    p,
    engine,
    count: int,
    prompts: list[str],
    cond_cache: dict[tuple[str, bool, bool], object],
    uc_cache: dict[tuple[str, bool, bool], object],
    *,
    start_idx: int,
    deferred_first=None,
    deferred_last=None,
    is_backward: bool = False,
    neg_prompt_text: str = "",
    use_cfg: bool = False,
    encode_fn: Callable | None = None,
) -> int:
    """Batch-encode remaining unique window prompts in one text-encoder residency pass."""
    from . import continuation_runner
    from .native import oom_recovery

    if encode_fn is None:
        encode_fn = continuation_runner.encode_window_conditioning

    missing_cond: list[tuple[str, bool, bool]] = []
    seen_c = set(cond_cache)
    missing_uc: list[tuple[str, bool, bool]] = []
    seen_uc = set(uc_cache)

    for j in range(start_idx, count):
        j_is_last = j == count - 1
        j_prompt_text = extend.strip_lora_tags(prompts[j])
        if is_backward:
            j_has_first = deferred_first is not None if j_is_last else False
            j_has_last = False
        else:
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
        return 0

    def _run_encode_loop() -> None:
        for p_text, w_first, w_last in missing_cond:
            engine.first_frame = deferred_first if w_first else None
            engine.last_frame = deferred_last if w_last else None
            cond_cache[(p_text, w_first, w_last)] = oom_recovery.run_window_stage(
                "text_encode",
                lambda pt=p_text: encode_fn(p, engine, pt, negative=False),
            )
        for n_text, w_first, w_last in missing_uc:
            engine.first_frame = deferred_first if w_first else None
            engine.last_frame = deferred_last if w_last else None
            uc_cache[(n_text, w_first, w_last)] = oom_recovery.run_window_stage(
                "text_encode",
                lambda nt=n_text: encode_fn(p, engine, nt, negative=True),
            )

    if hasattr(engine, "scoped_conditioning"):
        with engine.scoped_conditioning(first_frame=engine.first_frame, last_frame=engine.last_frame):
            _run_encode_loop()
    else:
        saved_first = engine.first_frame
        saved_last = engine.last_frame
        try:
            _run_encode_loop()
        finally:
            engine.first_frame = saved_first
            engine.last_frame = saved_last

    if len(missing_cond) > 1:
        print(
            f"[MiniMax H3] Pre-encoded {len(missing_cond)} unique prompt(s) for remaining windows "
            "(avoids reloading text encoder)"
        )
    return len(missing_cond)


def mask_noise_for_pin(
    shapes,
    raw_noise: torch.Tensor,
    pinned_video: torch.Tensor | None,
    video_mask: torch.Tensor | None,
    *,
    device,
    dtype,
    pinned_audio: torch.Tensor | None = None,
    audio_mask: torch.Tensor | None = None,
    audio_scale: float = 1.0,
) -> torch.Tensor:
    """Stamp pinned video (and optional audio) latent positions into initial noise for bit-exact CONST flow matching."""
    has_video_pin = video_mask is not None and pinned_video is not None
    has_audio_pin = audio_mask is not None and pinned_audio is not None
    if not has_video_pin and not has_audio_pin:
        return raw_noise
    noise_v, noise_a = shapes.unpack(raw_noise[:1])
    if has_video_pin:
        mask_dev = video_mask.to(device=device, dtype=dtype).clamp(0.0, 1.0)
        pin_dev = pinned_video.to(device=device, dtype=dtype)
        noise_v = pin_dev + mask_dev * (noise_v - pin_dev)
    if has_audio_pin and noise_a.numel():
        am = audio_mask.to(device=device, dtype=dtype)
        pin_a = pinned_audio.to(device=device, dtype=dtype) * float(audio_scale)
        noise_a = torch.where(am > 0, noise_a, pin_a)
    return shapes.pack(noise_v, noise_a).to(device=device, dtype=dtype)


def run_masked_euler_pass(
    p,
    engine,
    *,
    video_latent: torch.Tensor,
    audio_scaled: torch.Tensor,
    video_mask: torch.Tensor | None,
    audio_mask: torch.Tensor | None = None,
    width: int,
    height: int,
    seed: int,
    shape,
    sigmas: list[float],
    cur_c,
    cur_uc,
    image_cond,
    setup_attention_fn,
    reserve_video_fn,
    reserve_low_rank_fn=None,
    init_dev,
    init_dtype,
    phase_name: str,
    stage_name: str,
    log_line: str = "",
    force_cfg_one: bool = False,
    evict_lora_on_end: bool = True,
    unet_holder: list | None = None,
    prepare_unet_fn: Callable[[], None] | None = None,
    schedule_override_fn: Callable[[list[float]], Callable] | None = None,
    end_sampling_fn: Callable | None = None,
    init_noise_video: torch.Tensor | None = None,
):
    """Shared masked Euler sampling pass with uniform OOM recovery and UNet/shift/Veda cleanup."""
    from modules import sd_samplers

    from . import continuation_runner
    from .native import oom_diag, oom_recovery, patches
    from .native.veda import bridge as veda_bridge

    generation = engine.generation
    prev_unet = engine.forge_objects.unet
    prev_shift_v = getattr(engine, "video_shift", 12.0)
    prev_shift_a = getattr(engine, "audio_shift", 3.0)

    p_s2 = copy.copy(p)
    if force_cfg_one:
        p_s2.cfg_scale = 1.0

    if video_mask is not None:
        generation.pinned_video = video_latent.to(device=init_dev, dtype=init_dtype)
        generation.video_denoise_mask = video_mask.to(device=init_dev, dtype=torch.float32)
    if audio_mask is not None:
        generation.audio_denoise_mask = audio_mask.to(device=init_dev, dtype=torch.float32)

    try:
        setup_attention_fn(p)
        if prepare_unet_fn is not None:
            prepare_unet_fn()
        if reserve_low_rank_fn is not None:
            reserve_low_rank_fn(p_s2)
        reserve_video_fn(p_s2)
        if unet_holder is not None:
            unet_holder[:] = [engine.forge_objects.unet]

        packed_init = generation.shapes.pack(video_latent, audio_scaled)
        s2_steps = len(sigmas)

        p_s2.width = width
        p_s2.height = height
        p_s2.steps = s2_steps
        p_s2.denoising_strength = 0.99
        p_s2.sampler_name = "Euler"
        if schedule_override_fn is not None:
            p_s2.sampler_noise_scheduler_override = schedule_override_fn(sigmas)
        p_s2.seeds = [seed]
        p_s2.rng = continuation_runner.build_window_rng(p, shape, seed)
        pin_audio_val = getattr(generation, "pinned_audio", None) if audio_mask is not None else None
        pin_audio_scale = float(getattr(generation, "audio_scale", 1.0))

        def _make_stage2_noise() -> torch.Tensor:
            raw = p_s2.rng.next().to(device=init_dev, dtype=init_dtype)
            if init_noise_video is not None:
                nv, na = generation.shapes.unpack(raw[:1])
                cand = init_noise_video.to(device=init_dev, dtype=init_dtype)
                if cand.shape == nv.shape:
                    raw = generation.shapes.pack(cand, na).to(device=init_dev, dtype=init_dtype)
            return mask_noise_for_pin(
                generation.shapes,
                raw,
                video_latent,
                video_mask,
                device=init_dev,
                dtype=init_dtype,
                pinned_audio=pin_audio_val,
                audio_mask=audio_mask,
                audio_scale=pin_audio_scale,
            )

        stage2_noise = _make_stage2_noise()
        packed_dev = packed_init.to(device=init_dev, dtype=init_dtype)
        p_s2.init_latent = packed_dev

        sampler = sd_samplers.create_sampler("Euler", engine)
        if log_line:
            print(log_line)

        def _re_reserve(_attempt: int) -> None:
            nonlocal stage2_noise
            reserve_video_fn(p_s2)
            if unet_holder is not None:
                unet_holder[:] = [engine.forge_objects.unet]
            p_s2.rng = continuation_runner.build_window_rng(p, shape, seed)
            stage2_noise = _make_stage2_noise()

        def _sample():
            if continuation_runner.is_interrupted():
                return None
            patches.begin_sampling()
            try:
                with oom_diag.phase(phase_name):
                    return sampler.sample_img2img(
                        p_s2, packed_dev, stage2_noise, cur_c, cur_uc,
                        steps=s2_steps, image_conditioning=image_cond,
                    )
            finally:
                if end_sampling_fn is not None:
                    end_sampling_fn(patches, evict_lora=evict_lora_on_end)
                else:
                    from .video_hires_refine import _end_sampling

                    _end_sampling(patches, evict_lora=evict_lora_on_end)

        refined = oom_recovery.run_window_stage(stage_name, _sample, on_retry=_re_reserve)
        if continuation_runner.is_interrupted():
            return None
        return refined
    finally:
        if video_mask is not None and getattr(engine, "generation", None) is not None:
            engine.generation.pinned_video = None
            engine.generation.video_denoise_mask = None
        if audio_mask is not None and getattr(engine, "generation", None) is not None:
            engine.generation.audio_denoise_mask = None
        engine.forge_objects.unet = prev_unet
        if hasattr(engine, "set_flow_shifts"):
            engine.set_flow_shifts(prev_shift_v, prev_shift_a)
        veda_bridge.finish_if_active(getattr(engine, "generation", None))
