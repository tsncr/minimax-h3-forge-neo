"""Per-run model, LoRA, PDD, Veda, FunControl, VRAM reserve, progress, and Bridge BG-lock setup."""

from . import detail, extend, frame_line, references, spot_repair, video_hires
from .contracts import (
    H3_IMAGE,
    STILL_VARIANTS,
    VARIANT_LABELS,
    H3Error,
)
from .models import image_grid
from .native.veda import bridge as veda_bridge
from .panel_args import generation_sizes
from .run_state import ensure_run_state, get_run_state


def _set_frame_instruction(p, engine, request):
    """With a first or last frame and the panel's box on, the engine puts MiniMax's instruction line in front of the
    prompt it encodes (frame_line.py); the prompt itself stays as written, in the infotext too."""
    state = get_run_state(p)
    added = bool(state.media.frame_instruction) if state is not None else False
    engine.set_frame_instruction(added, request.frames)
    if not request.keyframes:
        return
    p.extra_generation_params[frame_line.INFOTEXT] = frame_line.ON if added else frame_line.OFF
    if added:
        prompts = getattr(p, "all_prompts", None)
        prompt = prompts[0] if prompts else p.prompt
        line = frame_line.line(prompt, request.first_frame, request.last_frame, request.frames)
        print(f"[MiniMax H3] frame instruction added before the prompt: {line}" if line else
              "[MiniMax H3] the prompt already has the frame instruction")


def _use_ph3_sampling(p):
    """P-H3-Image samples on its checkpoint's own sigma grid (8 steps; another count reads the same curve), whatever the
    Schedule type, as ComfyUI's ManualSigmas does in its workflows."""
    from .native import ph3
    p.sampler_noise_scheduler_override = ph3.sigmas
    p.extra_generation_params["H3 Variant"] = "P-H3-Image"
    p.extra_generation_params["H3 Sigmas"] = "P-H3-Image grid"
    advice = []
    if getattr(p, "steps", ph3.STEPS) != ph3.STEPS:
        advice.append(f"{ph3.STEPS} steps")
    if getattr(p, "sampler_name", "Euler") != "Euler":
        advice.append("the Euler sampler")
    if getattr(p, "cfg_scale", 1.0) != 1.0:
        advice.append("CFG 1")
    note = f"; it is made for {', '.join(advice)}" if advice else ""
    print(f"[MiniMax H3] P-H3-Image samples on its own sigma grid with both shifts at 1 (Schedule type is not used){note}")


def _use_h3_image_sampling(p, engine):
    """MiniMax-H3-Image samples with no shift, and its PDD heads follow the sigma grid they were distilled on (from the
    checkpoint's metadata, MiniMax's published one when the file has none), whatever the schedule.

    Every sampler and Schedule type runs as Forge runs it. Forge's own schedules read the sigma table, which follows
    the grid (native/sampling.py), as ComfyUI's MiniMaxH3ImageModelSampling does: Simple at 6 steps is MiniMax's
    reference recipe. Its last step, at sigma 0.232, leaves speckle with Euler and Heun (aoleg's same-seed tests in #8),
    and not with the H3-Image LCM sampler (native/lcm.py), which noises each clean estimate afresh: the h3i default. The
    H3-Image schedules (native/schedules.py) end the last model evaluation at sigma 0.42, for Euler and Heun."""
    from .native import h3_image, schedules
    state = ensure_run_state(p)
    path = state.checkpoint
    grid = (image_grid(path) if path else None) or h3_image.PDD_SIGMAS
    engine.set_image_grid(grid)
    scheduler = getattr(p, "scheduler", None)
    schedule = schedules.find(scheduler)
    p.extra_generation_params["H3 Variant"] = "MiniMax-H3-Image"
    advice = []
    if schedule is None and getattr(p, "sampler_name", "") in ("Euler", "Heun"):
        advice.append(f"the H3-Image LCM sampler on this schedule, or an H3-Image schedule with {p.sampler_name} "
                      f"({scheduler} follows the checkpoint's own grid, whose last sigma leaves speckle with "
                      f"{p.sampler_name})")
    if getattr(p, "cfg_scale", 1.0) != 1.0:
        advice.append("CFG 1 (it is distilled without guidance)")
    name = schedule[1] if schedule is not None else scheduler
    note = f"; it is made for {', '.join(advice)}" if advice else ""
    print(f"[MiniMax H3] MiniMax-H3-Image samples on the {name} schedule with no shift{note}")
    output, canvas, _ = generation_sizes(p, state.request)
    if canvas != output:
        print(f"[MiniMax H3] {output[0]}x{output[1]} is below 4 MP: generating at {canvas[0]}x{canvas[1]} and scaling "
              "down with an exact area filter (Settings > MiniMax H3)")
    else:
        size = h3_image.size_advice(*output)
        if size:
            print(f"[MiniMax H3] {size}")


def _clear_bridge_bg_lock(p) -> None:
    state = get_run_state(p)
    if state is None or not state.spot_repair.bridge_bg_pinned:
        return
    engine = getattr(p, "sd_model", None)
    generation = getattr(engine, "generation", None)
    if generation is not None:
        generation.pinned_video = None
        generation.video_denoise_mask = None
    state.spot_repair.bridge_bg_pinned = False


def _apply_bridge_bg_lock(p, engine, job, continuation) -> None:
    state = ensure_run_state(p)
    cont_source = state.continuation.source
    end_source = state.continuation.end_source
    generation = getattr(engine, "generation", None)
    if cont_source is None or end_source is None or generation is None:
        return
    spec = job.spec
    if not spec.keyframes_b64:
        return
    first_key = sorted(spec.keyframes_b64.keys(), key=lambda k: int(k) if str(k).isdigit() else 0)[0]
    raw_mask = spot_repair.decode_mask_b64(spec.keyframes_b64[first_key], job.width, job.height)
    refined = spot_repair.apply_spatial_refinement(
        raw_mask, grow_px=spec.grow_px, feather_px=spec.feather_px, invert=spec.invert
    )
    target_lat_t = int(generation.shapes.video[2])
    ov_lat_t = extend.overlap_latent_t(continuation.overlap_frames)
    pinned_v, denoise_m = spot_repair.build_bridge_bg_lock_tensors(
        cont_source.video_latent, end_source.video_latent, target_lat_t, ov_lat_t, refined
    )
    generation.pinned_video = pinned_v
    generation.video_denoise_mask = denoise_m
    state.spot_repair.bridge_bg_pinned = True
    p.extra_generation_params[spot_repair.INFOTEXT] = spot_repair.job_summary(job)


def select_end_overlap_pin_guides(continuation, guides):
    """Return `(start_guide, end_guide, remaining_guides)` for end-overlap pinning (loop, backward, bridge)."""
    if continuation is None or guides is None:
        return None, None, guides
    is_latent_loop = bool(getattr(continuation, "is_loop", False) and getattr(continuation, "continue_from", ""))
    if is_latent_loop and isinstance(guides, list) and len(guides) == 2:
        return guides[0], guides[1], None
    if getattr(continuation, "is_backward", False) and isinstance(guides, dict):
        return None, guides, None
    if getattr(continuation, "is_bridge", False) and isinstance(guides, list) and len(guides) == 2:
        return None, guides[1], [guides[0]]
    return None, None, guides


def apply_end_overlap_pin(p, engine, continuation, end_guide, *, start_guide=None) -> bool:
    """Pin an End latent's overlap into [-ov_lat:] (and optional Start overlap into [:ov_lat]).

    Auto-defers whenever Spot-Repair Studio's `bridge_bg_lock` is already active.
    """
    import torch

    is_loop = bool(getattr(continuation, "is_loop", False))
    if continuation is None or not (getattr(continuation, "pin_end_overlap", False) or is_loop) or end_guide is None:
        return False
    state = ensure_run_state(p)
    if state.spot_repair.bridge_bg_pinned:
        return False
    generation = getattr(engine, "generation", None)
    end_v = end_guide.get("latent") if isinstance(end_guide, dict) else None
    if generation is None or end_v is None:
        return False
    tgt_t = int(generation.shapes.video[2])
    end_ov = int(end_v.shape[2])
    if end_v.shape[3:] != generation.shapes.video[3:] or end_ov <= 0 or end_ov >= tgt_t:
        return False
    start_v = start_guide.get("latent") if isinstance(start_guide, dict) else None
    start_ov = 0
    if start_v is not None:
        start_ov = int(start_v.shape[2])
        if start_v.shape[3:] != generation.shapes.video[3:] or start_ov <= 0 or start_ov + end_ov >= tgt_t:
            return False
    h, w = int(generation.shapes.video[3]), int(generation.shapes.video[4])
    pinned_v = torch.zeros(generation.shapes.video, dtype=torch.float32)
    pinned_v[:, :, -end_ov:] = end_v.detach().cpu().float()
    mask_v = torch.ones((1, 1, tgt_t, h, w), dtype=torch.float32)
    mask_v[:, :, -end_ov:] = 0.0
    if start_v is not None and start_ov > 0:
        pinned_v[:, :, :start_ov] = start_v.detach().cpu().float()
        mask_v[:, :, :start_ov] = 0.0
    generation.pinned_video = pinned_v
    generation.video_denoise_mask = mask_v
    end_a = end_guide.get("audio_latent")
    start_a = start_guide.get("audio_latent") if isinstance(start_guide, dict) else None
    total_a = int(generation.shapes.audio[-1])
    if total_a > 0 and (end_a is not None or start_a is not None):
        pinned_a = torch.zeros(generation.shapes.audio, dtype=torch.float32)
        mask_a = torch.ones(
            (1, 1, generation.shapes.audio[2], generation.shapes.audio[3]),
            dtype=torch.float32,
        )
        end_at = 0
        if end_a is not None:
            end_a_cpu = end_a.detach().cpu().float()
            end_at = min(int(end_a_cpu.shape[-1]), total_a - 1)
            if end_at > 0:
                pinned_a[..., -end_at:] = end_a_cpu[..., :end_at]
                mask_a[..., -end_at:] = 0.0
        start_at = 0
        if start_a is not None:
            start_a_cpu = start_a.detach().cpu().float()
            max_start_at = max(0, total_a - end_at - 1)
            start_at = min(int(start_a_cpu.shape[-1]), max_start_at)
            if start_at > 0:
                pinned_a[..., :start_at] = start_a_cpu[..., -start_at:]
                mask_a[..., :start_at] = 0.0
        if end_at > 0 or start_at > 0:
            generation.pinned_audio = pinned_a
            generation.audio_denoise_mask = mask_a
    state.continuation.end_overlap_pinned = True
    return True


def clear_end_overlap_pin(p) -> None:
    """Clear in-place end-overlap pin tensors from `engine.generation` (unless owned by bridge_bg_lock)."""
    state = get_run_state(p)
    if state is None or not state.continuation.end_overlap_pinned:
        return
    if not state.spot_repair.bridge_bg_pinned:
        engine = getattr(p, "sd_model", None)
        generation = getattr(engine, "generation", None)
        if generation is not None:
            generation.pinned_video = None
            generation.video_denoise_mask = None
            generation.pinned_audio = None
            generation.audio_denoise_mask = None
    state.continuation.end_overlap_pinned = False




def _configure_run_progress(p, request, engine, vh, vh_draft, continuation, vh_decoupled: bool) -> None:
    """Set Forge's job_count and total_tqdm total on iteration 0 so multi-window bars stay accurate."""
    from .native import progress as h3_progress

    if int(getattr(p, "iteration", 0) or 0) != 0:
        return
    state = ensure_run_state(p)
    n_iter = max(1, int(getattr(p, "n_iter", 1) or 1))
    s2_steps = 0
    if vh is not None and request.output == "Video":
        try:
            pdd_heads = engine.pdd_heads() if hasattr(engine, "pdd_heads") else 1
            s2_steps = len(
                video_hires.build_stage2_sigmas(
                    vh.refiner,
                    vh.steps,
                    vh.strength,
                    getattr(engine, "video_shift", 7.0),
                    pdd_heads=pdd_heads,
                )
            )
        except Exception:
            s2_steps = max(1, int(getattr(vh, "steps", 1) or 1))

    if vh is not None and vh.is_from_latent and request.output == "Video":
        n_win = max(1, len(state.video_hires.windows or ()))
        total_jobs = (n_win + (1 if vh_decoupled else 0)) * n_iter
        h3_progress.configure_jobs(total_jobs, total_steps=max(1, s2_steps) * n_win * n_iter)
        state.progress_jobs_per_window = 1
    elif continuation is not None and continuation.windows > 1 and request.output == "Video":
        has_s2 = bool(vh is not None and vh_draft is not None)
        jobs_per_win = 2 if has_s2 else 1
        win_steps = max(1, int(getattr(p, "steps", 1) or 1)) + (s2_steps if has_s2 else 0)
        h3_progress.configure_jobs(
            continuation.windows * jobs_per_win * n_iter,
            total_steps=continuation.windows * win_steps * n_iter,
        )
        state.progress_jobs_per_window = jobs_per_win
    elif vh is not None and vh_draft is not None and request.output == "Video":
        win_steps = max(1, int(getattr(p, "steps", 1) or 1)) + s2_steps
        h3_progress.configure_jobs(2 * n_iter, total_steps=win_steps * n_iter)
        state.progress_jobs_per_window = 2
    else:
        state.progress_jobs_per_window = 1


def _is_from_latent_decoupled_eligible(p, request, engine) -> bool:
    """Return True when multi-window `From latent` can run the 4-phase decoupled pipeline (skipping Window 1 VAE)."""
    state = get_run_state(p)
    if state is None:
        return False
    sr_job = state.spot_repair.job
    if getattr(getattr(sr_job, "spec", None), "mode", None) == "repair":
        return False
    vh = state.video_hires.settings
    vh_windows = state.video_hires.windows or ()
    if vh is None or not vh.is_from_latent or len(vh_windows) <= 1:
        return False
    if request.output != "Video":
        return False
    source_state = state.video_hires.source
    if source_state is None or getattr(source_state, "video_latent", None) is None:
        return False
    video_vae = getattr(getattr(engine, "forge_objects", None), "vae", None)
    return bool(
        video_vae is not None
        and callable(getattr(getattr(video_vae, "first_stage_model", None), "decode", None))
    )


PDMD_SAMPLERS = ("Euler", "LCM", "H3-Image LCM")


def _use_pdmd(p, request):
    """Wan2GP's pDMD LoRA on MiniMax-H3-Image or P-H3-Image (native/pdmd.py): away from the model's native step count
    (6 and 8) the steps follow the schedule the LoRA is trained on, flow shift 12 whatever the Schedule type, as
    Wan2GP samples it; on MiniMax-H3-Image each step weighs the output heads by the share of their interval it
    covers. Known only now: Forge loads the LoRAs after the scripts' process()."""
    from .native import pdmd
    engine = p.sd_model
    measure = getattr(engine, "pdmd_strength", None)
    if request.variant not in STILL_VARIANTS or measure is None:
        return
    strength = measure()
    if strength <= 0.0:
        return
    if request.variant == H3_IMAGE:
        engine.generation.head_overlap = True
    steps = int(getattr(p, "steps", 0) or 0)
    native = pdmd.NATIVE_STEPS[request.variant]
    label = VARIANT_LABELS[request.variant]
    if steps == native:
        p.extra_generation_params[pdmd.INFOTEXT] = "native schedule"
        print(f"[MiniMax H3] pDMD LoRA at {native} steps: {label} keeps its own schedule (2 or 4 steps use the LoRA's)")
        return
    p.sampler_noise_scheduler_override = pdmd.sigmas
    p.extra_generation_params[pdmd.INFOTEXT] = f"flow shift {pdmd.SHIFT:g}"
    p.extra_generation_params["H3 Sigmas"] = "pDMD"
    advice = []
    if strength != 1.0:
        advice.append("LoRA weight 1")
    if getattr(p, "sampler_name", "Euler") not in PDMD_SAMPLERS:
        # Wan2GP offers Euler (its profiles' default) and an LCM that noises each step afresh
        advice.append("the Euler or an LCM sampler")
    if getattr(p, "cfg_scale", 1.0) != 1.0:
        advice.append("CFG 1")
    note = f"; it is made for {', '.join(advice)}" if advice else ""
    print(f"[MiniMax H3] pDMD LoRA: {label} samples {steps} steps on the LoRA's schedule, flow shift {pdmd.SHIFT:g} "
          f"(Schedule type is not used){note}")


PI_H3_SAMPLERS = ("Euler",)


def _use_pi_h3(p, request):
    """Lakonik's pi-H3 adapter (native/pi_h3.py): its own schedule in 2 or 4 steps, whatever the Schedule type, and
    both flow shifts at 12 / 3, whatever the Shift slider and the Audio shift. Known only now: Forge loads the LoRAs
    after the scripts' process()."""
    from .native import pi_h3
    engine = p.sd_model
    if request.variant in STILL_VARIANTS:
        return
    strength = pi_h3.strength(engine.forge_objects.unet)
    if strength <= 0.0:
        return
    engine.set_flow_shifts(pi_h3.SHIFT_VIDEO, pi_h3.SHIFT_AUDIO)
    p.sampler_noise_scheduler_override = pi_h3.sigmas
    steps = int(getattr(p, "steps", 0) or 0)
    p.extra_generation_params[pi_h3.INFOTEXT] = f"flow shift {pi_h3.SHIFT_VIDEO:g} / {pi_h3.SHIFT_AUDIO:g}"
    p.extra_generation_params["H3 Sigmas"] = "pi-H3"
    advice = []
    if steps not in pi_h3.STEPS:
        advice.append("2 or 4 steps (the adapter's own count)")
    if strength != 1.0:
        advice.append("weight 1")
    if getattr(p, "sampler_name", "Euler") not in PI_H3_SAMPLERS:
        advice.append("the Euler sampler")
    if getattr(p, "cfg_scale", 1.0) != 1.0:
        advice.append("CFG 1")
    note = f"; it is made for {', '.join(advice)}" if advice else ""
    print(f"[MiniMax H3] pi-H3 adapter: {steps} steps on its own schedule, flow shift {pi_h3.SHIFT_VIDEO:g} for the "
          f"video and {pi_h3.SHIFT_AUDIO:g} for the audio (Schedule type, Shift and Audio shift are not used){note}")


def _has_loras(unet) -> bool:
    return bool(getattr(unet, "patches", None)) or any((getattr(unet, "weight_wrapper_patches", None) or {}).values())


def _use_better_sound(p, request):
    """The panel's Better sound box (native/better_sound.py): the engine redoes the clip's audio without the LoRAs when
    there is audio to redo and something to leave out."""
    from .native import better_sound
    engine = p.sd_model
    engine.better_sound = False
    state = get_run_state(p)
    if state is None or not state.better_sound_requested:
        return
    reason = None
    if request.variant in STILL_VARIANTS or request.frames == 1:
        reason = "a still image has no sound"
    elif not request.include_audio:
        reason = "Include generated audio is off"
    elif state.media.soundtrack is not None:
        reason = "the video keeps a source's own sound"
    elif state.fast:
        reason = "FastH3 is distilled itself, there is no normal H3 to redo the sound with"
    elif not _has_loras(engine.forge_objects.unet):
        reason = "no LoRA is applied, so the sound already comes from the normal H3"
    if reason:
        print(f"[MiniMax H3] Better sound is not used: {reason}")
        return
    engine.better_sound = True
    p.extra_generation_params[better_sound.INFOTEXT] = "on"
    print(f"[MiniMax H3] Better sound: after decoding, H3 redoes the audio without the LoRAs in {better_sound.STEPS} "
          "small steps, watching the clip")


def _keep_draft(p):
    """The first pass of Regenerate 2K Detail: its sampler's result is kept for the detail pass, which Forge only hands a
    resized copy of it (a Latent upscale of the packed latent, meaningless for H3)."""
    from . import sampler_hooks

    def _handler(original, restore, *args, **kwargs):
        restore()
        samples = original(*args, **kwargs)
        ensure_run_state(p).detail.draft_latent = samples.detach()
        return samples

    sampler_hooks.wrap_sampler(p, _handler, attr="sample")


def _upscaled_draft(p, width, height):
    """The first pass's video latent doubled by the latent upscaler, with its audio rows (empty, or a still's two)."""
    generation = getattr(p.sd_model, "generation", None)
    state = get_run_state(p)
    draft = state.detail.draft_latent if state is not None else None
    if draft is None or generation is None:
        raise H3Error("Regenerate 2K Detail: the first pass's latent did not reach the detail pass. Check the console "
                      "for an earlier error.")
    video, audio = generation.shapes.unpack(draft[:1].float().cpu())
    _, upscaler = state.detail.files
    return detail.upscale_latent(video, height // 16, width // 16, upscaler), audio


def _detail_references(p, request, width, height):
    """P-H3-Image encodes an edit's pictures at the generated area: the detail pass takes them at its own, as Wan2GP's
    phase 2 does. MiniMax-H3-Image sizes them whatever the output, and a text-to-image request has none."""
    state = get_run_state(p)
    images = state.media.reference_images if state is not None else None
    if request.mode != "ref2va" or not images:
        return
    p.sd_model.set_references([references.prepare(image, width, height) for image in images])


def _start_detail_pass(p, plan, draft):
    """The detail pass on Forge's hires pass: the Regenerate 2K LoRA on this pass's UNet, the detail sigmas in place of
    the schedule, and the upscaled latent in place of the one Forge resized."""
    from . import sampler_hooks

    engine = p.sd_model
    video, audio = draft
    packed = engine.generation.shapes.pack(video, audio.to(video.dtype))
    lora, _ = ensure_run_state(p).detail.files
    detail.apply_lora(engine, lora)
    p.sampler_noise_scheduler_override = detail.schedule(plan)

    def _handler(original, restore, p_, x, noise, *args, **kwargs):
        restore()
        return original(p_, packed.to(device=noise.device, dtype=noise.dtype), noise, *args, **kwargs)

    sampler_hooks.wrap_sampler(p, _handler, attr="sample_img2img")
    print(f"[MiniMax H3] Regenerate 2K Detail pass: {plan.width}x{plan.height}, sigmas "
          f"{', '.join(f'{s:.4g}' for s in plan.sigmas)}")


def _note_pdd(p):
    """An Acc LoRA (alibaba-pai's PDD, Kijai's ComfyUI conversion) brings a bank of output heads, one per stretch of
    the schedule; each step blends the heads it spans for one Euler step, so other samplers mix its velocities."""
    heads = p.sd_model.pdd_heads()
    if heads == 1:
        return
    p.extra_generation_params["H3 PDD heads"] = heads
    if p.sampler_name != "Euler":
        print(f"[MiniMax H3] Acc (PDD) LoRA with {heads} heads: it is made for the Euler sampler and its step count "
              f"(8 for the Acc 8-Step LoRAs); {p.sampler_name} mixes its velocities")


def _add_control(p):
    """Forge loads the Fun ControlNet next to the DiT for sampling, as its own ControlNet extension does: an extra
    model patcher on this generation's copy of the UNet patcher, with VRAM kept free for the control stream."""
    engine = p.sd_model
    controls = getattr(engine.generation, "controls", None)
    if not controls:
        return
    orig_unet = engine.forge_objects.unet
    unet = orig_unet.clone()
    prev_video = int(getattr(orig_unet, "_h3_video_reserve", 0) or 0)
    if prev_video:
        unet._h3_video_reserve = prev_video
    prev_lr = int(getattr(orig_unet, "_h3_low_rank_reserve", 0) or 0)
    if prev_lr:
        unet._h3_low_rank_reserve = prev_lr
    unet.add_extra_model_patcher_during_sampling(engine.control_model[1])
    shapes = engine.generation.shapes
    tokens = shapes.video_size // 24 // 4 + shapes.audio[-1] * 2
    # the hidden state the streams start from, then each control stream and one block output of it, in the DiT's
    # 16-bit compute dtype
    states = 1 + 2 * len(controls)
    unet.add_extra_preserved_memory_during_sampling(states * tokens * unet.model.diffusion_model.hidden_size * 2)
    engine.forge_objects.unet = unet


def _reserve_low_rank(p):
    """LoRAs on H3's quantized layers run on the fly as a low-rank term beside the quantized matmul (native/lora.py),
    whose update Forge does not count: a turbo LoRA's on mlp.fc1 ran a 48 GB card out of memory at 1344x768, 124 frames.
    The update goes in pieces of a fixed size, which is reserved here with Forge's own estimate."""
    from .native import lora
    engine = p.sd_model
    orig_unet = engine.forge_objects.unet
    reserved = int(lora.reserve_bytes(orig_unet) or 0)
    prev_lr = int(getattr(orig_unet, "_h3_low_rank_reserve", 0) or 0)
    delta = reserved - prev_lr
    if delta <= 0:
        return
    unet = orig_unet.clone()
    prev_video = int(getattr(orig_unet, "_h3_video_reserve", 0) or 0)
    if prev_video:
        unet._h3_video_reserve = prev_video
    unet._h3_low_rank_reserve = reserved
    unet.add_extra_preserved_memory_during_sampling(delta)
    engine.forge_objects.unet = unet


def _reserve_still(p):
    """A still's packed latent is a single frame, from which Forge reserves too little: next to a resident text encoder
    P-H3-Image ran out of VRAM and crashed the video driver (#8). The DiT's whole sequence, the image, the references
    and the prompt, is reserved per token instead (ported from aoleg's fork), so the text encoder leaves VRAM when the
    two do not fit together."""
    from .native import block_prefetch
    from .native.engine import still_sampling_memory, still_sampling_tokens
    engine = p.sd_model
    reserved = still_sampling_memory(engine.generation)
    if getattr(engine.generation, "async_prefetch", False):
        reserved += block_prefetch.reserve_bytes(engine.forge_objects.unet)
    unet = engine.forge_objects.unet.clone()
    unet.add_extra_preserved_memory_during_sampling(reserved)
    engine.forge_objects.unet = unet
    print(f"[MiniMax H3] keeping {reserved / 2**30:.1f} GiB of VRAM free for sampling "
          f"({still_sampling_tokens(engine.generation)} tokens at most)")


def _reserve_video(p):
    """Reserve accurate chunked working VRAM for video sampling without double-counting Forge's baseline.

    Idempotent across retries and multi-window loops: tracks `_h3_video_reserve` on the UNet patcher
    and adds only the positive delta when the required reserve grows.
    """
    engine = getattr(p, "sd_model", None)
    generation = getattr(engine, "generation", None)
    forge_objects = getattr(engine, "forge_objects", None)
    if generation is None or forge_objects is None or getattr(forge_objects, "unet", None) is None:
        return
    from .native import block_prefetch, oom_recovery
    from .native.engine import video_sampling_memory
    if getattr(generation, "veda", None) is not None:
        attn_mode = "veda"
    elif getattr(generation, "sparse", None) is not None:
        attn_mode = "sparse"
    else:
        attn_mode = "dense"
    target = video_sampling_memory(generation, attention_mode=attn_mode) + oom_recovery.extra_video_reserve_bytes()
    orig_unet = forge_objects.unet
    if getattr(generation, "async_prefetch", False):
        target += block_prefetch.reserve_bytes(orig_unet)
    prev_extra = int(getattr(orig_unet, "_h3_video_reserve", 0) or 0)
    base = 0
    try:
        from modules import shared
        cfg = float(getattr(p, "cfg_scale", 1.0) or 1.0)
        batch = 2 if (cfg != 1.0 and getattr(shared, "batch_cond_uncond", True)) else 1
        packed = generation.shapes.video_size + (
            generation.shapes.audio[1] * generation.shapes.audio[2] * generation.shapes.audio[3]
            if len(generation.shapes.audio) >= 4 else 0
        )
        base = int(orig_unet.model.memory_required([batch, 1, 1, packed]))
    except Exception:
        base = 0
    extra = max(0, target - base)
    delta = extra - prev_extra
    if delta > 0:
        unet = orig_unet.clone()
        unet.add_extra_preserved_memory_during_sampling(delta)
        unet._h3_video_reserve = extra
        prev_lr = int(getattr(orig_unet, "_h3_low_rank_reserve", 0) or 0)
        if prev_lr:
            unet._h3_low_rank_reserve = prev_lr
        forge_objects.unet = unet


def _set_sparse_attention(p):
    """Configure Veda, H3 Sparse (0-100%), or Forge's Sparse Attention Integrated on the current generation."""
    from .native import sparse
    engine = p.sd_model
    generation = getattr(engine, "generation", None)
    if generation is None:
        return
    generation.veda = None
    generation.sparse = None
    state = get_run_state(p)
    request = state.request if state is not None else None
    video_output = request is None or request.output == "Video"
    attn_mode = (state.attention_mode if state is not None and state.attention_mode else veda_bridge.ATTN_DEFAULT)
    if video_output and attn_mode == veda_bridge.ATTN_VEDA:
        vtok = veda_bridge.generation_video_tokens(generation)
        if 0 < vtok < veda_bridge.MIN_VIDEO_TOKENS:
            print(
                f"[MiniMax H3] Veda skipped on small grid ({vtok} video tokens < {veda_bridge.MIN_VIDEO_TOKENS}); "
                "using dense attention to avoid small-grid wobble"
            )
            return
        mode = request.mode if request is not None else getattr(engine, "mode", "fl2va")
        opts = (state.veda_options if state is not None and state.veda_options is not None else veda_bridge.VedaOptions())
        generation.veda = veda_bridge.create_runner(mode, opts, auto_download=True)
        print(f"[MiniMax H3] Veda Sparse Attention enabled ({mode}, {opts.video_sparsity} video / {opts.ref_sparsity} ref)")
        return
    if video_output and attn_mode == veda_bridge.ATTN_H3_SPARSE:
        vsa = bool(state.fast) if state is not None else False
        generation.sparse = sparse.SparseAttention(
            tau=1.25,
            topk_ratio=sparse.VSA_KEEP_RATIO if vsa else 0.0,
            vsa=vsa,
            sigma_start=float("inf"),
            sigma_end=0.0,
        )
        label = "VSA 10%, as FastH3 was trained" if vsa else "0-100%, text/keyframes/audio exact"
        print(f"[MiniMax H3] H3 Sparse attention enabled ({label})")
        return
    settings = sparse.script_settings(p)
    if settings is None:
        return
    vsa = bool(state.fast) if state is not None else False
    predictor = engine.forge_objects.unet.model.predictor
    generation.sparse = sparse.from_settings(settings, predictor.percent_to_sigma, vsa=vsa)
    mode = "VSA, as FastH3 was trained" if vsa else "text, picture and audio rows exact"
    print(f"[MiniMax H3] Sparse Attention Integrated: H3 sparse attention ({mode})")



def _finish_veda(p):
    engine = getattr(p, "sd_model", None)
    veda_bridge.finish_if_active(getattr(engine, "generation", None))


