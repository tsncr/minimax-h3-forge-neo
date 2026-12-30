"""H3 inside Forge's own txt2img flow, through script callbacks.

Forge loads the model (native/patches.py registers it), samples and decodes as usual. The callbacks here turn the
Frames control into H3's length, give the sampler the packed video+audio noise, and write the MP4 with sound.
"""

from dataclasses import replace as dc_replace
from fractions import Fraction

from . import (
    blank_reference,
    continuation_runner,
    detail,
    extend,
    infotext,
    keyframes,
    references,
    spot_repair,
    temporal_desmear,
    video_hires,
    video_save,
)
from . import upscale as upscale_module
from .contracts import (
    AUDIO_SHIFT,
    FPS,
    GENERATED_SOUNDTRACK,
    H3_IMAGE,
    MIN_FRAMES,
    PH3_IMAGE,
    PH3_SHIFT,
    STILL_VARIANTS,
    VARIANT_LABELS,
    GenerationRequest,
    H3Error,
    max_references,
    set_pending_error,
)
from .infotext import wrap_image_data as wrap_image_data
from .media import export_video as export_video
from .media import find_ffmpeg
from .media import stitch_videos as stitch_videos
from .models import inspect_model, resolve_components
from .native.veda import bridge as veda_bridge
from .panel_args import (
    API_DEFAULT_DISTILLED_CFG as API_DEFAULT_DISTILLED_CFG,
)
from .panel_args import CONTROL2_OFF as CONTROL2_OFF
from .panel_args import (
    EMBED_MP4_METADATA_SETTING as EMBED_MP4_METADATA_SETTING,
)
from .panel_args import (
    GENERATION_SIZE_INFOTEXT as GENERATION_SIZE_INFOTEXT,
)
from .panel_args import (
    LATENT_UPSCALE as LATENT_UPSCALE,
)
from .panel_args import (
    OUTPUT_SCALE_SETTING as OUTPUT_SCALE_SETTING,
)
from .panel_args import (
    OUTPUT_SCALES as OUTPUT_SCALES,
)
from .panel_args import (
    PANEL_ACCEL as PANEL_ACCEL,
)
from .panel_args import (
    PANEL_ANCHORS as PANEL_ANCHORS,
)
from .panel_args import (
    PANEL_ASYNC_PREFETCH as PANEL_ASYNC_PREFETCH,
)
from .panel_args import (
    PANEL_BETTER_SOUND as PANEL_BETTER_SOUND,
)
from .panel_args import (
    PANEL_BLANK as PANEL_BLANK,
)
from .panel_args import (
    PANEL_CONT_EXTRAS as PANEL_CONT_EXTRAS,
)
from .panel_args import (
    PANEL_CONT_SAVE_FULL as PANEL_CONT_SAVE_FULL,
)
from .panel_args import (
    PANEL_CONTINUATION as PANEL_CONTINUATION,
)
from .panel_args import (
    PANEL_DESMEAR as PANEL_DESMEAR,
)
from .panel_args import (
    PANEL_FRAMES as PANEL_FRAMES,
)
from .panel_args import (
    PANEL_HIRES_OVERRIDE_LORAS as PANEL_HIRES_OVERRIDE_LORAS,
)
from .panel_args import (
    PANEL_STRENGTHS as PANEL_STRENGTHS,
)
from .panel_args import (
    RELATIVE_PATHS_SETTING as RELATIVE_PATHS_SETTING,
)
from .panel_args import (
    SMALL_SIZE_AS_ASKED as SMALL_SIZE_AS_ASKED,
)
from .panel_args import (
    SMALL_SIZE_CANVAS as SMALL_SIZE_CANVAS,
)
from .panel_args import (
    SMALL_SIZE_SETTING as SMALL_SIZE_SETTING,
)
from .panel_args import (
    SMALL_SIZES as SMALL_SIZES,
)
from .panel_args import (
    checkpoint_info as checkpoint_info,
)
from .panel_args import (
    collect_control as collect_control,
)
from .panel_args import (
    control_folders as control_folders,
)
from .panel_args import (
    control_infotext as control_infotext,
)
from .panel_args import (
    control_model_path as control_model_path,
)
from .panel_args import (
    control_models as control_models,
)
from .panel_args import (
    control_summary as control_summary,
)
from .panel_args import (
    detail_plan as detail_plan,
)
from .panel_args import (
    embed_mp4_metadata as embed_mp4_metadata,
)
from .panel_args import (
    finish_preprocessor as finish_preprocessor,
)
from .panel_args import (
    generation_sizes as generation_sizes,
)
from .panel_args import (
    lora_folders as lora_folders,
)
from .panel_args import (
    module_paths as module_paths,
)
from .panel_args import (
    output_scale as output_scale,
)
from .panel_args import (
    panel_accel as panel_accel,
)
from .panel_args import (
    panel_async_prefetch as panel_async_prefetch,
)
from .panel_args import (
    panel_better_sound as panel_better_sound,
)
from .panel_args import (
    panel_continuation as panel_continuation,
)
from .panel_args import (
    panel_frames as panel_frames,
)
from .panel_args import (
    panel_media as panel_media,
)
from .panel_args import (
    panel_strengths as panel_strengths,
)
from .panel_args import (
    run_preprocessor as run_preprocessor,
)
from .panel_args import (
    script_selected as script_selected,
)
from .panel_args import (
    select_h3 as select_h3,
)
from .panel_args import (
    slider_default as slider_default,
)
from .panel_args import (
    small_size_choice as small_size_choice,
)
from .panel_args import (
    use_relative_paths as use_relative_paths,
)
from .panel_args import (
    validate_processing as validate_processing,
)
from .run_state import H3RunState, ensure_run_state, get_run_state
from .sampling_setup import (
    _add_control as _add_control,
)
from .sampling_setup import (
    _apply_bridge_bg_lock as _apply_bridge_bg_lock,
)
from .sampling_setup import (
    _clear_bridge_bg_lock as _clear_bridge_bg_lock,
)
from .sampling_setup import (
    _configure_run_progress as _configure_run_progress,
)
from .sampling_setup import (
    _detail_references as _detail_references,
)
from .sampling_setup import (
    _finish_veda as _finish_veda,
)
from .sampling_setup import (
    _has_loras as _has_loras,
)
from .sampling_setup import (
    _is_from_latent_decoupled_eligible as _is_from_latent_decoupled_eligible,
)
from .sampling_setup import (
    _keep_draft as _keep_draft,
)
from .sampling_setup import (
    _note_pdd as _note_pdd,
)
from .sampling_setup import (
    _reserve_low_rank as _reserve_low_rank,
)
from .sampling_setup import (
    _reserve_still as _reserve_still,
)
from .sampling_setup import (
    _reserve_video as _reserve_video,
)
from .sampling_setup import (
    _set_frame_instruction as _set_frame_instruction,
)
from .sampling_setup import (
    _set_sparse_attention as _set_sparse_attention,
)
from .sampling_setup import (
    _start_detail_pass as _start_detail_pass,
)
from .sampling_setup import (
    _upscaled_draft as _upscaled_draft,
)
from .sampling_setup import (
    _use_better_sound as _use_better_sound,
)
from .sampling_setup import (
    _use_h3_image_sampling as _use_h3_image_sampling,
)
from .sampling_setup import (
    _use_pdmd as _use_pdmd,
)
from .sampling_setup import (
    _use_ph3_sampling as _use_ph3_sampling,
)
from .sampling_setup import (
    _use_pi_h3 as _use_pi_h3,
)
from .sampling_setup import (
    apply_end_overlap_pin as apply_end_overlap_pin,
)
from .sampling_setup import (
    clear_end_overlap_pin as clear_end_overlap_pin,
)
from .video_export import (
    _export_and_stitch_continuation as _export_and_stitch_continuation,
)
from .video_export import (
    _finalize_continuation_checkpoints as _finalize_continuation_checkpoints,
)
from .video_export import (
    _run_continuation_windows as _run_continuation_windows,
)
from .video_export import (
    _write_video as _write_video,
)
from .video_export import (
    _write_video_sidecar as _write_video_sidecar,
)
from .video_export import (
    video_target as video_target,
)
from .video_save import (
    allowed_video_roots as allowed_video_roots,
)
from .video_save import (
    save_h3_video_files as save_h3_video_files,
)
from .video_save import (
    video_output_dirs as video_output_dirs,
)
from .video_save import (
    wrap_processed_js as wrap_processed_js,
)
from .video_save import (
    wrap_ui_save as wrap_ui_save,
)

_is_img2img = video_save.is_img2img
_safe_subfolder = video_save.safe_subfolder
_capture_continuation_sample = continuation_runner.capture_continuation_sample
_restore_continuation_sampler = continuation_runner.restore_continuation_sampler
_frames_to_uint8 = continuation_runner.frames_to_uint8
_waveform_to_numpy = continuation_runner.waveform_to_numpy
_encode_window_conditioning = continuation_runner.encode_window_conditioning

# Exported for callers referencing integration.Fraction / integration.upscale_module
_EXPORTS = (Fraction, upscale_module)


def _release_heavy_h3_attrs(p, *, keep_still_snapback: bool = False) -> None:
    """Release heavy per-run tensors/latents/restore callbacks on error or postprocess exit."""
    state = get_run_state(p)
    if state is None:
        return
    state.restore_samplers()
    state.release_heavy_payloads(keep_still_snapback=keep_still_snapback)


def before_process(p, output, include_audio, audio_shift=AUDIO_SHIFT, ref_audios=(), ref_videos=(), keep_soundtrack=True,
                   guide=None, ref_media=(), control=None, control2=None, soundtrack=GENERATED_SOUNDTRACK, upscale=None,
                   last_frame=None, frame_instruction=False, better_sound=False, continuation=None, first_frame=None,
                   first_frame_scale=None, last_frame_scale=None, video_hires_settings=None,
                   attention_mode=veda_bridge.ATTN_DEFAULT, veda_options=None, desmear=None,
                   last_frame_strength=1.0, ref_strength=1.0, async_prefetch=False):
    """Before Forge loads the model: check the request and turn Frames into a single H3 generation."""
    state = H3RunState(better_sound_requested=bool(better_sound), async_prefetch=bool(async_prefetch))
    p.h3_state = state
    set_pending_error(None)
    try:
        _before_process(p, output, include_audio, audio_shift, ref_audios, ref_videos, keep_soundtrack, guide, ref_media,
                        control, control2, soundtrack, upscale, last_frame, frame_instruction,
                        continuation=continuation, first_frame=first_frame,
                        first_frame_scale=first_frame_scale, last_frame_scale=last_frame_scale,
                        video_hires_settings=video_hires_settings,
                        attention_mode=attention_mode, veda_options=veda_options, desmear=desmear,
                        last_frame_strength=last_frame_strength, ref_strength=ref_strength)
    except H3Error as error:
        _release_heavy_h3_attrs(p)
        set_pending_error(error)
        raise


def script_before_process(p, output, include_audio, audio_shift=AUDIO_SHIFT, *media):
    """before_process as Forge's script runner calls it: a rejected request prints one line instead of the traceback
    Forge logs for any exception; the error stays pending and stops the generation when the model is first called."""
    values = (output, include_audio, audio_shift, *media)
    accel = panel_accel(values)
    try:
        before_process(p, output, include_audio, audio_shift, **panel_media(media), **panel_frames(values),
                       **panel_strengths(values),
                       better_sound=panel_better_sound(values), continuation=panel_continuation(values),
                       video_hires_settings=accel["video_hires"], attention_mode=accel["attention_mode"],
                       veda_options=accel["veda_options"], desmear=accel["desmear"],
                       async_prefetch=panel_async_prefetch(values))
    except H3Error as error:
        print(f"[MiniMax H3] {error}")


def _drop_refiner(p):
    """Forge's Refiner swaps another checkpoint in partway through sampling, which an H3 generation cannot take. The
    panel hides and clears it when an H3 checkpoint is chosen, but a value left on by another preset (Wan) can still
    arrive here; Forge only reads it after this, so H3 runs without it."""
    if getattr(p, "refiner_checkpoint", None) not in (None, "", "None", "none"):
        print("[MiniMax H3] The Refiner does not apply to H3; this generation runs without it.")
    p.refiner_checkpoint = None
    p.refiner_switch_at = None


def validate_img2img(p, mode="fl2va"):
    if not getattr(p, "init_images", None):
        role = "<Picture 1>, the first reference" if mode == "ref2va" else "the first frame"
        raise H3Error(f"Add an input image for H3 in img2img: it becomes {role}.")
    if getattr(p, "resize_mode", 0) == LATENT_UPSCALE:
        raise H3Error("H3 does not take the latent upscale resize mode. Choose another Resize mode.")


def _reset_h3_processing_state(p, attention_mode, veda_options) -> None:
    prev = get_run_state(p)
    better_sound = prev.better_sound_requested if prev is not None else False
    async_prefetch = prev.async_prefetch if prev is not None else False
    p.h3_state = H3RunState(
        better_sound_requested=better_sound,
        async_prefetch=async_prefetch,
        attention_mode=str(attention_mode or veda_bridge.ATTN_DEFAULT),
        veda_options=veda_options,
    )


def _resolve_video_hires_files(settings: video_hires.VideoHiresSettings) -> tuple[str, str | None]:
    regen_lora = None
    if settings.refiner == video_hires.REFINER_REGEN_2K:
        regen_lora = detail.find_lora(lora_folders())
        if regen_lora is None:
            raise detail.missing_lora()
    return detail.upscaler_path(), regen_lora


def _prepare_from_latent(p, request, video_hires_settings, continuation, control):
    raw_prompt = getattr(p, "prompt", "")
    _st = get_run_state(p)
    source_state, vh_windows = video_hires.validate_from_latent_request(
        video_hires_settings,
        request,
        has_control=bool(control),
        has_guide=(_st.media.guide is not None if _st is not None else ensure_run_state(p).media.guide is not None),
        overlap_frames=(continuation.overlap_frames if continuation is not None else extend.DEFAULT_OVERLAP_FRAMES),
        attention_mode=(_st.attention_mode if _st is not None else None),
        model_bytes=video_hires.detect_loaded_dit_bytes(getattr(p, "sd_model", None)),
        async_prefetch=bool(_st.async_prefetch if _st is not None else False),
    )
    request = dc_replace(request, frames=vh_windows[0].frames)
    if continuation is not None and continuation.windows > 1:
        print(
            "[MiniMax H3] From latent ignores the Windows slider and uses the source latent's "
            f"{len(vh_windows)} planned window(s)."
        )
        continuation = dc_replace(continuation, windows=1)
    if video_hires_settings.override_loras:
        print("[MiniMax H3] From latent: ignoring latent LoRAs (using prompt box LoRAs only)")
    vh_prompts = video_hires.resolve_from_latent_prompts(
        raw_prompt, vh_windows, override_loras=video_hires_settings.override_loras
    )
    p.prompt = vh_prompts[0]
    if getattr(p, "all_prompts", None):
        p.all_prompts = [vh_prompts[0] for _ in p.all_prompts]
    ensure_run_state(p).video_hires.settings = video_hires_settings
    ensure_run_state(p).video_hires.source = source_state
    ensure_run_state(p).video_hires.windows = vh_windows
    ensure_run_state(p).video_hires.prompts = vh_prompts
    ensure_run_state(p).video_hires.files = _resolve_video_hires_files(video_hires_settings)
    ensure_run_state(p).video_hires.draft_size = None
    return request, continuation, vh_windows


def _before_process(p, output, include_audio, audio_shift, ref_audios=(), ref_videos=(), keep_soundtrack=True, guide=None,
                    ref_media=(), control=None, control2=None, soundtrack=GENERATED_SOUNDTRACK, upscale=None,
                    last_frame=None, frame_instruction=False, continuation=None, first_frame=None,
                    first_frame_scale=None, last_frame_scale=None, video_hires_settings=None,
                    attention_mode=veda_bridge.ATTN_DEFAULT, veda_options=None, desmear=None,
                    last_frame_strength=1.0, ref_strength=1.0):
    _reset_h3_processing_state(p, attention_mode, veda_options)
    _st = ensure_run_state(p)
    _st.media.last_frame_strength = max(0.0, min(1.0, float(last_frame_strength if last_frame_strength is not None else 1.0)))
    _st.media.ref_strength = max(0.0, min(1.0, float(ref_strength if ref_strength is not None else 1.0)))
    info = select_h3(p)
    if info is None:
        return
    try:
        from .native import patches

        reset_fn = getattr(patches, "reset_sampling", None)
        if callable(reset_fn):
            reset_fn(evict_lora=False)
    except ImportError:
        pass
    ensure_run_state(p).checkpoint = info.filename
    _drop_refiner(p)
    from modules import processing, shared
    is_img2img = isinstance(p, processing.StableDiffusionProcessingImg2Img)
    ensure_run_state(p).is_img2img = is_img2img
    validate_processing(p)
    if control2 and not control:
        raise H3Error("The second H3 control uses the Fun ControlNet of the first: select it under Control.")
    overrides = getattr(p, "override_settings", {})
    components = resolve_components(info.filename, module_paths(overrides.get("forge_additional_modules", shared.opts.forge_additional_modules)))
    mode = components.mode
    still = output == "Still image"
    variant = components.variant
    image_model = variant in STILL_VARIANTS
    limit = max_references(variant)
    if image_model:
        # the image models make stills from text, or edit <Picture 1> with the other pictures as references
        name = VARIANT_LABELS[variant]
        if not still:
            # as the panel does: an API call that leaves the H3 arguments out sends the default Output, Video
            print(f"[MiniMax H3] {name} makes still images only: rendering a Still image")
            output, still = "Still image", True
        if any(ref_audios or ()) or any(ref_videos or ()) or any(ref_media or ()):
            raise H3Error(f"{name} takes pictures only: remove the reference audio and videos.")
        mode = "fl2va"
    elif getattr(p, "enable_hr", False) or getattr(p, "txt2img_upscale", False):
        raise H3Error("Disable Hires. fix for MiniMax H3: Hires. fix runs Regenerate 2K Detail with the image models "
                      "(P-H3-Image, MiniMax-H3-Image) only.")
    if not still and script_selected(p):
        # each script run is a plain Forge generation that passes the checks above (aoleg's fork, 0.12.2); with video
        # the MP4 and its soundtrack are written per run, a combination not validated yet
        raise H3Error("Forge's scripts (X/Y/Z plot, Prompts from file...) work with H3 still images. "
                      "For video, select Script: None.")
    if still and mode == "fl2va" and (is_img2img or references.collect(p, is_img2img, limit)):
        # editing a still conditions on the pictures as references, with any H3 checkpoint (ComfyUI's
        # MiniMaxH3ReferenceToVideo in Fizgig H3 Still's edit workflow); audio and video references stay Ref2VA's
        if ref_audios or ref_videos or any(ref_media or ()):
            raise H3Error("Reference audio and videos need a Ref2VA checkpoint.")
        mode = "ref2va"
    if is_img2img:
        validate_img2img(p, mode)
        keyframes.settle_preserved_aspect(p)
    sr_tab = "img2img" if is_img2img else "txt2img"
    sr_job = spot_repair.get_armed_job(sr_tab) if (not still and not image_model) else None
    sr_in_place = bool(sr_job is not None and spot_repair.is_in_place_repair_mode(sr_job.spec.mode))
    if sr_in_place:
        # Decision #6: armed Spot-Repair runs exclusively using its own dimensions and ignores leftover UI state.
        ensure_run_state(p).spot_repair.job = sr_job
        video_hires_settings = None
        continuation = None
        control = None
        control2 = None
        guide = None
        first_frame = None
        last_frame = None
        desmear = None
        p.width = sr_job.width
        p.height = sr_job.height
        p.batch_size = sr_job.frames
        if sr_job.spec.mode == "audio_repair":
            include_audio = True
    ensure_run_state(p).fast = components.dit.variant == "fast"
    ensure_run_state(p).experimental = components.experimental
    if components.experimental:
        print(f"[MiniMax H3] {VARIANT_LABELS[variant]} with the {components.experimental} (experimental: it was not "
              "released with this text encoder)")
    if ensure_run_state(p).fast:
        # its recipe: 8 steps, video shift 10 (audio 3), and the VSA sparse attention it was trained with
        print("[MiniMax H3] FastH3 checkpoint: use 8 steps and Shift 10; turn on Sparse Attention Integrated for its VSA attention")
    chosen_first = keyframes.panel_picture(first_frame, label="Start frame")
    if chosen_first is not None and (still or mode == "ref2va" or is_img2img):
        print("[MiniMax H3] the panel's Start frame is for txt2img video with an FL2VA checkpoint; this generation runs without it")
    chosen = keyframes.panel_picture(last_frame)
    if chosen is not None and (still or mode == "ref2va"):
        # hidden in the panel then, but the field keeps its picture
        print("[MiniMax H3] the panel's Last frame is for video with an FL2VA checkpoint; this generation runs without it")
    first, last, refs, audios, videos = None, None, [], [], []
    ffmpeg = getattr(shared.opts, "h3_ffmpeg_path", "")
    # the panel's single file list, told apart by FFmpeg, then any files an API call names by kind
    media_videos, media_audios = references.split_media(ref_media, ffmpeg)
    ref_audios = media_audios + [path for path in ref_audios or () if path]
    ref_videos = media_videos + [path for path in ref_videos or () if path]
    if mode == "ref2va" and variant == H3_IMAGE:
        # MiniMax-H3-Image encodes each picture with its short edge between 1024 and 2048, whatever the image's size
        from .native import h3_image
        refs = [h3_image.reference_picture(image) for image in references.collect(p, is_img2img, limit)]
    elif mode == "ref2va":
        # the original pictures (img2img input first), each scaled to the clip's area on its own; P-H3-Image keeps
        # them to scale them again for the larger pass of Regenerate 2K Detail
        images = references.collect(p, is_img2img, limit)
        refs = [references.prepare(image, p.width, p.height) for image in images]
        ensure_run_state(p).media.reference_images = images if variant == PH3_IMAGE else []
    else:
        if not is_img2img and not still:
            first = keyframes.first_frame(p, p.width, p.height, chosen_first, scale=first_frame_scale)
        last = keyframes.last_frame(
            p, p.width, p.height, None if still else chosen,
            scale=None if (still or chosen is None) else last_frame_scale,
        )
        frame_loop = bool(
            not still
            and not image_model
            and mode == "fl2va"
            and continuation is not None
            and continuation.is_loop
            and not continuation.continue_from
        )
        if frame_loop:
            if not is_img2img and first is not None:
                last = first
            elif is_img2img and getattr(p, "init_images", None):
                init_img = p.init_images[0]
                if init_img is not None:
                    last = keyframes.last_frame(
                        p, p.width, p.height, init_img,
                        scale=(first_frame_scale or last_frame_scale or keyframes.FRAME_SCALE_CROP),
                    )
    ensure_run_state(p).media.first_frame = first
    request = GenerationRequest(width=p.width, height=p.height, frames=p.batch_size, output=output, include_audio=include_audio,
                                first_frame=(is_img2img or first is not None) and mode == "fl2va", last_frame=last is not None,
                                audio_shift=audio_shift, mode=mode, references=len(refs),
                                reference_audios=len(ref_audios), reference_videos=len(ref_videos),
                                guide_frame=guide["frame"] if guide else None, control=bool(control),
                                variant=variant, allow_long_frames=sr_in_place)
    if mode == "ref2va":
        # decoded only once the request is valid; a reference video keeps at most the clip's own length
        audios = references.collect_audios(ref_audios, ffmpeg)
        # a still is one frame, but a reference video still needs the shortest grid length
        videos = references.collect_videos(ref_videos, max(request.frames, MIN_FRAMES), bool(keep_soundtrack), ffmpeg)
    if guide:
        ensure_run_state(p).media.guide = references.collect_guide(request.guide_index, request.frames, p.width, p.height, guide["video"],
                                              guide["audio"], guide["soundtrack"], ffmpeg)
    is_from_latent = bool(
        not still and not image_model and video_hires_settings is not None and video_hires_settings.is_from_latent
    )
    vh_windows = ()
    if is_from_latent:
        request, continuation, vh_windows = _prepare_from_latent(
            p, request, video_hires_settings, continuation, control
        )
    continuation = continuation_runner.prepare_continuation_request(
        p, request, continuation, is_img2img=is_img2img, soundtrack=soundtrack,
        allow_inline_split=not is_from_latent,
        planned_windows=(len(vh_windows) if is_from_latent else None),
        last_window_frames=(vh_windows[-1].frames if is_from_latent and vh_windows else None),
    )
    if control:
        ensure_run_state(p).media.controls = [collect_control(control, p.width, p.height, request.frames, ffmpeg)]
        if control2:
            # the same Fun ControlNet with another condition; the video above unless it has its own, no inpainting
            second = {**control2, "model": control["model"], "video": control2["video"] or control["video"],
                      "mask": None, "source": None}
            ensure_run_state(p).media.controls.append(collect_control(second, p.width, p.height, request.frames, ffmpeg))
        if getattr(p, "cfg_scale", 1.0) != 1.0:
            print(f"[MiniMax H3] the Fun ControlNet is guidance-distilled: use CFG 1 (CFG {p.cfg_scale:g} applies guidance twice)")
    if request.output == "Video" and soundtrack not in (None, "", GENERATED_SOUNDTRACK):
        if request.include_audio:
            # with inpainting only, the video being redrawn
            control_video = (control["video"] or control["source"]) if control else None
            ensure_run_state(p).media.soundtrack = references.source_soundtrack(soundtrack, ensure_run_state(p).media.guide, control_video,
                                                           ref_videos if mode == "ref2va" else (), ffmpeg)
        else:
            print(f"[MiniMax H3] Soundtrack {soundtrack} is not used: the video is written without audio")
    if request.output == "Video":
        find_ffmpeg(ffmpeg)
        if upscale:
            upscale_module.find(upscale["upscaler"])
            ensure_run_state(p).media.upscale = upscale
    ensure_run_state(p).media.soundtrack_choice = soundtrack if ensure_run_state(p).media.soundtrack is not None else None
    if image_model and not is_img2img:
        ensure_run_state(p).detail.plan = detail_plan(p, variant)
    elif not still and video_hires_settings is not None and video_hires_settings.active and not video_hires_settings.is_from_latent:
        draft_dims = video_hires.validate_request(
            video_hires_settings, request,
            has_control=bool(control), has_guide=ensure_run_state(p).media.guide is not None,
        )
        if draft_dims is not None:
            ensure_run_state(p).video_hires.settings = video_hires_settings
            ensure_run_state(p).video_hires.draft_size = draft_dims
            ensure_run_state(p).video_hires.files = _resolve_video_hires_files(video_hires_settings)
    if not still and desmear is not None and desmear.active and request.output == "Video":
        if bool(control):
            raise H3Error("Temporal De-Smear is not compatible with Fun ControlNet. Set De-Smear to Off.")
        if ensure_run_state(p).media.guide is not None:
            raise H3Error("Temporal De-Smear is not compatible with Guide video/audio. Set De-Smear to Off.")
        if (
            ensure_run_state(p).continuation.settings is not None
            and ensure_run_state(p).continuation.settings.windows > 1
            and ensure_run_state(p).video_hires.settings is not None
            and ensure_run_state(p).video_hires.settings.scale in video_hires.SCALE_FACTORS
        ):
            raise H3Error(
                "Temporal De-Smear with multi-window continuation requires 2-Stage: Off "
                "(or draft to .h3full and apply De-Smear + upscale via From latent)."
            )
        desmear_model = temporal_desmear.find_model()
        if not desmear_model:
            raise H3Error(
                f"Temporal De-Smear requires `{temporal_desmear.PRIMARY_NAME}` (~661 MB, CC BY-NC 4.0). "
                f"Place it in `models/latent_upscale_models` or `models/{temporal_desmear.EXTRA_FOLDER}`."
            )
        ensure_run_state(p).desmear.settings = desmear
        ensure_run_state(p).desmear.model_path = desmear_model
    if not still and ensure_run_state(p).attention_mode == veda_bridge.ATTN_VEDA:
        ok, veda_msg = veda_bridge.probe_veda_status(request.mode)
        if not ok:
            raise H3Error(veda_msg)
        veda_bridge.resolve_predictor_path(request.mode, auto_download=True)
    ensure_run_state(p).request = request
    ensure_run_state(p).media.last_frame = last
    # an API request has its prompt sent as it is: its caller writes the line, or leaves it out
    ensure_run_state(p).media.frame_instruction = bool(frame_instruction) and request.keyframes and not getattr(p, "is_api", False)
    ensure_run_state(p).media.references = refs
    ensure_run_state(p).media.reference_audios = audios
    ensure_run_state(p).media.reference_videos = videos
    p.batch_size = 1
    if is_img2img:
        # H3 generates the whole clip from noise; the input image conditions it as the first frame or <Picture 1>
        p.denoising_strength = 1.0
    audio = "with audio" if request.include_audio else "without audio"
    frames = " and ".join(name for name, used in (("first", request.first_frame), ("last", request.last_frame)) if used)
    conditioning = f", {frames} frame" if frames else ""
    if request.mode == "ref2va":
        parts = [f"{n} reference {kind}{'s' if n != 1 else ''}" for n, kind in
                 ((request.references, "picture"), (request.reference_videos, "video"),
                  (request.reference_audios, "audio clip")) if n or kind == "picture"]
        conditioning = ", Ref2VA with " + ", ".join(parts)
    if ensure_run_state(p).media.guide is not None:
        kinds = " and ".join(kind for kind, used in (("frames", ensure_run_state(p).media.guide.frames is not None),
                                                      ("audio", ensure_run_state(p).media.guide.audio is not None)) if used)
        conditioning += f", guide {kinds} at frame {request.guide_index}"
    if ensure_run_state(p).continuation.settings is not None:
        conditioning += f", continuation ({extend.format_plan(request.frames, ensure_run_state(p).continuation.settings)})"
    if ensure_run_state(p).media.controls:
        conditioning += ", " + control_summary(ensure_run_state(p).media.controls)
    if ensure_run_state(p).media.soundtrack is not None:
        conditioning += f", soundtrack from the {soundtrack.lower()}"
    length = "" if still else f"{request.frames} frames at "
    if image_model:
        audio = VARIANT_LABELS[variant]
    print(f"[MiniMax H3] {request.output.lower()}: {length}{request.width}x{request.height}, {audio}{conditioning}")


def blank_window(request, enabled, start, end):
    """The panel's Blank reference as a blank_reference.Window for this generation, or None: MiniMax-H3-Image text to
    image only. An edit has its own pictures, and the other variants size or present a picture otherwise (P-H3-Image
    takes an edit's pictures at the generated size, so a blank one would double every step's sequence)."""
    window = blank_reference.window(enabled, start, end)
    if window is None:
        return None
    if request.variant != H3_IMAGE:
        print(f"[MiniMax H3] Blank reference is for MiniMax-H3-Image; it is off for {VARIANT_LABELS[request.variant]}")
        return None
    if request.mode == "ref2va":
        print("[MiniMax H3] Blank reference is off for an edit: its pictures are the references")
        return None
    return window


def process(p, blank=False, blank_from=blank_reference.DEFAULT_START, blank_to=blank_reference.DEFAULT_END):
    """blank, blank_from, blank_to: the panel's Blank reference box and its from / to sliders (percent of the
    denoising), PANEL_BLANK of the script's arguments; an API call without them gets the defaults (off)."""
    request = (_st.request if (_st := get_run_state(p)) is not None else None)
    if request is None:
        return
    if not getattr(p.sd_model, "is_h3", False):
        raise H3Error("Forge did not load the H3 model. Check the VAE / Text Encoder selection and the console.")
    from .native import lora_keys, oom_recovery

    oom_recovery.reset()
    # Forge loads this generation's LoRAs after the scripts' process(): diffusers-named ones (Wan2GP's pDMD) need the
    # H3 names in its key map, and its LoRA module may have been imported after the extension
    lora_keys.install()
    engine = p.sd_model
    first = (_st.media.first_frame if (_st := get_run_state(p)) is not None else None)
    last = (_st.media.last_frame if (_st := get_run_state(p)) is not None else None)
    refs = (_st.media.references if (_st := get_run_state(p)) is not None else [])
    audios = (_st.media.reference_audios if (_st := get_run_state(p)) is not None else [])
    videos = (_st.media.reference_videos if (_st := get_run_state(p)) is not None else [])
    window = blank_window(request, blank, blank_from, blank_to)
    # Forge caches the conditioning by prompt, which knows nothing of the pictures, videos and audio labels before it
    if (request.keyframes or refs or audios or videos or window is not None or engine.condition_images()
            or getattr(engine, "reference_audios", None) or getattr(engine, "reference_videos", None)):
        p.clear_prompt_cache()
    if window is not None:
        # a black <Picture 1>, sized as MiniMax-H3-Image's edit sizes any picture (blank_reference.py)
        from .native import h3_image
        engine.set_references([h3_image.reference_picture(blank_reference.blank_picture())])
        p.extra_generation_params[blank_reference.INFOTEXT] = window.label()
    elif request.mode == "ref2va":
        engine.set_references(refs, audios, videos)
    else:
        engine.set_keyframes(
            keyframes.to_tensor(last) if last is not None else None,
            first_frame=keyframes.to_tensor(first) if first is not None else None,
        )
    if window is None and request.variant == H3_IMAGE and request.mode != "ref2va":
        # recorded off too, so pasting this picture's infotext unticks a box ticked by default (ui-config.json)
        p.extra_generation_params[blank_reference.INFOTEXT] = blank_reference.OFF
    engine.set_blank_window(window)
    guide = (_st.media.guide if (_st := get_run_state(p)) is not None else None)
    engine.set_guide(guide)
    continuation = (_st.continuation.settings if (_st := get_run_state(p)) is not None else None)
    cont_source = (_st.continuation.source if (_st := get_run_state(p)) is not None else None)
    cont_tail = (_st.continuation.tail if (_st := get_run_state(p)) is not None else None)
    ensure_run_state(p).continuation.deferred_last = None
    ensure_run_state(p).continuation.deferred_first = None
    is_backward = bool(continuation is not None and continuation.is_backward and cont_source is not None)
    if continuation is not None and continuation.windows > 1:
        if is_backward and engine.first_frame is not None:
            # Hold the opening keyframe for the earliest (final) backward window before prompt conditioning runs.
            ensure_run_state(p).continuation.deferred_first = engine.first_frame
            engine.first_frame = None
        elif not is_backward and engine.last_frame is not None:
            # Hold the ending keyframe for the final window before prompt conditioning runs.
            ensure_run_state(p).continuation.deferred_last = engine.last_frame
            engine.last_frame = None
    vh = (_st.video_hires.settings if (_st := get_run_state(p)) is not None else None)
    vh_windows = (_st.video_hires.windows if (_st := get_run_state(p)) is not None else None) or ()
    vh_multi = bool(vh is not None and vh.is_from_latent and len(vh_windows) > 1)
    if vh_multi and engine.last_frame is not None and ensure_run_state(p).continuation.deferred_last is None:
        ensure_run_state(p).continuation.deferred_last = engine.last_frame
        engine.last_frame = None
    if hasattr(engine, "set_capture_latents"):
        engine.set_capture_latents(bool((continuation is not None and continuation.save_latent) or vh_multi))
    if hasattr(engine, "set_guide_latents"):
        engine.set_guide_latents(cont_tail)
    if (continuation is not None and (cont_tail is not None or continuation.windows > 1)) or vh_multi:
        p.clear_prompt_cache()
    if continuation is not None:
        end_source = (_st.continuation.end_source if (_st := get_run_state(p)) is not None else None)
        p.extra_generation_params.update(extend.plan_infotext(continuation, cont_source, end_source))
    controls = (_st.media.controls if (_st := get_run_state(p)) is not None else [])
    engine.set_control(controls)
    if controls:
        p.extra_generation_params.update(control_infotext(controls))
    if (_st.media.soundtrack if (_st := get_run_state(p)) is not None else None) is not None:
        p.extra_generation_params["H3 Soundtrack"] = ensure_run_state(p).media.soundtrack_choice
    engine.set_audio_shift(request.audio_shift)
    # [H3] Output scale shrinks stills only; a video keeps its size
    scale_label, scale = output_scale() if request.frames == 1 else ("1", Fraction(1))
    engine.set_output_scale(scale)
    if scale < 1:
        p.extra_generation_params["H3 Output scale"] = scale_label
    from .native import lcm
    if getattr(p, "sampler_name", None) == lcm.SAMPLER:
        # recorded under the settings' infotext names when they are not the defaults, so pasting sets them back
        first, last = lcm.noise_settings()
        if (first, last) != (lcm.S_NOISE_START, lcm.S_NOISE_END):
            p.extra_generation_params[lcm.S_NOISE_START_INFOTEXT] = f"{first:g}"
            p.extra_generation_params[lcm.S_NOISE_END_INFOTEXT] = f"{last:g}"
    p.extra_generation_params.update({"H3 Variant": "FastH3"} if (_st.fast if (_st := get_run_state(p)) is not None else False) else {})
    if request.variant == PH3_IMAGE:
        _use_ph3_sampling(p)
    elif request.variant == H3_IMAGE:
        _use_h3_image_sampling(p, engine)
    if (_st.experimental if (_st := get_run_state(p)) is not None else ""):
        # a pairing the models were not released with (models.Components.experimental), with any variant
        p.extra_generation_params["H3 Experimental"] = ensure_run_state(p).experimental
    p.extra_generation_params.update({"H3 Mode": "Ref2VA"} if request.mode == "ref2va" else {})
    p.extra_generation_params.update({"H3 References": request.references} if request.references else {})
    p.extra_generation_params.update({"H3 Reference videos": request.reference_videos} if request.reference_videos else {})
    p.extra_generation_params.update({"H3 Guide frame": request.guide_index} if guide is not None else {})
    p.extra_generation_params.update({"H3 Reference audios": request.reference_audios} if request.reference_audios else {})
    p.extra_generation_params.update({"H3 First frame": True} if request.first_frame else {})
    p.extra_generation_params.update({"H3 Last frame": True} if request.last_frame else {})
    _media_st = ensure_run_state(p).media
    if hasattr(engine, "set_conditioning_strengths"):
        engine.set_conditioning_strengths(
            last_frame_strength=_media_st.last_frame_strength,
            ref_strength=_media_st.ref_strength,
        )
    if request.last_frame and _media_st.last_frame_strength < 1.0:
        p.extra_generation_params["H3 Last frame strength"] = round(_media_st.last_frame_strength, 3)
    if (request.references or request.reference_videos or request.reference_audios) and _media_st.ref_strength < 1.0:
        p.extra_generation_params["H3 Ref strength"] = round(_media_st.ref_strength, 3)
    _set_frame_instruction(p, engine, request)

    from .native.presets import PRESET, SHIFT, preset_arch, preset_values
    if request.variant in STILL_VARIANTS:
        # Forge hands this to the engine's set_shift; the image models keep both flow shifts at 1
        p.distilled_cfg_scale = PH3_SHIFT
    elif preset_arch() != PRESET:
        # outside a preset of the h3 arch the slider is another model's Distilled CFG; keep H3's own shift (and
        # infotext). The selected preset is a name with Forge Neo's preset registry ("MiniMax H3", or a user's own)
        p.distilled_cfg_scale = SHIFT
    elif getattr(p, "is_api", False) and p.distilled_cfg_scale == API_DEFAULT_DISTILLED_CFG:
        # an API request that leaves distilled_cfg_scale out gets Forge's Flux default; use the preset's Shift
        shift = preset_values("t2i").get("shift")
        p.distilled_cfg_scale = SHIFT if shift is None else shift
    desmear_cfg = (_st.desmear.settings if (_st := get_run_state(p)) is not None else None)
    desmear_model = (_st.desmear.model_path if (_st := get_run_state(p)) is not None else None)
    export_fps = (
        desmear_cfg.output_fps
        if (desmear_cfg is not None and desmear_cfg.active and desmear_model)
        else FPS
    )
    p.extra_generation_params.update({"H3 Frames": request.frames, "H3 FPS": export_fps,
                                      "H3 Audio": request.include_audio, "H3 Output": request.output})
    if request.audio_shift != AUDIO_SHIFT and request.variant not in STILL_VARIANTS:
        p.extra_generation_params["H3 Audio shift"] = request.audio_shift
    if (_st.media.upscale if (_st := get_run_state(p)) is not None else None):
        p.extra_generation_params.update({"H3 Upscaler": ensure_run_state(p).media.upscale["upscaler"], "H3 Upscale by": ensure_run_state(p).media.upscale["scale"]})
    plan = (_st.detail.plan if (_st := get_run_state(p)) is not None else None)
    if plan is not None:
        # Forge records the Hires. fix fields themselves (Hires upscale, steps, Denoising strength...)
        p.extra_generation_params[detail.INFOTEXT] = plan.label()
    vh = (_st.video_hires.settings if (_st := get_run_state(p)) is not None else None)
    if vh is not None and vh.active:
        p.extra_generation_params[video_hires.INFOTEXT] = vh.label()
    if desmear_cfg is not None and desmear_cfg.active:
        p.extra_generation_params[temporal_desmear.INFOTEXT] = desmear_cfg.label()
    attn_mode = (_st.attention_mode if (_st := get_run_state(p)) is not None else veda_bridge.ATTN_DEFAULT)
    if request.output == "Video" and attn_mode != veda_bridge.ATTN_DEFAULT:
        p.extra_generation_params[video_hires.ATTN_INFOTEXT] = attn_mode
    if request.variant == H3_IMAGE:
        _, canvas, first = generation_sizes(p, request)
        size = f"{canvas[0]}x{canvas[1]}"
        p.extra_generation_params[GENERATION_SIZE_INFOTEXT] = size if plan is None else f"{first[0]}x{first[1]}, {size}"


def before_sampling(p, noise):
    import torch

    from .native import patches
    request = (_st.request if (_st := get_run_state(p)) is not None else None)
    if request is None:
        return
    from modules import rng
    spot_repair.courtesy_offload_sam3()
    if request.first_frame and p.sd_model.first_frame is None:
        error = H3Error("The img2img input image did not reach H3. Set Settings > VAE > VAE for Encoding to Full, "
                        "and check the console for an earlier error.")
        set_pending_error(error)
        raise error
    engine = p.sd_model
    plan = (_st.detail.plan if (_st := get_run_state(p)) is not None else None)
    # Regenerate 2K Detail: Forge's hires pass is the detail pass, the first pass composes at half the size
    detail_pass = plan is not None and bool(getattr(p, "is_hr_pass", False))
    output, canvas, first = generation_sizes(p, request)
    width, height = canvas if detail_pass else first
    # the size Forge expects back from this pass
    expected = output if plan is None or detail_pass else (request.width, request.height)
    draft = _upscaled_draft(p, width, height) if detail_pass else None
    if detail_pass:
        _detail_references(p, request, width, height)
    engine.set_output_size(None if (width, height) == expected else expected)
    continuation = (_st.continuation.settings if (_st := get_run_state(p)) is not None else None)
    vh = (_st.video_hires.settings if (_st := get_run_state(p)) is not None else None)
    vh_draft = (_st.video_hires.draft_size if (_st := get_run_state(p)) is not None else None)
    desmear = (_st.desmear.settings if (_st := get_run_state(p)) is not None else None)
    desmear_model = (_st.desmear.model_path if (_st := get_run_state(p)) is not None else None)
    desmear_active = bool(desmear is not None and desmear.active and desmear_model and request.output == "Video")
    sr_tab = "img2img" if _is_img2img(p) else "txt2img"
    sr_job = spot_repair.get_armed_job(sr_tab) if request.output == "Video" else None
    ensure_run_state(p).spot_repair.job = sr_job
    sr_repair_active = bool(sr_job is not None and spot_repair.is_in_place_repair_mode(sr_job.spec.mode))
    base_unet = getattr(getattr(engine, "forge_objects", None), "unet", None)
    ensure_run_state(p).reserve_low_rank_fn = _reserve_low_rank
    prefetch_enabled = bool(ensure_run_state(p).async_prefetch)
    if callable(getattr(engine, "set_async_prefetch", None)):
        engine.set_async_prefetch(prefetch_enabled)
    else:
        engine.async_prefetch = prefetch_enabled
    if not prefetch_enabled:
        from .native import block_prefetch

        block_prefetch.clear_pinned_cache()
    if sr_repair_active:
        from modules import shared

        shape = engine.prepare(sr_job.frames, sr_job.width, sr_job.height, int(p.seeds[0]))
        spot_repair.install_repair_sampler(
            p,
            request,
            sr_job,
            engine,
            setup_attention_fn=_set_sparse_attention,
            reserve_video_fn=_reserve_video,
            reserve_low_rank_fn=_reserve_low_rank,
            allowed_roots=allowed_video_roots(shared.opts),
            ffmpeg=getattr(shared.opts, "h3_ffmpeg_path", ""),
            relative_paths=use_relative_paths(shared.opts),
            tab=sr_tab,
        )
        p.extra_generation_params[spot_repair.INFOTEXT] = spot_repair.job_summary(sr_job)
    elif vh is not None and vh.is_from_latent and request.output == "Video":
        vh_windows = (_st.video_hires.windows if (_st := get_run_state(p)) is not None else None) or ()
        shape = engine.prepare(vh_windows[0].frames, request.width, request.height, int(p.seeds[0]))
        upscaler_path, regen_lora = ensure_run_state(p).video_hires.files
        video_hires.install_from_latent_sampler(
            p, request, vh,
            source_state=ensure_run_state(p).video_hires.source,
            win0=vh_windows[0],
            upscaler_path=upscaler_path,
            regen_lora=regen_lora,
            seed=int(p.seeds[0]),
            setup_attention_fn=_set_sparse_attention,
            reserve_video_fn=_reserve_video,
            reserve_low_rank_fn=_reserve_low_rank,
            base_unet=base_unet,
            desmear=desmear if desmear_active else None,
            desmear_model=desmear_model if desmear_active else None,
        )
    elif vh is not None and vh_draft is not None and request.output == "Video":
        draft_w, draft_h = vh_draft
        saved_vh = video_hires.prepare_stage1_state(engine, p, draft_w, draft_h)
        pin_end_active = bool(
            continuation is not None
            and getattr(continuation, "pin_end_overlap", False)
            and request.output == "Video"
        )
        pin_start_guide = None
        pin_end_guide = None
        if pin_end_active:
            from .sampling_setup import select_end_overlap_pin_guides

            pin_start_guide, pin_end_guide, rem_guides = select_end_overlap_pin_guides(
                continuation, getattr(engine, "guide_latents", None)
            )
            if pin_end_guide is not None and hasattr(engine, "set_guide_latents"):
                engine.set_guide_latents(rem_guides)
        shape = engine.prepare(request.frames, draft_w, draft_h, int(p.seeds[0]))
        if pin_end_guide is not None:
            apply_end_overlap_pin(p, engine, continuation, pin_end_guide, start_guide=pin_start_guide)
        _capture_continuation_sample(p)
        upscaler_path, regen_lora = ensure_run_state(p).video_hires.files
        engine.stage2_hook = video_hires.make_stage2_hook(
            p, request, vh,
            draft_w=draft_w, draft_h=draft_h,
            upscaler_path=upscaler_path, regen_lora=regen_lora,
            seed=int(p.seeds[0]), saved_state=saved_vh,
            setup_attention_fn=_set_sparse_attention,
            reserve_video_fn=_reserve_video,
            reserve_low_rank_fn=_reserve_low_rank,
            base_unet=base_unet,
            desmear=desmear if desmear_active else None,
            desmear_model=desmear_model if desmear_active else None,
        )
    else:
        pin_end_guide = None
        bridge_bg_will_run = bool(
            sr_job is not None
            and sr_job.spec.mode == "bridge_bg_lock"
            and sr_job.spec.lock_background
            and continuation is not None
            and continuation.is_bridge
        )
        pin_start_guide = None
        pin_end_active = bool(
            continuation is not None
            and getattr(continuation, "pin_end_overlap", False)
            and request.output == "Video"
            and not bridge_bg_will_run
        )
        if pin_end_active:
            from .sampling_setup import select_end_overlap_pin_guides

            cont_tail = ensure_run_state(p).continuation.tail
            pin_start_guide, pin_end_guide, rem_guides = select_end_overlap_pin_guides(continuation, cont_tail)
            if pin_end_guide is not None and hasattr(engine, "set_guide_latents"):
                engine.set_guide_latents(rem_guides)
        shape = engine.prepare(request.frames, width, height, int(p.seeds[0]))
        if pin_end_guide is not None and not ensure_run_state(p).spot_repair.bridge_bg_pinned:
            apply_end_overlap_pin(p, engine, continuation, pin_end_guide, start_guide=pin_start_guide)
        if (continuation is not None and continuation.windows > 1) or desmear_active:
            _capture_continuation_sample(p)
        if desmear_active:
            temporal_desmear.install_desmear_hook(
                p, request, desmear, engine, desmear_model,
                setup_attention_fn=_set_sparse_attention,
                reserve_video_fn=_reserve_video,
                reserve_low_rank_fn=_reserve_low_rank,
            )
    if (
        not sr_repair_active
        and sr_job is not None
        and sr_job.spec.mode == "bridge_bg_lock"
        and sr_job.spec.lock_background
        and continuation is not None
        and continuation.is_bridge
    ):
        _apply_bridge_bg_lock(p, engine, sr_job, continuation)
    if detail_pass:
        _start_detail_pass(p, plan, draft)
    elif plan is not None:
        _keep_draft(p)
    from_latent_active = sr_repair_active or bool(vh is not None and vh.is_from_latent and request.output == "Video")
    native_circular_loop = bool(
        continuation is not None
        and continuation.is_loop
        and not continuation.continue_from
        and not request.first_frame
        and not request.last_frame
        and request.output == "Video"
        and not from_latent_active
        and getattr(engine, "generation", None) is not None
    )
    if native_circular_loop:
        if desmear_active:
            raise H3Error("Native circular-padding loop is not compatible with Temporal De-Smear. Set De-Smear to Off.")
        if vh is not None and vh_draft is not None:
            raise H3Error("Native circular-padding loop is not compatible with 2-Stage Video Hires. Set 2-Stage to Off.")
        from .native import circular_loop

        views = circular_loop.circular_loop_views()
        cl_state = circular_loop.create_state(engine.generation.shapes, seed=int(p.seeds[0]), views=views)
        engine.generation.circular_loop = cl_state
        mode_desc = "2-view clean audio" if views >= 2 else "1-view rotate"
        print(
            f"[MiniMax H3] Native circular-padding loop enabled "
            f"({cl_state.core_frames}f seamless wrap, {mode_desc}, pad=17f)"
        )
        p.extra_generation_params["H3 Circular Loop"] = f"{cl_state.core_frames}f ({mode_desc})"
    if not from_latent_active:
        _set_sparse_attention(p)
    _add_control(p)
    if request.output == "Still image":
        _reserve_still(p)
    elif not from_latent_active:
        # video_sampling_tokens inside _reserve_video already counts refs, keyframes, and vision spans.
        _reserve_low_rank(p)
        _reserve_video(p)
    _use_pdmd(p, request)
    _use_pi_h3(p, request)
    _use_better_sound(p, request)
    _note_pdd(p)
    vh_decoupled = _is_from_latent_decoupled_eligible(p, request, engine)
    ensure_run_state(p).video_hires.decoupled = vh_decoupled
    if vh_decoupled and getattr(engine, "generation", None) is not None:
        engine.generation.skip_video_decode = True
        engine.generation.skip_audio_decode = True
    _configure_run_progress(p, request, engine, vh, vh_draft, continuation, vh_decoupled)
    # Forge made p.rng for an image latent; the samplers that add noise on the way (ancestral, SDE, res_multistep)
    # draw from it too, so it has to give the packed shape
    p.rng = rng.ImageRNG(shape, p.seeds, subseeds=p.subseeds, subseed_strength=p.subseed_strength,
                         seed_resize_from_h=p.seed_resize_from_h, seed_resize_from_w=p.seed_resize_from_w)
    if request.mode == "ref2va" and request.output == "Still image":
        # an edit: its noise must not be the one its picture grew from (native/edit_noise.py)
        from .native import edit_noise
        key = edit_noise.pictures_key((_st.media.references if (_st := get_run_state(p)) is not None else None))
        if key:
            p.rng = edit_noise.ShuffledRNG(p.rng, key, engine.generation.shapes.video)
    p.modified_noise = p.rng.next().to(device=noise.device, dtype=noise.dtype)
    if ensure_run_state(p).continuation.end_overlap_pinned and getattr(engine, "generation", None) is not None:
        from . import sampler_hooks

        _gen = engine.generation
        p.modified_noise = sampler_hooks.mask_noise_for_pin(
            _gen.shapes,
            p.modified_noise,
            _gen.pinned_video,
            _gen.video_denoise_mask,
            device=noise.device,
            dtype=noise.dtype,
            pinned_audio=_gen.pinned_audio,
            audio_mask=_gen.audio_denoise_mask,
            audio_scale=_gen.audio_scale,
        )
    if getattr(p, "init_latent", None) is not None:
        # img2img samples from init_latent at full denoise; the packed start is pure noise
        p.init_latent = torch.zeros_like(p.modified_noise)
    patches.begin_sampling()


def after_sampling(p):
    from .native import patches
    if (_st.request if (_st := get_run_state(p)) is not None else None) is not None:
        _clear_bridge_bg_lock(p)
        _finish_veda(p)
        video_hires._end_sampling(patches, evict_lora=not (_st.video_hires.decoupled if (_st := get_run_state(p)) is not None else False))


def _h3_video_currently_active() -> bool:
    """True when the selected checkpoint/modules run an H3 video model (not SD/Flux/Krea2 or still-only H3)."""
    try:
        from modules import shared

        opts = shared.opts
        info = checkpoint_info(getattr(opts, "sd_model_checkpoint", ""))
        if info is None:
            return False
        item = inspect_model(info.filename)
        if item is None or item.role != "dit" or item.variant == "image":
            return False
        components = resolve_components(
            info.filename,
            module_paths(getattr(opts, "forge_additional_modules", ())),
        )
        return components.variant not in STILL_VARIANTS
    except Exception:
        return False


def on_infotext_pasted(_infotext_str, params):
    """Map 'H3 Frames' into Forge's 'Batch size' (Frames) field only while an H3 video model is active."""
    infotext.apply_h3_pasted_params(params, h3_video_active=_h3_video_currently_active())


def postprocess(p, processed):
    """After Forge's own outputs: write the MP4 with sound next to them."""
    request = (_st.request if (_st := get_run_state(p)) is not None else None)
    if request is None:
        return
    from .native import patches
    decoupled = bool((_st.video_hires.decoupled if (_st := get_run_state(p)) is not None else False))
    video_hires._end_sampling(patches, evict_lora=not decoupled)
    _restore_continuation_sampler(p)
    ensure_run_state(p).detail.draft_latent = None
    engine = p.sd_model
    generation = getattr(engine, "generation", None)
    from modules import shared
    try:
        decoupled_ready = bool(
            generation is not None
            and getattr(generation, "skip_video_decode", False)
            and (
                getattr(generation, "video_latent", None) is not None
                or (_st.video_hires.cache.desmear_only_latent if (_st := get_run_state(p)) is not None else None) is not None
                or (_st.video_hires.cache.multidiffusion_pending if (_st := get_run_state(p)) is not None else False)
                or (_st.spot_repair.remux_source_mp4 if (_st := get_run_state(p)) is not None else None) is not None
            )
        )
        if request.output != "Video" or generation is None or (generation.frames is None and not decoupled_ready):
            return
        if shared.state.interrupted or shared.state.skipped:
            processed.comments += "H3 video not written: the generation was interrupted\n"
            return
        # Armed spot/audio repairs stay armed across retries until explicitly cleared by the user.
        _write_video(p, processed, request, generation)
    finally:
        reset_fn = getattr(patches, "reset_sampling", None)
        if callable(reset_fn):
            reset_fn(evict_lora=True)
        elif decoupled:
            video_hires._end_sampling(patches, evict_lora=True)
        _clear_bridge_bg_lock(p)
        clear_end_overlap_pin(p)
        _finish_veda(p)
        _restore_continuation_sampler(p)
        saved_vh = (_st.video_hires.saved_full_res if (_st := get_run_state(p)) is not None else None)
        if saved_vh is not None:
            video_hires.restore_full_res_state(engine, saved_vh)
            ensure_run_state(p).video_hires.saved_full_res = None
        if hasattr(engine, "stage2_hook"):
            engine.stage2_hook = None
        _release_heavy_h3_attrs(p, keep_still_snapback=(request.output == "Still image"))
        detail.clear_lora_cache()
        from .native import oom_recovery

        oom_recovery.reset()
        engine.release_generation()
