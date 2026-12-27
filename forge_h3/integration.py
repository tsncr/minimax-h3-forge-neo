"""H3 inside Forge's own txt2img flow, through script callbacks.

Forge loads the model (native/patches.py registers it), samples and decodes as usual. The callbacks here turn the
Frames control into H3's length, give the sampler the packed video+audio noise, and write the MP4 with sound.
"""

import json
from dataclasses import replace as dc_replace
from fractions import Fraction
from pathlib import Path

from . import (
    blank_reference,
    clip_naming,
    continuation_runner,
    detail,
    extend,
    frame_line,
    infotext,
    keyframes,
    recent_latents,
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
from .media import export_video, find_ffmpeg, stitch_videos
from .models import image_grid, inspect_model, resolve_components
from .native.veda import bridge as veda_bridge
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

# StableDiffusionProcessing.distilled_cfg_scale when a request does not set it
API_DEFAULT_DISTILLED_CFG = 3.5
# Append-only positional ABI for `ui.Panel.inputs` (indices 0..61).
# Never reorder or insert into earlier slices — older API callers and scripts may pass shorter lists.
# New controls are appended at the end (e.g. `PANEL_CONT_SAVE_FULL = 57`, `PANEL_HIRES_OVERRIDE_LORAS = 58`,
# `PANEL_DESMEAR = slice(59, 62)`).
# After Output, audio, Audio shift and the 22 media inputs `panel_media` takes:
PANEL_BLANK = slice(25, 28)
# then its Last frame and the frame instruction box
PANEL_FRAMES = slice(28, 30)
# then the Better sound box (native/better_sound.py)
PANEL_BETTER_SOUND = 30
# then the Continuation (experimental) controls (extend.py)
PANEL_CONTINUATION = slice(31, 40)
# then the unified Start/End anchor selectors, txt2img Start frame, and per-frame scale modes
# (start_mode, start_frame, end_mode, start_frame_scale, end_frame_scale)
PANEL_ANCHORS = slice(40, 45)
# then 2-Stage Video Latent Upscale and Veda/H3-Sparse Attention controls (ui_accel.py)
PANEL_ACCEL = slice(45, 57)
# then Save full stitched latent (.h3full.safetensors) checkbox (ui_continuation.py), default True
PANEL_CONT_SAVE_FULL = 57
# then Ignore latent LoRAs checkbox (ui_accel.py), default False
PANEL_HIRES_OVERRIDE_LORAS = 58
# then Temporal De-Smear mode, repair steps, and Output 48 fps (ui_accel.py), default ("Off", 2, False)
PANEL_DESMEAR = slice(59, 62)


def _pad_slice(values, sl: slice) -> list:
    """Slice `values[sl]` and right-pad with None to the exact slice length `sl.stop - sl.start`."""
    expected = sl.stop - sl.start
    raw = list(values[sl]) if len(values) > sl.start else []
    return (raw + [None] * expected)[:expected]
# img2img Resize mode "Just resize (latent upscale)": it would interpolate the placeholder latent
LATENT_UPSCALE = 3


def checkpoint_info(value):
    # the same lookup Forge applies to a checkpoint override: alias, then title substring, with or without the hash
    from modules import sd_models
    return sd_models.get_closet_checkpoint_match(value)


def select_h3(p):
    """The selected checkpoint when it is an H3 diffusion model; read from its header, before Forge loads it."""
    from modules import shared
    overrides = getattr(p, "override_settings", {})
    info = checkpoint_info(overrides.get("sd_model_checkpoint", shared.opts.sd_model_checkpoint))
    if info is None:
        return None
    item = inspect_model(info.filename)
    return info if item is not None and item.role == "dit" else None


def module_paths(values):
    from modules_forge import main_entry
    result = []
    for value in values or []:
        # Forge Neo keys its list by file name; with "Show filenames without folder" off the dropdown sends the path
        # under models/VAE or models/text_encoder, which Forge itself reduces to the file name (modules_change)
        path = main_entry.module_list.get(value) or main_entry.module_list.get(Path(value).name, value)
        if not Path(path).is_file():
            raise H3Error(f"Selected H3 component is unavailable: {Path(value).name}. Refresh the model list.")
        result.append(str(Path(path).resolve()))
    return result


def validate_processing(p):
    if getattr(p, "n_iter", 1) != 1:
        raise H3Error("H3 makes one video per run: set Batch Count to 1. Frames sets the length.")
    if getattr(p, "restore_faces", False):
        raise H3Error("Disable Restore faces for H3 generation.")
    if getattr(p, "image_mask", None) is not None:
        raise H3Error("H3 does not inpaint: remove the mask and use the plain img2img image input.")
    if (getattr(p, "subseed_strength", 0) > 0 or getattr(p, "seed_resize_from_w", -1) > 0
            or getattr(p, "seed_resize_from_h", -1) > 0):
        raise H3Error("Disable variation seed and seed resize for H3.")


def script_selected(p) -> bool:
    """A script from Forge's Script dropdown (X/Y/Z plot, Prompts from file...): its index comes first."""
    return bool(getattr(p, "script_args", ())) and p.script_args[0] not in (0, None, "None")


OUTPUT_SCALE_SETTING = "h3_output_scale"
# the setting's choices and the fraction of each side of a still that is kept
OUTPUT_SCALES = {"1": Fraction(1), "3/4": Fraction(3, 4), "2/3": Fraction(2, 3), "1/2": Fraction(1, 2),
                 "1/4": Fraction(1, 4)}


def output_scale() -> tuple[str, Fraction]:
    """The [H3] Output scale setting (aoleg's fork, 0.13.1): its label and the fraction of each side of a decoded still
    that is kept."""
    from modules import shared
    label = str(getattr(shared.opts, OUTPUT_SCALE_SETTING, "1"))
    return (label, OUTPUT_SCALES[label]) if label in OUTPUT_SCALES else ("1", Fraction(1))


SMALL_SIZE_SETTING = "h3_image_small_size"
# what MiniMax-H3-Image does with a size below 4 MP (h3_image.MIN_RECOMMENDED_PIXELS): Wan2GP's 4 MP canvas, shrunk
# back afterwards, or the size as asked
SMALL_SIZE_CANVAS = "Generate at 4 MP and scale down to the requested size"
SMALL_SIZE_AS_ASKED = "Generate at the requested size"
SMALL_SIZES = (SMALL_SIZE_CANVAS, SMALL_SIZE_AS_ASKED)
GENERATION_SIZE_INFOTEXT = "H3 Generation size"


def small_size_choice() -> str:
    """The [H3] MiniMax-H3-Image below 4 MP setting; the 4 MP canvas when it is unset or unknown."""
    from modules import shared
    value = getattr(shared.opts, SMALL_SIZE_SETTING, SMALL_SIZE_CANVAS)
    return value if value in SMALL_SIZES else SMALL_SIZE_CANVAS


EMBED_MP4_METADATA_SETTING = "h3_embed_mp4_metadata"
RELATIVE_PATHS_SETTING = "h3_relative_paths"


def embed_mp4_metadata(opts=None) -> bool:
    """Whether exported MP4s embed Forge infotext in the container comment tag (default True)."""
    if opts is None:
        from modules import shared
        opts = shared.opts
    return bool(getattr(opts, EMBED_MP4_METADATA_SETTING, True))


def use_relative_paths(opts=None) -> bool:
    """Whether checkpoints and JSON sidecars store portable POSIX relative paths (default True)."""
    if opts is None:
        from modules import shared
        opts = shared.opts
    return bool(getattr(opts, RELATIVE_PATHS_SETTING, True))


def generation_sizes(p, request) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """(output, canvas, first) as (width, height): the size Forge returns (twice Width and Height with Regenerate 2K
    Detail), the size it is generated at, and the size of the first pass (half the canvas with Regenerate 2K Detail,
    else the canvas itself). MiniMax-H3-Image below 4 MP is generated on a 4 MP canvas of the same proportions when
    Settings says so; with Regenerate 2K Detail its sides are multiples of 64, so the first pass stays on the 32 grid."""
    from .native import h3_image
    plan = getattr(p, "h3_detail", None)
    output = (plan.width, plan.height) if plan is not None else (request.width, request.height)
    canvas = output
    if request.variant == H3_IMAGE and small_size_choice() == SMALL_SIZE_CANVAS:
        multiple = h3_image.CANVAS_MULTIPLE * (detail.SCALE if plan is not None else 1)
        canvas = h3_image.canvas_size(*output, multiple=multiple)
    first = (canvas[0] // detail.SCALE, canvas[1] // detail.SCALE) if plan is not None else canvas
    return output, canvas, first


def lora_folders() -> list[str]:
    """Forge's LoRA folders (models/Lora and any --lora-dirs)."""
    from modules import shared
    options = shared.cmd_opts
    return [folder for folder in [getattr(options, "lora_dir", None), *(getattr(options, "lora_dirs", None) or [])]
            if folder]


def detail_plan(p, variant):
    """Hires. fix on a txt2img request: the Regenerate 2K Detail plan (detail.py), with the LoRA and the latent
    upscaler found first; an H3Error says what to change. None with Hires. fix off."""
    from modules import shared
    plan = detail.plan(p, variant, tuple(getattr(shared, "latent_upscale_modes", None) or ()),
                       bool(getattr(shared.opts, "use_old_hires_fix_width_height", False)))
    if plan is None:
        return None
    lora = detail.find_lora(lora_folders())
    if lora is None:
        raise detail.missing_lora()
    p.h3_detail_files = (lora, detail.upscaler_path())
    if not getattr(p, "hr_second_pass_steps", 0):
        p.hr_second_pass_steps = plan.steps
    if getattr(p, "hr_sampler_name", None) in (None, "", "Use same sampler"):
        # Wan2GP's phase 2 runs Euler whatever phase 1 used (H3_PHASE_2_SAMPLE_SOLVER)
        p.hr_sampler_name = detail.PHASE_2_SAMPLER
    for line in detail.notes(p, plan, variant):
        print(f"[MiniMax H3] {line}")
    return plan


CONTROL_DEFAULTS = {"strength": 1.0, "start": 0.0, "end": 1.0}
# the second control's preprocessor choice that leaves it out
CONTROL2_OFF = "Off"


def panel_media(values) -> dict:
    """The H3 panel's media inputs after Output, audio and Audio shift, as before_process takes them: the reference
    files (videos and audio clips together), the soundtrack checkbox, then the guide video, its soundtrack checkbox,
    the guide audio and the guide frame, then the Control: model, video, preprocessor, mask, source video, strength,
    start and end, then the second control's video, preprocessor, strength, start and end, then the MP4's soundtrack,
    then the Upscaler and Upscale by of the finished video.
    An API call may send fewer; the rest keep their defaults."""
    (files, keep, guide_video, guide_soundtrack, guide_audio, guide_frame,
     control_model, control_video, preprocessor, mask, source, strength, start, end,
     video2, preprocessor2, strength2, start2, end2, soundtrack, upscaler, upscale_by) = (list(values) + [None] * 22)[:22]
    guide = None
    if guide_video or guide_audio:
        guide = {"video": guide_video, "audio": guide_audio, "frame": 0 if guide_frame is None else guide_frame,
                 "soundtrack": guide_soundtrack is not False}
    control = None
    if control_model or control_video or mask:
        values = {"strength": strength, "start": start, "end": end}
        control = {"model": control_model, "video": control_video, "preprocessor": preprocessor, "mask": mask,
                   "source": source, **{k: CONTROL_DEFAULTS[k] if v is None else v for k, v in values.items()}}
    control2 = None
    if preprocessor2 and preprocessor2 != CONTROL2_OFF:
        values = {"strength": strength2, "start": start2, "end": end2}
        control2 = {"video": video2, "preprocessor": preprocessor2,
                    **{k: CONTROL_DEFAULTS[k] if v is None else v for k, v in values.items()}}
    if isinstance(files, str):
        files = [files]
    return {"ref_media": list(files or ()), "keep_soundtrack": keep is not False, "guide": guide, "control": control,
            "control2": control2, "soundtrack": soundtrack or GENERATED_SOUNDTRACK,
            "upscale": upscale_module.settings(upscaler, upscale_by)}


def panel_frames(values) -> dict:
    """The panel's Last frame, frame instruction box, and (when present) txt2img Start frame and frame scale modes."""
    last_frame, instruction = _pad_slice(values, PANEL_FRAMES)
    if len(values) > PANEL_CONTINUATION.stop:
        (start_mode, first_raw, end_mode, first_scale_raw, last_scale_raw) = _pad_slice(values, PANEL_ANCHORS)
        start_is_frame = extend.parse_anchor_mode(start_mode) == extend.ANCHOR_FRAME
        end_is_frame = extend.parse_anchor_mode(end_mode) == extend.ANCHOR_FRAME
        return {
            "first_frame": first_raw if start_is_frame else None,
            "last_frame": last_frame if end_is_frame else None,
            "frame_instruction": bool(instruction),
            "first_frame_scale": first_scale_raw if start_is_frame else None,
            "last_frame_scale": last_scale_raw if end_is_frame else None,
        }
    return {"last_frame": last_frame, "frame_instruction": bool(instruction)}


def panel_better_sound(values) -> bool:
    """The panel's Better sound box, from all the script's arguments; off for an API call that does not send it."""
    return len(values) > PANEL_BETTER_SOUND and bool(values[PANEL_BETTER_SOUND])


def panel_continuation(values) -> extend.ContinuationSettings:
    """The panel's Continuation controls; derives direction from Start/End modes when PANEL_ANCHORS is present."""
    save_full = True if len(values) <= PANEL_CONT_SAVE_FULL else (values[PANEL_CONT_SAVE_FULL] is not False)
    if len(values) > PANEL_CONTINUATION.stop:
        (save_latent, cont_from, windows, overlap, crossfade, stitch_previous,
         window_prompts, _direction, cont_to) = _pad_slice(values, PANEL_CONTINUATION)
        start_mode, _first_raw, end_mode, _s_scale, _e_scale = _pad_slice(values, PANEL_ANCHORS)
        return extend.resolve_anchor_settings(
            start_mode, end_mode, save_latent, cont_from, cont_to,
            windows, overlap, crossfade, stitch_previous, window_prompts,
            save_full_latent=save_full,
        )
    raw = _pad_slice(values, PANEL_CONTINUATION)
    return extend.parse_settings([*raw, save_full])


def panel_accel(values) -> dict:
    """Parse PANEL_ACCEL (2-Stage Video Latent Upscale and Veda/H3-Sparse Attention) with safe defaults."""
    (hires_scale, attention_mode, hires_refiner, hires_steps, hires_strength, hires_keep_audio,
     veda_sparsity, veda_ref_sparsity, veda_full_steps, veda_full_layers, veda_verbose,
     hires_source_latent) = _pad_slice(values, PANEL_ACCEL)
    attn = str(attention_mode or veda_bridge.ATTN_DEFAULT)
    if attn not in veda_bridge.ATTN_CHOICES:
        attn = veda_bridge.ATTN_DEFAULT
    override_loras = len(values) > PANEL_HIRES_OVERRIDE_LORAS and bool(values[PANEL_HIRES_OVERRIDE_LORAS])
    vh = video_hires.parse_settings(
        (hires_scale, hires_refiner, hires_steps, hires_strength, hires_keep_audio, hires_source_latent, override_loras)
    )
    veda_opts = veda_bridge.VedaOptions(
        video_sparsity=str(veda_sparsity or "trained"),
        ref_sparsity=str(veda_ref_sparsity or "trained"),
        full_steps=str(veda_full_steps or ""),
        full_layers=str(veda_full_layers or ""),
        verbose=bool(veda_verbose),
    )
    desmear = temporal_desmear.parse_settings(_pad_slice(values, PANEL_DESMEAR))
    return {"video_hires": vh, "attention_mode": attn, "veda_options": veda_opts, "desmear": desmear}


def control_model_path(value):
    """A Fun ControlNet chosen by file name (the panel's list) or given as a path (an API call)."""
    if not value:
        return None
    if Path(value).is_file():
        return str(Path(value).resolve())
    path = control_models().get(value)
    if path is None:
        raise H3Error(f"Fun ControlNet {value} was not found. Put it in models/ControlNet and refresh the list.")
    return path


def control_folders():
    from modules import paths_internal
    from modules_forge import shared as forge_shared
    folders = [forge_shared.controlnet_dir, *getattr(forge_shared.cmd_opts, "controlnet_dirs", [])]
    # ComfyUI's folder for model patches, in case models are shared with it
    folders.append(str(Path(paths_internal.models_path) / "model_patches"))
    try:
        # reForge: --model-patches-dir and its setting
        from modules_forge import role_loader
        folders += role_loader.role_roots("model_patch")
    except ImportError:
        pass
    return list(dict.fromkeys(str(folder) for folder in folders if folder))


def control_models():
    from . import control
    return control.list_models(control_folders())


def run_preprocessor(name, resolution):
    """The frame function of a Forge Neo preprocessor; the legacy ones keep their model between frames (they unload
    it after every call otherwise), see finish_preprocessor."""
    from modules_forge.shared import supported_preprocessors
    preprocessor = supported_preprocessors.get(name)
    if preprocessor is None:
        raise H3Error(f"Forge has no {name} preprocessor; check that its built-in ControlNet extensions are enabled.")
    sliders = [slider_default(slider) for slider in (preprocessor.slider_1, preprocessor.slider_2, preprocessor.slider_3)]
    unload = getattr(preprocessor, "unload_function", None)
    if unload is not None:
        preprocessor.unload_function = None
        _unloads.append((preprocessor, unload))

    def run(frame):
        try:
            return preprocessor(frame, resolution, *sliders)
        except Exception as e:
            raise H3Error(f"The {name} preprocessor failed: {type(e).__name__}: {e}") from e

    return run


def slider_default(slider):
    """A preprocessor slider's default value, as the ControlNet panel would send it; None when it is hidden."""
    settings = getattr(slider, "gradio_update_kwargs", None) or {}
    return settings.get("value") if settings.get("visible") else None


_unloads = []


def finish_preprocessor():
    while _unloads:
        preprocessor, unload = _unloads.pop()
        preprocessor.unload_function = unload
        try:
            unload()
        except Exception as e:
            print(f"[MiniMax H3] could not unload the {preprocessor.name} preprocessor: {e}")


def control_summary(controls):
    texts = []
    for control in controls:
        parts = [kind for kind, used in (("control video", control.frames is not None),
                                         ("inpainting mask", control.mask is not None)) if used]
        by = f" ({control.preprocessor})" if control.preprocessor else ""
        texts.append(f"{' and '.join(parts)}{by}, strength {control.strength:g}")
    return f"Fun ControlNet {Path(controls[0].model).name}: {'; '.join(texts)}"


def control_infotext(controls):
    params = {"H3 Control model": Path(controls[0].model).stem}
    for n, control in enumerate(controls):
        prefix = "H3 Control" if n == 0 else f"H3 Control {n + 1}"
        params[f"{prefix} strength"] = control.strength
        if control.preprocessor:
            params[f"{prefix} preprocessor"] = control.preprocessor
        if (control.start, control.end) != (0.0, 1.0):
            params[f"{prefix} range"] = f"{control.start:g}-{control.end:g}"
        if control.mask is not None:
            params[f"{prefix} inpainting"] = True
    return params


def collect_control(settings, width, height, frames, ffmpeg=""):
    from modules import shared

    from . import control
    if not settings:
        return None
    try:
        return control.collect(control_model_path(settings["model"]), settings["video"], settings["preprocessor"],
                               settings["mask"], settings["source"], settings["strength"], settings["start"],
                               settings["end"], width, height, frames, ffmpeg,
                               run_preprocessor=lambda name: run_preprocessor(name, min(width, height)),
                               cancelled=lambda: bool(shared.state.interrupted or shared.state.skipped))
    finally:
        finish_preprocessor()


def _release_heavy_h3_attrs(p) -> None:
    """Release heavy per-run tensors/latents/restore callbacks on error or postprocess exit (Bug 7)."""
    restore_sr = getattr(p, "h3_spot_repair_sampler_restore", None)
    if callable(restore_sr):
        try:
            restore_sr()
        except Exception:
            pass
    p.h3_spot_repair_sampler_restore = None
    for attr in (
        "h3_controls",
        "h3_references",
        "h3_reference_audios",
        "h3_reference_videos",
        "h3_reference_images",
    ):
        setattr(p, attr, [])
    for attr in (
        "h3_soundtrack",
        "h3_first_frame",
        "h3_last_frame",
        "h3_guide",
        "h3_continuation_source",
        "h3_continuation_end_source",
        "h3_continuation_tail",
        "h3_continuation_end_head",
        "h3_continuation_deferred_first",
        "h3_continuation_deferred_last",
        "h3_continuation_sample_call",
        "h3_continuation_full_result",
        "h3_video_hires_source",
        "h3_video_hires_windows",
        "h3_video_hires_prompts",
        "h3_video_hires_upscaled_source",
        "h3_video_hires_regen_unet",
        "h3_video_hires_cond_cache",
        "h3_video_hires_uc_cache",
        "h3_video_hires_desmear_holds",
        "h3_video_hires_desmear_only_latent",
        "h3_video_hires_desmear_orig_audio",
        "h3_video_hires_desmear_stretched_audio",
        "h3_desmear",
        "h3_desmear_model",
        "h3_spot_repair_job",
        "h3_spot_repair_saved",
        "h3_reserve_low_rank_fn",
    ):
        setattr(p, attr, None)
    p.h3_video_hires_decoupled = False


def before_process(p, output, include_audio, audio_shift=AUDIO_SHIFT, ref_audios=(), ref_videos=(), keep_soundtrack=True,
                   guide=None, ref_media=(), control=None, control2=None, soundtrack=GENERATED_SOUNDTRACK, upscale=None,
                   last_frame=None, frame_instruction=False, better_sound=False, continuation=None, first_frame=None,
                   first_frame_scale=None, last_frame_scale=None, video_hires_settings=None,
                   attention_mode=veda_bridge.ATTN_DEFAULT, veda_options=None, desmear=None):
    """Before Forge loads the model: check the request and turn Frames into a single H3 generation."""
    p.h3_request = None
    p.h3_better_sound = bool(better_sound)
    set_pending_error(None)
    try:
        _before_process(p, output, include_audio, audio_shift, ref_audios, ref_videos, keep_soundtrack, guide, ref_media,
                        control, control2, soundtrack, upscale, last_frame, frame_instruction,
                        continuation=continuation, first_frame=first_frame,
                        first_frame_scale=first_frame_scale, last_frame_scale=last_frame_scale,
                        video_hires_settings=video_hires_settings,
                        attention_mode=attention_mode, veda_options=veda_options, desmear=desmear)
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
                       better_sound=panel_better_sound(values), continuation=panel_continuation(values),
                       video_hires_settings=accel["video_hires"], attention_mode=accel["attention_mode"],
                       veda_options=accel["veda_options"], desmear=accel["desmear"])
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
    p.h3_controls = []
    p.h3_soundtrack = None
    p.h3_upscale = None
    p.h3_first_frame = None
    p.h3_last_frame = None
    p.h3_frame_instruction = False
    p.h3_references = []
    p.h3_reference_audios = []
    p.h3_reference_videos = []
    p.h3_reference_images = []
    p.h3_guide = None
    p.h3_continuation = None
    p.h3_continuation_source = None
    p.h3_continuation_end_source = None
    p.h3_continuation_tail = None
    p.h3_continuation_end_head = None
    p.h3_continuation_sample_call = None
    p.h3_detail = p.h3_detail_files = p.h3_draft = None
    p.h3_video_hires = None
    p.h3_video_hires_draft = None
    p.h3_video_hires_files = None
    p.h3_video_hires_saved = None
    p.h3_video_hires_source = None
    p.h3_video_hires_windows = None
    p.h3_video_hires_prompts = None
    p.h3_video_hires_decoupled = False
    p.h3_video_hires_upscaled_source = None
    p.h3_video_hires_regen_unet = None
    p.h3_video_hires_cond_cache = None
    p.h3_video_hires_uc_cache = None
    p.h3_video_hires_desmear_holds = None
    p.h3_video_hires_desmear_only_latent = None
    p.h3_video_hires_desmear_orig_audio = None
    p.h3_video_hires_desmear_stretched_audio = None
    p.h3_desmear = None
    p.h3_desmear_model = None
    p.h3_spot_repair_job = None
    p.h3_spot_repair_saved = None
    p.h3_spot_repair_sampler_restore = None
    p.h3_sr_bridge_pinned = False
    p.h3_continuation_deferred_first = None
    p.h3_continuation_deferred_last = None
    p.h3_continuation_full_result = None
    p.h3_progress_jobs_per_window = 1
    p.h3_reserve_low_rank_fn = None
    p.h3_attention_mode = str(attention_mode or veda_bridge.ATTN_DEFAULT)
    p.h3_veda_options = veda_options


def _resolve_video_hires_files(settings: video_hires.VideoHiresSettings) -> tuple[str, str | None]:
    regen_lora = None
    if settings.refiner == video_hires.REFINER_REGEN_2K:
        regen_lora = detail.find_lora(lora_folders())
        if regen_lora is None:
            raise detail.missing_lora()
    return detail.upscaler_path(), regen_lora


def _prepare_from_latent(p, request, video_hires_settings, continuation, control):
    raw_prompt = getattr(p, "prompt", "")
    source_state, vh_windows = video_hires.validate_from_latent_request(
        video_hires_settings,
        request,
        has_control=bool(control),
        has_guide=p.h3_guide is not None,
        overlap_frames=(continuation.overlap_frames if continuation is not None else extend.DEFAULT_OVERLAP_FRAMES),
        attention_mode=getattr(p, "h3_attention_mode", None),
        model_bytes=video_hires.detect_loaded_dit_bytes(getattr(p, "sd_model", None)),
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
    p.h3_video_hires = video_hires_settings
    p.h3_video_hires_source = source_state
    p.h3_video_hires_windows = vh_windows
    p.h3_video_hires_prompts = vh_prompts
    p.h3_video_hires_files = _resolve_video_hires_files(video_hires_settings)
    p.h3_video_hires_draft = None
    return request, continuation, vh_windows


def _before_process(p, output, include_audio, audio_shift, ref_audios=(), ref_videos=(), keep_soundtrack=True, guide=None,
                    ref_media=(), control=None, control2=None, soundtrack=GENERATED_SOUNDTRACK, upscale=None,
                    last_frame=None, frame_instruction=False, continuation=None, first_frame=None,
                    first_frame_scale=None, last_frame_scale=None, video_hires_settings=None,
                    attention_mode=veda_bridge.ATTN_DEFAULT, veda_options=None, desmear=None):
    _reset_h3_processing_state(p, attention_mode, veda_options)
    info = select_h3(p)
    if info is None:
        return
    p.h3_checkpoint = info.filename
    _drop_refiner(p)
    from modules import processing, shared
    is_img2img = isinstance(p, processing.StableDiffusionProcessingImg2Img)
    p.h3_is_img2img = is_img2img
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
    if sr_job is not None and sr_job.spec.mode == "repair":
        # Decision #6: armed Spot-Repair runs exclusively using its own dimensions and ignores leftover UI state.
        p.h3_spot_repair_job = sr_job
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
    p.h3_fast = components.dit.variant == "fast"
    p.h3_experimental = components.experimental
    if components.experimental:
        print(f"[MiniMax H3] {VARIANT_LABELS[variant]} with the {components.experimental} (experimental: it was not "
              "released with this text encoder)")
    if p.h3_fast:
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
        p.h3_reference_images = images if variant == PH3_IMAGE else []
    else:
        if not is_img2img and not still:
            first = keyframes.first_frame(p, p.width, p.height, chosen_first, scale=first_frame_scale)
        last = keyframes.last_frame(
            p, p.width, p.height, None if still else chosen,
            scale=None if (still or chosen is None) else last_frame_scale,
        )
    p.h3_first_frame = first
    request = GenerationRequest(width=p.width, height=p.height, frames=p.batch_size, output=output, include_audio=include_audio,
                                first_frame=(is_img2img or first is not None) and mode == "fl2va", last_frame=last is not None,
                                audio_shift=audio_shift, mode=mode, references=len(refs),
                                reference_audios=len(ref_audios), reference_videos=len(ref_videos),
                                guide_frame=guide["frame"] if guide else None, control=bool(control),
                                variant=variant)
    if mode == "ref2va":
        # decoded only once the request is valid; a reference video keeps at most the clip's own length
        audios = references.collect_audios(ref_audios, ffmpeg)
        # a still is one frame, but a reference video still needs the shortest grid length
        videos = references.collect_videos(ref_videos, max(request.frames, MIN_FRAMES), bool(keep_soundtrack), ffmpeg)
    if guide:
        p.h3_guide = references.collect_guide(request.guide_index, request.frames, p.width, p.height, guide["video"],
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
        p.h3_controls = [collect_control(control, p.width, p.height, request.frames, ffmpeg)]
        if control2:
            # the same Fun ControlNet with another condition; the video above unless it has its own, no inpainting
            second = {**control2, "model": control["model"], "video": control2["video"] or control["video"],
                      "mask": None, "source": None}
            p.h3_controls.append(collect_control(second, p.width, p.height, request.frames, ffmpeg))
        if getattr(p, "cfg_scale", 1.0) != 1.0:
            print(f"[MiniMax H3] the Fun ControlNet is guidance-distilled: use CFG 1 (CFG {p.cfg_scale:g} applies guidance twice)")
    if request.output == "Video" and soundtrack not in (None, "", GENERATED_SOUNDTRACK):
        if request.include_audio:
            # with inpainting only, the video being redrawn
            control_video = (control["video"] or control["source"]) if control else None
            p.h3_soundtrack = references.source_soundtrack(soundtrack, p.h3_guide, control_video,
                                                           ref_videos if mode == "ref2va" else (), ffmpeg)
        else:
            print(f"[MiniMax H3] Soundtrack {soundtrack} is not used: the video is written without audio")
    if request.output == "Video":
        find_ffmpeg(ffmpeg)
        if upscale:
            upscale_module.find(upscale["upscaler"])
            p.h3_upscale = upscale
    p.h3_soundtrack_choice = soundtrack if p.h3_soundtrack is not None else None
    if image_model and not is_img2img:
        p.h3_detail = detail_plan(p, variant)
    elif not still and video_hires_settings is not None and video_hires_settings.active and not video_hires_settings.is_from_latent:
        draft_dims = video_hires.validate_request(
            video_hires_settings, request,
            has_control=bool(control), has_guide=p.h3_guide is not None,
        )
        if draft_dims is not None:
            p.h3_video_hires = video_hires_settings
            p.h3_video_hires_draft = draft_dims
            p.h3_video_hires_files = _resolve_video_hires_files(video_hires_settings)
    if not still and desmear is not None and desmear.active and request.output == "Video":
        if bool(control):
            raise H3Error("Temporal De-Smear is not compatible with Fun ControlNet. Set De-Smear to Off.")
        if p.h3_guide is not None:
            raise H3Error("Temporal De-Smear is not compatible with Guide video/audio. Set De-Smear to Off.")
        if (
            p.h3_continuation is not None
            and p.h3_continuation.windows > 1
            and p.h3_video_hires is not None
            and p.h3_video_hires.scale in video_hires.SCALE_FACTORS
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
        p.h3_desmear = desmear
        p.h3_desmear_model = desmear_model
    if not still and p.h3_attention_mode == veda_bridge.ATTN_VEDA:
        ok, veda_msg = veda_bridge.probe_veda_status(request.mode)
        if not ok:
            raise H3Error(veda_msg)
        veda_bridge.resolve_predictor_path(request.mode, auto_download=True)
    p.h3_request = request
    p.h3_last_frame = last
    # an API request has its prompt sent as it is: its caller writes the line, or leaves it out
    p.h3_frame_instruction = bool(frame_instruction) and request.keyframes and not getattr(p, "is_api", False)
    p.h3_references = refs
    p.h3_reference_audios = audios
    p.h3_reference_videos = videos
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
    if p.h3_guide is not None:
        kinds = " and ".join(kind for kind, used in (("frames", p.h3_guide.frames is not None),
                                                      ("audio", p.h3_guide.audio is not None)) if used)
        conditioning += f", guide {kinds} at frame {request.guide_index}"
    if p.h3_continuation is not None:
        conditioning += f", continuation ({extend.format_plan(request.frames, p.h3_continuation)})"
    if p.h3_controls:
        conditioning += ", " + control_summary(p.h3_controls)
    if p.h3_soundtrack is not None:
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
    request = getattr(p, "h3_request", None)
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
    first = getattr(p, "h3_first_frame", None)
    last = getattr(p, "h3_last_frame", None)
    refs = getattr(p, "h3_references", [])
    audios = getattr(p, "h3_reference_audios", [])
    videos = getattr(p, "h3_reference_videos", [])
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
    guide = getattr(p, "h3_guide", None)
    engine.set_guide(guide)
    continuation = getattr(p, "h3_continuation", None)
    cont_source = getattr(p, "h3_continuation_source", None)
    cont_tail = getattr(p, "h3_continuation_tail", None)
    p.h3_continuation_deferred_last = None
    p.h3_continuation_deferred_first = None
    is_backward = bool(continuation is not None and continuation.is_backward and cont_source is not None)
    if continuation is not None and continuation.windows > 1:
        if is_backward and engine.first_frame is not None:
            # Hold the opening keyframe for the earliest (final) backward window before prompt conditioning runs.
            p.h3_continuation_deferred_first = engine.first_frame
            engine.first_frame = None
        elif not is_backward and engine.last_frame is not None:
            # Hold the ending keyframe for the final window before prompt conditioning runs.
            p.h3_continuation_deferred_last = engine.last_frame
            engine.last_frame = None
    vh = getattr(p, "h3_video_hires", None)
    vh_windows = getattr(p, "h3_video_hires_windows", None) or ()
    vh_multi = bool(vh is not None and vh.is_from_latent and len(vh_windows) > 1)
    if vh_multi and engine.last_frame is not None and p.h3_continuation_deferred_last is None:
        p.h3_continuation_deferred_last = engine.last_frame
        engine.last_frame = None
    if hasattr(engine, "set_capture_latents"):
        engine.set_capture_latents(bool((continuation is not None and continuation.save_latent) or vh_multi))
    if hasattr(engine, "set_guide_latents"):
        engine.set_guide_latents(cont_tail)
    if (continuation is not None and (cont_tail is not None or continuation.windows > 1)) or vh_multi:
        p.clear_prompt_cache()
    if continuation is not None:
        end_source = getattr(p, "h3_continuation_end_source", None)
        p.extra_generation_params.update(extend.plan_infotext(continuation, cont_source, end_source))
    controls = getattr(p, "h3_controls", [])
    engine.set_control(controls)
    if controls:
        p.extra_generation_params.update(control_infotext(controls))
    if getattr(p, "h3_soundtrack", None) is not None:
        p.extra_generation_params["H3 Soundtrack"] = p.h3_soundtrack_choice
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
    p.extra_generation_params.update({"H3 Variant": "FastH3"} if getattr(p, "h3_fast", False) else {})
    if request.variant == PH3_IMAGE:
        _use_ph3_sampling(p)
    elif request.variant == H3_IMAGE:
        _use_h3_image_sampling(p, engine)
    if getattr(p, "h3_experimental", ""):
        # a pairing the models were not released with (models.Components.experimental), with any variant
        p.extra_generation_params["H3 Experimental"] = p.h3_experimental
    p.extra_generation_params.update({"H3 Mode": "Ref2VA"} if request.mode == "ref2va" else {})
    p.extra_generation_params.update({"H3 References": request.references} if request.references else {})
    p.extra_generation_params.update({"H3 Reference videos": request.reference_videos} if request.reference_videos else {})
    p.extra_generation_params.update({"H3 Guide frame": request.guide_index} if guide is not None else {})
    p.extra_generation_params.update({"H3 Reference audios": request.reference_audios} if request.reference_audios else {})
    p.extra_generation_params.update({"H3 First frame": True} if request.first_frame else {})
    p.extra_generation_params.update({"H3 Last frame": True} if request.last_frame else {})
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
    desmear_cfg = getattr(p, "h3_desmear", None)
    desmear_model = getattr(p, "h3_desmear_model", None)
    export_fps = (
        desmear_cfg.output_fps
        if (desmear_cfg is not None and desmear_cfg.active and desmear_model)
        else FPS
    )
    p.extra_generation_params.update({"H3 Frames": request.frames, "H3 FPS": export_fps,
                                      "H3 Audio": request.include_audio, "H3 Output": request.output})
    if request.audio_shift != AUDIO_SHIFT and request.variant not in STILL_VARIANTS:
        p.extra_generation_params["H3 Audio shift"] = request.audio_shift
    if getattr(p, "h3_upscale", None):
        p.extra_generation_params.update({"H3 Upscaler": p.h3_upscale["upscaler"], "H3 Upscale by": p.h3_upscale["scale"]})
    plan = getattr(p, "h3_detail", None)
    if plan is not None:
        # Forge records the Hires. fix fields themselves (Hires upscale, steps, Denoising strength...)
        p.extra_generation_params[detail.INFOTEXT] = plan.label()
    vh = getattr(p, "h3_video_hires", None)
    if vh is not None and vh.active:
        p.extra_generation_params[video_hires.INFOTEXT] = vh.label()
    if desmear_cfg is not None and desmear_cfg.active:
        p.extra_generation_params[temporal_desmear.INFOTEXT] = desmear_cfg.label()
    attn_mode = getattr(p, "h3_attention_mode", veda_bridge.ATTN_DEFAULT)
    if request.output == "Video" and attn_mode != veda_bridge.ATTN_DEFAULT:
        p.extra_generation_params[video_hires.ATTN_INFOTEXT] = attn_mode
    if request.variant == H3_IMAGE:
        _, canvas, first = generation_sizes(p, request)
        size = f"{canvas[0]}x{canvas[1]}"
        p.extra_generation_params[GENERATION_SIZE_INFOTEXT] = size if plan is None else f"{first[0]}x{first[1]}, {size}"


def _set_frame_instruction(p, engine, request):
    """With a first or last frame and the panel's box on, the engine puts MiniMax's instruction line in front of the
    prompt it encodes (frame_line.py); the prompt itself stays as written, in the infotext too."""
    added = bool(getattr(p, "h3_frame_instruction", False))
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
    path = getattr(p, "h3_checkpoint", None)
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
    output, canvas, _ = generation_sizes(p, p.h3_request)
    if canvas != output:
        print(f"[MiniMax H3] {output[0]}x{output[1]} is below 4 MP: generating at {canvas[0]}x{canvas[1]} and scaling "
              "down with an exact area filter (Settings > MiniMax H3)")
    else:
        size = h3_image.size_advice(*output)
        if size:
            print(f"[MiniMax H3] {size}")


def _clear_bridge_bg_lock(p) -> None:
    if not getattr(p, "h3_sr_bridge_pinned", False):
        return
    engine = getattr(p, "sd_model", None)
    generation = getattr(engine, "generation", None)
    if generation is not None:
        generation.pinned_video = None
        generation.video_denoise_mask = None
    p.h3_sr_bridge_pinned = False


def _apply_bridge_bg_lock(p, engine, job, continuation) -> None:
    cont_source = getattr(p, "h3_continuation_source", None)
    end_source = getattr(p, "h3_continuation_end_source", None)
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
    p.h3_sr_bridge_pinned = True
    p.extra_generation_params[spot_repair.INFOTEXT] = spot_repair.job_summary(job)


def before_sampling(p, noise):
    import torch

    from .native import patches
    request = getattr(p, "h3_request", None)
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
    plan = getattr(p, "h3_detail", None)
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
    continuation = getattr(p, "h3_continuation", None)
    vh = getattr(p, "h3_video_hires", None)
    vh_draft = getattr(p, "h3_video_hires_draft", None)
    desmear = getattr(p, "h3_desmear", None)
    desmear_model = getattr(p, "h3_desmear_model", None)
    desmear_active = bool(desmear is not None and desmear.active and desmear_model and request.output == "Video")
    sr_tab = "img2img" if _is_img2img(p) else "txt2img"
    sr_job = spot_repair.get_armed_job(sr_tab) if request.output == "Video" else None
    p.h3_spot_repair_job = sr_job
    sr_repair_active = bool(sr_job is not None and sr_job.spec.mode == "repair")
    base_unet = getattr(getattr(engine, "forge_objects", None), "unet", None)
    p.h3_reserve_low_rank_fn = _reserve_low_rank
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
        vh_windows = getattr(p, "h3_video_hires_windows", None) or ()
        shape = engine.prepare(vh_windows[0].frames, request.width, request.height, int(p.seeds[0]))
        upscaler_path, regen_lora = p.h3_video_hires_files
        video_hires.install_from_latent_sampler(
            p, request, vh,
            source_state=p.h3_video_hires_source,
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
        shape = engine.prepare(request.frames, draft_w, draft_h, int(p.seeds[0]))
        _capture_continuation_sample(p)
        upscaler_path, regen_lora = p.h3_video_hires_files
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
        shape = engine.prepare(request.frames, width, height, int(p.seeds[0]))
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
    p.h3_video_hires_decoupled = vh_decoupled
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
        key = edit_noise.pictures_key(getattr(p, "h3_references", None))
        if key:
            p.rng = edit_noise.ShuffledRNG(p.rng, key, engine.generation.shapes.video)
    p.modified_noise = p.rng.next().to(device=noise.device, dtype=noise.dtype)
    if getattr(p, "init_latent", None) is not None:
        # img2img samples from init_latent at full denoise; the packed start is pure noise
        p.init_latent = torch.zeros_like(p.modified_noise)
    patches.begin_sampling()


def _configure_run_progress(p, request, engine, vh, vh_draft, continuation, vh_decoupled: bool) -> None:
    """Set Forge's job_count and total_tqdm total on iteration 0 so multi-window bars stay accurate."""
    from .native import progress as h3_progress

    if int(getattr(p, "iteration", 0) or 0) != 0:
        return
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
        n_win = max(1, len(getattr(p, "h3_video_hires_windows", None) or ()))
        total_jobs = (n_win + (1 if vh_decoupled else 0)) * n_iter
        h3_progress.configure_jobs(total_jobs, total_steps=max(1, s2_steps) * n_win * n_iter)
        p.h3_progress_jobs_per_window = 1
    elif continuation is not None and continuation.windows > 1 and request.output == "Video":
        has_s2 = bool(vh is not None and vh_draft is not None)
        jobs_per_win = 2 if has_s2 else 1
        win_steps = max(1, int(getattr(p, "steps", 1) or 1)) + (s2_steps if has_s2 else 0)
        h3_progress.configure_jobs(
            continuation.windows * jobs_per_win * n_iter,
            total_steps=continuation.windows * win_steps * n_iter,
        )
        p.h3_progress_jobs_per_window = jobs_per_win
    elif vh is not None and vh_draft is not None and request.output == "Video":
        win_steps = max(1, int(getattr(p, "steps", 1) or 1)) + s2_steps
        h3_progress.configure_jobs(2 * n_iter, total_steps=win_steps * n_iter)
        p.h3_progress_jobs_per_window = 2
    else:
        p.h3_progress_jobs_per_window = 1


def _is_from_latent_decoupled_eligible(p, request, engine) -> bool:
    """Return True when multi-window `From latent` can run the 4-phase decoupled pipeline (skipping Window 1 VAE)."""
    sr_job = getattr(p, "h3_spot_repair_job", None)
    if getattr(getattr(sr_job, "spec", None), "mode", None) == "repair":
        return False
    vh = getattr(p, "h3_video_hires", None)
    vh_windows = getattr(p, "h3_video_hires_windows", None) or ()
    if vh is None or not vh.is_from_latent or len(vh_windows) <= 1:
        return False
    if request.output != "Video":
        return False
    if getattr(engine, "better_sound", False):
        return False
    source_state = getattr(p, "h3_video_hires_source", None)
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
    if not getattr(p, "h3_better_sound", False):
        return
    reason = None
    if request.variant in STILL_VARIANTS or request.frames == 1:
        reason = "a still image has no sound"
    elif not request.include_audio:
        reason = "Include generated audio is off"
    elif getattr(p, "h3_soundtrack", None) is not None:
        reason = "the video keeps a source's own sound"
    elif getattr(p, "h3_fast", False):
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
    sampler = getattr(p, "sampler", None)
    if sampler is None:
        return
    original = sampler.sample

    def sample(*args, **kwargs):
        sampler.sample = original
        samples = original(*args, **kwargs)
        p.h3_draft = samples.detach()
        return samples

    sampler.sample = sample


def _upscaled_draft(p, width, height):
    """The first pass's video latent doubled by the latent upscaler, with its audio rows (empty, or a still's two)."""
    generation = getattr(p.sd_model, "generation", None)
    draft = getattr(p, "h3_draft", None)
    if draft is None or generation is None:
        raise H3Error("Regenerate 2K Detail: the first pass's latent did not reach the detail pass. Check the console "
                      "for an earlier error.")
    video, audio = generation.shapes.unpack(draft[:1].float().cpu())
    _, upscaler = p.h3_detail_files
    return detail.upscale_latent(video, height // 16, width // 16, upscaler), audio


def _detail_references(p, request, width, height):
    """P-H3-Image encodes an edit's pictures at the generated area: the detail pass takes them at its own, as Wan2GP's
    phase 2 does. MiniMax-H3-Image sizes them whatever the output, and a text-to-image request has none."""
    images = getattr(p, "h3_reference_images", None)
    if request.mode != "ref2va" or not images:
        return
    p.sd_model.set_references([references.prepare(image, width, height) for image in images])


def _start_detail_pass(p, plan, draft):
    """The detail pass on Forge's hires pass: the Regenerate 2K LoRA on this pass's UNet, the detail sigmas in place of
    the schedule, and the upscaled latent in place of the one Forge resized."""
    engine = p.sd_model
    video, audio = draft
    packed = engine.generation.shapes.pack(video, audio.to(video.dtype))
    lora, _ = p.h3_detail_files
    detail.apply_lora(engine, lora)
    p.sampler_noise_scheduler_override = detail.schedule(plan)
    sampler = p.sampler
    original = sampler.sample_img2img

    def sample_img2img(p_, x, noise, *args, **kwargs):
        sampler.sample_img2img = original
        return original(p_, packed.to(device=noise.device, dtype=noise.dtype), noise, *args, **kwargs)

    sampler.sample_img2img = sample_img2img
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
    from .native.engine import still_sampling_memory, still_sampling_tokens
    engine = p.sd_model
    reserved = still_sampling_memory(engine.generation)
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
    from .native import oom_recovery
    from .native.engine import video_sampling_memory
    if getattr(generation, "veda", None) is not None:
        attn_mode = "veda"
    elif getattr(generation, "sparse", None) is not None:
        attn_mode = "sparse"
    else:
        attn_mode = "dense"
    target = video_sampling_memory(generation, attention_mode=attn_mode) + oom_recovery.extra_video_reserve_bytes()
    orig_unet = forge_objects.unet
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
    request = getattr(p, "h3_request", None)
    video_output = request is None or request.output == "Video"
    attn_mode = getattr(p, "h3_attention_mode", veda_bridge.ATTN_DEFAULT)
    if video_output and attn_mode == veda_bridge.ATTN_VEDA:
        vtok = veda_bridge.generation_video_tokens(generation)
        if 0 < vtok < veda_bridge.MIN_VIDEO_TOKENS:
            print(
                f"[MiniMax H3] Veda skipped on small grid ({vtok} video tokens < {veda_bridge.MIN_VIDEO_TOKENS}); "
                "using dense attention to avoid small-grid wobble"
            )
            return
        mode = request.mode if request is not None else getattr(engine, "mode", "fl2va")
        opts = getattr(p, "h3_veda_options", None) or veda_bridge.VedaOptions()
        generation.veda = veda_bridge.create_runner(mode, opts, auto_download=True)
        print(f"[MiniMax H3] Veda Sparse Attention enabled ({mode}, {opts.video_sparsity} video / {opts.ref_sparsity} ref)")
        return
    if video_output and attn_mode == veda_bridge.ATTN_H3_SPARSE:
        vsa = getattr(p, "h3_fast", False)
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
    vsa = getattr(p, "h3_fast", False)
    predictor = engine.forge_objects.unet.model.predictor
    generation.sparse = sparse.from_settings(settings, predictor.percent_to_sigma, vsa=vsa)
    mode = "VSA, as FastH3 was trained" if vsa else "text, picture and audio rows exact"
    print(f"[MiniMax H3] Sparse Attention Integrated: H3 sparse attention ({mode})")


def _run_continuation_windows(p, request, continuation, engine, first_frames, first_audio,
                              first_video_latent, first_audio_latent, checkpoint_path,
                              prev_video_path: str = "", prev_total_frames: int = 0,
                              *, stream_output_path: Path | None = None,
                              stream_ffmpeg: str = "", stream_infotext: str = "",
                              stream_fps: int = FPS, stream_result: dict | None = None):
    """Chain Windows 2..N in-memory using clean-latent tails, saving a checkpoint after every window."""
    extra_kw = {}
    if stream_output_path is not None and video_hires._accepts_kwarg(
        continuation_runner.run_continuation_windows, "stream_output_path"
    ):
        extra_kw.update(
            stream_output_path=stream_output_path,
            stream_ffmpeg=stream_ffmpeg,
            stream_infotext=stream_infotext,
            stream_fps=stream_fps,
            stream_result=stream_result,
        )
    return continuation_runner.run_continuation_windows(
        p, request, continuation, engine, first_frames, first_audio,
        first_video_latent, first_audio_latent, checkpoint_path,
        prev_video_path=prev_video_path, prev_total_frames=prev_total_frames,
        set_sparse_attention=_set_sparse_attention,
        reserve_video=_reserve_video,
        **extra_kw,
    )


def _finish_veda(p):
    engine = getattr(p, "sd_model", None)
    veda_bridge.finish_if_active(getattr(engine, "generation", None))


def after_sampling(p):
    from .native import patches
    if getattr(p, "h3_request", None) is not None:
        _clear_bridge_bg_lock(p)
        _finish_veda(p)
        video_hires._end_sampling(patches, evict_lora=not getattr(p, "h3_video_hires_decoupled", False))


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


def video_target(p, seed):
    """Where Forge Neo saves its own videos, named as it names its images: txt2img-videos / img2img-videos derived
    from the Videos output folder (or the single Output Directory, when Settings sets one), the image subfolder
    pattern when images are saved into subfolders, and the <counter>-<filename pattern> name, so the newest clip sorts last."""
    from modules import images, shared
    opts = shared.opts
    outdir_samples = getattr(opts, "outdir_samples", "")
    if outdir_samples:
        folder = Path(outdir_samples)
    else:
        txt2img_dir, img2img_dir, _ = video_output_dirs(opts)
        folder = img2img_dir if _is_img2img(p) else txt2img_dir
    prompts = getattr(p, "prompts", None)
    namegen = images.FilenameGenerator(p, seed, prompts[0] if prompts else p.prompt, image=None)
    to_dirs = getattr(opts, "save_to_dirs", False)
    if to_dirs:
        raw_sub = namegen.apply(getattr(opts, "directories_filename_pattern", "") or "[prompt_words]")
        safe_dir = _safe_subfolder(folder, raw_sub)
        if safe_dir is not None:
            folder = safe_dir
    tab = "img2img" if _is_img2img(p) else "txt2img"
    raw_clip_name = clip_naming.get_clip_name(tab)
    clip_subfolders: tuple[str, ...] = ()
    clip_stem = ""
    if raw_clip_name:
        try:
            clip_subfolders, clip_stem = clip_naming.sanitize_clip_name(raw_clip_name)
        except H3Error:
            clip_subfolders, clip_stem = (), ""
    if clip_subfolders:
        safe_clip_dir = clip_naming.safe_subfolder_path(
            folder, clip_subfolders, allowed_video_roots(opts, folder)
        )
        if safe_clip_dir is not None:
            folder = safe_clip_dir
    folder.mkdir(parents=True, exist_ok=True)
    pattern = (getattr(p, "override_settings", None) or {}).get("samples_filename_pattern")
    if pattern is None:
        pattern = getattr(opts, "samples_filename_pattern", "") or ("[seed]" if to_dirs else "[seed]-[prompt_spaces]")
    decoration = f"{clip_stem}-{seed}" if clip_stem else namegen.apply(pattern)
    numbered = getattr(opts, "save_images_add_number", True) or decoration == ""
    first = images.get_next_sequence_number(str(folder), "") if numbered else 0
    for n in range(500):
        if numbered:
            name = f"{first + n:05}-{decoration}" if decoration else f"{first + n:05}"
        else:
            # without the counter a name can repeat: a second clip gets a suffix instead of replacing the first
            name = decoration if n == 0 else f"{decoration}-{n}"
        target = folder / f"{name}.mp4"
        if (
            not target.exists()
            and not target.with_suffix(".json").exists()
            and not extend.continuation_path_for(target).exists()
            and not extend.full_latent_path_for(target).exists()
        ):
            return target.resolve()
    raise H3Error(f"No free file name for the H3 video in {folder}.")


def postprocess(p, processed):
    """After Forge's own outputs: write the MP4 with sound next to them."""
    request = getattr(p, "h3_request", None)
    if request is None:
        return
    from .native import patches
    decoupled = bool(getattr(p, "h3_video_hires_decoupled", False))
    video_hires._end_sampling(patches, evict_lora=not decoupled)
    _restore_continuation_sampler(p)
    p.h3_draft = None
    engine = p.sd_model
    generation = getattr(engine, "generation", None)
    from modules import shared
    try:
        decoupled_ready = bool(
            generation is not None
            and getattr(generation, "skip_video_decode", False)
            and (
                getattr(generation, "video_latent", None) is not None
                or getattr(p, "h3_video_hires_desmear_only_latent", None) is not None
            )
        )
        if request.output != "Video" or generation is None or (generation.frames is None and not decoupled_ready):
            return
        if shared.state.interrupted or shared.state.skipped:
            processed.comments += "H3 video not written: the generation was interrupted\n"
            return
        sr_job = getattr(p, "h3_spot_repair_job", None)
        _write_video(p, processed, request, generation)
        if sr_job is not None and getattr(getattr(sr_job, "spec", None), "mode", None) == "repair":
            sr_tab = "img2img" if _is_img2img(p) else "txt2img"
            spot_repair.clear_armed_job(sr_tab)
    finally:
        reset_fn = getattr(patches, "reset_sampling", None)
        if callable(reset_fn):
            reset_fn(evict_lora=True)
        elif decoupled:
            video_hires._end_sampling(patches, evict_lora=True)
        _clear_bridge_bg_lock(p)
        _finish_veda(p)
        _restore_continuation_sampler(p)
        saved_vh = getattr(p, "h3_video_hires_saved", None)
        if saved_vh is not None:
            video_hires.restore_full_res_state(engine, saved_vh)
            p.h3_video_hires_saved = None
        if hasattr(engine, "stage2_hook"):
            engine.stage2_hook = None
        _release_heavy_h3_attrs(p)
        detail.clear_lora_cache()
        from .native import oom_recovery

        oom_recovery.reset()
        engine.release_generation()


def _export_and_stitch_continuation(output, frames, audio, continuation, prev_video_path,
                                    prev_total_frames, infotext, cancelled, processed,
                                    end_video_path: str = "", end_total_frames: int = 0,
                                    bridge_completed: bool = True, *, fps: int = FPS):
    """Trim overlap(s), export the new segment, and optionally stitch with validated Start/End MP4s."""
    from modules import shared

    return continuation_runner.export_and_stitch_continuation(
        output, frames, audio, continuation, prev_video_path,
        prev_total_frames, infotext, cancelled, processed,
        end_video_path=end_video_path, end_total_frames=end_total_frames,
        bridge_completed=bridge_completed,
        ffmpeg=getattr(shared.opts, "h3_ffmpeg_path", ""),
        export_video_fn=export_video,
        stitch_videos_fn=stitch_videos,
        fps=fps,
    )


def _finalize_continuation_checkpoints(
    *,
    p,
    processed,
    request,
    generation,
    continuation,
    cont_source,
    end_source,
    checkpoint_path,
    full_checkpoint_path,
    final_video_path,
    total_frames,
    saved_window_index,
    stitched_prev,
    stitched_end,
    completed_windows,
    last_seed,
    last_video_latent,
    last_audio_latent,
    full_video_latent,
    full_audio_latent,
    full_window_specs,
    relative_paths: bool = True,
    video_roots=(),
    wrote_final_full: bool = False,
) -> tuple[str, str]:
    """Save the trailing .h3cont checkpoint and optional combined .h3full checkpoint."""
    ckpt_prev_video = extend.portable_video_path(
        final_video_path,
        base_dir=Path(checkpoint_path).parent,
        allowed_roots=video_roots,
        relative=relative_paths,
    )
    full_prev_video = extend.portable_video_path(
        final_video_path,
        base_dir=Path(full_checkpoint_path).parent,
        allowed_roots=video_roots,
        relative=relative_paths,
    )
    saved_latent = ""
    if stitched_end and end_source is not None:
        saved_latent = extend.save_checkpoint(
            checkpoint_path, end_source.video_latent, end_source.audio_latent,
            frames=end_source.frames, width=end_source.width, height=end_source.height,
            seed=end_source.seed, previous_video=ckpt_prev_video,
            window_index=saved_window_index,
            total_frames=total_frames,
            window_specs=end_source.window_specs or None,
            direction=end_source.direction,
        )
        processed.comments += f"H3 continuation latent saved to {saved_latent}\n"
    elif continuation is not None and continuation.save_latent and last_video_latent is not None:
        if full_window_specs:
            last_prompt = (
                full_window_specs[0]["prompt"]
                if (continuation.is_backward and cont_source is not None)
                else full_window_specs[-1]["prompt"]
            )
        else:
            last_prompt = p.prompt
        direction = (
            extend.DIRECTION_BACKWARD
            if (continuation.is_backward and cont_source is not None)
            else extend.DIRECTION_FORWARD
        )
        saved_latent = extend.save_single_window_checkpoint(
            checkpoint_path, last_video_latent, last_audio_latent,
            width=request.width, height=request.height,
            prompt=last_prompt, seed=last_seed, reference_prompt=p.prompt,
            previous_video=ckpt_prev_video, window_index=saved_window_index,
            total_frames=total_frames, direction=direction,
        )
        processed.comments += f"H3 continuation latent saved to {saved_latent}\n"

    saved_full_latent = ""
    if continuation is not None and continuation.save_latent and continuation.save_full_latent:
        can_skip_full = (
            wrote_final_full
            and cont_source is None
            and not stitched_prev
            and not stitched_end
            and Path(full_checkpoint_path).is_file()
        )
        if can_skip_full:
            saved_full_latent = str(Path(full_checkpoint_path).resolve())
            processed.comments += f"H3 full latent saved to {saved_full_latent}\n"
        else:
            if full_video_latent is not None and full_window_specs:
                combined_v = full_video_latent
                combined_a = full_audio_latent
                combined_specs = [dict(item) for item in full_window_specs]
            elif last_video_latent is not None:
                combined_v = last_video_latent
                combined_a = last_audio_latent
                combined_specs = [
                    extend.window_spec_entry(
                        0, int(last_video_latent.shape[2]),
                        overlap_frames=0, prompt=p.prompt, seed=generation.seed,
                    )
                ]
            else:
                combined_v = combined_a = None
                combined_specs = []
            if combined_v is not None:
                if (
                    cont_source is not None
                    and continuation.stitch_previous
                    and (cont_source.width, cont_source.height) == (request.width, request.height)
                ):
                    src_specs = extend.source_window_specs(cont_source)
                    combined_v, combined_a, combined_specs = extend.stitch_latent_and_specs(
                        combined_v, combined_a, combined_specs,
                        cont_source.video_latent, cont_source.audio_latent, src_specs,
                        overlap_frames=continuation.overlap_frames,
                        prepend=not continuation.is_backward,
                    )
                if (
                    stitched_end
                    and end_source is not None
                    and (end_source.width, end_source.height) == (request.width, request.height)
                ):
                    end_specs = extend.source_window_specs(end_source)
                    combined_v, combined_a, combined_specs = extend.stitch_latent_and_specs(
                        combined_v, combined_a, combined_specs,
                        end_source.video_latent, end_source.audio_latent, end_specs,
                        overlap_frames=continuation.overlap_frames,
                        prepend=False,
                    )
                if len(combined_specs) > 1 or completed_windows > 1 or bool(stitched_prev) or bool(stitched_end):
                    saved_full_latent = extend.save_full_clip_checkpoint(
                        full_checkpoint_path, combined_v, combined_a,
                        width=request.width, height=request.height,
                        seed=last_seed, window_specs=combined_specs,
                        previous_video=full_prev_video,
                        window_index=saved_window_index, total_frames=total_frames,
                    )
                    processed.comments += f"H3 full latent saved to {saved_full_latent}\n"

    if saved_latent:
        recent_latents.record_saved(saved_latent, is_full=False)
    if saved_full_latent:
        recent_latents.record_saved(saved_full_latent, is_full=True)

    return saved_latent, saved_full_latent


def _write_video_sidecar(
    output,
    *,
    p,
    request,
    generation,
    continuation,
    cont_source,
    vh,
    export_frames,
    export_audio,
    total_frames,
    info_text,
    last_seed,
    saved_window_index,
    stitched_prev,
    stitched_end,
    bridge_completed,
    export_fps: int = FPS,
    relative_paths: bool = True,
    video_roots=(),
    segment_frames: int | None = None,
) -> Path:
    """Write the JSON metadata sidecar next to an exported H3 MP4."""
    sidecar_path = Path(output).with_suffix(".json")
    fps_mult = max(1, int(export_fps or FPS) // FPS)
    sidecar_frames = int(total_frames) * fps_mult
    sidecar = dict(prompt=p.prompt, negative_prompt=p.negative_prompt, seed=generation.seed, width=request.width,
                   height=request.height, frames=sidecar_frames, fps=export_fps, steps=p.steps, sampler=p.sampler_name,
                   scheduler=p.scheduler, cfg=p.cfg_scale, include_audio=export_audio is not None,
                   first_frame=request.first_frame, last_frame=request.last_frame, mode=request.mode,
                   references=request.references, infotext=info_text)
    if continuation is not None and continuation.active:
        sidecar["last_seed"] = last_seed
        if bridge_completed:
            side_dir = extend.DIRECTION_BRIDGE
        elif continuation.is_backward and cont_source is not None:
            side_dir = extend.DIRECTION_BACKWARD
        else:
            side_dir = extend.DIRECTION_FORWARD
        stored_prev = extend.portable_video_path(
            stitched_prev,
            base_dir=sidecar_path.parent,
            allowed_roots=video_roots,
            relative=relative_paths,
        )
        stored_end = extend.portable_video_path(
            stitched_end,
            base_dir=sidecar_path.parent,
            allowed_roots=video_roots,
            relative=relative_paths,
        )
        eff_seg_frames = (
            int(segment_frames)
            if segment_frames is not None
            else (len(export_frames) // fps_mult if export_frames is not None else int(total_frames))
        )
        sidecar.update(extend.metadata_sidecar_text(stored_prev, eff_seg_frames, total_frames,
                                                    saved_window_index, direction=side_dir, end_video=stored_end))
    if getattr(p, "h3_frame_instruction", False):
        sidecar["frame_instruction"] = frame_line.line(p.prompt, request.first_frame, request.last_frame, request.frames)
    if vh is not None and vh.active:
        sidecar["video_hires"] = vh.label()
    desmear_cfg = getattr(p, "h3_desmear", None)
    if desmear_cfg is not None and desmear_cfg.active:
        sidecar["temporal_desmear"] = desmear_cfg.label()
    sr_job = getattr(p, "h3_spot_repair_job", None)
    if sr_job is not None and sr_job.spec.mode in ("repair", "bridge_bg_lock"):
        sidecar["spot_repair"] = spot_repair.job_summary(sr_job)
    attn_mode = getattr(p, "h3_attention_mode", veda_bridge.ATTN_DEFAULT)
    if attn_mode != veda_bridge.ATTN_DEFAULT:
        sidecar["attention_mode"] = attn_mode
    sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return sidecar_path


def _write_video(p, processed, request, generation):
    from modules import shared

    ffmpeg = getattr(shared.opts, "h3_ffmpeg_path", "")
    embed_meta = embed_mp4_metadata(shared.opts)
    relative_paths = use_relative_paths(shared.opts)
    # [T, H, W, 3] uint8, the form FFmpeg reads (None when Window 1 skipped VAE decode in decoupled mode).
    frames = _frames_to_uint8(generation.frames) if generation.frames is not None else None
    generation.frames = None
    soundtrack = getattr(p, "h3_soundtrack", None)
    audio = None
    if request.include_audio:
        audio = _waveform_to_numpy(generation.waveform) if soundtrack is None else soundtrack
    info_text = processed.infotexts[0] if processed.infotexts else processed.info
    mp4_infotext = info_text if embed_meta else ""
    target = video_target(p, generation.seed)
    continuation = getattr(p, "h3_continuation", None)
    cont_source = getattr(p, "h3_continuation_source", None)
    end_source = getattr(p, "h3_continuation_end_source", None)
    last_video_latent = getattr(generation, "video_latent", None)
    last_audio_latent = getattr(generation, "audio_latent", None)
    full_video_latent = None
    full_audio_latent = None
    full_window_specs = None
    last_seed = generation.seed
    completed_windows = 1
    was_interrupted = False
    checkpoint_path = extend.continuation_path_for(target)
    full_checkpoint_path = extend.full_latent_path_for(target)

    video_roots = allowed_video_roots(shared.opts, target.parent)
    prev_video_path, prev_total_frames, end_video_path, end_total_frames = (
        continuation_runner.resolve_checkpoint_videos(cont_source, end_source, video_roots, processed)
        if continuation is not None
        else ("", 0, "", 0)
    )
    stored_prev_video = extend.portable_video_path(
        prev_video_path,
        base_dir=checkpoint_path.parent,
        allowed_roots=video_roots,
        relative=relative_paths,
    )

    vh = getattr(p, "h3_video_hires", None)
    vh_windows = getattr(p, "h3_video_hires_windows", None) or ()
    desmear = getattr(p, "h3_desmear", None)
    desmear_model = getattr(p, "h3_desmear_model", None)
    export_fps = desmear.output_fps if (desmear is not None and desmear.active and desmear_model) else FPS
    fps_mult = max(1, export_fps // FPS)
    has_post_upscale = bool(getattr(p, "h3_upscale", None))
    stream_result: dict = {}
    if vh is not None and vh.is_from_latent and (
        len(vh_windows) > 1
        or getattr(p, "h3_video_hires_decoupled", False)
        or getattr(p, "h3_video_hires_desmear_only_latent", None) is not None
    ):
        upscaler_path, regen_lora = p.h3_video_hires_files
        can_stream_vh = cont_source is None and not has_post_upscale
        (frames, audio, last_video_latent, last_audio_latent,
         full_video_latent, full_audio_latent, full_window_specs,
         completed_windows, last_seed, was_interrupted) = video_hires.run_from_latent_windows(
            p, request, vh, p.sd_model,
            source_state=p.h3_video_hires_source,
            windows=list(vh_windows),
            prompts=list(getattr(p, "h3_video_hires_prompts", None) or [p.prompt] * len(vh_windows)),
            first_frames=frames,
            first_audio=audio,
            first_video_latent=last_video_latent,
            first_audio_latent=last_audio_latent,
            upscaler_path=upscaler_path,
            regen_lora=regen_lora,
            crossfade_frames=(continuation.crossfade_frames if continuation is not None else extend.DEFAULT_CROSSFADE_FRAMES),
            checkpoint_path=checkpoint_path,
            full_checkpoint_path=full_checkpoint_path,
            save_latent=bool(continuation is not None and continuation.save_latent),
            save_full_latent=bool(continuation is None or continuation.save_full_latent),
            prev_video_path=stored_prev_video,
            prev_total_frames=prev_total_frames,
            setup_attention_fn=_set_sparse_attention,
            reserve_video_fn=_reserve_video,
            reserve_low_rank_fn=_reserve_low_rank,
            desmear=(desmear if (desmear is not None and desmear.active and desmear_model) else None),
            desmear_model=(desmear_model if (desmear is not None and desmear.active and desmear_model) else None),
            stream_output_path=(target if can_stream_vh else None),
            stream_ffmpeg=ffmpeg,
            stream_infotext=mp4_infotext,
            stream_fps=export_fps,
            stream_result=stream_result,
        )
    elif continuation is not None and continuation.windows > 1:
        can_stream_cont = (
            cont_source is None
            and not continuation.is_backward
            and not continuation.is_bridge
            and not has_post_upscale
        )
        cont_stream_kw = (
            dict(
                stream_output_path=target,
                stream_ffmpeg=ffmpeg,
                stream_infotext=mp4_infotext,
                stream_fps=export_fps,
                stream_result=stream_result,
            )
            if can_stream_cont
            else {}
        )
        (frames, audio, last_video_latent, last_audio_latent,
         completed_windows, last_seed, was_interrupted) = _run_continuation_windows(
            p, request, continuation, p.sd_model, frames, audio, last_video_latent, last_audio_latent,
            checkpoint_path, prev_video_path=stored_prev_video, prev_total_frames=prev_total_frames,
            **cont_stream_kw,
        )
        full_res = getattr(p, "h3_continuation_full_result", None)
        if full_res is not None:
            full_video_latent, full_audio_latent, full_window_specs = full_res

    # Replace the 64x64 dummy placeholder in Forge's gallery preview when decoupled mode skipped Window 1 VAE decode.
    if (
        getattr(p, "h3_video_hires_decoupled", False)
        and frames is not None
        and len(frames) > 0
        and getattr(processed, "images", None)
    ):
        try:
            from PIL import Image

            processed.images[0] = Image.fromarray(frames[0])
        except Exception:
            pass

    expected_windows = (
        len(vh_windows)
        if (vh is not None and vh.is_from_latent and len(vh_windows) > 1)
        else (continuation.windows if continuation is not None else 1)
    )
    bridge_completed = bool(
        continuation is not None
        and continuation.is_bridge
        and end_source is not None
        and not (was_interrupted and completed_windows < expected_windows)
    )
    if continuation is not None and continuation.is_bridge and not bridge_completed and was_interrupted:
        processed.comments += "H3 bridge interrupted before final window; exported partial progress without End clip.\n"

    # When stopped cleanly between windows, finish exporting the already-completed windows instead of discarding them.
    export_cancelled = (lambda: False) if was_interrupted else (lambda: bool(shared.state.interrupted or shared.state.skipped))
    stitched_prev = ""
    streamed_video = bool(stream_result.get("wrote_video"))
    if continuation is not None and cont_source is not None:
        output, final_video_path, export_frames, export_audio, total_frames, stitched_prev = (
            _export_and_stitch_continuation(
                target, frames, audio, continuation, prev_video_path,
                prev_total_frames, mp4_infotext, export_cancelled, processed,
                end_video_path=end_video_path, end_total_frames=end_total_frames,
                bridge_completed=bridge_completed,
                fps=export_fps,
            )
        )
    elif streamed_video:
        export_frames = frames
        export_audio = audio
        output = str(stream_result["output_path"])
        final_video_path = output
        total_frames = int(stream_result["total_frames"]) // fps_mult
    else:
        export_frames = frames
        export_audio = audio
        output = export_video(export_frames, export_audio, target,
                              ffmpeg=ffmpeg, infotext=mp4_infotext, cancelled=export_cancelled,
                              fps=export_fps)
        final_video_path = output
        total_frames = len(export_frames) // fps_mult

    stitched_end = (
        end_video_path
        if (bridge_completed and continuation.stitch_previous and end_video_path)
        else ""
    )
    window_index = (cont_source.window_index if cont_source is not None else 0) + completed_windows
    saved_window_index = (
        window_index + (end_source.window_index or 1)
        if (stitched_end and end_source is not None)
        else window_index
    )
    saved_latent, saved_full_latent = _finalize_continuation_checkpoints(
        p=p,
        processed=processed,
        request=request,
        generation=generation,
        continuation=continuation,
        cont_source=cont_source,
        end_source=end_source,
        checkpoint_path=checkpoint_path,
        full_checkpoint_path=full_checkpoint_path,
        final_video_path=final_video_path,
        total_frames=total_frames,
        saved_window_index=saved_window_index,
        stitched_prev=stitched_prev,
        stitched_end=stitched_end,
        completed_windows=completed_windows,
        last_seed=last_seed,
        last_video_latent=last_video_latent,
        last_audio_latent=last_audio_latent,
        full_video_latent=full_video_latent,
        full_audio_latent=full_audio_latent,
        full_window_specs=full_window_specs,
        relative_paths=relative_paths,
        video_roots=video_roots,
        wrote_final_full=bool(stream_result.get("wrote_final_full")),
    )
    sidecar_path = _write_video_sidecar(
        output,
        p=p,
        request=request,
        generation=generation,
        continuation=continuation,
        cont_source=cont_source,
        vh=vh,
        export_frames=export_frames,
        export_audio=export_audio,
        total_frames=total_frames,
        info_text=info_text,
        last_seed=last_seed,
        saved_window_index=saved_window_index,
        stitched_prev=stitched_prev,
        stitched_end=stitched_end,
        bridge_completed=bridge_completed,
        export_fps=export_fps,
        relative_paths=relative_paths,
        video_roots=video_roots,
        segment_frames=(total_frames if streamed_video else None),
    )
    processed.video_path = final_video_path
    h3_files = [final_video_path, str(sidecar_path)]
    if saved_latent:
        h3_files.append(saved_latent)
    if saved_full_latent:
        h3_files.append(saved_full_latent)
    sr_saved = getattr(p, "h3_spot_repair_saved", None)
    if sr_saved and sr_saved not in h3_files:
        h3_files.append(sr_saved)
        processed.comments += f"H3 spot-repair latent saved to {sr_saved}\n"
    processed.h3_video_path = final_video_path
    processed.h3_saved_files = h3_files
    processed.comments += f"H3 video saved to {output}\n"
    chosen = getattr(p, "h3_upscale", None)
    if chosen:
        # the original stays; the upscaled copy is the result the UI shows
        upscale_module.free_vram()
        larger = export_video(export_frames, export_audio, Path(output).with_name(Path(output).stem + "-upscaled.mp4"),
                              ffmpeg=ffmpeg, infotext=mp4_infotext,
                              cancelled=export_cancelled,
                              transform=upscale_module.frame_function(chosen),
                              fps=export_fps)
        processed.video_path = larger
        processed.h3_video_path = larger
        processed.h3_saved_files = [larger, *h3_files[1:]]
        processed.comments += f"H3 upscaled video saved to {larger}\n"
    for n, control in enumerate(getattr(p, "h3_controls", [])):
        if not control.preprocessor or control.frames is None:
            continue
        # what the preprocessor made of the video, to check it against the result
        suffix = "-control.mp4" if n == 0 else f"-control{n + 1}.mp4"
        guide = export_video(control.frames, None,
                             Path(output).with_name(Path(output).stem + suffix),
                             ffmpeg=ffmpeg, cancelled=export_cancelled)
        processed.comments += f"H3 control video saved to {guide}\n"
