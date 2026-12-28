"""Panel ABI slices, Forge Settings readers, model/module selectors, and ControlNet helpers."""

from fractions import Fraction
from pathlib import Path

from . import detail, extend, temporal_desmear, video_hires, video_save
from . import upscale as upscale_module
from .contracts import GENERATED_SOUNDTRACK, H3_IMAGE, H3Error
from .models import inspect_model
from .native.veda import bridge as veda_bridge

_is_img2img = video_save.is_img2img
_safe_subfolder = video_save.safe_subfolder


# StableDiffusionProcessing.distilled_cfg_scale when a request does not set it
API_DEFAULT_DISTILLED_CFG = 3.5
# Append-only positional ABI for `ui.Panel.inputs` (indices 0..67).
# Never reorder or insert into earlier slices — older API callers and scripts may pass shorter lists.
# New controls are appended at the end (e.g. `PANEL_CONT_SAVE_FULL = 57`, `PANEL_HIRES_OVERRIDE_LORAS = 58`,
# `PANEL_DESMEAR = slice(59, 62)`, `PANEL_STRENGTHS = slice(62, 64)`, `PANEL_CONT_EXTRAS = slice(64, 67)`,
# `PANEL_ASYNC_PREFETCH = 67`).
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
# then Last frame strength and Ref strength sliders (ui.py), default (1.0, 1.0)
PANEL_STRENGTHS = slice(62, 64)
# then Continuation extras (auto_trim_frozen_tail, match_luma, pin_end_overlap) (ui_continuation.py), default all False
PANEL_CONT_EXTRAS = slice(64, 67)
# then Async block prefetch (exp) checkbox (ui_accel.py, native/block_prefetch.py), default True in UI (False if omitted by legacy API)
PANEL_ASYNC_PREFETCH = 67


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
    from .run_state import get_run_state
    state = get_run_state(p)
    plan = state.detail.plan if state is not None else None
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

    from .run_state import ensure_run_state
    plan = detail.plan(p, variant, tuple(getattr(shared, "latent_upscale_modes", None) or ()),
                       bool(getattr(shared.opts, "use_old_hires_fix_width_height", False)))
    if plan is None:
        return None
    lora = detail.find_lora(lora_folders())
    if lora is None:
        raise detail.missing_lora()
    ensure_run_state(p).detail.files = (lora, detail.upscaler_path())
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


def panel_async_prefetch(values) -> bool:
    """The panel's Async block prefetch (experimental) box; off for an API call that does not send it."""
    return len(values) > PANEL_ASYNC_PREFETCH and bool(values[PANEL_ASYNC_PREFETCH])


def panel_strengths(values) -> dict:
    """Parse PANEL_STRENGTHS (last_frame_strength, ref_strength) with safe default 1.0."""
    last_raw, ref_raw = _pad_slice(values, PANEL_STRENGTHS)

    def _clamp(v) -> float:
        if v is None or v == "":
            return 1.0
        try:
            return max(0.0, min(1.0, float(v)))
        except (TypeError, ValueError):
            return 1.0

    return {"last_frame_strength": _clamp(last_raw), "ref_strength": _clamp(ref_raw)}


def panel_continuation(values) -> extend.ContinuationSettings:
    """The panel's Continuation controls; derives direction from Start/End modes when PANEL_ANCHORS is present."""
    save_full = True if len(values) <= PANEL_CONT_SAVE_FULL else (values[PANEL_CONT_SAVE_FULL] is not False)
    auto_trim, match_luma, pin_end = _pad_slice(values, PANEL_CONT_EXTRAS)
    auto_trim_b = bool(auto_trim)
    match_luma_b = bool(match_luma)
    pin_end_b = bool(pin_end)
    if len(values) > PANEL_CONTINUATION.stop:
        (save_latent, cont_from, windows, overlap, crossfade, stitch_previous,
         window_prompts, _direction, cont_to) = _pad_slice(values, PANEL_CONTINUATION)
        start_mode, _first_raw, end_mode, _s_scale, _e_scale = _pad_slice(values, PANEL_ANCHORS)
        return extend.resolve_anchor_settings(
            start_mode, end_mode, save_latent, cont_from, cont_to,
            windows, overlap, crossfade, stitch_previous, window_prompts,
            save_full_latent=save_full,
            auto_trim_frozen_tail=auto_trim_b,
            match_luma=match_luma_b,
            pin_end_overlap=pin_end_b,
        )
    raw = _pad_slice(values, PANEL_CONTINUATION)
    return extend.parse_settings([*raw, save_full, auto_trim_b, match_luma_b, pin_end_b])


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

