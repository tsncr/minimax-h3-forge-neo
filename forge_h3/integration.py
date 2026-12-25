"""H3 inside Forge's own txt2img flow, through script callbacks.

Forge loads the model (native/patches.py registers it), samples and decodes as usual. The callbacks here turn the
Frames control into H3's length, give the sampler the packed video+audio noise, and write the MP4 with sound.
"""

import functools
import json
import ntpath
import os
import secrets
import shutil
import types
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

from . import (
    blank_reference,
    detail,
    extend,
    frame_line,
    infotext,
    keyframes,
    references,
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
    SAMPLE_RATE,
    STILL_VARIANTS,
    VARIANT_LABELS,
    GenerationRequest,
    H3Error,
    max_references,
    set_pending_error,
)
from .media import export_video, find_ffmpeg, stitch_videos
from .models import image_grid, inspect_model, resolve_components

# StableDiffusionProcessing.distilled_cfg_scale when a request does not set it
API_DEFAULT_DISTILLED_CFG = 3.5
# where the panel's Blank reference box and its from / to sliders sit in the script's arguments (ui.Panel.inputs),
# after Output, audio, Audio shift and the 22 media inputs panel_media takes
PANEL_BLANK = slice(25, 28)
# then its Last frame and the frame instruction box
PANEL_FRAMES = slice(28, 30)
# then the Better sound box (native/better_sound.py)
PANEL_BETTER_SOUND = 30
# then the Continuation (experimental) controls (extend.py)
PANEL_CONTINUATION = slice(31, 40)
# then the unified Start/End anchor selectors and txt2img Start frame (start_mode, start_frame, end_mode)
PANEL_ANCHORS = slice(40, 43)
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
    """The panel's Last frame, frame instruction box, and (when present) txt2img Start frame, honoring Start/End modes."""
    last_frame, instruction = (list(values[PANEL_FRAMES]) + [None] * 2)[:2]
    if len(values) > PANEL_CONTINUATION.stop:
        start_mode, first_raw, end_mode = (list(values[PANEL_ANCHORS]) + [None] * 3)[:3]
        first_frame = first_raw if extend.parse_anchor_mode(start_mode) == extend.ANCHOR_FRAME else None
        if extend.parse_anchor_mode(end_mode) != extend.ANCHOR_FRAME:
            last_frame = None
        return {"first_frame": first_frame, "last_frame": last_frame, "frame_instruction": bool(instruction)}
    return {"last_frame": last_frame, "frame_instruction": bool(instruction)}


def panel_better_sound(values) -> bool:
    """The panel's Better sound box, from all the script's arguments; off for an API call that does not send it."""
    return len(values) > PANEL_BETTER_SOUND and bool(values[PANEL_BETTER_SOUND])


def panel_continuation(values) -> extend.ContinuationSettings:
    """The panel's Continuation controls; derives direction from Start/End modes when PANEL_ANCHORS is present."""
    if len(values) > PANEL_CONTINUATION.stop:
        (save_latent, cont_from, windows, overlap, crossfade, stitch_previous,
         window_prompts, _direction, cont_to) = (list(values[PANEL_CONTINUATION]) + [None] * 9)[:9]
        start_mode, _first_raw, end_mode = (list(values[PANEL_ANCHORS]) + [None] * 3)[:3]
        return extend.resolve_anchor_settings(
            start_mode, end_mode, save_latent, cont_from, cont_to,
            windows, overlap, crossfade, stitch_previous, window_prompts,
        )
    return extend.parse_settings(values[PANEL_CONTINUATION])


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
                               cancelled=lambda: shared.state.interrupted)
    finally:
        finish_preprocessor()


def before_process(p, output, include_audio, audio_shift=AUDIO_SHIFT, ref_audios=(), ref_videos=(), keep_soundtrack=True,
                   guide=None, ref_media=(), control=None, control2=None, soundtrack=GENERATED_SOUNDTRACK, upscale=None,
                   last_frame=None, frame_instruction=False, better_sound=False, continuation=None, first_frame=None):
    """Before Forge loads the model: check the request and turn Frames into a single H3 generation."""
    p.h3_request = None
    p.h3_better_sound = bool(better_sound)
    set_pending_error(None)
    try:
        _before_process(p, output, include_audio, audio_shift, ref_audios, ref_videos, keep_soundtrack, guide, ref_media,
                        control, control2, soundtrack, upscale, last_frame, frame_instruction,
                        continuation=continuation, first_frame=first_frame)
    except H3Error as error:
        set_pending_error(error)
        raise


def script_before_process(p, output, include_audio, audio_shift=AUDIO_SHIFT, *media):
    """before_process as Forge's script runner calls it: a rejected request prints one line instead of the traceback
    Forge logs for any exception; the error stays pending and stops the generation when the model is first called."""
    values = (output, include_audio, audio_shift, *media)
    try:
        before_process(p, output, include_audio, audio_shift, **panel_media(media), **panel_frames(values),
                       better_sound=panel_better_sound(values), continuation=panel_continuation(values))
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


def _before_process(p, output, include_audio, audio_shift, ref_audios=(), ref_videos=(), keep_soundtrack=True, guide=None,
                    ref_media=(), control=None, control2=None, soundtrack=GENERATED_SOUNDTRACK, upscale=None,
                    last_frame=None, frame_instruction=False, continuation=None, first_frame=None):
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
            first = keyframes.first_frame(p, p.width, p.height, chosen_first)
        last = keyframes.last_frame(p, p.width, p.height, None if still else chosen)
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
    inline_split = False
    first_prompt = None
    if request.output == "Video":
        base_cont = continuation if continuation is not None else extend.ContinuationSettings()
        resolved_cont, first_prompt, inline_split = extend.resolve_inline_prompts(base_cont, getattr(p, "prompt", ""))
        if inline_split:
            raw_blocks = extend.split_inline_prompts(getattr(p, "prompt", ""))
            if base_cont.windows <= 1 and len(raw_blocks) > extend.MAX_WINDOWS:
                print(f"[MiniMax H3] Continuation: found {len(raw_blocks)} inline windows; clamping to {extend.MAX_WINDOWS}.")
            continuation = resolved_cont
    if continuation is not None and continuation.active:
        has_soundtrack = bool(request.output == "Video" and request.include_audio
                              and soundtrack not in (None, "", GENERATED_SOUNDTRACK))
        extend.validate_request(continuation, request, is_img2img=is_img2img,
                                has_guide=p.h3_guide is not None, has_soundtrack=has_soundtrack)
        if inline_split:
            p.prompt = first_prompt
            if getattr(p, "all_prompts", None):
                p.all_prompts = [
                    (extend.split_inline_prompts(entry) or [entry])[0] if entry else entry
                    for entry in p.all_prompts
                ]
        p.h3_continuation = continuation
        if continuation.is_bridge:
            start_source = extend.load_checkpoint(continuation.continue_from)
            end_source = extend.load_checkpoint(continuation.continue_to)
            if (start_source.width, start_source.height) != (request.width, request.height):
                raise H3Error(
                    f"Start continuation latent size is {start_source.width}x{start_source.height}, but this generation is "
                    f"{request.width}x{request.height}. Match Width and Height to bridge cleanly."
                )
            if (end_source.width, end_source.height) != (request.width, request.height):
                raise H3Error(
                    f"End continuation latent size is {end_source.width}x{end_source.height}, but this generation is "
                    f"{request.width}x{request.height}. Match Width and Height to bridge cleanly."
                )
            if continuation.stitch_previous:
                start_audio = start_source.audio_latent is not None
                end_audio = end_source.audio_latent is not None
                if start_audio != end_audio:
                    raise H3Error(
                        "Cannot stitch Bridge clips with mismatched audio (one latent has audio and the other is silent). "
                        "Uncheck 'Stitch with previous MP4' to export the standalone bridge clip."
                    )
                if start_audio != bool(request.include_audio):
                    expected = "on" if start_audio else "off"
                    raise H3Error(
                        f"Cannot stitch Bridge clips: checkpoints are {'with audio' if start_audio else 'silent'}, "
                        f"so turn 'Include generated audio' {expected} (or uncheck 'Stitch with previous MP4')."
                    )
            start_tail = extend.slice_tail(
                start_source.video_latent, start_source.audio_latent, continuation.overlap_frames
            )
            end_head = extend.slice_head(
                end_source.video_latent, end_source.audio_latent, continuation.overlap_frames, request.frames
            )
            p.h3_continuation_source = start_source
            p.h3_continuation_end_source = end_source
            if continuation.windows == 1:
                p.h3_continuation_tail = [start_tail, end_head]
                p.h3_continuation_end_head = None
            else:
                p.h3_continuation_tail = [start_tail]
                p.h3_continuation_end_head = end_head
        elif continuation.continue_from:
            source = extend.load_checkpoint(continuation.continue_from)
            if (source.width, source.height) != (request.width, request.height):
                raise H3Error(
                    f"Continuation latent size is {source.width}x{source.height}, but this generation is "
                    f"{request.width}x{request.height}. Match Width and Height to continue cleanly."
                )
            p.h3_continuation_source = source
            if continuation.is_backward:
                p.h3_continuation_tail = extend.slice_head(
                    source.video_latent, source.audio_latent, continuation.overlap_frames, request.frames
                )
            else:
                p.h3_continuation_tail = extend.slice_tail(
                    source.video_latent, source.audio_latent, continuation.overlap_frames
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
    from .native import lora_keys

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
    if hasattr(engine, "set_capture_latents"):
        engine.set_capture_latents(bool(continuation is not None and continuation.save_latent))
    if hasattr(engine, "set_guide_latents"):
        engine.set_guide_latents(cont_tail)
    if continuation is not None and (cont_tail is not None or continuation.windows > 1):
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
    p.extra_generation_params.update({"H3 Frames": request.frames, "H3 FPS": FPS,
                                      "H3 Audio": request.include_audio, "H3 Output": request.output})
    if request.audio_shift != AUDIO_SHIFT and request.variant not in STILL_VARIANTS:
        p.extra_generation_params["H3 Audio shift"] = request.audio_shift
    if getattr(p, "h3_upscale", None):
        p.extra_generation_params.update({"H3 Upscaler": p.h3_upscale["upscaler"], "H3 Upscale by": p.h3_upscale["scale"]})
    plan = getattr(p, "h3_detail", None)
    if plan is not None:
        # Forge records the Hires. fix fields themselves (Hires upscale, steps, Denoising strength...)
        p.extra_generation_params[detail.INFOTEXT] = plan.label()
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


def before_sampling(p, noise):
    import torch

    from .native import patches
    request = getattr(p, "h3_request", None)
    if request is None:
        return
    from modules import rng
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
    shape = engine.prepare(request.frames, width, height, int(p.seeds[0]))
    if detail_pass:
        _start_detail_pass(p, plan, draft)
    elif plan is not None:
        _keep_draft(p)
    if continuation is not None and continuation.windows > 1:
        _capture_continuation_sample(p)
    _set_sparse_attention(p)
    _add_control(p)
    if request.output == "Still image":
        _reserve_still(p)
    else:
        _reserve_references(p)
        _reserve_low_rank(p)
    _use_pdmd(p, request)
    _use_pi_h3(p, request)
    _use_better_sound(p, request)
    _note_pdd(p)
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
    unet = engine.forge_objects.unet.clone()
    unet.add_extra_model_patcher_during_sampling(engine.control_model[1])
    shapes = engine.generation.shapes
    tokens = shapes.video_size // 24 // 4 + shapes.audio[-1] * 2
    # the hidden state the streams start from, then each control stream and one block output of it, in the DiT's
    # 16-bit compute dtype
    states = 1 + 2 * len(controls)
    unet.add_extra_preserved_memory_during_sampling(states * tokens * unet.model.diffusion_model.hidden_size * 2)
    engine.forge_objects.unet = unet


def _reserve_references(p):
    """Forge sizes the sampling memory from the packed latent alone, but Ref2VA's reference pictures, videos and their
    audio join the DiT sequence too: a 15 s reference video at 768x1344 doubles it (session 11 ran out of memory in the
    MLP). Their latents are reserved with Forge's own estimate, on this generation's copy of the UNet patcher."""
    engine = p.sd_model
    refs = getattr(engine.generation, "refs", None) or []
    elements = sum(ref[key].numel() for ref in refs for key in ("latent", "audio_latent") if ref.get(key) is not None)
    if not elements:
        return
    from modules import shared
    unet = engine.forge_objects.unet.clone()
    batch = 2 if getattr(shared, "batch_cond_uncond", True) else 1
    unet.add_extra_preserved_memory_during_sampling(int(unet.model.memory_required([batch, 1, elements])))
    engine.forge_objects.unet = unet


def _reserve_low_rank(p):
    """LoRAs on H3's quantized layers run on the fly as a low-rank term beside the quantized matmul (native/lora.py),
    whose update Forge does not count: a turbo LoRA's on mlp.fc1 ran a 48 GB card out of memory at 1344x768, 124 frames.
    The update goes in pieces of a fixed size, which is reserved here with Forge's own estimate."""
    from .native import lora
    engine = p.sd_model
    reserved = lora.reserve_bytes(engine.forge_objects.unet)
    if not reserved:
        return
    unet = engine.forge_objects.unet.clone()
    unet.add_extra_preserved_memory_during_sampling(reserved)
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


def _set_sparse_attention(p):
    """With Sparse Attention Integrated on, H3 runs its own version of it: the conditioning and generated-audio rows
    stay exact, and FastH3 uses the VSA tiling it was trained with (native/sparse.py)."""
    from .native import sparse
    settings = sparse.script_settings(p)
    if settings is None:
        return
    vsa = getattr(p, "h3_fast", False)
    predictor = p.sd_model.forge_objects.unet.model.predictor
    p.sd_model.generation.sparse = sparse.from_settings(settings, predictor.percent_to_sigma, vsa=vsa)
    mode = "VSA, as FastH3 was trained" if vsa else "text, picture and audio rows exact"
    print(f"[MiniMax H3] Sparse Attention Integrated: H3 sparse attention ({mode})")


def _capture_continuation_sample(p):
    """Capture Forge's exact sampler.sample or sampler.sample_img2img call on Window 1 so later windows reuse it."""
    sampler = getattr(p, "sampler", None)
    if sampler is None:
        return
    originals = {}
    for name in ("sample", "sample_img2img"):
        if hasattr(sampler, name):
            originals[name] = getattr(sampler, name)
    if not originals:
        return

    def _restore_all():
        for name, orig in originals.items():
            setattr(sampler, name, orig)

    def _make_wrapper(name, orig):
        def wrapped(*args, **kwargs):
            _restore_all()
            p.h3_continuation_sample_call = {
                "kind": name, "fn": orig, "args": args, "kwargs": kwargs,
                "sampler": sampler, "restore": None, "restore_map": None,
            }
            return orig(*args, **kwargs)
        return wrapped

    p.h3_continuation_sample_call = {
        "kind": None, "fn": None, "args": (), "kwargs": {},
        "sampler": sampler, "restore": originals.get("sample"), "restore_map": originals,
    }
    for name, orig in originals.items():
        setattr(sampler, name, _make_wrapper(name, orig))


def _restore_continuation_sampler(p):
    """Ensure sampler methods are restored even if sampling raised before entering either wrapper."""
    call = getattr(p, "h3_continuation_sample_call", None)
    if not call or call.get("sampler") is None:
        return
    sampler = call["sampler"]
    restore_map = call.get("restore_map")
    if restore_map:
        for name, orig in restore_map.items():
            setattr(sampler, name, orig)
    elif call.get("restore") is not None:
        sampler.sample = call["restore"]


def _frames_to_uint8(frames):
    import torch
    return frames.clamp(0, 1).mul(255).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous().numpy()


def _waveform_to_numpy(waveform):
    if waveform is None:
        return None
    import numpy as np
    return waveform.detach().float().cpu().numpy().astype(np.float32, copy=False)


def _encode_window_conditioning(p, engine, prompt: str, *, negative: bool = False):
    """Encode a continuation window prompt with Forge's SdConditioning negative flag preserved."""
    try:
        from modules import prompt_parser
    except ImportError:
        return engine.get_learned_conditioning([prompt])
    if hasattr(prompt_parser, "SdConditioning"):
        prompts = prompt_parser.SdConditioning([prompt], is_negative_prompt=negative)
    else:
        prompts = [prompt]
    if negative:
        return prompt_parser.get_learned_conditioning(engine, prompts, p.steps)
    return prompt_parser.get_multicond_learned_conditioning(engine, prompts, p.steps)


def _run_continuation_windows(p, request, continuation, engine, first_frames, first_audio,
                              first_video_latent, first_audio_latent, checkpoint_path,
                              prev_video_path: str = "", prev_total_frames: int = 0):
    """Chain Windows 2..N in-memory using clean-latent tails, saving a checkpoint after every window."""
    import copy

    from modules import rng, shared

    from .native import patches

    call = getattr(p, "h3_continuation_sample_call", None)
    if not call or call.get("fn") is None:
        raise H3Error("Continuation could not capture Forge's sampler call on Window 1.")
    prompts = extend.parse_window_prompts(p.prompt, continuation.window_prompts, continuation.windows)
    base_seed = int(engine.generation.seed)
    acc_frames = first_frames
    acc_audio = first_audio
    last_video_latent = first_video_latent
    last_audio_latent = first_audio_latent
    completed = 1
    was_interrupted = False
    deferred_last = getattr(p, "h3_continuation_deferred_last", None)
    deferred_first = getattr(p, "h3_continuation_deferred_first", None)

    orig_args = list(call["args"])
    orig_kwargs = dict(call["kwargs"])
    sample_fn = call["fn"]
    is_img2img = call.get("kind") == "sample_img2img"
    orig_prompt = p.prompt
    orig_seeds = list(p.seeds)
    orig_rng = p.rng
    if is_img2img:
        orig_x = orig_args[2] if len(orig_args) > 2 else orig_kwargs.get("noise")
        if orig_x is None:
            orig_x = orig_args[1] if len(orig_args) > 1 else orig_kwargs.get("x")
        orig_c = orig_args[3] if len(orig_args) > 3 else orig_kwargs.get("conditioning")
        orig_uc = orig_args[4] if len(orig_args) > 4 else orig_kwargs.get("unconditional_conditioning")
    else:
        orig_x = orig_args[1] if len(orig_args) > 1 else orig_kwargs.get("x")
        orig_c = orig_args[2] if len(orig_args) > 2 else orig_kwargs.get("conditioning")
        orig_uc = orig_args[3] if len(orig_args) > 3 else orig_kwargs.get("unconditional_conditioning")
    if orig_x is None:
        raise H3Error("Continuation could not capture the initial latent tensor from Forge's sampler.")
    prev_prompt = prompts[0]
    prev_has_first = engine.first_frame is not None
    prev_has_last = engine.last_frame is not None
    cur_c = orig_c
    cur_uc = orig_uc
    cont_source = getattr(p, "h3_continuation_source", None)
    is_backward = bool(continuation.is_backward and cont_source is not None)
    deferred_end_head = getattr(p, "h3_continuation_end_head", None)
    base_window_index = cont_source.window_index if cont_source is not None else 0
    orig_guide = getattr(engine, "guide", None)

    # Save Window 1 immediately so progress survives any interruption or OOM in later windows.
    if last_video_latent is not None:
        extend.save_checkpoint(
            checkpoint_path, last_video_latent, last_audio_latent,
            frames=request.frames, width=request.width, height=request.height,
            seed=base_seed, previous_video=prev_video_path, window_index=base_window_index + 1,
            total_frames=prev_total_frames + max(0, len(acc_frames) - (continuation.overlap_frames if cont_source else 0)),
        )

    try:
        for idx in range(1, continuation.windows):
            if shared.state.interrupted or shared.state.skipped:
                was_interrupted = True
                print(f"[MiniMax H3] Continuation stopped after {completed}/{continuation.windows} windows.")
                break
            is_last = idx == continuation.windows - 1
            win_seed = base_seed + idx
            win_prompt = prompts[idx]
            if is_backward:
                guide_latents = extend.slice_head(
                    last_video_latent, last_audio_latent, continuation.overlap_frames, request.frames
                )
                engine.first_frame = deferred_first if is_last else None
                engine.last_frame = None
            else:
                tail_guide = extend.slice_tail(last_video_latent, last_audio_latent, continuation.overlap_frames)
                if continuation.is_bridge and is_last and deferred_end_head is not None:
                    guide_latents = [tail_guide, deferred_end_head]
                else:
                    guide_latents = tail_guide
                engine.first_frame = None
                engine.last_frame = deferred_last if is_last else None
            # Clear any Window 1 Guide so it does not re-pin over subsequent continuation overlaps.
            if hasattr(engine, "set_guide"):
                engine.set_guide(None)
            else:
                engine.guide = None
            engine.set_guide_latents(guide_latents)
            engine.set_capture_latents(True)
            has_first = engine.first_frame is not None
            has_last = engine.last_frame is not None
            images_changed = has_first != prev_has_first or has_last != prev_has_last
            if win_prompt != prev_prompt or images_changed:
                cur_c = _encode_window_conditioning(p, engine, win_prompt, negative=False)
                if getattr(p, "cfg_scale", 1.0) != 1.0 and images_changed:
                    cur_uc = _encode_window_conditioning(p, engine, getattr(p, "negative_prompt", ""), negative=True)
                prev_prompt = win_prompt
                prev_has_first = has_first
                prev_has_last = has_last
            shape = engine.prepare(request.frames, request.width, request.height, win_seed)
            # prepare() creates a fresh Generation object, so re-apply sparse attention per window.
            _set_sparse_attention(p)
            win_rng = rng.ImageRNG(shape, [win_seed], subseeds=getattr(p, "subseeds", None),
                                   subseed_strength=getattr(p, "subseed_strength", 0.0),
                                   seed_resize_from_h=getattr(p, "seed_resize_from_h", -1),
                                   seed_resize_from_w=getattr(p, "seed_resize_from_w", -1))
            win_noise = win_rng.next().to(device=orig_x.device, dtype=orig_x.dtype)
            p_win = copy.copy(p)
            p_win.prompt = win_prompt
            p_win.seeds = [win_seed]
            p_win.rng = win_rng
            p_win.modified_noise = win_noise

            call_args = list(orig_args)
            call_kwargs = dict(orig_kwargs)
            if is_img2img:
                import torch
                win_init = torch.zeros_like(win_noise)
                p_win.init_latent = win_init
                # Forge Neo sample_img2img(p, x, noise, conditioning, unconditional_conditioning, ...)
                replacements = [
                    ("p", p_win),
                    ("x", win_init),
                    ("noise", win_noise),
                    ("conditioning", cur_c),
                    ("unconditional_conditioning", cur_uc),
                ]
            else:
                # Forge Neo sample(p, x, conditioning, unconditional_conditioning, ...)
                replacements = [
                    ("p", p_win),
                    ("x", win_noise),
                    ("conditioning", cur_c),
                    ("unconditional_conditioning", cur_uc),
                ]
            for pos, (kw, val) in enumerate(replacements):
                if pos < len(call_args):
                    call_args[pos] = val
                else:
                    call_kwargs[kw] = val

            direction_tag = " bridge" if continuation.is_bridge else (" backward" if is_backward else "")
            print(f"[MiniMax H3] Continuation{direction_tag} window {idx + 1}/{continuation.windows}: "
                  f"seed {win_seed}, overlap {continuation.overlap_frames}f")
            patches.begin_sampling()
            try:
                samples = sample_fn(*call_args, **call_kwargs)
            finally:
                patches.end_sampling()
            if shared.state.interrupted or shared.state.skipped:
                was_interrupted = True
                print(f"[MiniMax H3] Continuation stopped after {completed}/{continuation.windows} windows.")
                break
            engine.decode_first_stage(samples)
            gen = engine.generation
            win_frames = _frames_to_uint8(gen.frames)
            win_audio = _waveform_to_numpy(gen.waveform) if request.include_audio else None
            if is_backward:
                acc_frames, acc_audio = extend.prepend_window(
                    acc_frames, acc_audio, win_frames, win_audio,
                    overlap_frames=continuation.overlap_frames,
                    crossfade_frames=continuation.crossfade_frames,
                )
            else:
                acc_frames, acc_audio = extend.append_window(
                    acc_frames, acc_audio, win_frames, win_audio,
                    overlap_frames=continuation.overlap_frames,
                    crossfade_frames=continuation.crossfade_frames,
                )
            last_video_latent = gen.video_latent
            last_audio_latent = gen.audio_latent
            completed += 1
            if last_video_latent is not None:
                trailing_ov = (
                    continuation.overlap_frames
                    if (continuation.is_bridge and is_last and deferred_end_head is not None)
                    else 0
                )
                running_total = prev_total_frames + max(
                    0, len(acc_frames) - (continuation.overlap_frames if cont_source else 0) - trailing_ov
                )
                extend.save_checkpoint(
                    checkpoint_path, last_video_latent, last_audio_latent,
                    frames=request.frames, width=request.width, height=request.height,
                    seed=win_seed, previous_video=prev_video_path, window_index=base_window_index + completed,
                    total_frames=running_total,
                )
    finally:
        p.prompt = orig_prompt
        p.seeds = orig_seeds
        p.rng = orig_rng
        p.h3_continuation_deferred_last = None
        p.h3_continuation_deferred_first = None
        p.h3_continuation_end_head = None
        if orig_guide is not None:
            if hasattr(engine, "set_guide"):
                engine.set_guide(orig_guide)
            else:
                engine.guide = orig_guide

    return (acc_frames, acc_audio, last_video_latent, last_audio_latent,
            completed, base_seed + completed - 1, was_interrupted)


def after_sampling(p):
    from .native import patches
    if getattr(p, "h3_request", None) is not None:
        patches.end_sampling()


def _is_img2img(p) -> bool:
    cached = getattr(p, "h3_is_img2img", None)
    if cached is not None:
        return bool(cached)
    try:
        from modules import processing
        cls = getattr(processing, "StableDiffusionProcessingImg2Img", None)
        if isinstance(cls, type):
            return isinstance(p, cls)
    except Exception:
        pass
    return bool(getattr(p, "init_images", None))


def video_output_dirs(opts) -> tuple[Path, Path, Path]:
    """Return (txt2img_dir, img2img_dir, manual_save_dir) derived from opts.outdir_videos."""
    raw = str(getattr(opts, "outdir_videos", "") or "").strip() or "outputs/videos"
    manual_dir = Path(raw)
    base = manual_dir.parent if manual_dir.name.lower() == "videos" else manual_dir
    return base / "txt2img-videos", base / "img2img-videos", manual_dir


def allowed_video_roots(opts, *extra) -> list[Path]:
    """Return all configured H3 video output directories for safe cross-tab lookup and manual saving."""
    candidates: list[Path] = list(video_output_dirs(opts))
    outdir_samples = getattr(opts, "outdir_samples", "")
    if outdir_samples:
        candidates.append(Path(outdir_samples))
    for item in extra:
        if item:
            candidates.append(Path(item))
    seen: set[Path] = set()
    unique: list[Path] = []
    for root in candidates:
        try:
            resolved = root.resolve()
        except (OSError, ValueError):
            continue
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def _video_sidecar_suffix(path: Path) -> str:
    if path.name.lower().endswith(extend.SUFFIX.lower()):
        return extend.SUFFIX
    return path.suffix.lower()


def _clip_base_stem(path: Path) -> str:
    name = path.name
    if name.lower().endswith(extend.SUFFIX.lower()):
        stem = name[: -len(extend.SUFFIX)]
    else:
        stem = path.stem
    while True:
        lower = stem.lower()
        if lower.endswith("-upscaled"):
            stem = stem[: -len("-upscaled")]
        elif lower.endswith("-stitched"):
            stem = stem[: -len("-stitched")]
        else:
            return stem


def _safe_subfolder(root: Path, raw_subfolder: str) -> Path | None:
    """Resolve a relative subfolder under root, rejecting UNC, drive, absolute, null-byte, or '..' paths first."""
    subfolder = str(raw_subfolder or "").lstrip(" ").rstrip("\\ /")
    if not subfolder or "\x00" in subfolder:
        return None
    normalized = subfolder.replace("/", "\\")
    if normalized.startswith("\\") or ntpath.splitdrive(normalized)[0] or Path(subfolder).is_absolute():
        return None
    if any(part == ".." for part in normalized.split("\\")):
        return None
    try:
        candidate = (root / subfolder).resolve()
        root_resolved = root.resolve()
    except (OSError, ValueError):
        return None
    if not candidate.is_relative_to(root_resolved):
        return None
    return candidate


def _validate_h3_save_path(raw: str, allowed_roots: list[Path], *, allowed_suffixes: tuple[str, ...]) -> Path | None:
    text = str(raw or "").strip()
    if not text or "\x00" in text or text.replace("/", "\\").startswith("\\\\"):
        return None
    try:
        resolved = Path(text).resolve(strict=True)
    except (OSError, ValueError):
        return None
    if not resolved.is_file():
        return None
    if _video_sidecar_suffix(resolved).lower() not in allowed_suffixes:
        return None
    if not any(resolved.is_relative_to(root) for root in allowed_roots):
        return None
    return resolved


def save_h3_video_files(data: dict, *, do_make_zip: bool = False):
    """Copy an H3 MP4 and its .json/.h3cont.safetensors sidecars into the manual save folder (outdir_videos).

    Matches Forge Neo's manual Save for images (ui_common.save_files), which always writes to outdir_save
    rather than outdir_samples.
    """
    import gradio as gr
    from modules import images, shared
    from modules.ui_common import plaintext_to_html

    opts = shared.opts
    allowed_roots = allowed_video_roots(opts)
    primary = _validate_h3_save_path(data.get("h3_video_path", ""), allowed_roots, allowed_suffixes=(".mp4",))
    if primary is None:
        return gr.update(value=[], visible=False), plaintext_to_html("H3 video not found to save.")

    primary_base = _clip_base_stem(primary)
    sources: list[Path] = [primary]
    seen_sources: set[Path] = {primary}
    seen_suffixes: set[str] = {".mp4"}
    raw_files = data.get("h3_saved_files")
    if isinstance(raw_files, (list, tuple)):
        for item in raw_files:
            resolved = _validate_h3_save_path(
                item, allowed_roots, allowed_suffixes=(".json", extend.SUFFIX.lower())
            )
            if resolved is None or resolved in seen_sources:
                continue
            if resolved.parent != primary.parent or _clip_base_stem(resolved) != primary_base:
                continue
            sfx = _video_sidecar_suffix(resolved).lower()
            if sfx in seen_suffixes:
                continue
            seen_sources.add(resolved)
            seen_suffixes.add(sfx)
            sources.append(resolved)

    _, _, dest_root = video_output_dirs(opts)
    dest_dir = dest_root
    if getattr(opts, "use_save_to_dirs_for_ui", False):
        try:
            p_stub = types.SimpleNamespace(**data)
            prompt = data.get("prompt", "")
            seed = data.get("seed", 0)
            namegen = images.FilenameGenerator(p_stub, seed, prompt, image=None)
            raw_sub = namegen.apply(getattr(opts, "directories_filename_pattern", "") or "[prompt_words]")
            safe_dir = _safe_subfolder(dest_root, raw_sub)
            if safe_dir is not None:
                dest_dir = safe_dir
        except Exception:
            dest_dir = dest_root
    dest_dir.mkdir(parents=True, exist_ok=True)

    base_stem = primary.stem
    collision_suffixes = (".mp4", ".json", extend.SUFFIX)
    dest_stem = None
    for n in range(501):
        candidate_stem = base_stem if n == 0 else f"{base_stem}-{n}"
        zip_clash = do_make_zip and (dest_dir / f"{candidate_stem}.zip").exists()
        if not zip_clash and not any((dest_dir / f"{candidate_stem}{sfx}").exists() for sfx in collision_suffixes):
            dest_stem = candidate_stem
            break
    if dest_stem is None:
        return gr.update(value=[], visible=False), plaintext_to_html(f"No free file name in {dest_dir}.")

    dest_mp4 = (dest_dir / f"{dest_stem}.mp4").resolve()
    fullfns: list[str] = []
    filenames: list[str] = []
    created: list[Path] = []
    tmp_zip: Path | None = None
    dest_root_resolved = dest_root.resolve()
    try:
        for src in sources:
            sfx = _video_sidecar_suffix(src)
            if sfx.lower() == extend.SUFFIX.lower():
                dest = (dest_dir / f"{dest_stem}{extend.SUFFIX}").resolve()
                try:
                    state = extend.load_checkpoint(src)
                    extend.save_checkpoint(
                        dest, state.video_latent, state.audio_latent,
                        frames=state.frames, width=state.width, height=state.height,
                        seed=state.seed, previous_video=str(dest_mp4),
                        window_index=state.window_index, total_frames=state.total_frames,
                    )
                except (H3Error, ValueError) as exc:
                    print(f"[MiniMax H3] copying continuation checkpoint unchanged ({exc})")
                    shutil.copy2(src, dest)
            else:
                dest = (dest_dir / f"{dest_stem}{sfx}").resolve()
                shutil.copy2(src, dest)
            created.append(dest)
            fullfns.append(str(dest))
            try:
                filenames.append(os.path.relpath(dest, dest_root_resolved))
            except ValueError:
                filenames.append(dest.name)

        if do_make_zip:
            zip_path = (dest_dir / f"{dest_stem}.zip").resolve()
            tmp_zip = zip_path.with_name(f".{zip_path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
            with ZipFile(tmp_zip, "w") as zip_file:
                for fullfn, arcname in zip(fullfns, filenames):
                    zip_file.write(fullfn, arcname=arcname)
            os.replace(tmp_zip, zip_path)
            tmp_zip = None
            created.append(zip_path)
            fullfns.insert(0, str(zip_path))
    except Exception as exc:
        if tmp_zip is not None and tmp_zip.exists():
            try:
                tmp_zip.unlink()
            except OSError:
                pass
        for path in created:
            try:
                path.unlink()
            except OSError:
                pass
        return gr.update(value=[], visible=False), plaintext_to_html(f"Failed to save H3 video: {exc}")

    return gr.update(value=fullfns, visible=True), plaintext_to_html(f"Saved: {', '.join(filenames)}")


def wrap_processed_js(original):
    """Wrap Processed.js to include h3_video_path and h3_saved_files when set by _write_video."""
    if getattr(original, "_h3_wrapped", False):
        return original

    @functools.wraps(original)
    def js(self):
        result = original(self)
        video_path = getattr(self, "h3_video_path", None)
        if not video_path:
            return result
        try:
            payload = json.loads(result) if isinstance(result, str) else dict(result)
        except Exception:
            return result
        if not isinstance(payload, dict):
            return result
        payload["h3_video_path"] = str(video_path)
        payload["h3_saved_files"] = [str(item) for item in (getattr(self, "h3_saved_files", None) or [video_path])]
        return json.dumps(payload, default=lambda o: None) if isinstance(result, str) else payload

    js._h3_wrapped = True
    return js


def wrap_ui_save(original):
    """Wrap modules.ui_common.save_files so manual Save/Zip buttons copy H3 videos and sidecars."""
    if getattr(original, "_h3_wrapped", False):
        return original

    @functools.wraps(original)
    def save_files(js_data, images, do_make_zip, index):
        if not images and js_data:
            try:
                data = json.loads(js_data) if isinstance(js_data, str) else js_data
            except Exception:
                data = None
            if isinstance(data, dict) and str(data.get("h3_video_path") or "").strip():
                return save_h3_video_files(data, do_make_zip=bool(do_make_zip))
        return original(js_data, images, do_make_zip, index)

    save_files._h3_wrapped = True
    return save_files


def wrap_image_data(original):
    """Wrap modules.images.image_data so dropped H3 MP4/JSON files yield Forge infotext."""
    if getattr(original, "_h3_wrapped", False):
        return original

    @functools.wraps(original)
    def image_data(data):
        try:
            extracted = infotext.extract_h3_infotext(data)
        except Exception:
            extracted = None
        if extracted:
            return extracted, None
        return original(data)

    image_data._h3_wrapped = True
    return image_data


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
    folder.mkdir(parents=True, exist_ok=True)
    pattern = (getattr(p, "override_settings", None) or {}).get("samples_filename_pattern")
    if pattern is None:
        pattern = getattr(opts, "samples_filename_pattern", "") or ("[seed]" if to_dirs else "[seed]-[prompt_spaces]")
    decoration = namegen.apply(pattern)
    numbered = getattr(opts, "save_images_add_number", True) or decoration == ""
    first = images.get_next_sequence_number(str(folder), "") if numbered else 0
    for n in range(500):
        if numbered:
            name = f"{first + n:05}-{decoration}" if decoration else f"{first + n:05}"
        else:
            # without the counter a name can repeat: a second clip gets a suffix instead of replacing the first
            name = decoration if n == 0 else f"{decoration}-{n}"
        target = folder / f"{name}.mp4"
        if not target.exists() and not target.with_suffix(".json").exists():
            return target.resolve()
    raise H3Error(f"No free file name for the H3 video in {folder}.")


def postprocess(p, processed):
    """After Forge's own outputs: write the MP4 with sound next to them."""
    request = getattr(p, "h3_request", None)
    if request is None:
        return
    from .native import patches
    patches.end_sampling()
    _restore_continuation_sampler(p)
    p.h3_draft = None
    engine = p.sd_model
    generation = getattr(engine, "generation", None)
    from modules import shared
    try:
        if request.output != "Video" or generation is None or generation.frames is None:
            return
        if shared.state.interrupted or shared.state.skipped:
            processed.comments += "H3 video not written: the generation was interrupted\n"
            return
        _write_video(p, processed, request, generation)
    finally:
        _restore_continuation_sampler(p)
        p.h3_continuation_sample_call = None
        p.h3_continuation_deferred_last = None
        p.h3_continuation_deferred_first = None
        p.h3_continuation_end_source = None
        p.h3_continuation_end_head = None
        engine.release_generation()


def _export_and_stitch_continuation(output, frames, audio, continuation, prev_video_path,
                                    prev_total_frames, infotext, cancelled, processed,
                                    end_video_path: str = "", end_total_frames: int = 0,
                                    bridge_completed: bool = True):
    """Trim overlap(s), export the new segment, and optionally stitch with validated Start/End MP4s."""
    import secrets

    from modules import shared

    overlap = continuation.overlap_frames
    blend = max(0, min(continuation.crossfade_frames, overlap))
    overlap_samples = extend.overlap_audio_samples(overlap)
    blend_samples = round(blend / FPS * SAMPLE_RATE)
    is_bridge = bool(continuation.is_bridge and bridge_completed)
    is_backward = continuation.is_backward

    if is_bridge:
        if len(frames) <= 2 * overlap:
            raise H3Error(
                f"Bridge video ({len(frames)} frames) is not longer than twice the {overlap}-frame overlap."
            )
        export_frames = frames[overlap:len(frames) - overlap]
        export_audio = audio
        if audio is not None:
            if audio.shape[1] <= 2 * overlap_samples:
                raise H3Error(
                    f"Bridge audio ({audio.shape[1]} samples) is not longer than twice the {overlap}-frame overlap "
                    f"({2 * overlap_samples} samples)."
                )
            export_audio = audio[:, overlap_samples:audio.shape[1] - overlap_samples]

        output_path = export_video(export_frames, export_audio, output,
                                   ffmpeg=getattr(shared.opts, "h3_ffmpeg_path", ""),
                                   infotext=infotext, cancelled=cancelled)
        final_video_path = output_path
        total_frames = len(export_frames)
        stitched_prev = ""

        if continuation.stitch_previous and (prev_video_path or end_video_path):
            stitched_target = Path(output_path).with_name(Path(output_path).stem + "-stitched.mp4")
            fade = blend / FPS
            can_xfade_start = bool(
                prev_video_path and blend > 0 and prev_total_frames / FPS > fade and len(export_frames) / FPS > fade
            )
            can_xfade_end = bool(
                end_video_path and blend > 0 and end_total_frames / FPS > fade and len(export_frames) / FPS > fade
            )
            b_start = blend if can_xfade_start else 0
            b_end = blend if can_xfade_end else 0
            bs_start = blend_samples if can_xfade_start else 0
            bs_end = blend_samples if can_xfade_end else 0
            if blend > 0 and ((prev_video_path and not can_xfade_start) or (end_video_path and not can_xfade_end)):
                processed.comments += "H3 bridge stitch skipped crossfade on a short seam; used clean cut instead.\n"

            blend_tmp = None
            mid_tmp = None
            try:
                if b_start > 0 or b_end > 0:
                    blend_frames = frames[overlap - b_start:len(frames) - overlap + b_end]
                    blend_audio = None
                    if audio is not None:
                        start_s = overlap_samples - bs_start
                        end_s = audio.shape[1] - overlap_samples + bs_end
                        if start_s < 0 or end_s <= start_s:
                            raise H3Error("Bridge audio is too short to crossfade across the overlap seams.")
                        blend_audio = audio[:, start_s:end_s]
                    blend_tmp = Path(output_path).with_name(
                        f".{Path(output_path).stem}-{secrets.token_hex(4)}-bridge-blend.mp4"
                    )
                    export_video(blend_frames, blend_audio, blend_tmp,
                                 ffmpeg=getattr(shared.opts, "h3_ffmpeg_path", ""),
                                 infotext=infotext, cancelled=cancelled)
                    bridge_in = blend_tmp
                else:
                    bridge_in = output_path

                if prev_video_path and end_video_path:
                    mid_tmp = Path(output_path).with_name(
                        f".{Path(output_path).stem}-{secrets.token_hex(4)}-bridge-mid.mp4"
                    )
                    stitch_videos(
                        prev_video_path, bridge_in, mid_tmp,
                        crossfade_frames=b_start, first_frames=prev_total_frames,
                        ffmpeg=getattr(shared.opts, "h3_ffmpeg_path", ""),
                        infotext=infotext, cancelled=cancelled,
                    )
                    final_video_path = stitch_videos(
                        mid_tmp, end_video_path, stitched_target,
                        crossfade_frames=b_end, first_frames=prev_total_frames + len(export_frames) + b_end,
                        ffmpeg=getattr(shared.opts, "h3_ffmpeg_path", ""),
                        infotext=infotext, cancelled=cancelled,
                    )
                    total_frames = prev_total_frames + len(export_frames) + end_total_frames
                    stitched_prev = prev_video_path
                elif prev_video_path:
                    final_video_path = stitch_videos(
                        prev_video_path, bridge_in, stitched_target,
                        crossfade_frames=b_start, first_frames=prev_total_frames,
                        ffmpeg=getattr(shared.opts, "h3_ffmpeg_path", ""),
                        infotext=infotext, cancelled=cancelled,
                    )
                    total_frames = prev_total_frames + len(export_frames)
                    stitched_prev = prev_video_path
                else:
                    final_video_path = stitch_videos(
                        bridge_in, end_video_path, stitched_target,
                        crossfade_frames=b_end, first_frames=len(export_frames) + b_end,
                        ffmpeg=getattr(shared.opts, "h3_ffmpeg_path", ""),
                        infotext=infotext, cancelled=cancelled,
                    )
                    total_frames = len(export_frames) + end_total_frames
                    stitched_prev = ""
            finally:
                for tmp_path in (blend_tmp, mid_tmp):
                    if tmp_path is not None and tmp_path.exists():
                        try:
                            tmp_path.unlink()
                        except OSError:
                            pass
            processed.comments += f"H3 stitched bridge continuation saved to {final_video_path}\n"

        return output_path, final_video_path, export_frames, export_audio, total_frames, stitched_prev

    if len(frames) <= overlap:
        raise H3Error(f"Continuation video ({len(frames)} frames) is not longer than the {overlap}-frame overlap.")
    if is_backward:
        export_frames = frames[:-overlap]
    else:
        export_frames = frames[overlap:]
    export_audio = audio
    if audio is not None:
        if audio.shape[1] <= overlap_samples:
            raise H3Error(
                f"Continuation audio ({audio.shape[1]} samples) is not longer than the {overlap}-frame overlap "
                f"({overlap_samples} samples)."
            )
        export_audio = audio[:, :-overlap_samples] if is_backward else audio[:, overlap_samples:]

    output_path = export_video(export_frames, export_audio, output,
                               ffmpeg=getattr(shared.opts, "h3_ffmpeg_path", ""),
                               infotext=infotext, cancelled=cancelled)
    final_video_path = output_path
    total_frames = len(export_frames)
    stitched_prev = ""

    if prev_video_path and continuation.stitch_previous:
        stitched_target = Path(output_path).with_name(Path(output_path).stem + "-stitched.mp4")
        fade = blend / FPS
        can_xfade = (blend > 0 and prev_total_frames / FPS > fade and len(export_frames) / FPS > fade)
        if can_xfade:
            if is_backward:
                blend_frames = frames[:len(frames) - overlap + blend]
                blend_audio = None
                if audio is not None:
                    keep = audio.shape[1] - overlap_samples + blend_samples
                    if keep <= 0:
                        raise H3Error("Continuation audio is too short to crossfade across the overlap seam.")
                    blend_audio = audio[:, :keep]
            else:
                blend_frames = frames[overlap - blend:]
                blend_audio = None
                if audio is not None:
                    if audio.shape[1] <= overlap_samples - blend_samples:
                        raise H3Error("Continuation audio is too short to crossfade across the overlap seam.")
                    blend_audio = audio[:, overlap_samples - blend_samples:]
            blend_tmp = Path(output_path).with_name(f".{Path(output_path).stem}-{secrets.token_hex(4)}-blend.mp4")
            try:
                export_video(blend_frames, blend_audio, blend_tmp,
                             ffmpeg=getattr(shared.opts, "h3_ffmpeg_path", ""),
                             infotext=infotext, cancelled=cancelled)
                first_in = blend_tmp if is_backward else prev_video_path
                second_in = prev_video_path if is_backward else blend_tmp
                first_count = len(blend_frames) if is_backward else prev_total_frames
                final_video_path = stitch_videos(
                    first_in, second_in, stitched_target,
                    crossfade_frames=blend, first_frames=first_count,
                    ffmpeg=getattr(shared.opts, "h3_ffmpeg_path", ""),
                    infotext=infotext, cancelled=cancelled,
                )
            finally:
                if blend_tmp.exists():
                    try:
                        blend_tmp.unlink()
                    except OSError:
                        pass
        else:
            first_in = output_path if is_backward else prev_video_path
            second_in = prev_video_path if is_backward else output_path
            first_count = len(export_frames) if is_backward else prev_total_frames
            final_video_path = stitch_videos(
                first_in, second_in, stitched_target,
                crossfade_frames=0, first_frames=first_count,
                ffmpeg=getattr(shared.opts, "h3_ffmpeg_path", ""),
                infotext=infotext, cancelled=cancelled,
            )
            if blend > 0:
                processed.comments += "H3 stitch skipped crossfade (segment too short); used clean cut instead.\n"
        total_frames = prev_total_frames + len(export_frames)
        stitched_prev = prev_video_path
        dir_note = " backward" if is_backward else ""
        processed.comments += f"H3 stitched{dir_note} continuation saved to {final_video_path}\n"

    return output_path, final_video_path, export_frames, export_audio, total_frames, stitched_prev


def _write_video(p, processed, request, generation):
    from modules import shared

    # [T, H, W, 3] uint8, the form FFmpeg reads
    frames = _frames_to_uint8(generation.frames)
    soundtrack = getattr(p, "h3_soundtrack", None)
    audio = None
    if request.include_audio:
        audio = _waveform_to_numpy(generation.waveform) if soundtrack is None else soundtrack
    infotext = processed.infotexts[0] if processed.infotexts else processed.info
    target = video_target(p, generation.seed)
    continuation = getattr(p, "h3_continuation", None)
    cont_source = getattr(p, "h3_continuation_source", None)
    end_source = getattr(p, "h3_continuation_end_source", None)
    last_video_latent = getattr(generation, "video_latent", None)
    last_audio_latent = getattr(generation, "audio_latent", None)
    last_seed = generation.seed
    completed_windows = 1
    was_interrupted = False
    checkpoint_path = extend.continuation_path_for(target)

    video_roots = allowed_video_roots(shared.opts, target.parent)
    prev_video_path = ""
    prev_total_frames = 0
    if continuation is not None and cont_source is not None:
        resolved_prev, prev_note = extend.resolve_previous_video(cont_source, allowed_roots=video_roots)
        if resolved_prev is not None:
            prev_video_path = str(resolved_prev)
            prev_total_frames = cont_source.total_frames or cont_source.frames
        elif prev_note:
            processed.comments += prev_note + "\n"
            print(f"[MiniMax H3] {prev_note}")

    end_video_path = ""
    end_total_frames = 0
    if continuation is not None and end_source is not None:
        resolved_end, end_note = extend.resolve_previous_video(
            end_source, allowed_roots=video_roots, label="end video"
        )
        if resolved_end is not None:
            end_video_path = str(resolved_end)
            end_total_frames = end_source.total_frames or end_source.frames
        elif end_note:
            processed.comments += end_note + "\n"
            print(f"[MiniMax H3] {end_note}")

    if continuation is not None and continuation.windows > 1:
        (frames, audio, last_video_latent, last_audio_latent,
         completed_windows, last_seed, was_interrupted) = _run_continuation_windows(
            p, request, continuation, p.sd_model, frames, audio, last_video_latent, last_audio_latent,
            checkpoint_path, prev_video_path=prev_video_path, prev_total_frames=prev_total_frames,
        )

    bridge_completed = bool(
        continuation is not None
        and continuation.is_bridge
        and end_source is not None
        and not (was_interrupted and completed_windows < continuation.windows)
    )
    if continuation is not None and continuation.is_bridge and not bridge_completed and was_interrupted:
        processed.comments += "H3 bridge interrupted before final window; exported partial progress without End clip.\n"

    # When stopped cleanly between windows, finish exporting the already-completed windows instead of discarding them.
    export_cancelled = (lambda: False) if was_interrupted else (lambda: shared.state.interrupted)
    stitched_prev = ""
    if continuation is not None and cont_source is not None:
        output, final_video_path, export_frames, export_audio, total_frames, stitched_prev = (
            _export_and_stitch_continuation(
                target, frames, audio, continuation, prev_video_path,
                prev_total_frames, infotext, export_cancelled, processed,
                end_video_path=end_video_path, end_total_frames=end_total_frames,
                bridge_completed=bridge_completed,
            )
        )
    else:
        export_frames = frames
        export_audio = audio
        output = export_video(export_frames, export_audio, target,
                              ffmpeg=getattr(shared.opts, "h3_ffmpeg_path", ""),
                              infotext=infotext, cancelled=export_cancelled)
        final_video_path = output
        total_frames = len(export_frames)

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
    saved_latent = ""
    if stitched_end and end_source is not None:
        saved_latent = extend.save_checkpoint(
            checkpoint_path, end_source.video_latent, end_source.audio_latent,
            frames=end_source.frames, width=end_source.width, height=end_source.height,
            seed=end_source.seed, previous_video=final_video_path,
            window_index=saved_window_index,
            total_frames=total_frames,
        )
        processed.comments += f"H3 continuation latent saved to {saved_latent}\n"
    elif continuation is not None and continuation.save_latent and last_video_latent is not None:
        saved_latent = extend.save_checkpoint(
            checkpoint_path, last_video_latent, last_audio_latent,
            frames=request.frames, width=request.width, height=request.height,
            seed=last_seed, previous_video=final_video_path, window_index=saved_window_index,
            total_frames=total_frames,
        )
        processed.comments += f"H3 continuation latent saved to {saved_latent}\n"

    sidecar = dict(prompt=p.prompt, negative_prompt=p.negative_prompt, seed=generation.seed, width=request.width,
                   height=request.height, frames=total_frames, fps=FPS, steps=p.steps, sampler=p.sampler_name,
                   scheduler=p.scheduler, cfg=p.cfg_scale, include_audio=export_audio is not None,
                   first_frame=request.first_frame, last_frame=request.last_frame, mode=request.mode,
                   references=request.references, infotext=infotext)
    if continuation is not None and continuation.active:
        sidecar["last_seed"] = last_seed
        if bridge_completed:
            side_dir = extend.DIRECTION_BRIDGE
        elif continuation.is_backward and cont_source is not None:
            side_dir = extend.DIRECTION_BACKWARD
        else:
            side_dir = extend.DIRECTION_FORWARD
        sidecar.update(extend.metadata_sidecar_text(stitched_prev, len(export_frames), total_frames,
                                                    saved_window_index, direction=side_dir, end_video=stitched_end))
    if getattr(p, "h3_frame_instruction", False):
        sidecar["frame_instruction"] = frame_line.line(p.prompt, request.first_frame, request.last_frame, request.frames)
    sidecar_path = Path(output).with_suffix(".json")
    sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    processed.video_path = final_video_path
    h3_files = [final_video_path, str(sidecar_path)]
    if saved_latent:
        h3_files.append(saved_latent)
    processed.h3_video_path = final_video_path
    processed.h3_saved_files = h3_files
    processed.comments += f"H3 video saved to {output}\n"
    chosen = getattr(p, "h3_upscale", None)
    if chosen:
        # the original stays; the upscaled copy is the result the UI shows
        upscale_module.free_vram()
        larger = export_video(export_frames, export_audio, Path(output).with_name(Path(output).stem + "-upscaled.mp4"),
                              ffmpeg=getattr(shared.opts, "h3_ffmpeg_path", ""), infotext=infotext,
                              cancelled=export_cancelled,
                              transform=upscale_module.frame_function(chosen))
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
                             ffmpeg=getattr(shared.opts, "h3_ffmpeg_path", ""), cancelled=export_cancelled)
        processed.comments += f"H3 control video saved to {guide}\n"
