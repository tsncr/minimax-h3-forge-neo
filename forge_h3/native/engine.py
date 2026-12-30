"""MiniMax H3 diffusion engine for Forge Neo: text-to-video, first/last-frame-to-video and Ref2VA reference pictures,
with audio.

Video [1, 24, T, H/16, W/16] and audio [1, 32, 2, T40] latents travel through Forge's sampler packed into one flat
tensor [1, 1, 1, N], as ComfyUI does (comfy.utils.pack_latents). The script sets up a generation with prepare(), which
returns the packed noise; the transformer unpacks it every step; decode_first_stage decodes both streams, keeps the
frames and the waveform for the script, and hands Forge the first frame.
"""

import inspect
import math
import os
from fractions import Fraction

import torch
from backend import memory_management
from backend.args import args
from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects
from backend.patcher.clip import CLIP
from backend.patcher.unet import UnetPatcher
from backend.patcher.vae import VAE

from ..contracts import (
    FPS,
    H3,
    H3_IMAGE,
    PH3_IMAGE,
    STILL_VARIANTS,
    H3Error,
    raise_pending_error,
)
from ..frame_line import add as add_frame_line
from ..resize import area_resize_to, scaled_size
from . import (
    circular_loop,
    dit,
    filebacked,
    fun_control,
    h3_image,
    oom_diag,
    oom_recovery,
    pdmd,
    ph3,
    progress,
    sol_vae,
)
from .layout import FRAME_RESCALE
from .model import AUDIO_SHIFT, VIDEO_SHIFT, MiniMaxH3
from .streams import Generation, stream_shapes
from .text_engine import (
    H3ImageTextEngine,
    MiniMaxH3TextEngine,
    PH3ImageTextEngine,
    PlatosKeyTextEngine,
)

# P-H3-Image's 4B encoder in front of H3 video (experimental) takes H3's presentation as it is: pictures, reference
# videos and audio labels, no edit wording; its text connector gives the 32B encoder's conditioning (Wan2GP's distilled
# encoder shares the 32B one's encode)
TEXT_ENGINES = {H3: MiniMaxH3TextEngine, PH3_IMAGE: PH3ImageTextEngine, H3_IMAGE: H3ImageTextEngine}
_UNSET = object()


def encode_memory(shape, dtype) -> int:
    """Working memory to keep free for one video encode, [1, 3, T, h, w]: the clips go to the GPU one at a time,
    so it depends on the frame size only (Forge's figure for its temporal video VAEs, Wan's)."""
    return 6000 * shape[-2] * shape[-1] * memory_management.dtype_size(dtype)


# A still's sampling memory, ported from aoleg's fork (aoleg/pruna-P-H3-Image-forge-neo 8d405a3). Forge sizes the
# headroom from the packed latent, which is small for a single frame, and left too little next to a resident text
# encoder (an out-of-memory error and a driver crash with P-H3-Image, #8). The DiT's working memory follows its
# sequence instead. The first sampling step of aoleg's fork measured it (0.14.2): MiniMax-H3-Image with the INT8 DiT on
# an RTX 5090 used 2.28 GiB for 16199 tokens (148 KiB per token) and 0.67 GiB for 4154 (169 KiB). Too much offloads
# the DiT itself: the former guess of 768 KiB per token kept 13.5 GiB free at 16 MP and left 9.5 GB of the DiT in
# system RAM, so every step waited on weight transfers. 192 KiB plus the fixed GiB is 1.8x the measured total at 16 MP.
STILL_BYTES_PER_TOKEN = 192 * 1024
STILL_FIXED_BYTES = 1024 * 1024 * 1024
# the prompt's share of the sequence is not known when the reservation is made; a long edit brief is a few hundred
STILL_TEXT_TOKENS = 1024
# the image VAEs decode in 256-pixel tiles, up to four at a time (~128 MB each), into a float32 canvas
STILL_DECODE_TILES = 4 * 128 * 1024 * 1024
STILL_DECODE_FIXED = 256 * 1024 * 1024
# MiniMaxH3VideoVAE.decode_temporal decodes 7-token (28-frame) temporal chunks in 256-pixel tiles with
# sliced _finalize_pixels; keep enough VRAM free for 3D tile activations + overlap without over-evicting KModel.
VIDEO_DECODE_TILES = 1280 * 1024 * 1024
VIDEO_DECODE_FIXED = 512 * 1024 * 1024
# Audio VAE decode working VRAM reserve (320 MiB) for fp32 BigVGAN chunk activations.
AUDIO_DECODE_MEMORY = 320 * 1024 * 1024


def _accepts_keep_frame_indices(decode_fn) -> bool:
    """Return True only when decode_fn explicitly declares a `keep_frame_indices` keyword parameter."""
    try:
        param = inspect.signature(decode_fn).parameters.get("keep_frame_indices")
    except (TypeError, ValueError):
        return False
    return param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _rows(latent) -> int:
    # 2x2-patch rows of a video latent [1, C, T, H, W], or the rows of an audio latent [1, C, 2, T]
    shape = tuple(latent.shape) if hasattr(latent, "shape") else tuple(latent)
    if len(shape) == 5:
        return shape[2] * ((shape[3] + 1) // 2) * ((shape[4] + 1) // 2)
    return shape[-2] * shape[-1]


def _sequence_tokens(generation: Generation, *, include_keyframes: bool) -> int:
    cl = getattr(generation, "circular_loop", None)
    seq_shapes = cl.padded_shapes if cl is not None else generation.shapes
    tokens = _rows(seq_shapes.video) + _rows(seq_shapes.audio) + STILL_TEXT_TOKENS
    if include_keyframes:
        for kf in getattr(generation, "keyframes", ()) or ():
            for key in ("latent", "audio_latent"):
                if kf.get(key) is not None:
                    tokens += _rows(kf[key])
    for ref in getattr(generation, "refs", ()) or ():
        for key in ("latent", "audio_latent"):
            if ref.get(key) is not None:
                tokens += _rows(ref[key])
    tokens += sum(stop - start for start, stop in getattr(generation, "vision_spans", ()) or ())
    return tokens


def still_sampling_tokens(generation: Generation) -> int:
    """The DiT's sequence length for a still: the image, any audio rows, the references and the prompt's share. An
    edit's prompt also carries each picture's vision block, one token per 32x32 pixels of the text encoder's copy
    (about 1000 to 1500 at a 1024 short edge), which the encoder has already placed: they are counted exactly (aoleg's
    fork, 0.14.3)."""
    return _sequence_tokens(generation, include_keyframes=False)


def still_sampling_memory(generation: Generation) -> int:
    return still_sampling_tokens(generation) * STILL_BYTES_PER_TOKEN + STILL_FIXED_BYTES


# Video sampling peak working VRAM after MLP/QKV/out_proj/FinalLayer token chunking (native/dit.py).
# Sparse (Veda) budget covers per-head-group tile buffers + Triton workspace (~64 KiB/tok + 1 GiB headroom);
# dense budget covers full-sequence attention activations + allocator fragmentation (~88 KiB/tok + 1.25 GiB).
# `_reserve_video` subtracts Forge's own `unet.model.memory_required([batch, 1, 1, packed])` from this target.
VIDEO_SPARSE_BYTES_PER_TOKEN = 64 * 1024
VIDEO_SPARSE_FIXED_BYTES = 1024 * 1024 * 1024
VIDEO_DENSE_BYTES_PER_TOKEN = 88 * 1024
VIDEO_DENSE_FIXED_BYTES = 1280 * 1024 * 1024


def video_sampling_tokens(generation: Generation) -> int:
    """Total DiT sequence tokens for a video generation: video, audio, keyframes/guides, refs, vision spans, text."""
    return _sequence_tokens(generation, include_keyframes=True)


def video_sampling_memory(generation: Generation, *, attention_mode: str = "default") -> int:
    """Estimated peak working VRAM (bytes) for chunked H3 video sampling."""
    tokens = video_sampling_tokens(generation)
    mode = (attention_mode or "default").lower()
    if "sparse" in mode or "veda" in mode:
        return tokens * VIDEO_SPARSE_BYTES_PER_TOKEN + VIDEO_SPARSE_FIXED_BYTES
    return tokens * VIDEO_DENSE_BYTES_PER_TOKEN + VIDEO_DENSE_FIXED_BYTES


def still_decode_memory(shapes) -> int:
    """Room for decoding a still: the decoder tiles and the canvas (3 float32 channels), so the DiT or the text
    encoder leave VRAM when they must."""
    _, _, _, h, w = shapes.video
    return 3 * (h * 16) * (w * 16) * 4 * 2 + STILL_DECODE_TILES + STILL_DECODE_FIXED


def video_decode_memory(shapes) -> int:
    """Working VRAM (bytes) for MiniMaxH3VideoVAE.decode_temporal on one 7-token (28-frame) chunk."""
    _, _, _, h, w = shapes.video
    return 3 * 28 * (h * 16) * (w * 16) * 4 * 2 + VIDEO_DECODE_TILES + VIDEO_DECODE_FIXED


def finite(tensor: torch.Tensor) -> bool:
    """No NaN or Inf: max and min carry them through, without a mask the size of the video (one sync per call)."""
    return bool(torch.isfinite(tensor.amax()) and torch.isfinite(tensor.amin()))


def _video_vae_dtype() -> torch.dtype:
    # ComfyUI runs the H3 video VAE in fp16 or fp32 only
    if args.fp32_vae:
        return torch.float32
    if memory_management.should_use_fp16(memory_management.vae_device()):
        return torch.float16
    return torch.float32


def component_variant(components) -> str:
    """The variant the loaded components make, refusing a mix: MiniMax-H3-Image's DiT has no audio stream and takes its
    image VAE, with H3's text encoder; P-H3-Image's text encoder and VAE are let through in front of it as experiments
    (aoleg's fork, 0.9.1 and 0.11.1). P-H3-Image's text encoder has a text connector and its VAE no audio part; with
    H3's video and audio VAEs its text encoder drives H3 video (experimental, Wan2GP's Distilled Qwen3-VL-4B)."""
    image_dit = getattr(components["transformer"], "audio_patch_proj", True) is None
    connector = getattr(components["text_encoder"], "text_connector", None) is not None
    pair = components["vae"]
    image_vae = isinstance(pair.video, h3_image.H3ImageVAE)
    if image_dit or image_vae:
        # H3ImageVAE is a PH3ImageVAE with another decoder: either reads the same latents
        if not (image_dit and isinstance(pair.video, ph3.PH3ImageVAE)) or pair.audio is not None:
            raise H3Error("MiniMax-H3-Image components are mixed: it takes its own diffusion model and image VAE with "
                          "H3's text encoder, and no audio VAE.")
        return H3_IMAGE
    if getattr(components["text_encoder"], "pk_key", None) is not None:
        # a Qwen 3.5 with a Plato's Key (experimental) stands in for either encoder: the VAE says which model it is
        return PH3_IMAGE if pair.audio is None else H3
    if pair.audio is None and not connector:
        raise H3Error("P-H3-Image and MiniMax H3 components are mixed: P-H3-Image takes its own text encoder and VAE, "
                      "H3 its own text encoder, video VAE and audio VAE.")
    # the 4B encoder's connector gives the 32B encoder's conditioning: the VAE says which model it is
    return PH3_IMAGE if pair.audio is None else H3


class MiniMaxH3Engine(ForgeDiffusionEngine):
    matched_guesses = [MiniMaxH3]
    # MiniMax H3; P-H3-Image (contracts.PH3_IMAGE), the same DiT with its own text encoder and single-frame VAE, told
    # apart by the loaded text encoder; or MiniMax-H3-Image (contracts.H3_IMAGE), told apart by its DiT without audio
    variant = H3
    # the Steppe translator's ModelPatcher and the FLUX.2 VAE, when MiniMax-H3-Image stills decode through it
    steppe = None
    steppe_vae = None

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)

        clip = CLIP(model_dict={"qwen3vl_32b": huggingface_components["text_encoder"]},
                    tokenizer_dict={"qwen3vl_32b": huggingface_components["tokenizer"]})
        filebacked.register_gguf_owner(huggingface_components["text_encoder"], getattr(clip, "cond_stage_model", None))

        pair = huggingface_components["vae"]
        self.variant = component_variant(huggingface_components)
        video_is_quant = bool(getattr(pair, "_h3_video_quantized", False))
        if video_is_quant:
            # Keep quantized video VAE layers intact without VAE.__init__ casting mixed-op weights to fp16 (H2).
            vae = VAE(model=pair.video, dtype=None, is_wan=True)
        else:
            vae = VAE(model=pair.video, dtype=_video_vae_dtype(), is_wan=True)
        vae_storages = getattr(pair, "_h3_file_storages", None)
        if vae_storages:
            try:
                filebacked.keep_file_backed(pair.video, vae_storages)
            except Exception:
                pass
        vae.latent_channels = 24
        # P-H3-Image has no audio VAE; its stills never decode audio
        self.audio_vae = VAE(model=pair.audio, dtype=torch.float32) if pair.audio is not None else None
        # MiniMax-H3-Image stills decoded through the FLUX.2 VAE by the Steppe translator (steppe.py, experimental)
        self.steppe = self.steppe_vae = None
        decoder = getattr(pair, "steppe_decoder", None)
        if decoder is not None:
            from backend.patcher.base import ModelPatcher

            translator, flux2 = decoder
            self.steppe = ModelPatcher(translator, load_device=memory_management.vae_device(),
                                       offload_device=memory_management.vae_offload_device())
            self.steppe_vae = VAE(model=flux2, is_flux2=True)

        unet = UnetPatcher.from_model(model=huggingface_components["transformer"], diffusers_scheduler=None,
                                      k_predictor=self._h3_predictor(estimated_config), config=estimated_config)
        filebacked.register_gguf_owner(huggingface_components["transformer"], getattr(unet, "model", None))

        if getattr(huggingface_components["text_encoder"], "pk_key", None) is not None:
            # a Qwen 3.5 with a Plato's Key in place of the 32B encoder or P-H3-Image's (experimental)
            from .pk_text_encoder import donor_tokenizer
            self.text_processing_engine_h3 = PlatosKeyTextEngine(text_encoder=clip.cond_stage_model.qwen3vl_32b,
                                                                 tokenizer=clip.tokenizer.qwen3vl_32b,
                                                                 donor_tokenizer=donor_tokenizer(),
                                                                 edit=self.variant == PH3_IMAGE)
        else:
            self.text_processing_engine_h3 = TEXT_ENGINES[self.variant](text_encoder=clip.cond_stage_model.qwen3vl_32b,
                                                                        tokenizer=clip.tokenizer.qwen3vl_32b)

        self.forge_objects = ForgeObjects(unet=unet, clip=clip, vae=vae, clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()

        self.is_h3 = True
        # Forge's Shift slider (the "h3" UI preset) sets the video flow shift; the audio stream keeps its own
        self.use_shift = True
        self.video_shift = VIDEO_SHIFT
        self.audio_shift = AUDIO_SHIFT
        if self.variant in STILL_VARIANTS:
            self.video_shift = self.audio_shift = ph3.SHIFT
        self.generation: Generation | None = None
        # the [H3] Output scale setting: the fraction of each side of a decoded still that is kept (area filter)
        self.output_scale = Fraction(1)
        # (width, height) a still is shrunk to after decoding when it was generated on a larger canvas, else None
        self.output_size = None

        # FL2VA keyframes, (1, H, W, 3) in [0, 1] at the output size: the first frame comes from img2img's input image
        # (encode_first_stage, during Forge's img2img init), the last one from the script; both cleared per generation
        self.first_frame: torch.Tensor | None = None
        self.last_frame: torch.Tensor | None = None
        # Ref2VA reference pictures, (1, h, w, 3) in [0, 1] at their own size, in "<Picture i>" order; on a Ref2VA
        # checkpoint the img2img input image is <Picture 1> instead of a first frame
        self.mode = "fl2va"
        self.references: list[torch.Tensor] = []
        # Ref2VA reference videos (references.ReferenceVideo: uint8 frames at 24 FPS, optional soundtrack) in
        # "<Video k>" order, then the audio clips, stereo (2, samples) at 32 kHz
        self.reference_videos: list = []
        self.reference_audios: list[torch.Tensor] = []
        # a guide anchored at a frame (references.Guide), in either mode; set by the script for every generation
        self.guide = None
        # raw clean-latent guide dict(s) for overlapping continuation (extend.py), bypassing VAE re-encoding
        self.guide_latents: dict | list[dict] | None = None
        # when True, decode_first_stage keeps the raw unpacked video/audio latents on generation for continuation
        self.capture_latents = False
        # when True, DiT blocks offloaded to CPU stream via a CUDA copy stream (native/block_prefetch.py)
        self.async_prefetch = False
        # the panel's Controls (control.ControlInput) for this generation, and the last Fun ControlNet loaded,
        # (path, ModelPatcher), kept between generations
        self.controls = []
        self.control_model = None
        # a MiniMax-H3-Image blank reference for part of the denoising (blank_reference.Window), set per generation
        self.blank_window = None
        # the clip's frames when the prompt gets MiniMax's instruction line for a first or last frame, else 0
        self.frame_instruction = 0
        # Better sound (better_sound.py): set by the script for every generation; the prompt's encoded states, kept from
        # the last positive encode (Forge reuses them while the prompt stays the same), for the sound pass
        self.better_sound = False
        self.positive_states = None
        # Optional callable invoked once by decode_first_stage for 2-stage video latent upscale + refine.
        self.stage2_hook = None

    def _h3_predictor(self, estimated_config):
        """MiniMax-H3-Image samples on the sigma grid its output heads were distilled on (sampling.py), so Forge's own
        schedules follow it as in ComfyUI; the others on Forge's shifted flow schedule."""
        if self.variant != H3_IMAGE:
            return self._get_predictor()
        from .sampling import PredictionH3Image
        config = getattr(estimated_config, "unet_config", None) or {}
        return PredictionH3Image(estimated_config, config.get("pdd_sigmas") or h3_image.PDD_SIGMAS)

    def set_keyframes(self, last_frame: torch.Tensor | None = None,
                      first_frame: torch.Tensor | None = None) -> None:
        """Called by the script for every FL2VA generation, before Forge's img2img init brings the first frame."""
        self.mode = "fl2va"
        self.references = []
        self.reference_videos = []
        self.reference_audios = []
        self.first_frame = first_frame
        self.last_frame = last_frame

    def set_references(self, references: list[torch.Tensor], audios=(), videos=()) -> None:
        """Called by the script for every Ref2VA generation, in place of set_keyframes; audios are stereo [2, samples]
        clips at 32 kHz, videos references.ReferenceVideo."""
        self.mode = "ref2va"
        self.references = list(references)
        self.reference_videos = list(videos)
        self.reference_audios = [torch.as_tensor(clip, dtype=torch.float32) for clip in audios]
        self.first_frame = self.last_frame = None

    def set_conditioning_strengths(self, *, last_frame_strength: float = 1.0, ref_strength: float = 1.0) -> None:
        """Set optional per-block noise-augmentation strengths (1.0 = exact default target, 0.0 = fully soft)."""
        self.last_frame_strength = max(0.0, min(1.0, float(last_frame_strength)))
        self.ref_strength = max(0.0, min(1.0, float(ref_strength)))

    def set_guide(self, guide) -> None:
        """Called by the script for every generation: a references.Guide, or None."""
        self.guide = guide

    def set_guide_latents(self, guide_latents: dict | list[dict] | None) -> None:
        """Called by the script for clean-latent continuation: raw latent dict(s) (forward, backward, or bridge), or None."""
        self.guide_latents = guide_latents

    def set_capture_latents(self, enabled: bool) -> None:
        """Keep the raw unpacked video/audio latents on generation after decode when continuation is active."""
        self.capture_latents = bool(enabled)

    def set_async_prefetch(self, enabled: bool) -> None:
        """Stream offloaded DiT blocks asynchronously via a CUDA copy stream when enabled."""
        self.async_prefetch = bool(enabled)

    def set_blank_window(self, window) -> None:
        """Called by the script for every generation, after set_references or set_keyframes: a blank_reference.Window
        when the black picture of a blank reference applies to part of the denoising only, else None. The prompt is
        then also encoded without the picture, and each step takes one of the two (aoleg's fork, 0.17.0)."""
        self.blank_window = window if window is not None and not window.full else None

    def set_frame_instruction(self, added: bool, frames: int = 0) -> None:
        """Called by the script for every generation: the number of frames of a clip whose prompt gets MiniMax's
        instruction line for its first and last frame (frame_line.py), 0 to encode the prompt as written."""
        self.frame_instruction = int(frames) if added else 0

    def set_control(self, controls) -> None:
        """Called by the script for every generation: the control.ControlInput list (one or None works too)."""
        if controls is None:
            controls = []
        self.controls = list(controls) if isinstance(controls, (list, tuple)) else [controls]

    def control_patcher(self, path: str):
        """The Fun ControlNet as a Forge ModelPatcher, loaded once per file."""
        if self.control_model is None or self.control_model[0] != path:
            self.control_model = None
            patcher, config = fun_control.load(path)
            blocks = len(config["injection_layers"])
            print(f"[MiniMax H3] Fun ControlNet {os.path.basename(path)}: {blocks} control blocks at DiT blocks "
                  f"{', '.join(map(str, config['injection_layers']))}" + (", inpainting post_norm" if config["inpaint_post_norm"] else ""))
            self.control_model = (path, patcher)
        return self.control_model[1]

    def snapback_info(self, p, image):
        """For the stand-alone Snapback extension: whether the picture just made is an edit, and what to restore it
        from (forge_h3/snapback.py); None when it is not."""
        from .. import snapback

        return snapback.edit_info(p, image)

    def keyframe_images(self) -> list[torch.Tensor]:
        """The keyframes in prompt order ("<Picture 1>" is the first frame when there is one)."""
        return [image for image in (self.first_frame, self.last_frame) if image is not None]

    def condition_images(self) -> list[torch.Tensor]:
        """The pictures the text encoder sees before the prompt as "<Picture i>": the references or the keyframes."""
        return list(self.references) if self.mode == "ref2va" else self.keyframe_images()

    def set_shift(self, shift, width=None, height=None, *args, **kwargs):
        """The video flow shift, from Forge's Shift slider; returns the shift applied. Forge Neo after d70373e also
        passes the size (width, height), which H3's shift does not depend on but Forge's own set_shift takes: since its
        presets rewrite it requires the size and returns the shift it gave the predictor, and processing.py writes the
        infotext's "Shift" ("Hires Shift" for the Hires. fix pass) from what this returns. An older Forge Neo returns
        nothing and writes the slider's value there itself; before its Qwen-Image 2.1 update it took the shift alone,
        so the size goes on only when the caller gave it."""
        shift = float(shift) if shift and shift > 0 else VIDEO_SHIFT
        if self.variant in STILL_VARIANTS:
            # the image models sample with both flow shifts at 1
            shift = ph3.SHIFT
        size = () if width is None and height is None else (width, height)
        applied = super().set_shift(shift, *size, *args, **kwargs)
        if applied is not None:
            # what Forge gave the predictor (its automatic shift, for a model with a diffusers scheduler, could differ);
            # the video stream follows the same schedule
            shift = float(applied)
        self.video_shift = shift
        self.forge_objects.unet.model.diffusion_model.sigma_shift_video = shift
        return shift

    def set_output_scale(self, scale) -> None:
        """Called by the script for every generation: 1 keeps the decoded still; 3/4, 2/3, 1/2 or 1/4 shrinks each side
        to that fraction with an exact area filter (resize.area_resize), which averages away the pixel-level texture
        the 16x decoder invents. A side that does not divide is rounded to the nearest pixel (2/3 of 4096 is 2731).
        From aoleg's fork (0.13.0, 0.13.1)."""
        self.output_scale = min(Fraction(scale), Fraction(1))

    def set_output_size(self, size) -> None:
        """Called by the script for every generation: the (width, height) Forge expects of a still generated on a
        larger canvas (MiniMax-H3-Image below 4 MP), which the decoded picture is shrunk to with the same exact area
        filter before the Output scale; None keeps the generated size."""
        self.output_size = tuple(int(side) for side in size) if size else None

    def still_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """Decoded still frames [3, 1, H, W] at the size Forge expects, then shrunk by the Output scale."""
        height, width = frames.shape[-2:]
        width, height = getattr(self, "output_size", None) or (width, height)
        if self.output_scale < 1:
            height, width = scaled_size(height, self.output_scale), scaled_size(width, self.output_scale)
        return area_resize_to(frames, height, width)

    def set_audio_shift(self, shift: float) -> None:
        """The audio stream's flow shift (ComfyUI's ModelSamplingMiniMaxH3 shift_audio); set for every H3 generation."""
        self.audio_shift = ph3.SHIFT if self.variant in STILL_VARIANTS else float(shift)
        self.forge_objects.unet.model.diffusion_model.sigma_shift_audio = self.audio_shift

    def set_flow_shifts(self, video: float, audio: float) -> None:
        """Both flow shifts at once, after prepare(): an adapter trained on its own (pi-H3: 12 / 3) whatever the Shift
        slider and the panel's Audio shift. The DiT maps the video sigma to the audio one with them, and the generation's
        audio scale follows."""
        self.video_shift, self.audio_shift = float(video), float(audio)
        diffusion_model = self.forge_objects.unet.model.diffusion_model
        diffusion_model.sigma_shift_video, diffusion_model.sigma_shift_audio = self.video_shift, self.audio_shift
        if self.generation is not None:
            self.generation.audio_scale = self.video_shift / self.audio_shift

    def set_image_grid(self, grid) -> None:
        """MiniMax-H3-Image: the sigma grid the selected file declares for its PDD heads (integration.py reads it from
        the file header, which Forge's loader does not pass on); the sigma table follows it."""
        model = self.forge_objects.unet.model
        model.diffusion_model.pdd_sigmas = tuple(float(s) for s in grid)
        if hasattr(model.predictor, "set_grid"):
            model.predictor.set_grid(grid)

    def pdd_heads(self) -> int:
        """The PDD heads this generation's LoRAs or baked PDD checkpoint give the DiT's output projection
        (alibaba-pai's Acc LoRAs in Kijai's ComfyUI conversion, or a checkpoint baked with them), 1 without one;
        excludes MiniMax-H3-Image's own fixed sigma-grid heads (which declare pdd_sigmas)."""
        unet = self.forge_objects.unet
        diffusion_model = unet.model.diffusion_model
        final_layer = diffusion_model.final_layer
        video_dim = final_layer.video_dim
        key = "diffusion_model.final_layer.video_out.weight"
        patches = list(getattr(unet, "patches", {}).get(key, ()))
        for function in getattr(unet, "weight_wrapper_patches", {}).get(key, ()):
            patches += getattr(function, "patch", [])
        n = dit.bank_size(patches, video_dim)
        if getattr(diffusion_model, "pdd_sigmas", None) is None:
            video_out = getattr(final_layer, "video_out", None)
            if video_out is not None and getattr(video_out, "weight", None) is not None:
                n = max(n, dit.head_count(video_out, video_dim))
        return n

    def pdmd_strength(self) -> float:
        """The strength this generation's LoRAs apply Wan2GP's pDMD LoRA at (pdmd.py), 0 without it; read from the UNet
        patcher, as pdd_heads."""
        return pdmd.strength(self.forge_objects.unet)

    def prepare(self, frames: int, width: int, height: int, seed: int) -> tuple[int, ...]:
        """Start a generation: remember its shapes; returns the shape of the packed latent (without the batch)."""
        shapes = stream_shapes(frames, width, height, audio=self.variant != H3_IMAGE)
        last_strength = max(0.0, min(1.0, float(getattr(self, "last_frame_strength", 1.0))))
        ref_strength = max(0.0, min(1.0, float(getattr(self, "ref_strength", 1.0))))
        indices = [index for index, image in ((0, self.first_frame), (frames - 1, self.last_frame)) if image is not None]
        keyframes = []
        for index, latent in zip(indices, self._encode_keyframes(width, height)):
            entry = {"resolved_frame_index": index, "latent": latent}
            if self.last_frame is not None and index == frames - 1 and last_strength < 1.0:
                entry["noise_aug"] = last_strength
            keyframes.append(entry)
        if self.guide is not None:
            keyframes.append(self._encode_guide(self.guide, shapes))
        if self.guide_latents is not None:
            from ..extend import pack_guide_latents_list
            keyframes.extend(pack_guide_latents_list(self.guide_latents, shapes))
        # each reference on its own grid (ComfyUI MiniMaxH3ReferenceToVideo's ref_blocks)
        refs = []
        for image, latent in zip(self.references, self._encode_images(self.references)):
            ref_entry = {"kind": "image", "latent_h": image.shape[1] // 16, "latent_w": image.shape[2] // 16, "latent": latent}
            if ref_strength < 1.0:
                ref_entry["noise_aug"] = ref_strength
            refs.append(ref_entry)
        # then the videos with their soundtracks, then the standalone audio clips, which only the audio VAE sees
        for video in self.reference_videos:
            latent = self._encode_video(video.frames)
            sound = self._encode_audios([torch.as_tensor(video.soundtrack, dtype=torch.float32)]) if video.soundtrack is not None else []
            ref_entry = {"kind": "video_audio" if sound else "video", "latent_t": latent.shape[2],
                         "latent_h": latent.shape[3], "latent_w": latent.shape[4], "latent": latent,
                         "ref_audio_t": sound[0].shape[-1] if sound else 0, "audio_latent": sound[0] if sound else None}
            if ref_strength < 1.0:
                ref_entry["noise_aug"] = ref_strength
            refs.append(ref_entry)
        for latent in self._encode_audios(self.reference_audios):
            ref_entry = {"kind": "audio", "ref_audio_t": latent.shape[-1], "audio_latent": latent}
            if ref_strength < 1.0:
                ref_entry["noise_aug"] = ref_strength
            refs.append(ref_entry)
        blank = None
        window = getattr(self, "blank_window", None)
        if window is not None and refs:
            from ..blank_reference import thresholds
            # the slider percentages as the model's own noise levels (MiniMax-H3-Image's grid)
            blank = thresholds(window, self.forge_objects.unet.model.predictor.percent_to_sigma)
        gen = Generation(shapes=shapes, seed=seed, audio_scale=self.video_shift / self.audio_shift,
                         keyframes=keyframes, refs=refs,
                         vision_spans=list(self.text_processing_engine_h3.vision_spans), blank=blank,
                         async_prefetch=bool(getattr(self, "async_prefetch", False)))
        gen.controls = [self._control_run(control, shapes) for control in self.controls]
        self.set_generation(gen)
        return (1, 1, shapes.video_size + math.prod(shapes.audio[1:]))

    def set_generation(self, generation) -> None:
        """Atomically assign `self.generation` and `diffusion_model.generation` to the same object."""
        self.generation = generation
        unet = getattr(getattr(self, "forge_objects", None), "unet", None)
        dm = getattr(getattr(unet, "model", None), "diffusion_model", None)
        if dm is not None:
            dm.generation = generation

    def scoped_conditioning(self, *, first_frame=_UNSET, last_frame=_UNSET, guide=_UNSET,
                            guide_latents=_UNSET, controls=_UNSET):
        """Context manager to temporarily override conditioning slots and restore them on exit."""
        import contextlib

        @contextlib.contextmanager
        def _ctx():
            saved = {}
            updates = {
                "first_frame": first_frame,
                "last_frame": last_frame,
                "guide": guide,
                "guide_latents": guide_latents,
                "controls": controls,
            }
            for attr, val in updates.items():
                if val is _UNSET:
                    continue
                saved[attr] = getattr(self, attr, None)
                if attr == "guide" and callable(getattr(self, "set_guide", None)):
                    self.set_guide(val)
                elif attr == "guide_latents" and callable(getattr(self, "set_guide_latents", None)):
                    self.set_guide_latents(val)
                else:
                    setattr(self, attr, val)
            try:
                yield self
            finally:
                for attr, old_val in saved.items():
                    if attr == "guide" and callable(getattr(self, "set_guide", None)):
                        self.set_guide(old_val)
                    elif attr == "guide_latents" and callable(getattr(self, "set_guide_latents", None)):
                        self.set_guide_latents(old_val)
                    else:
                        setattr(self, attr, old_val)

        return _ctx()

    def _control_run(self, control, shapes) -> fun_control.ControlRun:
        # ComfyUI MiniMaxH3FunControlPatch.prepare_control_latent: the control video, then for inpainting the
        # visibility (1 where the source stays) and the masked source, each through the video VAE
        patcher = self.control_patcher(control.model)
        model = patcher.model
        latent = self._encode_video(control.frames) if control.frames is not None else None
        masked = visibility = None
        if control.mask is not None:
            visibility = 1.0 - torch.from_numpy(control.mask)
            source = torch.from_numpy(control.source).float().div(255.0)
            pixels = fun_control.masked_source(source, visibility, model.inpaint_post_norm)
            masked = self._encode_video(pixels)
        hint = fun_control.hint_from(latent, masked, visibility)
        if tuple(hint.shape[2:]) != tuple(shapes.video[2:]):
            raise H3Error(f"The H3 control latent is {tuple(hint.shape[2:])}, the clip's is {tuple(shapes.video[2:])}.")
        predictor = self.forge_objects.unet.model.predictor
        return fun_control.ControlRun(model, hint, control.strength, float(predictor.percent_to_sigma(control.start)),
                                      float(predictor.percent_to_sigma(control.end)))

    def _encode_keyframes(self, width: int, height: int) -> list[torch.Tensor]:
        images = self.keyframe_images()
        for image in images:
            if tuple(image.shape[1:3]) != (height, width):
                raise RuntimeError(f"[MiniMax H3] a keyframe is {image.shape[2]}x{image.shape[1]}, not {width}x{height}")
        return self._encode_images(images)

    @torch.inference_mode()
    def _encode_images(self, images: list[torch.Tensor]) -> list[torch.Tensor]:
        # each picture on its own, one latent frame [1, 24, 1, h/16, w/16] (ComfyUI vae.encode of one image)
        if not images:
            return []
        video_vae = self.forge_objects.vae
        # the largest picture's working memory too: with the text encoder and the DiT resident, a 1536x1024 sheet left
        # the VAE's attention to fall back to slices (session 11)
        largest = max(images, key=lambda image: image.shape[1] * image.shape[2])
        with oom_diag.phase("video_vae_encode"):
            memory_management.load_models_gpu([video_vae.patcher],
                                              memory_required=encode_memory(largest.shape[:3], video_vae.vae_dtype))
            latents = []
            for image in images:
                pixels = image.movedim(-1, 1).unsqueeze(2).mul(2.0).sub(1.0)  # [1, 3, 1, h, w] in [-1, 1]
                latent = video_vae.first_stage_model.encode(pixels.to(video_vae.device, video_vae.vae_dtype))
                latents.append(latent.float().cpu())
            return latents

    @torch.inference_mode()
    def _encode_video(self, frames) -> torch.Tensor:
        # all the frames of one video, [1, 24, 5n + 2, h/16, w/16] (ComfyUI vae.encode of the frame batch); uint8
        # frames [T, h, w, 3], or float ones in [0, 1]
        # the frames stay on the CPU and go to the GPU one temporal clip at a time (encode_temporal); Forge frees room
        # for the encoder's working memory too, not only its weights: with the DiT and the text encoder still
        # resident, a 768x1344 control clip ran out of memory (session 11)
        video_vae = self.forge_objects.vae
        pixels = torch.as_tensor(frames).movedim(-1, 0).unsqueeze(0)  # [1, 3, T, h, w]
        with oom_diag.phase("video_vae_encode"):
            memory_management.load_models_gpu([video_vae.patcher], memory_required=encode_memory(pixels.shape, video_vae.vae_dtype))
            scale = 127.5 if pixels.dtype == torch.uint8 else 0.5
            pixels = pixels.to(video_vae.vae_dtype).div(scale).sub(1.0)
            return video_vae.first_stage_model.encode(pixels, device=video_vae.device).float().cpu()

    def _encode_guide(self, guide, shapes) -> dict:
        # ComfyUI MiniMaxH3AddGuide: the frames as one clip, the audio cut to the clip's audio left after the anchor
        keyframe = {"resolved_frame_index": guide.index}
        if guide.frames is not None:
            keyframe["latent"] = self._encode_video(guide.frames)
        if guide.audio is not None:
            room = math.floor(shapes.audio[-1] - FRAME_RESCALE * guide.index)
            if room < 1:
                raise H3Error(f"H3 Guide frame {guide.index} is past the end of the clip's audio.")
            latent = self._encode_audios([torch.as_tensor(guide.audio, dtype=torch.float32)])[0]
            keyframe["audio_latent"] = latent[..., :room].clone()
        return keyframe

    def video_presentations(self) -> list[dict]:
        """The reference videos as the text encoder sees them: one frame every half second, with its time."""
        presentations = []
        for video in self.reference_videos:
            frames = torch.from_numpy(video.frames[::FPS // 2].copy()).float().div(255.0)
            presentations.append({"frames": frames, "timestamps": [i / 2.0 for i in range(frames.shape[0])],
                                  "soundtrack": video.soundtrack is not None})
        return presentations

    @torch.inference_mode()
    def _encode_audios(self, waveforms: list[torch.Tensor]) -> list[torch.Tensor]:
        # each clip on its own, normalized latents [1, 32, 2, T] at 40 latent steps a second (ComfyUI _encode_ref_audio)
        if not waveforms:
            return []
        memory_management.load_model_gpu(self.audio_vae.patcher)
        return [self.audio_vae.first_stage_model.encode(waveform.unsqueeze(0).to(self.audio_vae.device, torch.float32))
                .float().cpu() for waveform in waveforms]

    def release_generation(self) -> None:
        """Drop the decoded frames and waveform once the script has written them."""
        self.generation = None
        self.guide_latents = None
        self.capture_latents = False
        self.async_prefetch = False
        self.stage2_hook = None
        self.forge_objects.unet.model.diffusion_model.generation = None

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt: list[str]):
        raise_pending_error()
        frames = getattr(self, "frame_instruction", 0)
        if frames and self.mode == "fl2va" and not getattr(prompt, "is_negative_prompt", False):
            prompt = [add_frame_line(text, self.first_frame is not None, self.last_frame is not None, frames)
                      for text in prompt]
        images, videos = self.condition_images(), self.video_presentations()
        if self.variant == PH3_IMAGE:
            # P-H3-Image's text encoder sees the pictures at 1 MP at most; the VAE takes them at the image's area
            images = [ph3.vision_picture(image) for image in images]
        elif self.variant == H3_IMAGE:
            # MiniMax-H3-Image's sees them at a 1024 short edge; the VAE takes them within a 1024-2048 short edge
            images = [h3_image.vision_picture(image) for image in images]
        # room for the activations too: a reference video's vision tokens did not fit next to the resident DiT
        pictures = [tuple(image.shape[-3:-1]) for image in images]
        blocks = [tuple(video["frames"].shape[1:3]) for video in videos for _ in range(0, video["frames"].shape[0], 2)]
        engine = self.text_processing_engine_h3
        with oom_diag.phase("text_encode"):
            memory_management.load_models_gpu([self.forge_objects.clip.patcher],
                                              memory_required=engine.working_memory(pictures, blocks))
            # the same pictures and audio labels for the prompt and the negative prompt: they come before either text
            # a blank reference for part of the denoising: the prompt with the black picture, then without it
            blank = getattr(self, "blank_window", None) is not None and bool(images)
            states = engine(prompt, images=images, audios=len(self.reference_audios), videos=videos, plain_too=blank)
        if states and not getattr(prompt, "is_negative_prompt", False):
            self.positive_states = states[0].detach()
        return states

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        token_count = len(self.text_processing_engine_h3.tokenize(prompt))
        return token_count, max(999, token_count)

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor):
        # Forge's img2img init hands over the input image, already resized to the output; as Wan's start_image it
        # becomes the first keyframe, and the placeholder latent is replaced by the packed one before sampling. On a
        # Ref2VA checkpoint the script already took the original picture as <Picture 1>
        raise_pending_error()
        if self.mode == "fl2va":
            self.first_frame = x[:1].float().mul(0.5).add(0.5).clamp(0.0, 1.0).movedim(1, -1).cpu()
        return torch.zeros((1, 1, 1, 1), device=x.device)

    def _redo_sound(self, frames: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        """Better sound (better_sound.py): the clip's audio latent redone by the DiT without this generation's LoRAs,
        watching the decoded frames [3, T, H, W] shrunk to a small size. Any failure keeps the audio as it was."""
        from . import better_sound
        try:
            return better_sound.redo_with_engine(self, frames, audio)
        except Exception as e:  # noqa: BLE001 - the clip is made; its first sound is still good
            print(f"[MiniMax H3] Better sound failed, the clip keeps the sound it was made with: {e}")
            return audio

    def _steppe_decode(self, video: torch.Tensor) -> torch.Tensor:
        """A MiniMax-H3-Image still's latent [1, 24, 1, h, w] translated to the FLUX.2 VAE's latent by Steppe and decoded
        by Forge's FLUX.2 VAE: frames [3, 1, H, W] in [0, 1]."""
        from . import steppe

        translator = self.steppe.model
        memory_management.load_models_gpu([self.steppe], memory_required=steppe.translate_memory(
            video.shape, translator.dtype, translator.config.width, translator.config.mlp_hidden))
        latents = steppe.translate(translator, video)
        if not finite(latents):
            raise H3Error("The Steppe translator produced NaN or Inf values: deselect the Steppe translator and the "
                          "FLUX.2 VAE to decode with the MiniMax-H3-Image VAE.")
        pixels = self.steppe_vae.decode(latents)  # [1, H, W, 3] in [0, 1], tiled if VRAM runs short
        if not finite(pixels):
            raise H3Error("The FLUX.2 VAE produced NaN or Inf values: the picture would come out black. Start Forge Neo "
                          "with --fp32-vae.")
        return pixels[0].float().movedim(-1, 0)[:, None]

    def decode_first_stage(self, x: torch.Tensor):
        # Intentionally omit @torch.inference_mode(): Stage-2 sampling & ModelPatcher moves inside stage2_hook
        # break under inference_mode (zombie Parameter version counters). Enter inference_mode only after it returns.
        generation = getattr(self, "generation", None)
        if generation is not None and generation.shapes.video[2] > 1 and progress.is_interrupted():
            self.stage2_hook = None
            generation.frames = None
            return torch.zeros((1, 3, 1, 1), device=self.forge_objects.vae.device)
        hook = getattr(self, "stage2_hook", None)
        if hook is not None:
            self.stage2_hook = None
            x = hook(self, x)
            if x is None:
                return torch.zeros((1, 3, 1, 1), device=self.forge_objects.vae.device)
        with torch.inference_mode():
            generation = self.generation
            if generation is None or x.shape[-1] != math.prod(generation.shapes.video[1:]) + math.prod(generation.shapes.audio[1:]):
                raise RuntimeError("[MiniMax H3] the latent does not belong to the current H3 generation")
            if not finite(x[:1]):
                raise H3Error("H3 sampling produced NaN or Inf values: the video would come out black or as noise. Try "
                              "another sampler, scheduler or attention option.")
            video, audio = generation.shapes.unpack(x[:1].float())
            pin_v = getattr(generation, "pinned_video", None)
            mask_v = getattr(generation, "video_denoise_mask", None)
            if pin_v is not None and mask_v is not None:
                mv = mask_v.to(device=video.device, dtype=torch.float32)
                video = torch.where(mv <= 1e-4, pin_v.to(device=video.device, dtype=video.dtype), video)
            # the sampler carries the audio scaled onto the video schedule (ComfyUI MiniMaxH3.process_latent_out)
            pinned = getattr(generation, "pinned_audio", None)
            mask_a = getattr(generation, "audio_denoise_mask", None)
            if pinned is not None and mask_a is not None and bool((mask_a > 0).any()):
                ma = mask_a.to(device=audio.device, dtype=torch.float32)
                audio = torch.where(ma > 0, audio / generation.audio_scale, pinned.to(device=audio.device, dtype=torch.float32))
            elif pinned is not None:
                audio = pinned.to(device=audio.device, dtype=torch.float32)
            else:
                audio = audio / generation.audio_scale
            capture = bool(getattr(self, "capture_latents", False))
            skip_capture = bool(getattr(generation, "skip_latent_capture", False))
            if capture:
                override_video = getattr(generation, "captured_video_latent", None)
                if skip_capture:
                    generation.video_latent = None
                elif override_video is not None:
                    generation.video_latent = override_video.detach().cpu().float()
                else:
                    generation.video_latent = video.detach().cpu().float()
                generation.audio_latent = None

            cl = getattr(generation, "circular_loop", None)
            use_cl_audio = cl is not None and cl.core_a > 0 and generation.shapes.video[2] > 1

            def _run_audio_decode(audio_latent):
                audio_wrapped, pad_a = (
                    circular_loop.wrap_audio_for_loop_decode(audio_latent, cl)
                    if use_cl_audio
                    else (audio_latent, 0)
                )

                def _decode_audio_inner():
                    with oom_diag.phase("audio_vae_decode"):
                        audio_in = oom_recovery.move_for_current_mode(
                            audio_wrapped, self.audio_vae.device, torch.float32
                        )
                        return self.audio_vae.first_stage_model.decode(audio_in)

                with oom_recovery.match_inference_mode(self.audio_vae):
                    waveform = oom_recovery.run_vae_decode(
                        "audio_vae_decode",
                        self.audio_vae.patcher,
                        AUDIO_DECODE_MEMORY,
                        _decode_audio_inner,
                        allow_tile_cap=False,
                        mm=memory_management,
                    )
                wav_cpu = waveform[0].float().cpu()
                if use_cl_audio:
                    wav_cpu = circular_loop.crop_decoded_loop_audio(wav_cpu, cl, pad_a, audio_wrapped.shape[-1])
                return wav_cpu

            if getattr(generation, "skip_video_decode", False):
                generation.frames = None
                has_audio_stream = (
                    generation.shapes.video[2] > 1
                    and len(generation.shapes.audio) >= 4
                    and generation.shapes.audio[-1] > 0
                )
                if has_audio_stream:
                    if capture and not skip_capture:
                        generation.audio_latent = audio.detach().cpu().float()
                    if getattr(generation, "skip_audio_decode", False) or self.audio_vae is None:
                        generation.waveform = None
                    else:
                        generation.waveform = _run_audio_decode(audio)
                elif getattr(generation, "skip_audio_decode", False):
                    generation.waveform = None
                return torch.zeros((1, 3, 64, 64), dtype=torch.float32)

            hold_map = getattr(generation, "hold_map", None)
            fps_mult = max(1, int(getattr(generation, "output_fps_multiplier", 1) or 1))
            starts = None
            if hold_map and generation.shapes.video[2] > 1:
                from ..temporal_desmear import hold_map_frame_indices

                starts = hold_map_frame_indices(hold_map, multiplier=fps_mult)
                if not starts:
                    raise H3Error("Temporal De-Smear hold map expects 0 frames, but VAE decoded 0.")

            video_vae = self.forge_objects.vae
            sliced_in_vae = False
            use_cl_video = cl is not None and generation.shapes.video[2] > 1 and self.steppe is None and starts is None
            if self.steppe is not None and generation.shapes.video[2] == 1:
                frames = self._steppe_decode(video)
            else:
                decode_shapes = cl.padded_shapes if use_cl_video else generation.shapes
                decode_video_latent = circular_loop.wrap_video_for_loop_decode(video, cl) if use_cl_video else video
                is_sol = isinstance(video_vae.first_stage_model, sol_vae.SolVideoVAE)
                if is_sol:
                    # Sol-H3-VAE decodes the whole clip at once, not in 256-pixel tiles
                    base_mem = max(
                        still_decode_memory(decode_shapes),
                        video_vae.first_stage_model.decode_memory(decode_shapes.video, video_vae.vae_dtype),
                    )
                elif generation.shapes.video[2] == 1:
                    # a still decodes at once: room for its activations too (aoleg's fork, 8d405a3)
                    base_mem = still_decode_memory(decode_shapes)
                else:
                    base_mem = video_decode_memory(decode_shapes)

                pass_keep = bool(starts) and _accepts_keep_frame_indices(video_vae.first_stage_model.decode)
                if pass_keep:
                    shape_fn = getattr(video_vae.first_stage_model, "decode_output_shape", None)
                    if callable(shape_fn):
                        expected_t = int(shape_fn(decode_video_latent.shape)[2])
                        if starts[-1] >= expected_t:
                            raise H3Error(
                                f"Temporal De-Smear hold map expects {starts[-1] + 1} frames, "
                                f"but VAE decoded {expected_t}."
                            )

                def _decode_video():
                    with oom_diag.phase("video_vae_decode"):
                        video_in = oom_recovery.move_for_current_mode(
                            decode_video_latent, video_vae.device, video_vae.vae_dtype
                        )
                        if pass_keep:
                            return video_vae.first_stage_model.decode(video_in, keep_frame_indices=starts)
                        return video_vae.first_stage_model.decode(video_in)  # [1, 3, T, H, W] in [0, 1]

                with oom_recovery.match_inference_mode(video_vae):
                    pixels = oom_recovery.run_vae_decode(
                        "video_vae_decode",
                        video_vae.patcher,
                        base_mem,
                        _decode_video,
                        allow_tile_cap=not is_sol,
                        mm=memory_management,
                    )
                if not finite(pixels):
                    advice = " Start Forge Neo with --fp32-vae." if video_vae.vae_dtype != torch.float32 else ""
                    raise H3Error(f"The H3 video VAE produced NaN or Inf values: the video would come out black.{advice}")
                frames = pixels[0].float()
                if use_cl_video:
                    frames = circular_loop.crop_decoded_loop_video(frames, cl)
                sliced_in_vae = pass_keep

            if starts is not None:
                if sliced_in_vae:
                    if frames.shape[1] != len(starts):
                        raise H3Error(
                            f"Temporal De-Smear hold map expects {len(starts)} frames, "
                            f"but VAE decoded {frames.shape[1]}."
                        )
                else:
                    if starts[-1] >= frames.shape[1]:
                        raise H3Error(
                            f"Temporal De-Smear hold map expects {starts[-1] + 1} frames, "
                            f"but VAE decoded {frames.shape[1]}."
                        )
                    frames = frames[:, starts].contiguous()
            elif fps_mult > 1 and generation.shapes.video[2] > 1:
                frames = frames.repeat_interleave(fps_mult, dim=1).contiguous()
            if generation.shapes.video[2] == 1:
                # on the VAE's device: a 16 MP still is two small matrix products there
                frames = self.still_frames(frames)
            generation.frames = frames.cpu().movedim(1, 0)

            # a single-frame still has no soundtrack to write
            if generation.shapes.video[2] > 1 and self.audio_vae is not None:
                if getattr(self, "better_sound", False):
                    audio = self._redo_sound(frames, audio)
                if capture and not skip_capture:
                    generation.audio_latent = audio.detach().cpu().float()

                if not getattr(generation, "skip_audio_decode", False):
                    generation.waveform = _run_audio_decode(audio)
                else:
                    generation.waveform = None

            return generation.frames[:1].mul(2.0).sub(1.0)
