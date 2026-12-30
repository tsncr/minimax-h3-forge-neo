"""The packed latent of an H3 generation: video [1, 24, T, H/16, W/16] and audio [1, 32, 2, T40] in one tensor.

Forge's sampler works on one tensor; ComfyUI packs the two streams the same way (comfy.utils.pack_latents).
"""

import math
from dataclasses import dataclass, field

import torch

from .video_vae import latent_frames

FPS = 24
AUDIO_LATENTS_PER_SECOND = 40
SPATIAL = 16


@dataclass(frozen=True)
class StreamShapes:
    video: tuple[int, ...]
    audio: tuple[int, ...]

    @property
    def video_size(self) -> int:
        return math.prod(self.video[1:])

    def pack(self, video: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        # [B, 1, 1, N]: Forge's sampler reads the latent's dims 2 and 3 as an (H, W) area, so it must be 4D
        flat = torch.cat([video.reshape(video.shape[0], -1), audio.reshape(audio.shape[0], -1)], dim=-1)
        return flat.reshape(flat.shape[0], 1, 1, -1)

    def unpack(self, packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = packed.shape[0]
        flat = packed.reshape(b, -1)
        n = self.video_size
        return flat[:, :n].reshape(b, *self.video[1:]), flat[:, n:].reshape(b, *self.audio[1:])


def text_token_tags(text_len: int, spans) -> torch.Tensor | None:
    """adaLN modality tag of every prompt token: 1 for text, 0 inside the vision blocks; None without images."""
    if not spans:
        return None
    tags = torch.ones(text_len, dtype=torch.long)
    for start, stop in spans:
        tags[start:min(stop, text_len)] = 0
    return tags


def preview_frame(packed: torch.Tensor, shapes: StreamShapes | None) -> torch.Tensor:
    """The middle video frame [1, 24, H/16, W/16] of a packed latent, for Forge's RGB live preview; anything that is
    not the current generation's packed latent comes back unchanged."""
    if shapes is None or packed.shape[-1] != shapes.video_size + math.prod(shapes.audio[1:]):
        return packed
    video, _ = shapes.unpack(packed[:1])
    return video[:, :, video.shape[2] // 2]


def stream_shapes(frames: int, width: int, height: int, audio: bool = True) -> StreamShapes:
    """audio=False for MiniMax-H3-Image, which has no audio stream: its audio latent is empty."""
    audio_t = round(frames / FPS * AUDIO_LATENTS_PER_SECOND) if audio else 0
    return StreamShapes(video=(1, 24, latent_frames(frames), height // SPATIAL, width // SPATIAL), audio=(1, 32, 2, audio_t))


@dataclass
class Generation:
    """What the transformer and the decoder need for the current request; set by prepare()."""
    shapes: StreamShapes
    seed: int
    audio_scale: float
    # FL2VA keyframes: {"resolved_frame_index": pixel frame, "latent": [1, 24, 1, H/16, W/16]}, first frame first
    keyframes: list = field(default_factory=list)
    # Ref2VA reference pictures: {"kind": "image", "latent_h", "latent_w", "latent": [1, 24, 1, h, w]}, each at its own
    # size, in "<Picture i>" order
    refs: list = field(default_factory=list)
    # vision block token ranges of the prompt, which the DiT tags as video modality
    vision_spans: list = field(default_factory=list)
    # a MiniMax-H3-Image blank reference for part of the denoising: (sigma_from, sigma_to); the conditioning then
    # carries the prompt with the black picture and without it (blank_reference.py). None when the references, if any,
    # apply to every step
    blank: tuple[float, float] | None = None
    # H3's sparse attention for this request (native/sparse.py), when Sparse Attention Integrated is on
    sparse: object | None = None
    # Veda learned sparse attention for this request (native/veda/bridge.py), when Attention is set to Veda
    veda: object | None = None
    # Native circular-padding loop state (native/circular_loop.py), when Start=None and End=Loop
    circular_loop: object | None = None
    # Clean Stage-1 audio latent pinned during 2-stage video refine (unscaled, audio_denoise_mask = 0)
    pinned_audio: torch.Tensor | None = None
    # Clean frozen video tokens pinned during masked Temporal De-Smear Pass-2 repair (video_denoise_mask = 0)
    pinned_video: torch.Tensor | None = None
    video_denoise_mask: torch.Tensor | None = None
    # Optional slice-aware audio denoise mask [1, 1, 2, T_a] (0 = pinned, 1 = generated)
    audio_denoise_mask: torch.Tensor | None = None
    # Per-frame dilation hold map applied after video VAE decode to recover exact 24 fps frame count
    hold_map: list[int] | None = None
    # Output frame rate multiplier applied during video decode (1 = 24 fps, 2 = 48 fps De-Smear)
    output_fps_multiplier: int = 1
    # Optional override latent captured for .h3cont/.h3full saves when the decoded latent is temporally dilated
    captured_video_latent: torch.Tensor | None = None
    skip_latent_capture: bool = False
    skip_video_decode: bool = False
    skip_audio_decode: bool = False
    async_prefetch: bool = False
    # Full outer sigma schedule passed to PDD/Veda when running 1-step MultiDiffusion Euler sub-calls
    sample_sigmas_override: torch.Tensor | None = None
    # the Fun ControlNet runs of this request (fun_control.ControlRun), when the H3 panel's Control has a model and a video
    controls: list = field(default_factory=list)
    # MiniMax-H3-Image with the pDMD LoRA: each step weighs the output heads by the share of their grid interval it
    # covers (dit.overlap_plan), as Wan2GP samples it; off, the heads between the grid points nearest the step's ends
    head_overlap: bool = False
    frames: torch.Tensor | None = None    # [T, 3, H, W] float in [0, 1], after decoding
    waveform: torch.Tensor | None = None  # [2, samples] float in [-1, 1], after decoding
    # Raw unpacked latents captured before decode when clean-latent continuation is active (engine.capture_latents)
    video_latent: torch.Tensor | None = None
    audio_latent: torch.Tensor | None = None
