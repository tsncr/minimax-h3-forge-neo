"""Native circular-padding loop sampling and wrapped VAE decode for MiniMax H3.

Inspired by pxl-pshr/ComfyUI-MiniMaxH3-Loop. Works with both FL2VA (T2V) and
Ref2VA (<Picture 1>) via the existing Start anchor = None, End anchor = Loop
selection without changing Panel.inputs.

H3's video VAE maps F = 17*K + 5 pixel frames to T_lat = 5*K + 2 latent tokens.
The seamless loop core has length L_v = 5*K video latents (L_frames = 17*K pixel
frames) and L_a = round(17*K * 5 / 3) audio latents. Exact integer audio loop
lengths occur when K % 3 == 0 (frames = 56, 107, 158, 209, 260, 311).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from ..contracts import FPS, SAMPLE_RATE
from .streams import AUDIO_LATENTS_PER_SECOND, StreamShapes

CIRCULAR_LOOP_VIEWS_SETTING = "h3_circular_loop_views"
CIRCULAR_LOOP_VIEWS_CHOICES = ("1 (Fast + Rotate)", "2 (Clean Audio, ~1.8x)")
DEFAULT_CIRCULAR_LOOP_VIEWS = CIRCULAR_LOOP_VIEWS_CHOICES[0]

MIN_CIRCULAR_LOOP_FRAMES = 22  # K = 1
MAX_CIRCULAR_LOOP_FRAMES = 328  # K = 19; pad_clips=1 adds 34f -> 362 == H3 MAX_FRAMES
EXACT_AUDIO_LOOP_FRAMES = (56, 107, 158, 209, 260, 311)  # K = 3, 6, 9, 12, 15, 18

_LATENTS_PER_CLIP = 5
_FRAMES_PER_CLIP = 17
_TAIL_VIDEO_TOKENS = 2
_SEED_MASK = 0x7FFFFFFFFFFFFFFF


def circular_loop_views() -> int:
    """Return 2 when Forge Settings selects 2-view clean audio, else 1."""
    try:
        from modules import shared

        val = str(getattr(shared.opts, CIRCULAR_LOOP_VIEWS_SETTING, DEFAULT_CIRCULAR_LOOP_VIEWS) or "")
    except Exception:
        val = DEFAULT_CIRCULAR_LOOP_VIEWS
    return 2 if val.strip().startswith("2") else 1


def loop_core_clips(frames: int) -> int:
    """Return K >= 1 such that the loop core spans 17*K frames (from F = 17*K + 5)."""
    f = int(frames)
    if f < MIN_CIRCULAR_LOOP_FRAMES:
        raise ValueError(f"Circular loop needs at least {MIN_CIRCULAR_LOOP_FRAMES} frames; got {f}.")
    return (f - 5) // _FRAMES_PER_CLIP


def loop_core_frames(frames: int) -> int:
    """Return the exact decoded loop length in pixel frames (17*K)."""
    return _FRAMES_PER_CLIP * loop_core_clips(frames)


def is_exact_audio_loop_frames(frames: int) -> bool:
    """True when frames sits on the 17k+5 grid with K divisible by 3 (integer audio loop length)."""
    f = int(frames)
    return f >= MIN_CIRCULAR_LOOP_FRAMES and (f - 5) % _FRAMES_PER_CLIP == 0 and ((f - 5) // _FRAMES_PER_CLIP) % 3 == 0


def build_padded_shapes(shapes: StreamShapes, pad_clips: int = 1) -> StreamShapes:
    """Return StreamShapes extended by `pad_clips` wrapped clips (17f / 5 video latents) on each side."""
    if pad_clips < 1:
        raise ValueError(f"pad_clips must be >= 1; got {pad_clips}.")
    t_lat = int(shapes.video[2])
    k = (t_lat - _TAIL_VIDEO_TOKENS) // _LATENTS_PER_CLIP
    if k < 1 or t_lat != _LATENTS_PER_CLIP * k + _TAIL_VIDEO_TOKENS:
        raise ValueError(f"Circular loop expects video latent length 5*K + 2 with K >= 1; got {t_lat}.")
    padded_v_t = _LATENTS_PER_CLIP * (k + 2 * pad_clips) + _TAIL_VIDEO_TOKENS
    has_audio = len(shapes.audio) >= 4 and int(shapes.audio[-1]) > 0
    if has_audio:
        padded_frames = _FRAMES_PER_CLIP * (k + 2 * pad_clips) + 5
        padded_a_t = round(padded_frames / float(FPS) * AUDIO_LATENTS_PER_SECOND)
    else:
        padded_a_t = 0
    return StreamShapes(
        video=(shapes.video[0], shapes.video[1], padded_v_t, shapes.video[3], shapes.video[4]),
        audio=(shapes.audio[0], shapes.audio[1], shapes.audio[2], padded_a_t),
    )


@dataclass
class CircularLoopState:
    orig_shapes: StreamShapes
    padded_shapes: StreamShapes
    core_clips: int
    core_v: int
    core_frames: int
    core_a: int
    pad_clips: int = 1
    pad_v: int = _LATENTS_PER_CLIP
    pad_a_left: int = 0
    pad_a_right: int = 0
    views: int = 1
    rotate: bool = True
    seed: int = 0
    step_idx: int = -1
    last_sigma: float | None = None
    prev_v_vel: dict[int, torch.Tensor] = field(default_factory=dict)
    prev_a_vel: dict[int, torch.Tensor] = field(default_factory=dict)

    def snapshot(self) -> dict:
        """Capture state before a DiT step so OOM retries are idempotent."""
        return {
            "step_idx": self.step_idx,
            "last_sigma": self.last_sigma,
            "prev_v_vel": dict(self.prev_v_vel),
            "prev_a_vel": dict(self.prev_a_vel),
        }

    def restore(self, snap: dict) -> None:
        """Restore state captured by snapshot()."""
        self.step_idx = snap["step_idx"]
        self.last_sigma = snap["last_sigma"]
        self.prev_v_vel = dict(snap["prev_v_vel"])
        self.prev_a_vel = dict(snap["prev_a_vel"])

    def advance_if_new_sigma(self, sigma_v: float, item_idx: int) -> int:
        """Advance step_idx once per distinct sigma (skipping CFG extra batch items at the same sigma)."""
        if item_idx == 0 and (self.last_sigma is None or abs(float(sigma_v) - self.last_sigma) > 1e-6):
            self.step_idx += 1
            self.last_sigma = float(sigma_v)
        return max(0, self.step_idx)


def create_state(
    shapes: StreamShapes,
    *,
    seed: int = 0,
    views: int = 1,
    pad_clips: int = 1,
) -> CircularLoopState:
    """Create CircularLoopState from the target unpadded StreamShapes."""
    padded_shapes = build_padded_shapes(shapes, pad_clips=pad_clips)
    core_clips = (int(shapes.video[2]) - _TAIL_VIDEO_TOKENS) // _LATENTS_PER_CLIP
    core_v = _LATENTS_PER_CLIP * core_clips
    core_frames = _FRAMES_PER_CLIP * core_clips
    has_audio = len(shapes.audio) >= 4 and int(shapes.audio[-1]) > 0
    if has_audio:
        core_a = round(core_frames * 5 / 3)
        pad_a_left = round(_FRAMES_PER_CLIP * pad_clips * 5 / 3)
        pad_a_right = int(padded_shapes.audio[-1]) - pad_a_left - core_a
    else:
        core_a = 0
        pad_a_left = 0
        pad_a_right = 0
    views_norm = 2 if int(views) >= 2 else 1
    return CircularLoopState(
        orig_shapes=shapes,
        padded_shapes=padded_shapes,
        core_clips=core_clips,
        core_v=core_v,
        core_frames=core_frames,
        core_a=core_a,
        pad_clips=pad_clips,
        pad_v=_LATENTS_PER_CLIP * pad_clips,
        pad_a_left=pad_a_left,
        pad_a_right=pad_a_right,
        views=views_norm,
        rotate=(views_norm == 1),
        seed=int(seed),
    )


def _wrap_pad_dim(x: torch.Tensor, pad_left: int, pad_right: int, dim: int) -> torch.Tensor:
    """Circularly pad `x` along `dim` using modular indexing (handles pad > core_len for short K=1 clips)."""
    core_len = int(x.shape[dim])
    idx = torch.arange(-pad_left, core_len + pad_right, device=x.device, dtype=torch.long) % core_len
    return x.index_select(dim, idx)


def _wrap_slice_dim(x: torch.Tensor, start: int, length: int, dim: int) -> torch.Tensor:
    """Extract `length` wrapped elements from `x` along `dim` starting at `start`."""
    core_len = int(x.shape[dim])
    idx = torch.arange(start, start + length, device=x.device, dtype=torch.long) % core_len
    return x.index_select(dim, idx)


def _deterministic_randn(shape: tuple[int, ...], *, device: torch.device, dtype: torch.dtype, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & _SEED_MASK)
    return torch.randn(shape, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)


def _replace_dim_slice(
    tensor: torch.Tensor,
    replacement: torch.Tensor,
    start: int,
    stop: int,
    dim: int,
) -> None:
    """Write `replacement` into `tensor[..., start:stop, ...]` along `dim`."""
    sl = [slice(None)] * tensor.ndim
    sl[dim] = slice(start, stop)
    tensor[tuple(sl)] = replacement


def _slice_dim(tensor: torch.Tensor, start: int, stop: int, dim: int) -> torch.Tensor:
    sl = [slice(None)] * tensor.ndim
    sl[dim] = slice(start, stop)
    return tensor[tuple(sl)]


def _pad_with_fresh_noise(
    core: torch.Tensor,
    prev_vel_core: torch.Tensor | None,
    sigma: float,
    pad_left: int,
    pad_right: int,
    dim: int,
    *,
    seed: int,
) -> torch.Tensor:
    """Circularly pad `core` while refreshing noise ONLY inside the padded wrap regions.

    Under rectified flow x_t = (1 - sigma) * x_0 + sigma * eps with velocity v = eps - x_0,
    we estimate x_0 = x_t - sigma * v_prev (or 0 at sigma >= 0.999 / step 0) and re-noise
    the left and right padding regions independently so distilled 8-step PDD / FastH3 models
    never see correlated wrap-duplicated noise.
    """
    sig = float(sigma)
    padded = _wrap_pad_dim(core, pad_left, pad_right, dim).clone()
    core_len = int(core.shape[dim])
    if prev_vel_core is not None and sig < 0.999:
        x0_est = core.float() - sig * prev_vel_core.to(device=core.device, dtype=torch.float32)
    else:
        x0_est = torch.zeros_like(core, dtype=torch.float32)
    x0_pad = _wrap_pad_dim(x0_est, pad_left, pad_right, dim)

    if pad_left > 0:
        x0_left = _slice_dim(x0_pad, 0, pad_left, dim)
        eps_left = _deterministic_randn(
            tuple(x0_left.shape), device=core.device, dtype=torch.float32, seed=seed * 3 + 1
        )
        left_val = ((1.0 - sig) * x0_left + sig * eps_left).to(dtype=core.dtype)
        _replace_dim_slice(padded, left_val, 0, pad_left, dim)

    if pad_right > 0:
        r_start = pad_left + core_len
        r_stop = r_start + pad_right
        x0_right = _slice_dim(x0_pad, r_start, r_stop, dim)
        eps_right = _deterministic_randn(
            tuple(x0_right.shape), device=core.device, dtype=torch.float32, seed=seed * 3 + 2
        )
        right_val = ((1.0 - sig) * x0_right + sig * eps_right).to(dtype=core.dtype)
        _replace_dim_slice(padded, right_val, r_start, r_stop, dim)

    return padded


def run_circular_step(
    call_dit,
    video: torch.Tensor,
    audio_in: torch.Tensor,
    *,
    sigma_v: float,
    sigma_a: float,
    item_idx: int,
    state: CircularLoopState,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute one denoising call with circular wrap padding and fresh padding noise.

    `audio_in` must already be in the audio stream's own unscaled space (with true `sigma_a`).
    """
    step_idx = state.advance_if_new_sigma(sigma_v, item_idx)
    v_core = video[:, :, :state.core_v]
    has_audio = state.core_a > 0 and audio_in.numel() > 0
    a_core = audio_in[..., :state.core_a] if has_audio else audio_in

    prev_v = state.prev_v_vel.get(item_idx)
    prev_a = state.prev_a_vel.get(item_idx)

    def _eval_view(shift_clips: int, view_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        shift_v = (shift_clips * _LATENTS_PER_CLIP) % state.core_v
        shift_a = round(shift_clips * _FRAMES_PER_CLIP * 5 / 3) % state.core_a if has_audio else 0

        v_c = torch.roll(v_core, shifts=-shift_v, dims=2) if shift_v else v_core
        prev_v_c = (
            (torch.roll(prev_v, shifts=-shift_v, dims=2) if shift_v else prev_v)
            if prev_v is not None
            else None
        )
        view_seed = state.seed + step_idx * 9973 + view_idx * 131 + item_idx * 17
        v_pad = _pad_with_fresh_noise(
            v_c,
            prev_v_c,
            sigma_v,
            state.pad_v,
            state.pad_v + _TAIL_VIDEO_TOKENS,
            dim=2,
            seed=view_seed * 2,
        )

        if has_audio:
            a_c = torch.roll(a_core, shifts=-shift_a, dims=-1) if shift_a else a_core
            prev_a_c = (
                (torch.roll(prev_a, shifts=-shift_a, dims=-1) if shift_a else prev_a)
                if prev_a is not None
                else None
            )
            a_pad = _pad_with_fresh_noise(
                a_c,
                prev_a_c,
                sigma_a,
                state.pad_a_left,
                state.pad_a_right,
                dim=-1,
                seed=view_seed * 2 + 1,
            )
        else:
            a_pad = audio_in

        v_out_pad, a_out_pad = call_dit(v_pad, a_pad)
        v_out_c = v_out_pad[:, :, state.pad_v : state.pad_v + state.core_v]
        v_un = torch.roll(v_out_c, shifts=shift_v, dims=2) if shift_v else v_out_c

        if has_audio:
            a_out_c = a_out_pad[..., state.pad_a_left : state.pad_a_left + state.core_a]
            a_un = torch.roll(a_out_c, shifts=shift_a, dims=-1) if shift_a else a_out_c
        else:
            a_un = a_out_pad
        return v_un, a_un

    if state.views >= 2 and state.core_clips >= 2:
        v_vel_core, a_vel_1 = _eval_view(0, 0)
        _, a_vel_2 = _eval_view(state.core_clips // 2, 1)
        if has_audio:
            length = state.core_a
            t = torch.arange(length, device=a_vel_1.device, dtype=torch.float32)
            # w1(0) = 0 (pure View 2 at wrap seam), w1(L/2) = 1 (pure View 1 at midpoint).
            w1 = (0.5 - 0.5 * torch.cos(2.0 * math.pi * t / float(length))).to(dtype=a_vel_1.dtype)
            w1 = w1.view(1, 1, 1, length)
            a_vel_core = w1 * a_vel_1 + (1.0 - w1) * a_vel_2
        else:
            a_vel_core = a_vel_1
    else:
        shift_clips = (step_idx % state.core_clips) if state.rotate else 0
        v_vel_core, a_vel_core = _eval_view(shift_clips, 0)

    state.prev_v_vel[item_idx] = v_vel_core.detach().cpu().float()
    if has_audio:
        state.prev_a_vel[item_idx] = a_vel_core.detach().cpu().float()

    extra_v = int(video.shape[2]) - state.core_v
    if extra_v > 0:
        v_out = torch.cat([v_vel_core, _wrap_slice_dim(v_vel_core, 0, extra_v, dim=2)], dim=2)
    else:
        v_out = v_vel_core

    if has_audio:
        extra_a = int(audio_in.shape[-1]) - state.core_a
        if extra_a > 0:
            a_out = torch.cat([a_vel_core, _wrap_slice_dim(a_vel_core, 0, extra_a, dim=-1)], dim=-1)
        else:
            a_out = a_vel_core
    else:
        a_out = audio_in.new_empty(audio_in.shape)

    return v_out, a_out


def wrap_video_for_loop_decode(video: torch.Tensor, state: CircularLoopState) -> torch.Tensor:
    """Wrap video core latent [1, 24, 5*K+2, H, W] to 5*(K+2)+2 tokens for seamless VAE decode."""
    v_core = video[:, :, :state.core_v]
    return _wrap_pad_dim(v_core, state.pad_v, state.pad_v + _TAIL_VIDEO_TOKENS, dim=2)


def crop_decoded_loop_video(frames: torch.Tensor, state: CircularLoopState) -> torch.Tensor:
    """Crop wrapped decoded video [3, T_dec, H, W] back to exact 17*K seamless looping frames."""
    start = _FRAMES_PER_CLIP * state.pad_clips
    end = start + state.core_frames
    return frames[:, start:end].contiguous()


def wrap_audio_for_loop_decode(audio: torch.Tensor, state: CircularLoopState) -> tuple[torch.Tensor, int]:
    """Wrap audio core latent [1, 32, 2, T_a] on both ends for click-free BigVGAN decode."""
    a_core = audio[..., :state.core_a]
    pad_a = max(1, state.pad_a_left)
    return _wrap_pad_dim(a_core, pad_a, pad_a, dim=-1), pad_a


def crop_decoded_loop_audio(
    waveform: torch.Tensor,
    state: CircularLoopState,
    pad_a: int,
    wrapped_tokens: int,
) -> torch.Tensor:
    """Crop wrapped decoded stereo waveform [2, L_dec] to exact round(17*K / 24 * 32000) samples."""
    hop = max(1, int(waveform.shape[-1]) // max(1, int(wrapped_tokens)))
    target_samples = round(state.core_frames / float(FPS) * SAMPLE_RATE)
    start = int(pad_a) * hop
    end = start + target_samples
    if end <= waveform.shape[-1]:
        return waveform[:, start:end].contiguous()
    tail = waveform[:, start:]
    need = end - int(waveform.shape[-1])
    wrap = waveform[:, start : start + need]
    if wrap.shape[-1] < need:
        pad = need - int(wrap.shape[-1])
        idx = torch.arange(start, start + need, device=waveform.device, dtype=torch.long) % max(1, int(waveform.shape[-1]) - start) + start
        wrap = waveform.index_select(-1, idx)
        del pad
    return torch.cat([tail, wrap], dim=-1).contiguous()
