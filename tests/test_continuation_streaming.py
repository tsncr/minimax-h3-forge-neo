"""Tests for Wave 2 streaming continuation export, bit-exact overlap blending, and throttled .h3full checkpoints."""

from __future__ import annotations

import json
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from forge_h3 import continuation_runner, extend, media
from forge_h3.contracts import FPS, SAMPLE_RATE, GenerationRequest


@contextmanager
def _patch_loop_env(fake_shared=None):
    fake_rng = SimpleNamespace(
        ImageRNG=lambda shape, seeds, **kw: SimpleNamespace(
            next=lambda: torch.zeros(1, *shape)
        )
    )
    if fake_shared is None:
        fake_shared = SimpleNamespace(
            state=SimpleNamespace(interrupted=False, skipped=False),
            opts=SimpleNamespace(h3_relative_paths=True),
        )
    fake_patches = SimpleNamespace(begin_sampling=lambda: None, end_sampling=lambda: None)
    fake_modules = SimpleNamespace(rng=fake_rng, shared=fake_shared)
    sys_mods = {
        "modules": fake_modules,
        "modules.rng": fake_rng,
        "modules.shared": fake_shared,
        "forge_h3.native.patches": fake_patches,
    }
    with mock.patch.dict("sys.modules", sys_mods):
        yield fake_shared


def _stream_shapes(frames: int, width: int, height: int, audio: bool = True):
    audio_t = round(frames / FPS * 40) if audio else 0
    video = (1, 24, extend.latent_frames(frames), height // 16, width // 16)
    return SimpleNamespace(
        video=video,
        audio=(1, 32, 2, audio_t),
        video_size=video[1] * video[2] * video[3] * video[4],
    )


class _FakeGeneration:
    def __init__(self, shapes, seed: int, audio_scale: float = 4.0):
        self.shapes = shapes
        self.seed = seed
        self.audio_scale = audio_scale
        self.frames = None
        self.waveform = None
        self.video_latent = None
        self.audio_latent = None
        self.pinned_audio = None


def _make_window_frames(seed: int, count: int, height: int, width: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(count, height, width, 3), dtype=np.uint8)


def _make_window_audio(seed: int, count: int, *, fps: int = FPS) -> np.ndarray:
    n_samples = round(count / float(fps) * SAMPLE_RATE)
    t = np.arange(n_samples, dtype=np.float32) / float(SAMPLE_RATE)
    freq = 220.0 + 55.0 * (seed % 7)
    left = (np.sin(2.0 * np.pi * freq * t) * 0.25).astype(np.float32)
    right = (np.cos(2.0 * np.pi * (freq * 1.25) * t) * 0.25).astype(np.float32)
    return np.stack([left, right], axis=0)


def _uint8_to_float_nchw(frames_uint8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(frames_uint8).permute(0, 3, 1, 2).float() / 255.0


def _ffprobe(path: str | Path) -> dict:
    out = subprocess.check_output(
        [
            shutil.which("ffprobe"),
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ]
    )
    return json.loads(out)


class _FakeEngine:
    def __init__(
        self,
        *,
        frames_per_window: int,
        width: int,
        height: int,
        window_frames_list: list[np.ndarray],
        window_audios_list: list[np.ndarray | None] | None = None,
        base_seed: int = 100,
        include_audio: bool = True,
    ):
        self.width = width
        self.height = height
        self.frames_per_window = frames_per_window
        self.shapes = _stream_shapes(frames_per_window, width, height, audio=include_audio)
        self.first_frame = None
        self.last_frame = None
        self.guide = None
        self.guide_latents = None
        self.capture_latents = False
        self.generation = _FakeGeneration(self.shapes, seed=base_seed)
        self._window_frames = window_frames_list
        self._window_audios = window_audios_list
        self._decode_idx = 0

    def set_guide(self, g):
        self.guide = g

    def set_guide_latents(self, gl):
        self.guide_latents = gl

    def set_capture_latents(self, enabled):
        self.capture_latents = enabled

    def get_learned_conditioning(self, prompts):
        return [torch.zeros(4, 8)]

    def prepare(self, frames, width, height, seed):
        self.generation = _FakeGeneration(self.shapes, seed=seed)
        return (1, 1, self.shapes.video_size + self.shapes.audio[1] * self.shapes.audio[2] * self.shapes.audio[3])

    def decode_first_stage(self, samples):
        self._decode_idx += 1
        win_u8 = self._window_frames[self._decode_idx]
        self.generation.frames = _uint8_to_float_nchw(win_u8)
        if self._window_audios is not None and self._window_audios[self._decode_idx] is not None:
            self.generation.waveform = torch.from_numpy(self._window_audios[self._decode_idx].copy())
        else:
            self.generation.waveform = None
        gen_rng = torch.Generator().manual_seed(1000 + self._decode_idx)
        self.generation.video_latent = torch.randn(*self.shapes.video, generator=gen_rng)
        if self.shapes.audio[-1] > 0:
            self.generation.audio_latent = torch.randn(*self.shapes.audio, generator=gen_rng)
        else:
            self.generation.audio_latent = None


class _SpyStreamingWriter:
    """In-memory spy replacement for StreamingVideoWriter capturing exact written RGB chunks and lifecycle calls."""

    instances: list["_SpyStreamingWriter"] = []

    def __init__(self, *, fps: int = FPS, ffmpeg: str = "", scratch_parent=None, cancelled=None):
        self.fps = fps
        self.ffmpeg = ffmpeg
        self.scratch_parent = scratch_parent
        self.cancelled = cancelled
        self.chunks: list[np.ndarray] = []
        self.chunk_sizes: list[int] = []
        self.frame_count = 0
        self.finalized = False
        self.aborted = False
        self.finalize_args: dict | None = None
        _SpyStreamingWriter.instances.append(self)

    def write_frames(self, frames_uint8: np.ndarray) -> int:
        assert not self.finalized and not self.aborted
        n = int(frames_uint8.shape[0])
        if n > 0:
            self.chunks.append(frames_uint8.copy())
            self.chunk_sizes.append(n)
            self.frame_count += n
        return n

    def finalize(self, output_path, audio=None, *, sample_rate: int = SAMPLE_RATE, metadata=None, infotext=None):
        assert not self.finalized and not self.aborted
        self.finalized = True
        self.finalize_args = {
            "output_path": Path(output_path),
            "audio": None if audio is None else audio.copy(),
            "sample_rate": sample_rate,
            "metadata": metadata,
            "infotext": infotext,
        }
        Path(output_path).write_bytes(b"fake-mp4")
        return str(Path(output_path).resolve())

    def abort(self) -> None:
        self.aborted = True

    def all_written_frames(self) -> np.ndarray:
        return np.concatenate(self.chunks, axis=0)


# ---------------------------------------------------------------------------
# 1. Bit-exact parity between streaming blender and extend.blend_video_append
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("overlap", [5, 9, 17, 22, 39])
@pytest.mark.parametrize("crossfade", [0, 4, 8])
def test_forward_frame_blender_bit_exact_parity_across_overlaps_and_crossfades(overlap, crossfade):
    height, width = 32, 48
    win_len = max(overlap + 12, 48)
    windows = [_make_window_frames(10 + i, win_len, height, width) for i in range(5)]

    # Reference sequential extend.blend_video_append
    expected = windows[0].copy()
    for w in windows[1:]:
        expected = extend.blend_video_append(expected, w, overlap_frames=overlap, crossfade_frames=crossfade)

    emitted: list[np.ndarray] = []
    max_pending_len = 0
    blender = continuation_runner._ForwardFrameBlender(
        lambda c: emitted.append(c.copy()),
        overlap_frames=overlap,
        crossfade_frames=crossfade,
    )
    blender.push_first(windows[0])
    if blender._pending_tail is not None:
        max_pending_len = max(max_pending_len, len(blender._pending_tail))
    for w in windows[1:]:
        blender.push_next(w)
        if blender._pending_tail is not None:
            max_pending_len = max(max_pending_len, len(blender._pending_tail))
    blender.flush()

    actual = np.concatenate(emitted, axis=0)
    assert actual.shape == expected.shape
    assert np.array_equal(actual, expected)
    assert blender.total_frames == len(expected)
    assert blender.emitted_frames == len(expected)
    assert np.array_equal(blender.preview_frame, windows[0][:1])
    assert max_pending_len <= min(crossfade, overlap)
    if crossfade == 0:
        assert max_pending_len == 0


@pytest.mark.parametrize("first_len,tail_len", [(3, 2), (3, 12), (10, 3)])
def test_forward_frame_blender_short_window_double_blend_edge_cases(first_len, tail_len):
    overlap, crossfade = 9, 8
    w0 = _make_window_frames(1, first_len, 16, 16)
    w1 = _make_window_frames(2, overlap + tail_len, 16, 16)
    w2 = _make_window_frames(3, overlap + 10, 16, 16)

    expected = extend.blend_video_append(w0, w1, overlap, crossfade)
    expected = extend.blend_video_append(expected, w2, overlap, crossfade)

    emitted: list[np.ndarray] = []
    blender = continuation_runner._ForwardFrameBlender(
        lambda c: emitted.append(c.copy()),
        overlap_frames=overlap,
        crossfade_frames=crossfade,
    )
    blender.push_first(w0)
    blender.push_next(w1)
    blender.push_next(w2)
    blender.flush()

    actual = np.concatenate(emitted, axis=0)
    assert np.array_equal(actual, expected)


@pytest.mark.parametrize("overlap,win_frames", [(5, 22), (22, 39), (39, 56)])
@pytest.mark.parametrize("crossfade", [0, 4, 8])
def test_run_continuation_windows_streaming_bit_exact_and_bounded_ram(tmp_path, overlap, win_frames, crossfade):
    _SpyStreamingWriter.instances.clear()
    width, height = 64, 64
    num_windows = 4
    windows_u8 = [_make_window_frames(50 + i, win_frames, height, width) for i in range(num_windows)]
    windows_audio = [_make_window_audio(50 + i, win_frames) for i in range(num_windows)]

    # Ground-truth via extend.append_window
    ref_frames = windows_u8[0].copy()
    ref_audio = windows_audio[0].copy()
    for i in range(1, num_windows):
        ref_frames, ref_audio = extend.append_window(
            ref_frames, ref_audio, windows_u8[i], windows_audio[i],
            overlap_frames=overlap, crossfade_frames=crossfade,
        )

    engine = _FakeEngine(
        frames_per_window=win_frames,
        width=width,
        height=height,
        window_frames_list=windows_u8,
        window_audios_list=windows_audio,
        base_seed=200,
    )
    ckpt = tmp_path / "clip.h3cont.safetensors"
    out_mp4 = tmp_path / "clip.mp4"
    settings = extend.ContinuationSettings(
        save_latent=True,
        save_full_latent=True,
        windows=num_windows,
        overlap_frames=overlap,
        crossfade_frames=crossfade,
    )
    request = GenerationRequest(width=width, height=height, frames=win_frames, mode="fl2va", include_audio=True)
    stream_result: dict = {}

    fake_p = SimpleNamespace(
        prompt="Scene 1",
        negative_prompt="",
        seeds=[200],
        steps=4,
        cfg_scale=1.0,
        rng=None,
        h3_continuation_deferred_last=None,
        h3_continuation_sample_call={
            "fn": lambda p_arg, x, c, uc: torch.zeros_like(x),
            "args": (None, torch.zeros(1, 1, 1, 10), "c1", "uc1"),
            "kwargs": {},
        },
    )

    first_vid_lat = torch.randn(*engine.shapes.video)
    first_aud_lat = torch.randn(*engine.shapes.audio)

    with (
        _patch_loop_env(),
        mock.patch.object(media, "StreamingVideoWriter", _SpyStreamingWriter),
    ):
        acc_frames, acc_audio, _vl, _al, completed, last_seed, was_interrupted = (
            continuation_runner.run_continuation_windows(
                fake_p,
                request,
                settings,
                engine,
                windows_u8[0].copy(),
                windows_audio[0].copy(),
                first_vid_lat,
                first_aud_lat,
                ckpt,
                set_sparse_attention=lambda _p: None,
                stream_output_path=out_mp4,
                stream_ffmpeg="fake-ffmpeg",
                stream_infotext="Seed: 200",
                stream_fps=FPS,
                stream_result=stream_result,
            )
        )

    assert completed == num_windows
    assert last_seed == 200 + num_windows - 1
    assert not was_interrupted
    # Returned acc_frames is ONLY a 1-frame preview thumbnail matching frame 0!
    assert acc_frames.shape == (1, height, width, 3)
    assert acc_frames.dtype == np.uint8
    assert np.array_equal(acc_frames, windows_u8[0][:1])
    assert np.array_equal(acc_audio, ref_audio)

    assert len(_SpyStreamingWriter.instances) == 1
    spy = _SpyStreamingWriter.instances[0]
    assert spy.finalized and not spy.aborted
    # Every chunk written to FFmpeg was strictly <= 1 window (never concatenated full clip!)
    assert max(spy.chunk_sizes) <= win_frames
    assert len(spy.chunk_sizes) >= num_windows
    assert np.array_equal(spy.all_written_frames(), ref_frames)
    assert np.array_equal(spy.finalize_args["audio"], ref_audio)
    assert spy.finalize_args["sample_rate"] == SAMPLE_RATE
    assert spy.finalize_args["metadata"] == "Seed: 200"

    assert stream_result == {
        "wrote_video": True,
        "output_path": out_mp4,
        "total_frames": len(ref_frames),
        "wrote_final_full": True,
    }
    assert fake_p.h3_continuation_wrote_final_full is True


# ---------------------------------------------------------------------------
# 2. End-to-end real FFmpeg streaming export + metadata + .h3full relative path
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg/FFprobe required")
def test_run_continuation_windows_streaming_real_ffmpeg_e2e(tmp_path):
    width, height, win_frames, overlap, crossfade = 64, 64, 22, 5, 4
    num_windows = 3
    windows_u8 = [_make_window_frames(10 + i, win_frames, height, width) for i in range(num_windows)]
    windows_audio = [_make_window_audio(10 + i, win_frames) for i in range(num_windows)]
    engine = _FakeEngine(
        frames_per_window=win_frames,
        width=width,
        height=height,
        window_frames_list=windows_u8,
        window_audios_list=windows_audio,
        base_seed=42,
    )
    ckpt = tmp_path / "00001-42-stream.h3cont.safetensors"
    out_mp4 = tmp_path / "00001-42-stream.mp4"
    settings = extend.ContinuationSettings(
        save_latent=True,
        save_full_latent=True,
        windows=num_windows,
        overlap_frames=overlap,
        crossfade_frames=crossfade,
    )
    request = GenerationRequest(width=width, height=height, frames=win_frames, mode="fl2va", include_audio=True)
    fake_p = SimpleNamespace(
        prompt="A bright sunrise",
        negative_prompt="",
        seeds=[42],
        steps=4,
        cfg_scale=1.0,
        rng=None,
        h3_continuation_sample_call={
            "fn": lambda p_arg, x, c, uc: torch.zeros_like(x),
            "args": (None, torch.zeros(1, 1, 1, 10), "c1", "uc1"),
            "kwargs": {},
        },
    )
    stream_result: dict = {}

    with _patch_loop_env():
        preview, _audio, _vl, _al, completed, _seed, was_interrupted = (
            continuation_runner.run_continuation_windows(
                fake_p,
                request,
                settings,
                engine,
                windows_u8[0].copy(),
                windows_audio[0].copy(),
                torch.randn(*engine.shapes.video),
                torch.randn(*engine.shapes.audio),
                ckpt,
                set_sparse_attention=lambda _p: None,
                stream_output_path=out_mp4,
                stream_infotext="A bright sunrise\nSteps: 4, Seed: 42",
                stream_fps=FPS,
                stream_result=stream_result,
            )
        )

    expected_frames = 22 + (22 - 5) + (22 - 5)  # 56
    assert completed == 3 and not was_interrupted
    assert preview.shape == (1, height, width, 3)
    assert out_mp4.is_file()
    assert stream_result["wrote_video"] is True
    assert stream_result["output_path"] == out_mp4
    assert stream_result["total_frames"] == expected_frames
    assert stream_result["wrote_final_full"] is True

    # Zero leftover temp/scratch directories in tmp_path
    leftover_dirs = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert leftover_dirs == []

    info = _ffprobe(out_mp4)
    v_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    a_stream = next(s for s in info["streams"] if s["codec_type"] == "audio")
    assert int(v_stream["nb_frames"]) == expected_frames
    assert (int(v_stream["width"]), int(v_stream["height"])) == (width, height)
    assert int(a_stream["channels"]) == 2
    assert info["format"]["tags"]["comment"] == "A bright sunrise\nSteps: 4, Seed: 42"

    # Final .h3full has portable relative previous_video matching out_mp4.name
    full_path = extend.full_latent_path_for(ckpt)
    assert full_path.is_file()
    loaded_full = extend.load_checkpoint(full_path)
    assert loaded_full.window_index == 3
    assert loaded_full.total_frames == expected_frames
    assert loaded_full.previous_video == out_mp4.name


# ---------------------------------------------------------------------------
# 3. Graceful mid-loop interrupt flushes pending_tail, finalizes MP4 & .h3full
# ---------------------------------------------------------------------------


def test_run_continuation_windows_streaming_interrupt_flushes_tail_and_full_ckpt(tmp_path):
    _SpyStreamingWriter.instances.clear()
    width, height, win_frames, overlap, crossfade = 64, 64, 22, 5, 4
    num_windows = 5
    windows_u8 = [_make_window_frames(70 + i, win_frames, height, width) for i in range(num_windows)]
    windows_audio = [_make_window_audio(70 + i, win_frames) for i in range(num_windows)]

    ref_frames_2, ref_audio_2 = extend.append_window(
        windows_u8[0], windows_audio[0], windows_u8[1], windows_audio[1],
        overlap_frames=overlap, crossfade_frames=crossfade,
    )

    engine = _FakeEngine(
        frames_per_window=win_frames,
        width=width,
        height=height,
        window_frames_list=windows_u8,
        window_audios_list=windows_audio,
        base_seed=300,
    )
    fake_shared = SimpleNamespace(
        state=SimpleNamespace(interrupted=False, skipped=False),
        opts=SimpleNamespace(h3_relative_paths=True),
    )
    sample_calls = 0

    def sample_interrupt_on_win3(p_arg, x, c, uc):
        nonlocal sample_calls
        sample_calls += 1
        if sample_calls == 2:  # Window 3 (idx=2)
            fake_shared.state.interrupted = True
        return torch.zeros_like(x)

    ckpt = tmp_path / "interrupted.h3cont.safetensors"
    out_mp4 = tmp_path / "interrupted.mp4"
    settings = extend.ContinuationSettings(
        save_latent=True,
        save_full_latent=True,
        windows=num_windows,
        overlap_frames=overlap,
        crossfade_frames=crossfade,
    )
    request = GenerationRequest(width=width, height=height, frames=win_frames, mode="fl2va", include_audio=True)
    fake_p = SimpleNamespace(
        prompt="Interrupt test",
        negative_prompt="",
        seeds=[300],
        steps=4,
        cfg_scale=1.0,
        rng=None,
        h3_continuation_sample_call={
            "fn": sample_interrupt_on_win3,
            "args": (None, torch.zeros(1, 1, 1, 10), "c1", "uc1"),
            "kwargs": {},
        },
    )
    stream_result: dict = {}

    with (
        _patch_loop_env(fake_shared=fake_shared),
        mock.patch.object(media, "StreamingVideoWriter", _SpyStreamingWriter),
    ):
        preview, audio, _vl, _al, completed, last_seed, was_interrupted = (
            continuation_runner.run_continuation_windows(
                fake_p,
                request,
                settings,
                engine,
                windows_u8[0].copy(),
                windows_audio[0].copy(),
                torch.randn(*engine.shapes.video),
                torch.randn(*engine.shapes.audio),
                ckpt,
                set_sparse_attention=lambda _p: None,
                stream_output_path=out_mp4,
                stream_infotext="Interrupt meta",
                stream_fps=FPS,
                stream_result=stream_result,
            )
        )

    assert was_interrupted is True
    assert completed == 2
    assert last_seed == 301
    assert preview.shape == (1, height, width, 3)
    assert np.array_equal(audio, ref_audio_2)

    spy = _SpyStreamingWriter.instances[0]
    assert spy.finalized and not spy.aborted
    assert np.array_equal(spy.all_written_frames(), ref_frames_2)
    assert np.array_equal(spy.finalize_args["audio"], ref_audio_2)

    assert stream_result == {
        "wrote_video": True,
        "output_path": out_mp4,
        "total_frames": len(ref_frames_2),
        "wrote_final_full": True,
    }
    assert fake_p.h3_continuation_wrote_final_full is True

    # Final .h3full was flushed on interrupt with completed 2 windows
    full_path = extend.full_latent_path_for(ckpt)
    assert full_path.is_file()
    loaded = extend.load_checkpoint(full_path)
    assert loaded.window_index == 2
    assert len(loaded.window_specs) == 2
    assert loaded.total_frames == len(ref_frames_2)
    assert loaded.previous_video == out_mp4.name


# ---------------------------------------------------------------------------
# 4. Unhandled exception mid-loop aborts writer cleanly with zero temp leaks
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg required")
def test_run_continuation_windows_streaming_exception_aborts_and_cleans_temp(tmp_path):
    width, height, win_frames, overlap, crossfade = 64, 64, 22, 5, 4
    num_windows = 4
    windows_u8 = [_make_window_frames(90 + i, win_frames, height, width) for i in range(num_windows)]
    engine = _FakeEngine(
        frames_per_window=win_frames,
        width=width,
        height=height,
        window_frames_list=windows_u8,
        window_audios_list=None,
        base_seed=400,
        include_audio=False,
    )
    engine.guide = "orig-guide"
    calls = 0

    def sample_boom(p_arg, x, c, uc):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated mid-loop crash")
        return torch.zeros_like(x)

    ckpt = tmp_path / "crash.h3cont.safetensors"
    out_mp4 = tmp_path / "crash.mp4"
    settings = extend.ContinuationSettings(
        save_latent=True,
        save_full_latent=True,
        windows=num_windows,
        overlap_frames=overlap,
        crossfade_frames=crossfade,
    )
    request = GenerationRequest(width=width, height=height, frames=win_frames, mode="fl2va", include_audio=False)
    fake_p = SimpleNamespace(
        prompt="Crash test",
        negative_prompt="",
        seeds=[400],
        steps=4,
        cfg_scale=1.0,
        rng=None,
        h3_continuation_sample_call={
            "fn": sample_boom,
            "args": (None, torch.zeros(1, 1, 1, 10), "c1", "uc1"),
            "kwargs": {},
        },
    )
    stream_result: dict = {}

    abort_called = False
    real_abort = media.StreamingVideoWriter.abort

    def _spy_abort(self):
        nonlocal abort_called
        abort_called = True
        return real_abort(self)

    with (
        _patch_loop_env(),
        mock.patch.object(media.StreamingVideoWriter, "abort", _spy_abort),
    ):
        with pytest.raises(RuntimeError, match="simulated mid-loop crash"):
            continuation_runner.run_continuation_windows(
                fake_p,
                request,
                settings,
                engine,
                windows_u8[0].copy(),
                None,
                torch.randn(*engine.shapes.video),
                None,
                ckpt,
                set_sparse_attention=lambda _p: None,
                stream_output_path=out_mp4,
                stream_fps=FPS,
                stream_result=stream_result,
            )

    assert abort_called is True
    assert not out_mp4.exists()
    # Zero leftover .h3-stream-* scratch dirs or temp files!
    assert [p for p in tmp_path.iterdir() if p.is_dir()] == []
    assert list(tmp_path.glob(".h3-*")) == []
    # State cleanly restored by finally
    assert fake_p.prompt == "Crash test"
    assert engine.guide == "orig-guide"
    # Best-effort .h3full flush preserves completed Windows 1..2 on crash
    crash_full = extend.full_latent_path_for(ckpt)
    assert crash_full.is_file()
    loaded_crash_full = extend.load_checkpoint(crash_full)
    assert loaded_crash_full.window_index == 2
    assert len(loaded_crash_full.window_specs) == 2
    assert loaded_crash_full.previous_video == ""


# ---------------------------------------------------------------------------
# 5. Backward prepend & h3_upscale cleanly fall back to non-streaming path
# ---------------------------------------------------------------------------


def test_run_continuation_windows_backward_prepend_falls_back_non_streaming(tmp_path):
    _SpyStreamingWriter.instances.clear()
    width, height, win_frames, overlap, crossfade = 64, 64, 22, 5, 4
    num_windows = 3
    windows_u8 = [_make_window_frames(120 + i, win_frames, height, width) for i in range(num_windows)]
    engine = _FakeEngine(
        frames_per_window=win_frames,
        width=width,
        height=height,
        window_frames_list=windows_u8,
        window_audios_list=None,
        base_seed=500,
        include_audio=False,
    )
    ckpt = tmp_path / "back.h3cont.safetensors"
    out_mp4 = tmp_path / "back.mp4"
    cont_src = extend.ContinuationState(
        path=tmp_path / "src.h3cont.safetensors",
        video_latent=torch.randn(*engine.shapes.video),
        audio_latent=None,
        frames=win_frames,
        width=width,
        height=height,
        window_index=1,
        total_frames=win_frames,
    )
    settings = extend.ContinuationSettings(
        save_latent=True,
        save_full_latent=True,
        windows=num_windows,
        overlap_frames=overlap,
        crossfade_frames=crossfade,
        direction=extend.DIRECTION_BACKWARD,
    )
    request = GenerationRequest(width=width, height=height, frames=win_frames, mode="fl2va", include_audio=False)
    fake_p = SimpleNamespace(
        prompt="Backward test",
        negative_prompt="",
        seeds=[500],
        steps=4,
        cfg_scale=1.0,
        rng=None,
        h3_continuation_source=cont_src,
        h3_continuation_sample_call={
            "fn": lambda p_arg, x, c, uc: torch.zeros_like(x),
            "args": (None, torch.zeros(1, 1, 1, 10), "c1", "uc1"),
            "kwargs": {},
        },
    )
    stream_result: dict = {}

    with (
        _patch_loop_env(),
        mock.patch.object(media, "StreamingVideoWriter", _SpyStreamingWriter),
    ):
        frames, _audio, _vl, _al, completed, _seed, was_interrupted = (
            continuation_runner.run_continuation_windows(
                fake_p,
                request,
                settings,
                engine,
                windows_u8[0].copy(),
                None,
                torch.randn(*engine.shapes.video),
                None,
                ckpt,
                set_sparse_attention=lambda _p: None,
                stream_output_path=out_mp4,
                stream_fps=FPS,
                stream_result=stream_result,
            )
        )

    assert completed == 3 and not was_interrupted
    assert _SpyStreamingWriter.instances == []
    assert stream_result.get("wrote_video") is False
    assert stream_result.get("wrote_final_full") is False
    assert fake_p.h3_continuation_wrote_final_full is False
    assert not out_mp4.exists()
    # Full prepended frames returned in RAM
    expected = extend.blend_video_prepend(windows_u8[1], windows_u8[0], overlap, crossfade)
    expected = extend.blend_video_prepend(windows_u8[2], expected, overlap, crossfade)
    assert np.array_equal(frames, expected)


def test_run_continuation_windows_h3_upscale_falls_back_non_streaming(tmp_path):
    _SpyStreamingWriter.instances.clear()
    width, height, win_frames, overlap, crossfade = 64, 64, 22, 5, 4
    num_windows = 3
    windows_u8 = [_make_window_frames(140 + i, win_frames, height, width) for i in range(num_windows)]
    engine = _FakeEngine(
        frames_per_window=win_frames,
        width=width,
        height=height,
        window_frames_list=windows_u8,
        window_audios_list=None,
        base_seed=600,
        include_audio=False,
    )
    ckpt = tmp_path / "upscale.h3cont.safetensors"
    out_mp4 = tmp_path / "upscale.mp4"
    settings = extend.ContinuationSettings(
        save_latent=True,
        save_full_latent=True,
        windows=num_windows,
        overlap_frames=overlap,
        crossfade_frames=crossfade,
    )
    request = GenerationRequest(width=width, height=height, frames=win_frames, mode="fl2va", include_audio=False)
    fake_p = SimpleNamespace(
        prompt="Upscale test",
        negative_prompt="",
        seeds=[600],
        steps=4,
        cfg_scale=1.0,
        rng=None,
        h3_upscale={"upscaler": "4x-UltraSharp", "scale": 2.0},
        h3_continuation_sample_call={
            "fn": lambda p_arg, x, c, uc: torch.zeros_like(x),
            "args": (None, torch.zeros(1, 1, 1, 10), "c1", "uc1"),
            "kwargs": {},
        },
    )
    stream_result: dict = {}

    with (
        _patch_loop_env(),
        mock.patch.object(media, "StreamingVideoWriter", _SpyStreamingWriter),
    ):
        frames, _audio, _vl, _al, completed, _seed, was_interrupted = (
            continuation_runner.run_continuation_windows(
                fake_p,
                request,
                settings,
                engine,
                windows_u8[0].copy(),
                None,
                torch.randn(*engine.shapes.video),
                None,
                ckpt,
                set_sparse_attention=lambda _p: None,
                stream_output_path=out_mp4,
                stream_fps=FPS,
                stream_result=stream_result,
            )
        )

    assert completed == 3 and not was_interrupted
    assert _SpyStreamingWriter.instances == []
    assert stream_result.get("wrote_video") is False
    assert stream_result.get("wrote_final_full") is False
    assert fake_p.h3_continuation_wrote_final_full is False
    expected = extend.blend_video_append(windows_u8[0], windows_u8[1], overlap, crossfade)
    expected = extend.blend_video_append(expected, windows_u8[2], overlap, crossfade)
    assert np.array_equal(frames, expected)


# ---------------------------------------------------------------------------
# 6. Throttled .h3full.safetensors checkpoints (interval = 4 + final flush)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_streaming", [True, False])
def test_h3full_checkpoint_throttling_6_windows(tmp_path, use_streaming):
    _SpyStreamingWriter.instances.clear()
    width, height, win_frames, overlap, crossfade = 64, 64, 22, 5, 4
    num_windows = 6
    windows_u8 = [_make_window_frames(200 + i, win_frames, height, width) for i in range(num_windows)]
    engine = _FakeEngine(
        frames_per_window=win_frames,
        width=width,
        height=height,
        window_frames_list=windows_u8,
        window_audios_list=None,
        base_seed=700,
        include_audio=False,
    )
    ckpt = tmp_path / "six_win.h3cont.safetensors"
    out_mp4 = tmp_path / "six_win.mp4"
    settings = extend.ContinuationSettings(
        save_latent=True,
        save_full_latent=True,
        windows=num_windows,
        overlap_frames=overlap,
        crossfade_frames=crossfade,
    )
    request = GenerationRequest(width=width, height=height, frames=win_frames, mode="fl2va", include_audio=False)
    fake_p = SimpleNamespace(
        prompt="Six windows",
        negative_prompt="",
        seeds=[700],
        steps=4,
        cfg_scale=1.0,
        rng=None,
        h3_continuation_sample_call={
            "fn": lambda p_arg, x, c, uc: torch.zeros_like(x),
            "args": (None, torch.zeros(1, 1, 1, 10), "c1", "uc1"),
            "kwargs": {},
        },
    )

    single_windows: list[int] = []
    full_windows: list[int] = []
    real_single = extend.save_single_window_checkpoint
    real_full = extend.save_full_clip_checkpoint

    def _spy_single(*args, **kwargs):
        single_windows.append(kwargs["window_index"])
        return real_single(*args, **kwargs)

    def _spy_full(*args, **kwargs):
        full_windows.append(kwargs["window_index"])
        return real_full(*args, **kwargs)

    stream_result: dict = {}
    with (
        _patch_loop_env(),
        mock.patch.object(media, "StreamingVideoWriter", _SpyStreamingWriter),
        mock.patch.object(extend, "save_single_window_checkpoint", side_effect=_spy_single),
        mock.patch.object(extend, "save_full_clip_checkpoint", side_effect=_spy_full),
    ):
        continuation_runner.run_continuation_windows(
            fake_p,
            request,
            settings,
            engine,
            windows_u8[0].copy(),
            None,
            torch.randn(*engine.shapes.video),
            None,
            ckpt,
            set_sparse_attention=lambda _p: None,
            stream_output_path=(out_mp4 if use_streaming else None),
            stream_fps=FPS,
            stream_result=stream_result,
        )

    assert continuation_runner.FULL_CHECKPOINT_INTERVAL == 4
    # Lightweight .h3cont saved on EVERY window 1..6
    assert single_windows == [1, 2, 3, 4, 5, 6]
    # Expensive .h3full saved ONLY at interval (window 4) + final (window 6)
    assert full_windows == [4, 6]
    # wrote_final_full is True ONLY when stream_wrote_video populated previous_video with the finalized MP4
    assert stream_result["wrote_final_full"] is use_streaming
    assert fake_p.h3_continuation_wrote_final_full is use_streaming

    full_path = extend.full_latent_path_for(ckpt)
    loaded = extend.load_checkpoint(full_path)
    assert loaded.window_index == 6
    assert len(loaded.window_specs) == 6
    expected_total = 22 + 5 * (22 - 5)  # 107
    assert loaded.total_frames == expected_total
    if use_streaming:
        assert loaded.previous_video == out_mp4.name


def test_h3full_checkpoint_4_windows_writes_exactly_once_and_respects_disabled_flag(tmp_path):
    _SpyStreamingWriter.instances.clear()
    width, height, win_frames, overlap, crossfade = 64, 64, 22, 5, 4
    num_windows = 4
    windows_u8 = [_make_window_frames(250 + i, win_frames, height, width) for i in range(num_windows)]
    request = GenerationRequest(width=width, height=height, frames=win_frames, mode="fl2va", include_audio=False)

    # 1. Exact multiple of FULL_CHECKPOINT_INTERVAL (4 windows) writes .h3full ONCE (not twice!)
    engine = _FakeEngine(
        frames_per_window=win_frames,
        width=width,
        height=height,
        window_frames_list=windows_u8,
        window_audios_list=None,
        base_seed=800,
        include_audio=False,
    )
    ckpt = tmp_path / "four.h3cont.safetensors"
    out_mp4 = tmp_path / "four.mp4"
    settings = extend.ContinuationSettings(
        save_latent=True,
        save_full_latent=True,
        windows=num_windows,
        overlap_frames=overlap,
        crossfade_frames=crossfade,
    )
    fake_p = SimpleNamespace(
        prompt="Four windows",
        negative_prompt="",
        seeds=[800],
        steps=4,
        cfg_scale=1.0,
        rng=None,
        h3_continuation_sample_call={
            "fn": lambda p_arg, x, c, uc: torch.zeros_like(x),
            "args": (None, torch.zeros(1, 1, 1, 10), "c1", "uc1"),
            "kwargs": {},
        },
    )
    full_windows: list[int] = []
    real_full = extend.save_full_clip_checkpoint

    def _spy_full(*args, **kwargs):
        full_windows.append(kwargs["window_index"])
        return real_full(*args, **kwargs)

    stream_result: dict = {}
    with (
        _patch_loop_env(),
        mock.patch.object(media, "StreamingVideoWriter", _SpyStreamingWriter),
        mock.patch.object(extend, "save_full_clip_checkpoint", side_effect=_spy_full),
    ):
        continuation_runner.run_continuation_windows(
            fake_p,
            request,
            settings,
            engine,
            windows_u8[0].copy(),
            None,
            torch.randn(*engine.shapes.video),
            None,
            ckpt,
            set_sparse_attention=lambda _p: None,
            stream_output_path=out_mp4,
            stream_fps=FPS,
            stream_result=stream_result,
        )

    assert full_windows == [4]
    assert stream_result["wrote_final_full"] is True

    # 2. save_full_latent=False writes 0 times and reports wrote_final_full=False
    full_windows.clear()
    engine2 = _FakeEngine(
        frames_per_window=win_frames,
        width=width,
        height=height,
        window_frames_list=windows_u8,
        window_audios_list=None,
        base_seed=850,
        include_audio=False,
    )
    settings_off = extend.ContinuationSettings(
        save_latent=True,
        save_full_latent=False,
        windows=num_windows,
        overlap_frames=overlap,
        crossfade_frames=crossfade,
    )
    stream_result_off: dict = {}
    with (
        _patch_loop_env(),
        mock.patch.object(media, "StreamingVideoWriter", _SpyStreamingWriter),
        mock.patch.object(extend, "save_full_clip_checkpoint", side_effect=_spy_full),
    ):
        continuation_runner.run_continuation_windows(
            fake_p,
            request,
            settings_off,
            engine2,
            windows_u8[0].copy(),
            None,
            torch.randn(*engine2.shapes.video),
            None,
            tmp_path / "off.h3cont.safetensors",
            set_sparse_attention=lambda _p: None,
            stream_output_path=tmp_path / "off.mp4",
            stream_fps=FPS,
            stream_result=stream_result_off,
        )

    assert full_windows == []
    assert stream_result_off["wrote_final_full"] is False
    assert fake_p.h3_continuation_wrote_final_full is False


def test_run_continuation_windows_streaming_interrupt_before_win2_flushes_win1(tmp_path):
    _SpyStreamingWriter.instances.clear()
    width, height, win_frames, overlap, crossfade = 64, 64, 22, 5, 4
    windows_u8 = [_make_window_frames(310 + i, win_frames, height, width) for i in range(3)]
    engine = _FakeEngine(
        frames_per_window=win_frames,
        width=width,
        height=height,
        window_frames_list=windows_u8,
        window_audios_list=None,
        base_seed=900,
        include_audio=False,
    )
    fake_shared = SimpleNamespace(
        state=SimpleNamespace(interrupted=True, skipped=False),
        opts=SimpleNamespace(h3_relative_paths=True),
    )
    ckpt = tmp_path / "win1_only.h3cont.safetensors"
    out_mp4 = tmp_path / "win1_only.mp4"
    settings = extend.ContinuationSettings(
        save_latent=True,
        save_full_latent=True,
        windows=3,
        overlap_frames=overlap,
        crossfade_frames=crossfade,
    )
    request = GenerationRequest(width=width, height=height, frames=win_frames, mode="fl2va", include_audio=False)
    fake_p = SimpleNamespace(
        prompt="Win1 interrupt",
        negative_prompt="",
        seeds=[900],
        steps=4,
        cfg_scale=1.0,
        rng=None,
        h3_continuation_sample_call={
            "fn": lambda p_arg, x, c, uc: torch.zeros_like(x),
            "args": (None, torch.zeros(1, 1, 1, 10), "c1", "uc1"),
            "kwargs": {},
        },
    )
    stream_result: dict = {}

    with (
        _patch_loop_env(fake_shared=fake_shared),
        mock.patch.object(media, "StreamingVideoWriter", _SpyStreamingWriter),
    ):
        preview, _audio, _vl, _al, completed, last_seed, was_interrupted = (
            continuation_runner.run_continuation_windows(
                fake_p,
                request,
                settings,
                engine,
                windows_u8[0].copy(),
                None,
                torch.randn(*engine.shapes.video),
                None,
                ckpt,
                set_sparse_attention=lambda _p: None,
                stream_output_path=out_mp4,
                stream_fps=FPS,
                stream_result=stream_result,
            )
        )

    assert was_interrupted is True
    assert completed == 1
    assert last_seed == 900
    assert preview.shape == (1, height, width, 3)
    spy = _SpyStreamingWriter.instances[0]
    assert spy.finalized and not spy.aborted
    assert np.array_equal(spy.all_written_frames(), windows_u8[0])
    assert stream_result == {
        "wrote_video": True,
        "output_path": out_mp4,
        "total_frames": win_frames,
        "wrote_final_full": False,
    }
    assert fake_p.h3_continuation_wrote_final_full is False
    assert not extend.full_latent_path_for(ckpt).exists()


def test_forward_frame_blender_48fps_multiplier_parity():
    overlap, crossfade, fps_mult = 5, 4, 2
    windows = [_make_window_frames(400 + i, 22 * fps_mult, 32, 32) for i in range(3)]
    ref = windows[0].copy()
    for w in windows[1:]:
        ref, _ = extend.append_window(ref, None, w, None, overlap_frames=overlap, crossfade_frames=crossfade, fps_multiplier=fps_mult)

    emitted: list[np.ndarray] = []
    blender = continuation_runner._ForwardFrameBlender(
        lambda c: emitted.append(c.copy()),
        overlap_frames=overlap * fps_mult,
        crossfade_frames=crossfade * fps_mult,
    )
    blender.push_first(windows[0])
    for w in windows[1:]:
        blender.push_next(w)
    blender.flush()

    assert np.array_equal(np.concatenate(emitted, axis=0), ref)


def test_mid_loop_exception_after_interval_flushes_throttled_h3full_best_effort(tmp_path):
    _SpyStreamingWriter.instances.clear()
    width, height, win_frames, overlap, crossfade = 64, 64, 22, 5, 4
    num_windows = 6
    windows_u8 = [_make_window_frames(450 + i, win_frames, height, width) for i in range(num_windows)]
    request = GenerationRequest(width=width, height=height, frames=win_frames, mode="fl2va", include_audio=False)

    # 1. Crash on Window 6 after interval flush on Window 4 -> best-effort flushes Window 5 with prev_video_path
    engine = _FakeEngine(
        frames_per_window=win_frames,
        width=width,
        height=height,
        window_frames_list=windows_u8,
        window_audios_list=None,
        base_seed=950,
        include_audio=False,
    )
    calls = 0

    def sample_boom_on_win6(p_arg, x, c, uc):
        nonlocal calls
        calls += 1
        if calls == 5:  # Window 6 (idx=5)
            raise RuntimeError("win6 oom")
        return torch.zeros_like(x)

    ckpt = tmp_path / "win6_crash.h3cont.safetensors"
    out_mp4 = tmp_path / "win6_crash.mp4"
    settings = extend.ContinuationSettings(
        save_latent=True,
        save_full_latent=True,
        windows=num_windows,
        overlap_frames=overlap,
        crossfade_frames=crossfade,
    )
    fake_p = SimpleNamespace(
        prompt="Win6 crash",
        negative_prompt="",
        seeds=[950],
        steps=4,
        cfg_scale=1.0,
        rng=None,
        h3_continuation_sample_call={
            "fn": sample_boom_on_win6,
            "args": (None, torch.zeros(1, 1, 1, 10), "c1", "uc1"),
            "kwargs": {},
        },
    )
    full_saves: list[tuple[int, str]] = []
    real_full = extend.save_full_clip_checkpoint

    def _spy_full(*args, **kwargs):
        full_saves.append((kwargs["window_index"], kwargs["previous_video"]))
        return real_full(*args, **kwargs)

    with (
        _patch_loop_env(),
        mock.patch.object(media, "StreamingVideoWriter", _SpyStreamingWriter),
        mock.patch.object(extend, "save_full_clip_checkpoint", side_effect=_spy_full),
    ):
        with pytest.raises(RuntimeError, match="win6 oom"):
            continuation_runner.run_continuation_windows(
                fake_p,
                request,
                settings,
                engine,
                windows_u8[0].copy(),
                None,
                torch.randn(*engine.shapes.video),
                None,
                ckpt,
                prev_video_path="prev_clip.mp4",
                set_sparse_attention=lambda _p: None,
                stream_output_path=out_mp4,
                stream_fps=FPS,
                stream_result={},
            )

    assert _SpyStreamingWriter.instances[0].aborted is True
    assert full_saves == [(4, out_mp4.name), (5, "prev_clip.mp4")]
    loaded = extend.load_checkpoint(extend.full_latent_path_for(ckpt))
    assert loaded.window_index == 5
    assert len(loaded.window_specs) == 5
    assert loaded.previous_video == "prev_clip.mp4"

    # 2. If best-effort flush itself fails with OSError, original exception still propagates cleanly
    engine2 = _FakeEngine(
        frames_per_window=win_frames,
        width=width,
        height=height,
        window_frames_list=windows_u8,
        window_audios_list=None,
        base_seed=960,
        include_audio=False,
    )
    calls2 = 0

    def sample_boom_on_win3(p_arg, x, c, uc):
        nonlocal calls2
        calls2 += 1
        if calls2 == 2:
            raise RuntimeError("primary win3 error")
        return torch.zeros_like(x)

    fake_p.h3_continuation_sample_call["fn"] = sample_boom_on_win3
    with (
        _patch_loop_env(),
        mock.patch.object(media, "StreamingVideoWriter", _SpyStreamingWriter),
        mock.patch.object(extend, "save_full_clip_checkpoint", side_effect=OSError("disk full")),
    ):
        with pytest.raises(RuntimeError, match="primary win3 error"):
            continuation_runner.run_continuation_windows(
                fake_p,
                request,
                settings,
                engine2,
                windows_u8[0].copy(),
                None,
                torch.randn(*engine2.shapes.video),
                None,
                tmp_path / "diskfull.h3cont.safetensors",
                set_sparse_attention=lambda _p: None,
                stream_output_path=tmp_path / "diskfull.mp4",
                stream_fps=FPS,
                stream_result={},
            )
