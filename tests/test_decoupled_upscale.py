"""Unit and lifecycle tests for Wave 2's 4-Phase Decoupled Multi-Window From-Latent pipeline,
streaming VAE-to-FFmpeg export, throttled .h3full checkpoints, and skip_video_decode."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from forge_h3 import video_export
from forge_h3.run_state import (
    ContinuationRunState,
    DecoupledHiresCache,
    DesmearRunState,
    H3RunState,
    MediaRunState,
    SpotRepairRunState,
    VideoHiresRunState,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))


def _cuda_oom(msg: str = "CUDA out of memory") -> RuntimeError:
    return RuntimeError(msg)


class _FakeUnet:
    """Minimal UnetPatcher stand-in supporting clone() and reserve tracking."""

    def __init__(self, *, tag: str = "base", preserved: int = 0, base_mem: int = 0):
        self.tag = tag
        self.extra_preserved_memory_during_sampling = preserved
        self._base_mem = base_mem
        self.model = types.SimpleNamespace(
            diffusion_model=types.SimpleNamespace(generation=None),
            predictor=types.SimpleNamespace(),
            memory_required=lambda _shape: base_mem,
        )

    def clone(self):
        return _FakeUnet(
            tag=self.tag,
            preserved=self.extra_preserved_memory_during_sampling,
            base_mem=self._base_mem,
        )

    def add_extra_preserved_memory_during_sampling(self, amount: int):
        self.extra_preserved_memory_during_sampling += int(amount)


class _FakeVideoVAEModel:
    """Video VAE model supporting both streaming `emit_chunk` and full-tensor `decode`."""

    def __init__(self, *, fail_oom_once: bool = False, fail_error: Exception | None = None, chunk_size: int = 8):
        self.fail_oom_once = fail_oom_once
        self.fail_error = fail_error
        self.chunk_size = chunk_size
        self.calls: list[tuple[tuple[int, ...], bool]] = []
        self.keep_calls: list[list[int] | None] = []
        self._attempt = 0

    def decode(self, z, output_buffer=None, *, keep_frame_indices=None, emit_chunk=None):
        from forge_h3 import extend

        self._attempt += 1
        self.calls.append((tuple(z.shape), emit_chunk is not None))
        self.keep_calls.append(list(keep_frame_indices) if keep_frame_indices is not None else None)
        total_px = extend.pixel_frames(int(z.shape[2]))
        h_px, w_px = int(z.shape[3]) * 16, int(z.shape[4]) * 16
        if emit_chunk is not None:
            emitted = 0
            chunk_idx = 0
            while emitted < total_px:
                n = min(self.chunk_size, total_px - emitted)
                if self.fail_oom_once and self._attempt == 1 and chunk_idx == 2:
                    raise _cuda_oom("CUDA out of memory during streaming VAE chunk 2")
                if self.fail_error is not None and chunk_idx == 1:
                    raise self.fail_error
                val = 0.5 if chunk_idx == 0 else 0.25
                emit_chunk(torch.full((1, 3, n, h_px, w_px), val, dtype=torch.float32))
                emitted += n
                chunk_idx += 1
            return None
        if self.fail_oom_once and self._attempt == 1:
            raise _cuda_oom("CUDA out of memory during full VAE decode")
        if self.fail_error is not None:
            raise self.fail_error
        return torch.full((1, 3, total_px, h_px, w_px), 0.5, dtype=torch.float32)


class _FakeAudioVAEModel:
    def __init__(self):
        self.calls: list[tuple[int, ...]] = []

    def decode(self, z):
        self.calls.append(tuple(z.shape))
        samples = int(z.shape[-1]) * 800
        return torch.zeros((1, 2, samples), dtype=torch.float32)


class _FakeStreamingWriter:
    """In-memory StreamingVideoWriter stand-in recording every lifecycle call and emitted frame count."""

    instances: list["_FakeStreamingWriter"] = []

    def __init__(self, *, fps=24, ffmpeg="", scratch_parent=None, cancelled=None):
        self.fps = fps
        self.ffmpeg = ffmpeg
        self.scratch_parent = scratch_parent
        self.cancelled = cancelled
        self.chunks: list[tuple[int, int, int, int]] = []
        self.frame_count = 0
        self.aborted = False
        self.finalized = False
        self.finalize_args = None
        type(self).instances.append(self)

    def write_frames(self, frames_uint8: np.ndarray) -> int:
        if callable(self.cancelled) and self.cancelled():
            from forge_h3.contracts import GenerationCancelled

            raise GenerationCancelled("cancelled")
        self.chunks.append(tuple(frames_uint8.shape))
        self.frame_count += int(frames_uint8.shape[0])
        return int(frames_uint8.shape[0])

    def finalize(self, output_path, audio=None, *, sample_rate=32000, metadata=None):
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"fake-mp4")
        self.finalized = True
        self.finalize_args = {
            "output_path": str(target),
            "audio_shape": (tuple(audio.shape) if audio is not None else None),
            "sample_rate": sample_rate,
            "metadata": metadata,
        }
        return str(target)

    def abort(self):
        self.aborted = True


def _build_decoupled_engine(*, video_vae_model=None, audio_vae_model=None, better_sound: bool = False):
    from forge_h3 import extend
    from forge_h3.native.streams import StreamShapes

    v_model = video_vae_model or _FakeVideoVAEModel()
    a_model = audio_vae_model or _FakeAudioVAEModel()
    orig_unet = _FakeUnet(tag="orig")
    base_unet = _FakeUnet(tag="base")

    class _Engine:
        def __init__(self):
            self.first_frame = None
            self.last_frame = None
            self.references = []
            self.guide = None
            self.guide_latents = None
            self.capture_latents = False
            self.better_sound = better_sound
            self.video_shift = 12.0
            self.audio_shift = 3.0
            self.decode_first_stage_calls = 0
            self.vae_patcher = object()
            self.audio_patcher = object()
            self.forge_objects = types.SimpleNamespace(
                unet=base_unet,
                vae=types.SimpleNamespace(
                    first_stage_model=v_model,
                    device=torch.device("cpu"),
                    vae_dtype=torch.float32,
                    patcher=self.vae_patcher,
                ),
            )
            self.forge_objects_original = types.SimpleNamespace(unet=orig_unet)
            self.audio_vae = types.SimpleNamespace(
                first_stage_model=a_model,
                device=torch.device("cpu"),
                patcher=self.audio_patcher,
            )
            self.generation = None

        def set_flow_shifts(self, v, a):
            self.video_shift, self.audio_shift = v, a

        def set_guide(self, g):
            self.guide = g

        def set_guide_latents(self, gl):
            self.guide_latents = gl

        def set_capture_latents(self, flag):
            self.capture_latents = bool(flag)

        def pdd_heads(self):
            return 1

        def prepare(self, frames, width, height, seed):
            t_lat = extend.latent_frames(frames)
            at = round(frames / 24.0 * 40)
            shapes = StreamShapes(video=(1, 24, t_lat, height // 16, width // 16), audio=(1, 32, 2, at))
            self.generation = types.SimpleNamespace(
                shapes=shapes,
                seed=seed,
                audio_scale=self.video_shift / self.audio_shift,
                pinned_audio=None,
                veda=None,
                sparse=None,
                frames=None,
                waveform=None,
                video_latent=None,
                audio_latent=None,
                skip_video_decode=False,
                skip_audio_decode=False,
            )
            self.forge_objects.unet.model.diffusion_model.generation = self.generation
            return (1, 1, shapes.video_size + 32 * 2 * at)

        def decode_first_stage(self, samples):
            self.decode_first_stage_calls += 1
            v, a = self.generation.shapes.unpack(samples[:1].float().cpu())
            if getattr(self.generation, "skip_latent_capture", False):
                self.generation.video_latent = None
                self.generation.audio_latent = None
            else:
                self.generation.video_latent = v
                pinned = getattr(self.generation, "pinned_audio", None)
                self.generation.audio_latent = pinned if pinned is not None else a / self.generation.audio_scale
            if getattr(self.generation, "skip_video_decode", False):
                self.generation.frames = None
                self.generation.waveform = None
                return torch.zeros((1, 3, 64, 64), dtype=torch.float32)
            f_cnt = extend.pixel_frames(int(v.shape[2]))
            h_px, w_px = int(v.shape[3]) * 16, int(v.shape[4]) * 16
            self.generation.frames = torch.zeros((f_cnt, 3, h_px, w_px), dtype=torch.float32)
            self.generation.waveform = torch.zeros((2, round(f_cnt / 24.0 * 32000)), dtype=torch.float32)
            return self.generation.frames[:1]

    return _Engine(), v_model, a_model, orig_unet, base_unet


def _make_windows(n_windows: int, *, prompts: list[str] | None = None):
    from forge_h3 import extend, video_hires

    # Each window is 12 latent frames (39 px) with 7-latent (22 px) overlap -> stride 5 lat.
    # Total lat = 5 * (n_windows - 1) + 12.
    wins = []
    for i in range(n_windows):
        s_lat = i * 5
        e_lat = s_lat + 12
        ov = 0 if i == 0 else 22
        pr = prompts[i] if prompts is not None else f"scene {i + 1}"
        wins.append(video_hires.LatentUpscaleWindow(s_lat, e_lat, 39, ov, pr, seed=100 + i, source_window_index=i))
    total_lat = wins[-1].end_lat
    total_px = extend.pixel_frames(total_lat)
    source = extend.ContinuationState(
        path=Path("draft.h3full.safetensors"),
        video_latent=torch.arange(total_lat, dtype=torch.float32).view(1, 1, total_lat, 1, 1).expand(1, 24, total_lat, 4, 4).clone(),
        audio_latent=torch.full((1, 32, 2, round(total_px / 24.0 * 40)), 0.25, dtype=torch.float32),
        frames=total_px,
        width=64,
        height=64,
        seed=100,
        is_full=True,
    )
    return wins, source


@unittest.skipIf(torch is None, "needs torch")
class EngineSkipVideoDecodeTests(unittest.TestCase):
    def test_decode_first_stage_skip_video_and_audio_decode_captures_latents_without_loading_vae(self):
        import forge_stubs

        forge_stubs.install_comfy_kitchen_shim()
        stubs = forge_stubs.engine_modules()
        load_calls: list[object] = []
        stubs["backend.memory_management"].load_models_gpu = lambda models, **_k: load_calls.extend(models)
        stubs["backend.memory_management"].load_model_gpu = lambda model, **_k: load_calls.append(model)
        stubs["backend.memory_management"].unload_all_models = lambda: None

        with patch.dict(sys.modules, stubs):
            from forge_h3.native.engine import MiniMaxH3Engine
            from forge_h3.native.streams import Generation, StreamShapes

            shapes = StreamShapes(video=(1, 24, 12, 8, 8), audio=(1, 32, 2, 65))
            v_lat = torch.randn(*shapes.video)
            a_lat = torch.randn(*shapes.audio)
            packed = shapes.pack(v_lat, a_lat * 4.0)

            eng = object.__new__(MiniMaxH3Engine)
            eng.capture_latents = True
            eng.better_sound = False
            eng.steppe = None
            video_vae_decode = MagicMock(side_effect=AssertionError("Video VAE must not be called"))
            audio_vae_decode = MagicMock(side_effect=AssertionError("Audio VAE must not be called"))
            eng.forge_objects = types.SimpleNamespace(
                vae=types.SimpleNamespace(
                    first_stage_model=types.SimpleNamespace(decode=video_vae_decode),
                    device=torch.device("cpu"),
                    vae_dtype=torch.float32,
                    patcher=object(),
                )
            )
            eng.audio_vae = types.SimpleNamespace(
                first_stage_model=types.SimpleNamespace(decode=audio_vae_decode),
                device=torch.device("cpu"),
                patcher=object(),
            )
            gen = Generation(shapes=shapes, seed=7, audio_scale=4.0)
            gen.skip_video_decode = True
            gen.skip_audio_decode = True
            eng.generation = gen

            out = eng.decode_first_stage(packed)
            load_calls_both_skipped = list(load_calls)

            # When skip_video_decode=True and skip_audio_decode=False, only Audio VAE runs.
            audio_ok = MagicMock(return_value=torch.zeros((1, 2, 52000), dtype=torch.float32))
            eng.audio_vae.first_stage_model.decode = audio_ok
            gen2 = Generation(shapes=shapes, seed=8, audio_scale=4.0)
            gen2.skip_video_decode = True
            gen2.skip_audio_decode = False
            eng.generation = gen2

            out2 = eng.decode_first_stage(packed)

        self.assertEqual(tuple(out.shape), (1, 3, 64, 64))
        self.assertEqual(out.dtype, torch.float32)
        self.assertIsNone(gen.frames)
        self.assertIsNone(gen.waveform)
        self.assertIsNotNone(gen.video_latent)
        self.assertIsNotNone(gen.audio_latent)
        torch.testing.assert_close(gen.video_latent, v_lat)
        torch.testing.assert_close(gen.audio_latent, a_lat, rtol=1e-5, atol=1e-5)
        video_vae_decode.assert_not_called()
        audio_vae_decode.assert_not_called()
        self.assertEqual(load_calls_both_skipped, [])
        self.assertEqual(load_calls, [eng.audio_vae.patcher])

        self.assertEqual(tuple(out2.shape), (1, 3, 64, 64))
        self.assertIsNone(gen2.frames)
        self.assertIsNotNone(gen2.waveform)
        self.assertEqual(tuple(gen2.waveform.shape), (2, 52000))
        video_vae_decode.assert_not_called()
        audio_ok.assert_called_once()


@unittest.skipIf(torch is None, "needs torch")
class DecoupledUpscalePipelineTests(unittest.TestCase):
    def setUp(self):
        from forge_h3.native import oom_recovery

        oom_recovery.reset()
        _FakeStreamingWriter.instances.clear()

    def tearDown(self):
        from forge_h3.native import oom_recovery

        oom_recovery.reset()
        _FakeStreamingWriter.instances.clear()

    def _make_runtime_patches(self, sampler, *, interrupted: bool = False):
        events: list[tuple[str, object]] = []
        mm_unloads = []

        class _RNG:
            def __init__(self, shape, *_a, **_k):
                self.shape = shape

            def next(self):
                return torch.zeros(self.shape)

        fake_shared = types.SimpleNamespace(
            state=types.SimpleNamespace(interrupted=interrupted, skipped=False),
            opts=types.SimpleNamespace(h3_relative_paths=True, h3_embed_mp4_metadata=True, h3_ffmpeg_path="ffmpeg"),
        )
        fake_rng = types.SimpleNamespace(ImageRNG=_RNG)
        fake_sd_samplers = types.SimpleNamespace(create_sampler=lambda _n, _e: sampler)
        fake_modules = types.SimpleNamespace(shared=fake_shared, rng=fake_rng, sd_samplers=fake_sd_samplers)

        def _begin():
            events.append(("begin_sampling", None))

        def _end(*, evict_lora: bool = True):
            events.append(("end_sampling", evict_lora))

        fake_patches = types.SimpleNamespace(begin_sampling=_begin, end_sampling=_end)
        fake_mm = types.SimpleNamespace(
            current_loaded_models=[],
            load_models_gpu=lambda models, **_k: events.append(("load_models_gpu", len(models))),
            load_model_gpu=lambda _m: events.append(("load_model_gpu", 1)),
            unload_all_models=lambda: mm_unloads.append("unload_all") or events.append(("unload_all_models", None)),
        )
        fake_backend = types.ModuleType("backend")
        fake_backend.memory_management = fake_mm
        stubs = {
            "modules": fake_modules,
            "modules.shared": fake_shared,
            "modules.rng": fake_rng,
            "modules.sd_samplers": fake_sd_samplers,
            "forge_h3.native.patches": fake_patches,
            "backend": fake_backend,
            "backend.memory_management": fake_mm,
        }
        return stubs, fake_shared, events, mm_unloads

    def test_four_phase_decoupled_lifecycle_and_streaming_export(self):
        from forge_h3 import detail, extend, media, video_hires

        prompts = ["<lora:style:0.8> beat A", "beat B", "beat C", "beat B"]
        wins, source = _make_windows(4, prompts=prompts)
        engine, v_model, a_model, orig_unet, _base_unet = _build_decoupled_engine()
        engine.prepare(39, 128, 128, 100)

        seen_unets: list[object] = []
        order_log: list[str] = []

        class _Sampler:
            def sample_img2img(self, _p, x, _n, c, _uc, **_k):
                seen_unets.append(engine.forge_objects.unet)
                order_log.append(f"sample:{c}")
                return x

        stubs, _shared, events, mm_unloads = self._make_runtime_patches(_Sampler())
        upscale_calls: list[tuple[int, ...]] = []
        lora_patch_calls: list[tuple[object, str]] = []
        encode_calls: list[str] = []

        def fake_upscale(lat, h, w, _path):
            upscale_calls.append(tuple(lat.shape))
            order_log.append("upscale")
            return torch.ones((lat.shape[0], lat.shape[1], lat.shape[2], h, w), dtype=torch.float32)

        patched_regen = _FakeUnet(tag="regen2k_patched")

        def fake_apply_lora_to_unet(unet, path):
            lora_patch_calls.append((unet, path))
            order_log.append("apply_lora")
            return patched_regen, 364

        def fake_encode(_p, _e, text, negative=False):
            encode_calls.append(text)
            order_log.append(f"encode:{text}")
            return f"cond:{text}"

        req = types.SimpleNamespace(width=128, height=128, frames=39, include_audio=True, output="Video")
        settings = video_hires.VideoHiresSettings(
            scale=video_hires.SCALE_FROM_LATENT,
            refiner=video_hires.REFINER_REGEN_2K,
            steps=2,
            strength=0.75,
            keep_audio=True,
        )
        p = types.SimpleNamespace(cfg_scale=2.0, prompt=prompts[0], negative_prompt="bad", h3_state=H3RunState(captured_sample_call={
                "kind": "sample",
                "args": (None, torch.zeros(1, 1, 1, 8), "cond:beat A", "uc0"),
                "kwargs": {},
            }))
        first_v = torch.ones((1, 24, 12, 8, 8), dtype=torch.float32)
        first_a = torch.full((1, 32, 2, 65), 0.25, dtype=torch.float32)

        with (
            patch.dict(sys.modules, stubs),
            patch.object(detail, "upscale_latent", side_effect=fake_upscale),
            patch.object(detail, "apply_lora_to_unet", side_effect=fake_apply_lora_to_unet),
            patch("forge_h3.continuation_runner.encode_window_conditioning", side_effect=fake_encode),
            patch.object(media, "StreamingVideoWriter", _FakeStreamingWriter),
            tempfile.TemporaryDirectory() as tmp,
        ):
            out_mp4 = Path(tmp) / "clip.mp4"
            ckpt = extend.continuation_path_for(out_mp4)
            full_ckpt = extend.full_latent_path_for(out_mp4)
            stream_res: dict = {}

            res = video_hires.run_from_latent_windows(
                p, req, settings, engine,
                source_state=source,
                windows=wins,
                prompts=prompts,
                first_frames=None,
                first_audio=None,
                first_video_latent=first_v,
                first_audio_latent=first_a,
                upscaler_path="upscaler.safetensors",
                regen_lora="regen2k.safetensors",
                crossfade_frames=6,
                checkpoint_path=ckpt,
                full_checkpoint_path=full_ckpt,
                save_latent=True,
                save_full_latent=True,
                setup_attention_fn=lambda _p: None,
                reserve_video_fn=lambda _p: None,
                stream_output_path=out_mp4,
                stream_ffmpeg="ffmpeg",
                stream_infotext="meta-info",
                stream_fps=24,
                stream_result=stream_res,
            )

            acc_frames, _acc_audio, last_v, _last_a, full_v, full_a, specs, completed, last_seed, interrupted = res

            self.assertFalse(interrupted)
            self.assertEqual(completed, 4)
            self.assertEqual(last_seed, 103)
            # Phase 0: unique prompts ("beat B", "beat C") encoded upfront BEFORE Phase 1 upscale & Phase 2 sampling.
            self.assertEqual(encode_calls, ["beat B", "beat C"])
            self.assertEqual(
                order_log,
                ["encode:beat B", "encode:beat C", "upscale", "apply_lora", "sample:cond:beat B", "sample:cond:beat C", "sample:cond:beat B"],
            )
            # Phase 1: LatentUpscaler3D ran ONCE across all remaining windows.
            self.assertEqual(len(upscale_calls), 1)
            self.assertEqual(upscale_calls[0][2], source.video_latent.shape[2])
            # Phase 2: regen_unet patched ONCE from original UNet and reused identically across all 3 windows.
            self.assertEqual(len(lora_patch_calls), 1)
            self.assertIs(lora_patch_calls[0][0], orig_unet)
            self.assertEqual(len(seen_unets), 3)
            self.assertTrue(all(u is patched_regen for u in seen_unets))
            # KModel stayed resident between windows: end_sampling(evict_lora=False) on each window, True in finally.
            end_flags = [val for kind, val in events if kind == "end_sampling"]
            self.assertEqual(end_flags[:3], [False, False, False])
            self.assertTrue(end_flags[3])
            # Zero per-window decode_first_stage calls in Phase 2!
            self.assertEqual(engine.decode_first_stage_calls, 0)
            # Phase 3: KModel unloaded once, Video VAE decoded stitched full_video_latent ONCE via emit_chunk, Audio VAE ONCE!
            self.assertGreaterEqual(len(mm_unloads), 1)
            expected_lat_t = 12 + 5 * 3  # 27 latents = 90 frames
            expected_px = extend.pixel_frames(expected_lat_t)
            self.assertEqual(tuple(full_v.shape), (1, 24, expected_lat_t, 8, 8))
            self.assertEqual(tuple(last_v.shape), (1, 24, 12, 8, 8))
            self.assertEqual(len(v_model.calls), 1)
            self.assertEqual(v_model.calls[0], ((1, 24, expected_lat_t, 8, 8), True))
            self.assertEqual(len(a_model.calls), 1)
            self.assertEqual(tuple(full_a.shape), a_model.calls[0])
            # StreamingVideoWriter received exact 90 frames, finalized with audio and metadata.
            self.assertEqual(len(_FakeStreamingWriter.instances), 1)
            w = _FakeStreamingWriter.instances[0]
            self.assertTrue(w.finalized)
            self.assertFalse(w.aborted)
            self.assertEqual(w.frame_count, expected_px)
            self.assertEqual(w.finalize_args["metadata"], "meta-info")
            self.assertIsNotNone(w.finalize_args["audio_shape"])
            # 1-frame preview thumbnail returned; stream_result populated accurately.
            self.assertEqual(tuple(acc_frames.shape), (1, 128, 128, 3))
            self.assertTrue(stream_res["wrote_video"])
            self.assertEqual(stream_res["output_path"], out_mp4)
            self.assertEqual(stream_res["total_frames"], expected_px)
            self.assertTrue(stream_res["wrote_final_full"])
            self.assertEqual(len(specs), 4)
            self.assertTrue(full_ckpt.is_file())
            self.assertEqual(extend.inspect_checkpoint(full_ckpt).previous_video, "clip.mp4")

    def test_phase3_streaming_vae_oom_retry_aborts_and_recreates_writer_without_duplicates(self):
        from forge_h3 import detail, extend, media, video_hires
        from forge_h3.native import oom_recovery

        wins, source = _make_windows(3)
        v_model = _FakeVideoVAEModel(fail_oom_once=True, chunk_size=10)
        engine, _, a_model, _, _ = _build_decoupled_engine(video_vae_model=v_model)
        engine.prepare(39, 128, 128, 100)

        class _Sampler:
            def sample_img2img(self, _p, x, *_a, **_k):
                return x

        stubs, _shared, _events, _unloads = self._make_runtime_patches(_Sampler())
        req = types.SimpleNamespace(width=128, height=128, frames=39, include_audio=True, output="Video")
        settings = video_hires.VideoHiresSettings(scale=video_hires.SCALE_FROM_LATENT, steps=2, strength=0.55)
        p = types.SimpleNamespace(cfg_scale=1.0, prompt="scene 1", negative_prompt="", h3_state=H3RunState(captured_sample_call={
                "kind": "sample",
                "args": (None, torch.zeros(1, 1, 1, 8), "c0", "uc0"),
                "kwargs": {},
            }))
        first_v = torch.ones((1, 24, 12, 8, 8), dtype=torch.float32)
        first_a = torch.full((1, 32, 2, 65), 0.25, dtype=torch.float32)

        with (
            patch.dict(sys.modules, stubs),
            patch.object(detail, "upscale_latent", side_effect=lambda lat, h, w, _p: torch.ones((1, 24, lat.shape[2], h, w))),
            patch("forge_h3.continuation_runner.encode_window_conditioning", return_value="c"),
            patch.object(media, "StreamingVideoWriter", _FakeStreamingWriter),
            tempfile.TemporaryDirectory() as tmp,
        ):
            out_mp4 = Path(tmp) / "retry.mp4"
            stream_res: dict = {}
            video_hires.run_from_latent_windows(
                p, req, settings, engine,
                source_state=source,
                windows=wins,
                prompts=["scene 1", "scene 2", "scene 3"],
                first_frames=None,
                first_audio=None,
                first_video_latent=first_v,
                first_audio_latent=first_a,
                upscaler_path="u.safetensors",
                regen_lora=None,
                crossfade_frames=6,
                checkpoint_path=extend.continuation_path_for(out_mp4),
                full_checkpoint_path=extend.full_latent_path_for(out_mp4),
                save_latent=False,
                save_full_latent=False,
                setup_attention_fn=lambda _p: None,
                reserve_video_fn=lambda _p: None,
                stream_output_path=out_mp4,
                stream_ffmpeg="ffmpeg",
                stream_infotext="",
                stream_fps=24,
                stream_result=stream_res,
            )

        expected_px = extend.pixel_frames(22)  # 3 windows -> 22 lat -> 73 px frames
        self.assertEqual(len(v_model.calls), 2)
        self.assertEqual(len(a_model.calls), 1)
        self.assertEqual(oom_recovery.vae_max_tile_batch(), 1)
        # Attempt 1 writer was aborted cleanly; Attempt 2 writer wrote exact 73 frames with zero duplication.
        self.assertEqual(len(_FakeStreamingWriter.instances), 2)
        w1, w2 = _FakeStreamingWriter.instances
        self.assertTrue(w1.aborted)
        self.assertFalse(w1.finalized)
        self.assertFalse(w2.aborted)
        self.assertTrue(w2.finalized)
        self.assertEqual(w2.frame_count, expected_px)
        self.assertEqual(stream_res["total_frames"], expected_px)
        self.assertTrue(stream_res["wrote_video"])

    def test_phase3_error_aborts_writer_and_flushes_h3full_checkpoint(self):
        from forge_h3 import detail, extend, media, video_hires

        wins, source = _make_windows(3)
        v_model = _FakeVideoVAEModel(fail_error=ValueError("boom in VAE"))
        engine, _, _, _, _ = _build_decoupled_engine(video_vae_model=v_model)
        engine.prepare(39, 128, 128, 100)

        class _Sampler:
            def sample_img2img(self, _p, x, *_a, **_k):
                return x

        stubs, _shared, _events, _unloads = self._make_runtime_patches(_Sampler())
        req = types.SimpleNamespace(width=128, height=128, frames=39, include_audio=False, output="Video")
        settings = video_hires.VideoHiresSettings(scale=video_hires.SCALE_FROM_LATENT, steps=2, strength=0.55)
        p = types.SimpleNamespace(cfg_scale=1.0, prompt="scene 1", negative_prompt="", h3_state=H3RunState(captured_sample_call={
                "kind": "sample",
                "args": (None, torch.zeros(1, 1, 1, 8), "c0", "uc0"),
                "kwargs": {},
            }))
        first_v = torch.ones((1, 24, 12, 8, 8), dtype=torch.float32)

        with (
            patch.dict(sys.modules, stubs),
            patch.object(detail, "upscale_latent", side_effect=lambda lat, h, w, _p: torch.ones((1, 24, lat.shape[2], h, w))),
            patch("forge_h3.continuation_runner.encode_window_conditioning", return_value="c"),
            patch.object(media, "StreamingVideoWriter", _FakeStreamingWriter),
            tempfile.TemporaryDirectory() as tmp,
        ):
            out_mp4 = Path(tmp) / "err.mp4"
            full_ckpt = extend.full_latent_path_for(out_mp4)
            with self.assertRaisesRegex(ValueError, "boom in VAE"):
                video_hires.run_from_latent_windows(
                    p, req, settings, engine,
                    source_state=source,
                    windows=wins,
                    prompts=["scene 1", "scene 2", "scene 3"],
                    first_frames=None,
                    first_audio=None,
                    first_video_latent=first_v,
                    first_audio_latent=None,
                    upscaler_path="u.safetensors",
                    regen_lora=None,
                    crossfade_frames=6,
                    checkpoint_path=extend.continuation_path_for(out_mp4),
                    full_checkpoint_path=full_ckpt,
                    save_latent=True,
                    save_full_latent=True,
                    setup_attention_fn=lambda _p: None,
                    reserve_video_fn=lambda _p: None,
                    stream_output_path=out_mp4,
                    stream_ffmpeg="ffmpeg",
                    stream_infotext="",
                    stream_fps=24,
                    stream_result={},
                )
            self.assertEqual(len(_FakeStreamingWriter.instances), 1)
            self.assertTrue(_FakeStreamingWriter.instances[0].aborted)
            # Even though Phase 3 crashed, finally: flushed the 3 refined windows to .h3full!
            self.assertTrue(full_ckpt.is_file())
            self.assertEqual(len(extend.inspect_checkpoint(full_ckpt).window_specs), 3)

    def test_mid_loop_interrupt_after_window_2_of_5_still_decodes_exports_and_flushes_h3full(self):
        from forge_h3 import detail, extend, media, video_hires

        wins, source = _make_windows(5)
        engine, v_model, a_model, _, _ = _build_decoupled_engine()
        engine.prepare(39, 128, 128, 100)
        sample_count = 0

        class _InterruptingSampler:
            def sample_img2img(self, _p, x, *_a, **_k):
                nonlocal sample_count
                sample_count += 1
                # Interrupt right after Window 2 finishes (so Window 3 never runs).
                if sample_count == 1:
                    fake_shared.state.interrupted = True
                return x

        stubs, fake_shared, _events, _unloads = self._make_runtime_patches(_InterruptingSampler())
        req = types.SimpleNamespace(width=128, height=128, frames=39, include_audio=True, output="Video")
        settings = video_hires.VideoHiresSettings(scale=video_hires.SCALE_FROM_LATENT, steps=2, strength=0.55, keep_audio=True)
        p = types.SimpleNamespace(cfg_scale=1.0, prompt="scene 1", negative_prompt="", h3_state=H3RunState(captured_sample_call={
                "kind": "sample",
                "args": (None, torch.zeros(1, 1, 1, 8), "c0", "uc0"),
                "kwargs": {},
            }))
        first_v = torch.ones((1, 24, 12, 8, 8), dtype=torch.float32)
        first_a = torch.full((1, 32, 2, 65), 0.25, dtype=torch.float32)

        with (
            patch.dict(sys.modules, stubs),
            patch.object(detail, "upscale_latent", side_effect=lambda lat, h, w, _p: torch.ones((1, 24, lat.shape[2], h, w))),
            patch("forge_h3.continuation_runner.encode_window_conditioning", return_value="c"),
            patch.object(media, "StreamingVideoWriter", _FakeStreamingWriter),
            tempfile.TemporaryDirectory() as tmp,
        ):
            out_mp4 = Path(tmp) / "partial.mp4"
            full_ckpt = extend.full_latent_path_for(out_mp4)
            stream_res: dict = {}
            # Note: interrupt happens DURING Window 2 sampling -> let's interrupt AFTER Window 2 completes by
            # triggering interrupt when Window 3 starts instead!
            fake_shared.state.interrupted = False

            orig_save = extend.save_single_window_checkpoint
            cont_saves = 0

            def interrupt_after_win2(*args, **kwargs):
                nonlocal cont_saves
                cont_saves += 1
                res = orig_save(*args, **kwargs)
                if cont_saves == 2:
                    # Window 1 + Window 2 saved -> user hits Interrupt before Window 3!
                    fake_shared.state.interrupted = True
                return res

            # Replace sampler so it doesn't interrupt mid-Window 2.
            stubs["modules.sd_samplers"].create_sampler = lambda _n, _e: types.SimpleNamespace(
                sample_img2img=lambda _p, x, *_a, **_k: x
            )

            with patch.object(extend, "save_single_window_checkpoint", side_effect=interrupt_after_win2):
                res = video_hires.run_from_latent_windows(
                    p, req, settings, engine,
                    source_state=source,
                    windows=wins,
                    prompts=[f"scene {i + 1}" for i in range(5)],
                    first_frames=None,
                    first_audio=None,
                    first_video_latent=first_v,
                    first_audio_latent=first_a,
                    upscaler_path="u.safetensors",
                    regen_lora=None,
                    crossfade_frames=6,
                    checkpoint_path=extend.continuation_path_for(out_mp4),
                    full_checkpoint_path=full_ckpt,
                    save_latent=True,
                    save_full_latent=True,
                    setup_attention_fn=lambda _p: None,
                    reserve_video_fn=lambda _p: None,
                    stream_output_path=out_mp4,
                    stream_ffmpeg="ffmpeg",
                    stream_infotext="partial-meta",
                    stream_fps=24,
                    stream_result=stream_res,
                )

            acc_frames, _acc_audio, _lv, _la, full_v, full_a, specs, completed, _last_seed, interrupted = res
            self.assertTrue(interrupted)
            self.assertEqual(completed, 2)
            # 2 completed windows: 12 + 5 = 17 latents = 56 px frames.
            self.assertEqual(tuple(full_v.shape), (1, 24, 17, 8, 8))
            self.assertEqual(len(specs), 2)
            # Pinned audio sliced to exact 56-frame duration (round(56/24*40) = 93 steps).
            expected_audio_t = round(56 / 24.0 * 40)
            self.assertEqual(tuple(full_a.shape), (1, 32, 2, expected_audio_t))
            self.assertEqual(len(v_model.calls), 1)
            self.assertEqual(v_model.calls[0][0], (1, 24, 17, 8, 8))
            self.assertEqual(len(a_model.calls), 1)
            self.assertEqual(a_model.calls[0], (1, 32, 2, expected_audio_t))
            # Partial clip still exported cleanly even though shared.state.interrupted is True!
            self.assertTrue(stream_res["wrote_video"])
            self.assertEqual(stream_res["total_frames"], 56)
            self.assertTrue(stream_res["wrote_final_full"])
            self.assertEqual(tuple(acc_frames.shape), (1, 128, 128, 3))
            self.assertTrue(full_ckpt.is_file())
            self.assertEqual(len(extend.inspect_checkpoint(full_ckpt).window_specs), 2)

    def test_throttled_h3full_checkpoints_and_finalize_deduplication(self):
        from forge_h3 import (
            detail,
            extend,
            integration,
            media,
            recent_latents,
            video_hires,
        )

        # 9 windows: .h3cont written on every window (1..9), .h3full written at windows 4, 8, and final (3 writes total).
        wins, source = _make_windows(9)
        engine, _, _, _, _ = _build_decoupled_engine()
        engine.prepare(39, 128, 128, 100)

        class _Sampler:
            def sample_img2img(self, _p, x, *_a, **_k):
                return x

        stubs, _shared, _events, _unloads = self._make_runtime_patches(_Sampler())
        req = types.SimpleNamespace(width=128, height=128, frames=39, include_audio=False, output="Video")
        settings = video_hires.VideoHiresSettings(scale=video_hires.SCALE_FROM_LATENT, steps=2, strength=0.55)
        p = types.SimpleNamespace(cfg_scale=1.0, prompt="scene 1", negative_prompt="", h3_state=H3RunState(captured_sample_call={
                "kind": "sample",
                "args": (None, torch.zeros(1, 1, 1, 8), "c0", "uc0"),
                "kwargs": {},
            }))
        first_v = torch.ones((1, 24, 12, 8, 8), dtype=torch.float32)

        cont_write_indices: list[int] = []
        full_write_indices: list[int] = []
        orig_save_single = extend.save_single_window_checkpoint
        orig_save_full = extend.save_full_clip_checkpoint

        def spy_single(*args, **kwargs):
            cont_write_indices.append(kwargs.get("window_index"))
            return orig_save_single(*args, **kwargs)

        def spy_full(*args, **kwargs):
            full_write_indices.append(kwargs.get("window_index"))
            return orig_save_full(*args, **kwargs)

        with (
            patch.dict(sys.modules, stubs),
            patch.object(detail, "upscale_latent", side_effect=lambda lat, h, w, _p: torch.ones((1, 24, lat.shape[2], h, w))),
            patch("forge_h3.continuation_runner.encode_window_conditioning", return_value="c"),
            patch.object(media, "StreamingVideoWriter", _FakeStreamingWriter),
            patch.object(extend, "save_single_window_checkpoint", side_effect=spy_single),
            patch.object(extend, "save_full_clip_checkpoint", side_effect=spy_full),
            tempfile.TemporaryDirectory() as tmp,
        ):
            root = Path(tmp).resolve()
            out_mp4 = root / "long.mp4"
            ckpt = extend.continuation_path_for(out_mp4)
            full_ckpt = extend.full_latent_path_for(out_mp4)
            stream_res: dict = {}

            res = video_hires.run_from_latent_windows(
                p, req, settings, engine,
                source_state=source,
                windows=wins,
                prompts=[f"scene {i + 1}" for i in range(9)],
                first_frames=None,
                first_audio=None,
                first_video_latent=first_v,
                first_audio_latent=None,
                upscaler_path="u.safetensors",
                regen_lora=None,
                crossfade_frames=6,
                checkpoint_path=ckpt,
                full_checkpoint_path=full_ckpt,
                save_latent=True,
                save_full_latent=True,
                setup_attention_fn=lambda _p: None,
                reserve_video_fn=lambda _p: None,
                stream_output_path=out_mp4,
                stream_ffmpeg="ffmpeg",
                stream_infotext="",
                stream_fps=24,
                stream_result=stream_res,
            )

            self.assertEqual(cont_write_indices, list(range(1, 10)))
            self.assertEqual(full_write_indices, [4, 8, 9])
            self.assertTrue(stream_res["wrote_final_full"])

            # Now verify _finalize_continuation_checkpoints deduplicates the .h3full write when wrote_final_full=True!
            recent_latents.clear_recent()
            processed = types.SimpleNamespace(comments="")
            cont = extend.ContinuationSettings(save_latent=True, save_full_latent=True)
            saved_l, saved_f = integration._finalize_continuation_checkpoints(
                p=p,
                processed=processed,
                request=req,
                generation=types.SimpleNamespace(seed=100),
                continuation=cont,
                cont_source=None,
                end_source=None,
                checkpoint_path=ckpt,
                full_checkpoint_path=full_ckpt,
                final_video_path=out_mp4,
                total_frames=stream_res["total_frames"],
                saved_window_index=9,
                stitched_prev="",
                stitched_end="",
                completed_windows=9,
                last_seed=res[8],
                last_video_latent=res[2],
                last_audio_latent=None,
                full_video_latent=res[4],
                full_audio_latent=None,
                full_window_specs=res[6],
                relative_paths=True,
                video_roots=(root,),
                wrote_final_full=True,
            )
            # Still exactly 3 .h3full writes — NO redundant 4th rewrite!
            self.assertEqual(full_write_indices, [4, 8, 9])
            self.assertTrue(saved_l)
            self.assertEqual(saved_f, str(full_ckpt.resolve()))
            self.assertIn("H3 full latent saved to", processed.comments)
            self.assertEqual(recent_latents.latest_saved(prefer_full=True), str(full_ckpt.resolve()))

            # When stitched_prev is non-empty, _finalize_continuation_checkpoints MUST still write the combined .h3full.
            integration._finalize_continuation_checkpoints(
                p=p,
                processed=processed,
                request=req,
                generation=types.SimpleNamespace(seed=100),
                continuation=cont,
                cont_source=None,
                end_source=None,
                checkpoint_path=ckpt,
                full_checkpoint_path=full_ckpt,
                final_video_path=out_mp4,
                total_frames=stream_res["total_frames"],
                saved_window_index=9,
                stitched_prev="prev.mp4",
                stitched_end="",
                completed_windows=9,
                last_seed=res[8],
                last_video_latent=res[2],
                last_audio_latent=None,
                full_video_latent=res[4],
                full_audio_latent=None,
                full_window_specs=res[6],
                relative_paths=True,
                video_roots=(root,),
                wrote_final_full=True,
            )
            self.assertEqual(full_write_indices, [4, 8, 9, 9])

    def test_fallback_to_per_window_path_when_desmear_or_better_sound_active(self):
        from forge_h3 import detail, extend, integration, temporal_desmear, video_hires

        wins, source = _make_windows(3)

        class _Sampler:
            def sample_img2img(self, _p, x, *_a, **_k):
                return x

        # 1) Better Sound active -> NOW decoupled (Phase 3 streams downscaled proxy frames and runs redo_with_engine once).
        engine_bs, v_model_bs, a_model_bs, _, _ = _build_decoupled_engine(better_sound=True)
        engine_bs.prepare(39, 128, 128, 100)
        stubs, _shared, _events, _unloads = self._make_runtime_patches(_Sampler())
        req = types.SimpleNamespace(width=128, height=128, frames=39, include_audio=True, output="Video")
        settings = video_hires.VideoHiresSettings(scale=video_hires.SCALE_FROM_LATENT, steps=2, strength=0.55)
        p_bs = types.SimpleNamespace(cfg_scale=1.0, prompt="scene 1", negative_prompt="", h3_state=H3RunState(captured_sample_call={
                "kind": "sample",
                "args": (None, torch.zeros(1, 1, 1, 8), "c0", "uc0"),
                "kwargs": {},
            }, video_hires=VideoHiresRunState(settings=settings, windows=wins, source=source), desmear=DesmearRunState(settings=None, model_path=None)))
        self.assertTrue(integration._is_from_latent_decoupled_eligible(p_bs, req, engine_bs))

        from forge_h3 import media
        from forge_h3.native import better_sound as bs_mod

        redo_calls = []
        redone_audio = torch.full((1, 32, 2, 65), 0.25)

        def _fake_redo(eng, proxy_frames, aud):
            redo_calls.append((tuple(proxy_frames.shape), tuple(aud.shape)))
            return redone_audio

        with (
            patch.dict(sys.modules, stubs),
            patch.object(detail, "upscale_latent", side_effect=lambda lat, h, w, _p: torch.ones((1, 24, lat.shape[2], h, w))),
            patch("forge_h3.continuation_runner.encode_window_conditioning", return_value="c"),
            patch.object(bs_mod, "redo_with_engine", side_effect=_fake_redo),
            patch.object(media, "StreamingVideoWriter", _FakeStreamingWriter),
            tempfile.TemporaryDirectory() as tmp,
        ):
            stream_res: dict = {}
            res = video_hires.run_from_latent_windows(
                p_bs, req, settings, engine_bs,
                source_state=source,
                windows=wins,
                prompts=["scene 1", "scene 2", "scene 3"],
                first_frames=None,
                first_audio=None,
                first_video_latent=None,
                first_audio_latent=None,
                upscaler_path="u.safetensors",
                regen_lora=None,
                crossfade_frames=6,
                checkpoint_path=Path(tmp) / "out.h3cont.safetensors",
                full_checkpoint_path=Path(tmp) / "out.h3full.safetensors",
                save_latent=False,
                save_full_latent=False,
                setup_attention_fn=lambda _p: None,
                reserve_video_fn=lambda _p: None,
                stream_output_path=Path(tmp) / "out.mp4",
                stream_result=stream_res,
            )
            self.assertEqual(res[7], 3)
            self.assertEqual(engine_bs.decode_first_stage_calls, 0)
            self.assertEqual(len(v_model_bs.calls), 1)
            self.assertEqual(len(redo_calls), 1)
            # Proxy frames are [3, T, sh, sw] downscaled to better_sound.small_size
            sw, sh = bs_mod.small_size(128, 128)
            self.assertEqual(redo_calls[0][0][0], 3)
            self.assertEqual(redo_calls[0][0][2:], (sh, sw))
            self.assertEqual(len(a_model_bs.calls), 1)
            self.assertTrue(stream_res["wrote_video"])

        # 2) De-Smear active -> NOW decoupled (full-clip De-Smear once, single-pass VAE decode with hold collapse).
        engine_ds, v_model_ds, a_model_ds, _, _ = _build_decoupled_engine(better_sound=False)
        engine_ds.prepare(39, 128, 128, 100)
        desmear_cfg = temporal_desmear.DesmearSettings(mode=temporal_desmear.MODE_AUTO, steps=2, output_48fps=False)
        p_ds = types.SimpleNamespace(cfg_scale=1.0, prompt="scene 1", negative_prompt="", h3_state=H3RunState(captured_sample_call={
                "kind": "sample",
                "args": (None, torch.zeros(1, 1, 1, 8), "c0", "uc0"),
                "kwargs": {},
            }, video_hires=VideoHiresRunState(settings=settings, windows=wins, source=source), desmear=DesmearRunState(settings=desmear_cfg, model_path="desmear.safetensors")))
        self.assertTrue(integration._is_from_latent_decoupled_eligible(p_ds, req, engine_ds))

        desmear_calls = []
        upscale_calls = []
        pin_states_seen = []

        class _TrackGuideSampler:
            def sample_img2img(self, _p, x, *_a, **_k):
                gen = engine_ds.generation
                pv = getattr(gen, "pinned_video", None)
                vm = getattr(gen, "video_denoise_mask", None)
                pin_states_seen.append((
                    engine_ds.guide_latents,
                    pv.clone() if pv is not None else None,
                    vm.clone() if vm is not None else None,
                ))
                return x

        ds_stubs, _ds_shared, _ds_events, _ds_unloads = self._make_runtime_patches(_TrackGuideSampler())
        full_src_frames = extend.pixel_frames(int(source.video_latent.shape[2]))
        full_holds = temporal_desmear.build_block_holds(full_src_frames, [1, 2, 1, 1, 1])
        dil_lat_t = extend.latent_frames(sum(full_holds))

        def _fake_desmear(v, _a, **_k):
            desmear_calls.append(tuple(v.shape))
            return torch.full((1, 24, dil_lat_t, v.shape[-2], v.shape[-1]), 0.5), full_holds

        from forge_h3 import media

        with (
            patch.dict(sys.modules, ds_stubs),
            patch.object(detail, "upscale_latent", side_effect=lambda lat, h, w, _p: (
                upscale_calls.append(tuple(lat.shape)) or torch.ones((1, 24, lat.shape[2], h, w))
            )),
            patch.object(temporal_desmear, "desmear_latent", side_effect=_fake_desmear),
            patch("forge_h3.continuation_runner.encode_window_conditioning", return_value="c"),
            patch.object(media, "StreamingVideoWriter", _FakeStreamingWriter),
            tempfile.TemporaryDirectory() as tmp,
        ):
            stream_res_ds: dict = {}
            full_ckpt = Path(tmp) / "out_ds.h3full.safetensors"
            res_ds = video_hires.run_from_latent_windows(
                p_ds, req, settings, engine_ds,
                source_state=source,
                windows=wins,
                prompts=["scene 1", "scene 2", "scene 3"],
                first_frames=None,
                first_audio=None,
                first_video_latent=None,
                first_audio_latent=None,
                upscaler_path="u.safetensors",
                regen_lora=None,
                crossfade_frames=6,
                checkpoint_path=Path(tmp) / "out_ds.h3cont.safetensors",
                full_checkpoint_path=full_ckpt,
                save_latent=True,
                save_full_latent=True,
                setup_attention_fn=lambda _p: None,
                reserve_video_fn=lambda _p: None,
                desmear=desmear_cfg,
                desmear_model="desmear.safetensors",
                stream_output_path=Path(tmp) / "out_ds.mp4",
                stream_result=stream_res_ds,
            )
            # Full-clip De-Smear ran ONCE; upscaler ran ONCE on the dilated clip.
            self.assertEqual(len(desmear_calls), 1)
            self.assertEqual(desmear_calls[0][2], int(source.video_latent.shape[2]))
            self.assertEqual(len(upscale_calls), 1)
            self.assertEqual(upscale_calls[0][2], dil_lat_t)
            # Zero per-window VAE decodes; single Phase 3 streaming Video VAE decode with keep_frame_indices.
            self.assertEqual(engine_ds.decode_first_stage_calls, 0)
            self.assertEqual(len(v_model_ds.calls), 1)
            self.assertIsNotNone(v_model_ds.keep_calls[0])
            self.assertEqual(
                v_model_ds.keep_calls[0],
                temporal_desmear.hold_map_frame_indices(full_holds, multiplier=1),
            )
            self.assertTrue(stream_res_ds["wrote_video"])
            self.assertFalse(stream_res_ds["wrote_final_full"])
            # Every refined subchunk after the first MUST pin overlap in-place with no redundant cond tail_guide.
            if len(pin_states_seen) > 1:
                ov_lat_ds = extend.overlap_latent_t(22)
                feather_ds = min(3, max(0, ov_lat_ds - 2))
                hard_pin_ds = ov_lat_ds - feather_ds
                for gl, pv, vm in pin_states_seen[1:]:
                    self.assertIsNone(gl)
                    self.assertIsNotNone(pv)
                    self.assertIsNotNone(vm)
                    self.assertTrue(torch.all(vm[:, :, :hard_pin_ds] == 0.0))
                    if feather_ds > 0:
                        ramp = vm[0, 0, hard_pin_ds:ov_lat_ds, 0, 0]
                        expected_ramp = torch.linspace(
                            1.0 / (feather_ds + 1), feather_ds / (feather_ds + 1), feather_ds
                        )
                        torch.testing.assert_close(ramp, expected_ramp, atol=1e-6, rtol=1e-6)
                    self.assertTrue(torch.all(vm[:, :, ov_lat_ds:] == 1.0))
            # Dilated latents are NEVER persisted as 24fps checkpoints.
            self.assertIsNone(res_ds[2])
            self.assertIsNone(res_ds[4])
            self.assertFalse(full_ckpt.exists())
            self.assertEqual(len(a_model_ds.calls), 1)

    def test_from_latent_phase2_pins_refined_tail_inplace_and_masks_noise(self):
        from forge_h3 import detail, extend, media, video_hires

        wins, source = _make_windows(3, prompts=["a", "a", "a"])
        settings = video_hires.VideoHiresSettings(
            scale=video_hires.SCALE_FROM_LATENT,
            refiner=video_hires.REFINER_CURRENT,
            steps=2,
            strength=0.55,
            keep_audio=False,
            source_latent=str(source.path),
        )
        req = types.SimpleNamespace(width=64, height=64, include_audio=False, output="Video")
        engine, _v_model, _a_model, _, _ = _build_decoupled_engine()
        engine.prepare(wins[0].frames, 64, 64, 42)
        upscaled_source = torch.full((1, 24, int(source.video_latent.shape[2]), 4, 4), 1.0)
        p = types.SimpleNamespace(cfg_scale=1.0, seed=42, n_iter=1, prompt="a", negative_prompt="", h3_state=H3RunState(captured_sample_call={
                "kind": "sample",
                "args": (None, torch.zeros(1, 1, 1, 8), "c0", "uc0"),
                "kwargs": {},
            }, video_hires=VideoHiresRunState(settings=settings, source=source, windows=wins, prompts=["a", "a", "a"], cache=DecoupledHiresCache(upscaled_source=(0, upscaled_source), cond_cache={("a", False, False): "c0"}, uc_cache={("", False, False): "uc0"}))))
        seen = []

        class _PinInspectSampler:
            def sample_img2img(self, _p, packed_dev, stage2_noise, *_a, **_k):
                gen = engine.generation
                v_in, _ = gen.shapes.unpack(packed_dev[:1])
                n_v, _ = gen.shapes.unpack(stage2_noise[:1])
                pv = getattr(gen, "pinned_video", None)
                vm = getattr(gen, "video_denoise_mask", None)
                seen.append({
                    "guide_latents": engine.guide_latents,
                    "v_in": v_in.clone(),
                    "n_v": n_v.clone(),
                    "pinned_video": pv.clone() if pv is not None else None,
                    "video_denoise_mask": vm.clone() if vm is not None else None,
                })
                # Window 2 outputs distinct value 3.0 so Window 3's overlap prefix is unmistakable.
                fill = 3.0 if len(seen) == 1 else 5.0
                out_v = torch.full_like(v_in, fill)
                out_a = torch.zeros(gen.shapes.audio, dtype=v_in.dtype, device=v_in.device)
                return gen.shapes.pack(out_v, out_a)

        first_win_lat = torch.full((1, 24, wins[0].end_lat - wins[0].start_lat, 4, 4), 7.0)
        stubs, _shared, _events, _unloads = self._make_runtime_patches(_PinInspectSampler())
        with (
            patch.dict(sys.modules, stubs),
            patch.object(detail, "upscale_latent", side_effect=lambda lat, h, w, _p: torch.ones((1, 24, lat.shape[2], h, w))),
            patch("forge_h3.continuation_runner.encode_window_conditioning", return_value="c"),
            patch.object(media, "StreamingVideoWriter", _FakeStreamingWriter),
            tempfile.TemporaryDirectory() as tmp,
        ):
            video_hires.run_from_latent_windows(
                p, req, settings, engine,
                source_state=source,
                windows=wins,
                prompts=["a", "a", "a"],
                first_frames=None,
                first_audio=None,
                first_video_latent=first_win_lat,
                first_audio_latent=None,
                upscaler_path="u.safetensors",
                regen_lora=None,
                crossfade_frames=6,
                checkpoint_path=Path(tmp) / "out.h3cont.safetensors",
                full_checkpoint_path=Path(tmp) / "out.h3full.safetensors",
                save_latent=False,
                save_full_latent=False,
                setup_attention_fn=lambda _p: None,
                reserve_video_fn=lambda _p: None,
                stream_output_path=Path(tmp) / "out.mp4",
                stream_result={},
            )

        self.assertEqual(len(seen), 2)
        # Window 2 (seen[0]) splices Window 1's refined tail (7.0) into prefix, keeps suffix (1.0), masks noise
        # bit-exact, drops redundant tail_guide cond keyframe, and leaves upscaled_source untouched.
        ov_lat = extend.overlap_latent_t(wins[1].overlap_frames)
        feather = min(3, max(0, ov_lat - 2))
        hard_pin = ov_lat - feather
        expected_ramp = torch.linspace(1.0 / (feather + 1), feather / (feather + 1), feather)
        w1 = seen[0]
        self.assertIsNone(w1["guide_latents"])
        self.assertIsNotNone(w1["pinned_video"])
        self.assertIsNotNone(w1["video_denoise_mask"])
        self.assertTrue(torch.all(w1["v_in"][:, :, :ov_lat] == 7.0))
        self.assertTrue(torch.all(w1["v_in"][:, :, ov_lat:] == 1.0))
        self.assertTrue(torch.all(w1["n_v"][:, :, :hard_pin] == 7.0))
        self.assertFalse(torch.all(w1["n_v"][:, :, ov_lat:] == 7.0))
        self.assertTrue(torch.all(w1["video_denoise_mask"][:, :, :hard_pin] == 0.0))
        torch.testing.assert_close(w1["video_denoise_mask"][0, 0, hard_pin:ov_lat, 0, 0], expected_ramp, atol=1e-6, rtol=1e-6)
        self.assertTrue(torch.all(w1["video_denoise_mask"][:, :, ov_lat:] == 1.0))
        # Window 3 (seen[1]) splices Window 2's refined tail (3.0).
        ov_lat_2 = extend.overlap_latent_t(wins[2].overlap_frames)
        feather_2 = min(3, max(0, ov_lat_2 - 2))
        hard_pin_2 = ov_lat_2 - feather_2
        self.assertIsNone(seen[1]["guide_latents"])
        self.assertTrue(torch.all(seen[1]["v_in"][:, :, :ov_lat_2] == 3.0))
        self.assertTrue(torch.all(seen[1]["n_v"][:, :, :hard_pin_2] == 3.0))
        # Pinning fields are cleared in finally and upscaled_source is never mutated in-place.
        self.assertIsNone(getattr(engine.generation, "pinned_video", None))
        self.assertIsNone(getattr(engine.generation, "video_denoise_mask", None))
        self.assertTrue(torch.all(upscaled_source == 1.0))

        # Verify _refine_video_chunked multi-chunk in-place pinning as well.
        chunk_seen = []

        class _ChunkPinSampler:
            def sample_img2img(self, _p, packed_dev, stage2_noise, *_a, **_k):
                gen = engine.generation
                v_in, _ = gen.shapes.unpack(packed_dev[:1])
                n_v, _ = gen.shapes.unpack(stage2_noise[:1])
                vm = getattr(gen, "video_denoise_mask", None)
                chunk_seen.append((
                    v_in.clone(),
                    n_v.clone(),
                    vm.clone() if vm is not None else None,
                ))
                fill = 9.0 if len(chunk_seen) == 1 else 4.0
                out_v = torch.full_like(v_in, fill)
                out_a = torch.zeros(gen.shapes.audio, dtype=v_in.dtype, device=v_in.device)
                return gen.shapes.pack(out_v, out_a)

        chunk_stubs, _, _, _ = self._make_runtime_patches(_ChunkPinSampler())
        big_upscaled = torch.full((1, 24, 17, 4, 4), 2.0)
        with (
            patch.dict(sys.modules, chunk_stubs),
            patch("forge_h3.video_hires_refine.max_refine_latent_frames", return_value=12),
        ):
            video_hires._refine_video_chunked(
                p, engine, settings,
                upscaled_video=big_upscaled,
                win_audio=None,
                frames=extend.pixel_frames(17),
                final_w=64,
                final_h=64,
                seed=99,
                regen_lora=None,
                base_unet=engine.forge_objects.unet,
                cur_c="c0",
                cur_uc="uc0",
                image_cond=None,
                setup_attention_fn=lambda _p: None,
                reserve_video_fn=lambda _p: None,
                reserve_low_rank_fn=None,
                init_dev=torch.device("cpu"),
                init_dtype=torch.float32,
                prepare_engine=True,
            )
        self.assertGreaterEqual(len(chunk_seen), 2)
        ch_ov = extend.overlap_latent_t(extend.DEFAULT_OVERLAP_FRAMES)
        ch_feather = min(3, max(0, ch_ov - 2))
        ch_hard = ch_ov - ch_feather
        self.assertIsNone(chunk_seen[0][2])
        self.assertIsNotNone(chunk_seen[1][2])
        self.assertTrue(torch.all(chunk_seen[1][0][:, :, :ch_ov] == 9.0))
        self.assertTrue(torch.all(chunk_seen[1][0][:, :, ch_ov:] == 2.0))
        self.assertTrue(torch.all(chunk_seen[1][1][:, :, :ch_hard] == 9.0))
        self.assertTrue(torch.all(chunk_seen[1][2][:, :, :ch_hard] == 0.0))
        if ch_feather > 0:
            ch_ramp = torch.linspace(1.0 / (ch_feather + 1), ch_feather / (ch_feather + 1), ch_feather)
            torch.testing.assert_close(chunk_seen[1][2][0, 0, ch_hard:ch_ov, 0, 0], ch_ramp, atol=1e-6, rtol=1e-6)
        self.assertTrue(torch.all(chunk_seen[1][2][:, :, ch_ov:] == 1.0))
        self.assertTrue(torch.all(big_upscaled == 2.0))
        self.assertIsNone(getattr(engine.generation, "pinned_video", None))
        self.assertIsNone(getattr(engine.generation, "video_denoise_mask", None))

    def test_causal_sequential_shares_continuous_noise_and_clears_cache(self):
        from forge_h3 import detail, media, video_hires
        from forge_h3.video_hires_decoupled import _shared_clip_noise

        wins, source = _make_windows(3, prompts=["a", "a", "a"])
        settings = video_hires.VideoHiresSettings(
            scale=video_hires.SCALE_FROM_LATENT,
            refiner=video_hires.REFINER_CURRENT,
            steps=2,
            strength=0.55,
            keep_audio=False,
            source_latent=str(source.path),
        )
        req = types.SimpleNamespace(width=64, height=64, include_audio=False, output="Video")
        engine, _v_model, _a_model, _, _ = _build_decoupled_engine()
        engine.prepare(wins[0].frames, 64, 64, 123)
        upscaled_source = torch.zeros((1, 24, int(source.video_latent.shape[2]), 4, 4))
        expected_noise = _shared_clip_noise(upscaled_source, 123)
        p = types.SimpleNamespace(
            cfg_scale=1.0,
            seed=123,
            n_iter=1,
            prompt="a",
            negative_prompt="",
            h3_state=H3RunState(
                captured_sample_call={
                    "kind": "sample",
                    "args": (None, torch.zeros(1, 1, 1, 8), "c0", "uc0"),
                    "kwargs": {},
                },
                video_hires=VideoHiresRunState(
                    settings=settings,
                    source=source,
                    windows=wins,
                    prompts=["a", "a", "a"],
                    cache=DecoupledHiresCache(
                        upscaled_source=(0, upscaled_source),
                        cond_cache={("a", False, False): "c0"},
                        uc_cache={("", False, False): "uc0"},
                    ),
                ),
            ),
        )
        captured_nv = []

        class _NoiseInspectSampler:
            def sample_img2img(self, _p, packed_dev, stage2_noise, *_a, **_k):
                gen = engine.generation
                n_v, _ = gen.shapes.unpack(stage2_noise[:1])
                vm = getattr(gen, "video_denoise_mask", None)
                captured_nv.append((n_v.clone(), vm.clone() if vm is not None else None))
                v_in, _ = gen.shapes.unpack(packed_dev[:1])
                out_a = torch.zeros(gen.shapes.audio, dtype=v_in.dtype, device=v_in.device)
                return gen.shapes.pack(v_in, out_a)

        first_win_lat = torch.zeros((1, 24, wins[0].end_lat - wins[0].start_lat, 4, 4))
        stubs, _shared, _events, _unloads = self._make_runtime_patches(_NoiseInspectSampler())
        with (
            patch.dict(sys.modules, stubs),
            patch.object(detail, "upscale_latent", side_effect=lambda lat, h, w, _p: torch.zeros((1, 24, lat.shape[2], h, w))),
            patch("forge_h3.continuation_runner.encode_window_conditioning", return_value="c"),
            patch.object(media, "StreamingVideoWriter", _FakeStreamingWriter),
            tempfile.TemporaryDirectory() as tmp,
        ):
            video_hires.run_from_latent_windows(
                p, req, settings, engine,
                source_state=source,
                windows=wins,
                prompts=["a", "a", "a"],
                first_frames=None,
                first_audio=None,
                first_video_latent=first_win_lat,
                first_audio_latent=None,
                upscaler_path="u.safetensors",
                regen_lora=None,
                crossfade_frames=6,
                checkpoint_path=Path(tmp) / "out.h3cont.safetensors",
                full_checkpoint_path=Path(tmp) / "out.h3full.safetensors",
                save_latent=False,
                save_full_latent=False,
                setup_attention_fn=lambda _p: None,
                reserve_video_fn=lambda _p: None,
                stream_output_path=Path(tmp) / "out.mp4",
                stream_result={},
            )

        self.assertEqual(len(captured_nv), 2)
        # On unmasked suffix frames (mask == 1.0), Windows 2 and 3 must receive exact slices of expected_noise.
        for idx, win in enumerate(wins[1:]):
            n_v, vm = captured_nv[idx]
            unmasked = vm[0, 0, :, 0, 0] == 1.0
            exp_slice = expected_noise[:, :, win.start_lat : win.end_lat]
            torch.testing.assert_close(n_v[:, :, unmasked], exp_slice[:, :, unmasked], atol=1e-6, rtol=1e-6)
        # And cache.shared_noise is cleared after Phase 2 finishes.
        self.assertIsNone(p.h3_state.video_hires.cache.shared_noise)

    def test_desmear_same_size_skips_redundant_spatial_refine(self):
        from forge_h3 import detail, extend, media, temporal_desmear, video_hires

        wins, source = _make_windows(3, prompts=["snake", "snake", "snake"])
        settings = video_hires.VideoHiresSettings(
            scale=video_hires.SCALE_FROM_LATENT,
            refiner=video_hires.REFINER_CURRENT,
            steps=3,
            strength=0.88,
            keep_audio=True,
        )
        # Same size: 64x64 -> 64x64 (matches _make_windows source size).
        req = types.SimpleNamespace(width=64, height=64, include_audio=True, output="Video")
        engine, v_model, a_model, _, _ = _build_decoupled_engine()
        engine.prepare(39, 64, 64, 100)
        desmear_cfg = temporal_desmear.DesmearSettings(mode=temporal_desmear.MODE_FULL_2X, steps=2, output_48fps=False)
        sample_calls = []

        class _NoSampleAllowed:
            def sample_img2img(self, *_a, **_k):
                sample_calls.append(1)
                raise AssertionError("1.0x De-Smear-only must skip redundant spatial refine!")

        stubs, _shared, _events, _unloads = self._make_runtime_patches(_NoSampleAllowed())
        full_src_frames = extend.pixel_frames(int(source.video_latent.shape[2]))
        full_holds = temporal_desmear.build_block_holds(full_src_frames, [2] * 10)
        dil_lat_t = extend.latent_frames(sum(full_holds))
        p = types.SimpleNamespace(cfg_scale=1.0, prompt="snake", negative_prompt="", h3_state=H3RunState(captured_sample_call={
                "kind": "sample",
                "args": (None, torch.zeros(1, 1, 1, 8), "c0", "uc0"),
                "kwargs": {},
            }, video_hires=VideoHiresRunState(settings=settings, windows=wins, source=source), desmear=DesmearRunState(settings=desmear_cfg, model_path="desmear.safetensors")))
        with (
            patch.dict(sys.modules, stubs),
            patch.object(detail, "upscale_latent", side_effect=AssertionError("1.0x must not invoke upscaler")),
            patch.object(
                temporal_desmear,
                "desmear_latent",
                return_value=(torch.full((1, 24, dil_lat_t, 4, 4), 0.25), full_holds),
            ),
            patch("forge_h3.continuation_runner.encode_window_conditioning", return_value="c"),
            patch.object(media, "StreamingVideoWriter", _FakeStreamingWriter),
            tempfile.TemporaryDirectory() as tmp,
        ):
            stream_res: dict = {}
            res = video_hires.run_from_latent_windows(
                p, req, settings, engine,
                source_state=source,
                windows=wins,
                prompts=["snake", "snake", "snake"],
                first_frames=None,
                first_audio=None,
                first_video_latent=None,
                first_audio_latent=None,
                upscaler_path="u.safetensors",
                regen_lora=None,
                crossfade_frames=6,
                checkpoint_path=Path(tmp) / "out_1x.h3cont.safetensors",
                full_checkpoint_path=Path(tmp) / "out_1x.h3full.safetensors",
                save_latent=False,
                save_full_latent=False,
                setup_attention_fn=lambda _p: None,
                reserve_video_fn=lambda _p: None,
                desmear=desmear_cfg,
                desmear_model="desmear.safetensors",
                stream_output_path=Path(tmp) / "out_1x.mp4",
                stream_result=stream_res,
            )
            self.assertEqual(sample_calls, [])
            self.assertEqual(len(v_model.calls), 1)
            self.assertEqual(v_model.calls[0][0][2], dil_lat_t)
            self.assertEqual(
                v_model.keep_calls[0],
                temporal_desmear.hold_map_frame_indices(full_holds, multiplier=1),
            )
            self.assertEqual(len(a_model.calls), 1)
            self.assertTrue(stream_res["wrote_video"])
            self.assertIsNone(res[4])

    def test_end_to_end_decoupled_desmear_only_restores_generation_and_completes_postprocess(self):
        import forge_stubs
        from PIL import Image

        from forge_h3 import (
            detail,
            extend,
            integration,
            media,
            temporal_desmear,
            video_hires,
        )
        from forge_h3.native import progress as h3_progress

        forge_stubs.install_comfy_kitchen_shim()
        engine_stubs = forge_stubs.engine_modules()
        with patch.dict(sys.modules, engine_stubs):
            from forge_h3.native.engine import MiniMaxH3Engine

        prompts = ["snake", "snake", "snake"]
        wins, source = _make_windows(3, prompts=prompts)
        engine, v_model, a_model, _orig_unet, _base_unet = _build_decoupled_engine()
        engine.release_generation = MagicMock()
        engine.stage2_hook = None
        engine.capture_latents = True
        engine.forge_objects.vae.device = torch.device("cpu")

        class _OuterSampler:
            def sample(self, *args, **kwargs):
                raise AssertionError("Outer Stage 1 sample() must not run")

        class _NoSampleAllowed:
            def sample_img2img(self, *_a, **_k):
                raise AssertionError("1.0x De-Smear-only must skip redundant spatial refine!")

        stubs, fake_shared, _events, _unloads = self._make_runtime_patches(_NoSampleAllowed())
        fake_shared.state.job_count = len(wins) + 1
        fake_shared.state.job_no = 0
        fake_shared.state.sampling_step = 0
        fake_shared.state.sampling_steps = 2

        full_src_frames = extend.pixel_frames(int(source.video_latent.shape[2]))
        full_holds = temporal_desmear.build_block_holds(full_src_frames, [2] * 10)
        dil_lat_t = extend.latent_frames(sum(full_holds))
        desmear_cfg = temporal_desmear.DesmearSettings(mode=temporal_desmear.MODE_FULL_2X, steps=2, output_48fps=False)
        req = types.SimpleNamespace(
            width=64, height=64, frames=39, include_audio=True, output="Video",
            first_frame=False, last_frame=False, mode="fl2va", references=0,
        )
        vh = video_hires.VideoHiresSettings(
            scale=video_hires.SCALE_FROM_LATENT,
            refiner=video_hires.REFINER_CURRENT,
            steps=3,
            strength=0.88,
            keep_audio=True,
        )
        cont = extend.ContinuationSettings(save_latent=False, save_full_latent=False, windows=1)
        p = types.SimpleNamespace(sd_model=engine, sampler=_OuterSampler(), cfg_scale=1.0, n_iter=1, prompt=prompts[0], negative_prompt="", steps=2, sampler_name="Euler", scheduler="Simple", h3_state=H3RunState(request=req, media=MediaRunState(upscale=None, controls=[], soundtrack=None), continuation=ContinuationRunState(settings=cont, source=None, end_source=None), video_hires=VideoHiresRunState(settings=vh, windows=wins, prompts=prompts, source=source, files=("u.safetensors", None), decoupled=True), desmear=DesmearRunState(settings=desmear_cfg, model_path="desmear.safetensors")))
        init_shape = engine.prepare(39, 64, 64, 100)
        orig_gen = engine.generation
        orig_gen.skip_video_decode = True
        orig_gen.skip_audio_decode = True

        # Simulate a clobbered engine.generation from internal repair segment to verify Window 1 defense-in-depth too.
        def _clobbering_desmear(_v, _a, **_k):
            engine.prepare(73, 64, 64, 999)
            return torch.full((1, 24, dil_lat_t, 4, 4), 0.25), full_holds

        observed_phase3_jobs: list[tuple[int, int]] = []
        orig_update_phase = h3_progress.update_phase_progress

        def _spy_update_phase(*args, **kwargs):
            observed_phase3_jobs.append((fake_shared.state.job_no, fake_shared.state.job_count))
            return orig_update_phase(*args, **kwargs)

        video_hires.install_from_latent_sampler(
            p, req, vh,
            source_state=source,
            win0=wins[0],
            upscaler_path="u.safetensors",
            regen_lora=None,
            seed=100,
            setup_attention_fn=lambda _p: None,
            reserve_video_fn=lambda _p: None,
            base_unet=engine.forge_objects.unet,
            desmear=desmear_cfg,
            desmear_model="desmear.safetensors",
        )

        with (
            patch.dict(sys.modules, {**engine_stubs, **stubs}),
            patch.object(detail, "upscale_latent", side_effect=AssertionError("1.0x must not invoke upscaler")),
            patch.object(temporal_desmear, "desmear_latent", side_effect=_clobbering_desmear),
            patch("forge_h3.continuation_runner.encode_window_conditioning", return_value="c"),
            patch.object(media, "StreamingVideoWriter", _FakeStreamingWriter),
            patch.object(video_export, "export_video", side_effect=AssertionError("export_video must be skipped when streaming")),
            patch.object(video_export, "_set_sparse_attention", lambda _p: None),
            patch.object(video_export, "_reserve_video", lambda _p: None),
            patch.object(video_export, "_reserve_low_rank", lambda _p: None),
            patch.object(h3_progress, "update_phase_progress", side_effect=_spy_update_phase),
            tempfile.TemporaryDirectory() as tmp,
        ):
            target = Path(tmp).resolve() / "00001-100.mp4"
            processed = types.SimpleNamespace(
                infotexts=["info-text"],
                info="info-text",
                comments="",
                images=[Image.new("RGB", (64, 64))],
            )
            with (
                patch.object(video_export, "video_target", return_value=target),
                patch.object(video_export, "allowed_video_roots", return_value=(target.parent,)),
            ):
                out0 = p.sampler.sample(p, torch.zeros((1, 1, init_shape[-1])), "c", "uc")
                self.assertIs(engine.generation, orig_gen)
                self.assertIs(engine.forge_objects.unet.model.diffusion_model.generation, orig_gen)
                self.assertEqual(fake_shared.state.job_count, 2)
                self.assertTrue(orig_gen.skip_video_decode)
                self.assertTrue(orig_gen.skip_audio_decode)
                self.assertTrue(orig_gen.skip_latent_capture)

                integration.after_sampling(p)
                dummy_img = MiniMaxH3Engine.decode_first_stage(engine, out0)
                self.assertEqual(tuple(dummy_img.shape), (1, 3, 64, 64))
                self.assertIsNone(orig_gen.video_latent)
                self.assertIsNone(orig_gen.frames)

                integration.postprocess(p, processed)

            self.assertEqual(len(v_model.calls), 1)
            self.assertEqual(v_model.calls[0][0][2], dil_lat_t)
            self.assertEqual(
                v_model.keep_calls[0],
                temporal_desmear.hold_map_frame_indices(full_holds, multiplier=1),
            )
            self.assertEqual(len(a_model.calls), 1)
            self.assertTrue(observed_phase3_jobs)
            self.assertEqual(observed_phase3_jobs[0], (1, 2))
            self.assertIsNone(p.h3_state.video_hires.cache.desmear_holds)
            self.assertIsNone(p.h3_state.video_hires.cache.desmear_only_latent)
            self.assertIsNone(p.h3_state.video_hires.cache.desmear_orig_audio)
            self.assertIsNone(p.h3_state.video_hires.cache.desmear_stretched_audio)

    def test_truncate_holds_and_desmear_interrupt_sync(self):
        from forge_h3 import extend, media, video_hires

        holds = [2, 2, 2, 1, 1, 2, 2]  # sum = 12
        self.assertEqual(video_hires._truncate_holds(holds, 6), [2, 2, 2])
        self.assertEqual(video_hires._truncate_holds(holds, 7), [2, 2, 2, 1])
        self.assertEqual(video_hires._truncate_holds(holds, 12), holds)
        self.assertEqual(video_hires._truncate_holds(holds, 100), holds)

        # Mid-loop interrupt during Phase 2 with full_holds decodes a synced partial clip without index errors.
        wins, source = _make_windows(3, prompts=["a", "a", "a"])
        settings = video_hires.VideoHiresSettings(
            scale=video_hires.SCALE_FROM_LATENT,
            refiner=video_hires.REFINER_CURRENT,
            steps=2,
            strength=0.55,
            keep_audio=True,
        )
        req = types.SimpleNamespace(width=128, height=128, include_audio=True, output="Video")
        engine, v_model, a_model, _, _ = _build_decoupled_engine()
        engine.prepare(39, 128, 128, 100)
        full_holds = [2] * extend.pixel_frames(int(source.video_latent.shape[2]))
        dil_lat = extend.latent_frames(sum(full_holds))
        full_up = torch.ones((1, 24, dil_lat, 8, 8))
        p = types.SimpleNamespace(cfg_scale=1.0, prompt="a", negative_prompt="", h3_state=H3RunState(captured_sample_call={
                "kind": "sample",
                "args": (None, torch.zeros(1, 1, 1, 8), "c0", "uc0"),
                "kwargs": {},
            }, video_hires=VideoHiresRunState(settings=settings, windows=wins, source=source, cache=DecoupledHiresCache(upscaled_source=(0, full_up), desmear_holds=full_holds, desmear_orig_audio=source.audio_latent, desmear_stretched_audio=torch.zeros((1, 32, 2, round(sum(full_holds) / 24.0 * 40)))))))

        class _UnusedSampler:
            def sample_img2img(self, _p, x, *_a, **_k):
                return x

        stubs, _shared, _events, _unloads = self._make_runtime_patches(_UnusedSampler(), interrupted=True)
        with (
            patch.dict(sys.modules, stubs),
            patch("forge_h3.continuation_runner.encode_window_conditioning", return_value="c"),
            patch.object(media, "StreamingVideoWriter", _FakeStreamingWriter),
            tempfile.TemporaryDirectory() as tmp,
        ):
            res = video_hires.run_from_latent_windows(
                p, req, settings, engine,
                source_state=source,
                windows=wins,
                prompts=["a", "a", "a"],
                first_frames=None,
                first_audio=None,
                first_video_latent=torch.ones((1, 24, 12, 8, 8)),
                first_audio_latent=torch.zeros((1, 32, 2, 65)),
                upscaler_path="u.safetensors",
                regen_lora=None,
                crossfade_frames=6,
                checkpoint_path=Path(tmp) / "int.h3cont.safetensors",
                full_checkpoint_path=Path(tmp) / "int.h3full.safetensors",
                save_latent=True,
                save_full_latent=True,
                setup_attention_fn=lambda _p: None,
                reserve_video_fn=lambda _p: None,
                stream_output_path=Path(tmp) / "int.mp4",
                stream_result={},
            )
            self.assertTrue(res[9])  # was_interrupted
            self.assertEqual(len(v_model.calls), 1)
            keep = v_model.keep_calls[0]
            self.assertIsNotNone(keep)
            self.assertLess(keep[-1], extend.pixel_frames(12))
            self.assertEqual(len(a_model.calls), 1)
            self.assertIsNone(p.h3_state.video_hires.cache.desmear_holds)

    def test_end_to_end_decoupled_window1_through_postprocess_streaming_export(self):
        from PIL import Image

        from forge_h3 import detail, extend, integration, media, video_hires

        prompts = ["beat A", "beat B", "beat C"]
        wins, source = _make_windows(3, prompts=prompts)
        engine, v_model, a_model, _orig_unet, _base_unet = _build_decoupled_engine()
        engine.release_generation = MagicMock()

        class _OuterSampler:
            def sample(self, *args, **kwargs):
                raise AssertionError("Outer Stage 1 sample() must not run")

        class _Stage2Sampler:
            def __init__(self):
                self.calls = 0

            def sample_img2img(self, _p, x, *_a, **_k):
                self.calls += 1
                return x

        s2_sampler = _Stage2Sampler()
        stubs, _shared, events, _unloads = self._make_runtime_patches(s2_sampler)
        upscale_calls = []
        lora_calls = []

        def fake_upscale(lat, h, w, _path):
            upscale_calls.append(tuple(lat.shape))
            return torch.ones((1, 24, lat.shape[2], h, w), dtype=torch.float32)

        def fake_apply_lora(unet, path):
            lora_calls.append(path)
            return _FakeUnet(tag="r2k"), 364

        req = types.SimpleNamespace(
            width=128, height=128, frames=39, include_audio=True, output="Video",
            first_frame=False, last_frame=False, mode="fl2va", references=0,
        )
        vh = video_hires.VideoHiresSettings(
            scale=video_hires.SCALE_FROM_LATENT,
            refiner=video_hires.REFINER_REGEN_2K,
            steps=2,
            strength=0.75,
            keep_audio=True,
        )
        cont = extend.ContinuationSettings(save_latent=True, save_full_latent=True, windows=1)
        p = types.SimpleNamespace(sd_model=engine, sampler=_OuterSampler(), cfg_scale=1.0, prompt=prompts[0], negative_prompt="", steps=2, sampler_name="Euler", scheduler="Simple", h3_state=H3RunState(request=req, media=MediaRunState(upscale=None, controls=[], soundtrack=None), continuation=ContinuationRunState(settings=cont, source=None, end_source=None), video_hires=VideoHiresRunState(settings=vh, windows=wins, prompts=prompts, source=source, files=("u.safetensors", "regen2k.safetensors"), decoupled=True), desmear=DesmearRunState(settings=None, model_path=None)))
        engine.prepare(39, 128, 128, 100)
        engine.generation.skip_video_decode = True
        engine.generation.skip_audio_decode = True
        engine.set_capture_latents(True)

        video_hires.install_from_latent_sampler(
            p, req, vh,
            source_state=source,
            win0=wins[0],
            upscaler_path="u.safetensors",
            regen_lora="regen2k.safetensors",
            seed=100,
            setup_attention_fn=lambda _p: None,
            reserve_video_fn=lambda _p: None,
            base_unet=engine.forge_objects.unet,
        )

        with (
            patch.dict(sys.modules, stubs),
            patch.object(detail, "upscale_latent", side_effect=fake_upscale),
            patch.object(detail, "apply_lora_to_unet", side_effect=fake_apply_lora),
            patch("forge_h3.continuation_runner.encode_window_conditioning", side_effect=lambda _p, _e, t, **_k: f"c:{t}"),
            patch.object(media, "StreamingVideoWriter", _FakeStreamingWriter),
            patch.object(video_export, "export_video", side_effect=AssertionError("export_video must be skipped when streaming")),
            patch.object(video_export, "_set_sparse_attention", lambda _p: None),
            patch.object(video_export, "_reserve_video", lambda _p: None),
            patch.object(video_export, "_reserve_low_rank", lambda _p: None),
            tempfile.TemporaryDirectory() as tmp,
        ):
            target = Path(tmp).resolve() / "00001-100.mp4"
            processed = types.SimpleNamespace(
                infotexts=["info-text"],
                info="info-text",
                comments="",
                images=[Image.new("RGB", (64, 64))],
            )
            with (
                patch.object(video_export, "video_target", return_value=target),
                patch.object(video_export, "allowed_video_roots", return_value=(target.parent,)),
            ):
                # Window 1 runs via sampler wrapper -> after_sampling -> decode_first_stage (skipped!) -> postprocess.
                out0 = p.sampler.sample(p, torch.zeros(1, 1, 1, 1), "c:beat A", "uc")
                integration.after_sampling(p)
                dummy_img = engine.decode_first_stage(out0)
                self.assertEqual(tuple(dummy_img.shape), (1, 3, 64, 64))
                self.assertIsNone(engine.generation.frames)
                integration.postprocess(p, processed)

            # Upscaler ran ONCE across ALL 3 windows (including Window 1!).
            self.assertEqual(len(upscale_calls), 1)
            self.assertEqual(upscale_calls[0][2], source.video_latent.shape[2])
            # Regen 2K LoRA applied ONCE across ALL 3 windows!
            self.assertEqual(len(lora_calls), 1)
            # Few-step refines (steps=2 < MIN_MULTIDIFFUSION_STEPS=6) run causal pinned-prefix sequential refine (3 calls).
            self.assertEqual(s2_sampler.calls, 3)
            self.assertIsNone(p.h3_state.video_hires.cache.shared_noise)
            # Video VAE and Audio VAE each ran ONCE on the full stitched 22-latent (73-frame) clip!
            self.assertEqual(len(v_model.calls), 1)
            self.assertEqual(v_model.calls[0], ((1, 24, 22, 8, 8), True))
            self.assertEqual(len(a_model.calls), 1)
            # Gallery preview replaced dummy 64x64 with real 128x128 frame 0!
            self.assertEqual(processed.images[0].size, (128, 128))
            # Sidecar recorded exact segment_frames == 73 (NOT 1 for thumbnail)!
            sidecar = json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(sidecar["frames"], 73)
            self.assertEqual(sidecar["continuation"]["segment_frames"], 73)
            self.assertEqual(sidecar["continuation"]["total_frames"], 73)
            # No evict_lora=True happened between Window 1 and Window 3!
            end_flags = [val for kind, val in events if kind == "end_sampling"]
            # Window 1 sample, after_sampling, postprocess top, Window 2 sample, Window 3 sample -> all False; then True!
            self.assertEqual(end_flags[:5], [False, False, False, False, False])
            self.assertIn(True, end_flags[5:])

    def test_decoupled_non_streaming_returns_full_uint8_frames_and_audio(self):
        from forge_h3 import detail, extend, video_hires

        wins, source = _make_windows(2)
        engine, v_model, a_model, _, _ = _build_decoupled_engine()
        engine.prepare(39, 128, 128, 100)

        stubs, _shared, _events, _unloads = self._make_runtime_patches(
            types.SimpleNamespace(sample_img2img=lambda _p, x, *_a, **_k: x)
        )
        req = types.SimpleNamespace(width=128, height=128, frames=39, include_audio=True, output="Video")
        settings = video_hires.VideoHiresSettings(scale=video_hires.SCALE_FROM_LATENT, steps=2, strength=0.55)
        p = types.SimpleNamespace(cfg_scale=1.0, prompt="scene 1", negative_prompt="", h3_state=H3RunState(captured_sample_call={
                "kind": "sample",
                "args": (None, torch.zeros(1, 1, 1, 8), "c0", "uc0"),
                "kwargs": {},
            }))
        with (
            patch.dict(sys.modules, stubs),
            patch.object(detail, "upscale_latent", side_effect=lambda lat, h, w, _p: torch.ones((1, 24, lat.shape[2], h, w))),
            patch("forge_h3.continuation_runner.encode_window_conditioning", return_value="c"),
            tempfile.TemporaryDirectory() as tmp,
        ):
            res = video_hires.run_from_latent_windows(
                p, req, settings, engine,
                source_state=source,
                windows=wins,
                prompts=["scene 1", "scene 2"],
                first_frames=None,
                first_audio=None,
                first_video_latent=torch.ones((1, 24, 12, 8, 8)),
                first_audio_latent=torch.zeros((1, 32, 2, 65)),
                upscaler_path="u.safetensors",
                regen_lora=None,
                crossfade_frames=6,
                checkpoint_path=Path(tmp) / "out.h3cont.safetensors",
                full_checkpoint_path=Path(tmp) / "out.h3full.safetensors",
                save_latent=False,
                save_full_latent=False,
                setup_attention_fn=lambda _p: None,
                reserve_video_fn=lambda _p: None,
            )
            acc_frames, acc_audio, _lv, _la, full_v, _fa, specs, completed, _seed, interrupted = res
            self.assertFalse(interrupted)
            self.assertEqual(completed, 2)
            self.assertEqual(tuple(acc_frames.shape), (extend.pixel_frames(17), 128, 128, 3))
            self.assertIsNotNone(acc_audio)
            self.assertEqual(tuple(full_v.shape), (1, 24, 17, 8, 8))
            self.assertEqual(len(specs), 2)
            self.assertEqual(len(v_model.calls), 1)
            self.assertEqual(v_model.calls[0], ((1, 24, 17, 8, 8), False))
            self.assertEqual(len(a_model.calls), 1)

    def test_reserve_low_rank_is_idempotent_across_windows(self):
        from forge_h3 import integration
        from forge_h3.native import lora

        unet = _FakeUnet(tag="persistent")
        p = types.SimpleNamespace(
            sd_model=types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=unet)),
        )
        with patch.object(lora, "reserve_bytes", return_value=512 * 1024 * 1024):
            integration._reserve_low_rank(p)
            first_unet = p.sd_model.forge_objects.unet
            self.assertEqual(first_unet.extra_preserved_memory_during_sampling, 512 * 1024 * 1024)
            # Second call on same persistent unet must NOT re-clone or double-count!
            integration._reserve_low_rank(p)
            self.assertIs(p.sd_model.forge_objects.unet, first_unet)
            self.assertEqual(first_unet.extra_preserved_memory_during_sampling, 512 * 1024 * 1024)

    def test_window1_exception_cleans_up_decoupled_state_and_lora_cache(self):
        from forge_h3 import detail, video_hires

        prompts = ["beat A", "beat B"]
        wins, source = _make_windows(2, prompts=prompts)
        engine, _, _, _, _ = _build_decoupled_engine()
        engine.prepare(39, 128, 128, 100)
        engine.generation.skip_video_decode = True
        engine.generation.skip_audio_decode = True

        class _BoomSampler:
            def sample_img2img(self, *_a, **_k):
                raise RuntimeError("Window 1 boom")

        stubs, _shared, events, _unloads = self._make_runtime_patches(_BoomSampler())
        req = types.SimpleNamespace(width=128, height=128, frames=39, include_audio=True, output="Video")
        vh = video_hires.VideoHiresSettings(
            scale=video_hires.SCALE_FROM_LATENT,
            refiner=video_hires.REFINER_REGEN_2K,
            steps=2,
            strength=0.75,
        )
        p = types.SimpleNamespace(sd_model=engine, sampler=types.SimpleNamespace(sample=lambda *_a, **_k: None), cfg_scale=1.0, prompt=prompts[0], negative_prompt="", h3_state=H3RunState(video_hires=VideoHiresRunState(windows=wins, prompts=prompts, decoupled=True)))
        video_hires.install_from_latent_sampler(
            p, req, vh,
            source_state=source,
            win0=wins[0],
            upscaler_path="u.safetensors",
            regen_lora="regen2k.safetensors",
            seed=100,
            setup_attention_fn=lambda _p: None,
            reserve_video_fn=lambda _p: None,
            base_unet=engine.forge_objects.unet,
        )

        detail._lora_patches_cache[("regen2k.safetensors", 1, 2)] = {"k": "v"}
        try:
            with (
                patch.dict(sys.modules, stubs),
                patch.object(detail, "upscale_latent", side_effect=lambda lat, h, w, _p: torch.ones((1, 24, lat.shape[2], h, w))),
                patch.object(detail, "apply_lora_to_unet", side_effect=RuntimeError("Window 1 boom")),
                patch("forge_h3.continuation_runner.encode_window_conditioning", return_value="cond_b"),
            ):
                with self.assertRaisesRegex(RuntimeError, "Window 1 boom"):
                    p.sampler.sample(p, torch.zeros(1, 1, 1, 1), "cond_a", "uc")

            self.assertFalse(p.h3_state.video_hires.decoupled)
            self.assertIsNone(p.h3_state.video_hires.cache.upscaled_source)
            self.assertIsNone(p.h3_state.video_hires.cache.regen_unet)
            self.assertIsNone(p.h3_state.video_hires.cache.cond_cache)
            self.assertIsNone(p.h3_state.video_hires.cache.uc_cache)
            self.assertEqual(detail._lora_patches_cache, {})
            end_flags = [val for kind, val in events if kind == "end_sampling"]
            self.assertIn(True, end_flags)
        finally:
            detail.clear_lora_cache()

    def test_window1_auto_chunked_interrupt_restores_orig_generation_and_cleans_up(self):
        from forge_h3 import detail, video_hires

        prompts = ["beat A", "beat B"]
        wins, source = _make_windows(2, prompts=prompts)
        engine, _, _, _, _ = _build_decoupled_engine()
        engine.prepare(39, 128, 128, 100)
        orig_gen = engine.generation
        orig_gen.skip_video_decode = True
        orig_gen.skip_audio_decode = True

        class _ChunkInterruptSampler:
            def sample_img2img(self, *_a, **_k):
                # Trigger interrupt mid-chunk 0 after _refine_video_chunked replaced engine.generation with chunk 0.
                fake_shared.state.interrupted = True
                return torch.zeros((1, 1, 1, 1))

        stubs, fake_shared, events, _unloads = self._make_runtime_patches(_ChunkInterruptSampler())
        req = types.SimpleNamespace(width=128, height=128, frames=39, include_audio=True, output="Video")
        vh = video_hires.VideoHiresSettings(scale=video_hires.SCALE_FROM_LATENT, steps=2, strength=0.55)
        p = types.SimpleNamespace(sd_model=engine, sampler=types.SimpleNamespace(sample=lambda *_a, **_k: None), cfg_scale=1.0, prompt=prompts[0], negative_prompt="", h3_state=H3RunState(video_hires=VideoHiresRunState(windows=wins, prompts=prompts, decoupled=True)))
        video_hires.install_from_latent_sampler(
            p, req, vh,
            source_state=source,
            win0=wins[0],
            upscaler_path="u.safetensors",
            regen_lora=None,
            seed=100,
            setup_attention_fn=lambda _p: None,
            reserve_video_fn=lambda _p: None,
            base_unet=engine.forge_objects.unet,
        )

        init_ref = torch.zeros(1, 1, 1, 16)
        with (
            patch.dict(sys.modules, stubs),
            patch.object(detail, "upscale_latent", side_effect=lambda lat, h, w, _p: torch.ones((1, 24, lat.shape[2], h, w))),
            patch("forge_h3.video_hires_decoupled.max_refine_latent_frames", return_value=7),
            patch("forge_h3.continuation_runner.encode_window_conditioning", return_value="cond_b"),
        ):
            out = p.sampler.sample(p, init_ref, "cond_a", "uc")

        self.assertEqual(tuple(out.shape), tuple(init_ref.shape))
        self.assertIs(engine.generation, orig_gen)
        self.assertTrue(engine.generation.skip_video_decode)
        self.assertTrue(engine.generation.skip_audio_decode)
        self.assertFalse(p.h3_state.video_hires.decoupled)
        self.assertIsNone(p.h3_state.video_hires.cache.upscaled_source)
        self.assertIsNone(p.h3_state.video_hires.cache.regen_unet)
        end_flags = [val for kind, val in events if kind == "end_sampling"]
        self.assertIn(True, end_flags)

    def test_spot_repair_armed_disables_decoupled_eligibility(self):
        from forge_h3 import integration, video_hires

        wins, source = _make_windows(2)
        engine, _, _, _, _ = _build_decoupled_engine()
        req = types.SimpleNamespace(width=128, height=128, frames=39, include_audio=True, output="Video")
        settings = video_hires.VideoHiresSettings(scale=video_hires.SCALE_FROM_LATENT, steps=2, strength=0.55)
        p = types.SimpleNamespace(h3_state=H3RunState(video_hires=VideoHiresRunState(settings=settings, windows=wins, source=source), desmear=DesmearRunState(settings=None, model_path=None), spot_repair=SpotRepairRunState(job=None)))
        self.assertTrue(integration._is_from_latent_decoupled_eligible(p, req, engine))
        p.h3_state.spot_repair.job = types.SimpleNamespace(spec=types.SimpleNamespace(mode="repair"))
        self.assertFalse(integration._is_from_latent_decoupled_eligible(p, req, engine))
        p.h3_state.spot_repair.job = types.SimpleNamespace(spec=types.SimpleNamespace(mode="bridge_bg_lock"))
        self.assertTrue(integration._is_from_latent_decoupled_eligible(p, req, engine))

    def test_phase3_vae_decode_matches_vae_inference_mode(self):
        from forge_h3 import media, video_hires
        from forge_h3.native import oom_recovery

        class _VideoVAE(torch.nn.Module):
            def __init__(self, *, expect_inference: bool):
                super().__init__()
                self.expect_inference = expect_inference
                self.post_quant_conv = torch.nn.Conv3d(24, 3, 1)
                self.x_embedder = torch.nn.Linear(3, 3)
                self.register_buffer("latents_mean", torch.zeros(1, 24, 1, 1, 1))
                self.calls = []

            def decode(self, z, emit_chunk=None):
                assert torch.is_inference_mode_enabled() is self.expect_inference
                if not self.expect_inference:
                    assert not torch.is_grad_enabled(), "ordinary-param VAE decode must run under no_grad"
                    assert not z.is_inference(), "video_in must not be an inference tensor"
                    _ = z._version
                    _ = self.post_quant_conv.weight._version
                    _ = self.x_embedder.weight._version
                h = self.post_quant_conv(z + self.latents_mean)
                h = self.x_embedder(h.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
                out = torch.sigmoid(h)
                self.calls.append(tuple(out.shape))
                if emit_chunk is not None:
                    emit_chunk(out)
                    return None
                return out

        class _AudioVAE(torch.nn.Module):
            def __init__(self, *, expect_inference: bool):
                super().__init__()
                self.expect_inference = expect_inference
                self.conv = torch.nn.Conv1d(32, 2, 1)
                self.calls = []

            def decode(self, a):
                assert torch.is_inference_mode_enabled() is self.expect_inference
                if not self.expect_inference:
                    assert not torch.is_grad_enabled(), "ordinary-param audio VAE decode must run under no_grad"
                    assert not a.is_inference(), "audio_in must not be an inference tensor"
                    _ = a._version
                    _ = self.conv.weight._version
                out = self.conv(a.mean(dim=2))
                self.calls.append(tuple(out.shape))
                return out

        def _make_engine(*, inference_born: bool):
            if inference_born:
                with torch.inference_mode():
                    v_mod = _VideoVAE(expect_inference=True)
                    a_mod = _AudioVAE(expect_inference=True)
                assert v_mod.post_quant_conv.weight.is_inference()
                assert v_mod.x_embedder.weight.is_inference()
                assert a_mod.conv.weight.is_inference()
            else:
                v_mod = _VideoVAE(expect_inference=False)
                a_mod = _AudioVAE(expect_inference=False)
                assert not v_mod.post_quant_conv.weight.is_inference()
                assert not a_mod.conv.weight.is_inference()
            eng = types.SimpleNamespace(
                forge_objects=types.SimpleNamespace(
                    vae=types.SimpleNamespace(
                        first_stage_model=v_mod,
                        device=torch.device("cpu"),
                        vae_dtype=torch.float32,
                        patcher=object(),
                    )
                ),
                audio_vae=types.SimpleNamespace(
                    first_stage_model=a_mod,
                    device=torch.device("cpu"),
                    patcher=object(),
                ),
            )
            return eng, v_mod, a_mod

        run_calls: list[tuple[str, bool]] = []
        load_modes: list[bool] = []
        orig_run = oom_recovery.run_vae_decode

        def spy_run(stage_name, patcher, base_mem, decode_fn, **kwargs):
            run_calls.append((stage_name, bool(kwargs.get("inference_mode_false_load", False))))
            return orig_run(stage_name, patcher, base_mem, decode_fn, **kwargs)

        fake_mm = types.SimpleNamespace(
            current_loaded_models=[],
            load_models_gpu=lambda *_a, **_k: load_modes.append(torch.is_inference_mode_enabled()),
            unload_all_models=lambda: None,
            soft_empty_cache=lambda: None,
        )
        fake_backend = types.ModuleType("backend")
        fake_backend.memory_management = fake_mm
        mm_modules = {"backend": fake_backend, "backend.memory_management": fake_mm}
        req = types.SimpleNamespace(include_audio=True)
        p = types.SimpleNamespace(h3_state=H3RunState(media=MediaRunState(soundtrack=None)))

        # 1) Forge Neo @torch.inference_mode()-born VAEs called from outside inference_mode (postprocess()).
        for streaming in (True, False):
            run_calls.clear()
            load_modes.clear()
            eng_inf, v_inf, a_inf = _make_engine(inference_born=True)
            orig_w_ref = v_inf.post_quant_conv.weight
            orig_lin_ref = v_inf.x_embedder.weight
            orig_a_ref = a_inf.conv.weight
            v_lat = torch.zeros((1, 24, 5, 4, 4), dtype=torch.float32)
            a_lat = torch.zeros((1, 32, 2, 16), dtype=torch.float32)
            self.assertFalse(torch.is_inference_mode_enabled())
            with (
                patch.dict(sys.modules, mm_modules),
                patch.object(oom_recovery, "run_vae_decode", side_effect=spy_run),
                patch.object(media, "StreamingVideoWriter", _FakeStreamingWriter),
                patch("forge_h3.continuation_runner.is_interrupted", return_value=False),
                tempfile.TemporaryDirectory() as tmp,
            ):
                frames_or_prev, audio, out_path, written, wrote = video_hires._decode_decoupled_phase3(
                    p, req, eng_inf, v_lat, a_lat,
                    stream_output_path=(Path(tmp) / "out.mp4") if streaming else None,
                    stream_ffmpeg="ffmpeg",
                    stream_fps=24,
                )
            self.assertEqual(wrote, streaming)
            self.assertEqual(written, 5)
            self.assertIsNotNone(frames_or_prev)
            self.assertIsInstance(frames_or_prev, np.ndarray)
            self.assertEqual(frames_or_prev.dtype, np.uint8)
            self.assertIsInstance(audio, np.ndarray)
            self.assertEqual(audio.dtype, np.float32)
            self.assertEqual(out_path is not None, streaming)
            # Weights MUST stay intact (zero cloning / filebacked preserved).
            self.assertIs(v_inf.post_quant_conv.weight, orig_w_ref)
            self.assertIs(v_inf.x_embedder.weight, orig_lin_ref)
            self.assertIs(a_inf.conv.weight, orig_a_ref)
            self.assertEqual(load_modes, [True, True])
            self.assertEqual(run_calls, [("video_vae_decode", False), ("audio_vae_decode", False)])

        # 2) Ordinary-parameter VAEs called from inside an outer torch.inference_mode() with inference latents.
        for streaming in (True, False):
            run_calls.clear()
            load_modes.clear()
            eng_ord, v_ord, a_ord = _make_engine(inference_born=False)
            with (
                patch.dict(sys.modules, mm_modules),
                patch.object(oom_recovery, "run_vae_decode", side_effect=spy_run),
                patch.object(media, "StreamingVideoWriter", _FakeStreamingWriter),
                patch("forge_h3.continuation_runner.is_interrupted", return_value=False),
                tempfile.TemporaryDirectory() as tmp,
            ):
                with torch.inference_mode():
                    v_lat = torch.zeros((1, 24, 5, 4, 4), dtype=torch.float32)
                    a_lat = torch.zeros((1, 32, 2, 16), dtype=torch.float32)
                    self.assertTrue(v_lat.is_inference() and a_lat.is_inference())
                    frames_or_prev, audio, _out_path, written, wrote = video_hires._decode_decoupled_phase3(
                        p, req, eng_ord, v_lat, a_lat,
                        stream_output_path=(Path(tmp) / "out.mp4") if streaming else None,
                        stream_ffmpeg="ffmpeg",
                        stream_fps=24,
                    )
            self.assertEqual(wrote, streaming)
            self.assertEqual(written, 5)
            self.assertIsInstance(frames_or_prev, np.ndarray)
            self.assertIsInstance(audio, np.ndarray)
            self.assertEqual(len(v_ord.calls), 1)
            self.assertEqual(len(a_ord.calls), 1)
            self.assertEqual(load_modes, [False, False])
            self.assertEqual(run_calls, [("video_vae_decode", False), ("audio_vae_decode", False)])

    def test_engine_decode_first_stage_matches_vae_inference_mode(self):
        import forge_stubs

        from forge_h3.native import oom_recovery

        forge_stubs.install_comfy_kitchen_shim()
        stubs = forge_stubs.engine_modules()
        load_modes: list[bool] = []
        stubs["backend.memory_management"].load_models_gpu = lambda *_a, **_k: load_modes.append(
            torch.is_inference_mode_enabled()
        )
        stubs["backend.memory_management"].load_model_gpu = lambda *_a, **_k: load_modes.append(
            torch.is_inference_mode_enabled()
        )
        stubs["backend.memory_management"].unload_all_models = lambda: None
        stubs["backend.memory_management"].soft_empty_cache = lambda: None

        seen_calls: list[tuple[str, bool, bool]] = []
        orig_run = oom_recovery.run_vae_decode

        def spy_run(stage_name, patcher, mem, decode_fn, **kwargs):
            seen_calls.append(
                (stage_name, bool(kwargs.get("inference_mode_false_load", False)), torch.is_inference_mode_enabled())
            )
            return orig_run(stage_name, patcher, mem, decode_fn, **kwargs)

        class _VideoStub(torch.nn.Module):
            def __init__(self, expect_inf: bool):
                super().__init__()
                self.expect_inf = expect_inf
                self.w = torch.nn.Parameter(torch.ones(1), requires_grad=False)

            def decode(self, z):
                assert torch.is_inference_mode_enabled() is self.expect_inf
                if not self.expect_inf:
                    assert not torch.is_grad_enabled()
                    assert not z.is_inference()
                return torch.zeros((1, 3, 39, 64, 64), dtype=torch.float32)

        class _AudioStub(torch.nn.Module):
            def __init__(self, expect_inf: bool):
                super().__init__()
                self.expect_inf = expect_inf
                self.w = torch.nn.Parameter(torch.ones(1), requires_grad=False)

            def decode(self, a):
                assert torch.is_inference_mode_enabled() is self.expect_inf
                if not self.expect_inf:
                    assert not torch.is_grad_enabled()
                    assert not a.is_inference()
                return torch.zeros((1, 2, 52000), dtype=torch.float32)

        with (
            patch.dict(sys.modules, stubs),
            patch.object(oom_recovery, "run_vae_decode", side_effect=spy_run),
        ):
            from forge_h3.native.engine import MiniMaxH3Engine
            from forge_h3.native.streams import Generation, stream_shapes

            shapes = stream_shapes(39, 64, 64, audio=True)
            packed = shapes.pack(torch.zeros(*shapes.video), torch.zeros(*shapes.audio))

            # 1) Inference-born VAEs stay inside torch.inference_mode(True) for load and decode.
            with torch.inference_mode():
                v_inf = _VideoStub(True)
                a_inf = _AudioStub(True)
            eng_inf = object.__new__(MiniMaxH3Engine)
            eng_inf.capture_latents = False
            eng_inf.better_sound = False
            eng_inf.steppe = None
            eng_inf.forge_objects = types.SimpleNamespace(
                vae=types.SimpleNamespace(
                    first_stage_model=v_inf,
                    device=torch.device("cpu"),
                    vae_dtype=torch.float32,
                    patcher=object(),
                )
            )
            eng_inf.audio_vae = types.SimpleNamespace(
                first_stage_model=a_inf,
                device=torch.device("cpu"),
                patcher=object(),
            )
            g1 = Generation(shapes=shapes, seed=1, audio_scale=4.0)
            g1.skip_video_decode = True
            g1.skip_audio_decode = False
            eng_inf.generation = g1
            eng_inf.decode_first_stage(packed)

            g2 = Generation(shapes=shapes, seed=2, audio_scale=4.0)
            g2.skip_video_decode = False
            g2.skip_audio_decode = False
            eng_inf.generation = g2
            eng_inf.decode_first_stage(packed)

            self.assertEqual(load_modes, [True, True, True])
            self.assertEqual(
                seen_calls,
                [
                    ("audio_vae_decode", False, True),
                    ("video_vae_decode", False, True),
                    ("audio_vae_decode", False, True),
                ],
            )

            # 2) Ordinary-parameter VAEs exit inference_mode into no_grad for load and decode.
            load_modes.clear()
            seen_calls.clear()
            v_ord = _VideoStub(False)
            a_ord = _AudioStub(False)
            eng_ord = object.__new__(MiniMaxH3Engine)
            eng_ord.capture_latents = False
            eng_ord.better_sound = False
            eng_ord.steppe = None
            eng_ord.forge_objects = types.SimpleNamespace(
                vae=types.SimpleNamespace(
                    first_stage_model=v_ord,
                    device=torch.device("cpu"),
                    vae_dtype=torch.float32,
                    patcher=object(),
                )
            )
            eng_ord.audio_vae = types.SimpleNamespace(
                first_stage_model=a_ord,
                device=torch.device("cpu"),
                patcher=object(),
            )
            g3 = Generation(shapes=shapes, seed=3, audio_scale=4.0)
            g3.skip_video_decode = False
            g3.skip_audio_decode = False
            eng_ord.generation = g3
            eng_ord.decode_first_stage(packed)

            self.assertEqual(load_modes, [False, False])
            self.assertEqual(
                seen_calls,
                [
                    ("video_vae_decode", False, False),
                    ("audio_vae_decode", False, False),
                ],
            )

    def test_decoupled_multiwindow_progress_tracking_and_desmear_replan(self):
        from forge_h3 import detail, media, temporal_desmear, video_hires
        from forge_h3.native import progress as h3_progress

        wins, source = _make_windows(3, prompts=["a", "b", "c"])
        engine, v_model, _a_model, _, _ = _build_decoupled_engine()
        engine.prepare(39, 128, 128, 100)

        job_no_seen: list[int] = []
        decode_progress_seen: list[tuple[int, int, str]] = []
        totals_seen: list[int] = []
        fake_total_tqdm = types.SimpleNamespace(updateTotal=lambda n: totals_seen.append(n))

        class _ProgressSampler:
            def sample_img2img(self, _p, x, *_a, **_k):
                job_no_seen.append(fake_shared.state.job_no)
                return x

        stubs, fake_shared, _events, _unloads = self._make_runtime_patches(_ProgressSampler())
        fake_shared.total_tqdm = fake_total_tqdm
        fake_shared.state.job = "h3"
        fake_shared.state.job_count = -1
        fake_shared.state.job_no = 0
        fake_shared.state.sampling_step = 0
        fake_shared.state.sampling_steps = 0
        fake_shared.state.current_image_sampling_step = 0
        fake_shared.state.textinfo = None

        orig_update = h3_progress.update_phase_progress

        def spy_update(done, total, *, label=None, state=None):
            decode_progress_seen.append((done, total, label or ""))
            return orig_update(done, total, label=label, state=state)

        req = types.SimpleNamespace(width=128, height=128, frames=39, include_audio=False, output="Video")
        settings = video_hires.VideoHiresSettings(scale=video_hires.SCALE_FROM_LATENT, steps=2, strength=0.55)
        p = types.SimpleNamespace(cfg_scale=1.0, prompt="a", negative_prompt="", h3_state=H3RunState(captured_sample_call={
                "kind": "sample",
                "args": (None, torch.zeros(1, 1, 1, 8), "c0", "uc0"),
                "kwargs": {},
            }, video_hires=VideoHiresRunState(settings=settings, windows=wins, source=source)))
        first_v = torch.ones((1, 24, 12, 8, 8), dtype=torch.float32)

        with (
            patch.dict(sys.modules, stubs),
            patch.object(detail, "upscale_latent", side_effect=lambda lat, h, w, _p: torch.ones((1, 24, lat.shape[2], h, w))),
            patch("forge_h3.continuation_runner.encode_window_conditioning", return_value="c"),
            patch.object(media, "StreamingVideoWriter", _FakeStreamingWriter),
            patch.object(h3_progress, "update_phase_progress", side_effect=spy_update),
            tempfile.TemporaryDirectory() as tmp,
        ):
            h3_progress.configure_jobs(len(wins) + 1, total_steps=len(wins) * 2)
            video_hires.run_from_latent_windows(
                p, req, settings, engine,
                source_state=source,
                windows=wins,
                prompts=["a", "b", "c"],
                first_frames=None,
                first_audio=None,
                first_video_latent=first_v,
                first_audio_latent=None,
                upscaler_path="u.safetensors",
                regen_lora=None,
                crossfade_frames=6,
                checkpoint_path=Path(tmp) / "out.h3cont.safetensors",
                full_checkpoint_path=Path(tmp) / "out.h3full.safetensors",
                save_latent=False,
                save_full_latent=False,
                setup_attention_fn=lambda _p: None,
                reserve_video_fn=lambda _p: None,
                stream_output_path=Path(tmp) / "out.mp4",
                stream_ffmpeg="ffmpeg",
                stream_infotext="",
                stream_fps=24,
            )

        # Windows 2 and 3 ran at job_no 1 and 2; Phase 3 entered at job_no 3 (out of job_count 4).
        self.assertEqual(job_no_seen, [1, 2])
        self.assertEqual(fake_shared.state.job_count, 4)
        self.assertEqual(fake_shared.state.job_no, 3)
        self.assertTrue(any(done == 0 and total > 0 for done, total, _ in decode_progress_seen))
        self.assertTrue(any(done > 0 and "VAE decode" in lbl for done, _total, lbl in decode_progress_seen))
        self.assertIsNone(fake_shared.state.textinfo)
        self.assertEqual(h3_progress.current_stage(), "")
        self.assertEqual(len(v_model.calls), 1)

        # Verify _reconfigure_from_latent_progress refreshes job_count/total_tqdm after De-Smear replan.
        totals_seen.clear()
        with patch.dict(sys.modules, stubs):
            fake_shared.state.job_no = 1
            video_hires._reconfigure_from_latent_progress(engine, settings, 5, reset_job_no=True)
        self.assertEqual(fake_shared.state.job_count, 6)
        self.assertEqual(fake_shared.state.job_no, 0)
        self.assertEqual(len(totals_seen), 1)
        self.assertGreater(totals_seen[0], 0)
        _ = temporal_desmear

    def test_configure_run_progress_modes(self):
        from forge_h3 import extend, integration, video_hires
        from forge_h3.native import progress as h3_progress

        calls: list[tuple[int, int]] = []
        eng = types.SimpleNamespace(pdd_heads=lambda: 1, video_shift=7.0)
        req = types.SimpleNamespace(output="Video")
        wins, _ = _make_windows(4)
        vh_from_lat = video_hires.VideoHiresSettings(scale=video_hires.SCALE_FROM_LATENT, steps=3, strength=0.55)
        vh_2stage = video_hires.VideoHiresSettings(scale="1.5x", steps=3, strength=0.55)
        cont_4 = extend.ContinuationSettings(windows=4)

        with patch.object(
            h3_progress,
            "configure_jobs",
            side_effect=lambda j, *, total_steps=None, **_k: calls.append((j, total_steps)),
        ):
            # 1) Decoupled multi-window From latent: N+1 jobs (includes Phase 3 decode)
            p1 = types.SimpleNamespace(iteration=0, n_iter=1, steps=8, h3_state=H3RunState(video_hires=VideoHiresRunState(windows=wins)))
            integration._configure_run_progress(p1, req, eng, vh_from_lat, None, None, True)
            self.assertEqual(p1.h3_state.progress_jobs_per_window, 1)
            self.assertEqual(calls[-1][0], 5)

            # 2) Fallback multi-window From latent: N jobs
            p2 = types.SimpleNamespace(iteration=0, n_iter=1, steps=8, h3_state=H3RunState(video_hires=VideoHiresRunState(windows=wins)))
            integration._configure_run_progress(p2, req, eng, vh_from_lat, None, None, False)
            self.assertEqual(p2.h3_state.progress_jobs_per_window, 1)
            self.assertEqual(calls[-1][0], 4)

            # 3) Multi-window Continuation (no 2-stage): N jobs, N*steps total
            p3 = types.SimpleNamespace(iteration=0, n_iter=1, steps=8)
            integration._configure_run_progress(p3, req, eng, None, None, cont_4, False)
            self.assertEqual(p3.h3_state.progress_jobs_per_window, 1)
            self.assertEqual(calls[-1], (4, 32))

            # 4) Multi-window Continuation WITH 2-stage: 2*N jobs
            p4 = types.SimpleNamespace(iteration=0, n_iter=1, steps=8)
            integration._configure_run_progress(p4, req, eng, vh_2stage, (640, 384), cont_4, False)
            self.assertEqual(p4.h3_state.progress_jobs_per_window, 2)
            self.assertEqual(calls[-1][0], 8)

            # 5) Single-window 2-stage: 2 jobs
            p5 = types.SimpleNamespace(iteration=0, n_iter=1, steps=8)
            integration._configure_run_progress(p5, req, eng, vh_2stage, (640, 384), None, False)
            self.assertEqual(p5.h3_state.progress_jobs_per_window, 2)
            self.assertEqual(calls[-1][0], 2)

            # 6) iteration > 0 does not reconfigure mid-batch
            before = len(calls)
            p6 = types.SimpleNamespace(iteration=1, n_iter=2, steps=8, h3_state=H3RunState(video_hires=VideoHiresRunState(windows=wins)))
            integration._configure_run_progress(p6, req, eng, vh_from_lat, None, None, True)
            self.assertEqual(len(calls), before)


if __name__ == "__main__":
    unittest.main()
