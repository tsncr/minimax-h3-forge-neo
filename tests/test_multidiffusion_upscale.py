"""Unit and mathematical integration tests for stepped-together MultiDiffusion Phase 2 upscale."""

import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

try:
    import torch
except ImportError:
    torch = None

from forge_h3.run_state import DecoupledHiresCache, H3RunState, VideoHiresRunState
from tests.test_decoupled_upscale import (
    _build_decoupled_engine,
    _FakeStreamingWriter,
    _FakeUnet,
    _make_windows,
)


@unittest.skipIf(torch is None, "torch is required")
class MultiDiffusionPlanningTests(unittest.TestCase):
    def test_compute_window_blend_weights_partition_of_unity_and_cosine_ramp(self):
        from forge_h3 import video_hires

        for n_wins in (2, 3, 5):
            wins, source = _make_windows(n_wins, prompts=[f"p{i}" for i in range(n_wins)])
            total_lat = int(source.video_latent.shape[2])
            weights = video_hires.compute_window_blend_weights(wins, 0, total_lat)
            self.assertEqual(len(weights), n_wins)

            coverage = torch.zeros(total_lat, dtype=torch.float32)
            for i, (win, w) in enumerate(zip(wins, weights)):
                length = win.end_lat - win.start_lat
                self.assertEqual(tuple(w.shape), (1, 1, length, 1, 1))
                flat = w.view(-1)
                self.assertTrue(bool((flat > 0.0).all()))
                self.assertTrue(bool((flat <= 1.0 + 1e-6).all()))
                # Clip endpoints remain strictly 1.0
                if i == 0:
                    self.assertAlmostEqual(float(flat[0]), 1.0, places=6)
                if i == n_wins - 1:
                    self.assertAlmostEqual(float(flat[-1]), 1.0, places=6)
                # Verify raised-cosine ramp across left overlap is strictly increasing when not triple-overlapping
                if i > 0:
                    ov_left = wins[i - 1].end_lat - win.start_lat
                    ov_right = (win.end_lat - wins[i + 1].start_lat) if i < n_wins - 1 else 0
                    if ov_left > 1 and ov_left + ov_right <= length:
                        self.assertTrue(bool((flat[1:ov_left] > flat[:ov_left - 1]).all()))
                coverage[win.start_lat : win.end_lat] += flat

            torch.testing.assert_close(coverage, torch.ones(total_lat, dtype=torch.float32), atol=1e-6, rtol=1e-6)

        # Pairwise-only 3-window layout (no triple overlap): interior ramps strictly monotonic
        pairwise = [
            video_hires.LatentUpscaleWindow(0, 17, 56, 0, "p0", seed=1, source_window_index=0),
            video_hires.LatentUpscaleWindow(12, 29, 56, 17, "p1", seed=2, source_window_index=1),
            video_hires.LatentUpscaleWindow(24, 41, 56, 17, "p2", seed=3, source_window_index=2),
        ]
        pw_weights = video_hires.compute_window_blend_weights(pairwise, 0, 41)
        pw_cov = torch.zeros(41, dtype=torch.float32)
        for i, (win, w) in enumerate(zip(pairwise, pw_weights)):
            flat = w.view(-1)
            if i > 0:
                self.assertTrue(bool((flat[1:5] > flat[:4]).all()))
            if i < len(pairwise) - 1:
                self.assertTrue(bool((flat[-5:-1] > flat[-4:]).all()))
            pw_cov[win.start_lat : win.end_lat] += flat
        torch.testing.assert_close(pw_cov, torch.ones(41, dtype=torch.float32), atol=1e-6, rtol=1e-6)

    def test_can_use_multidiffusion_eligibility(self):
        from forge_h3 import video_hires

        wins3, _ = _make_windows(3, prompts=["a", "b", "c"])
        wins1, _ = _make_windows(1, prompts=["a"])
        self.assertTrue(video_hires.can_use_multidiffusion(wins3, max_lat=100, is_bridge=False))
        self.assertFalse(video_hires.can_use_multidiffusion(wins3, max_lat=100, is_bridge=False, steps=2))
        self.assertFalse(video_hires.can_use_multidiffusion(wins3, max_lat=100, is_bridge=False, steps=5))
        self.assertTrue(video_hires.can_use_multidiffusion(wins3, max_lat=100, is_bridge=False, steps=6))
        self.assertFalse(video_hires.can_use_multidiffusion(wins1, max_lat=100, is_bridge=False))
        self.assertFalse(video_hires.can_use_multidiffusion(wins3, max_lat=100, is_bridge=True))
        # Window exceeds max_lat
        self.assertFalse(video_hires.can_use_multidiffusion(wins3, max_lat=5, is_bridge=False))
        # Non-overlapping windows rejected
        non_ov = [
            video_hires.LatentUpscaleWindow(0, 0, 7, 22, 0),
            video_hires.LatentUpscaleWindow(1, 7, 14, 22, 0),
        ]
        self.assertFalse(video_hires.can_use_multidiffusion(non_ov, max_lat=100, is_bridge=False))

    def test_stage2_single_step_override_exact_for_intermediate_and_final_steps(self):
        from forge_h3 import video_hires

        denoise = 0.99
        for pair in ((0.8, 0.5), (0.5, 0.25), (0.25, 0.0)):
            override = video_hires.stage2_single_step_override(pair[0], pair[1])
            expected = torch.tensor(list(pair), dtype=torch.float32)
            for fix_steps in (True, False):
                req_steps = 1
                if fix_steps:
                    requested_steps = int(req_steps / min(denoise, 0.999))
                    t_enc = req_steps - 1
                else:
                    requested_steps = req_steps
                    t_enc = int(min(math.floor(req_steps * denoise), req_steps - 1))
                sigmas = override(requested_steps)
                active = sigmas[requested_steps - t_enc - 1 :]
                torch.testing.assert_close(active, expected, rtol=1e-6, atol=1e-6)


@unittest.skipIf(torch is None, "torch is required")
class MultiDiffusionExecutionTests(unittest.TestCase):
    def _runtime_stubs(self, sampler):
        fake_shared = types.SimpleNamespace(
            state=types.SimpleNamespace(interrupted=False, skipped=False),
            opts=types.SimpleNamespace(h3_relative_paths=True),
        )
        fake_modules = types.ModuleType("modules")
        fake_modules.shared = fake_shared
        fake_sd_samplers = types.ModuleType("modules.sd_samplers")
        fake_sd_samplers.create_sampler = lambda *_a, **_k: sampler
        fake_modules.sd_samplers = fake_sd_samplers
        fake_mm = types.ModuleType("backend.memory_management")
        fake_mm.current_loaded_models = []
        fake_mm.free_memory = lambda *_a, **_k: None
        fake_mm.load_models_gpu = lambda *_a, **_k: None
        fake_mm.get_free_memory = lambda *_a, **_k: 16 * 1024**3
        fake_backend = types.ModuleType("backend")
        fake_backend.memory_management = fake_mm
        return {
            "modules": fake_modules,
            "modules.shared": fake_shared,
            "modules.sd_samplers": fake_sd_samplers,
            "backend": fake_backend,
            "backend.memory_management": fake_mm,
        }, fake_shared

    def test_stepped_together_euler_matches_exact_cosine_analytic_solution(self):
        from forge_h3 import detail, extend, media, video_hires

        prompts = ["a", "b", "c"]
        wins, source = _make_windows(3, prompts=prompts)
        total_lat = int(source.video_latent.shape[2])
        engine, v_model, a_model, _orig_unet, _base_unet = _build_decoupled_engine()
        engine.prepare(wins[0].frames, 64, 64, 42)
        engine.release_generation = MagicMock()
        engine.video_shift = 12.0

        sigmas = video_hires.build_stage2_sigmas(
            video_hires.REFINER_CURRENT, 2, 0.55, 12.0, pdd_heads=1
        )
        full_sigmas = [float(s) for s in sigmas] + [0.0]
        win_vels = (1.0, 4.0, -2.0)  # distinct constant velocity per window
        call_log = []

        class _ConstVelEulerSampler:
            def sample_img2img(self, p_step, x, noise, cur_c, _uc, steps=1, **_k):
                self.assert_equal_in = torch.equal(x, noise)
                assert self.assert_equal_in, "x and noise must match identically so CONST.noise_scaling preserves z_in"
                gen = engine.generation
                assert gen.video_denoise_mask is None, "MultiDiffusion must not use hard video_denoise_mask cliffs"
                assert gen.pinned_video is None
                active_sigmas = p_step.sampler_noise_scheduler_override(steps).tolist()[-2:]
                sigma_cur, sigma_next = float(active_sigmas[0]), float(active_sigmas[1])
                w_idx = prompts.index(cur_c.split(":", 1)[1])
                call_log.append((sigma_cur, sigma_next, w_idx, gen.sample_sigmas_override.tolist()))
                v_in, a_in = gen.shapes.unpack(x[:1].float())
                v_out = v_in + (sigma_next - sigma_cur) * win_vels[w_idx]
                return gen.shapes.pack(v_out, a_in).to(dtype=x.dtype, device=x.device)

        sampler = _ConstVelEulerSampler()
        stubs, _shared = self._runtime_stubs(sampler)
        events = []
        req = types.SimpleNamespace(
            width=64, height=64, frames=wins[0].frames, include_audio=False, output="Video",
            first_frame=False, last_frame=False, mode="fl2va", references=0,
        )
        vh = video_hires.VideoHiresSettings(
            scale=video_hires.SCALE_FROM_LATENT,
            refiner=video_hires.REFINER_CURRENT,
            steps=2,
            strength=0.55,
            keep_audio=False,
            source_latent=str(source.path),
        )
        upscaled_src = torch.full((1, 24, total_lat, 4, 4), 2.0, dtype=torch.float32)
        p = types.SimpleNamespace(
            sd_model=engine,
            cfg_scale=1.0,
            seed=42,
            n_iter=1,
            prompt="a",
            negative_prompt="",
            h3_state=H3RunState(
                captured_sample_call={
                    "kind": "sample",
                    "args": (None, torch.zeros(1, 1, 1, 8), "c:a", "uc"),
                    "kwargs": {},
                },
                video_hires=VideoHiresRunState(
                    settings=vh,
                    source=source,
                    windows=wins,
                    prompts=prompts,
                    decoupled=True,
                    cache=DecoupledHiresCache(
                        upscaled_source=(0, upscaled_src),
                        cond_cache={(t, False, False): f"c:{t}" for t in prompts},
                        uc_cache={("", False, False): "uc"},
                        multidiffusion_pending=True,
                    ),
                ),
            ),
        )
        fake_patches = types.SimpleNamespace(
            begin_sampling=lambda: events.append(("begin", True)),
            end_sampling=lambda evict_lora=True: events.append(("end", evict_lora)),
        )
        from forge_h3 import native as h3_native

        with (
            patch.dict(sys.modules, {**stubs, "forge_h3.native.patches": fake_patches}),
            patch.object(h3_native, "patches", fake_patches, create=True),
            patch.object(detail, "upscale_latent", side_effect=AssertionError("already cached")),
            patch.object(media, "StreamingVideoWriter", _FakeStreamingWriter),
            tempfile.TemporaryDirectory() as tmp,
        ):
            res = video_hires.run_from_latent_windows(
                p, req, vh, engine,
                source_state=source,
                windows=wins,
                prompts=prompts,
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
                stream_result={},
            )

        (_acc_f, _acc_a, _last_v, _last_a, full_v, _full_a, specs, completed, _last_seed, interrupted) = res
        self.assertFalse(interrupted)
        self.assertEqual(completed, 3)
        self.assertEqual(len(specs), 3)
        self.assertEqual(len(call_log), 6)
        # Strict outer-step / inner-window order: all 3 windows at sigma_0 BEFORE any window at sigma_1
        self.assertEqual([c[2] for c in call_log], [0, 1, 2, 0, 1, 2])
        self.assertTrue(all(abs(c[0] - full_sigmas[0]) < 1e-5 for c in call_log[:3]))
        self.assertTrue(all(abs(c[0] - full_sigmas[1]) < 1e-5 for c in call_log[3:]))
        # Every 1-step call carries the full outer sigma schedule for PDD/Veda
        for c in call_log:
            self.assertEqual(len(c[3]), 3)
            self.assertAlmostEqual(c[3][0], full_sigmas[0], places=5)
            self.assertAlmostEqual(c[3][1], full_sigmas[1], places=5)
            self.assertAlmostEqual(c[3][2], 0.0, places=5)

        # Analytic solution: exact cosine-feathered velocity integration from sigma_0 -> 0.0
        gen_rng = torch.Generator("cpu").manual_seed(42)
        full_noise = torch.randn(upscaled_src.shape, generator=gen_rng, dtype=torch.float32)
        z0 = (1.0 - full_sigmas[0]) * upscaled_src + full_sigmas[0] * full_noise
        weights = video_hires.compute_window_blend_weights(wins, 0, total_lat)
        vel_field = torch.zeros_like(upscaled_src)
        for win, w, vel in zip(wins, weights, win_vels):
            vel_field[:, :, win.start_lat : win.end_lat] += w * vel
        expected = z0 - full_sigmas[0] * vel_field
        torch.testing.assert_close(full_v, expected, atol=1e-4, rtol=1e-4)
        # Phase 3 decoded entire stitched latent in ONE pass
        self.assertEqual(len(v_model.calls), 1)
        self.assertEqual(v_model.calls[0], ((1, 24, total_lat, 4, 4), True))
        self.assertFalse(p.h3_state.video_hires.cache.multidiffusion_pending)
        self.assertIn(("end", True), events)
        # Suppress unused var check
        self.assertIsNotNone(a_model)
        self.assertIsNotNone(extend)

    def test_interrupt_on_step2_decodes_clean_estimate_and_cleans_up(self):
        from forge_h3 import detail, media, video_hires

        prompts = ["a", "b"]
        wins, source = _make_windows(2, prompts=prompts)
        total_lat = int(source.video_latent.shape[2])
        engine, v_model, _a_model, _orig_unet, _base_unet = _build_decoupled_engine()
        engine.prepare(wins[0].frames, 64, 64, 7)
        engine.release_generation = MagicMock()
        engine.video_shift = 12.0

        class _InterruptStep2Sampler:
            def __init__(self, shared):
                self.shared = shared
                self.calls = 0

            def sample_img2img(self, _p, x, *_a, **_k):
                self.calls += 1
                if self.calls == 3:  # first window of Step 2
                    self.shared.state.interrupted = True
                return x

        fake_shared = types.SimpleNamespace(
            state=types.SimpleNamespace(interrupted=False, skipped=False),
            opts=types.SimpleNamespace(h3_relative_paths=True),
        )
        sampler = _InterruptStep2Sampler(fake_shared)
        stubs, _ = self._runtime_stubs(sampler)
        stubs["modules"].shared = fake_shared
        stubs["modules.shared"] = fake_shared

        req = types.SimpleNamespace(width=64, height=64, frames=wins[0].frames, include_audio=False, output="Video")
        vh = video_hires.VideoHiresSettings(
            scale=video_hires.SCALE_FROM_LATENT, refiner=video_hires.REFINER_CURRENT, steps=2, strength=0.55,
            keep_audio=False, source_latent=str(source.path),
        )
        upscaled_src = torch.ones((1, 24, total_lat, 4, 4), dtype=torch.float32)
        p = types.SimpleNamespace(
            sd_model=engine, cfg_scale=1.0, seed=7, n_iter=1, prompt="a", negative_prompt="",
            h3_state=H3RunState(
                captured_sample_call={"kind": "sample", "args": (None, torch.zeros(1, 1, 1, 8), "c:a", "uc"), "kwargs": {}},
                video_hires=VideoHiresRunState(
                    settings=vh, source=source, windows=wins, prompts=prompts, decoupled=True,
                    cache=DecoupledHiresCache(
                        upscaled_source=(0, upscaled_src),
                        cond_cache={(t, False, False): f"c:{t}" for t in prompts},
                        uc_cache={("", False, False): "uc"},
                        multidiffusion_pending=True,
                    ),
                ),
            ),
        )
        fake_patches = types.SimpleNamespace(
            begin_sampling=lambda: None,
            end_sampling=lambda evict_lora=True: None,
        )
        from forge_h3 import native as h3_native

        with (
            patch.dict(sys.modules, {**stubs, "forge_h3.native.patches": fake_patches}),
            patch.object(h3_native, "patches", fake_patches, create=True),
            patch.object(detail, "upscale_latent", side_effect=AssertionError("cached")),
            patch.object(media, "StreamingVideoWriter", _FakeStreamingWriter),
            tempfile.TemporaryDirectory() as tmp,
        ):
            res = video_hires.run_from_latent_windows(
                p, req, vh, engine, source_state=source, windows=wins, prompts=prompts,
                first_frames=None, first_audio=None, first_video_latent=None, first_audio_latent=None,
                upscaler_path="u.safetensors", regen_lora=None, crossfade_frames=6,
                checkpoint_path=Path(tmp) / "out.h3cont.safetensors",
                full_checkpoint_path=Path(tmp) / "out.h3full.safetensors",
                save_latent=False, save_full_latent=False,
                setup_attention_fn=lambda _p: None, reserve_video_fn=lambda _p: None,
                stream_output_path=Path(tmp) / "out.mp4", stream_result={},
            )

        (_af, _aa, _lv, _la, full_v, _fa, _specs, completed, _ls, interrupted) = res
        self.assertTrue(interrupted)
        self.assertEqual(completed, 2)
        self.assertIsNotNone(full_v)
        self.assertEqual(len(v_model.calls), 1)
        self.assertFalse(p.h3_state.video_hires.cache.multidiffusion_pending)

    def test_exception_in_phase2_cleans_up_cache_and_lora(self):
        from forge_h3 import detail, video_hires

        prompts = ["a", "b"]
        wins, source = _make_windows(2, prompts=prompts)
        total_lat = int(source.video_latent.shape[2])
        engine, _v_model, _a_model, _orig_unet, _base_unet = _build_decoupled_engine()
        engine.prepare(wins[0].frames, 64, 64, 7)
        engine.video_shift = 12.0

        class _BoomSampler:
            def sample_img2img(self, *_a, **_k):
                raise RuntimeError("MD boom")

        stubs, _shared = self._runtime_stubs(_BoomSampler())
        events = []
        fake_patches = types.SimpleNamespace(
            begin_sampling=lambda: events.append(("begin", True)),
            end_sampling=lambda evict_lora=True: events.append(("end", evict_lora)),
        )
        req = types.SimpleNamespace(width=64, height=64, frames=wins[0].frames, include_audio=False, output="Video")
        vh = video_hires.VideoHiresSettings(
            scale=video_hires.SCALE_FROM_LATENT, refiner=video_hires.REFINER_CURRENT, steps=2, strength=0.55,
            keep_audio=False, source_latent=str(source.path),
        )
        p = types.SimpleNamespace(
            sd_model=engine, cfg_scale=1.0, seed=7, n_iter=1, prompt="a", negative_prompt="",
            h3_state=H3RunState(
                captured_sample_call={"kind": "sample", "args": (None, torch.zeros(1, 1, 1, 8), "c:a", "uc"), "kwargs": {}},
                video_hires=VideoHiresRunState(
                    settings=vh, source=source, windows=wins, prompts=prompts, decoupled=True,
                    cache=DecoupledHiresCache(
                        upscaled_source=(0, torch.ones((1, 24, total_lat, 4, 4))),
                        regen_unet=_FakeUnet(tag="r2k"),
                        cond_cache={(t, False, False): f"c:{t}" for t in prompts},
                        uc_cache={("", False, False): "uc"},
                        multidiffusion_pending=True,
                    ),
                ),
            ),
        )
        detail._lora_patches_cache[("r2k.safetensors", 1, 2)] = {"k": "v"}
        from forge_h3 import native as h3_native

        try:
            with (
                patch.dict(sys.modules, {**stubs, "forge_h3.native.patches": fake_patches}),
                patch.object(h3_native, "patches", fake_patches, create=True),
                tempfile.TemporaryDirectory() as tmp,
            ):
                with self.assertRaisesRegex(RuntimeError, "MD boom"):
                    video_hires.run_from_latent_windows(
                        p, req, vh, engine, source_state=source, windows=wins, prompts=prompts,
                        first_frames=None, first_audio=None, first_video_latent=None, first_audio_latent=None,
                        upscaler_path="u.safetensors", regen_lora=None, crossfade_frames=6,
                        checkpoint_path=Path(tmp) / "out.h3cont.safetensors",
                        full_checkpoint_path=Path(tmp) / "out.h3full.safetensors",
                        save_latent=False, save_full_latent=False,
                        setup_attention_fn=lambda _p: None, reserve_video_fn=lambda _p: None,
                    )
            self.assertIsNone(p.h3_state.video_hires.cache.upscaled_source)
            self.assertIsNone(p.h3_state.video_hires.cache.regen_unet)
            self.assertIsNone(p.h3_state.video_hires.cache.cond_cache)
            self.assertIsNone(p.h3_state.video_hires.cache.uc_cache)
            self.assertFalse(p.h3_state.video_hires.cache.multidiffusion_pending)
            self.assertEqual(detail._lora_patches_cache, {})
            self.assertIn(("end", True), events)
        finally:
            detail.clear_lora_cache()


if __name__ == "__main__":
    unittest.main()
