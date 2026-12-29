"""Unit and integration tests for 2-stage video latent upscale + refine (forge_h3/video_hires.py)."""

import sys
import types
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from forge_h3 import extend, video_hires
from forge_h3.contracts import GenerationRequest, H3Error
from forge_h3.run_state import ContinuationRunState, H3RunState, MediaRunState


class VideoHiresMathTests(unittest.TestCase):
    def test_draft_size_snapping_and_noop(self):
        self.assertIsNone(video_hires.draft_size(1088, 640, video_hires.SCALE_OFF))
        self.assertEqual(video_hires.draft_size(1088, 640, video_hires.SCALE_HALF), (544, 320))
        self.assertEqual(video_hires.draft_size(1088, 640, video_hires.SCALE_06), (640, 384))
        for w, h in ((1088, 640), (1344, 768), (768, 768), (640, 384)):
            for scale in (video_hires.SCALE_HALF, video_hires.SCALE_06):
                dw, dh = video_hires.draft_size(w, h, scale)
                self.assertEqual(dw % 32, 0)
                self.assertEqual(dh % 32, 0)
                self.assertLess(dw, w)
                self.assertLess(dh, h)
        self.assertIsNone(video_hires.draft_size(256, 256, video_hires.SCALE_HALF))

    def test_stage2_sigmas_both_refiners_strictly_decreasing(self):
        cur = video_hires.build_stage2_sigmas(video_hires.REFINER_CURRENT, 3, 0.55, video_shift=12.0)
        self.assertEqual(len(cur), 3)
        self.assertAlmostEqual(cur[0], 0.55, places=5)
        self.assertTrue(all(a > b > 0 for a, b in zip(cur, cur[1:])))

        regen = video_hires.build_stage2_sigmas(video_hires.REFINER_REGEN_2K, 3, 0.75)
        self.assertEqual(len(regen), 3)
        self.assertAlmostEqual(regen[0], 0.75, places=5)
        self.assertTrue(all(a > b > 0 for a, b in zip(regen, regen[1:])))

    def test_stage2_sigmas_pdd_snaps_to_exact_trained_blocks(self):
        from forge_h3.native.layout import time_shift_sigma

        expected_tail = {
            1: (0.6316,),
            2: (0.8, 0.6316),
            3: (0.8780, 0.8, 0.6316),
            4: (0.9231, 0.8780, 0.8, 0.6316),
        }
        for k, expected in expected_tail.items():
            sigmas = video_hires.build_stage2_sigmas(
                video_hires.REFINER_CURRENT, k, 0.55, video_shift=12.0, pdd_heads=32
            )
            self.assertEqual(len(sigmas), k)
            for got, exp in zip(sigmas, expected):
                self.assertAlmostEqual(got, exp, places=3)
            full = list(sigmas) + [0.0]
            for s0, s1 in zip(full[:-1], full[1:]):
                start = round(float(1.0 - time_shift_sigma(s0, 12.0, 1.0)) * 32)
                stop = round(float(1.0 - time_shift_sigma(s1, 12.0, 1.0)) * 32)
                self.assertEqual(start % 4, 0)
                self.assertEqual(stop - start, 4)

        # Clamps cleanly to total_blocks - 1 (7 blocks for 32-head 8-step PDD).
        clamped = video_hires.build_stage2_sigmas(
            video_hires.REFINER_CURRENT, 10, 0.55, video_shift=12.0, pdd_heads=32
        )
        self.assertEqual(len(clamped), 7)
        self.assertEqual(video_hires.pdd_block_count(1), 0)
        self.assertEqual(video_hires.pdd_block_count(32), 8)

    def test_estimate_draft_tokens_matches_latent_frames_formula(self):
        # 124 frames -> 37 latent frames; 1088x640 -> 68x40 latents -> 34x20 = 680 tok/lat-frame
        tok_full = video_hires.estimate_draft_tokens(124, 1088, 640)
        expected_video = 37 * 34 * 20
        expected_audio = 2 * round(124 / 24 * 40)
        self.assertEqual(tok_full, expected_video + expected_audio + 1024)
        tok_half = video_hires.estimate_draft_tokens(124, 544, 320)
        self.assertLess(tok_half, tok_full // 3)

    def test_validate_request_rejects_control_and_guide(self):
        s = video_hires.VideoHiresSettings(scale=video_hires.SCALE_HALF)
        req = GenerationRequest(width=1088, height=640, frames=124, output="Video")
        self.assertEqual(video_hires.validate_request(s, req, has_control=False, has_guide=False), (544, 320))
        with self.assertRaisesRegex(H3Error, "ControlNet"):
            video_hires.validate_request(s, req, has_control=True, has_guide=False)
        with self.assertRaisesRegex(H3Error, "Guide"):
            video_hires.validate_request(s, req, has_control=False, has_guide=True)

    def test_format_status_line_warnings(self):
        s = video_hires.VideoHiresSettings(scale=video_hires.SCALE_HALF, refiner=video_hires.REFINER_REGEN_2K)
        summary, warnings = video_hires.format_status_line(
            s, 260, 1088, 640, has_control=True, has_guide=False, regen_lora_found=False, has_start_latent=True
        )
        self.assertIn("Draft 544×320", summary)
        self.assertIn("auto-downsampled", summary)
        self.assertTrue(any("ControlNet" in w for w in warnings))
        self.assertTrue(any("open_h3_regenerate_2k_lora" in w for w in warnings))


@unittest.skipIf(torch is None, "needs torch")
class VideoHiresRuntimeTests(unittest.TestCase):
    def test_downsample_guide_latents_preserves_audio(self):
        # Match the 1024x640 -> 608x384 2-stage continuation failure case (124f = 37 lat frames, 22f overlap = 7 lat frames).
        full_video = torch.randn(1, 24, 37, 40, 64)
        full_audio = torch.randn(1, 32, 2, 207)
        tail = extend.slice_tail(full_video, full_audio, 22)
        head = extend.slice_head(full_video, full_audio, 22, 124)
        draft_shapes = types.SimpleNamespace(video=(1, 24, 37, 24, 38), audio=(1, 32, 2, 207))
        full_shapes = types.SimpleNamespace(video=(1, 24, 37, 40, 64), audio=(1, 32, 2, 207))

        # Single dict (forward continuation).
        down = video_hires.downsample_guide_latents(tail, 24, 38)
        self.assertEqual(tuple(down["latent"].shape), (1, 24, 7, 24, 38))
        self.assertTrue(torch.equal(down["audio_latent"], tail["audio_latent"]))
        packed_single = extend.pack_guide_latents_list(down, draft_shapes)
        self.assertEqual(len(packed_single), 1)
        self.assertEqual(tuple(packed_single[0]["latent"].shape), (1, 24, 7, 24, 38))

        # List and tuple (bridge continuation [tail, head]).
        for container in ([tail, head], (tail, head)):
            down_pair = video_hires.downsample_guide_latents(container, 24, 38)
            self.assertEqual(len(down_pair), 2)
            for entry in down_pair:
                self.assertEqual(tuple(entry["latent"].shape), (1, 24, 7, 24, 38))
            packed_pair = extend.pack_guide_latents_list(down_pair, draft_shapes)
            self.assertEqual([g["resolved_frame_index"] for g in packed_pair], [0, 102])

        # prepare_stage1_state -> restore_full_res_state preserves exact full-res guide latents for Stage 2.
        engine = types.SimpleNamespace(
            first_frame=None,
            last_frame=None,
            references=[],
            guide_latents=[tail, head],
        )
        p = types.SimpleNamespace(width=1024, height=640)
        saved = video_hires.prepare_stage1_state(engine, p, 608, 384)
        self.assertEqual(len(extend.pack_guide_latents_list(engine.guide_latents, draft_shapes)), 2)
        video_hires.restore_full_res_state(engine, saved)
        packed_full = extend.pack_guide_latents_list(engine.guide_latents, full_shapes)
        self.assertEqual(len(packed_full), 2)
        self.assertTrue(torch.equal(packed_full[0]["latent"], tail["latent"]))
        self.assertTrue(torch.equal(packed_full[1]["latent"], head["latent"]))

    def test_decode_first_stage_runs_stage2_hook_outside_inference_mode(self):
        import forge_stubs

        fake_ck = types.ModuleType("comfy_kitchen")
        with patch.dict(sys.modules, {**forge_stubs.engine_modules(), "comfy_kitchen": fake_ck}):
            from forge_h3.native.engine import MiniMaxH3Engine

        engine = object.__new__(MiniMaxH3Engine)
        engine.forge_objects = types.SimpleNamespace(vae=types.SimpleNamespace(device=torch.device("cpu")))
        seen = {}

        def fake_hook(_eng, _x):
            seen["inference_mode"] = torch.is_inference_mode_enabled()
            return None

        engine.stage2_hook = fake_hook
        out = engine.decode_first_stage(torch.zeros(1, 1, 16))
        self.assertEqual(seen.get("inference_mode"), False)
        self.assertIsNone(engine.stage2_hook)
        self.assertEqual(tuple(out.shape), (1, 3, 1, 1))

    def test_stage2_schedule_override_monotonic(self):
        sigmas = video_hires.build_stage2_sigmas(video_hires.REFINER_CURRENT, 3, 0.55)
        override = video_hires.stage2_schedule_override(sigmas)
        out = override(3)
        self.assertEqual(len(out), 4)
        self.assertAlmostEqual(float(out[0]), 0.55, places=5)
        self.assertEqual(float(out[-1]), 0.0)
        longer = override(6)
        self.assertEqual(len(longer), 7)
        self.assertTrue(bool((longer[1:] < longer[:-1]).all()))

    def test_pinned_audio_in_forward_streams_zeros_audio_velocity(self):
        fake_ck = types.ModuleType("comfy_kitchen")
        with patch.dict(sys.modules, {"comfy_kitchen": fake_ck}):
            from forge_h3.native.transformer import MiniMaxH3Model

        model = MiniMaxH3Model(
            hidden_size=32, num_layers=1, token_refiner_num_layers=1,
            num_attention_heads=2, attention_head_dim=16, ffn_hidden_size=32,
        )
        seen = {}

        def fake_forward(x, *_a, **_kw):
            seen["audio_in"] = x[1].clone()
            return [torch.ones_like(x[0]), torch.full_like(x[1], 7.0)]

        pinned = torch.randn(1, 32, 2, 8)
        noisy_audio = torch.randn(1, 32, 2, 8) * 5.0
        video = torch.randn(1, 24, 2, 4, 4)
        with patch.object(model, "_forward", side_effect=fake_forward):
            v_out, a_out = model.forward_streams(
                [video, noisy_audio],
                torch.tensor([500.0]),
                torch.randn(1, 4, 5120),
                minimax_payload={"audio_scale": 4.0},
                pinned_audio=pinned,
            )
        # Clean pinned audio passed directly without carry scaling, and output velocity zeroed.
        self.assertTrue(torch.allclose(seen["audio_in"], pinned, atol=1e-6))
        self.assertTrue(torch.equal(a_out, torch.zeros_like(noisy_audio)))
        self.assertTrue(torch.equal(v_out, torch.ones_like(video)))

    def test_make_stage2_hook_upscales_pins_audio_and_restores_unet(self):
        fake_ck = types.ModuleType("comfy_kitchen")
        with patch.dict(sys.modules, {"comfy_kitchen": fake_ck}):
            from forge_h3.native.streams import Generation, StreamShapes

        draft_shapes = StreamShapes(video=(1, 24, 7, 16, 16), audio=(1, 32, 2, 20))
        full_shapes = StreamShapes(video=(1, 24, 7, 32, 32), audio=(1, 32, 2, 20))

        orig_unet = object()
        stage2_unet = object()
        calls = {"upscale": 0, "sample_img2img": 0, "attn": 0, "reserve": 0}

        class FakeEngine:
            def __init__(self):
                self.first_frame = torch.rand(1, 512, 512, 3)
                self.last_frame = None
                self.references = []
                self.guide_latents = None
                self.forge_objects = types.SimpleNamespace(unet=orig_unet)
                self.video_shift = 12.0
                self.audio_shift = 3.0
                self.generation = Generation(shapes=draft_shapes, seed=42, audio_scale=4.0)

            def prepare(self, _frames, _w, _h, seed):
                self.generation = Generation(shapes=full_shapes, seed=seed, audio_scale=4.0)
                return (1, 1, full_shapes.video_size + 32 * 2 * 20)

            def set_flow_shifts(self, v, a):
                self.video_shift, self.audio_shift = v, a

        engine = FakeEngine()
        req = GenerationRequest(width=512, height=512, frames=22, output="Video")
        settings = video_hires.VideoHiresSettings(
            scale=video_hires.SCALE_HALF, steps=3, strength=0.55, keep_audio=True
        )
        p = types.SimpleNamespace(width=512, height=512, steps=8, subseeds=None, subseed_strength=0.0, seed_resize_from_h=-1, seed_resize_from_w=-1, h3_state=H3RunState(captured_sample_call={"kind": "sample", "args": (None, None, "c", "uc"), "kwargs": {}}))
        saved = video_hires.prepare_stage1_state(engine, p, 256, 256)
        self.assertEqual(tuple(engine.first_frame.shape[1:3]), (256, 256))

        def fake_setup_attn(_p):
            calls["attn"] += 1
            engine.forge_objects.unet = stage2_unet

        def fake_reserve(_p):
            calls["reserve"] += 1

        def fake_upscale(lat, h, w, _path):
            calls["upscale"] += 1
            return torch.zeros(lat.shape[0], lat.shape[1], lat.shape[2], h, w)

        class FakeSampler:
            def sample_img2img(self, p_s2, packed_dev, noise, c, uc, steps=None, image_conditioning=None):
                calls["sample_img2img"] += 1
                self.seen_denoise = p_s2.denoising_strength
                self.seen_steps = steps
                self.seen_cond = (c, uc)
                return packed_dev + 0.1

        fake_sampler = FakeSampler()
        fake_modules = types.ModuleType("modules")
        fake_modules.shared = types.SimpleNamespace(state=types.SimpleNamespace(interrupted=False, skipped=False))
        fake_modules.rng = types.SimpleNamespace(
            ImageRNG=lambda shape, *_a, **_kw: types.SimpleNamespace(next=lambda: torch.zeros(shape))
        )
        fake_modules.sd_samplers = types.SimpleNamespace(create_sampler=lambda _name, _eng: fake_sampler)
        fake_patches = types.SimpleNamespace(begin_sampling=lambda: None, end_sampling=lambda: None)

        hook = video_hires.make_stage2_hook(
            p, req, settings, draft_w=256, draft_h=256, upscaler_path="u.safetensors",
            regen_lora=None, seed=42, saved_state=saved,
            setup_attention_fn=fake_setup_attn, reserve_video_fn=fake_reserve,
        )
        stage1_out = torch.randn(1, 1, draft_shapes.video_size + 32 * 2 * 20)
        with patch.dict(
            sys.modules,
            {
                "modules": fake_modules,
                "modules.shared": fake_modules.shared,
                "modules.rng": fake_modules.rng,
                "modules.sd_samplers": fake_modules.sd_samplers,
                "forge_h3.native.patches": fake_patches,
            },
        ), patch.object(video_hires.detail, "upscale_latent", side_effect=fake_upscale):
            refined = hook(engine, stage1_out)

        self.assertEqual(calls, {"upscale": 1, "sample_img2img": 1, "attn": 1, "reserve": 1})
        self.assertEqual(fake_sampler.seen_denoise, 0.99)
        self.assertEqual(fake_sampler.seen_steps, 3)
        self.assertEqual(fake_sampler.seen_cond, ("c", "uc"))
        self.assertEqual(tuple(engine.first_frame.shape[1:3]), (512, 512))
        self.assertIsNotNone(engine.generation.pinned_audio)
        # UNet restored cleanly in finally block.
        self.assertIs(engine.forge_objects.unet, orig_unet)
        self.assertEqual(refined.shape[-1], full_shapes.video_size + 32 * 2 * 20)

        # Interrupt short-circuits before upscaling.
        fake_modules.shared.state.interrupted = True
        with patch.dict(
            sys.modules,
            {
                "modules": fake_modules,
                "modules.shared": fake_modules.shared,
                "modules.rng": fake_modules.rng,
                "modules.sd_samplers": fake_modules.sd_samplers,
                "forge_h3.native.patches": fake_patches,
            },
        ):
            self.assertIsNone(hook(engine, stage1_out))

    def test_stage2_schedule_override_exact_with_denoise_099(self):
        import math

        denoise = 0.99
        for req_steps in range(1, 7):
            tail_sigmas = video_hires.build_stage2_sigmas(
                video_hires.REFINER_CURRENT, req_steps, 0.55, video_shift=12.0, pdd_heads=32
            )
            override = video_hires.stage2_schedule_override(tail_sigmas)
            expected = torch.tensor(list(tail_sigmas) + [0.0], dtype=torch.float32)

            # Simulate Forge setup_img2img_steps for both img2img_fix_steps=True and False.
            for fix_steps in (True, False):
                if fix_steps:
                    requested_steps = int(req_steps / min(denoise, 0.999))
                    t_enc = req_steps - 1
                else:
                    requested_steps = req_steps
                    t_enc = int(min(math.floor(req_steps * denoise), req_steps - 1))
                sigmas = override(requested_steps)
                active = sigmas[requested_steps - t_enc - 1:]
                torch.testing.assert_close(active, expected, rtol=1e-6, atol=1e-6)

    def test_make_stage2_hook_pdd_and_regen2k_strips_stage1_lora(self):
        fake_ck = types.ModuleType("comfy_kitchen")
        with patch.dict(sys.modules, {"comfy_kitchen": fake_ck}):
            from forge_h3.native.streams import Generation, StreamShapes

        draft_shapes = StreamShapes(video=(1, 24, 7, 16, 16), audio=(1, 32, 2, 20))
        full_shapes = StreamShapes(video=(1, 24, 7, 32, 32), audio=(1, 32, 2, 20))

        original_unet = object()
        stage1_pdd_unet = object()
        seen_lora_base = []

        class FakeEngine:
            def __init__(self):
                self.first_frame = None
                self.last_frame = None
                self.references = []
                self.guide_latents = None
                self.forge_objects_original = types.SimpleNamespace(unet=original_unet)
                self.forge_objects = types.SimpleNamespace(unet=stage1_pdd_unet)
                self.video_shift = 12.0
                self.audio_shift = 3.0
                self.generation = Generation(shapes=draft_shapes, seed=7, audio_scale=4.0)

            def pdd_heads(self):
                return 32 if self.forge_objects.unet is stage1_pdd_unet else 1

            def prepare(self, _frames, _w, _h, seed):
                self.generation = Generation(shapes=full_shapes, seed=seed, audio_scale=4.0)
                return (1, 1, full_shapes.video_size + 32 * 2 * 20)

            def set_flow_shifts(self, v, a):
                self.video_shift, self.audio_shift = v, a

        class FakeSampler:
            def sample_img2img(self, p_s2, packed_dev, noise, c, uc, steps=None, image_conditioning=None):
                self.seen_steps = steps
                self.seen_cfg = getattr(p_s2, "cfg_scale", None)
                self.seen_sigmas = p_s2.sampler_noise_scheduler_override(steps)
                return packed_dev

        fake_modules = types.ModuleType("modules")
        fake_modules.shared = types.SimpleNamespace(state=types.SimpleNamespace(interrupted=False, skipped=False))
        fake_modules.rng = types.SimpleNamespace(
            ImageRNG=lambda shape, *_a, **_kw: types.SimpleNamespace(next=lambda: torch.zeros(shape))
        )
        fake_patches = types.SimpleNamespace(begin_sampling=lambda: None, end_sampling=lambda: None)
        stage1_out = torch.randn(1, 1, draft_shapes.video_size + 32 * 2 * 20)
        req = GenerationRequest(width=512, height=512, frames=22, output="Video")

        # 1) REFINER_CURRENT with PDD 32-head LoRA keeps base_unet and snaps to exact (0.8, 0.6316) blocks.
        engine = FakeEngine()
        sampler_pdd = FakeSampler()
        fake_modules.sd_samplers = types.SimpleNamespace(create_sampler=lambda _name, _eng: sampler_pdd)
        p = types.SimpleNamespace(width=512, height=512, steps=8, cfg_scale=2.0, subseeds=None, subseed_strength=0.0, seed_resize_from_h=-1, seed_resize_from_w=-1, h3_state=H3RunState(captured_sample_call={"kind": "sample", "args": (None, None, "c", "uc"), "kwargs": {}}))
        saved = video_hires.prepare_stage1_state(engine, p, 256, 256)
        settings_pdd = video_hires.VideoHiresSettings(
            scale=video_hires.SCALE_HALF, refiner=video_hires.REFINER_CURRENT, steps=2, strength=0.55
        )
        hook_pdd = video_hires.make_stage2_hook(
            p, req, settings_pdd, draft_w=256, draft_h=256, upscaler_path="u.safetensors",
            regen_lora=None, seed=7, saved_state=saved,
            setup_attention_fn=lambda _p: None, reserve_video_fn=lambda _p: None,
            base_unet=stage1_pdd_unet,
        )
        with patch.dict(
            sys.modules,
            {
                "modules": fake_modules,
                "modules.shared": fake_modules.shared,
                "modules.rng": fake_modules.rng,
                "modules.sd_samplers": fake_modules.sd_samplers,
                "forge_h3.native.patches": fake_patches,
            },
        ), patch.object(
            video_hires.detail, "upscale_latent",
            side_effect=lambda lat, h, w, _p: torch.zeros(lat.shape[0], lat.shape[1], lat.shape[2], h, w),
        ):
            hook_pdd(engine, stage1_out)

        self.assertEqual(sampler_pdd.seen_steps, 2)
        self.assertAlmostEqual(float(sampler_pdd.seen_sigmas[0]), 0.8, places=4)
        self.assertAlmostEqual(float(sampler_pdd.seen_sigmas[1]), 0.6316, places=3)
        self.assertEqual(float(sampler_pdd.seen_sigmas[2]), 0.0)
        self.assertIs(engine.forge_objects.unet, stage1_pdd_unet)

        # 2) REFINER_REGEN_2K resets to forge_objects_original.unet before applying Regen 2K LoRA and sets cfg_scale=1.0.
        engine2 = FakeEngine()
        sampler_r2k = FakeSampler()
        fake_modules.sd_samplers = types.SimpleNamespace(create_sampler=lambda _name, _eng: sampler_r2k)
        saved2 = video_hires.prepare_stage1_state(engine2, p, 256, 256)
        settings_r2k = video_hires.VideoHiresSettings(
            scale=video_hires.SCALE_HALF, refiner=video_hires.REFINER_REGEN_2K, steps=3, strength=0.75
        )
        hook_r2k = video_hires.make_stage2_hook(
            p, req, settings_r2k, draft_w=256, draft_h=256, upscaler_path="u.safetensors",
            regen_lora="regen.safetensors", seed=7, saved_state=saved2,
            setup_attention_fn=lambda _p: None, reserve_video_fn=lambda _p: None,
            base_unet=stage1_pdd_unet,
        )

        def fake_apply_lora(eng, _path):
            seen_lora_base.append(eng.forge_objects.unet)

        with patch.dict(
            sys.modules,
            {
                "modules": fake_modules,
                "modules.shared": fake_modules.shared,
                "modules.rng": fake_modules.rng,
                "modules.sd_samplers": fake_modules.sd_samplers,
                "forge_h3.native.patches": fake_patches,
            },
        ), patch.object(
            video_hires.detail, "upscale_latent",
            side_effect=lambda lat, h, w, _p: torch.zeros(lat.shape[0], lat.shape[1], lat.shape[2], h, w),
        ), patch.object(video_hires.detail, "apply_lora", side_effect=fake_apply_lora):
            hook_r2k(engine2, stage1_out)

        self.assertEqual(seen_lora_base, [original_unet])
        self.assertEqual(sampler_r2k.seen_cfg, 1.0)
        self.assertEqual(sampler_r2k.seen_steps, 3)
        self.assertAlmostEqual(float(sampler_r2k.seen_sigmas[0]), 0.75, places=4)
        self.assertIs(engine2.forge_objects.unet, stage1_pdd_unet)


class FromLatentTests(unittest.TestCase):
    def test_parse_settings_and_label_for_from_latent(self):
        s = video_hires.parse_settings(
            (video_hires.SCALE_FROM_LATENT, video_hires.REFINER_CURRENT, 2, 0.55, True, {"path": "/tmp/a.h3full.safetensors"})
        )
        self.assertTrue(s.is_from_latent)
        self.assertTrue(s.active)
        self.assertEqual(s.source_latent, "/tmp/a.h3full.safetensors")
        self.assertFalse(s.override_loras)
        self.assertTrue(s.label().startswith("From latent,"))

        s_ovr = video_hires.parse_settings(
            (
                video_hires.SCALE_FROM_LATENT,
                video_hires.REFINER_CURRENT,
                2,
                0.55,
                True,
                {"path": "/tmp/a.h3full.safetensors"},
                True,
            )
        )
        self.assertTrue(s_ovr.override_loras)

        from forge_h3 import integration

        values = [None] * (integration.PANEL_HIRES_OVERRIDE_LORAS + 1)
        values[integration.PANEL_ACCEL.start] = video_hires.SCALE_FROM_LATENT
        values[integration.PANEL_HIRES_OVERRIDE_LORAS] = True
        self.assertTrue(integration.panel_accel(values)["video_hires"].override_loras)
        self.assertFalse(integration.panel_accel(values[:-1])["video_hires"].override_loras)

    def test_plan_windows_single_multi_and_auto_chunking(self):
        # Single window fitting within token budget (90f @ 1664x1152 and 124f @ 1280x768)
        s_90 = extend.ContinuationState(
            path=__import__("pathlib").Path("w90.h3cont.safetensors"),
            video_latent=torch.zeros(1, 24, 27, 40, 64),
            audio_latent=None, frames=90, width=1024, height=640, seed=5,
        )
        p_90 = video_hires.plan_latent_upscale_windows(s_90, 1664, 1152)
        self.assertEqual(len(p_90), 1)
        self.assertEqual((p_90[0].start_lat, p_90[0].end_lat, p_90[0].frames), (0, 27, 90))

        s_124 = extend.ContinuationState(
            path=__import__("pathlib").Path("w1.h3cont.safetensors"),
            video_latent=torch.zeros(1, 24, 37, 40, 64),
            audio_latent=None, frames=124, width=1024, height=640, seed=5,
        )
        p_124 = video_hires.plan_latent_upscale_windows(s_124, 1280, 768)
        self.assertEqual(len(p_124), 1)
        self.assertEqual((p_124[0].start_lat, p_124[0].end_lat, p_124[0].frames), (0, 37, 124))

        # Long single-window drafts auto-chunk cleanly within token budget
        cases = (
            (107, 32, 1920, 1152),
            (124, 37, 1664, 1152),
            (175, 52, 1664, 1152),
            (209, 62, 1664, 1152),
        )
        for frames, lat_t, tw, th in cases:
            s_long = extend.ContinuationState(
                path=__import__("pathlib").Path("long.h3cont.safetensors"),
                video_latent=torch.zeros(1, 24, lat_t, 36, 60),
                audio_latent=None, frames=frames, width=960, height=576, seed=10,
            )
            chunks = video_hires.plan_latent_upscale_windows(s_long, tw, th)
            max_lat = video_hires.max_refine_latent_frames(tw, th)
            self.assertGreater(len(chunks), 1, f"{frames}f @ {tw}x{th}")
            self.assertEqual(chunks[0].start_lat, 0)
            self.assertEqual(chunks[-1].end_lat, lat_t)
            for idx, c in enumerate(chunks):
                self.assertEqual(c.start_lat % 5, 0)
                length = c.end_lat - c.start_lat
                self.assertEqual((length - 2) % 5, 0)
                self.assertLessEqual(length, max_lat)
                if idx > 0:
                    ov_lat = chunks[idx - 1].end_lat - c.start_lat
                    self.assertGreaterEqual(ov_lat, 2)
                    self.assertEqual((ov_lat - 2) % 5, 0)
                    self.assertEqual(c.overlap_frames, extend.pixel_frames(ov_lat))

        # Multi-window .h3full preserves stored windows and prompts when each fits within target budget
        specs = (
            extend.window_spec_entry(0, 37, overlap_frames=0, prompt="p1", seed=1),
            extend.window_spec_entry(30, 67, overlap_frames=22, prompt="p2", seed=2),
        )
        s_full = extend.ContinuationState(
            path=__import__("pathlib").Path("full.h3full.safetensors"),
            video_latent=torch.zeros(1, 24, 67, 40, 64),
            audio_latent=None, frames=extend.pixel_frames(67), width=1024, height=640,
            seed=2, is_full=True, window_specs=specs,
        )
        pf = video_hires.plan_latent_upscale_windows(s_full, 1280, 768)
        self.assertEqual(len(pf), 2)
        self.assertEqual((pf[0].prompt, pf[1].prompt, pf[1].overlap_frames), ("p1", "p2", 22))

    def test_resolve_from_latent_prompts_all_modes(self):
        wins = [
            video_hires.LatentUpscaleWindow(0, 37, 124, 0, "first shot", 1),
            video_hires.LatentUpscaleWindow(30, 67, 124, 22, "second shot", 2),
        ]
        # 1) Inline --- overrides
        self.assertEqual(video_hires.resolve_from_latent_prompts("A\n---\nB", wins), ["A", "B"])
        # 2) Empty prompt restores stored
        self.assertEqual(video_hires.resolve_from_latent_prompts("", wins), ["first shot", "second shot"])
        # 3) Pasted Window 1 prompt restores Window 2+
        self.assertEqual(video_hires.resolve_from_latent_prompts("first shot", wins), ["first shot", "second shot"])
        # 4) Custom prompt applies to all windows
        self.assertEqual(video_hires.resolve_from_latent_prompts("override all", wins), ["override all", "override all"])

    def test_slice_source_audio_latent_exact_and_padded(self):
        audio = torch.arange(200, dtype=torch.float32).view(1, 1, 1, 200).expand(1, 32, 2, 200).clone()
        s0 = video_hires.slice_source_audio_latent(audio, 0, 124)
        self.assertEqual(tuple(s0.shape), (1, 32, 2, round(124 / 24 * 40)))
        self.assertEqual(float(s0[0, 0, 0, 0]), 0.0)
        s_pad = video_hires.slice_source_audio_latent(audio, 30, 124)
        self.assertEqual(tuple(s_pad.shape), (1, 32, 2, round(124 / 24 * 40)))
        self.assertEqual(float(s_pad[0, 0, 0, -1]), 199.0)

    def test_format_status_line_from_latent_and_anchor_warnings(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "draft.h3full.safetensors"
            draft_anchor = root / "start_draft.h3cont.safetensors"
            hi_anchor = root / "start_hi.h3cont.safetensors"
            extend.save_checkpoint(
                src, torch.zeros(1, 24, 22, 8, 8), torch.zeros(1, 32, 2, 122),
                frames=extend.pixel_frames(22), width=128, height=128, is_full=True,
                window_specs=[
                    extend.window_spec_entry(0, 12, overlap_frames=0, prompt="a", seed=1),
                    extend.window_spec_entry(5, 22, overlap_frames=22, prompt="b", seed=2),
                ],
            )
            extend.save_checkpoint(draft_anchor, torch.zeros(1, 24, 12, 8, 8), None, frames=39, width=128, height=128)
            extend.save_checkpoint(hi_anchor, torch.zeros(1, 24, 12, 16, 16), None, frames=39, width=256, height=256)

            # Missing file
            s_miss = video_hires.VideoHiresSettings(scale=video_hires.SCALE_FROM_LATENT)
            _, w_miss = video_hires.format_status_line(s_miss, 39, 256, 256)
            self.assertTrue(any("Select a" in w for w in w_miss))

            # Valid source + draft-res Start latent warns
            s_ok = video_hires.VideoHiresSettings(scale=video_hires.SCALE_FROM_LATENT, source_latent=str(src))
            summary, w_draft = video_hires.format_status_line(
                s_ok, 39, 256, 256, has_start_latent=True, start_latent_path=str(draft_anchor)
            )
            self.assertIn("2 windows", summary)
            self.assertTrue(any("must match target size" in w for w in w_draft))

            # High-res Start latent matches cleanly
            _, w_hi = video_hires.format_status_line(
                s_ok, 39, 256, 256, has_start_latent=True, start_latent_path=str(hi_anchor)
            )
            self.assertEqual(w_hi, [])

    @unittest.skipIf(torch is None, "needs torch")
    def test_install_from_latent_sampler_and_run_windows(self):
        import tempfile
        from pathlib import Path

        from forge_h3.native.streams import StreamShapes

        class FakeSampler:
            def __init__(self, capture_only=False):
                self.capture_only = capture_only
                self.calls = 0
                self.seen_init = None

            def sample(self, *args, **kwargs):
                self.calls += 1
                raise AssertionError("Stage 1 sample() must be skipped in From latent mode")

            def sample_img2img(self, p_s2, x, noise, c, uc, steps=None, image_conditioning=None):
                self.calls += 1
                self.seen_init = x
                return x

        class FakeEngine:
            def __init__(self):
                self.first_frame = None
                self.last_frame = None
                self.references = []
                self.guide = None
                self.guide_latents = None
                self.video_shift = 12.0
                self.audio_shift = 3.0
                self.unet = types.SimpleNamespace(
                    model=types.SimpleNamespace(diffusion_model=types.SimpleNamespace(generation=None))
                )
                self.forge_objects = types.SimpleNamespace(
                    unet=self.unet,
                    vae=types.SimpleNamespace(
                        device=torch.device("cpu"),
                        vae_dtype=torch.float32,
                        first_stage_model=types.SimpleNamespace(
                            decode=lambda z: torch.zeros(1, 3, extend.pixel_frames(int(z.shape[2])), int(z.shape[3]) * 16, int(z.shape[4]) * 16)
                        ),
                    ),
                )
                self.forge_objects_original = types.SimpleNamespace(unet=self.unet)
                self.generation = None

            def set_flow_shifts(self, v, a):
                self.video_shift, self.audio_shift = v, a

            def set_guide(self, g):
                self.guide = g

            def set_guide_latents(self, g):
                self.guide_latents = g

            def set_capture_latents(self, _flag):
                pass

            def pdd_heads(self):
                return 1

            def get_learned_conditioning(self, prompts):
                return prompts

            def prepare(self, frames, width, height, seed):
                t_lat = extend.latent_frames(frames)
                at = round(frames / 24 * 40)
                shapes = StreamShapes(video=(1, 24, t_lat, height // 16, width // 16), audio=(1, 32, 2, at))
                self.generation = types.SimpleNamespace(
                    shapes=shapes, seed=seed, audio_scale=4.0, pinned_audio=None, veda=None,
                    frames=None, waveform=None, video_latent=None, audio_latent=None,
                )
                self.forge_objects.unet.model.diffusion_model.generation = self.generation
                return (1, 1, shapes.video_size + 32 * 2 * at)

            def decode_first_stage(self, samples):
                v, a = self.generation.shapes.unpack(samples[:1].float().cpu())
                self.generation.video_latent = v
                self.generation.audio_latent = a / self.generation.audio_scale
                f_cnt = extend.pixel_frames(v.shape[2])
                self.generation.frames = torch.zeros(f_cnt, 3, 256, 256)
                self.generation.waveform = torch.zeros(2, round(f_cnt / 24 * 32000))

        fake_modules = types.ModuleType("modules")
        fake_modules.shared = types.SimpleNamespace(
            state=types.SimpleNamespace(interrupted=False, skipped=False)
        )
        fake_rng = types.SimpleNamespace(
            ImageRNG=lambda shape, seeds, **kw: types.SimpleNamespace(next=lambda: torch.zeros(1, *shape))
        )
        stage2_sampler = FakeSampler()
        fake_modules.rng = fake_rng
        fake_modules.sd_samplers = types.SimpleNamespace(create_sampler=lambda _n, _e: stage2_sampler)
        fake_patches = types.SimpleNamespace(begin_sampling=lambda: None, end_sampling=lambda: None)

        engine = FakeEngine()
        req = GenerationRequest(width=256, height=256, frames=39, output="Video", include_audio=True)
        src_state = extend.ContinuationState(
            path=Path("full.h3full.safetensors"),
            video_latent=torch.ones(1, 24, 19, 8, 8),
            audio_latent=torch.full((1, 32, 2, round(extend.pixel_frames(19) / 24 * 40)), 0.5),
            frames=extend.pixel_frames(19), width=128, height=128, seed=1, is_full=True,
        )
        wins = [
            video_hires.LatentUpscaleWindow(0, 12, 39, 0, "p1", 1),
            video_hires.LatentUpscaleWindow(5, 19, 46, 22, "p2", 2),
        ]
        wins[1] = video_hires.LatentUpscaleWindow(5, 17, 39, 22, "p2", 2)
        settings = video_hires.VideoHiresSettings(
            scale=video_hires.SCALE_FROM_LATENT, source_latent="full.h3full.safetensors", steps=2, strength=0.55
        )
        outer_sampler = FakeSampler()
        p = types.SimpleNamespace(sd_model=engine, sampler=outer_sampler, cfg_scale=1.0, prompt="p1", negative_prompt="", h3_state=H3RunState(captured_sample_call=None))
        engine.prepare(39, 256, 256, 1)
        video_hires.install_from_latent_sampler(
            p, req, settings, source_state=src_state, win0=wins[0],
            upscaler_path="u.safetensors", regen_lora=None, seed=1,
            setup_attention_fn=lambda _p: None, reserve_video_fn=lambda _p: None,
            base_unet=engine.unet,
        )
        with patch.dict(
            sys.modules,
            {
                "modules": fake_modules,
                "modules.shared": fake_modules.shared,
                "modules.rng": fake_rng,
                "modules.sd_samplers": fake_modules.sd_samplers,
                "forge_h3.native.patches": fake_patches,
            },
        ), patch.object(
            video_hires.detail, "upscale_latent",
            side_effect=lambda lat, h, w, _p: torch.full((lat.shape[0], lat.shape[1], lat.shape[2], h, w), 2.0),
        ):
            out0 = p.sampler.sample(p, torch.zeros(1, 1, 1, 1), "cond", "uc")
            self.assertEqual(outer_sampler.calls, 0)
            self.assertEqual(stage2_sampler.calls, 1)
            self.assertIsNotNone(engine.generation.pinned_audio)
            engine.decode_first_stage(out0)

            with tempfile.TemporaryDirectory() as tmp:
                ckpt = Path(tmp) / f"out{extend.SUFFIX}"
                full_ckpt = Path(tmp) / f"out{extend.FULL_SUFFIX}"
                import numpy as np
                res = video_hires.run_from_latent_windows(
                    p, req, settings, engine, source_state=src_state,
                    windows=wins, prompts=["p1", "p2"],
                    first_frames=np.zeros((39, 256, 256, 3), dtype=np.uint8),
                    first_audio=np.zeros((2, round(39 / 24 * 32000)), dtype=np.float32),
                    first_video_latent=engine.generation.video_latent,
                    first_audio_latent=engine.generation.audio_latent,
                    upscaler_path="u.safetensors", regen_lora=None, crossfade_frames=6,
                    checkpoint_path=ckpt, full_checkpoint_path=full_ckpt,
                    save_latent=True, save_full_latent=True,
                    setup_attention_fn=lambda _p: None, reserve_video_fn=lambda _p: None,
                )
                (acc_f, _acc_a, last_v, _last_a, full_v, _full_a, specs, completed, _last_seed, interrupted) = res
                self.assertFalse(interrupted)
                self.assertEqual(completed, 2)
                self.assertEqual(stage2_sampler.calls, 2)
                self.assertEqual(len(acc_f), 39 + 39 - 22)
                self.assertEqual(last_v.shape, (1, 24, 12, 16, 16))
                self.assertEqual(full_v.shape, (1, 24, 17, 16, 16))
                self.assertEqual(len(specs), 2)
                self.assertTrue(ckpt.exists())
                self.assertTrue(full_ckpt.exists())
                self.assertTrue(extend.inspect_checkpoint(full_ckpt).is_full)
                self.assertEqual(extend.inspect_checkpoint(ckpt).window_specs[0]["prompt"], "p2")

    def test_lora_tag_helpers_preserve_h3_tags_and_multiline_structure(self):
        raw = (
            "<lora:8step:1> <Picture 1> enters the room.\n\n"
            "<d>Hello there!</d> <lyco:styleA:0.6> <lora:8step:0.5>"
        )
        self.assertEqual(
            extend.extract_lora_tags(raw),
            ["<lora:8step:0.5>", "<lyco:styleA:0.6>"],
        )
        self.assertEqual(
            extend.strip_lora_tags(raw),
            "<Picture 1> enters the room.\n\n<d>Hello there!</d>",
        )
        self.assertEqual(
            extend.prepend_lora_tags(["<lora:charA:0.8>"], "<Picture 1> runs."),
            "<lora:charA:0.8> <Picture 1> runs.",
        )

    def test_resolve_from_latent_prompts_lora_aware(self):
        wins = [
            video_hires.LatentUpscaleWindow(
                0, 37, 124, 0, "<lora:8step:1> <lora:charA:0.8> first shot", 1
            ),
            video_hires.LatentUpscaleWindow(30, 67, 124, 22, "second shot", 2),
        ]
        # override_loras=False + empty box preserves latent LoRAs on Window 1, strips from Window 2+
        self.assertEqual(
            video_hires.resolve_from_latent_prompts("", wins, override_loras=False),
            ["<lora:8step:1> <lora:charA:0.8> first shot", "second shot"],
        )
        # override_loras=True + empty box strips all latent LoRAs while restoring all window prompts
        self.assertEqual(
            video_hires.resolve_from_latent_prompts("", wins, override_loras=True),
            ["first shot", "second shot"],
        )
        # override_loras=True + LoRA-only prompt box keeps only prompt LoRAs and restores all prompts
        self.assertEqual(
            video_hires.resolve_from_latent_prompts(
                "<lora:charA:0.8> <lora:styleB:0.6>", wins, override_loras=True
            ),
            ["<lora:charA:0.8> <lora:styleB:0.6> first shot", "second shot"],
        )
        # override_loras=False + LoRA-only prompt box merges new tags and updates weights in place
        self.assertEqual(
            video_hires.resolve_from_latent_prompts(
                "<lora:extra:0.5> <lora:charA:0.4>", wins, override_loras=False
            ),
            ["<lora:8step:1> <lora:charA:0.4> <lora:extra:0.5> first shot", "second shot"],
        )
        # Pasted Window 1 (via ↙️) with <lora:8step:1> deleted still restores Window 2+ cleanly
        self.assertEqual(
            video_hires.resolve_from_latent_prompts(
                "<lora:charA:0.8> first shot", wins, override_loras=False
            ),
            ["<lora:charA:0.8> first shot", "second shot"],
        )
        # Inline --- puts prompt LoRAs on Window 1 only and strips them from Window 2+
        self.assertEqual(
            video_hires.resolve_from_latent_prompts(
                "<lora:s:0.7> A\n---\n<lora:extra:1> B", wins, override_loras=False
            ),
            ["<lora:s:0.7> <lora:extra:1> A", "B"],
        )
        # Status line reports LoRAs: prompt only when override_loras=True
        settings = video_hires.VideoHiresSettings(
            scale=video_hires.SCALE_FROM_LATENT, override_loras=True
        )
        summary, _warnings = video_hires.format_status_line(settings, 124, 1024, 640)
        self.assertIn("LoRAs: prompt only", summary)

    def test_encode_window_conditioning_strips_lora_tags(self):
        from forge_h3 import continuation_runner

        seen = []

        class FakeEngine:
            def get_learned_conditioning(self, prompts):
                seen.extend(prompts)
                return prompts

        p = types.SimpleNamespace(steps=8)
        with patch.dict(sys.modules, {"modules": types.ModuleType("modules")}):
            continuation_runner.encode_window_conditioning(
                p, FakeEngine(), "<lora:8step:1> <Picture 1> waves <d>hi</d>"
            )
        self.assertEqual(seen, ["<Picture 1> waves <d>hi</d>"])

    def test_run_from_latent_windows_skips_reencode_on_auto_chunked_subwindows(self):
        import tempfile
        from pathlib import Path

        import numpy as np

        chunk_wins = [
            video_hires.LatentUpscaleWindow(0, 12, 39, 0, "<lora:8step:1> shot 1", 1),
            video_hires.LatentUpscaleWindow(5, 17, 39, 22, "<lora:8step:1> shot 1", 1),
            video_hires.LatentUpscaleWindow(10, 22, 39, 22, "<lora:8step:1> shot 1", 1),
        ]
        resolved = video_hires.resolve_from_latent_prompts("", chunk_wins, override_loras=False)
        self.assertEqual(resolved, ["<lora:8step:1> shot 1", "shot 1", "shot 1"])

        class ChunkEngine:
            def __init__(self):
                self.unet = object()
                self.forge_objects = types.SimpleNamespace(
                    unet=self.unet,
                    vae=types.SimpleNamespace(
                        device=torch.device("cpu"),
                        vae_dtype=torch.float32,
                        first_stage_model=types.SimpleNamespace(
                            decode=lambda z: torch.zeros(1, 3, extend.pixel_frames(int(z.shape[2])), int(z.shape[3]) * 16, int(z.shape[4]) * 16)
                        ),
                    ),
                )
                self.video_shift = 12.0
                self.audio_shift = 12.0
                self.first_frame = None
                self.last_frame = None
                self.guide = None
                self.guide_latents = None
                self.capture_latents = False
                self.generation = types.SimpleNamespace(
                    seed=1,
                    shapes=types.SimpleNamespace(
                        video=(1, 24, 12, 16, 16),
                        video_size=24 * 12 * 16 * 16,
                        audio=(1, 32, 2, 65),
                        pack=lambda v, a: torch.zeros(1, 1, 1, 1),
                        unpack=lambda _x: (torch.zeros(1, 24, 12, 16, 16), torch.zeros(1, 32, 2, 65)),
                    ),
                    video_latent=torch.zeros(1, 24, 12, 16, 16),
                    audio_latent=torch.zeros(1, 32, 2, 65),
                    frames=torch.zeros(39, 3, 256, 256),
                    waveform=torch.zeros(2, round(39 / 24 * 32000)),
                    pinned_audio=None,
                    audio_scale=1.0,
                    veda=None,
                )

            def set_guide(self, g):
                self.guide = g

            def set_guide_latents(self, gl):
                self.guide_latents = gl

            def set_capture_latents(self, flag):
                self.capture_latents = flag

            def set_flow_shifts(self, v, a):
                self.video_shift, self.audio_shift = v, a

            def prepare(self, _f, _w, _h, seed):
                self.generation.seed = seed
                return (1, 1, 1, 1)

            def decode_first_stage(self, _x):
                self.generation.video_latent = torch.zeros(1, 24, 12, 16, 16)
                self.generation.audio_latent = torch.zeros(1, 32, 2, 65)
                self.generation.frames = torch.zeros(39, 3, 256, 256)
                self.generation.waveform = torch.zeros(2, round(39 / 24 * 32000))

        class DummySampler:
            def sample_img2img(self, _p, x, *_a, **_k):
                return x

        class DummyRNG:
            def __init__(self, shape, *_a, **_k):
                self.shape = shape

            def next(self):
                return torch.zeros(self.shape)

        fake_shared = types.SimpleNamespace(state=types.SimpleNamespace(interrupted=False, skipped=False))
        fake_rng = types.SimpleNamespace(ImageRNG=DummyRNG)
        fake_sd_samplers = types.SimpleNamespace(create_sampler=lambda _n, _e: DummySampler())
        fake_modules = types.SimpleNamespace(shared=fake_shared, rng=fake_rng, sd_samplers=fake_sd_samplers)
        fake_patches = types.SimpleNamespace(begin_sampling=lambda: None, end_sampling=lambda: None)

        src_state = extend.ContinuationState(
            path=Path("full.h3full.safetensors"),
            video_latent=torch.zeros(1, 24, 22, 8, 8),
            audio_latent=torch.zeros(1, 32, 2, 120),
            frames=extend.pixel_frames(22),
            width=128,
            height=128,
            seed=1,
            is_full=True,
        )
        req = types.SimpleNamespace(width=256, height=256, frames=39, include_audio=True)
        settings = video_hires.VideoHiresSettings(
            scale=video_hires.SCALE_FROM_LATENT, source_latent="full.h3full.safetensors", steps=2, strength=0.55
        )
        p = types.SimpleNamespace(cfg_scale=1.0, prompt=resolved[0], negative_prompt="", h3_state=H3RunState(captured_sample_call={
                "kind": "sample",
                "args": (None, torch.zeros(1, 1, 1, 1), "cond", "uc"),
                "kwargs": {},
            }))
        encode_calls = []
        with patch.dict(
            sys.modules,
            {
                "modules": fake_modules,
                "modules.shared": fake_shared,
                "modules.rng": fake_rng,
                "modules.sd_samplers": fake_sd_samplers,
                "forge_h3.native.patches": fake_patches,
            },
        ), patch.object(
            video_hires.detail,
            "upscale_latent",
            side_effect=lambda lat, h, w, _p: torch.full((lat.shape[0], lat.shape[1], lat.shape[2], h, w), 1.0),
        ), patch(
            "forge_h3.continuation_runner.encode_window_conditioning",
            side_effect=lambda _p, _e, prompt, **_k: encode_calls.append(prompt) or "cond2",
        ), tempfile.TemporaryDirectory() as tmp:
            res = video_hires.run_from_latent_windows(
                p,
                req,
                settings,
                ChunkEngine(),
                source_state=src_state,
                windows=chunk_wins,
                prompts=resolved,
                first_frames=np.zeros((39, 256, 256, 3), dtype=np.uint8),
                first_audio=np.zeros((2, round(39 / 24 * 32000)), dtype=np.float32),
                first_video_latent=torch.zeros(1, 24, 12, 16, 16),
                first_audio_latent=torch.zeros(1, 32, 2, 65),
                upscaler_path="u.safetensors",
                regen_lora=None,
                crossfade_frames=6,
                checkpoint_path=Path(tmp) / f"out{extend.SUFFIX}",
                full_checkpoint_path=Path(tmp) / f"out{extend.FULL_SUFFIX}",
                save_latent=False,
                save_full_latent=False,
                setup_attention_fn=lambda _p: None,
                reserve_video_fn=lambda _p: None,
            )
            self.assertEqual(res[7], 3)
            self.assertEqual(encode_calls, [])

    def test_prepare_continuation_request_multi_window_bridge_and_backward(self):
        import tempfile
        from pathlib import Path

        from forge_h3 import continuation_runner, extend
        from forge_h3.contracts import H3Error

        with tempfile.TemporaryDirectory() as tmp:
            start_ckpt = Path(tmp) / f"start{extend.SUFFIX}"
            end_ckpt = Path(tmp) / f"end{extend.SUFFIX}"
            # 22 latent frames = 73 px frames (5*4+2); 22-latent head fits in 73f window with 22f overlap.
            vid = torch.zeros(1, 24, 22, 8, 8)
            extend.save_checkpoint(start_ckpt, vid, None, frames=73, width=128, height=128, seed=1)
            extend.save_checkpoint(end_ckpt, vid, None, frames=73, width=128, height=128, seed=2)

            req = types.SimpleNamespace(
                output="Video", width=128, height=128, frames=124, include_audio=False,
                first_frame=None, last_frame=None,
            )
            bridge_cont = extend.ContinuationSettings(
                save_latent=True,
                continue_from=str(start_ckpt),
                continue_to=str(end_ckpt),
                windows=1,
                overlap_frames=22,
                stitch_previous=False,
                direction=extend.DIRECTION_BRIDGE,
            )
            p_bridge = types.SimpleNamespace(prompt="bridge scene", h3_state=H3RunState(media=MediaRunState(guide=None)))
            continuation_runner.prepare_continuation_request(
                p_bridge, req, bridge_cont, is_img2img=False, soundtrack=None,
                allow_inline_split=False, planned_windows=3, last_window_frames=73,
            )
            self.assertEqual(len(p_bridge.h3_state.continuation.tail), 1)
            self.assertIsNotNone(p_bridge.h3_state.continuation.end_head)
            self.assertEqual(p_bridge.h3_state.continuation.end_head["resolved_frame_index"], 73 - 22)

            backward_cont = extend.ContinuationSettings(
                save_latent=True,
                continue_from=str(end_ckpt),
                windows=1,
                overlap_frames=22,
                stitch_previous=False,
                direction=extend.DIRECTION_BACKWARD,
            )
            p_back = types.SimpleNamespace(prompt="backward scene", h3_state=H3RunState(media=MediaRunState(guide=None)))
            with self.assertRaises(H3Error):
                continuation_runner.prepare_continuation_request(
                    p_back, req, backward_cont, is_img2img=False, soundtrack=None,
                    allow_inline_split=False, planned_windows=2, last_window_frames=73,
                )

    def test_auto_chunked_two_window_draft_aligns_stored_and_inline_prompts(self):
        from pathlib import Path

        from forge_h3 import extend, video_hires

        # Two 124f (37-latent) draft windows with 22f (7-latent) overlap -> total 67 latents.
        # At 1920x1152, max_refine_latent_frames == 22 (73f), so each draft window chunks into 2+ sub-windows.
        specs = [
            extend.window_spec_entry(0, 37, overlap_frames=0, prompt="<lora:acc8:1.0> Draft scene one", seed=10),
            extend.window_spec_entry(30, 67, overlap_frames=22, prompt="Draft scene two", seed=11),
        ]
        state = extend.ContinuationState(
            path=Path("draft.h3full.safetensors"),
            video_latent=torch.zeros(1, 24, 67, 8, 8),
            audio_latent=None,
            frames=extend.pixel_frames(67),
            width=960,
            height=576,
            seed=10,
            is_full=True,
            window_specs=tuple(specs),
        )
        planned = video_hires.plan_latent_upscale_windows(state, 1920, 1152, overlap_frames=22)
        self.assertGreater(len(planned), 2)
        src0 = [w for w in planned if w.source_window_index == 0]
        src1 = [w for w in planned if w.source_window_index == 1]
        self.assertGreaterEqual(len(src0), 2)
        self.assertGreaterEqual(len(src1), 2)
        self.assertEqual(len(src0) + len(src1), len(planned))
        self.assertTrue(all(w.prompt == "<lora:acc8:1.0> Draft scene one" for w in src0))
        self.assertTrue(all(w.prompt == "Draft scene two" for w in src1))

        restored = video_hires.resolve_from_latent_prompts("", planned)
        self.assertEqual(restored[0], "<lora:acc8:1.0> Draft scene one")
        for i, w in enumerate(planned):
            expected = "Draft scene one" if w.source_window_index == 0 else "Draft scene two"
            self.assertEqual(extend.strip_lora_tags(restored[i]), expected)

        inline = video_hires.resolve_from_latent_prompts("<lora:ref:0.8> Scene A\n---\nScene B", planned)
        self.assertEqual(inline[0], "<lora:ref:0.8> Scene A")
        for i, w in enumerate(planned):
            expected = "Scene A" if w.source_window_index == 0 else "Scene B"
            self.assertEqual(extend.strip_lora_tags(inline[i]), expected)

    def test_run_from_latent_windows_preserves_loras_and_subtracts_cont_overlap(self):
        import tempfile
        from pathlib import Path

        import numpy as np

        from forge_h3 import extend, video_hires

        class FakeUnet:
            def __init__(self):
                self.model = types.SimpleNamespace(predictor=types.SimpleNamespace())

            def clone(self):
                return self

        class ChunkEngine:
            def __init__(self):
                self.unet = FakeUnet()
                self.forge_objects = types.SimpleNamespace(
                    unet=self.unet,
                    vae=types.SimpleNamespace(
                        device=torch.device("cpu"),
                        vae_dtype=torch.float32,
                        first_stage_model=types.SimpleNamespace(
                            decode=lambda z: torch.zeros(1, 3, extend.pixel_frames(int(z.shape[2])), int(z.shape[3]) * 16, int(z.shape[4]) * 16)
                        ),
                    ),
                )
                self.video_shift = 12.0
                self.audio_shift = 12.0
                self.first_frame = None
                self.last_frame = None
                self.guide = None
                self.guide_latents = None
                self.capture_latents = False
                self.generation = types.SimpleNamespace(
                    seed=1,
                    shapes=types.SimpleNamespace(
                        video=(1, 24, 12, 16, 16),
                        video_size=24 * 12 * 16 * 16,
                        audio=(1, 32, 2, 65),
                        pack=lambda v, a: torch.zeros(1, 1, 1, 1),
                        unpack=lambda _x: (torch.zeros(1, 24, 12, 16, 16), torch.zeros(1, 32, 2, 65)),
                    ),
                    video_latent=torch.zeros(1, 24, 12, 16, 16),
                    audio_latent=torch.zeros(1, 32, 2, 65),
                    frames=torch.zeros(39, 3, 256, 256),
                    waveform=torch.zeros(2, round(39 / 24 * 32000)),
                    pinned_audio=None,
                    audio_scale=1.0,
                    veda=None,
                )

            def set_guide(self, g):
                self.guide = g

            def set_guide_latents(self, gl):
                self.guide_latents = gl

            def set_capture_latents(self, flag):
                self.capture_latents = flag

            def set_flow_shifts(self, v, a):
                self.video_shift, self.audio_shift = v, a

            def prepare(self, _f, _w, _h, seed):
                self.generation.seed = seed
                return (1, 1, 1, 1)

            def decode_first_stage(self, _x):
                self.generation.video_latent = torch.zeros(1, 24, 12, 16, 16)
                self.generation.audio_latent = torch.zeros(1, 32, 2, 65)

        class DummySampler:
            def sample_img2img(self, _p, x, *_a, **_k):
                return x

        class DummyRNG:
            def __init__(self, shape, *_a, **_k):
                self.shape = shape

            def next(self):
                return torch.zeros(self.shape)

        fake_shared = types.SimpleNamespace(state=types.SimpleNamespace(interrupted=False, skipped=False))
        fake_rng = types.SimpleNamespace(ImageRNG=DummyRNG)
        fake_sd_samplers = types.SimpleNamespace(create_sampler=lambda _n, _e: DummySampler())
        fake_modules = types.SimpleNamespace(shared=fake_shared, rng=fake_rng, sd_samplers=fake_sd_samplers)
        fake_patches = types.SimpleNamespace(begin_sampling=lambda: None, end_sampling=lambda: None)

        wins = [
            video_hires.LatentUpscaleWindow(0, 12, 39, overlap_frames=0, prompt="win one", seed=1, source_window_index=0),
            video_hires.LatentUpscaleWindow(5, 17, 39, overlap_frames=22, prompt="win two", seed=2, source_window_index=1),
        ]
        prompts = ["<lora:style:0.75> win one", "win two"]
        src_state = extend.ContinuationState(
            path=Path("full.h3full.safetensors"),
            video_latent=torch.zeros(1, 24, 17, 8, 8),
            audio_latent=None,
            frames=extend.pixel_frames(17),
            width=128,
            height=128,
            seed=1,
            is_full=True,
        )
        cont_source = extend.ContinuationState(
            path=Path("prev.h3cont.safetensors"),
            video_latent=torch.zeros(1, 24, 12, 16, 16),
            audio_latent=None,
            frames=39,
            width=256,
            height=256,
            seed=0,
            total_frames=50,
            window_index=1,
        )
        cont_settings = extend.ContinuationSettings(save_latent=True, overlap_frames=22, stitch_previous=True)
        req = types.SimpleNamespace(width=256, height=256, frames=39, include_audio=False)
        settings = video_hires.VideoHiresSettings(
            scale=video_hires.SCALE_FROM_LATENT, source_latent="full.h3full.safetensors", steps=2, strength=0.55
        )
        p = types.SimpleNamespace(cfg_scale=1.0, prompt=prompts[0], negative_prompt="", h3_state=H3RunState(captured_sample_call={
                "kind": "sample",
                "args": (None, torch.zeros(1, 1, 1, 1), "cond", "uc"),
                "kwargs": {},
            }, continuation=ContinuationRunState(settings=cont_settings, source=cont_source)))
        with patch.dict(
            sys.modules,
            {
                "modules": fake_modules,
                "modules.shared": fake_shared,
                "modules.rng": fake_rng,
                "modules.sd_samplers": fake_sd_samplers,
                "forge_h3.native.patches": fake_patches,
            },
        ), patch.object(
            video_hires.detail,
            "upscale_latent",
            side_effect=lambda lat, h, w, _p: torch.full((lat.shape[0], lat.shape[1], lat.shape[2], h, w), 1.0),
        ), patch(
            "forge_h3.continuation_runner.encode_window_conditioning",
            return_value="cond2",
        ), tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / f"out{extend.SUFFIX}"
            full_ckpt = Path(tmp) / f"out{extend.FULL_SUFFIX}"
            video_hires.run_from_latent_windows(
                p,
                req,
                settings,
                ChunkEngine(),
                source_state=src_state,
                windows=wins,
                prompts=prompts,
                first_frames=np.zeros((39, 256, 256, 3), dtype=np.uint8),
                first_audio=None,
                first_video_latent=torch.zeros(1, 24, 12, 16, 16),
                first_audio_latent=None,
                upscaler_path="u.safetensors",
                regen_lora=None,
                crossfade_frames=6,
                checkpoint_path=ckpt,
                full_checkpoint_path=full_ckpt,
                save_latent=True,
                save_full_latent=True,
                prev_video_path="prev.mp4",
                prev_total_frames=50,
                setup_attention_fn=lambda _p: None,
                reserve_video_fn=lambda _p: None,
            )
            saved = extend.load_checkpoint(ckpt)
            # B2: trailing .h3cont preserves Window 0's <lora:...> tag even though Window 1 stripped tags.
            self.assertIn("<lora:style:0.75>", saved.window_specs[0]["prompt"])
            self.assertIn("win two", saved.window_specs[0]["prompt"])
            # B6: acc_frames = 39 + (39 - 22) = 56; total = 50 + (56 - 22 cont_overlap) = 84.
            self.assertEqual(saved.total_frames, 84)

    def test_format_planned_windows_summary(self):
        import tempfile
        from pathlib import Path

        from forge_h3 import extend, video_hires

        # Single window -> empty (no extra clutter)
        single = [video_hires.LatentUpscaleWindow(0, 12, 39, source_window_index=0)]
        self.assertEqual(video_hires.format_planned_windows_summary(single), "")

        # Two unsplit windows
        two_unsplit = [
            video_hires.LatentUpscaleWindow(0, 12, 39, source_window_index=0),
            video_hires.LatentUpscaleWindow(5, 22, 56, overlap_frames=22, source_window_index=1),
        ]
        self.assertEqual(
            video_hires.format_planned_windows_summary(two_unsplit),
            "Windows: W1 0.0–1.6s, W2 0.7–3.0s",
        )

        # Two draft windows auto-split at 1920x1152 -> Split (2→4)
        specs = [
            extend.window_spec_entry(0, 37, overlap_frames=0, prompt="a", seed=1),
            extend.window_spec_entry(30, 67, overlap_frames=22, prompt="b", seed=2),
        ]
        state = extend.ContinuationState(
            path=Path("draft.h3full.safetensors"),
            video_latent=torch.zeros(1, 24, 67, 8, 8),
            audio_latent=None,
            frames=extend.pixel_frames(67),
            width=960,
            height=576,
            seed=1,
            is_full=True,
            window_specs=tuple(specs),
        )
        planned = video_hires.plan_latent_upscale_windows(state, 1920, 1152, overlap_frames=22)
        split_text = video_hires.format_planned_windows_summary(planned)
        self.assertTrue(split_text.startswith(f"Split (2→{len(planned)}): W1a 0.0–"))
        self.assertIn("W1b ", split_text)
        self.assertIn("W2a ", split_text)
        self.assertIn("W2b ", split_text)

        # Also verify format_status_line includes the breakdown for multi-window checkpoints
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "draft.h3full.safetensors"
            extend.save_checkpoint(
                src, torch.zeros(1, 24, 22, 8, 8), None,
                frames=73, width=128, height=128, is_full=True,
                window_specs=[
                    extend.window_spec_entry(0, 12, overlap_frames=0, prompt="a", seed=1),
                    extend.window_spec_entry(5, 22, overlap_frames=22, prompt="b", seed=2),
                ],
            )
            s_ok = video_hires.VideoHiresSettings(scale=video_hires.SCALE_FROM_LATENT, source_latent=str(src))
            summary, _ = video_hires.format_status_line(s_ok, 39, 256, 256)
            self.assertIn("Windows: W1 0.0–1.6s, W2 0.7–3.0s", summary)

        # Long list compacts with ellipsis and keeps last entry
        many = [
            video_hires.LatentUpscaleWindow(i * 5, i * 5 + 12, 39, source_window_index=i)
            for i in range(10)
        ]
        compact = video_hires.format_planned_windows_summary(many, max_shown=6)
        self.assertIn("…", compact)
        self.assertIn("W10 ", compact)
        self.assertNotIn("W6 ", compact)

    def test_scaled_latent_size_and_from_latent_target_size(self):
        import tempfile
        from pathlib import Path

        self.assertEqual(video_hires.scaled_latent_size(960, 576, 2.0), (1920, 1152))
        self.assertEqual(video_hires.scaled_latent_size(960, 576, 1.5), (1440, 864))
        self.assertEqual(video_hires.scaled_latent_size(960, 576, 1.0), (960, 576))
        # Snaps to 32px grid and respects aspect-ratio-preserving max bounds.
        self.assertEqual(video_hires.scaled_latent_size(800, 480, 1.33), (1056, 640))
        capped = video_hires.scaled_latent_size(960, 576, 4.0, max_width=2048, max_height=2048)
        self.assertLessEqual(capped[0], 2048)
        self.assertLessEqual(capped[1], 2048)
        self.assertEqual(capped, (2048, 1216))
        capped_h = video_hires.scaled_latent_size(576, 960, 4.0, max_width=2048, max_height=2048)
        self.assertEqual(capped_h, (1216, 2048))
        # Small limit below MIN_DRAFT_SIDE floors safely to a 32px multiple <= limit.
        self.assertEqual(video_hires.scaled_latent_size(128, 128, 2.0, max_width=200, max_height=200), (192, 192))
        # Invalid inputs return None.
        self.assertIsNone(video_hires.scaled_latent_size(0, 576, 2.0))
        self.assertIsNone(video_hires.scaled_latent_size(960, -1, 2.0))
        self.assertIsNone(video_hires.scaled_latent_size(960, 576, 0.0))
        self.assertIsNone(video_hires.scaled_latent_size(960, 576, float("nan")))

        self.assertIsNone(video_hires.from_latent_target_size(None, 2.0))
        self.assertIsNone(video_hires.from_latent_target_size("missing_file.h3cont.safetensors", 2.0))
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "draft.h3cont.safetensors"
            extend.save_single_window_checkpoint(
                ckpt, torch.zeros(1, 24, 12, 36, 60), None,
                width=960, height=576, prompt="test", seed=1,
            )
            self.assertEqual(video_hires.from_latent_target_size(str(ckpt), 2.0), (1920, 1152))
            self.assertEqual(
                video_hires.from_latent_target_size(str(ckpt), 3.0, max_width=2048, max_height=2048),
                (2048, 1216),
            )

    def test_refine_token_budget_adapts_to_vram(self):
        from pathlib import Path

        gib = 1024 ** 3
        self.assertEqual(video_hires.refine_token_budget(None), 56_000)
        self.assertEqual(video_hires.refine_token_budget(8 * gib), 24_000)
        self.assertEqual(video_hires.refine_token_budget(12 * gib), 32_000)
        self.assertEqual(video_hires.refine_token_budget(16 * gib), 40_000)
        self.assertEqual(video_hires.refine_token_budget(24 * gib), 56_000)
        self.assertEqual(video_hires.refine_token_budget(32 * gib), 88_000)
        self.assertEqual(video_hires.refine_token_budget(48 * gib), 152_000)
        self.assertEqual(video_hires.refine_token_budget(96 * gib), 256_000)

        state = extend.ContinuationState(
            path=Path("draft.h3full.safetensors"),
            video_latent=torch.zeros(1, 24, 37, 36, 60),
            audio_latent=None,
            frames=124,
            width=960,
            height=576,
            seed=1,
            is_full=True,
        )
        with patch("forge_h3.video_hires_plan.detect_total_vram_bytes", return_value=24 * gib):
            planned_24 = video_hires.plan_latent_upscale_windows(state, 1920, 1152, overlap_frames=22)
        with patch("forge_h3.video_hires_plan.detect_total_vram_bytes", return_value=32 * gib):
            planned_32 = video_hires.plan_latent_upscale_windows(state, 1920, 1152, overlap_frames=22)
        self.assertEqual(len(planned_24), 2)
        self.assertEqual(len(planned_32), 1)
        self.assertEqual(planned_32[0].frames, 124)

    def test_plan_sanitizes_legacy_trimmed_specs_and_clamps_overlap(self):
        from pathlib import Path

        from forge_h3.native.streams import StreamShapes

        def _assert_windows_packable(state, planned):
            self.assertEqual(planned[0].start_lat, 0)
            self.assertEqual(planned[-1].end_lat, state.video_latent.shape[2])
            for idx in range(1, len(planned)):
                prev, cur = planned[idx - 1], planned[idx]
                ov_lat = extend.overlap_latent_t(cur.overlap_frames)
                self.assertEqual(ov_lat, prev.end_lat - cur.start_lat)
                self.assertLess(ov_lat, cur.end_lat - cur.start_lat)
                self.assertLess(ov_lat, prev.end_lat - prev.start_lat)
                prev_v = state.video_latent[:, :, prev.start_lat:prev.end_lat]
                prev_a = video_hires.slice_source_audio_latent(state.audio_latent, prev.start_lat, prev.frames)
                guide = extend.slice_tail(prev_v, prev_a, cur.overlap_frames)
                shapes = StreamShapes(
                    video=(1, 24, cur.end_lat - cur.start_lat, state.height // 16, state.width // 16),
                    audio=(1, 32, 2, round(cur.frames / 24.0 * 40)),
                )
                extend.pack_guide_latents(guide, shapes)

        # 1) Exact already-saved bridged/front-trimmed crash: [25, 32] (22f) with 39f overlap after [5, 37].
        crash_specs = (
            extend.window_spec_entry(0, 12, overlap_frames=0, prompt="left", seed=1),
            extend.window_spec_entry(5, 37, overlap_frames=22, prompt="bridge", seed=2),
            extend.window_spec_entry(25, 32, overlap_frames=39, prompt="bad stub", seed=3),
            extend.window_spec_entry(25, 52, overlap_frames=39, prompt="right", seed=4),
        )
        crash_state = extend.ContinuationState(
            path=Path("legacy_bridge.h3full.safetensors"),
            video_latent=torch.zeros(1, 24, 52, 4, 4),
            audio_latent=torch.zeros(1, 32, 2, round(extend.pixel_frames(52) / 24.0 * 40)),
            frames=extend.pixel_frames(52), width=64, height=64, seed=1,
            is_full=True, window_specs=crash_specs,
        )
        planned_crash = video_hires.plan_latent_upscale_windows(
            crash_state, 1024, 576, overlap_frames=39, token_budget=256_000
        )
        self.assertEqual([w.prompt for w in planned_crash], ["left", "bridge", "right"])
        _assert_windows_packable(crash_state, planned_crash)

        # 2) Already-saved front-trimmed [[0, 7], [0, 27]] drops subsumed [0, 7].
        ft_state = extend.ContinuationState(
            path=Path("legacy_ft.h3full.safetensors"),
            video_latent=torch.zeros(1, 24, 27, 4, 4),
            audio_latent=torch.zeros(1, 32, 2, round(extend.pixel_frames(27) / 24.0 * 40)),
            frames=extend.pixel_frames(27), width=64, height=64, seed=1,
            is_full=True,
            window_specs=(
                extend.window_spec_entry(0, 7, overlap_frames=0, prompt="stub", seed=1),
                extend.window_spec_entry(0, 27, overlap_frames=0, prompt="real", seed=2),
            ),
        )
        planned_ft = video_hires.plan_latent_upscale_windows(ft_state, 1024, 576, overlap_frames=22, token_budget=256_000)
        self.assertEqual(len(planned_ft), 1)
        self.assertEqual(planned_ft[0].prompt, "real")

        # 3) Already-saved head-trimmed [[0, 27], [20, 27]] drops zero-progress [20, 27].
        ht_state = extend.ContinuationState(
            path=Path("legacy_ht.h3full.safetensors"),
            video_latent=torch.zeros(1, 24, 27, 4, 4),
            audio_latent=torch.zeros(1, 32, 2, round(extend.pixel_frames(27) / 24.0 * 40)),
            frames=extend.pixel_frames(27), width=64, height=64, seed=1,
            is_full=True,
            window_specs=(
                extend.window_spec_entry(0, 27, overlap_frames=0, prompt="kept", seed=1),
                extend.window_spec_entry(20, 27, overlap_frames=22, prompt="zero", seed=2),
            ),
        )
        planned_ht = video_hires.plan_latent_upscale_windows(ht_state, 1024, 576, overlap_frames=22, token_budget=256_000)
        self.assertEqual(len(planned_ht), 1)
        self.assertEqual(planned_ht[0].prompt, "kept")

        # 4) High-resolution max_lat == 12 (39f) clamps inter-window 39f overlap down to 22f with zero gaps.
        hi_state = extend.ContinuationState(
            path=Path("hi.h3full.safetensors"),
            video_latent=torch.zeros(1, 24, 52, 4, 4),
            audio_latent=torch.zeros(1, 32, 2, round(extend.pixel_frames(52) / 24.0 * 40)),
            frames=extend.pixel_frames(52), width=64, height=64, seed=1,
            is_full=True,
            window_specs=(
                extend.window_spec_entry(0, 32, overlap_frames=0, prompt="a", seed=1),
                extend.window_spec_entry(20, 52, overlap_frames=39, prompt="b", seed=2),
            ),
        )
        self.assertEqual(video_hires.max_refine_latent_frames(2048, 2048, token_budget=50_000), 12)
        planned_hi = video_hires.plan_latent_upscale_windows(hi_state, 2048, 2048, overlap_frames=39, token_budget=50_000)
        self.assertGreater(len(planned_hi), 2)
        _assert_windows_packable(hi_state, planned_hi)

        # 5) Unrecoverable gap falls back cleanly to single [0, total_lat) span.
        gap_state = extend.ContinuationState(
            path=Path("gap.h3full.safetensors"),
            video_latent=torch.zeros(1, 24, 52, 4, 4),
            audio_latent=None,
            frames=extend.pixel_frames(52), width=64, height=64, seed=7,
            is_full=True,
            window_specs=(
                extend.window_spec_entry(0, 12, overlap_frames=0, prompt="a", seed=1),
                extend.window_spec_entry(25, 52, overlap_frames=0, prompt="b", seed=2),
            ),
        )
        planned_gap = video_hires.plan_latent_upscale_windows(gap_state, 1024, 576, token_budget=256_000)
        self.assertEqual(len(planned_gap), 1)
        self.assertEqual((planned_gap[0].start_lat, planned_gap[0].end_lat), (0, 52))

    def test_resident_token_budget_and_overlap_aware_subchunking(self):
        from pathlib import Path

        gib = 1024 ** 3
        kmodel_bytes = 15326 * 1024 * 1024  # ~15.0 GiB W6A8
        b_veda = video_hires.resident_video_token_budget(24 * gib, attention_mode="Veda", model_bytes=kmodel_bytes)
        b_dense = video_hires.resident_video_token_budget(24 * gib, attention_mode="Default", model_bytes=kmodel_bytes)
        self.assertGreater(b_veda, b_dense)

        # On 12 GiB running a 15 GiB model (must offload regardless), falls back gracefully to refine_token_budget.
        self.assertEqual(
            video_hires.resident_video_token_budget(12 * gib, attention_mode="Veda", model_bytes=kmodel_bytes),
            video_hires.refine_token_budget(12 * gib),
        )

        # Helper to assert H3 phase & strict overlap invariants.
        def _assert_aligned(wins, total_lat):
            self.assertEqual(wins[0].start_lat, 0)
            self.assertEqual(wins[-1].end_lat, total_lat)
            for idx, w in enumerate(wins):
                length = w.end_lat - w.start_lat
                self.assertEqual(w.start_lat % 5, 0)
                self.assertEqual((length - 2) % 5, 0)
                if idx > 0:
                    ov = wins[idx - 1].end_lat - w.start_lat
                    self.assertGreaterEqual(ov, 2)
                    self.assertLess(ov, length)
                    self.assertEqual((ov - 2) % 5, 0)

        long_state = extend.ContinuationState(
            path=Path("long.h3full.safetensors"),
            video_latent=torch.zeros(1, 24, 62, 36, 64),
            audio_latent=None,
            frames=extend.pixel_frames(62),
            width=1024,
            height=576,
            seed=1,
            is_full=True,
        )
        with patch("forge_h3.video_hires_plan.detect_total_vram_bytes", return_value=24 * gib):
            # In-place overlap pinning adds zero cond tokens, so sub-windows stay full resident length.
            # 2048x1152 Veda + 22f overlap: Win 1 = 22 lat (73f), overlap sub-windows = 22 lat (73f).
            p_2k_veda = video_hires.plan_latent_upscale_windows(
                long_state, 2048, 1152, overlap_frames=22, attention_mode="Veda", model_bytes=kmodel_bytes
            )
            _assert_aligned(p_2k_veda, 62)
            self.assertEqual(p_2k_veda[0].frames, 73)
            self.assertEqual(p_2k_veda[1].frames, 73)

            # 1920x1088 Dense + 22f overlap: Win 1 = 17 lat (56f), overlap sub-windows = 17 lat (56f).
            p_1088_dense = video_hires.plan_latent_upscale_windows(
                long_state, 1920, 1088, overlap_frames=22, attention_mode="Default", model_bytes=kmodel_bytes
            )
            _assert_aligned(p_1088_dense, 62)
            self.assertEqual(p_1088_dense[0].frames, 56)
            self.assertEqual(p_1088_dense[1].frames, 56)

            # 1536x864 Dense + 22f overlap: Win 1 = 27 lat (90f), overlap sub-windows = 27 lat (90f).
            p_864_dense = video_hires.plan_latent_upscale_windows(
                long_state, 1536, 864, overlap_frames=22, attention_mode="Default", model_bytes=kmodel_bytes
            )
            _assert_aligned(p_864_dense, 62)
            self.assertEqual(p_864_dense[0].frames, 90)
            self.assertEqual(p_864_dense[1].frames, 90)

            # Async prefetch on 24 GiB + 19.7 GiB INT8 unlocks larger budgets and fewer windows.
            int8_bytes = int(19.7 * gib)
            b_veda_no_pf = video_hires.resident_video_token_budget(
                24 * gib, attention_mode="Veda", model_bytes=int8_bytes, async_prefetch=False
            )
            b_veda_pf = video_hires.resident_video_token_budget(
                24 * gib, attention_mode="Veda", model_bytes=int8_bytes, async_prefetch=True
            )
            b_dense_pf = video_hires.resident_video_token_budget(
                24 * gib, attention_mode="Default", model_bytes=int8_bytes, async_prefetch=True
            )
            self.assertEqual(b_veda_no_pf, 56_000)
            self.assertEqual(b_veda_pf, 110_000)
            self.assertEqual(b_dense_pf, 80_000)
            self.assertEqual(video_hires.max_refine_latent_frames(1664, 1024, b_veda_no_pf), 32)
            self.assertEqual(video_hires.max_refine_latent_frames(1664, 1024, b_veda_pf), 62)

            p_no_pf = video_hires.plan_latent_upscale_windows(
                long_state, 1664, 1024, overlap_frames=22, attention_mode="Veda",
                model_bytes=int8_bytes, async_prefetch=False,
            )
            p_pf = video_hires.plan_latent_upscale_windows(
                long_state, 1664, 1024, overlap_frames=22, attention_mode="Veda",
                model_bytes=int8_bytes, async_prefetch=True,
            )
            _assert_aligned(p_no_pf, 62)
            _assert_aligned(p_pf, 62)
            self.assertLess(len(p_pf), len(p_no_pf))
            self.assertEqual(len(p_pf), 1)

    def test_run_from_latent_windows_batch_encodes_unique_prompts_and_caches_repeats(self):
        import tempfile
        from pathlib import Path

        import numpy as np

        wins = [
            video_hires.LatentUpscaleWindow(0, 12, 39, 0, "A", 1),
            video_hires.LatentUpscaleWindow(5, 17, 39, 22, "B", 2),
            video_hires.LatentUpscaleWindow(10, 22, 39, 22, "C", 3),
            video_hires.LatentUpscaleWindow(15, 27, 39, 22, "B", 4),
        ]
        prompts = ["A", "B", "C", "B"]

        class _Engine:
            def __init__(self):
                self.first_frame = None
                self.last_frame = None
                self.guide = None
                self.guide_latents = None
                self.capture_latents = False
                self.video_shift = 12.0
                self.audio_shift = 3.0
                self.forge_objects = types.SimpleNamespace(
                    unet=object(),
                    vae=types.SimpleNamespace(
                        device=torch.device("cpu"),
                        vae_dtype=torch.float32,
                        first_stage_model=types.SimpleNamespace(
                            decode=lambda z: torch.zeros(1, 3, extend.pixel_frames(int(z.shape[2])), int(z.shape[3]) * 16, int(z.shape[4]) * 16)
                        ),
                    ),
                )
                self.generation = types.SimpleNamespace(
                    seed=1,
                    shapes=types.SimpleNamespace(
                        video=(1, 24, 12, 16, 16),
                        video_size=24 * 12 * 16 * 16,
                        audio=(1, 32, 2, 65),
                        pack=lambda _v, _a: torch.zeros(1, 1, 1, 1),
                        unpack=lambda _x: (torch.zeros(1, 24, 12, 16, 16), torch.zeros(1, 32, 2, 65)),
                    ),
                    video_latent=torch.zeros(1, 24, 12, 16, 16),
                    audio_latent=torch.zeros(1, 32, 2, 65),
                    frames=torch.zeros(39, 3, 256, 256),
                    waveform=torch.zeros(2, round(39 / 24 * 32000)),
                    pinned_audio=None,
                    audio_scale=1.0,
                    veda=None,
                )

            def set_guide(self, g):
                self.guide = g

            def set_guide_latents(self, gl):
                self.guide_latents = gl

            def set_capture_latents(self, flag):
                self.capture_latents = flag

            def set_flow_shifts(self, v, a):
                self.video_shift, self.audio_shift = v, a

            def prepare(self, _f, _w, _h, seed):
                self.generation.seed = seed
                return (1, 1, 1, 1)

            def decode_first_stage(self, _x):
                self.generation.video_latent = torch.zeros(1, 24, 12, 16, 16)
                self.generation.audio_latent = torch.zeros(1, 32, 2, 65)
                self.generation.frames = torch.zeros(39, 3, 256, 256)
                self.generation.waveform = torch.zeros(2, round(39 / 24 * 32000))

        events: list[str] = []

        class _Sampler:
            def sample_img2img(self, _p, x, _n, cur_c, *_a, **_k):
                events.append(f"sample:{cur_c}")
                return x

        class _RNG:
            def __init__(self, shape, *_a, **_k):
                self.shape = shape

            def next(self):
                return torch.zeros(self.shape)

        fake_shared = types.SimpleNamespace(state=types.SimpleNamespace(interrupted=False, skipped=False))
        fake_rng = types.SimpleNamespace(ImageRNG=_RNG)
        fake_sd_samplers = types.SimpleNamespace(create_sampler=lambda _n, _e: _Sampler())
        fake_modules = types.SimpleNamespace(shared=fake_shared, rng=fake_rng, sd_samplers=fake_sd_samplers)
        fake_patches = types.SimpleNamespace(begin_sampling=lambda: None, end_sampling=lambda: None)

        src_state = extend.ContinuationState(
            path=Path("full.h3full.safetensors"),
            video_latent=torch.zeros(1, 24, 27, 8, 8),
            audio_latent=torch.zeros(1, 32, 2, 140),
            frames=extend.pixel_frames(27),
            width=128,
            height=128,
            seed=1,
            is_full=True,
        )
        req = types.SimpleNamespace(width=256, height=256, frames=39, include_audio=True)
        settings = video_hires.VideoHiresSettings(
            scale=video_hires.SCALE_FROM_LATENT, source_latent="full.h3full.safetensors", steps=2, strength=0.55
        )
        p = types.SimpleNamespace(cfg_scale=1.0, prompt=prompts[0], negative_prompt="", h3_state=H3RunState(captured_sample_call={
                "kind": "sample",
                "args": (None, torch.zeros(1, 1, 1, 1), "cond_A", "uc"),
                "kwargs": {},
            }))

        def fake_encode(_p, _e, prompt, **_k):
            events.append(f"encode:{prompt}")
            return f"cond_{prompt}"

        with (
            patch.dict(
                sys.modules,
                {
                    "modules": fake_modules,
                    "modules.shared": fake_shared,
                    "modules.rng": fake_rng,
                    "modules.sd_samplers": fake_sd_samplers,
                    "forge_h3.native.patches": fake_patches,
                },
            ),
            patch.object(
                video_hires.detail,
                "upscale_latent",
                side_effect=lambda lat, h, w, _p: torch.full((lat.shape[0], lat.shape[1], lat.shape[2], h, w), 1.0),
            ),
            patch("forge_h3.continuation_runner.encode_window_conditioning", side_effect=fake_encode),
            tempfile.TemporaryDirectory() as tmp,
        ):
            res = video_hires.run_from_latent_windows(
                p,
                req,
                settings,
                _Engine(),
                source_state=src_state,
                windows=wins,
                prompts=prompts,
                first_frames=np.zeros((39, 256, 256, 3), dtype=np.uint8),
                first_audio=np.zeros((2, round(39 / 24 * 32000)), dtype=np.float32),
                first_video_latent=torch.zeros(1, 24, 12, 16, 16),
                first_audio_latent=torch.zeros(1, 32, 2, 65),
                upscaler_path="u.safetensors",
                regen_lora=None,
                crossfade_frames=6,
                checkpoint_path=Path(tmp) / f"out{extend.SUFFIX}",
                full_checkpoint_path=Path(tmp) / f"out{extend.FULL_SUFFIX}",
                save_latent=False,
                save_full_latent=False,
                setup_attention_fn=lambda _p: None,
                reserve_video_fn=lambda _p: None,
            )

        self.assertEqual(res[7], 4)
        # B and C encoded ONCE in a single batch before Window 2's sample; Window 4 reuses cached cond_B.
        self.assertEqual(events, ["encode:B", "encode:C", "sample:cond_B", "sample:cond_C", "sample:cond_B"])

    def test_merges_adjacent_same_prompt_windows_up_to_budget(self):
        from pathlib import Path

        # Three 90f (27-latent) overlapping windows with the exact same stripped prompt.
        specs_same = (
            extend.window_spec_entry(0, 27, overlap_frames=0, prompt="<lora:acc:1.0> a snake slithering", seed=1),
            extend.window_spec_entry(20, 47, overlap_frames=22, prompt="a snake slithering", seed=2),
            extend.window_spec_entry(40, 67, overlap_frames=22, prompt="a snake slithering", seed=3),
        )
        state_same = extend.ContinuationState(
            path=Path("same.h3full.safetensors"),
            video_latent=torch.zeros(1, 24, 67, 36, 64),
            audio_latent=None,
            frames=extend.pixel_frames(67),
            width=1024,
            height=576,
            seed=3,
            is_full=True,
            window_specs=specs_same,
        )
        # With large 1K budget, all 3 merge into 1 continuous seamless window preserving Window 0's LoRA tag.
        merged_one = video_hires.plan_latent_upscale_windows(
            state_same, 1024, 576, overlap_frames=22, token_budget=256_000
        )
        self.assertEqual(len(merged_one), 1)
        self.assertEqual((merged_one[0].start_lat, merged_one[0].end_lat), (0, 67))
        self.assertIn("<lora:acc:1.0>", merged_one[0].prompt)

        # With a 52-latent ceiling (52 * 18 * 32 = 29,952 tokens), first two (47 lat) merge, third stays separate -> 2 windows.
        merged_two = video_hires.plan_latent_upscale_windows(
            state_same, 1024, 576, overlap_frames=22, token_budget=52 * 18 * 32
        )
        self.assertEqual(len(merged_two), 2)
        self.assertEqual((merged_two[0].start_lat, merged_two[0].end_lat), (0, 47))
        self.assertEqual((merged_two[1].start_lat, merged_two[1].end_lat), (40, 67))

        # Distinct prompts must NEVER merge even when they fit together in the budget.
        specs_diff = (
            extend.window_spec_entry(0, 27, overlap_frames=0, prompt="scene A", seed=1),
            extend.window_spec_entry(20, 47, overlap_frames=22, prompt="scene B", seed=2),
            extend.window_spec_entry(40, 67, overlap_frames=22, prompt="scene B", seed=3),
        )
        state_diff = extend.ContinuationState(
            path=Path("diff.h3full.safetensors"),
            video_latent=torch.zeros(1, 24, 67, 36, 64),
            audio_latent=None,
            frames=extend.pixel_frames(67),
            width=1024,
            height=576,
            seed=3,
            is_full=True,
            window_specs=specs_diff,
        )
        merged_diff = video_hires.plan_latent_upscale_windows(
            state_diff, 1024, 576, overlap_frames=22, token_budget=256_000
        )
        self.assertEqual(len(merged_diff), 2)
        self.assertEqual((merged_diff[0].start_lat, merged_diff[0].end_lat, merged_diff[0].prompt), (0, 27, "scene A"))
        self.assertEqual((merged_diff[1].start_lat, merged_diff[1].end_lat, merged_diff[1].prompt), (20, 67, "scene B"))


if __name__ == "__main__":
    unittest.main()
