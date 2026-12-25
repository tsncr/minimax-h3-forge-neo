"""Unit and integration tests for 2-stage video latent upscale + refine (forge_h3/video_hires.py)."""

import sys
import types
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from forge_h3 import video_hires
from forge_h3.contracts import GenerationRequest, H3Error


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
        guide = {
            "video_latent": torch.randn(1, 24, 7, 40, 68),
            "audio_latent": torch.randn(1, 32, 2, 40),
            "frame_index": 0,
        }
        down = video_hires.downsample_guide_latents(guide, 20, 34)
        self.assertEqual(tuple(down["video_latent"].shape), (1, 24, 7, 20, 34))
        self.assertTrue(torch.equal(down["audio_latent"], guide["audio_latent"]))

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
        p = types.SimpleNamespace(
            width=512, height=512, steps=8, subseeds=None, subseed_strength=0.0,
            seed_resize_from_h=-1, seed_resize_from_w=-1,
            h3_continuation_sample_call={"kind": "sample", "args": (None, None, "c", "uc"), "kwargs": {}},
        )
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
        self.assertEqual(fake_sampler.seen_denoise, 1.0)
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


if __name__ == "__main__":
    unittest.main()
