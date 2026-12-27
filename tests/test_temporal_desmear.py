"""CPU unit tests for MiniMax H3 Temporal Latent Upscaler (V3 De-Smear / De-Rope)."""

from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "needs torch")
class TemporalUpscalerModelTests(unittest.TestCase):
    def _load(self):
        fake_ck = types.ModuleType("comfy_kitchen")
        with patch.dict(sys.modules, {"comfy_kitchen": fake_ck}):
            from forge_h3.native import latent_upscaler, temporal_upscaler

            return latent_upscaler, temporal_upscaler

    def test_exact_tensor_counts_match_upstream_variants(self):
        _, tu = self._load()
        with torch.device("meta"):
            stock = tu.TemporalLatentUpscaler(has_temporal=True)
            v1 = tu.TemporalLatentUpscaler(has_temporal=True, has_phase=True)
            v2 = tu.TemporalLatentUpscaler(has_temporal=True, has_phase=True, has_deghost=True, deghost_wide_mode="none")
            v3a = tu.TemporalLatentUpscaler(
                has_temporal=True,
                has_phase=True,
                has_deghost=True,
                deghost_fp32_norm=True,
                deghost_wide_mode="win_attn",
                has_motion_warp=True,
                has_c16_head=True,
                native_4x=True,
                max_t_embed=3.0,
            )
            v3b = tu.TemporalLatentUpscaler(
                has_temporal=True,
                has_phase=True,
                has_deghost=True,
                deghost_fp32_norm=True,
                deghost_wide_mode="win_attn",
                has_motion_warp=True,
                has_c16_head=True,
                has_rf_head=True,
                rf_lora_rank=32,
                native_4x=True,
                max_t_embed=3.0,
            )
        self.assertEqual(len(stock.state_dict()), 326)
        self.assertEqual(len(v1.state_dict()), 334)
        self.assertEqual(len(v2.state_dict()), 348)
        self.assertEqual(len(v3a.state_dict()), 385)
        self.assertEqual(len(v3b.state_dict()), 491)
        self.assertEqual(tuple(v3a.in_phase_mlp[0].weight.shape), (64, 8))
        self.assertEqual(tuple(v3a.out_phase_mlp[0].weight.shape), (128, 21))

    def test_header_detection_mutually_exclusive_with_spatial_upscaler(self):
        lu, tu = self._load()
        spatial_header = {
            "conv_in.weight": {"shape": [512, 24, 3, 3, 3]},
            "embed.0.weight": {"shape": [64, 1]},
            "out_blocks.16.dwconv.weight": {"shape": [512, 1, 5, 1, 1]},
        }
        v3a_header = {
            **spatial_header,
            "t_embed.0.weight": {"shape": [64, 1]},
            "in_phase_mlp.0.weight": {"shape": [64, 8]},
            "deghost_bridge.out_proj.weight": {"shape": [512, 128, 1, 1, 1]},
            "motion_warp.flow_head.weight": {"shape": [5, 64, 1, 3, 3]},
            "c16_head.out_proj.weight": {"shape": [8, 128, 1, 1, 1]},
        }
        v2_header = {
            **spatial_header,
            "t_embed.0.weight": {"shape": [64, 1]},
            "in_phase_mlp.0.weight": {"shape": [64, 8]},
            "deghost_bridge.out_proj.weight": {"shape": [512, 128, 1, 1, 1]},
        }
        v3b_header = {**v3a_header, "rf_conv_in.weight": {"shape": [512, 48, 3, 3, 3]}}

        self.assertTrue(lu.is_upscaler(spatial_header))
        self.assertFalse(tu.is_temporal_upscaler(spatial_header))

        self.assertFalse(lu.is_upscaler(v3a_header))
        self.assertTrue(tu.is_temporal_upscaler(v3a_header))
        self.assertTrue(tu.is_temporal_upscaler(v2_header))
        self.assertTrue(tu.is_temporal_upscaler(v3b_header))

        self.assertGreater(tu.rank_checkpoint_header(v3a_header), tu.rank_checkpoint_header(v2_header))
        self.assertGreater(tu.rank_checkpoint_header(v2_header), tu.rank_checkpoint_header(v3b_header))

    def test_build_inside_inference_mode_and_expand_temporal_odd_grid(self):
        _, tu = self._load()
        from forge_h3 import temporal_desmear

        small = tu.TemporalLatentUpscaler(
            channels=32,
            in_blocks=2,
            out_blocks=2,
            has_temporal=True,
            has_phase=True,
            has_deghost=True,
            deghost_fp32_norm=True,
            deghost_wide_mode="win_attn",
            has_motion_warp=True,
            has_c16_head=True,
            native_4x=True,
            max_t_embed=3.0,
        )
        sd = small.state_dict()
        # Build inside inference_mode with inference tensors — must still produce non-inference params.
        with torch.inference_mode():
            inf_sd = {k: v.detach().clone() for k, v in sd.items()}
            rebuilt = tu.build(inf_sd, metadata={"native_4x": "1", "deghost_fp32_norm": "1"}, dtype=torch.float32)
        self.assertFalse(any(p.is_inference() for p in rebuilt.parameters()))
        self.assertTrue(rebuilt.native_4x)

        # Odd latent grid (17x29) verifies Windowed 3D Attention pad/unpad and odd-grid motion warp.
        video = torch.randn(1, 24, 7, 17, 29, dtype=torch.float32)
        src_times = temporal_desmear.token_centers(7)
        dst_times = [c / 2.0 for c in temporal_desmear.token_centers(12)]
        out_single = tu.expand_temporal(rebuilt, video, ratio=2.0, source_times=src_times, target_times=dst_times)
        out_chunked = tu.expand_temporal(
            rebuilt, video, ratio=2.0, source_times=src_times, target_times=dst_times, force_chunked=True
        )
        self.assertEqual(tuple(out_single.shape), (1, 24, 12, 17, 29))
        self.assertEqual(tuple(out_chunked.shape), (1, 24, 12, 17, 29))
        self.assertTrue(torch.isfinite(out_single).all())
        self.assertTrue(torch.isfinite(out_chunked).all())


@unittest.skipIf(torch is None, "needs torch")
class TemporalDesmearPipelineTests(unittest.TestCase):
    def test_timeline_hold_map_and_audio_stretch(self):
        from forge_h3 import temporal_desmear as td

        # 39 frames = 17*2 + 5 (12 latent tokens)
        holds = td.build_block_holds(39, [1, 2, 1])
        self.assertEqual(len(holds), 39)
        self.assertEqual((sum(holds) - 5) % 17, 0)
        snapped, dilated, t_base, t_dil, plan = td.temporal_insert_map(holds)
        self.assertEqual(t_base, 12)
        self.assertEqual(len(plan), t_dil)
        self.assertEqual(sum(snapped), dilated)

        starts = td.hold_map_frame_indices(holds)
        self.assertEqual(len(starts), 39)
        self.assertEqual(starts[0], 0)
        self.assertLess(starts[-1], dilated)

        audio = torch.linspace(0.0, 1.0, 65).view(1, 1, 1, 65).expand(1, 32, 2, 65).clone()
        stretched = td.stretch_audio_latent(audio, holds, round(dilated / 24.0 * 40))
        self.assertEqual(tuple(stretched.shape), (1, 32, 2, round(dilated / 24.0 * 40)))
        self.assertAlmostEqual(float(stretched[0, 0, 0, 0]), 0.0, places=2)
        self.assertAlmostEqual(float(stretched[0, 0, 0, -1]), 1.0, places=2)

    def test_motion_scoring_calm_burst_and_hard_cut(self):
        from forge_h3 import temporal_desmear as td

        # Calm clip -> all 1x
        calm = torch.zeros(1, 24, 17, 8, 8)
        dils, world_len, _scores = td.auto_adaptive_block_dilations(calm)
        self.assertEqual(world_len, 56)
        self.assertEqual(dils, [1, 1, 1, 1])

        # Fast localized foreground burst in block 0 -> dilated >= 2
        burst = torch.zeros(1, 24, 17, 16, 16)
        burst[:, :, 1:5, 4:7, 4:7] = torch.tensor([0.0, 2.0, 0.0, 2.0]).view(1, 1, 4, 1, 1)
        dils_b, _, _ = td.auto_adaptive_block_dilations(burst)
        self.assertGreaterEqual(dils_b[0], 2)

        # Whole-frame uniform jump -> hard-cut filter ignores it (stays 1x)
        hard_cut = torch.zeros(1, 24, 17, 16, 16)
        hard_cut[:, :, 2:] = 3.0
        dils_c, _, _ = td.auto_adaptive_block_dilations(hard_cut)
        self.assertEqual(dils_c, [1, 1, 1, 1])

    def test_mask_crop_and_merge_roundtrip(self):
        from forge_h3 import temporal_desmear as td

        # 90f (27 tokens, 6 blocks): dilate block 2 only (2x) so handle_blocks=1 crops both sides.
        base = torch.arange(27, dtype=torch.float32).view(1, 1, 27, 1, 1).expand(1, 24, 27, 4, 4).clone()
        holds = td.build_block_holds(90, [1, 1, 2, 1, 1, 1])
        t_dil = (sum(holds) - 5) // 17 * 5 + 2
        expanded = torch.full((1, 24, t_dil, 4, 4), 10.0)
        masked_v, mask = td.build_video_mask(base, expanded, holds)
        audio = torch.zeros(1, 32, 2, round(sum(holds) / 24.0 * 40))

        plan = td.crop_motion_window(masked_v, audio, mask, handle_blocks=1)
        self.assertTrue(plan["cropped"])
        # Simulate Pass-2 writing 99.0 only where mask > 0 inside the crop.
        rep = torch.where(plan["mask"] > 0, torch.full_like(plan["video"], 99.0), torch.full_like(plan["video"], -1.0))
        merged = td.merge_motion_window(masked_v, mask, rep, plan)
        # Frozen tokens stay untouched; active tokens get 99.0.
        self.assertTrue(torch.equal(merged[mask.expand_as(merged) == 0], masked_v[mask.expand_as(masked_v) == 0]))
        self.assertTrue((merged[mask.expand_as(merged) > 0] == 99.0).all())

    def test_sigmas_and_panel_desmear_abi(self):
        fake_ck = types.ModuleType("comfy_kitchen")
        with patch.dict(sys.modules, {"comfy_kitchen": fake_ck}):
            from forge_h3 import integration
            from forge_h3 import temporal_desmear as td

            self.assertEqual(td.build_desmear_sigmas(1, 12.0, pdd_heads=1), (0.75,))
            self.assertEqual(td.build_desmear_sigmas(2, 12.0, pdd_heads=1), (0.80, 0.42))
            self.assertEqual(len(td.build_desmear_sigmas(3, 12.0, pdd_heads=1)), 3)
            # 8-step PDD LoRA snaps to trained PDD blocks (2 steps -> 0.80, 0.6316)
            pdd_2 = td.build_desmear_sigmas(2, 12.0, pdd_heads=32)
            self.assertEqual(len(pdd_2), 2)
            self.assertAlmostEqual(pdd_2[0], 0.80, places=3)

            short_vals = [None] * 59
            self.assertFalse(integration.panel_accel(short_vals)["desmear"].active)
            full_vals = [None] * 61
            full_vals[59] = td.MODE_AUTO
            full_vals[60] = 3
            parsed = integration.panel_accel(full_vals)["desmear"]
            self.assertTrue(parsed.active)
            self.assertEqual(parsed.mode, td.MODE_AUTO)
            self.assertEqual(parsed.steps, 3)

    def test_desmear_latent_calm_skip_and_active_masked_repair(self):
        from forge_h3 import temporal_desmear as td

        # 1. Calm clip -> 0-step skip, returns untouched input and holds=None
        calm = torch.zeros(1, 24, 12, 8, 8)
        out_calm, holds_calm = td.desmear_latent(
            calm, None, p=types.SimpleNamespace(), engine=types.SimpleNamespace(),
            settings=td.DesmearSettings(mode=td.MODE_AUTO, steps=2),
            model_path="unused.safetensors",
            width=128, height=128, seed=1, cur_c=None, cur_uc=None, image_cond=None,
            setup_attention_fn=lambda _p: None, reserve_video_fn=lambda _p: None,
            init_dev=torch.device("cpu"), init_dtype=torch.float32,
        )
        self.assertIs(out_calm, calm)
        self.assertIsNone(holds_calm)

        # 2. Active clip -> masked Pass-2 keeps frozen tokens bit-exact and restores engine state
        burst = torch.zeros(1, 24, 12, 8, 8)
        burst[:, :, 1:4, 2:5, 2:5] = torch.tensor([0.0, 2.0, 0.0]).view(1, 1, 3, 1, 1)
        orig_first = object()
        orig_last = object()
        orig_guide = object()

        class FakeShapes:
            def __init__(self, t_lat):
                self.video = (1, 24, t_lat, 8, 8)
                self.video_size = 24 * t_lat * 64
                self.audio = (1, 32, 2, 10)

            def pack(self, v, a):
                return torch.cat([v.reshape(1, -1), a.reshape(1, -1)], dim=1).view(1, 1, 1, -1)

            def unpack(self, x):
                flat = x.reshape(1, -1)
                v = flat[:, :self.video_size].view(*self.video)
                a = flat[:, self.video_size:].view(*self.audio)
                return v, a

        class FakeEngine:
            def __init__(self):
                self.first_frame = orig_first
                self.last_frame = orig_last
                self.guide_latents = orig_guide
                self.video_shift = 12.0
                self.audio_shift = 12.0
                self.orig_shapes = FakeShapes(12)
                self.orig_generation = types.SimpleNamespace(
                    seed=1, shapes=self.orig_shapes, pinned_audio=None, pinned_video=None, video_denoise_mask=None,
                    audio_scale=1.0, veda=None,
                )
                self.generation = self.orig_generation
                self.last_repair_generation = None
                self.dm = types.SimpleNamespace(generation=self.orig_generation)
                self.forge_objects = types.SimpleNamespace(
                    unet=types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=self.dm))
                )

            def prepare(self, frames, _w, _h, seed):
                t_lat = (frames - 5) // 17 * 5 + 2
                gen = types.SimpleNamespace(
                    seed=seed, shapes=FakeShapes(t_lat), pinned_audio=None, pinned_video=None, video_denoise_mask=None,
                    audio_scale=1.0, veda=None,
                )
                self.generation = gen
                self.dm.generation = gen
                self.last_repair_generation = gen
                return (1, 1, 1, gen.shapes.video_size + 32 * 2 * 10)

        class DummySampler:
            def sample_img2img(self, _p, x, *_a, **_k):
                return torch.full_like(x, 7.0)

        class DummyRNG:
            def __init__(self, shape, *_a, **_k):
                self.shape = shape

            def next(self):
                return torch.full(self.shape, 9.0)

        fake_shared = types.SimpleNamespace(state=types.SimpleNamespace(interrupted=False, skipped=False))
        fake_rng = types.SimpleNamespace(ImageRNG=DummyRNG)
        fake_sd_samplers = types.SimpleNamespace(create_sampler=lambda _n, _e: DummySampler())
        fake_modules = types.SimpleNamespace(shared=fake_shared, rng=fake_rng, sd_samplers=fake_sd_samplers)
        fake_patches = types.SimpleNamespace(begin_sampling=lambda: None, end_sampling=lambda: None)

        eng = FakeEngine()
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
            td, "expand_blocks", side_effect=lambda v, d, w, _m: torch.zeros(1, 24, (sum(td.build_block_holds(w, d)) - 5) // 17 * 5 + 2, 8, 8)
        ):
            p = types.SimpleNamespace(cfg_scale=1.0)
            merged, holds = td.desmear_latent(
                burst, None, p=p, engine=eng,
                settings=td.DesmearSettings(mode=td.MODE_FULL_2X, steps=1),
                model_path="fake.safetensors",
                width=128, height=128, seed=42, cur_c="c", cur_uc="uc", image_cond=None,
                setup_attention_fn=lambda _p: None, reserve_video_fn=lambda _p: None,
                init_dev=torch.device("cpu"), init_dtype=torch.float32,
            )
        self.assertIsNotNone(holds)
        self.assertIs(eng.first_frame, orig_first)
        self.assertIs(eng.last_frame, orig_last)
        self.assertIs(eng.guide_latents, orig_guide)
        self.assertIs(eng.generation, eng.orig_generation)
        self.assertIs(eng.dm.generation, eng.orig_generation)
        self.assertIs(eng.generation.shapes, eng.orig_shapes)
        self.assertIsNotNone(eng.last_repair_generation)
        self.assertIsNot(eng.last_repair_generation, eng.orig_generation)
        self.assertIsNone(eng.last_repair_generation.pinned_video)
        self.assertIsNone(eng.last_repair_generation.video_denoise_mask)
        # Active dilated tokens received 7.0 from FakeSampler.
        self.assertEqual(float(merged[0, 0, 2, 0, 0]), 7.0)


@unittest.skipIf(torch is None, "needs torch")
class EngineHoldMapTests(unittest.TestCase):
    def test_decode_first_stage_hold_map_and_capture_overrides(self):
        fake_ck = types.ModuleType("comfy_kitchen")
        with patch.dict(sys.modules, {"comfy_kitchen": fake_ck}):
            from forge_h3 import temporal_desmear as td
            from forge_h3.native import engine as eng_mod
            from forge_h3.native.streams import Generation, StreamShapes

            # 39 base frames dilated via [1, 2, 1]
            holds = td.build_block_holds(39, [1, 2, 1])
            dilated_f = sum(holds)
            dilated_t = (dilated_f - 5) // 17 * 5 + 2
            shapes = StreamShapes(video=(1, 24, dilated_t, 4, 4), audio=(1, 32, 2, 0))
            override_lat = torch.full((1, 24, 12, 4, 4), 5.0)
            gen = Generation(
                shapes=shapes, seed=1, audio_scale=1.0,
                hold_map=holds, captured_video_latent=override_lat,
            )
            fake_vae = types.SimpleNamespace(
                device=torch.device("cpu"),
                vae_dtype=torch.float32,
                patcher=object(),
                first_stage_model=types.SimpleNamespace(
                    decode=lambda _z: torch.arange(dilated_f, dtype=torch.float32)
                    .view(1, 1, dilated_f, 1, 1)
                    .expand(1, 3, dilated_f, 4, 4)
                    .div(float(dilated_f))
                ),
            )
            obj = types.SimpleNamespace(
                stage2_hook=None,
                generation=gen,
                capture_latents=True,
                steppe=None,
                audio_vae=None,
                forge_objects=types.SimpleNamespace(vae=fake_vae),
            )
            fake_mm = types.SimpleNamespace(load_model_gpu=lambda _p: None, load_models_gpu=lambda _p, **_k: None)
            with patch.object(eng_mod, "memory_management", fake_mm):
                x = torch.zeros((1, 1, 1, 24 * dilated_t * 16), dtype=torch.float32)
                eng_mod.MiniMaxH3Engine.decode_first_stage(obj, x)
            # Recovered exact 39 frames at hold_map start indices.
            self.assertEqual(tuple(gen.frames.shape), (39, 3, 4, 4))
            expected_indices = td.hold_map_frame_indices(holds)
            for out_i, src_i in enumerate(expected_indices):
                self.assertAlmostEqual(float(gen.frames[out_i, 0, 0, 0]), src_i / float(dilated_f), places=5)
            # Captured override latent instead of dilated latent.
            self.assertEqual(tuple(gen.video_latent.shape), (1, 24, 12, 4, 4))
            self.assertEqual(float(gen.video_latent[0, 0, 0, 0, 0]), 5.0)

    def test_48fps_hold_map_decode_blend_and_panel_abi(self):
        import numpy as np

        fake_ck = types.ModuleType("comfy_kitchen")
        with patch.dict(sys.modules, {"comfy_kitchen": fake_ck}):
            from forge_h3 import extend, integration
            from forge_h3 import temporal_desmear as td
            from forge_h3.native import engine as eng_mod
            from forge_h3.native.streams import Generation, StreamShapes

            # Mixed [1, 2, 3, 4] blocks with snap_holds() tail padding.
            holds = td.build_block_holds(73, [1, 2, 3, 4])
            dilated_f = sum(holds)
            idx_24 = td.hold_map_frame_indices(holds, multiplier=1)
            idx_48 = td.hold_map_frame_indices(holds, multiplier=2)
            self.assertEqual(len(idx_24), 73)
            self.assertEqual(len(idx_48), 146)
            self.assertTrue(all(0 <= i < dilated_f for i in idx_48))
            # 1x block doubles frame (step == 0); 2x/3x/4x emit distinct frames (step >= 1).
            self.assertEqual(idx_48[0], idx_48[1])
            self.assertGreater(idx_48[2 * 17 + 1], idx_48[2 * 17])

            # decode_first_stage at output_fps_multiplier=2 with hold_map.
            holds_small = td.build_block_holds(39, [1, 2, 1])
            dil_f = sum(holds_small)
            dil_t = (dil_f - 5) // 17 * 5 + 2
            shapes = StreamShapes(video=(1, 24, dil_t, 4, 4), audio=(1, 32, 2, 0))
            gen_dil = Generation(shapes=shapes, seed=1, audio_scale=1.0, hold_map=holds_small, output_fps_multiplier=2)
            fake_vae_dil = types.SimpleNamespace(
                device=torch.device("cpu"), vae_dtype=torch.float32, patcher=object(),
                first_stage_model=types.SimpleNamespace(
                    decode=lambda _z: torch.arange(dil_f, dtype=torch.float32)
                    .view(1, 1, dil_f, 1, 1).expand(1, 3, dil_f, 4, 4).div(float(dil_f))
                ),
            )
            fake_mm = types.SimpleNamespace(load_model_gpu=lambda _p: None, load_models_gpu=lambda _p, **_k: None)
            with patch.object(eng_mod, "memory_management", fake_mm):
                obj_dil = types.SimpleNamespace(
                    stage2_hook=None, generation=gen_dil, capture_latents=False,
                    steppe=None, audio_vae=None, forge_objects=types.SimpleNamespace(vae=fake_vae_dil),
                )
                eng_mod.MiniMaxH3Engine.decode_first_stage(obj_dil, torch.zeros((1, 1, 1, 24 * dil_t * 16)))
            self.assertEqual(tuple(gen_dil.frames.shape), (78, 3, 4, 4))

            # decode_first_stage at output_fps_multiplier=2 without hold_map (calm skip doubles frames).
            shapes_calm = StreamShapes(video=(1, 24, 12, 4, 4), audio=(1, 32, 2, 0))
            gen_calm = Generation(shapes=shapes_calm, seed=1, audio_scale=1.0, output_fps_multiplier=2)
            fake_vae_calm = types.SimpleNamespace(
                device=torch.device("cpu"), vae_dtype=torch.float32, patcher=object(),
                first_stage_model=types.SimpleNamespace(
                    decode=lambda _z: torch.arange(39, dtype=torch.float32)
                    .view(1, 1, 39, 1, 1).expand(1, 3, 39, 4, 4).div(39.0)
                ),
            )
            with patch.object(eng_mod, "memory_management", fake_mm):
                obj_calm = types.SimpleNamespace(
                    stage2_hook=None, generation=gen_calm, capture_latents=False,
                    steppe=None, audio_vae=None, forge_objects=types.SimpleNamespace(vae=fake_vae_calm),
                )
                eng_mod.MiniMaxH3Engine.decode_first_stage(obj_calm, torch.zeros((1, 1, 1, 24 * 12 * 16)))
            self.assertEqual(tuple(gen_calm.frames.shape), (78, 3, 4, 4))
            self.assertAlmostEqual(float(gen_calm.frames[0, 0, 0, 0]), float(gen_calm.frames[1, 0, 0, 0]), places=6)
            self.assertAlmostEqual(float(gen_calm.frames[2, 0, 0, 0]), float(gen_calm.frames[3, 0, 0, 0]), places=6)

            # append_window / prepend_window with fps_multiplier=2 keep exact 2x video & 1x audio length.
            v_a = np.zeros((78, 4, 4, 3), dtype=np.uint8)
            v_b = np.full((78, 4, 4, 3), 200, dtype=np.uint8)
            aud_len = round(39 / 24.0 * 32000)
            a_a = np.zeros((2, aud_len), dtype=np.float32)
            a_b = np.zeros((2, aud_len), dtype=np.float32)
            ov = 22
            out_v, out_a = extend.append_window(v_a, a_a, v_b, a_b, overlap_frames=ov, crossfade_frames=8, fps_multiplier=2)
            self.assertEqual(out_v.shape[0], 78 + 78 - ov * 2)
            self.assertEqual(out_a.shape[1], aud_len + aud_len - extend.overlap_audio_samples(ov))
            pre_v, pre_a = extend.prepend_window(v_b, a_b, v_a, a_a, overlap_frames=ov, crossfade_frames=8, fps_multiplier=2)
            self.assertEqual(pre_v.shape[0], 78 + 78 - ov * 2)
            self.assertEqual(pre_a.shape[1], aud_len + aud_len - extend.overlap_audio_samples(ov))

            # PANEL_DESMEAR ABI for 59-, 61-, and 62-element lists.
            vals_59 = [None] * 59
            d59 = integration.panel_accel(vals_59)["desmear"]
            self.assertFalse(d59.output_48fps)
            self.assertEqual(d59.output_fps, 24)
            vals_61 = [None] * 61
            vals_61[59], vals_61[60] = td.MODE_FULL_2X, 2
            d61 = integration.panel_accel(vals_61)["desmear"]
            self.assertFalse(d61.output_48fps)
            self.assertEqual(d61.output_fps, 24)
            vals_62 = [None] * 62
            vals_62[59], vals_62[60], vals_62[61] = td.MODE_FULL_2X, 2, True
            d62 = integration.panel_accel(vals_62)["desmear"]
            self.assertTrue(d62.output_48fps)
            self.assertEqual(d62.output_fps, 48)
            self.assertIn("48 fps", d62.label())


if __name__ == "__main__":
    unittest.main()
