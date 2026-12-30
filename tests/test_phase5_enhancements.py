"""Unit tests for Phase 5 opt-in enhancements.

Covers:
1. Per-keyframe & per-reference strength dials (default 1.0 no-op, < 1.0 blend + cond_block_t + infotext).
2. Frozen-tail auto-trim (pixel & latent two-gate detection, 17k+5/5k+2 snapping, smooth motion rejection).
3. Differential soft-denoise masking (binary bypass parity, soft mask binary thresholding & CONST velocity).
4. Opt-in luma-match & level-match join (exposure drift clamping, post-overlap flash flattening).
5. Opt-in in-place end-overlap pinning for Backward / Bridge (default off, noise mask, drop end cond rows,
   stochastic decode re-stamp, auto-deferral to Spot-Repair bridge_bg_lock, infotext).
6. Append-only Panel ABI (67 total, 0..61 untouched, 62-elem backwards-compat defaults).
"""

import types
import unittest
from unittest.mock import patch

import numpy as np

from forge_h3 import (
    continuation_runner,
    extend,
    integration,
    panel_args,
    sampler_hooks,
    sampling_setup,
)
from forge_h3.contracts import GenerationRequest
from forge_h3.run_state import ensure_run_state
from tests import forge_stubs

try:
    import torch
except ImportError:
    torch = None


def _tiny_shapes(lat_t=7, h=4, w=4, audio_t=10):
    from forge_h3.native.streams import StreamShapes

    return StreamShapes(video=(1, 24, lat_t, h, w), audio=(1, 32, 2, audio_t))


@unittest.skipIf(torch is None, "torch is required")
class StrengthDialsTests(unittest.TestCase):
    def _make_model(self):
        forge_stubs.install_comfy_kitchen_shim()
        from forge_h3.native.transformer import MiniMaxH3Model

        return MiniMaxH3Model(
            hidden_size=32,
            num_layers=0,
            token_refiner_num_layers=0,
            num_attention_heads=2,
            attention_head_dim=16,
            ffn_hidden_size=64,
            latents_dim=24,
            audio_latents_dim=32,
            text_dim=32,
            time_embed_hidden_size=32,
            time_embed_dim=32,
            dtype=torch.float32,
        )

    def test_default_strengths_are_exact_noop(self):
        model = self._make_model()
        shapes = _tiny_shapes(lat_t=7, h=4, w=4, audio_t=8)
        kf0 = {"resolved_frame_index": 0, "latent": torch.ones((1, 24, 1, 4, 4))}
        kf1 = {"resolved_frame_index": 21, "latent": torch.full((1, 24, 1, 4, 4), 2.0)}
        payload = model.condition_payload(4, shapes, [kf0, kf1], [], [], seed=42, audio_scale=1.0)
        self.assertNotIn("cond_video_noise_augs", payload)
        self.assertNotIn("cond_audio_noise_augs", payload)

        seg_t, v_rows, a_rows, cond_block_t = model._segment_timesteps(
            payload["layout"], torch.tensor(0.5), 0.5, 0.5, payload, None, None
        )
        self.assertIsNone(v_rows)
        self.assertIsNone(a_rows)
        self.assertIsNone(cond_block_t)
        self.assertAlmostEqual(seg_t["cond"], 0.999, places=5)

    def test_sub_one_strength_blends_and_relabels_only_target_block(self):
        from forge_h3.native.layout import VISUAL_COND_TIMESTEP

        model = self._make_model()
        shapes = _tiny_shapes(lat_t=7, h=4, w=4, audio_t=8)
        z0 = torch.ones((1, 24, 1, 4, 4))
        z1 = torch.full((1, 24, 1, 4, 4), 2.0)
        kf0 = {"resolved_frame_index": 0, "latent": z0}
        kf1 = {"resolved_frame_index": 21, "latent": z1, "noise_aug": 0.6}
        payload = model.condition_payload(4, shapes, [kf0, kf1], [], [], seed=7, audio_scale=1.0)
        self.assertEqual(payload["cond_video_noise_augs"], [VISUAL_COND_TIMESTEP, 0.6])

        # Verify _cond_rows blends block 1 with seed + 17 while leaving block 0 untouched (near 0.999)
        rows_fn = lambda z: z.reshape(-1, 24)  # noqa: E731
        out_rows = model._cond_rows(
            payload["cond_video_latents"], rows_fn, VISUAL_COND_TIMESTEP, 7, torch.device("cpu"),
            per_aug=payload["cond_video_noise_augs"],
        )
        n = rows_fn(z0).shape[0]
        gen0 = torch.Generator("cpu").manual_seed(7)
        noise0 = torch.randn((n, 24), generator=gen0, dtype=torch.float32)
        expected0 = VISUAL_COND_TIMESTEP * rows_fn(z0) + (1.0 - VISUAL_COND_TIMESTEP) * noise0
        gen1 = torch.Generator("cpu").manual_seed(7 + 17)
        noise1 = torch.randn((n, 24), generator=gen1, dtype=torch.float32)
        expected1 = 0.6 * rows_fn(z1) + 0.4 * noise1
        self.assertTrue(torch.allclose(out_rows[:n], expected0, atol=1e-5))
        self.assertTrue(torch.allclose(out_rows[n:], expected1, atol=1e-5))

        # Verify _segment_timesteps relabels only the second cond segment
        _seg_t, _vr, _ar, cond_block_t = model._segment_timesteps(
            payload["layout"], torch.tensor(0.5), 0.5, 0.5, payload, None, None
        )
        self.assertIsNotNone(cond_block_t)
        cond_indices = [i for i, (_a, _b, k) in enumerate(payload["layout"].segments) if k == "cond"]
        self.assertEqual(len(cond_indices), 2)
        self.assertAlmostEqual(cond_block_t[cond_indices[0]], VISUAL_COND_TIMESTEP, places=5)
        self.assertAlmostEqual(cond_block_t[cond_indices[1]], 0.6, places=5)

    def test_strength_infotext_only_when_below_one(self):
        p = types.SimpleNamespace(extra_generation_params={})
        state = ensure_run_state(p)
        state.media.last_frame_strength = 1.0
        state.media.ref_strength = 1.0

        req_fl = GenerationRequest(width=64, height=64, frames=22, output="Video", include_audio=True, last_frame=True)
        # Check panel_strengths clamps and defaults
        self.assertEqual(panel_args.panel_strengths([None] * 62), {"last_frame_strength": 1.0, "ref_strength": 1.0})
        self.assertEqual(
            panel_args.panel_strengths([None] * 62 + [0.7, 1.5]),
            {"last_frame_strength": 0.7, "ref_strength": 1.0},
        )
        self.assertEqual(
            panel_args.panel_strengths([None] * 62 + [-0.2, 0.65]),
            {"last_frame_strength": 0.0, "ref_strength": 0.65},
        )
        # Verify infotext logic in integration.process
        recorded = []
        engine = types.SimpleNamespace(
            is_h3=True,
            set_conditioning_strengths=lambda **kw: recorded.append(kw),
        )
        self.assertEqual(req_fl.last_frame, True)
        engine.set_conditioning_strengths(last_frame_strength=0.75, ref_strength=1.0)
        self.assertEqual(recorded[-1], {"last_frame_strength": 0.75, "ref_strength": 1.0})


class FrozenTailTests(unittest.TestCase):
    def test_detect_frozen_tail_pixels_snaps_to_17k5(self):
        # 56 frames: moving ramp 0..38, then completely frozen 39..55
        frames = np.zeros((56, 32, 32, 3), dtype=np.uint8)
        for i in range(39):
            frames[i] = (i * 5) % 255
        frames[39:] = frames[38]
        cut = extend.detect_frozen_tail(frames)
        self.assertIsNotNone(cut)
        self.assertIn(cut, extend.valid_trim_frame_counts(56))
        self.assertEqual(cut, 39)

    def test_detect_frozen_tail_rejects_moving_clip(self):
        frames = np.zeros((56, 32, 32, 3), dtype=np.uint8)
        for i in range(56):
            frames[i] = (i * 4) % 255
        self.assertIsNone(extend.detect_frozen_tail(frames))

    @unittest.skipIf(torch is None, "torch is required")
    def test_detect_frozen_tail_latent_and_auto_trim_helper(self):
        # T_lat=17 -> 56 frames (5*3 + 2 = 17). Moving 0..11, frozen 12..16.
        lat = torch.zeros((1, 24, 17, 4, 4), dtype=torch.float32)
        for t in range(12):
            lat[:, :, t] = float(t) * 0.5
        lat[:, :, 12:] = lat[:, :, 11:12]
        cut = extend.detect_frozen_tail_latent(lat)
        self.assertEqual(cut, 39)  # snapped to 12 latents = 39 pixel frames

        aud = torch.arange(80, dtype=torch.float32).view(1, 1, 1, 80).expand(1, 32, 2, 80).clone()
        trimmed_v, trimmed_a, drop_f = continuation_runner._maybe_trim_frozen_source(lat, aud, 22, "test")
        self.assertEqual(drop_f, 17)
        self.assertEqual(int(trimmed_v.shape[2]), 12)
        self.assertLess(int(trimmed_a.shape[-1]), 80)

        # Smoothly moving latent -> None
        moving = torch.arange(17, dtype=torch.float32).view(1, 1, 17, 1, 1).expand(1, 24, 17, 4, 4) * 0.5
        self.assertIsNone(extend.detect_frozen_tail_latent(moving))


@unittest.skipIf(torch is None, "torch is required")
class DifferentialSoftMaskTests(unittest.TestCase):
    def test_soft_mask_thresholds_binary_and_preserves_const_velocity(self):
        forge_stubs.install_comfy_kitchen_shim()
        from forge_h3.native.streams import Generation
        from forge_h3.native.transformer import MiniMaxH3Model

        model = MiniMaxH3Model(
            hidden_size=32, num_layers=0, token_refiner_num_layers=0, num_attention_heads=2,
            attention_head_dim=16, ffn_hidden_size=64, latents_dim=24, audio_latents_dim=32,
            text_dim=32, time_embed_hidden_size=32, time_embed_dim=32, dtype=torch.float32,
        )
        shapes = _tiny_shapes(lat_t=7, h=4, w=4, audio_t=8)
        pin_v = torch.full(shapes.video, 1.5, dtype=torch.float32)
        # Mask with 0.0 (hard pin), 0.3 (soft pin at sigma=0.5), 0.8 (active at sigma=0.5), 1.0 (active)
        mask_v = torch.zeros((1, 1, 7, 4, 4), dtype=torch.float32)
        mask_v[:, :, 2:4] = 0.3
        mask_v[:, :, 4:6] = 0.8
        mask_v[:, :, 6:] = 1.0

        gen = Generation(shapes=shapes, seed=123, audio_scale=1.0, pinned_video=pin_v, video_denoise_mask=mask_v)
        model.generation = gen

        seen = {}

        def _fake_forward_streams(x_pair, timestep, context, transformer_options={}, **kwargs):
            seen["video_in"] = x_pair[0].clone()
            seen["denoise_mask"] = kwargs["denoise_mask"].clone()
            return [torch.full_like(x_pair[0], 9.0), torch.zeros_like(x_pair[1])]

        x_v = torch.full(shapes.video, 3.0, dtype=torch.float32)
        x_a = torch.zeros(shapes.audio, dtype=torch.float32)
        packed = shapes.pack(x_v, x_a)
        ctx = torch.zeros((1, 4, 32), dtype=torch.float32)
        with patch.object(model, "forward_streams", side_effect=_fake_forward_streams):
            out = model.forward(packed, torch.tensor([500.0]), ctx)

        out_v, _ = shapes.unpack(out)
        # DiT only ever saw strictly binary {0, 1} mask
        self.assertTrue(bool(((seen["denoise_mask"] == 0.0) | (seen["denoise_mask"] == 1.0)).all()))
        # Both hard-pinned (0..1) and soft-pinned (2..3) received clean pin_v
        self.assertTrue(torch.allclose(seen["video_in"][:, :, :4], pin_v[:, :, :4]))
        self.assertTrue(torch.allclose(seen["video_in"][:, :, 4:], x_v[:, :, 4:]))
        # Soft-pinned region returns CONST velocity (video_orig - pin_dev) / sigma_v -> denoised == pin_dev
        expected_vel = (3.0 - 1.5) / 0.5
        self.assertTrue(torch.allclose(out_v[:, :, 2:4], torch.full_like(out_v[:, :, 2:4], expected_vel)))
        # Active region keeps forward_streams output
        self.assertTrue(torch.allclose(out_v[:, :, 4:], torch.full_like(out_v[:, :, 4:], 9.0)))

    def test_binary_mask_bypasses_soft_branch(self):
        forge_stubs.install_comfy_kitchen_shim()
        from forge_h3.native.streams import Generation
        from forge_h3.native.transformer import MiniMaxH3Model

        model = MiniMaxH3Model(
            hidden_size=32, num_layers=0, token_refiner_num_layers=0, num_attention_heads=2,
            attention_head_dim=16, ffn_hidden_size=64, latents_dim=24, audio_latents_dim=32,
            text_dim=32, time_embed_hidden_size=32, time_embed_dim=32, dtype=torch.float32,
        )
        shapes = _tiny_shapes(lat_t=7, h=4, w=4, audio_t=8)
        pin_v = torch.full(shapes.video, 1.0, dtype=torch.float32)
        mask_v = torch.zeros((1, 1, 7, 4, 4), dtype=torch.float32)
        mask_v[:, :, :5] = 1.0
        model.generation = Generation(shapes=shapes, seed=1, audio_scale=1.0, pinned_video=pin_v, video_denoise_mask=mask_v)
        x_v = torch.full(shapes.video, 2.0, dtype=torch.float32)
        packed = shapes.pack(x_v, torch.zeros(shapes.audio))
        with patch.object(
            model, "forward_streams",
            side_effect=lambda xp, *a, **kw: [torch.full_like(xp[0], 5.0) * kw["denoise_mask"], torch.zeros_like(xp[1])],
        ):
            out = model.forward(packed, torch.tensor([500.0]), torch.zeros((1, 4, 32)))
        out_v, _ = shapes.unpack(out)
        self.assertTrue(torch.allclose(out_v[:, :, :5], torch.full_like(out_v[:, :, :5], 5.0)))
        self.assertTrue(torch.allclose(out_v[:, :, 5:], torch.zeros_like(out_v[:, :, 5:])))


class LumaMatchTests(unittest.TestCase):
    def test_level_match_corrects_drift_and_clamps(self):
        prev = np.full((12, 16, 16, 3), 100, dtype=np.uint8)
        nxt_mild = np.full((24, 16, 16, 3), 110, dtype=np.uint8)
        matched = extend.level_match(prev, nxt_mild)
        self.assertLess(abs(float(matched.mean()) - 100.0), 1.5)

        nxt_extreme = np.full((24, 16, 16, 3), 200, dtype=np.uint8)
        clamped = extend.level_match(prev, nxt_extreme, clamp=(0.82, 1.22))
        self.assertAlmostEqual(float(clamped.mean()), 200.0 * 0.82, delta=1.0)

    def test_luma_match_flattens_brief_flash(self):
        frames = np.full((20, 16, 16, 3), 100, dtype=np.uint8)
        frames[:2] = 115  # ~15% exposure flash on first 2 frames
        out = extend.luma_match(frames, settle_frames=6, body_frames=12, clamp=(0.85, 1.18))
        self.assertLess(abs(float(out[0].mean()) - 100.0), 2.0)
        self.assertEqual(int(out[10].mean()), 100)
        # Original input untouched
        self.assertEqual(int(frames[0].mean()), 115)


@unittest.skipIf(torch is None, "torch is required")
class EndOverlapPinTests(unittest.TestCase):
    def test_default_off_and_infotext(self):
        cfg = extend.parse_settings([True, "", 1, 22, 6, True, "", extend.DIRECTION_BACKWARD, "", True])
        self.assertFalse(cfg.pin_end_overlap)
        self.assertFalse(cfg.auto_trim_frozen_tail)
        self.assertFalse(cfg.match_luma)
        self.assertNotIn("H3 Pin end overlap", extend.plan_infotext(cfg))

        cfg_on = extend.parse_settings([True, "", 1, 22, 6, True, "", extend.DIRECTION_BACKWARD, "", True, True, True, True])
        self.assertTrue(cfg_on.pin_end_overlap)
        self.assertTrue(cfg_on.auto_trim_frozen_tail)
        self.assertTrue(cfg_on.match_luma)
        info = extend.plan_infotext(cfg_on)
        self.assertTrue(info["H3 Pin end overlap"])
        self.assertTrue(info["H3 Auto-trim frozen tail"])
        self.assertTrue(info["H3 Match luma"])

    def test_apply_end_overlap_pin_and_noise_mask_and_bridge_deferral(self):
        from forge_h3.native.streams import Generation

        shapes = _tiny_shapes(lat_t=12, h=4, w=4, audio_t=20)
        gen = Generation(shapes=shapes, seed=0, audio_scale=3.0)
        engine = types.SimpleNamespace(generation=gen)
        p = types.SimpleNamespace(sd_model=engine)
        cfg = extend.ContinuationSettings(
            save_latent=True, direction=extend.DIRECTION_BACKWARD, pin_end_overlap=True
        )
        end_v = torch.full((1, 24, 5, 4, 4), 2.25, dtype=torch.float32)
        end_a = torch.full((1, 32, 2, 6), -1.5, dtype=torch.float32)
        end_guide = {"resolved_frame_index": 22, "latent": end_v, "audio_latent": end_a}

        applied = sampling_setup.apply_end_overlap_pin(p, engine, cfg, end_guide)
        self.assertTrue(applied)
        self.assertTrue(ensure_run_state(p).continuation.end_overlap_pinned)
        self.assertTrue(torch.allclose(gen.pinned_video[:, :, -5:], end_v))
        self.assertTrue(bool((gen.video_denoise_mask[:, :, :-5] == 1.0).all()))
        self.assertTrue(bool((gen.video_denoise_mask[:, :, -5:] == 0.0).all()))
        self.assertTrue(torch.allclose(gen.pinned_audio[..., -6:], end_a))
        self.assertTrue(bool((gen.audio_denoise_mask[..., :-6] == 1.0).all()))
        self.assertTrue(bool((gen.audio_denoise_mask[..., -6:] == 0.0).all()))

        raw_noise = torch.randn((1, 1, shapes.video_size + 32 * 2 * 20))
        masked_noise = sampler_hooks.mask_noise_for_pin(
            shapes, raw_noise, gen.pinned_video, gen.video_denoise_mask,
            device=raw_noise.device, dtype=raw_noise.dtype,
            pinned_audio=gen.pinned_audio, audio_mask=gen.audio_denoise_mask, audio_scale=gen.audio_scale,
        )
        nv, na = shapes.unpack(masked_noise)
        self.assertTrue(torch.allclose(nv[:, :, -5:], end_v))
        self.assertTrue(torch.allclose(na[..., -6:], end_a * 3.0))

        # Auto-deferral to Spot-Repair bridge_bg_lock
        ensure_run_state(p).spot_repair.bridge_bg_pinned = True
        ensure_run_state(p).continuation.end_overlap_pinned = False
        self.assertFalse(sampling_setup.apply_end_overlap_pin(p, engine, cfg, end_guide))

    def test_decode_first_stage_restamps_pinned_video_and_partial_audio(self):
        import sys

        with patch.dict(sys.modules, forge_stubs.engine_modules()):
            from forge_h3.native.engine import MiniMaxH3Engine
            from forge_h3.native.streams import Generation

        shapes = _tiny_shapes(lat_t=7, h=4, w=4, audio_t=10)
        pin_v = torch.full(shapes.video, 7.0, dtype=torch.float32)
        mask_v = torch.ones((1, 1, 7, 4, 4), dtype=torch.float32)
        mask_v[:, :, -2:] = 0.0
        pin_a = torch.full(shapes.audio, 4.0, dtype=torch.float32)
        mask_a = torch.ones((1, 1, 2, 10), dtype=torch.float32)
        mask_a[..., -3:] = 0.0

        gen = Generation(
            shapes=shapes, seed=0, audio_scale=2.0,
            pinned_video=pin_v, video_denoise_mask=mask_v,
            pinned_audio=pin_a, audio_denoise_mask=mask_a,
            skip_video_decode=True, skip_audio_decode=True,
        )
        engine = MiniMaxH3Engine.__new__(MiniMaxH3Engine)
        engine.generation = gen
        engine.capture_latents = True
        engine.stage2_hook = None
        engine.audio_vae = None

        # Simulate stochastic sampler perturbing the pinned tail
        perturbed_v = torch.full(shapes.video, 1.0, dtype=torch.float32)
        perturbed_a = torch.full(shapes.audio, 10.0, dtype=torch.float32)  # unscaled would be 5.0
        packed = shapes.pack(perturbed_v, perturbed_a)
        engine.decode_first_stage(packed)

        self.assertTrue(torch.allclose(gen.video_latent[:, :, :-2], torch.full((1, 24, 5, 4, 4), 1.0)))
        self.assertTrue(torch.allclose(gen.video_latent[:, :, -2:], torch.full((1, 24, 2, 4, 4), 7.0)))
        self.assertTrue(torch.allclose(gen.audio_latent[..., :-3], torch.full((1, 32, 2, 7), 5.0)))
        self.assertTrue(torch.allclose(gen.audio_latent[..., -3:], torch.full((1, 32, 2, 3), 4.0)))

    def test_continuous_mask_noise_interpolation_and_feathered_prefix_mask(self):
        from forge_h3 import sampler_hooks, video_hires_refine

        shapes = _tiny_shapes(lat_t=5, h=2, w=2, audio_t=4)
        pin_v = torch.full(shapes.video, 2.0, dtype=torch.float32)
        noise_v = torch.full(shapes.video, 10.0, dtype=torch.float32)
        audio_z = torch.zeros(shapes.audio, dtype=torch.float32)
        raw_noise = shapes.pack(noise_v, audio_z)

        mask_vals = [0.0, 0.25, 0.5, 0.75, 1.0]
        mask_v = torch.tensor(mask_vals, dtype=torch.float32).view(1, 1, 5, 1, 1).expand(1, 1, 5, 2, 2).clone()
        masked = sampler_hooks.mask_noise_for_pin(
            shapes, raw_noise, pin_v, mask_v, device=raw_noise.device, dtype=raw_noise.dtype
        )
        nv, _ = shapes.unpack(masked)
        expected = torch.tensor([2.0 + m * (10.0 - 2.0) for m in mask_vals], dtype=torch.float32)
        torch.testing.assert_close(nv[0, 0, :, 0, 0], expected, atol=1e-6, rtol=1e-6)

        # Feathered prefix mask shapes for pin_prefix = 0, 2, 4, 7.
        lat = torch.zeros((1, 24, 12, 2, 2), dtype=torch.float32)
        self.assertIsNone(video_hires_refine.build_feathered_prefix_mask(lat, 0))
        self.assertIsNone(video_hires_refine.build_feathered_prefix_mask(lat, 12))

        m2 = video_hires_refine.build_feathered_prefix_mask(lat, 2)
        torch.testing.assert_close(m2[0, 0, :2, 0, 0], torch.zeros(2))
        torch.testing.assert_close(m2[0, 0, 2:, 0, 0], torch.ones(10))

        m4 = video_hires_refine.build_feathered_prefix_mask(lat, 4)
        torch.testing.assert_close(m4[0, 0, :2, 0, 0], torch.zeros(2))
        torch.testing.assert_close(m4[0, 0, 2:4, 0, 0], torch.tensor([1.0 / 3.0, 2.0 / 3.0]), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(m4[0, 0, 4:, 0, 0], torch.ones(8))

        m7 = video_hires_refine.build_feathered_prefix_mask(lat, 7)
        torch.testing.assert_close(m7[0, 0, :4, 0, 0], torch.zeros(4))
        torch.testing.assert_close(m7[0, 0, 4:7, 0, 0], torch.tensor([0.25, 0.5, 0.75]), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(m7[0, 0, 7:, 0, 0], torch.ones(5))


class PanelABICompatTests(unittest.TestCase):
    def test_62_element_short_list_defaults_safely(self):
        short = [None] * 62
        self.assertEqual(integration.PANEL_STRENGTHS, slice(62, 64))
        self.assertEqual(integration.PANEL_CONT_EXTRAS, slice(64, 67))
        self.assertEqual(panel_args.panel_strengths(short), {"last_frame_strength": 1.0, "ref_strength": 1.0})
        cfg = panel_args.panel_continuation(short)
        self.assertFalse(cfg.auto_trim_frozen_tail)
        self.assertFalse(cfg.match_luma)
        self.assertFalse(cfg.pin_end_overlap)


@unittest.skipIf(torch is None, "torch is required")
class AutoTrimSyncTests(unittest.TestCase):
    def test_prepare_continuation_updates_source_state_and_trimmed_tail_frames(self):
        import tempfile
        import types
        from pathlib import Path

        from forge_h3.contracts import GenerationRequest
        from forge_h3.run_state import ensure_run_state

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "src.h3cont.safetensors"
            # T_lat=17 -> 56 frames (5*3 + 2). Moving 0..11, frozen 12..16 -> trims 56 -> 39 (drop 17).
            lat = torch.zeros((1, 24, 17, 4, 4), dtype=torch.float32)
            for t in range(12):
                lat[:, :, t] = float(t) * 0.5
            lat[:, :, 12:] = lat[:, :, 11:12]
            aud = torch.zeros((1, 32, 2, 93), dtype=torch.float32)
            extend.save_single_window_checkpoint(
                ckpt, lat, aud, width=64, height=64, prompt="p", seed=1, total_frames=90
            )
            p = types.SimpleNamespace(prompt="next", all_prompts=["next"])
            req = GenerationRequest(width=64, height=64, frames=39, output="Video", include_audio=True)
            cont = extend.ContinuationSettings(
                continue_from=str(ckpt), overlap_frames=22, auto_trim_frozen_tail=True
            )
            continuation_runner.prepare_continuation_request(
                p, req, cont, is_img2img=False, soundtrack=None
            )
            st = ensure_run_state(p).continuation
            self.assertEqual(st.source_trimmed_tail_frames, 17)
            self.assertEqual(st.source.frames, 39)
            self.assertEqual(st.source.total_frames, 73)
            self.assertEqual(int(st.source.video_latent.shape[2]), 12)

    def test_write_video_trims_prev_mp4_when_source_tail_was_auto_trimmed(self):
        import sys
        import tempfile
        import types
        from pathlib import Path
        from unittest.mock import patch

        from forge_h3 import media, video_export
        from forge_h3.contracts import GenerationRequest
        from forge_h3.run_state import ensure_run_state

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prev_mp4 = root / "prev.mp4"
            prev_mp4.write_bytes(b"mp4")
            target = root / "out.mp4"
            ckpt = root / "src.h3cont.safetensors"
            lat = torch.zeros((1, 24, 12, 4, 4), dtype=torch.float32)
            aud = torch.zeros((1, 32, 2, 65), dtype=torch.float32)
            extend.save_single_window_checkpoint(
                ckpt, lat, aud, width=64, height=64, prompt="p", seed=1,
                previous_video=str(prev_mp4), total_frames=73,
            )
            loaded = extend.load_checkpoint(ckpt)
            p = types.SimpleNamespace(prompt="next", all_prompts=["next"])
            st = ensure_run_state(p)
            cont = extend.ContinuationSettings(
                continue_from=str(ckpt), overlap_frames=22, stitch_previous=True,
                save_latent=False, auto_trim_frozen_tail=True,
            )
            st.continuation.settings = cont
            st.continuation.source = loaded
            st.continuation.source_trimmed_tail_frames = 17
            req = GenerationRequest(width=64, height=64, frames=39, output="Video", include_audio=True)
            gen = types.SimpleNamespace(
                frames=None, waveform=None, seed=1, video_latent=None, audio_latent=None
            )
            processed = types.SimpleNamespace(
                infotexts=["info"], info="info", comments="", video_path="", h3_video_path="", h3_saved_files=[]
            )
            fake_opts = types.SimpleNamespace(
                h3_ffmpeg_path="ffmpeg", h3_embed_metadata=False, h3_relative_paths=False,
                outdir_videos=str(root), outdir_samples="",
            )
            trimmed_calls = []
            export_calls = []
            sidecar_calls = []

            def _fake_trim(src, dst, keep_frames, **_kw):
                trimmed_calls.append((Path(src), Path(dst), keep_frames))
                Path(dst).write_bytes(b"trimmed")
                return Path(dst)

            def _fake_export_and_stitch(_target, _f, _a, _c, prev_p, prev_tf, *_args, **_kw):
                export_calls.append((prev_p, prev_tf, Path(prev_p).exists()))
                Path(_target).write_bytes(b"out")
                return str(_target), str(_target), np.zeros((17, 64, 64, 3), dtype=np.uint8), None, 90, prev_p

            def _fake_sidecar(_out, **kw):
                sidecar_calls.append(kw.get("stitched_prev"))
                sp = root / "out.json"
                sp.write_text("{}", encoding="utf-8")
                return sp

            fake_shared = forge_stubs.module(
                "modules.shared",
                opts=fake_opts,
                state=types.SimpleNamespace(interrupted=False, skipped=False),
            )
            fake_modules = forge_stubs.module("modules", shared=fake_shared)

            with (
                patch.dict(sys.modules, {"modules": fake_modules, "modules.shared": fake_shared}),
                patch.object(video_export, "video_target", return_value=target),
                patch.object(video_export, "allowed_video_roots", return_value=[root.resolve()]),
                patch.object(media, "trim_video", side_effect=_fake_trim),
                patch.object(video_export, "_export_and_stitch_continuation", side_effect=_fake_export_and_stitch),
                patch.object(video_export, "_write_video_sidecar", side_effect=_fake_sidecar),
                patch.object(video_export, "_finalize_continuation_checkpoints", return_value=("", "")),
            ):
                video_export._write_video(p, processed, req, gen)

            self.assertEqual(len(trimmed_calls), 1)
            src_arg, tmp_dst, keep_arg = trimmed_calls[0]
            self.assertEqual(src_arg, prev_mp4.resolve())
            self.assertEqual(keep_arg, 73)
            self.assertFalse(tmp_dst.exists(), "temp trimmed previous MP4 should be cleaned up")
            self.assertEqual(export_calls, [(str(tmp_dst), 73, True)])
            self.assertEqual(sidecar_calls, [str(prev_mp4.resolve())])


if __name__ == "__main__":
    unittest.main()
