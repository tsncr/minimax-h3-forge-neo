"""Unit tests for native circular-padding loop sampling, wrapped VAE decode, VRAM sizing,
MiniMaxH3.forward audio scaling round-trip, video export, and Forge UI/Settings wiring."""

from __future__ import annotations

import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from forge_h3 import extend, ui, video_export
from forge_h3.contracts import FPS, SAMPLE_RATE
from forge_h3.native import circular_loop
from forge_h3.native.layout import time_shift_sigma
from forge_h3.native.streams import Generation, stream_shapes
from forge_h3.native.transformer import MiniMaxH3Model
from tests import forge_stubs


class CircularLoopUnitTests(unittest.TestCase):
    def test_build_padded_shapes_and_alignment_across_lengths(self):
        for frames in (22, 56, 73, 107, 158, 209, 260, 311, 328):
            with self.subTest(frames=frames):
                k = (frames - 5) // 17
                self.assertEqual(frames, 17 * k + 5)
                shapes = stream_shapes(frames, 64, 64, audio=True)
                state = circular_loop.create_state(shapes, seed=42, views=1)
                self.assertEqual(state.core_clips, k)
                self.assertEqual(state.core_v, 5 * k)
                self.assertEqual(state.core_frames, 17 * k)
                self.assertEqual(state.padded_shapes.video[2], 5 * (k + 2) + 2)
                self.assertEqual(state.pad_a_left + state.core_a + state.pad_a_right, state.padded_shapes.audio[-1])
                padded_frames = 17 * (k + 2) + 5
                self.assertEqual(state.padded_shapes.audio[-1], round(padded_frames / float(FPS) * 40))

        # audio=False stays empty
        no_audio_shapes = stream_shapes(107, 64, 64, audio=False)
        no_audio_state = circular_loop.create_state(no_audio_shapes, seed=1, views=2)
        self.assertEqual(no_audio_state.core_a, 0)
        self.assertEqual(no_audio_state.padded_shapes.audio[-1], 0)

    def test_is_exact_audio_loop_frames(self):
        for frames in (56, 107, 158, 209, 260, 311):
            self.assertTrue(circular_loop.is_exact_audio_loop_frames(frames), frames)
        for frames in (22, 73, 90, 124, 328):
            self.assertFalse(circular_loop.is_exact_audio_loop_frames(frames), frames)

    def test_fresh_padding_noise_at_sigma_1_and_half(self):
        core = torch.randn(1, 24, 15, 2, 2)
        # At sigma=1.0, padding is pure independent fresh noise, core is bitwise identical.
        padded_1 = circular_loop._pad_with_fresh_noise(core, None, 1.0, 5, 7, dim=2, seed=100)
        self.assertEqual(padded_1.shape[2], 27)
        self.assertTrue(torch.equal(padded_1[:, :, 5:20], core))
        self.assertFalse(torch.allclose(padded_1[:, :, :5], core[:, :, -5:]))
        self.assertFalse(torch.allclose(padded_1[:, :, 20:25], core[:, :, :5]))

        # At sigma=0.5 with prev_vel, x0_est = core - 0.5 * prev_vel is preserved while noise refreshes.
        x0_true = torch.full_like(core, 3.0)
        eps = torch.randn_like(core)
        sigma = 0.5
        xt = (1.0 - sigma) * x0_true + sigma * eps
        prev_vel = eps - x0_true  # exact rectified-flow velocity => x0_est == 3.0
        padded_half = circular_loop._pad_with_fresh_noise(xt, prev_vel, sigma, 5, 7, dim=2, seed=200)
        self.assertTrue(torch.equal(padded_half[:, :, 5:20], xt))
        # Mean of left/right padding should hover near (1 - 0.5) * 3.0 = 1.5, not duplicated xt.
        self.assertAlmostEqual(float(padded_half[:, :, :5].mean()), 1.5, delta=0.5)
        self.assertFalse(torch.allclose(padded_half[:, :, :5], xt[:, :, -5:]))
        self.assertFalse(torch.allclose(padded_half[:, :, 20:25], xt[:, :, :5]))

        # Short K=1 clip (core_v=5, pad_right=7 > core_v) works via modular wrap.
        short_core = torch.randn(1, 24, 5, 2, 2)
        short_padded = circular_loop._pad_with_fresh_noise(short_core, None, 1.0, 5, 7, dim=2, seed=300)
        self.assertEqual(short_padded.shape[2], 17)
        self.assertTrue(torch.equal(short_padded[:, :, 5:10], short_core))

    def test_views_1_rotate_cfg_idempotence_and_snapshot_restore(self):
        shapes = stream_shapes(56, 32, 32, audio=True)  # K=3, core_v=15, core_a=85
        state = circular_loop.create_state(shapes, seed=77, views=1)
        video = torch.zeros(1, 24, 17, 2, 2)
        # Tag each core latent index uniquely to verify roll/unroll and trailing token mirroring.
        for t in range(15):
            video[:, :, t] = float(t)
        audio = torch.zeros(1, 32, 2, shapes.audio[-1])
        for t in range(state.core_a):
            audio[..., t] = float(t)

        seen_v_cores: list[torch.Tensor] = []

        def _identity_dit(v_pad, a_pad):
            seen_v_cores.append(v_pad[:, :, state.pad_v : state.pad_v + state.core_v].clone())
            return v_pad.clone(), a_pad.clone()

        # Step 0 (sigma=1.0), item 0 => shift_clips=0
        v0, a0 = circular_loop.run_circular_step(_identity_dit, video, audio, sigma_v=1.0, sigma_a=1.0, item_idx=0, state=state)
        self.assertEqual(state.step_idx, 0)
        self.assertEqual(v0.shape, video.shape)
        self.assertEqual(a0.shape, audio.shape)
        # Trailing 2 video tokens mirror core[:2]
        self.assertTrue(torch.equal(v0[:, :, 15:17], v0[:, :, :2]))
        extra_a = audio.shape[-1] - state.core_a
        if extra_a > 0:
            self.assertTrue(torch.equal(a0[..., state.core_a :], a0[..., :extra_a]))
        self.assertAlmostEqual(float(seen_v_cores[-1][0, 0, 0, 0, 0]), 0.0)

        # Same sigma=1.0, CFG item 1 => must NOT double-rotate!
        circular_loop.run_circular_step(_identity_dit, video, audio, sigma_v=1.0, sigma_a=1.0, item_idx=1, state=state)
        self.assertEqual(state.step_idx, 0)
        self.assertAlmostEqual(float(seen_v_cores[-1][0, 0, 0, 0, 0]), 0.0)

        # New sigma=0.75, item 0 => shift_clips=1 (rolled by 5 video latents)
        snap = state.snapshot()
        v1, a1 = circular_loop.run_circular_step(_identity_dit, video, audio, sigma_v=0.75, sigma_a=0.5, item_idx=0, state=state)
        self.assertEqual(state.step_idx, 1)
        self.assertAlmostEqual(float(seen_v_cores[-1][0, 0, 0, 0, 0]), 5.0)
        # Unrolled output still matches original index layout.
        for t in range(15):
            self.assertAlmostEqual(float(v1[0, 0, t, 0, 0]), float(t))
        self.assertEqual(a1.shape, audio.shape)

        # Restore snapshot => retry reproduces exact same step_idx and rotation.
        state.restore(snap)
        self.assertEqual(state.step_idx, 0)
        circular_loop.run_circular_step(_identity_dit, video, audio, sigma_v=0.75, sigma_a=0.5, item_idx=0, state=state)
        self.assertEqual(state.step_idx, 1)
        self.assertAlmostEqual(float(seen_v_cores[-1][0, 0, 0, 0, 0]), 5.0)

    def test_views_2_blends_audio_cosine_and_keeps_view_1_video(self):
        shapes = stream_shapes(107, 32, 32, audio=True)  # K=6 -> half=3 clips
        state = circular_loop.create_state(shapes, seed=123, views=2)
        video = torch.zeros(1, 24, shapes.video[2], 2, 2)
        audio = torch.zeros(1, 32, 2, shapes.audio[-1])
        calls = 0

        def _fake_dit(v_pad, a_pad):
            nonlocal calls
            calls += 1
            if calls == 1:
                return torch.full_like(v_pad, 1.0), torch.full_like(a_pad, 10.0)
            return torch.full_like(v_pad, 99.0), torch.full_like(a_pad, 20.0)

        v_out, a_out = circular_loop.run_circular_step(
            _fake_dit, video, audio, sigma_v=0.8, sigma_a=0.5, item_idx=0, state=state
        )
        self.assertEqual(calls, 2)
        # Video strictly from View 1.
        self.assertTrue(torch.allclose(v_out, torch.ones_like(v_out)))
        # Audio cosine blend: w1(0) = 0 -> pure View 2 (20.0); w1(L/2) = 1 -> pure View 1 (10.0).
        self.assertAlmostEqual(float(a_out[0, 0, 0, 0]), 20.0, places=4)
        mid = state.core_a // 2
        expected_mid = 10.0 * (0.5 - 0.5 * math.cos(2.0 * math.pi * mid / float(state.core_a))) + 20.0 * (
            0.5 + 0.5 * math.cos(2.0 * math.pi * mid / float(state.core_a))
        )
        self.assertAlmostEqual(float(a_out[0, 0, 0, mid]), expected_mid, places=4)
        self.assertLess(abs(float(a_out[0, 0, 0, mid]) - 10.0), 0.1)

    def test_wrapped_loop_decode_video_and_audio_exact_lengths_and_continuity(self):
        for frames, exp_f, exp_s in ((56, 51, 68000), (73, 68, 90667)):
            with self.subTest(frames=frames):
                shapes = stream_shapes(frames, 32, 32, audio=True)
                state = circular_loop.create_state(shapes, seed=5, views=1)
                video = torch.zeros(1, 24, shapes.video[2], 2, 2)
                for t in range(state.core_v):
                    video[:, :, t] = float(t)
                wrapped_v = circular_loop.wrap_video_for_loop_decode(video, state)
                self.assertEqual(wrapped_v.shape[2], 5 * (state.core_clips + 2) + 2)
                # Stub video decode producing smooth periodic ramp (17 frames per 5 latents).
                t_dec = 17 * (state.core_clips + 2) + 5
                idx_f = torch.arange(t_dec, dtype=torch.float32)
                phase_f = (idx_f - 17.0) % float(exp_f)
                fake_pixels = torch.sin(2.0 * math.pi * phase_f / float(exp_f)).view(1, t_dec, 1, 1).expand(3, t_dec, 8, 8)
                cropped_v = circular_loop.crop_decoded_loop_video(fake_pixels, state)
                self.assertEqual(cropped_v.shape, (3, exp_f, 8, 8))
                # Wrap boundary frame[exp_f - 1] -> frame[0] is smooth.
                step_diff = float((cropped_v[:, 1] - cropped_v[:, 0]).abs().max())
                wrap_diff = float((cropped_v[:, 0] - cropped_v[:, -1]).abs().max())
                self.assertAlmostEqual(wrap_diff, step_diff, delta=1e-4)

                # Wrapped audio decode
                audio = torch.zeros(1, 32, 2, shapes.audio[-1])
                wrapped_a, pad_a = circular_loop.wrap_audio_for_loop_decode(audio, state)
                self.assertEqual(wrapped_a.shape[-1], state.core_a + 2 * pad_a)
                hop = 800
                l_dec = wrapped_a.shape[-1] * hop
                idx_s = torch.arange(l_dec, dtype=torch.float32)
                phase_s = (idx_s - pad_a * hop) % float(exp_s)
                fake_wav = torch.sin(2.0 * math.pi * phase_s / float(exp_s)).unsqueeze(0).expand(2, l_dec)
                cropped_a = circular_loop.crop_decoded_loop_audio(fake_wav, state, pad_a, wrapped_a.shape[-1])
                self.assertEqual(cropped_a.shape, (2, exp_s))
                a_step = float((cropped_a[0, 1] - cropped_a[0, 0]).abs())
                a_wrap = float((cropped_a[0, 0] - cropped_a[0, -1]).abs())
                self.assertAlmostEqual(a_wrap, a_step, delta=1e-4)

    def test_video_sampling_tokens_counts_padded_shapes(self):
        shapes = stream_shapes(107, 64, 64, audio=True)
        gen_plain = Generation(shapes=shapes, seed=1, audio_scale=4.0)
        gen_loop = Generation(
            shapes=shapes,
            seed=1,
            audio_scale=4.0,
            circular_loop=circular_loop.create_state(shapes, seed=1, views=1),
        )
        import importlib

        with patch.dict(sys.modules, forge_stubs.engine_modules()):
            sys.modules.pop("forge_h3.native.engine", None)
            eng_mod = importlib.import_module("forge_h3.native.engine")
            self.assertGreater(eng_mod.video_sampling_tokens(gen_loop), eng_mod.video_sampling_tokens(gen_plain))

    def test_transformer_forward_audio_carry_scaling_round_trip(self):
        model = MiniMaxH3Model.__new__(MiniMaxH3Model)
        torch.nn.Module.__init__(model)
        model.sigma_shift_video = 12.0
        model.sigma_shift_audio = 3.0
        model._layouts = {}

        shapes = stream_shapes(56, 32, 32, audio=True)
        cl_state = circular_loop.create_state(shapes, seed=9, views=1)
        model.generation = Generation(shapes=shapes, seed=9, audio_scale=4.0, circular_loop=cl_state)

        captured_audio_in: list[torch.Tensor] = []

        def _stub_forward(x_streams, timestep, context, options, minimax_payload=None):
            v_pad, a_pad = x_streams
            captured_audio_in.append(a_pad.clone())
            return torch.zeros_like(v_pad), torch.ones_like(a_pad)

        model._forward = _stub_forward
        model.condition_payload = lambda *args, **kwargs: {
            "audio_scale": 4.0,
            "seed": 9,
            "layout": types.SimpleNamespace(signature=None),
        }

        video = torch.zeros(1, *shapes.video[1:])
        audio_carried = torch.full((1, *shapes.audio[1:]), 2.0)
        packed = shapes.pack(video, audio_carried)
        sigma_v = 0.5
        timestep = torch.tensor([sigma_v * 1000.0])
        context = torch.zeros(1, 4, 8)

        with patch("forge_h3.native.transformer.oom_recovery.run_dit_step", side_effect=lambda _m, fn, **_kw: fn()):
            out_packed = model.forward(packed, timestep, context)

        _v_out, a_out = shapes.unpack(out_packed)
        sigma_a = float(time_shift_sigma(torch.tensor(sigma_v, dtype=torch.float32), 12.0, 3.0))
        expected_audio_in = 2.0 * (sigma_a / sigma_v)
        # Core slice of padded audio passed to _forward must be unscaled audio_in.
        core_slice = captured_audio_in[0][..., cl_state.pad_a_left : cl_state.pad_a_left + cl_state.core_a]
        self.assertTrue(torch.allclose(core_slice, torch.full_like(core_slice, expected_audio_in), atol=1e-5))
        # Returned carried velocity must match (1 - scale) * audio_in + (1 + (scale - 1) * sigma_a) * 1.0
        expected_vel = (1.0 - 4.0) * expected_audio_in + (1.0 + (4.0 - 1.0) * sigma_a) * 1.0
        self.assertTrue(torch.allclose(a_out, torch.full_like(a_out, expected_vel), atol=1e-5))

    def test_video_export_skips_trim_for_circular_loop_and_settings_registered(self):
        import gradio as gr

        with gr.Blocks():
            self.assertEqual(len(ui.Panel(False).inputs), 68)
        registered: dict[str, object] = {}

        class _FakeOptionInfo:
            def __init__(self, default, label, *args, **kwargs):
                self.default = default
                self.label = label
                self.args = args
                self.kwargs = kwargs

            def info(self, _text):
                return self

        fake_opts = types.SimpleNamespace(add_option=lambda k, v: registered.__setitem__(k, v))
        fake_shared = types.SimpleNamespace(opts=fake_opts, OptionInfo=_FakeOptionInfo)
        fake_callbacks = types.SimpleNamespace(
            on_ui_settings=lambda *a, **kw: None,
            on_before_ui=lambda *a, **kw: None,
            on_after_component=lambda *a, **kw: None,
            on_ui_tabs=lambda *a, **kw: None,
            on_app_started=lambda *a, **kw: None,
            on_script_unloaded=lambda *a, **kw: None,
            on_infotext_pasted=lambda *a, **kw: None,
        )
        fake_scripts = types.SimpleNamespace(Script=object, AlwaysVisible=object(), MEDIA_TABS=())
        fake_modules = types.SimpleNamespace(script_callbacks=fake_callbacks, scripts=fake_scripts, shared=fake_shared)
        with patch.dict(
            sys.modules,
            {"modules": fake_modules, "modules.script_callbacks": fake_callbacks, "modules.scripts": fake_scripts, "modules.shared": fake_shared},
        ):
            import scripts.forge_h3 as forge_h3_script

            forge_h3_script.settings()
        self.assertIn(circular_loop.CIRCULAR_LOOP_VIEWS_SETTING, registered)

        # video_export must NOT drop the final frame when generation.circular_loop is set.
        with tempfile.TemporaryDirectory() as tmp:
            frames = torch.zeros(51, 3, 16, 16)
            audio = torch.zeros(2, round(51 / float(FPS) * SAMPLE_RATE))
            shapes = stream_shapes(56, 16, 16, audio=True)
            gen = Generation(
                shapes=shapes,
                seed=1,
                audio_scale=4.0,
                circular_loop=circular_loop.create_state(shapes, seed=1, views=1),
                frames=frames,
                waveform=audio,
            )
            cont = extend.resolve_anchor_settings(
                extend.ANCHOR_NONE, extend.ANCHOR_LOOP, False, "", "", 1, 22, 6, True
            )
            exported_lens: list[int] = []

            def _fake_export(f, _a, out_path, **_kw):
                exported_lens.append(len(f))
                Path(out_path).write_bytes(b"mp4")
                return str(out_path)

            fake_p = types.SimpleNamespace(
                outpath_samples=tmp,
                prompt="loop",
                negative_prompt="",
                steps=8,
                sampler_name="Euler",
                scheduler="Simple",
                cfg_scale=1.0,
                sd_model=types.SimpleNamespace(generation=gen),
                extra_generation_params={},
                batch_size=1,
                width=16,
                height=16,
                seed=1,
            )
            fake_processed = types.SimpleNamespace(comments="", images=[], infotexts=[""])
            request = types.SimpleNamespace(
                output="Video",
                width=16,
                height=16,
                frames=56,
                include_audio=True,
                first_frame=False,
                last_frame=False,
                mode="fl2va",
                references=0,
            )
            from forge_h3.run_state import ensure_run_state

            ensure_run_state(fake_p).continuation.settings = cont
            export_shared = types.SimpleNamespace(
                opts=types.SimpleNamespace(
                    h3_ffmpeg_path="",
                    h3_embed_mp4_metadata=True,
                    h3_relative_paths=True,
                ),
                state=types.SimpleNamespace(interrupted=False, skipped=False),
            )
            export_modules = types.SimpleNamespace(shared=export_shared)
            with (
                patch.dict(
                    sys.modules,
                    {"modules": export_modules, "modules.shared": export_shared},
                ),
                patch.object(video_export, "video_target", return_value=Path(tmp) / "00001-1.mp4"),
                patch.object(video_export, "export_video", side_effect=_fake_export),
                patch.object(video_export, "allowed_video_roots", return_value=()),
                patch.object(video_export.audio_seam, "lossless_audio_sidecar_enabled", return_value=False),
            ):
                video_export._write_video(fake_p, fake_processed, request, gen)

            self.assertEqual(exported_lens, [51])
            self.assertIn("native circular-padding loop: decoded 51", fake_processed.comments)


if __name__ == "__main__":
    unittest.main()
