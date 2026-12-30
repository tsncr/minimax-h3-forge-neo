"""Unit and integration tests for Keep-middle slice extraction and seamless Loop mode."""

from __future__ import annotations

import shutil
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from forge_h3 import (
    continuation_runner,
    extend,
    media,
    sampling_setup,
    ui_continuation,
    video_export,
)
from forge_h3.contracts import FPS, SAMPLE_RATE, H3Error
from forge_h3.run_state import H3RunState


class MiddleSliceAndLoopTests(unittest.TestCase):
    def test_valid_middle_slice_grid(self):
        self.assertEqual(extend.valid_middle_slice_starts(22), [0, 17])
        self.assertEqual(extend.valid_middle_slice_ends(22), [5, 22])

        self.assertEqual(extend.valid_middle_slice_starts(56), [0, 17, 34, 51])
        self.assertEqual(extend.valid_middle_slice_ends(56), [5, 22, 39, 56])

        self.assertEqual(extend.valid_middle_slice_starts(73), [0, 17, 34, 51, 68])
        self.assertEqual(extend.valid_middle_slice_ends(73), [5, 22, 39, 56, 73])

        self.assertEqual(extend.valid_middle_slice_starts(124), [0, 17, 34, 51, 68, 85, 102, 119])
        self.assertEqual(extend.valid_middle_slice_ends(124), [5, 22, 39, 56, 73, 90, 107, 124])

        # Too short or misaligned
        self.assertEqual(extend.valid_middle_slice_starts(5), [])
        self.assertEqual(extend.valid_middle_slice_ends(5), [])
        self.assertEqual(extend.valid_middle_slice_starts(40), [])
        self.assertEqual(extend.valid_middle_slice_ends(40), [])

    def test_extract_checkpoint_middle_tensors_and_specs_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "clip.h3full.safetensors"
            # 73f => 22 latent frames
            vid = torch.arange(22, dtype=torch.float32).view(1, 1, 22, 1, 1).expand(1, 24, 22, 4, 4).contiguous()
            aud_len = round(73 / FPS * extend.AUDIO_LATENTS_PER_SECOND)
            aud = torch.arange(aud_len, dtype=torch.float32).view(1, 1, 1, aud_len).expand(1, 32, 2, aud_len).contiguous()
            specs = [
                extend.window_spec_entry(0, 12, overlap_frames=0, prompt="shot1", seed=1),
                extend.window_spec_entry(5, 22, overlap_frames=22, prompt="shot2", seed=2),
            ]
            extend.save_checkpoint(
                ckpt, vid, aud, frames=73, width=64, height=64, seed=7, is_full=True, window_specs=specs
            )

            # Extract 22f middle slice [17, 39) => latent [5, 12)
            out_ckpt, out_mp4 = extend.extract_checkpoint_middle(ckpt, 17, 39, output_dir=root)
            self.assertEqual(out_mp4, "")
            state = extend.load_checkpoint(out_ckpt)
            self.assertEqual(state.frames, 22)
            self.assertEqual(tuple(state.video_latent.shape), (1, 24, 7, 4, 4))
            self.assertTrue(torch.equal(state.video_latent, vid[:, :, 5:12]))
            exp_drop_a = round(17 / FPS * extend.AUDIO_LATENTS_PER_SECOND)
            exp_keep_a = round(22 / FPS * extend.AUDIO_LATENTS_PER_SECOND)
            self.assertTrue(torch.equal(state.audio_latent, aud[:, :, :, exp_drop_a:exp_drop_a + exp_keep_a]))
            self.assertTrue(state.window_specs)
            self.assertEqual(state.window_specs[0]["start_lat"], 0)
            self.assertEqual(state.window_specs[-1]["end_lat"], 7)

            # Extract 5f minimal slice [34, 39) => latent [10, 12)
            out_5f, _ = extend.extract_checkpoint_middle(ckpt, 34, 39, output_dir=root)
            st5 = extend.load_checkpoint(out_5f)
            self.assertEqual(st5.frames, 5)
            self.assertEqual(tuple(st5.video_latent.shape), (1, 24, 2, 4, 4))
            self.assertTrue(torch.equal(st5.video_latent, vid[:, :, 10:12]))

            # Reject full-clip [0, 73), reversed, and misaligned lengths
            with self.assertRaises(H3Error):
                extend.extract_checkpoint_middle(ckpt, 0, 73, output_dir=root)
            with self.assertRaises(H3Error):
                extend.extract_checkpoint_middle(ckpt, 34, 22, output_dir=root)
            with self.assertRaises(H3Error):
                extend.extract_checkpoint_middle(ckpt, 17, 34, output_dir=root)
            with self.assertRaises(H3Error):
                extend.extract_checkpoint_middle(ckpt, 5, 27, output_dir=root)

    def test_extract_checkpoint_middle_with_real_ffmpeg_mp4(self):
        try:
            ffmpeg = media.find_ffmpeg("")
        except H3Error:
            self.skipTest("ffmpeg unavailable")
        if not ffmpeg or not shutil.which(Path(ffmpeg).name) and not Path(ffmpeg).is_file():
            self.skipTest("ffmpeg unavailable")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_mp4 = root / "scene.mp4"
            ckpt = root / "scene.h3full.safetensors"
            # 56f => 17 latent frames
            frames = np.zeros((56, 64, 64, 3), dtype=np.uint8)
            for i in range(56):
                frames[i, :, :, 0] = min(255, i * 4)
            media.export_video(frames, None, src_mp4, ffmpeg=ffmpeg, fps=FPS)
            vid = torch.zeros(1, 24, 17, 4, 4)
            extend.save_checkpoint(
                ckpt, vid, None, frames=56, width=64, height=64, seed=1,
                previous_video=src_mp4.name, is_full=True,
            )

            out_ckpt, out_mp4 = extend.extract_checkpoint_middle(
                ckpt, 17, 39, output_dir=root, allowed_roots=(root,), ffmpeg=ffmpeg
            )
            self.assertTrue(Path(out_ckpt).is_file())
            self.assertTrue(Path(out_mp4).is_file())
            info = media.probe_video(out_mp4, ffmpeg=ffmpeg)
            self.assertEqual((info.width, info.height), (64, 64))
            decoded = media.read_video(out_mp4, 64, 64, 56, ffmpeg=ffmpeg)
            self.assertEqual(decoded.shape[0], 22)

    def test_compute_trim_preview_range_and_filmstrip_middle_mode(self):
        self.assertEqual(
            extend._normalize_filmstrip_mode(ui_continuation.TRIM_MODE_EXCISE),
            extend.FILMSTRIP_MODE_EXCISE,
        )
        self.assertEqual(
            extend._normalize_filmstrip_mode(ui_continuation.TRIM_MODE_MIDDLE),
            extend.FILMSTRIP_MODE_MIDDLE,
        )
        self.assertEqual(
            extend._normalize_trim_preview_mode(ui_continuation.TRIM_MODE_EXCISE),
            extend.FILMSTRIP_MODE_EXCISE,
        )
        self.assertEqual(
            extend._normalize_trim_preview_mode(ui_continuation.TRIM_MODE_MIDDLE),
            extend.FILMSTRIP_MODE_MIDDLE,
        )

        s, e, lbl = extend.compute_trim_preview_range(
            124, ui_continuation.TRIM_MODE_MIDDLE, 34, 56, extend.TRIM_PREVIEW_CLIP_SELECTION
        )
        self.assertEqual((s, e), (34, 56))
        self.assertIn("Middle slice", lbl)

        s, e, lbl = extend.compute_trim_preview_range(
            124, ui_continuation.TRIM_MODE_MIDDLE, 34, 56, extend.TRIM_PREVIEW_CLIP_PREV
        )
        self.assertEqual((s, e), (0, 34))
        self.assertIn("slice start", lbl)

        s, e, lbl = extend.compute_trim_preview_range(
            124, ui_continuation.TRIM_MODE_MIDDLE, 34, 56, extend.TRIM_PREVIEW_CLIP_NEXT
        )
        self.assertEqual((s, e), (56, 124))
        self.assertIn("slice end", lbl)

        s, e, lbl = extend.compute_trim_preview_range(
            124, ui_continuation.TRIM_MODE_MIDDLE, 34, 56, extend.TRIM_PREVIEW_CLIP_AROUND
        )
        self.assertEqual((s, e), (0, 124))
        self.assertIn("Slice ±", lbl)

        with self.assertRaises(H3Error):
            extend.compute_trim_preview_range(
                124, ui_continuation.TRIM_MODE_MIDDLE, 51, 39, extend.TRIM_PREVIEW_CLIP_SELECTION
            )

        from PIL import Image

        sampled = extend._sample_filmstrip_frames(73, 12, mode=extend.FILMSTRIP_MODE_MIDDLE)
        self.assertIn(0, sampled)
        self.assertIn(72, sampled)
        tiles = [Image.new("RGB", (64, 64), (30, 60, 90)) for _ in sampled]
        sheet = extend._compose_filmstrip_sheet(
            tiles, sampled, tile_width=128, mode=extend.FILMSTRIP_MODE_MIDDLE,
            total_frames=73, selected_left=17, selected_right=39,
        )
        self.assertIsNotNone(sheet)
        self.assertGreater(sheet.width, 128)

    def test_loop_anchor_settings_evaluate_validate_and_plan(self):
        # Start=None, End=Loop => native circular-padding loop ready (FL2VA & Ref2VA)
        direction, status, plan = extend.evaluate_anchors(
            start_mode=extend.ANCHOR_NONE,
            end_mode=extend.ANCHOR_LOOP,
            frames=107,
            mode="fl2va",
        )
        self.assertEqual(direction, extend.DIRECTION_LOOP)
        self.assertIn("Text → Loop", status)
        self.assertIn("native circular-padding loop", plan)

        direction, status, _plan = extend.evaluate_anchors(
            start_mode=extend.ANCHOR_NONE,
            end_mode=extend.ANCHOR_LOOP,
            frames=362,
            mode="fl2va",
        )
        self.assertEqual(direction, extend.DIRECTION_LOOP)
        self.assertIn("up to 328", status)

        # Start=Frame, End=Loop in Ref2VA => warns
        direction, status, _plan = extend.evaluate_anchors(
            start_mode=extend.ANCHOR_FRAME,
            end_mode=extend.ANCHOR_LOOP,
            start_frame_present=True,
            frames=90,
            mode="ref2va",
        )
        self.assertEqual(direction, extend.DIRECTION_LOOP)
        self.assertIn("FL2VA", status)

        # Start=Frame, End=Loop in FL2VA => ready
        direction, status, plan = extend.evaluate_anchors(
            start_mode=extend.ANCHOR_FRAME,
            end_mode=extend.ANCHOR_LOOP,
            start_frame_present=True,
            frames=90,
            mode="fl2va",
        )
        self.assertEqual(direction, extend.DIRECTION_LOOP)
        self.assertIn("Start frame → Loop", status)
        self.assertIn("seamless frame loop", plan)

        # validate_request checks
        frame_loop = extend.resolve_anchor_settings(
            extend.ANCHOR_FRAME, extend.ANCHOR_LOOP, False, "", "", 1, 22, 6, True
        )
        self.assertTrue(frame_loop.active)
        self.assertTrue(frame_loop.is_loop)
        self.assertEqual(frame_loop.label(), "frame loop")
        req_ok = types.SimpleNamespace(output="Video", frames=90, mode="fl2va", first_frame=True, last_frame=False)
        extend.validate_request(frame_loop, req_ok, is_img2img=False, has_guide=False)

        with self.assertRaises(H3Error):
            req_ref = types.SimpleNamespace(output="Video", frames=90, mode="ref2va", first_frame=True, last_frame=False)
            extend.validate_request(frame_loop, req_ref, is_img2img=False, has_guide=False)

        # Start=None, End=Loop validates on both fl2va and ref2va within 22..328 frames
        circular_req_fl = types.SimpleNamespace(output="Video", frames=107, mode="fl2va", first_frame=False, last_frame=False)
        extend.validate_request(frame_loop, circular_req_fl, is_img2img=False, has_guide=False)
        circular_req_ref = types.SimpleNamespace(output="Video", frames=107, mode="ref2va", first_frame=False, last_frame=False)
        extend.validate_request(frame_loop, circular_req_ref, is_img2img=False, has_guide=False)
        with self.assertRaises(H3Error):
            extend.validate_request(
                frame_loop,
                types.SimpleNamespace(output="Video", frames=362, mode="fl2va", first_frame=False, last_frame=False),
                is_img2img=False,
                has_guide=False,
            )
        with self.assertRaises(H3Error):
            extend.validate_request(
                frame_loop,
                types.SimpleNamespace(output="Video", frames=5, mode="fl2va", first_frame=False, last_frame=False),
                is_img2img=False,
                has_guide=False,
            )

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "src.h3cont.safetensors"
            extend.save_checkpoint(
                ckpt, torch.zeros(1, 24, 7, 4, 4), torch.zeros(1, 32, 2, 37),
                frames=22, width=64, height=64, seed=1,
            )
            lat_loop = extend.resolve_anchor_settings(
                extend.ANCHOR_LATENT, extend.ANCHOR_LOOP, True, str(ckpt), "", 1, 22, 6, True
            )
            self.assertEqual(lat_loop.direction, extend.DIRECTION_LOOP)
            self.assertEqual(lat_loop.continue_from, str(ckpt))
            self.assertEqual(lat_loop.continue_to, "")
            self.assertIn("latent loop", lat_loop.label())

            # frames <= 2 * overlap fails
            direction, status, plan = extend.evaluate_anchors(
                start_mode=extend.ANCHOR_LATENT,
                end_mode=extend.ANCHOR_LOOP,
                start_latent_path=str(ckpt),
                frames=39,
                width=64,
                height=64,
                overlap=22,
            )
            self.assertEqual(direction, extend.DIRECTION_LOOP)
            self.assertIn("twice the overlap", status)
            self.assertIn("twice the overlap", plan)

            with self.assertRaises(H3Error):
                req_short = types.SimpleNamespace(output="Video", frames=39, mode="fl2va", first_frame=False, last_frame=False)
                extend.validate_request(lat_loop, req_short, is_img2img=False, has_guide=False)

            req_lat_ok = types.SimpleNamespace(output="Video", frames=90, mode="fl2va", first_frame=False, last_frame=False)
            extend.validate_request(lat_loop, req_lat_ok, is_img2img=False, has_guide=False)

            plan_str = extend.format_plan(90, lat_loop)
            self.assertIn("loop closing +46f", plan_str)
            self.assertIn("standalone 68f", plan_str)

    def test_apply_end_overlap_pin_pins_both_ends_for_loop(self):
        start_v = torch.full((1, 24, 7, 4, 4), 1.5)
        end_v = torch.full((1, 24, 7, 4, 4), -2.5)
        start_a = torch.full((1, 32, 2, 37), 0.75)
        end_a = torch.full((1, 32, 2, 37), -0.5)
        guides = [
            {"resolved_frame_index": 0, "latent": start_v, "audio_latent": start_a},
            {"resolved_frame_index": 68, "latent": end_v, "audio_latent": end_a},
        ]

        # Default (pin_end_overlap=False): Loop uses native cond guides, no in-place pinning.
        default_settings = extend.ContinuationSettings(
            direction=extend.DIRECTION_LOOP, continue_from="s.safetensors", overlap_frames=22, pin_end_overlap=False
        )
        self.assertEqual(
            sampling_setup.select_end_overlap_pin_guides(default_settings, guides),
            (None, None, guides),
        )
        gen = types.SimpleNamespace(
            shapes=types.SimpleNamespace(video=(1, 24, 27, 4, 4), audio=(1, 32, 2, 150)),
            pinned_video=None,
            video_denoise_mask=None,
            pinned_audio=None,
            audio_denoise_mask=None,
        )
        engine = types.SimpleNamespace(generation=gen)
        p = types.SimpleNamespace(h3_state=H3RunState())
        ok_default = sampling_setup.apply_end_overlap_pin(
            p, engine, default_settings, guides[1], start_guide=guides[0]
        )
        self.assertFalse(ok_default)
        self.assertFalse(p.h3_state.continuation.end_overlap_pinned)
        self.assertIsNone(gen.pinned_video)

        # Opt-in (pin_end_overlap=True): keeps start_tail as native cond guide, pins end_head in-place.
        opt_in_settings = extend.ContinuationSettings(
            direction=extend.DIRECTION_LOOP, continue_from="s.safetensors", overlap_frames=22, pin_end_overlap=True
        )
        s_pin, e_pin, rem = sampling_setup.select_end_overlap_pin_guides(opt_in_settings, guides)
        self.assertIsNone(s_pin)
        self.assertIs(e_pin, guides[1])
        self.assertEqual(rem, [guides[0]])

        # Explicit start_guide API compatibility on apply_end_overlap_pin when pin_end_overlap=True.
        ok = sampling_setup.apply_end_overlap_pin(
            p,
            engine,
            opt_in_settings,
            guides[1],
            start_guide=guides[0],
        )
        self.assertTrue(ok)
        self.assertTrue(p.h3_state.continuation.end_overlap_pinned)
        # Video pinned at [:7] and [-7:], active in middle [7:20]
        self.assertTrue(torch.allclose(gen.pinned_video[:, :, :7], start_v))
        self.assertTrue(torch.allclose(gen.pinned_video[:, :, -7:], end_v))
        self.assertEqual(float(gen.video_denoise_mask[:, :, :7].abs().max()), 0.0)
        self.assertEqual(float(gen.video_denoise_mask[:, :, -7:].abs().max()), 0.0)
        self.assertEqual(float(gen.video_denoise_mask[:, :, 7:-7].min()), 1.0)
        # Audio pinned at [:37] and [-37:], active in middle [37:113]
        self.assertTrue(torch.allclose(gen.pinned_audio[..., :37], start_a))
        self.assertTrue(torch.allclose(gen.pinned_audio[..., -37:], end_a))
        self.assertEqual(float(gen.audio_denoise_mask[..., :37].abs().max()), 0.0)
        self.assertEqual(float(gen.audio_denoise_mask[..., -37:].abs().max()), 0.0)
        self.assertEqual(float(gen.audio_denoise_mask[..., 37:-37].min()), 1.0)

    def test_prepare_continuation_request_latent_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "slice.h3cont.safetensors"
            vid = torch.arange(7, dtype=torch.float32).view(1, 1, 7, 1, 1).expand(1, 24, 7, 4, 4).contiguous()
            aud = torch.arange(37, dtype=torch.float32).view(1, 1, 1, 37).expand(1, 32, 2, 37).contiguous()
            extend.save_checkpoint(ckpt, vid, aud, frames=22, width=64, height=64, seed=3)

            cont = extend.ContinuationSettings(
                direction=extend.DIRECTION_LOOP,
                continue_from=str(ckpt),
                overlap_frames=22,
                save_latent=True,
                stitch_previous=True,
            )
            req = types.SimpleNamespace(
                output="Video", frames=90, width=64, height=64,
                include_audio=True, mode="fl2va", first_frame=False, last_frame=False,
            )
            p = types.SimpleNamespace(prompt="looping scene", h3_state=H3RunState())
            res = continuation_runner.prepare_continuation_request(
                p, req, cont, is_img2img=False, soundtrack=""
            )
            self.assertIs(res, cont)
            self.assertIsNotNone(p.h3_state.continuation.source)
            self.assertIsNone(p.h3_state.continuation.end_source)
            self.assertIsInstance(p.h3_state.continuation.tail, list)
            self.assertEqual(len(p.h3_state.continuation.tail), 2)
            start_tail, end_head = p.h3_state.continuation.tail
            self.assertTrue(torch.equal(start_tail["latent"], vid))
            self.assertTrue(torch.equal(end_head["latent"], vid))

    def test_export_and_stitch_continuation_loop_case_a_and_case_b(self):
        # Case A: source_frames == overlap (22f slice), 124f generated => 102f exported directly, zero stitch calls
        cont = extend.ContinuationSettings(
            direction=extend.DIRECTION_LOOP,
            continue_from="slice.h3cont.safetensors",
            overlap_frames=22,
            crossfade_frames=6,
            stitch_previous=True,
        )
        frames = np.arange(124, dtype=np.uint8).reshape(124, 1, 1, 1) * np.ones((1, 8, 8, 3), dtype=np.uint8)
        n_samp = round(124 / FPS * SAMPLE_RATE)
        audio = np.arange(n_samp, dtype=np.float32).reshape(1, n_samp).repeat(2, axis=0)
        exported = {}
        stitched = {}

        def _fake_export(f, a, dst, **_kw):
            exported["frames"] = f
            exported["audio"] = a
            return str(dst)

        def _fake_stitch(*_args, **_kw):
            stitched["called"] = True
            return "bad.mp4"

        processed = types.SimpleNamespace(comments="")
        out_path, final_path, exp_f, exp_a, total_f, prev = continuation_runner.export_and_stitch_continuation(
            Path("/tmp/out.mp4"), frames, audio, cont, "prev.mp4", 22,
            "", lambda: False, processed, bridge_completed=True,
            ffmpeg="ffmpeg", export_video_fn=_fake_export, stitch_videos_fn=_fake_stitch,
            source_frames=22,
        )
        self.assertEqual(out_path, final_path)
        self.assertEqual(prev, "")
        self.assertEqual(total_f, 102)
        self.assertEqual(len(exp_f), 102)
        self.assertEqual(exp_a.shape[1], n_samp - extend.overlap_audio_samples(22))
        self.assertNotIn("called", stitched)

        # Case B: source_frames > overlap (90f clip), 90f generated => stitch prev(90f) + bridge(46f) => 136f
        exported_b = []
        stitched_b = {}

        def _fake_export_b(f, a, dst, **_kw):
            exported_b.append((Path(dst).name, len(f), a.shape[1] if a is not None else 0))
            return str(dst)

        def _fake_stitch_b(first, second, dst, **kw):
            stitched_b.update(first=str(first), second=str(second), dst=str(dst), **kw)
            return str(dst)

        frames_b = np.zeros((90, 8, 8, 3), dtype=np.uint8)
        n_samp_b = round(90 / FPS * SAMPLE_RATE)
        audio_b = np.zeros((2, n_samp_b), dtype=np.float32)
        processed_b = types.SimpleNamespace(comments="")
        _out_b, final_b, exp_fb, exp_ab, total_b, prev_b = continuation_runner.export_and_stitch_continuation(
            Path("/tmp/clip.mp4"), frames_b, audio_b, cont, "/tmp/src.mp4", 90,
            "", lambda: False, processed_b, bridge_completed=True,
            ffmpeg="ffmpeg", export_video_fn=_fake_export_b, stitch_videos_fn=_fake_stitch_b,
            source_frames=90,
        )
        self.assertEqual(prev_b, "/tmp/src.mp4")
        self.assertEqual(len(exp_fb), 46)
        self.assertEqual(exp_ab.shape[1], n_samp_b - 2 * extend.overlap_audio_samples(22))
        self.assertEqual(total_b, 136)
        self.assertTrue(final_b.endswith("clip-loop.mp4"))
        self.assertEqual(stitched_b["first"], "/tmp/src.mp4")
        self.assertEqual(stitched_b["crossfade_frames"], 6)
        self.assertEqual(stitched_b["first_frames"], 90)
        # blend temp clip has [ov - blend : -ov] = 90 - 22 - (22 - 6) = 52 frames
        self.assertEqual(exported_b[1][1], 52)

    def test_single_frame_loop_trims_duplicate_final_frame_in_write_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "frame_loop.mp4"
            cont = extend.ContinuationSettings(direction=extend.DIRECTION_LOOP, save_latent=False)
            state = H3RunState()
            state.continuation.settings = cont
            gen = types.SimpleNamespace(
                frames=torch.zeros(22, 3, 16, 16),
                waveform=torch.zeros(2, round(22 / FPS * SAMPLE_RATE)),
                seed=42,
                video_latent=None,
                audio_latent=None,
            )
            req = types.SimpleNamespace(
                width=16, height=16, frames=22, include_audio=True,
                first_frame=True, last_frame=True, mode="fl2va", references=0,
            )
            p = types.SimpleNamespace(
                prompt="gentle breeze", negative_prompt="", steps=8,
                sampler_name="Euler", scheduler="Simple", cfg_scale=1.0,
                sd_model=types.SimpleNamespace(), h3_state=state,
            )
            processed = types.SimpleNamespace(infotexts=["info"], info="info", comments="")
            captured = {}

            def _fake_export(f, a, dst, **_kw):
                captured["frames"] = f
                captured["audio"] = a
                return str(dst)

            fake_shared = types.SimpleNamespace(
                opts=types.SimpleNamespace(h3_ffmpeg_path="", h3_embed_metadata=False, h3_relative_paths=True),
                state=types.SimpleNamespace(interrupted=False, skipped=False),
            )
            fake_modules = types.SimpleNamespace(shared=fake_shared)
            with (
                patch.dict("sys.modules", {"modules": fake_modules, "modules.shared": fake_shared}),
                patch.object(video_export, "video_target", return_value=target),
                patch.object(video_export, "allowed_video_roots", return_value=(Path(tmp),)),
                patch.object(video_export, "export_video", side_effect=_fake_export),
            ):
                video_export._write_video(p, processed, req, gen)

            self.assertEqual(len(captured["frames"]), 21)
            self.assertEqual(
                captured["audio"].shape[1],
                round(22 / FPS * SAMPLE_RATE) - round(1.0 / FPS * SAMPLE_RATE),
            )
            self.assertIn("trimmed duplicate final frame", processed.comments)

    def test_ui_keep_middle_and_trim_loop_button(self):
        class _FakeComp:
            def __init__(self, *args, **kwargs):
                self.args = args
                self.kwargs = kwargs
                self.value = kwargs.get("value")
                self.choices = args[0] if args else kwargs.get("choices")
                self.elem_id = kwargs.get("elem_id")
                self.do_not_save_to_config = False
                self.change_fns = []
                self.click_fns = []

            def change(self, fn=None, inputs=None, outputs=None, **_kw):
                self.change_fns.append((fn, inputs or [], outputs or []))
                return self

            def click(self, fn=None, inputs=None, outputs=None, **_kw):
                self.click_fns.append((fn, inputs or [], outputs or []))
                return self

            def then(self, *_a, **_kw):
                return self

        class _FakeCtx:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        fake_gr = types.SimpleNamespace(
            Column=_FakeCtx, Row=_FakeCtx, Accordion=_FakeCtx,
            Radio=_FakeComp, Checkbox=_FakeComp, Image=_FakeComp,
            File=_FakeComp, Markdown=_FakeComp, Slider=_FakeComp,
            Dropdown=_FakeComp, Textbox=_FakeComp, Button=_FakeComp,
            Video=_FakeComp, State=_FakeComp, Number=_FakeComp,
            update=lambda **kw: dict(kw),
        )

        from forge_h3 import ui_latent_editor

        class _FakePanel(ui_continuation.ContinuationFields):
            def __init__(self):
                self.tab = "txt2img"
                self.is_img2img = False
                self.saved = _FakeComp(value={})
                self.start_frame_meta = _FakeComp(value=False)
                self.end_frame_meta = _FakeComp(value=False)
                self.cont_direction = _FakeComp(value=extend.DIRECTION_FORWARD)
                self.audio = _FakeComp(value=True)
                self.guide_video = _FakeComp(value=None)
                self.guide_audio = _FakeComp(value=None)
                self.soundtrack = _FakeComp(value="Generated")
                self.hires_scale = _FakeComp(value="Off")
                self.hires_source_latent = _FakeComp(value=None)

            def accel_prompt_bar_row(self, _start_hidden):
                pass

        with patch.object(ui_continuation, "gr", fake_gr), patch.object(ui_latent_editor, "gr", fake_gr):
            panel = _FakePanel()
            hidden = []
            panel.continuation_prompt_bar(False, hidden.append)
            panel.continuation_accordion_fields(hidden.append)
            self.assertEqual(len(panel.continuation_inputs), 14)
            self.assertEqual(panel.end_mode.choices, list(extend.END_ANCHOR_CHOICES))
            self.assertIn(ui_continuation.TRIM_MODE_MIDDLE, panel.trim_mode.choices)
            self.assertTrue(panel.trim_loop_btn.do_not_save_to_config)
            self.assertEqual(panel.trim_loop_btn.elem_id, "txt2img_h3_trim_loop")

            panel.bind_continuation(_FakeComp(value=73), {}, lambda _p: True)
            on_mode = panel.trim_mode.change_fns[0][0]
            on_mode_labels = panel.trim_mode.change_fns[-1][0]
            on_loop_click = panel.trim_loop_btn.click_fns[0][0]

            btn_upd, _ = on_mode_labels(ui_continuation.TRIM_MODE_MIDDLE)
            self.assertIn("Selection ±3s", btn_upd["value"])

            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp)
                ckpt = out_dir / "scene.h3full.safetensors"
                extend.save_checkpoint(
                    ckpt, torch.zeros(1, 24, 22, 4, 4), torch.zeros(1, 32, 2, 122),
                    frames=73, width=64, height=64, seed=1, is_full=True,
                )
                res = on_mode(str(ckpt), ui_continuation.TRIM_MODE_MIDDLE, 17, 39)
                self.assertEqual(len(res), 10)
                self.assertTrue(res[0]["visible"])
                self.assertTrue(res[1]["visible"])
                self.assertEqual(res[5]["value"], "Extract & Save")
                self.assertTrue(res[5]["interactive"])

                loop_res = on_loop_click(str(ckpt), ui_continuation.TRIM_MODE_MIDDLE, 17, 39)
                self.assertIn("loaded into Loop", loop_res[0]["value"])
                self.assertEqual(loop_res[1]["value"], extend.ANCHOR_LATENT)
                self.assertTrue(Path(loop_res[2]).is_file())
                self.assertEqual(loop_res[3]["value"], extend.ANCHOR_LOOP)


class LoopFixesRegressionTests(unittest.TestCase):
    def test_video_save_matches_loop_and_loop_upscaled_sidecars(self):
        import sys

        import forge_stubs

        from forge_h3 import video_save

        self.assertEqual(video_save._clip_base_stem(Path("00001-7-clip-loop.mp4")), "00001-7-clip")
        self.assertEqual(video_save._clip_base_stem(Path("00001-7-clip-loop-upscaled.mp4")), "00001-7-clip")
        self.assertEqual(video_save._clip_base_stem(Path("00001-7-clip-upscaled-loop.mp4")), "00001-7-clip")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            t2i_dir = root / "txt2img-videos"
            manual_dir = root / "videos"
            t2i_dir.mkdir(parents=True)

            for variant in ("00001-7-clip-loop.mp4", "00002-7-clip-loop-upscaled.mp4"):
                base = variant.split("-loop")[0]
                mp4 = t2i_dir / variant
                mp4.write_bytes(b"mp4-bytes")
                sidecar = t2i_dir / f"{base}.json"
                sidecar.write_text("{}", encoding="utf-8")
                cont_ckpt = t2i_dir / f"{base}{extend.SUFFIX}"
                full_ckpt = t2i_dir / f"{base}{extend.FULL_SUFFIX}"
                extend.save_checkpoint(
                    cont_ckpt,
                    torch.zeros(1, 24, 7, 4, 4),
                    None,
                    frames=22,
                    width=64,
                    height=64,
                    seed=7,
                    previous_video=variant,
                    direction=extend.DIRECTION_LOOP,
                )
                extend.save_checkpoint(
                    full_ckpt,
                    torch.zeros(1, 24, 12, 4, 4),
                    None,
                    frames=39,
                    width=64,
                    height=64,
                    seed=7,
                    previous_video=variant,
                    is_full=True,
                )
                opts = types.SimpleNamespace(
                    outdir_samples="",
                    outdir_videos=str(manual_dir),
                    use_save_to_dirs_for_ui=False,
                    directories_filename_pattern="[date]",
                    h3_relative_paths=True,
                )
                fake_gr = forge_stubs.module("gradio", update=lambda **kw: {"__update__": True, **kw})
                shared = forge_stubs.module("modules.shared", opts=opts)
                ui_common = forge_stubs.module("modules.ui_common", plaintext_to_html=lambda t: t)
                modules = forge_stubs.module("modules", shared=shared, ui_common=ui_common)
                with patch.dict(
                    sys.modules,
                    {"gradio": fake_gr, "modules": modules, "modules.shared": shared, "modules.ui_common": ui_common},
                ):
                    upd, _ = video_save.save_h3_video_files(
                        {
                            "h3_video_path": str(mp4),
                            "h3_saved_files": [str(mp4), str(sidecar), str(cont_ckpt), str(full_ckpt)],
                        }
                    )
                saved_names = sorted(Path(p).name for p in upd["value"])
                stem = Path(variant).stem
                self.assertEqual(
                    saved_names,
                    sorted(
                        [
                            f"{stem}.mp4",
                            f"{stem}.json",
                            f"{stem}{extend.SUFFIX}",
                            f"{stem}{extend.FULL_SUFFIX}",
                        ]
                    ),
                )

    def test_orphan_reaper_recognizes_loop_variants(self):
        import importlib.util
        import sys

        reaper_path = Path(__file__).resolve().parents[1] / "tools" / "h3_orphan_reaper.py"
        spec = importlib.util.spec_from_file_location("_test_h3_orphan_reaper", reaper_path)
        reaper = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        sys.modules[spec.name] = reaper
        try:
            spec.loader.exec_module(reaper)
        finally:
            sys.modules.pop(spec.name, None)

        self.assertEqual(reaper._clip_base_stem("00001-7-clip-loop"), "00001-7-clip")
        self.assertEqual(reaper._clip_base_stem("00001-7-clip-loop-upscaled"), "00001-7-clip")
        self.assertEqual(reaper._clip_base_stem("00001-7-clip-upscaled-loop"), "00001-7-clip")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp).resolve()
            ckpt = out_dir / f"00001-7-clip{extend.SUFFIX}"
            ckpt.write_bytes(b"ckpt")
            for name in ("00001-7-clip-loop.mp4", "00001-7-clip-loop-upscaled.mp4"):
                mp4 = out_dir / name
                mp4.write_bytes(b"mp4")
                found = reaper.resolve_companion_mp4(ckpt, "", [out_dir])
                self.assertEqual(found, mp4)
                found2, prio = reaper._resolve_sidecar_companion_with_priority(ckpt, "", "", [out_dir])
                self.assertEqual(found2, mp4)
                self.assertEqual(prio, 2)
                mp4.unlink()

    def test_short_slice_loop_wrap_around_crossfade(self):
        n_total = 90
        ov = 22
        blend = 6
        frames = np.full((n_total, 8, 8, 3), 100, dtype=np.uint8)
        frames[:blend] = 200  # head
        frames[n_total - ov : n_total - ov + blend] = 50  # trailing overlap head
        n_samp = round(n_total / FPS * SAMPLE_RATE)
        audio = np.full((2, n_samp), 0.25, dtype=np.float32)
        ov_samp = extend.overlap_audio_samples(ov)
        b_samp = round(blend / FPS * SAMPLE_RATE)
        audio[:, :b_samp] = 0.8
        audio[:, n_samp - ov_samp : n_samp - ov_samp + b_samp] = -0.4

        def _fake_export(f, a, dst, **_kw):
            return str(dst)

        # With crossfade=6: tail overlap head (50) blends into head (200) -> monotonic ramp in [50, 200]
        cont_fade = extend.ContinuationSettings(
            direction=extend.DIRECTION_LOOP,
            continue_from="slice.h3cont.safetensors",
            overlap_frames=ov,
            crossfade_frames=blend,
            stitch_previous=True,
        )
        from forge_h3 import audio_seam

        proc = types.SimpleNamespace(comments="")
        with patch.object(audio_seam, "smart_audio_seam_enabled", return_value=False):
            _, _, exp_f, exp_a, total_f, _ = continuation_runner.export_and_stitch_continuation(
                Path("/tmp/loop.mp4"),
                frames,
                audio,
                cont_fade,
                "",
                ov,
                "",
                lambda: False,
                proc,
                bridge_completed=True,
                ffmpeg="ffmpeg",
                export_video_fn=_fake_export,
                stitch_videos_fn=lambda *_a, **_kw: "bad.mp4",
                source_frames=ov,
            )
        self.assertEqual(total_f, n_total - ov)
        self.assertEqual(len(exp_f), n_total - ov)
        self.assertEqual(exp_a.shape[1], n_samp - ov_samp)
        head_means = [float(exp_f[i].mean()) for i in range(blend)]
        self.assertTrue(all(50.0 < m < 200.0 for m in head_means))
        self.assertEqual(head_means, sorted(head_means))
        self.assertAlmostEqual(float(exp_f[blend].mean()), 100.0)
        # Audio equal-power crossfade moves smoothly from -0.4 toward +0.8
        self.assertLess(float(exp_a[:, 0].mean()), float(exp_a[:, b_samp - 1].mean()))
        self.assertAlmostEqual(float(exp_a[:, b_samp].mean()), 0.25, places=4)

        # With crossfade=0: hard cut preserved
        cont_hard = extend.ContinuationSettings(
            direction=extend.DIRECTION_LOOP,
            continue_from="slice.h3cont.safetensors",
            overlap_frames=ov,
            crossfade_frames=0,
            stitch_previous=True,
        )
        _, _, hard_f, hard_a, hard_total, _ = continuation_runner.export_and_stitch_continuation(
            Path("/tmp/loop_hard.mp4"),
            frames,
            audio,
            cont_hard,
            "",
            ov,
            "",
            lambda: False,
            types.SimpleNamespace(comments=""),
            bridge_completed=True,
            ffmpeg="ffmpeg",
            export_video_fn=_fake_export,
            stitch_videos_fn=lambda *_a, **_kw: "bad.mp4",
            source_frames=ov,
        )
        self.assertEqual(hard_total, n_total - ov)
        self.assertAlmostEqual(float(hard_f[0].mean()), 200.0)
        self.assertAlmostEqual(float(hard_a[:, 0].mean()), 0.8, places=4)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/FFprobe required")
    def test_stitch_loop_videos_real_ffmpeg_audio_and_silent(self):
        import json
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_frames, m_frames, b = 90, 46, 6
            s_frames = np.full((p_frames, 64, 64, 3), 200, dtype=np.uint8)
            b_frames = np.full((b + m_frames + b, 64, 64, 3), 50, dtype=np.uint8)
            s_audio = np.full((2, round(p_frames / FPS * SAMPLE_RATE)), 0.1, dtype=np.float32)
            b_audio = np.full((2, round((b + m_frames + b) / FPS * SAMPLE_RATE)), 0.5, dtype=np.float32)

            s_path = root / "s.mp4"
            b_path = root / "b.mp4"
            out_path = root / "loop.mp4"
            media.export_video(s_frames, s_audio, s_path, fps=FPS)
            media.export_video(b_frames, b_audio, b_path, fps=FPS)
            media.stitch_loop_videos(
                s_path, b_path, out_path, crossfade_frames=b, first_frames=p_frames, bridge_frames=m_frames, fps=FPS
            )
            info = json.loads(
                subprocess.check_output(
                    [shutil.which("ffprobe"), "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(out_path)]
                )
            )
            v_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
            a_stream = next(s for s in info["streams"] if s["codec_type"] == "audio")
            self.assertEqual(int(v_stream["nb_read_frames"]), p_frames + m_frames)
            self.assertAlmostEqual(float(a_stream["duration"]), float(v_stream["duration"]), delta=0.05)

            raw = subprocess.check_output(
                [shutil.which("ffmpeg"), "-v", "error", "-i", str(out_path), "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
            )
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 64, 64, 3)
            self.assertEqual(len(arr), p_frames + m_frames)
            # Wrap-around seam at frames 0..b-1 blends bridge tail (50) -> source head (200)
            wrap_means = [float(arr[i].mean()) for i in range(b)]
            self.assertEqual(wrap_means, sorted(wrap_means))
            self.assertTrue(50.0 < wrap_means[0] < wrap_means[-1] < 200.0)
            # Seam 1 at frames P-b..P-1 blends source tail (200) -> bridge head (50) (FFmpeg xfade starts at t=0 -> 200)
            seam1_means = [float(arr[p_frames - b + i].mean()) for i in range(b)]
            self.assertEqual(seam1_means, sorted(seam1_means, reverse=True))
            self.assertTrue(50.0 < seam1_means[-1] < seam1_means[0] <= 200.0)
            self.assertAlmostEqual(float(arr[p_frames].mean()), 50.0, delta=2.0)

            # Silent variant
            s_sil = root / "s_sil.mp4"
            b_sil = root / "b_sil.mp4"
            out_sil = root / "loop_sil.mp4"
            media.export_video(s_frames, None, s_sil, fps=FPS)
            media.export_video(b_frames, None, b_sil, fps=FPS)
            media.stitch_loop_videos(
                s_sil, b_sil, out_sil, crossfade_frames=b, first_frames=p_frames, bridge_frames=m_frames, fps=FPS
            )
            info_sil = json.loads(
                subprocess.check_output(
                    [shutil.which("ffprobe"), "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(out_sil)]
                )
            )
            self.assertEqual(len(info_sil["streams"]), 1)
            self.assertEqual(int(info_sil["streams"][0]["nb_read_frames"]), p_frames + m_frames)

    def test_two_stage_loop_pins_stage1_and_stage2(self):
        import sys

        from forge_h3 import integration, video_hires, video_hires_refine
        from forge_h3.contracts import GenerationRequest

        # 1. build_refine_pin_mask pins prefix (feathered) and suffix (hard)
        lat = torch.zeros(1, 24, 27, 4, 4)
        mask = video_hires_refine.build_refine_pin_mask(lat, pinned_prefix_lat=7, pinned_suffix_lat=7)
        self.assertIsNotNone(mask)
        self.assertEqual(float(mask[:, :, :4].abs().max()), 0.0)
        self.assertTrue(0.0 < float(mask[:, :, 4].mean()) < 1.0)
        self.assertEqual(float(mask[:, :, 7:-7].min()), 1.0)
        self.assertEqual(float(mask[:, :, -7:].abs().max()), 0.0)
        self.assertIsNone(video_hires_refine.build_refine_pin_mask(lat, 0, 0))
        self.assertIsNone(video_hires_refine.build_refine_pin_mask(lat, 15, 15))

        class _FakeShapes:
            def __init__(self, video, audio):
                self.video = video
                self.audio = audio

            def unpack(self, packed):
                return packed.reshape(self.video), torch.zeros(self.audio, dtype=packed.dtype)

            def pack(self, v, _a):
                return v.reshape(1, 1, -1)

        class _FakeGen:
            def __init__(self, frames, width, height):
                self.shapes = _FakeShapes(
                    video=(1, 24, 27, height // 16, width // 16),
                    audio=(1, 32, 2, 0),
                )
                self.pinned_video = None
                self.video_denoise_mask = None
                self.pinned_audio = None
                self.audio_denoise_mask = None
                self.audio_scale = 1.0

        class _FakeEngine:
            def __init__(self, guides):
                self.first_frame = None
                self.last_frame = None
                self.references = []
                self.guide_latents = list(guides)
                self.generation = None
                self.stage2_hook = None
                self.forge_objects = types.SimpleNamespace(unet=object())

            def set_guide_latents(self, g):
                self.guide_latents = g

            def set_output_size(self, _size):
                pass

            def prepare(self, frames, width, height, _seed):
                self.generation = _FakeGen(frames, width, height)
                return (1, 1, 27 * 24 * (height // 16) * (width // 16))

        class _FakeRNG:
            def __init__(self, shape, *_a, **_kw):
                self.shape = shape

            def next(self):
                return torch.zeros(self.shape)

        import forge_h3.native as _native_mod

        fake_rng = types.SimpleNamespace(ImageRNG=_FakeRNG)
        fake_modules = types.SimpleNamespace(rng=fake_rng)
        fake_patches = types.SimpleNamespace(begin_sampling=lambda: None)

        def _run_two_stage(pin_end_overlap: bool):
            cont = extend.ContinuationSettings(
                direction=extend.DIRECTION_LOOP,
                continue_from="loop.h3cont.safetensors",
                overlap_frames=22,
                pin_end_overlap=pin_end_overlap,
            )
            start_g = {"resolved_frame_index": 0, "latent": torch.full((1, 24, 7, 8, 8), 2.0)}
            end_g = {"resolved_frame_index": 68, "latent": torch.full((1, 24, 7, 8, 8), -3.0)}
            vh = video_hires.VideoHiresSettings(scale=video_hires.SCALE_HALF, steps=2, strength=0.5)
            state = H3RunState()
            req = GenerationRequest(width=128, height=128, frames=90, mode="fl2va", include_audio=False)
            state.request = req
            state.continuation.settings = cont
            state.continuation.tail = [start_g, end_g]
            state.video_hires.settings = vh
            state.video_hires.draft_size = (64, 64)
            state.video_hires.files = ("upscaler.safetensors", None)
            engine = _FakeEngine([start_g, end_g])
            p = types.SimpleNamespace(
                sd_model=engine,
                seeds=[7],
                subseeds=[0],
                subseed_strength=0.0,
                seed_resize_from_h=-1,
                seed_resize_from_w=-1,
                width=128,
                height=128,
                h3_state=state,
                sampler=None,
            )
            with (
                patch.dict(
                    sys.modules,
                    {
                        "modules": fake_modules,
                        "modules.rng": fake_rng,
                        "forge_h3.native.patches": fake_patches,
                    },
                ),
                patch.object(_native_mod, "patches", fake_patches, create=True),
                patch.object(integration.spot_repair, "courtesy_offload_sam3", lambda: None),
                patch.object(integration, "_set_sparse_attention", lambda _p: None),
                patch.object(integration, "_add_control", lambda _p: None),
                patch.object(integration, "_reserve_low_rank", lambda _p: None),
                patch.object(integration, "_reserve_video", lambda _p: None),
                patch.object(integration, "_use_pdmd", lambda _p, _r: None),
                patch.object(integration, "_use_pi_h3", lambda _p, _r: None),
                patch.object(integration, "_use_better_sound", lambda _p, _r: None),
                patch.object(integration, "_note_pdd", lambda _p: None),
                patch.object(integration, "_is_from_latent_decoupled_eligible", lambda *_a: False),
                patch.object(integration, "_configure_run_progress", lambda *_a: None),
                patch.object(integration, "_capture_continuation_sample", lambda _p: None),
            ):
                integration.before_sampling(p, torch.zeros((1, 1, 27 * 24 * 4 * 4)))
            stage1_guides = engine.guide_latents
            stage1_pinned = state.continuation.end_overlap_pinned
            stage1_pinned_video = engine.generation.pinned_video
            stage1_mask = engine.generation.video_denoise_mask

            seen_refine = {}

            def _fake_refine(*_a, **kw):
                seen_refine["guides"] = engine.guide_latents
                seen_refine.update(kw)
                return torch.zeros((1, 1, 27 * 24 * 8 * 8))

            state.captured_sample_call = {"args": (), "kwargs": {"cond": None, "uncond": None, "image_conditioning": None}}
            with (
                patch.object(continuation_runner, "is_interrupted", lambda: False),
                patch.object(video_hires_refine, "_upscale_or_copy", lambda x, *_a: torch.zeros(1, 24, x.shape[2], 8, 8)),
                patch.object(video_hires_refine, "_refine_video_chunked", side_effect=_fake_refine),
                patch.object(video_hires_refine, "_apply_desmear_if_active", lambda v, *_a, **_kw: (v, None)),
            ):
                engine.stage2_hook(engine, torch.zeros((1, 1, 27 * 24 * 4 * 4)))
            return start_g, end_g, stage1_guides, stage1_pinned, stage1_pinned_video, stage1_mask, seen_refine

        # 2. Default (pin_end_overlap=False): BOTH Stage 1 and Stage 2 keep native dual cond guides.
        s0, e0, s1_g0, s1_pin0, s1_pv0, _s1_m0, ref0 = _run_two_stage(False)
        self.assertFalse(s1_pin0)
        self.assertIsNone(s1_pv0)
        self.assertIsInstance(s1_g0, list)
        self.assertEqual(len(s1_g0), 2)
        self.assertEqual(tuple(s1_g0[0]["latent"].shape), (1, 24, 7, 4, 4))
        self.assertEqual(tuple(s1_g0[1]["latent"].shape), (1, 24, 7, 4, 4))
        self.assertEqual(ref0["pinned_prefix_lat"], 0)
        self.assertEqual(ref0["pinned_suffix_lat"], 0)
        self.assertIsInstance(ref0["guides"], list)
        self.assertEqual(len(ref0["guides"]), 2)
        self.assertTrue(torch.allclose(ref0["guides"][0]["latent"], s0["latent"]))
        self.assertTrue(torch.allclose(ref0["guides"][1]["latent"], e0["latent"]))

        # 3. Opt-in (pin_end_overlap=True): keeps start_tail as cond guide, pins end_head in-place.
        s1, e1, s1_g1, s1_pin1, s1_pv1, s1_m1, ref1 = _run_two_stage(True)
        self.assertTrue(s1_pin1)
        self.assertIsInstance(s1_g1, list)
        self.assertEqual(len(s1_g1), 1)
        self.assertEqual(tuple(s1_g1[0]["latent"].shape), (1, 24, 7, 4, 4))
        self.assertIsNotNone(s1_pv1)
        self.assertEqual(tuple(s1_pv1.shape), (1, 24, 27, 4, 4))
        self.assertEqual(float(s1_pv1[:, :, :7].abs().max()), 0.0)
        self.assertTrue(torch.allclose(s1_pv1[:, :, -7:], torch.full((1, 24, 7, 4, 4), -3.0)))
        self.assertEqual(float(s1_m1[:, :, :7].min()), 1.0)
        self.assertEqual(float(s1_m1[:, :, -7:].abs().max()), 0.0)
        self.assertEqual(ref1["pinned_prefix_lat"], 0)
        self.assertEqual(ref1["pinned_suffix_lat"], 7)
        self.assertIsInstance(ref1["guides"], list)
        self.assertEqual(len(ref1["guides"]), 1)
        self.assertTrue(torch.allclose(ref1["guides"][0]["latent"], s1["latent"]))
        self.assertTrue(torch.allclose(ref1["upscaled_video"][:, :, -7:], e1["latent"]))
        self.assertEqual(float(ref1["upscaled_video"][:, :, :-7].abs().max()), 0.0)

    def test_loop_dual_cond_veda_layout_and_stage2_chunk_routing(self):
        from forge_h3 import video_hires_refine
        from forge_h3.native.layout import PackedLayout
        from forge_h3.native.veda.core import h3_layout

        shapes = types.SimpleNamespace(video=(1, 24, 27, 48, 80), audio=(1, 32, 2, 150))
        sv = torch.randn(1, 24, 27, 48, 80)
        sa = torch.randn(1, 32, 2, 150)
        start_tail = extend.slice_tail(sv, sa, 22)
        end_head = extend.slice_head(sv, sa, 22, 90)
        packed = extend.pack_guide_latents_list([start_tail, end_head], shapes)
        layout = PackedLayout(64, shapes.video[2], shapes.video[3], shapes.video[4], shapes.audio[-1], keyframes=packed)
        spec = h3_layout.describe(layout)
        self.assertEqual(len(spec.references), 2)
        self.assertEqual(spec.skipped, ())
        self.assertEqual(spec.references[0].kind, "cond")
        self.assertEqual(spec.references[1].kind, "cond")

        vid_a, vid_b, _ = next(s for s in layout.segments if s[2] == "video")
        conds = [(a, b) for a, b, k in layout.segments if k == "cond"]
        vid_pos = layout.position_ids[vid_a:vid_b]
        f_tokens = (shapes.video[3] // 2) * (shapes.video[4] // 2)
        self.assertLess(float((layout.position_ids[conds[0][0]:conds[0][1]] - vid_pos[:7 * f_tokens]).abs().max()), 1e-12)
        self.assertLess(float((layout.position_ids[conds[1][0]:conds[1][1]] - vid_pos[-7 * f_tokens:]).abs().max()), 1e-12)

        # Stage 2 chunk routing: start_tail -> chunk 0, end_head -> final chunk re-anchored to chunk_frames - overlap
        guides = [start_tail, end_head]
        c0 = video_hires_refine._chunk_guide_latents(guides, idx=0, num_chunks=3, chunk_frames=73, ch_pin=0, ch_suf=0)
        self.assertEqual(len(c0), 1)
        self.assertEqual(c0[0]["resolved_frame_index"], 0)
        c1 = video_hires_refine._chunk_guide_latents(guides, idx=1, num_chunks=3, chunk_frames=73, ch_pin=7, ch_suf=0)
        self.assertIsNone(c1)
        c2 = video_hires_refine._chunk_guide_latents(guides, idx=2, num_chunks=3, chunk_frames=56, ch_pin=7, ch_suf=0)
        self.assertEqual(len(c2), 1)
        self.assertEqual(c2[0]["resolved_frame_index"], 56 - 22)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/FFprobe required")
    def test_stitch_loop_videos_normalizes_mismatch_and_resets_concat_fps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_frames, m_frames, b = 90, 46, 6
            s_frames = np.full((p_frames, 128, 128, 3), 180, dtype=np.uint8)
            b_frames = np.full((b + m_frames + b, 64, 64, 3), 60, dtype=np.uint8)
            s_audio = np.full((1, round(p_frames / FPS * SAMPLE_RATE)), 0.1, dtype=np.float32)
            b_audio = np.full((2, round((b + m_frames + b) / FPS * SAMPLE_RATE)), 0.2, dtype=np.float32)

            s_path = root / "s_big_mono.mp4"
            b_path = root / "b_small_stereo.mp4"
            out_path = root / "loop_norm.mp4"
            media.export_video(s_frames, s_audio, s_path, fps=FPS)
            media.export_video(b_frames, b_audio, b_path, fps=FPS)

            seen_cmds = []
            orig_run = media._run_stitch_command

            def _spy_run(cmd, encoded, *, cancelled):
                seen_cmds.append(list(cmd))
                return orig_run(cmd, encoded, cancelled=cancelled)

            with patch.object(media, "_run_stitch_command", side_effect=_spy_run):
                media.stitch_loop_videos(
                    s_path, b_path, out_path, crossfade_frames=b, first_frames=p_frames + 10, bridge_frames=m_frames, fps=FPS
                )
            self.assertEqual(len(seen_cmds), 1)
            fg_idx = seen_cmds[0].index("-filter_complex") + 1
            fg = seen_cmds[0][fg_idx]
            self.assertIn(f"setpts=PTS-STARTPTS,fps={FPS},trim=", fg)
            self.assertIn(f"setpts=PTS-STARTPTS,fps={FPS}[b_main]", fg)
            self.assertIn(f"setpts=PTS-STARTPTS,fps={FPS}[s_head]", fg)
            self.assertIn(f"concat=n=2:v=1:a=0,fps={FPS}", fg)
            self.assertIn("apad=whole_dur=", fg)
            self.assertIn("atrim=0:", fg)
            self.assertIn("c1=qsin:c2=qsin", fg)
            self.assertIn("curve=qsin", fg)
            self.assertIn("acrossfade=d=0.035000:c1=qsin:c2=qsin", fg)
            self.assertNotIn("-shortest", seen_cmds[0])
            self.assertNotIn("settb=AVTB", fg)
            self.assertIn(f"aformat=sample_fmts=fltp:sample_rates={SAMPLE_RATE}:channel_layouts=stereo", fg)
            self.assertIn("scale=128:128:flags=lanczos", fg)
            info = media.probe_video(out_path)
            self.assertEqual((info.width, info.height), (128, 128))
            self.assertTrue(info.has_audio)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/FFprobe required")
    def test_exact_or_probed_seconds_and_stitch_videos_precision(self):
        self.assertEqual(media._exact_or_probed_seconds(56, 2.33), 56 / float(FPS))
        self.assertEqual(media._exact_or_probed_seconds(175, 7.29), 175 / float(FPS))
        self.assertEqual(media._exact_or_probed_seconds(175, 5.0), 5.0)
        self.assertEqual(media._exact_or_probed_seconds(None, 3.14), 3.14)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_frames, c2_frames, b = 56, 74, 6
            w, h = 256, 64

            def _make_bar(indices):
                arr = np.zeros((len(indices), h, w, 3), dtype=np.uint8)
                for k, fi in enumerate(indices):
                    x = (fi * 2) % (w - 8)
                    arr[k, :, x:x + 4, :] = 255
                return arr

            p1 = root / "p1.mp4"
            p2 = root / "p2.mp4"
            out = root / "stitched.mp4"
            a1 = np.zeros((2, round(p_frames / FPS * SAMPLE_RATE)), dtype=np.float32)
            a2 = np.zeros((2, round(c2_frames / FPS * SAMPLE_RATE)), dtype=np.float32)
            media.export_video(_make_bar(range(0, p_frames)), a1, p1, fps=FPS)
            media.export_video(_make_bar(range(p_frames - b, p_frames - b + c2_frames)), a2, p2, fps=FPS)

            seen_cmds = []
            orig_run = media._run_stitch_command

            def _spy_run(cmd, encoded, *, cancelled):
                seen_cmds.append(list(cmd))
                return orig_run(cmd, encoded, cancelled=cancelled)

            with patch.object(media, "_run_stitch_command", side_effect=_spy_run):
                media.stitch_videos(p1, p2, out, crossfade_frames=b, first_frames=p_frames, fps=FPS)

            self.assertEqual(len(seen_cmds), 1)
            fg = seen_cmds[0][seen_cmds[0].index("-filter_complex") + 1]
            self.assertIn(f"[0:v]setpts=PTS-STARTPTS,fps={FPS}[v0]", fg)
            self.assertIn(f"[1:v]setpts=PTS-STARTPTS,fps={FPS}[v1]", fg)
            self.assertNotIn("settb=AVTB", fg)

            dec = media.read_video(out, w, h, 200)
            self.assertEqual(len(dec), p_frames + c2_frames - b)
            row = dec[:, h // 2, :, 0].astype(float)
            widths = [int((row[t] > 40).sum()) for t in range(p_frames - b - 1, p_frames + 2)]
            peaks = [int(row[t].argmax()) for t in range(p_frames - b - 1, p_frames + 2)]
            deltas = [peaks[i + 1] - peaks[i] for i in range(len(peaks) - 1)]
            self.assertTrue(all(width <= 5 for width in widths), f"ghosting widths: {widths}")
            self.assertEqual(deltas, [2] * len(deltas), f"seam step deltas: {deltas}")

    def test_loop_stitch_fallback_chain_and_cancellation(self):
        from forge_h3.contracts import GenerationCancelled, H3Error

        cont = extend.ContinuationSettings(
            direction=extend.DIRECTION_LOOP,
            continue_from="src.h3cont.safetensors",
            overlap_frames=22,
            crossfade_frames=6,
            stitch_previous=True,
        )
        frames = np.zeros((90, 8, 8, 3), dtype=np.uint8)
        n_samp = round(90 / FPS * SAMPLE_RATE)
        audio = np.zeros((2, n_samp), dtype=np.float32)

        # 1. Dual-seam H3Error -> re-exports single-seam blend_tmp (52f) and falls back to single-seam stitch_videos
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exports = []
            stitches = []

            def _fake_export(f, a, dst, **_kw):
                exports.append((Path(dst).name, len(f), a.shape[1] if a is not None else 0))
                Path(dst).write_bytes(b"mp4")
                return str(dst)

            def _fake_single_stitch(_first, _second, dst, **kw):
                stitches.append(kw.get("crossfade_frames"))
                return str(dst)

            processed = types.SimpleNamespace(comments="")
            with (
                patch.object(media, "stitch_videos", _fake_single_stitch),
                patch.object(media, "stitch_loop_videos", side_effect=H3Error("dual boom")),
            ):
                out_p, final_p, _ef, _ea, total_f, prev_p = continuation_runner.export_and_stitch_continuation(
                    root / "clip.mp4", frames, audio, cont, str(root / "src.mp4"), 90,
                    "", lambda: False, processed, bridge_completed=True,
                    ffmpeg="ffmpeg", export_video_fn=_fake_export, stitch_videos_fn=_fake_single_stitch,
                    source_frames=90,
                )
            self.assertEqual(final_p, str(root / "clip-loop.mp4"))
            self.assertNotEqual(out_p, final_p)
            self.assertEqual(total_f, 136)
            self.assertEqual(prev_p, str(root / "src.mp4"))
            self.assertEqual(stitches, [6])
            # 1st: standalone bridge (46f), 2nd: dual-seam blend (58f), 3rd: single-seam blend (52f)
            self.assertEqual([e[1] for e in exports], [46, 58, 52])
            self.assertIn("falling back to single-seam crossfade stitch", processed.comments)

        # 2. All stitch stages fail -> keeps standalone output_path so latents/metadata still save
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def _fake_export_all(_f, _a, dst, **_kw):
                Path(dst).write_bytes(b"mp4")
                return str(dst)

            def _always_fail_stitch(*_a, **_kw):
                raise H3Error("ffmpeg dead")

            processed_all = types.SimpleNamespace(comments="")
            with (
                patch.object(media, "stitch_videos", _always_fail_stitch),
                patch.object(media, "stitch_loop_videos", side_effect=H3Error("dual dead")),
            ):
                out_p, final_p, _ef, _ea, total_f, prev_p = continuation_runner.export_and_stitch_continuation(
                    root / "clip.mp4", frames, audio, cont, str(root / "src.mp4"), 90,
                    "", lambda: False, processed_all, bridge_completed=True,
                    ffmpeg="ffmpeg", export_video_fn=_fake_export_all, stitch_videos_fn=_always_fail_stitch,
                    source_frames=90,
                )
            self.assertEqual(final_p, out_p)
            self.assertEqual(total_f, 46)
            self.assertEqual(prev_p, "")
            self.assertIn("keeping standalone segment so latents and metadata are still saved", processed_all.comments)

        # 3. GenerationCancelled propagates immediately instead of falling back
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exports_c = []

            def _fake_export_c(_f, _a, dst, **_kw):
                exports_c.append(Path(dst).name)
                Path(dst).write_bytes(b"mp4")
                return str(dst)

            def _never_stitch(*_a, **_kw):
                raise AssertionError("Should not fall back after GenerationCancelled")

            processed_c = types.SimpleNamespace(comments="")
            with (
                patch.object(media, "stitch_videos", _never_stitch),
                patch.object(media, "stitch_loop_videos", side_effect=GenerationCancelled("stop")),
            ):
                with self.assertRaises(GenerationCancelled):
                    continuation_runner.export_and_stitch_continuation(
                        root / "clip.mp4", frames, audio, cont, str(root / "src.mp4"), 90,
                        "", lambda: False, processed_c, bridge_completed=True,
                        ffmpeg="ffmpeg", export_video_fn=_fake_export_c, stitch_videos_fn=_never_stitch,
                        source_frames=90,
                    )
            self.assertEqual(len(exports_c), 2)


class LoopCheckpointGuardTests(unittest.TestCase):
    def _make_latents(self, lat_t=27, h=4, w=4):
        v = torch.zeros((1, 24, lat_t, h, w), dtype=torch.float32)
        frames = extend.pixel_frames(lat_t)
        a_t = round(frames / FPS * extend.AUDIO_LATENTS_PER_SECOND)
        a = torch.zeros((1, 32, 2, a_t), dtype=torch.float32)
        return v, a, frames

    def test_save_full_direction_and_is_loop_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v, a, _frames = self._make_latents(17)
            specs = [extend.window_spec_entry(0, 17, prompt="p", seed=1)]
            full_loop = root / "a.h3full.safetensors"
            extend.save_full_clip_checkpoint(
                full_loop, v, a, width=64, height=64, seed=1,
                window_specs=specs, direction=extend.DIRECTION_LOOP,
            )
            loaded = extend.load_checkpoint(full_loop)
            self.assertEqual(loaded.direction, extend.DIRECTION_LOOP)
            self.assertTrue(extend.is_loop_checkpoint(loaded))
            self.assertTrue(extend.is_loop_checkpoint(extend.inspect_checkpoint(full_loop)))

            # Legacy .h3full saved before direction="loop" was persisted, detected by -loop.mp4 link
            legacy_full = root / "legacy.h3full.safetensors"
            extend.save_full_clip_checkpoint(
                legacy_full, v, a, width=64, height=64, seed=1,
                window_specs=specs, previous_video="clip-loop.mp4",
                direction=extend.DIRECTION_FORWARD,
            )
            legacy_sum = extend.inspect_checkpoint(legacy_full)
            self.assertTrue(extend.is_loop_checkpoint(legacy_sum))

            normal = root / "normal.h3full.safetensors"
            extend.save_full_clip_checkpoint(
                normal, v, a, width=64, height=64, seed=1,
                window_specs=specs, previous_video="clip.mp4",
            )
            self.assertFalse(extend.is_loop_checkpoint(extend.inspect_checkpoint(normal)))
            self.assertFalse(extend.is_loop_checkpoint(None))

    def test_collect_anchor_warnings_for_loop_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v, a, _ = self._make_latents(27)
            loop_cont = root / "l.h3cont.safetensors"
            loop_full = root / "l.h3full.safetensors"
            extend.save_single_window_checkpoint(
                loop_cont, v, a, width=64, height=64, prompt="p", seed=1,
                previous_video="l-loop.mp4", direction=extend.DIRECTION_LOOP,
            )
            extend.save_full_clip_checkpoint(
                loop_full, v, a, width=64, height=64, seed=1,
                window_specs=[extend.window_spec_entry(0, 27, prompt="p", seed=1)],
                previous_video="l-loop.mp4", direction=extend.DIRECTION_LOOP,
            )
            s_cont = extend.inspect_checkpoint(loop_cont)
            s_full = extend.inspect_checkpoint(loop_full)
            cfg = extend.ContinuationSettings(overlap_frames=22)

            def _warns(s_mode, e_mode, s_sum, e_sum, direction):
                return extend._collect_anchor_warnings(
                    s_mode=s_mode, e_mode=e_mode,
                    s_path=(str(s_sum.path) if s_sum else ""),
                    e_path=(str(e_sum.path) if e_sum else ""),
                    start_sum=s_sum, end_sum=e_sum, direction=direction, settings=cfg,
                    f_int=90, w_int=64, h_int=64, include_audio=True, mode="fl2va",
                    is_img2img=False, has_guide=False, has_soundtrack=False,
                )

            w_start_cont = _warns(extend.ANCHOR_LATENT, extend.ANCHOR_NONE, s_cont, None, extend.DIRECTION_FORWARD)
            self.assertTrue(any("saved by a Loop run" in w for w in w_start_cont))

            w_start_full = _warns(extend.ANCHOR_LATENT, extend.ANCHOR_NONE, s_full, None, extend.DIRECTION_FORWARD)
            self.assertTrue(any("saved by a Loop run" in w for w in w_start_full))

            w_end_cont = _warns(extend.ANCHOR_NONE, extend.ANCHOR_LATENT, None, s_cont, extend.DIRECTION_BACKWARD)
            self.assertTrue(any("single-window Loop .h3cont" in w for w in w_end_cont))

            w_end_full = _warns(extend.ANCHOR_NONE, extend.ANCHOR_LATENT, None, s_full, extend.DIRECTION_BACKWARD)
            self.assertFalse(any("Loop" in w for w in w_end_full))

    def test_prepare_continuation_rejects_loop_anchors_appropriately(self):
        from forge_h3.contracts import GenerationRequest, H3Error

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v, a, _ = self._make_latents(27)
            loop_cont = root / "l.h3cont.safetensors"
            legacy_full = root / "legacy.h3full.safetensors"
            normal = root / "ok.h3cont.safetensors"
            extend.save_single_window_checkpoint(
                loop_cont, v, a, width=64, height=64, prompt="p", seed=1,
                previous_video="l-loop.mp4", direction=extend.DIRECTION_LOOP,
            )
            extend.save_full_clip_checkpoint(
                legacy_full, v, a, width=64, height=64, seed=1,
                window_specs=[extend.window_spec_entry(0, 27, prompt="p", seed=1)],
                previous_video="l-loop.mp4", direction=extend.DIRECTION_FORWARD,
            )
            extend.save_single_window_checkpoint(
                normal, v, a, width=64, height=64, prompt="p", seed=1,
                previous_video="ok.mp4", direction=extend.DIRECTION_FORWARD,
            )
            req = GenerationRequest(width=64, height=64, frames=56, output="Video", include_audio=True)

            # Forward from Loop .h3cont -> rejected
            with self.assertRaisesRegex(H3Error, "Cannot continue forward from Loop checkpoint"):
                continuation_runner.prepare_continuation_request(
                    types.SimpleNamespace(prompt="p", all_prompts=["p"]),
                    req, extend.ContinuationSettings(continue_from=str(loop_cont), overlap_frames=22),
                    is_img2img=False, soundtrack=None,
                )
            # Forward from legacy -loop.mp4 .h3full -> rejected
            with self.assertRaisesRegex(H3Error, "Cannot continue forward from Loop checkpoint"):
                continuation_runner.prepare_continuation_request(
                    types.SimpleNamespace(prompt="p", all_prompts=["p"]),
                    req, extend.ContinuationSettings(continue_from=str(legacy_full), overlap_frames=22),
                    is_img2img=False, soundtrack=None,
                )
            # Bridge Start from Loop .h3cont -> rejected
            with self.assertRaisesRegex(H3Error, "Cannot continue forward from Loop checkpoint"):
                continuation_runner.prepare_continuation_request(
                    types.SimpleNamespace(prompt="p", all_prompts=["p"]),
                    req, extend.ContinuationSettings(
                        direction=extend.DIRECTION_BRIDGE,
                        continue_from=str(loop_cont), continue_to=str(normal), overlap_frames=22,
                    ),
                    is_img2img=False, soundtrack=None,
                )
            # Loop Start from Loop .h3cont -> rejected
            with self.assertRaisesRegex(H3Error, "Cannot continue forward from Loop checkpoint"):
                continuation_runner.prepare_continuation_request(
                    types.SimpleNamespace(prompt="p", all_prompts=["p"]),
                    req, extend.ContinuationSettings(
                        direction=extend.DIRECTION_LOOP, continue_from=str(loop_cont), overlap_frames=22,
                    ),
                    is_img2img=False, soundtrack=None,
                )
            # Backward End from Loop .h3cont -> rejected
            with self.assertRaisesRegex(H3Error, "Cannot anchor Backward/Bridge End to Loop .h3cont"):
                continuation_runner.prepare_continuation_request(
                    types.SimpleNamespace(prompt="p", all_prompts=["p"]),
                    req, extend.ContinuationSettings(
                        direction=extend.DIRECTION_BACKWARD, continue_from=str(loop_cont), overlap_frames=22,
                    ),
                    is_img2img=False, soundtrack=None,
                )
            # Backward End from Loop .h3full -> allowed
            continuation_runner.prepare_continuation_request(
                types.SimpleNamespace(prompt="p", all_prompts=["p"]),
                req, extend.ContinuationSettings(
                    direction=extend.DIRECTION_BACKWARD, continue_from=str(legacy_full), overlap_frames=22,
                ),
                is_img2img=False, soundtrack=None,
            )

    def test_trim_and_extract_middle_salvage_loop_full_checkpoint(self):
        from forge_h3.contracts import GenerationRequest, H3Error

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # lat_t=27 -> 90 frames; fake companion -loop.mp4 probed as 68 frames (22f wrap trimmed).
            v, a, _ = self._make_latents(27)
            loop_mp4 = root / "clip-loop.mp4"
            loop_mp4.write_bytes(b"mp4")
            loop_full = root / "clip.h3full.safetensors"
            extend.save_full_clip_checkpoint(
                loop_full, v, a, width=64, height=64, seed=1,
                window_specs=[extend.window_spec_entry(0, 27, prompt="p", seed=1)],
                previous_video=loop_mp4.name, direction=extend.DIRECTION_LOOP,
            )
            fake_info = media.VideoInfo(width=64, height=64, seconds=68 / FPS, has_audio=True)

            with (
                patch.object(media, "probe_video", return_value=fake_info),
                patch.object(media, "trim_video", side_effect=lambda _s, d, *_a, **_kw: Path(d).write_bytes(b"t")),
                patch.object(
                    media, "trim_video_range", side_effect=lambda _s, d, *_a, **_kw: Path(d).write_bytes(b"t")
                ),
            ):
                # 73f > 68f companion -loop.mp4 -> rejected for both trim and extract_middle
                with self.assertRaisesRegex(H3Error, "only 68f"):
                    extend.trim_checkpoint(loop_full, 73, allowed_roots=[root.resolve()])
                with self.assertRaisesRegex(H3Error, "only 68f"):
                    extend.extract_checkpoint_middle(loop_full, 17, 73, allowed_roots=[root.resolve()])

                # 56f <= 68f -> allowed and resets direction to forward so Latent -> None loads cleanly
                trimmed_ckpt, _trimmed_mp4 = extend.trim_checkpoint(loop_full, 56, allowed_roots=[root.resolve()])
                self.assertEqual(extend.inspect_checkpoint(trimmed_ckpt).direction, extend.DIRECTION_FORWARD)
                self.assertFalse(extend.is_loop_checkpoint(extend.inspect_checkpoint(trimmed_ckpt)))

                req = GenerationRequest(width=64, height=64, frames=39, output="Video", include_audio=True)
                continuation_runner.prepare_continuation_request(
                    types.SimpleNamespace(prompt="p", all_prompts=["p"]),
                    req, extend.ContinuationSettings(continue_from=trimmed_ckpt, overlap_frames=22),
                    is_img2img=False, soundtrack=None,
                )

                # Middle slice [17, 56) (length 39f, end 56 <= 68) -> resets direction to forward
                mid_ckpt, _mid_mp4 = extend.extract_checkpoint_middle(
                    loop_full, 17, 56, allowed_roots=[root.resolve()]
                )
                self.assertEqual(extend.inspect_checkpoint(mid_ckpt).direction, extend.DIRECTION_FORWARD)

    def test_finalize_continuation_checkpoints_persists_loop_direction_on_full(self):
        from forge_h3 import video_export
        from forge_h3.contracts import GenerationRequest

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v, a, frames = self._make_latents(17)
            cont_ckpt = root / "out.h3cont.safetensors"
            full_ckpt = root / "out.h3full.safetensors"
            final_mp4 = root / "out-loop.mp4"
            final_mp4.write_bytes(b"mp4")
            p = types.SimpleNamespace(prompt="loop prompt")
            processed = types.SimpleNamespace(comments="")
            req = GenerationRequest(width=64, height=64, frames=frames, output="Video", include_audio=True)
            gen = types.SimpleNamespace(seed=7)
            cont = extend.ContinuationSettings(
                direction=extend.DIRECTION_LOOP, save_latent=True, save_full_latent=True, stitch_previous=True,
            )
            saved_cont, saved_full = video_export._finalize_continuation_checkpoints(
                p=p, processed=processed, request=req, generation=gen,
                continuation=cont, cont_source=None, end_source=None,
                checkpoint_path=cont_ckpt, full_checkpoint_path=full_ckpt,
                final_video_path=str(final_mp4), total_frames=frames,
                saved_window_index=2, stitched_prev=str(root / "src.mp4"), stitched_end="",
                completed_windows=2, last_seed=7,
                last_video_latent=v, last_audio_latent=a,
                full_video_latent=v, full_audio_latent=a,
                full_window_specs=[extend.window_spec_entry(0, 17, prompt="loop prompt", seed=7)],
                relative_paths=True, video_roots=[root.resolve()],
            )
            self.assertEqual(extend.inspect_checkpoint(saved_cont).direction, extend.DIRECTION_LOOP)
            self.assertEqual(extend.inspect_checkpoint(saved_full).direction, extend.DIRECTION_LOOP)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/FFprobe required")
    def test_stitch_loop_videos_handles_nonzero_start_pts_and_short_audio(self):
        import json
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_frames, m_frames, b = 40, 24, 6
            total = p_frames + m_frames
            h, w = 64, 256

            def _mk_bars(indices):
                arr = np.zeros((len(indices), h, w, 3), dtype=np.uint8)
                for i, idx in enumerate(indices):
                    x = (idx % total) * 3 + 8
                    arr[i, :, x : x + 4, :] = 255
                return arr

            raw_s = root / "raw_s.mp4"
            raw_b = root / "raw_b.mp4"
            off_s = root / "off_s.mp4"
            off_b = root / "off_b.mp4"
            out_loop = root / "loop.mp4"

            # Slightly short audio (-60 ms) to verify apad + atrim + -shortest preserves all video frames.
            s_audio = np.zeros((2, round((p_frames / FPS - 0.06) * SAMPLE_RATE)), dtype=np.float32)
            b_audio = np.zeros((2, round(((b + m_frames + b) / FPS - 0.06) * SAMPLE_RATE)), dtype=np.float32)
            media.export_video(_mk_bars(range(0, p_frames)), s_audio, raw_s, fps=FPS)
            media.export_video(_mk_bars(range(p_frames - b, p_frames + m_frames + b)), b_audio, raw_b, fps=FPS)

            # Shift input stream timestamps by +2 frames (0.083333s) to mimic B-frame / edit-list non-zero PTS.
            for src, dst in ((raw_s, off_s), (raw_b, off_b)):
                cmd = [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(src), "-c", "copy", "-output_ts_offset", f"{2.0 / FPS:.6f}", str(dst),
                ]
                res = subprocess.run(cmd, capture_output=True, text=True, check=False)
                self.assertEqual(res.returncode, 0, res.stderr)

            media.stitch_loop_videos(
                off_s, off_b, out_loop, crossfade_frames=b, first_frames=p_frames, bridge_frames=m_frames, fps=FPS
            )

            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(out_loop)],
                capture_output=True, text=True, check=True,
            )
            streams = {s["codec_type"]: s for s in json.loads(probe.stdout)["streams"]}
            self.assertEqual(int(streams["video"]["nb_read_frames"]), total)
            v_dur = float(streams["video"]["duration"])
            a_dur = float(streams["audio"]["duration"])
            self.assertLessEqual(a_dur, v_dur + 1e-3, f"audio ({a_dur}) should not overhang video ({v_dur})")

            # Check wrap seam bar centers: last frame of bridge -> frame 0 of loop moves by +3 px.
            frames_out = media.read_video(out_loop, w, h, total + 10)
            self.assertEqual(len(frames_out), total)
            xs_last = np.where(frames_out[-1][h // 2, :, 0] > 100)[0]
            xs_first = np.where(frames_out[0][h // 2, :, 0] > 100)[0]
            self.assertGreater(len(xs_last), 0)
            self.assertGreater(len(xs_first), 0)
            # Frame total-1 sits at x = (total-1)*3 + 8, frame 0 sits at x = 8.
            self.assertAlmostEqual(float(xs_last.mean()), (total - 1) * 3 + 9.5, delta=1.5)
            self.assertAlmostEqual(float(xs_first.mean()), 9.5, delta=1.5)

    def test_partial_multiclip_checkpoint_loop_warning_and_guard(self):
        from forge_h3.contracts import GenerationRequest, H3Error

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v, a, frames = self._make_latents(17)  # 56f
            partial_cont = root / "partial.h3cont.safetensors"
            full_ckpt = root / "full.h3full.safetensors"
            extend.save_single_window_checkpoint(
                partial_cont, v, a, width=64, height=64, prompt="p", seed=1,
                previous_video="clip-stitched.mp4", total_frames=90, direction=extend.DIRECTION_FORWARD,
            )
            extend.save_full_clip_checkpoint(
                full_ckpt, v, a, width=64, height=64, seed=1,
                window_specs=[extend.window_spec_entry(0, 17, prompt="p", seed=1)],
                previous_video="clip-stitched.mp4", total_frames=90, direction=extend.DIRECTION_FORWARD,
            )
            s_partial = extend.inspect_checkpoint(partial_cont)
            s_full = extend.inspect_checkpoint(full_ckpt)
            self.assertEqual(s_partial.frames, frames)
            self.assertTrue(extend.is_partial_multiclip_checkpoint(s_partial))
            self.assertFalse(extend.is_partial_multiclip_checkpoint(s_full))
            self.assertFalse(extend.is_partial_multiclip_checkpoint(None))

            cfg = extend.ContinuationSettings(direction=extend.DIRECTION_LOOP, overlap_frames=22)
            w_partial = extend._collect_anchor_warnings(
                s_mode=extend.ANCHOR_LATENT, e_mode=extend.ANCHOR_LOOP,
                s_path=str(partial_cont), e_path="",
                start_sum=s_partial, end_sum=None, direction=extend.DIRECTION_LOOP, settings=cfg,
                f_int=56, w_int=64, h_int=64, include_audio=True, mode="fl2va",
                is_img2img=False, has_guide=False, has_soundtrack=False,
            )
            self.assertTrue(any("partial .h3cont" in w for w in w_partial))

            w_full = extend._collect_anchor_warnings(
                s_mode=extend.ANCHOR_LATENT, e_mode=extend.ANCHOR_LOOP,
                s_path=str(full_ckpt), e_path="",
                start_sum=s_full, end_sum=None, direction=extend.DIRECTION_LOOP, settings=cfg,
                f_int=56, w_int=64, h_int=64, include_audio=True, mode="fl2va",
                is_img2img=False, has_guide=False, has_soundtrack=False,
            )
            self.assertFalse(any("partial .h3cont" in w for w in w_full))

            req = GenerationRequest(width=64, height=64, frames=56, output="Video", include_audio=True)
            # Loop + stitch_previous=True on partial .h3cont -> rejected
            with self.assertRaisesRegex(H3Error, "Cannot stitch Loop from partial checkpoint"):
                continuation_runner.prepare_continuation_request(
                    types.SimpleNamespace(prompt="p", all_prompts=["p"]),
                    req,
                    extend.ContinuationSettings(
                        direction=extend.DIRECTION_LOOP, continue_from=str(partial_cont),
                        overlap_frames=22, stitch_previous=True,
                    ),
                    is_img2img=False, soundtrack=None,
                )
            # Loop + stitch_previous=False on partial .h3cont -> allowed
            continuation_runner.prepare_continuation_request(
                types.SimpleNamespace(prompt="p", all_prompts=["p"]),
                req,
                extend.ContinuationSettings(
                    direction=extend.DIRECTION_LOOP, continue_from=str(partial_cont),
                    overlap_frames=22, stitch_previous=False,
                ),
                is_img2img=False, soundtrack=None,
            )
            # Loop + stitch_previous=True on full .h3full -> allowed
            continuation_runner.prepare_continuation_request(
                types.SimpleNamespace(prompt="p", all_prompts=["p"]),
                req,
                extend.ContinuationSettings(
                    direction=extend.DIRECTION_LOOP, continue_from=str(full_ckpt),
                    overlap_frames=22, stitch_previous=True,
                ),
                is_img2img=False, soundtrack=None,
            )

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/FFprobe required")
    def test_stitch_videos_trims_aac_padding_and_preserves_tone_across_chained_seams(self):
        import json
        import subprocess

        def _probe_durations(path: Path) -> tuple[int, float, float]:
            raw = subprocess.check_output(
                [
                    "ffprobe", "-v", "error", "-print_format", "json",
                    "-show_streams", str(path),
                ],
                text=True,
            )
            streams = json.loads(raw)["streams"]
            v = next(s for s in streams if s["codec_type"] == "video")
            a = next(s for s in streams if s["codec_type"] == "audio")
            return int(v["nb_frames"]), float(v["duration"]), float(a["duration"])

        def _decode_pcm(path: Path) -> np.ndarray:
            raw = subprocess.check_output(
                [
                    "ffmpeg", "-v", "error", "-i", str(path),
                    "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(SAMPLE_RATE), "-",
                ]
            )
            return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)

        def _sine_segment(start_frame: int, n_frames: int) -> np.ndarray:
            start_s = round(start_frame / float(FPS) * SAMPLE_RATE)
            n_s = round(n_frames / float(FPS) * SAMPLE_RATE)
            t = (np.arange(start_s, start_s + n_s, dtype=np.float64)) / float(SAMPLE_RATE)
            wave = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
            return np.stack([wave, wave], axis=0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seg_len, b = 56, 6
            frames = np.full((seg_len, 64, 64, 3), 120, dtype=np.uint8)
            seg1 = root / "seg1.mp4"
            seg2 = root / "seg2.mp4"
            seg3 = root / "seg3.mp4"
            s01 = root / "s01.mp4"
            s012 = root / "s012.mp4"
            s012_three = root / "s012_three.mp4"

            media.export_video(frames, _sine_segment(0, seg_len), seg1, fps=FPS)
            media.export_video(frames, _sine_segment(seg_len - b, seg_len), seg2, fps=FPS)
            media.export_video(frames, _sine_segment(2 * (seg_len - b), seg_len), seg3, fps=FPS)

            seen_cmds = []
            orig_run = media._run_stitch_command

            def _spy_run(cmd, encoded, *, cancelled):
                seen_cmds.append(list(cmd))
                return orig_run(cmd, encoded, cancelled=cancelled)

            with patch.object(media, "_run_stitch_command", side_effect=_spy_run):
                media.stitch_videos(seg1, seg2, s01, crossfade_frames=b, first_frames=seg_len, fps=FPS)
                media.stitch_videos(s01, seg3, s012, crossfade_frames=b, first_frames=2 * seg_len - b, fps=FPS)
                media.stitch_three_videos(
                    seg1, seg2, seg3, s012_three,
                    crossfade_first=b, crossfade_second=b,
                    first_frames=seg_len, middle_frames=seg_len, fps=FPS,
                )

            self.assertEqual(len(seen_cmds), 3)
            fg1 = seen_cmds[0][seen_cmds[0].index("-filter_complex") + 1]
            fg2 = seen_cmds[1][seen_cmds[1].index("-filter_complex") + 1]
            fg3 = seen_cmds[2][seen_cmds[2].index("-filter_complex") + 1]
            for fg in (fg1, fg2):
                self.assertIn("atrim=start=0:end=", fg)
                self.assertIn("atrim=start=0.107500", fg)
                self.assertIn("acrossfade=d=0.035000:c1=qsin:c2=qsin", fg)
            self.assertIn("atrim=start=0:end=", fg3)
            self.assertIn("atrim=start=0.107500:end=", fg3)
            self.assertIn("atrim=start=0.107500,asetpts=PTS-STARTPTS[a2]", fg3)
            self.assertEqual(fg3.count("acrossfade=d=0.035000:c1=qsin:c2=qsin"), 2)

            nb1, vd1, ad1 = _probe_durations(s01)
            nb2, vd2, ad2 = _probe_durations(s012)
            nb3, vd3, ad3 = _probe_durations(s012_three)
            self.assertEqual(nb1, 2 * seg_len - b)
            self.assertEqual(nb2, 3 * seg_len - 2 * b)
            self.assertEqual(nb3, 3 * seg_len - 2 * b)
            self.assertLess(abs(ad1 - vd1), 0.05)
            self.assertLess(abs(ad2 - vd2), 0.05)
            self.assertLess(abs(ad3 - vd3), 0.05)

            # Check RMS envelope across the full 250 ms visual overlap (including midpoint 35 ms audio crossfade).
            for out_path in (s012, s012_three):
                pcm = _decode_pcm(out_path)[:, 0]
                win = int(0.01 * SAMPLE_RATE)  # 10 ms window
                steady_rms = float(np.sqrt(np.mean(pcm[SAMPLE_RATE // 2 : SAMPLE_RATE] ** 2)))
                for seam_frame in (seg_len, 2 * seg_len - b):
                    center = round(seam_frame / float(FPS) * SAMPLE_RATE)
                    start = max(0, center - int(0.28 * SAMPLE_RATE))
                    end = min(len(pcm), center + int(0.06 * SAMPLE_RATE))
                    region = pcm[start:end]
                    rms_vals = [
                        float(np.sqrt(np.mean(region[i : i + win] ** 2)))
                        for i in range(0, len(region) - win + 1, win // 2)
                    ]
                    self.assertGreaterEqual(
                        min(rms_vals),
                        0.75 * steady_rms,
                        f"{out_path.name} seam at frame {seam_frame} dipped: min={min(rms_vals):.4f} steady={steady_rms:.4f}",
                    )


if __name__ == "__main__":
    unittest.main()
