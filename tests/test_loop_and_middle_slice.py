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
        # Start=None, End=Loop => warns
        direction, status, _plan = extend.evaluate_anchors(
            start_mode=extend.ANCHOR_NONE,
            end_mode=extend.ANCHOR_LOOP,
            frames=90,
            mode="fl2va",
        )
        self.assertEqual(direction, extend.DIRECTION_LOOP)
        self.assertIn("Select a Start frame", status)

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

        with self.assertRaises(H3Error):
            req_no_img = types.SimpleNamespace(output="Video", frames=90, mode="fl2va", first_frame=False, last_frame=False)
            extend.validate_request(frame_loop, req_no_img, is_img2img=False, has_guide=False)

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
        settings = extend.ContinuationSettings(
            direction=extend.DIRECTION_LOOP, continue_from="s.safetensors", overlap_frames=22, pin_end_overlap=False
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
        start_v = torch.full((1, 24, 7, 4, 4), 1.5)
        end_v = torch.full((1, 24, 7, 4, 4), -2.5)
        start_a = torch.full((1, 32, 2, 37), 0.75)
        end_a = torch.full((1, 32, 2, 37), -0.5)

        ok = sampling_setup.apply_end_overlap_pin(
            p,
            engine,
            settings,
            {"latent": end_v, "audio_latent": end_a},
            start_guide={"latent": start_v, "audio_latent": start_a},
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


if __name__ == "__main__":
    unittest.main()
