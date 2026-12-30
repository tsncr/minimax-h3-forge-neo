"""CPU unit tests for latent trimming, arbitrary frame_index preview, and media.trim_video."""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

try:
    from safetensors.torch import save_file
except ImportError:
    save_file = None


def _load_extend():
    if "comfy_kitchen" not in sys.modules:
        sys.modules["comfy_kitchen"] = types.ModuleType("comfy_kitchen")
    from forge_h3 import extend

    return extend


@unittest.skipIf(torch is None or save_file is None, "needs torch and safetensors")
class TrimLatentTests(unittest.TestCase):
    def setUp(self):
        self.extend = _load_extend()

    def test_valid_trim_frame_counts(self):
        vf = self.extend.valid_trim_frame_counts
        self.assertEqual(vf(22), [])
        self.assertEqual(vf(39), [22])
        self.assertEqual(vf(56), [22, 39])
        self.assertEqual(vf(73), [22, 39, 56])
        self.assertEqual(vf(107), [22, 39, 56, 73, 90])
        self.assertEqual(vf(124), [22, 39, 56, 73, 90, 107])

    def test_trim_single_window_h3cont_and_collision_suffix(self):
        ext = self.extend
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "outputs"
            out_dir.mkdir()
            src = out_dir / "clip.h3cont.safetensors"
            video = torch.arange(1 * 24 * 32 * 4 * 4, dtype=torch.float32).reshape(1, 24, 32, 4, 4)
            audio = torch.arange(1 * 32 * 2 * 178, dtype=torch.float32).reshape(1, 32, 2, 178)
            ext.save_single_window_checkpoint(
                src,
                video,
                audio,
                width=64,
                height=64,
                prompt="hero running <lora:style:0.8>",
                seed=42,
                frames=107,
            )

            trimmed_path, trimmed_mp4 = ext.trim_checkpoint(src, 56, allowed_roots=(out_dir,))
            self.assertEqual(trimmed_mp4, "")
            self.assertTrue(trimmed_path.endswith("clip_trim56f.h3cont.safetensors"))
            self.assertEqual(Path(trimmed_path).parent, out_dir.resolve())

            loaded = ext.load_checkpoint(trimmed_path)
            self.assertEqual(loaded.frames, 56)
            self.assertFalse(loaded.is_full)
            self.assertEqual(tuple(loaded.video_latent.shape), (1, 24, 17, 4, 4))
            self.assertTrue(torch.equal(loaded.video_latent, video[:, :, :17]))
            expected_aud_t = round(56 / 24.0 * 40)
            self.assertEqual(tuple(loaded.audio_latent.shape), (1, 32, 2, expected_aud_t))
            self.assertTrue(torch.equal(loaded.audio_latent, audio[:, :, :, :expected_aud_t]))
            self.assertEqual(len(loaded.window_specs), 1)
            self.assertEqual(loaded.window_specs[0]["start_lat"], 0)
            self.assertEqual(loaded.window_specs[0]["end_lat"], 17)
            self.assertEqual(loaded.window_specs[0]["frames"], 56)
            self.assertIn("<lora:style:0.8>", loaded.window_specs[0]["prompt"])
            self.assertEqual(loaded.window_specs[0]["seed"], 42)

            # Repeat trim must not overwrite previous file.
            trimmed_path2, _ = ext.trim_checkpoint(src, 56, allowed_roots=(out_dir,))
            self.assertTrue(trimmed_path2.endswith("clip_trim56f_2.h3cont.safetensors"))
            self.assertNotEqual(trimmed_path, trimmed_path2)

            # Invalid grid and >= total frames must raise H3Error.
            with self.assertRaises(ext.H3Error):
                ext.trim_checkpoint(src, 50, allowed_roots=(out_dir,))
            with self.assertRaises(ext.H3Error):
                ext.trim_checkpoint(src, 107, allowed_roots=(out_dir,))

    def test_trim_multi_window_h3full_clamps_specs_and_avoids_temp_dir(self):
        ext = self.extend
        with tempfile.TemporaryDirectory() as tmp:
            temp_upload_dir = Path(tmp) / "gradio_tmp"
            real_out_dir = Path(tmp) / "real_outputs"
            temp_upload_dir.mkdir()
            real_out_dir.mkdir()
            src = temp_upload_dir / "movie.h3full.safetensors"
            # 124f = 37 latents across 2 overlapping phase-aligned window specs: [0, 22) and [15, 37)
            video = torch.randn(1, 24, 37, 4, 4)
            specs = [
                ext.window_spec_entry(0, 22, overlap_frames=0, prompt="beat one", seed=1),
                ext.window_spec_entry(15, 37, overlap_frames=22, prompt="beat two", seed=2),
            ]
            ext.save_full_clip_checkpoint(
                src, video, None, width=64, height=64, seed=1, window_specs=specs
            )

            # Trim to 90f (27 latents): window 1 untouched, window 2 clamped to [15, 27).
            out_path, _ = ext.trim_checkpoint(src, 90, allowed_roots=(real_out_dir,))
            self.assertEqual(Path(out_path).parent, real_out_dir.resolve())
            self.assertTrue(out_path.endswith("movie_trim90f.h3full.safetensors"))
            loaded = ext.load_checkpoint(out_path)
            self.assertTrue(loaded.is_full)
            self.assertEqual(loaded.frames, 90)
            self.assertEqual(tuple(loaded.video_latent.shape), (1, 24, 27, 4, 4))
            self.assertEqual(len(loaded.window_specs), 2)
            self.assertEqual(loaded.window_specs[0]["end_lat"], 22)
            self.assertEqual(loaded.window_specs[1]["start_lat"], 15)
            self.assertEqual(loaded.window_specs[1]["end_lat"], 27)
            self.assertEqual(loaded.window_specs[1]["overlap_frames"], 22)
            self.assertEqual(loaded.window_specs[1]["prompt"], "beat two")

            # Trim to 56f (17 latents): zero-progress [15, 17) tail dropped completely.
            out_short, _ = ext.trim_checkpoint(src, 56, allowed_roots=(real_out_dir,))
            loaded_short = ext.load_checkpoint(out_short)
            self.assertEqual(len(loaded_short.window_specs), 1)
            self.assertEqual(loaded_short.window_specs[0]["end_lat"], 17)
            self.assertEqual(loaded_short.window_specs[0]["prompt"], "beat one")

    def test_extract_latent_preview_frame_arbitrary_index_taeh3_fallback(self):
        ext = self.extend
        from forge_h3.native import taeh3

        torch.manual_seed(0)
        decoder = taeh3.video_decoder().eval().requires_grad_(False)
        for p in decoder.parameters():
            torch.nn.init.normal_(p, std=0.05)

        with tempfile.TemporaryDirectory() as tmp:
            taesd_dir = Path(tmp) / "taesd"
            taesd_dir.mkdir()
            save_file(
                {f"decoder.{k}": v.half() for k, v in decoder.state_dict().items()},
                taesd_dir / taeh3.FILE_NAME,
            )
            ckpt = Path(tmp) / "clip.h3cont.safetensors"
            video = torch.randn(1, 24, 12, 2, 2)  # 39f
            ext.save_single_window_checkpoint(ckpt, video, None, width=32, height=32, prompt="p", seed=1, frames=39)

            img = ext.extract_latent_preview_frame(ckpt, frame_index=21, taesd_folder=str(taesd_dir))
            self.assertIsNotNone(img)
            self.assertEqual(img.size, (32, 32))

    def test_media_trim_video_command_for_audio_and_silent_and_48fps(self):
        from forge_h3 import media

        seen_cmds: list[list[str]] = []

        def fake_run(cmd, **_kwargs):
            seen_cmds.append(cmd)
            Path(cmd[-1]).write_bytes(b"mp4")
            return types.SimpleNamespace(returncode=0, stderr=b"")

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.mp4"
            dst = Path(tmp) / "dst.mp4"
            src.write_bytes(b"src")

            with (
                patch.object(media, "find_ffmpeg", return_value="ffmpeg"),
                patch.object(
                    media,
                    "probe_video",
                    return_value=media.VideoInfo(width=640, height=480, seconds=4.0, has_audio=True),
                ),
                patch.object(media, "_report", return_value="Stream #0:0: Video: h264, 48 fps"),
                patch.object(media.subprocess, "run", side_effect=fake_run),
            ):
                media.trim_video(src, dst, 56)
                self.assertTrue(dst.is_file())
                cmd = seen_cmds[-1]
                self.assertIn("-frames:v", cmd)
                self.assertEqual(cmd[cmd.index("-frames:v") + 1], "112")
                self.assertIn("-af", cmd)
                self.assertIn("atrim=end=2.333333", cmd[cmd.index("-af") + 1])

            with (
                patch.object(media, "find_ffmpeg", return_value="ffmpeg"),
                patch.object(
                    media,
                    "probe_video",
                    return_value=media.VideoInfo(width=640, height=480, seconds=4.0, has_audio=False),
                ),
                patch.object(media, "_report", return_value="Stream #0:0: Video: h264, 24 fps"),
                patch.object(media.subprocess, "run", side_effect=fake_run),
            ):
                media.trim_video(src, dst, 56)
                cmd = seen_cmds[-1]
                self.assertEqual(cmd[cmd.index("-frames:v") + 1], "56")
                self.assertIn("-an", cmd)

    def test_media_trim_video_range_validation_and_filtergraphs(self):
        from forge_h3 import media

        seen_cmds: list[list[str]] = []

        def fake_run(cmd, **_kwargs):
            seen_cmds.append(cmd)
            Path(cmd[-1]).write_bytes(b"mp4")
            return types.SimpleNamespace(returncode=0, stderr=b"")

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.mp4"
            dst = Path(tmp) / "dst.mp4"
            src.write_bytes(b"src")

            # Validation errors.
            with self.assertRaises(self.extend.H3Error):
                media.trim_video_range(src, dst, start_frame=-1)
            with self.assertRaises(self.extend.H3Error):
                media.trim_video_range(src, dst, start_frame=22, end_frame=22)
            with self.assertRaises(self.extend.H3Error):
                media.trim_video_range(src, dst, start_frame=34, end_frame=17)
            with self.assertRaises(self.extend.H3Error):
                media.trim_video_range(Path(tmp) / "missing.mp4", dst, start_frame=0, end_frame=22)

            # 24 fps bounded range [17, 56) with audio.
            with (
                patch.object(media, "find_ffmpeg", return_value="ffmpeg"),
                patch.object(
                    media,
                    "probe_video",
                    return_value=media.VideoInfo(width=640, height=480, seconds=4.0, has_audio=True),
                ),
                patch.object(media, "_report", return_value="Stream #0:0: Video: h264, 24 fps"),
                patch.object(media.subprocess, "run", side_effect=fake_run),
            ):
                media.trim_video_range(src, dst, 17, 56)
                cmd = seen_cmds[-1]
                self.assertEqual(cmd[cmd.index("-vf") + 1], "trim=start_frame=17:end_frame=56,setpts=PTS-STARTPTS")
                af = cmd[cmd.index("-af") + 1]
                self.assertIn(f"atrim=start={17 / 24.0:.6f}:end={56 / 24.0:.6f}", af)
                self.assertIn("asetpts=PTS-STARTPTS", af)

            # 48 fps open-ended tail [34, None) with audio.
            with (
                patch.object(media, "find_ffmpeg", return_value="ffmpeg"),
                patch.object(
                    media,
                    "probe_video",
                    return_value=media.VideoInfo(width=640, height=480, seconds=4.0, has_audio=True),
                ),
                patch.object(media, "_report", return_value="Stream #0:0: Video: h264, 48 fps"),
                patch.object(media.subprocess, "run", side_effect=fake_run),
            ):
                media.trim_video_range(src, dst, 34, None)
                cmd = seen_cmds[-1]
                self.assertEqual(cmd[cmd.index("-vf") + 1], "trim=start_frame=68,setpts=PTS-STARTPTS")
                af = cmd[cmd.index("-af") + 1]
                self.assertEqual(af, f"atrim=start={34 / 24.0:.6f},asetpts=PTS-STARTPTS")

            # Silent clip uses -an.
            with (
                patch.object(media, "find_ffmpeg", return_value="ffmpeg"),
                patch.object(
                    media,
                    "probe_video",
                    return_value=media.VideoInfo(width=640, height=480, seconds=4.0, has_audio=False),
                ),
                patch.object(media, "_report", return_value="Stream #0:0: Video: h264, 24 fps"),
                patch.object(media.subprocess, "run", side_effect=fake_run),
            ):
                media.trim_video_range(src, dst, 17, None)
                cmd = seen_cmds[-1]
                self.assertIn("-an", cmd)
                self.assertNotIn("-af", cmd)

            # Failure raises H3Error cleanly.
            with (
                patch.object(media, "find_ffmpeg", return_value="ffmpeg"),
                patch.object(
                    media,
                    "probe_video",
                    return_value=media.VideoInfo(width=640, height=480, seconds=4.0, has_audio=False),
                ),
                patch.object(media, "_report", return_value="Stream #0:0: Video: h264, 24 fps"),
                patch.object(
                    media.subprocess,
                    "run",
                    return_value=types.SimpleNamespace(returncode=1, stderr=b"boom"),
                ),
            ):
                with self.assertRaises(self.extend.H3Error):
                    media.trim_video_range(src, dst, 17, None)

    def test_valid_front_trim_starts(self):
        vf = self.extend.valid_front_trim_starts
        self.assertEqual(vf(22), [])
        self.assertEqual(vf(39), [17])
        self.assertEqual(vf(56), [17, 34])
        self.assertEqual(vf(73), [17, 34, 51])
        self.assertEqual(vf(107), [17, 34, 51, 68, 85])
        self.assertEqual(vf(141), [17, 34, 51, 68, 85, 102, 119])
        # Non-grid and invalid lengths return empty list safely.
        for bad in (-5, 0, 10, 50, 60, 100):
            self.assertEqual(vf(bad), [], f"expected [] for non-grid total_frames={bad}")

    def test_trim_checkpoint_tail_phase_audio_specs_prefix_and_privacy(self):
        ext = self.extend
        from forge_h3 import media

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "outputs"
            out_dir.mkdir()
            # 107f = 32 latents across 2 overlapping phase-aligned windows: [0, 22) and [15, 32).
            src = out_dir / "stitched.h3cont.safetensors"
            companion = out_dir / "stitched.mp4"
            companion.write_bytes(b"mp4")
            video = torch.arange(1 * 24 * 32 * 4 * 4, dtype=torch.float32).reshape(1, 24, 32, 4, 4)
            audio = torch.arange(1 * 32 * 2 * 178, dtype=torch.float32).reshape(1, 32, 2, 178)
            specs = [
                ext.window_spec_entry(0, 22, overlap_frames=0, prompt="win one", seed=1),
                ext.window_spec_entry(15, 32, overlap_frames=22, prompt="win two", seed=2),
            ]
            # Simulate stitched forward .h3cont where companion MP4 has 51 prefix frames before the 107f tail.
            ext.save_checkpoint(
                src,
                video,
                audio,
                frames=107,
                width=64,
                height=64,
                seed=2,
                previous_video=companion.name,
                window_index=1,
                total_frames=158,
                is_full=False,
                window_specs=specs,
                direction=ext.DIRECTION_FORWARD,
            )

            seen_range_calls: list[tuple[int, int | None]] = []

            def fake_trim_range(src_vid, dst_vid, start_frame, end_frame=None, **_kwargs):
                seen_range_calls.append((start_frame, end_frame))
                Path(dst_vid).write_bytes(b"trimmed")
                return Path(dst_vid)

            with patch.object(media, "trim_video_range", side_effect=fake_trim_range):
                tail_path, tail_mp4 = ext.trim_checkpoint_tail(
                    src, 34, allowed_roots=(out_dir,), relative_paths=True
                )

            # Prefix is 158 - 107 = 51 -> mp4_start = 51 + 34 = 85.
            self.assertEqual(seen_range_calls, [(85, None)])
            self.assertTrue(tail_path.endswith("stitched_tail73f.h3cont.safetensors"))
            self.assertTrue(tail_mp4.endswith("stitched_tail73f.mp4"))

            loaded = ext.load_checkpoint(tail_path)
            self.assertEqual(loaded.frames, 73)
            self.assertEqual(loaded.total_frames, 73)
            self.assertEqual(loaded.previous_video, Path(tail_mp4).name)
            self.assertNotIn(str(out_dir), loaded.previous_video)
            self.assertEqual(tuple(loaded.video_latent.shape), (1, 24, 22, 4, 4))
            self.assertTrue(torch.equal(loaded.video_latent, video[:, :, 10:]))

            keep_aud = round(73 / 24.0 * 40)
            drop_aud = max(0, min(round(34 / 24.0 * 40), audio.shape[-1] - keep_aud))
            self.assertGreaterEqual(loaded.audio_latent.shape[-1], keep_aud)
            self.assertTrue(torch.equal(loaded.audio_latent, audio[:, :, :, drop_aud:]))

            # window_specs shifted left by 10: [0, 22)->[0, 12) overlap=0; [15, 32)->[5, 22) overlap=22.
            self.assertEqual(len(loaded.window_specs), 2)
            self.assertEqual(loaded.window_specs[0]["start_lat"], 0)
            self.assertEqual(loaded.window_specs[0]["end_lat"], 12)
            self.assertEqual(loaded.window_specs[0]["overlap_frames"], 0)
            self.assertEqual(loaded.window_specs[1]["start_lat"], 5)
            self.assertEqual(loaded.window_specs[1]["end_lat"], 22)
            self.assertEqual(loaded.window_specs[1]["overlap_frames"], 22)

            # Causal phase alignment verified against BOTH slice_tail and slice_head!
            t_slice = ext.slice_tail(loaded.video_latent, loaded.audio_latent, 22)
            h_slice = ext.slice_head(loaded.video_latent, loaded.audio_latent, 22, 56)
            self.assertEqual(tuple(t_slice["latent"].shape), (1, 24, 7, 4, 4))
            self.assertEqual(tuple(h_slice["latent"].shape), (1, 24, 7, 4, 4))

            # Drop 68f -> 20 latents: subsumed [0, 2) stub dropped, window 2 clipped at [0, 12).
            with patch.object(media, "trim_video_range", side_effect=fake_trim_range):
                tail2, _ = ext.trim_checkpoint_tail(src, 68, allowed_roots=(out_dir,), relative_paths=True)
            loaded2 = ext.load_checkpoint(tail2)
            self.assertEqual(loaded2.frames, 39)
            self.assertEqual(len(loaded2.window_specs), 1)
            self.assertEqual(loaded2.window_specs[0]["start_lat"], 0)
            self.assertEqual(loaded2.window_specs[0]["end_lat"], 12)
            self.assertEqual(loaded2.window_specs[0]["overlap_frames"], 0)
            self.assertEqual(loaded2.window_specs[0]["prompt"], "win two")

            # Collision avoidance creates _tail73f_2.
            with patch.object(media, "trim_video_range", side_effect=fake_trim_range):
                tail_dup, _ = ext.trim_checkpoint_tail(src, 34, allowed_roots=(out_dir,), relative_paths=True)
            self.assertTrue(tail_dup.endswith("stitched_tail73f_2.h3cont.safetensors"))

            # Soft fallback when companion MP4 trimming fails.
            with patch.object(media, "trim_video_range", side_effect=ext.H3Error("ffmpeg down")):
                tail_nomp4, mp4_nomp4 = ext.trim_checkpoint_tail(src, 51, allowed_roots=(out_dir,))
            self.assertEqual(mp4_nomp4, "")
            self.assertEqual(ext.load_checkpoint(tail_nomp4).previous_video, "")

            # Invalid start frames rejected.
            with self.assertRaises(ext.H3Error):
                ext.trim_checkpoint_tail(src, 22, allowed_roots=(out_dir,))
            with self.assertRaises(ext.H3Error):
                ext.trim_checkpoint_tail(src, 102, allowed_roots=(out_dir,))

            # Full clip (.h3full) has prefix=0 -> mp4_start == start_frame.
            full_src = out_dir / "full.h3full.safetensors"
            full_mp4 = out_dir / "full.mp4"
            full_mp4.write_bytes(b"mp4")
            ext.save_full_clip_checkpoint(
                full_src,
                video,
                audio,
                width=64,
                height=64,
                seed=7,
                window_specs=specs,
                previous_video=full_mp4.name,
            )
            seen_range_calls.clear()
            with patch.object(media, "trim_video_range", side_effect=fake_trim_range):
                full_tail, _ = ext.trim_checkpoint_tail(full_src, 17, allowed_roots=(out_dir,))
            self.assertEqual(seen_range_calls, [(17, None)])
            self.assertTrue(full_tail.endswith("full_tail90f.h3full.safetensors"))

    def test_excise_checkpoint_middle_bridge_compatibility_and_validation(self):
        ext = self.extend
        from forge_h3 import media

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "outputs"
            out_dir.mkdir()

            def fake_trim_head(src_vid, dst_vid, keep_frames, **_kwargs):
                Path(dst_vid).write_bytes(f"head:{keep_frames}".encode())
                return Path(dst_vid)

            def fake_trim_range(src_vid, dst_vid, start_frame, end_frame=None, **_kwargs):
                Path(dst_vid).write_bytes(f"tail:{start_frame}:{end_frame}".encode())
                return Path(dst_vid)

            # Too short (39f) must fail cleanly.
            short_ckpt = out_dir / "short.h3cont.safetensors"
            ext.save_single_window_checkpoint(
                short_ckpt,
                torch.randn(1, 24, 12, 4, 4),
                None,
                width=64,
                height=64,
                prompt="short",
                frames=39,
            )
            with self.assertRaises(ext.H3Error):
                ext.excise_checkpoint_middle(short_ckpt, 22, 17, allowed_roots=(out_dir,))

            # Test Bridge splice compatibility across 56f, 73f, 107f, 141f.
            cases = [
                (56, 22, 34),
                (73, 22, 34),
                (107, 39, 68),
                (141, 56, 85),
            ]
            for total_f, cut_s, cut_e in cases:
                lat_t = ext.latent_frames(total_f)
                aud_t = round(total_f / 24.0 * 40)
                ckpt = out_dir / f"clip_{total_f}.h3full.safetensors"
                mp4 = out_dir / f"clip_{total_f}.mp4"
                mp4.write_bytes(b"mp4")
                video = torch.randn(1, 24, lat_t, 4, 4)
                audio = torch.randn(1, 32, 2, aud_t)
                ext.save_full_clip_checkpoint(
                    ckpt,
                    video,
                    audio,
                    width=64,
                    height=64,
                    seed=1,
                    window_specs=[ext.window_spec_entry(0, lat_t, prompt="scene", seed=1)],
                    previous_video=mp4.name,
                )
                with (
                    patch.object(media, "trim_video", side_effect=fake_trim_head),
                    patch.object(media, "trim_video_range", side_effect=fake_trim_range),
                ):
                    (left_ckpt, left_mp4), (right_ckpt, right_mp4) = ext.excise_checkpoint_middle(
                        ckpt, cut_s, cut_e, allowed_roots=(out_dir,), relative_paths=True
                    )
                self.assertIn(f"_left{cut_s}f", Path(left_ckpt).name)
                self.assertIn(f"_right{total_f - cut_e}f", Path(right_ckpt).name)
                left_state = ext.load_checkpoint(left_ckpt)
                right_state = ext.load_checkpoint(right_ckpt)
                self.assertEqual(left_state.frames, cut_s)
                self.assertEqual(right_state.frames, total_f - cut_e)
                self.assertEqual(left_state.previous_video, Path(left_mp4).name)
                self.assertEqual(right_state.previous_video, Path(right_mp4).name)
                self.assertNotIn(str(out_dir), left_state.previous_video)
                self.assertNotIn(str(out_dir), right_state.previous_video)

                # Both pieces must be directly usable in Bridge mode (slice_tail + slice_head).
                start_guide = ext.slice_tail(left_state.video_latent, left_state.audio_latent, 22)
                end_guide = ext.slice_head(right_state.video_latent, right_state.audio_latent, 22, 56)
                self.assertEqual(start_guide["resolved_frame_index"], 0)
                self.assertEqual(end_guide["resolved_frame_index"], 34)

            # Invalid/overlapping bounds rejected on 107f clip.
            clip107 = out_dir / "clip_107.h3full.safetensors"
            with self.assertRaises(ext.H3Error):
                ext.excise_checkpoint_middle(clip107, 39, 34, allowed_roots=(out_dir,))
            with self.assertRaises(ext.H3Error):
                ext.excise_checkpoint_middle(clip107, 50, 68, allowed_roots=(out_dir,))
            with self.assertRaises(ext.H3Error):
                ext.excise_checkpoint_middle(clip107, 22, 50, allowed_roots=(out_dir,))

    def test_extract_trim_filmstrip_taeh3_mp4_cap_and_fallbacks(self):
        ext = self.extend
        from PIL import Image

        from forge_h3 import media
        from forge_h3.native import taeh3

        torch.manual_seed(0)
        decoder = taeh3.video_decoder().eval().requires_grad_(False)
        for p in decoder.parameters():
            torch.nn.init.normal_(p, std=0.05)

        with tempfile.TemporaryDirectory() as tmp:
            taesd_dir = Path(tmp) / "taesd"
            taesd_dir.mkdir()
            save_file(
                {f"decoder.{k}": v.half() for k, v in decoder.state_dict().items()},
                taesd_dir / taeh3.FILE_NAME,
            )

            # TAEH3 path on 39f clip -> sampled [0, 22, 38].
            ckpt = Path(tmp) / "clip.h3cont.safetensors"
            ext.save_single_window_checkpoint(
                ckpt, torch.randn(1, 24, 12, 2, 2), None, width=32, height=32, prompt="p", seed=1, frames=39
            )
            sheet, indices = ext.extract_trim_filmstrip(ckpt, taesd_folder=str(taesd_dir), max_tiles=12, tile_width=128)
            self.assertIsNotNone(sheet)
            self.assertEqual(indices, [0, 22, 38])
            self.assertGreater(sheet.width, 300)

            # Long clip capped at max_tiles while preserving frame 0 and last frame (stub TAEH3 tile decode).
            long_f = 17 * 18 + 5  # 311f
            long_ckpt = Path(tmp) / "long.h3full.safetensors"
            ext.save_full_clip_checkpoint(
                long_ckpt,
                torch.randn(1, 24, ext.latent_frames(long_f), 4, 4),
                None,
                width=64,
                height=64,
                seed=1,
                window_specs=[ext.window_spec_entry(0, ext.latent_frames(long_f), prompt="long", seed=1)],
            )
            with patch.object(
                ext,
                "_filmstrip_tiles_from_taeh3",
                side_effect=lambda _c, sampled, *_a, **_kw: [Image.new("RGB", (32, 32), (80, 120, 160)) for _ in sampled],
            ):
                sheet_long, indices_long = ext.extract_trim_filmstrip(
                    long_ckpt, taesd_folder=str(taesd_dir), max_tiles=8, tile_width=96
                )
            self.assertIsNotNone(sheet_long)
            self.assertLessEqual(len(indices_long), 8)
            self.assertEqual(indices_long[0], 0)
            self.assertEqual(indices_long[-1], long_f - 1)

            # Companion MP4 fast path with prefix offset.
            mp4_ckpt = Path(tmp) / "prefixed.h3cont.safetensors"
            mp4_file = Path(tmp) / "prefixed.mp4"
            mp4_file.write_bytes(b"mp4")
            ext.save_checkpoint(
                mp4_ckpt,
                torch.randn(1, 24, 17, 4, 4),
                None,
                frames=56,
                width=64,
                height=64,
                seed=1,
                previous_video=mp4_file.name,
                total_frames=90,  # prefix = 34
                direction=ext.DIRECTION_FORWARD,
            )
            read_indices: list[int] = []

            def fake_read_frame(_path, *, which="first", frame_index=None, ffmpeg=""):
                read_indices.append(int(frame_index))
                return Image.new("RGB", (64, 64), (80, 120, 160))

            with (
                patch.object(media, "find_ffmpeg", return_value="ffmpeg"),
                patch.object(media, "read_frame", side_effect=fake_read_frame),
            ):
                sheet_mp4, indices_mp4 = ext.extract_trim_filmstrip(mp4_ckpt, allowed_roots=(tmp,), tile_width=96)
            self.assertIsNotNone(sheet_mp4)
            self.assertEqual(indices_mp4, [0, 22, 39, 55])
            self.assertEqual(read_indices, [34, 56, 73, 89])

            # Graceful fallbacks.
            self.assertEqual(ext.extract_trim_filmstrip(ckpt, taesd_folder=""), (None, []))
            self.assertEqual(ext.extract_trim_filmstrip(Path(tmp) / "nope.h3cont.safetensors"), (None, []))
            bad = Path(tmp) / "bad.h3cont.safetensors"
            bad.write_bytes(b"not a safetensor")
            self.assertEqual(ext.extract_trim_filmstrip(bad, taesd_folder=str(taesd_dir)), (None, []))

    def test_ui_continuation_trim_modes_and_bridge_splice_callbacks(self):
        from PIL import Image

        from forge_h3 import media

        class _FakeComp:
            def __init__(self, *args, **kwargs):
                self.args = args
                self.kwargs = kwargs
                self.elem_id = kwargs.get("elem_id")
                self.visible = kwargs.get("visible", True)
                self.value = kwargs.get("value")
                self.do_not_save_to_config = False
                self.change_fns = []
                self.click_fns = []

            def change(self, fn, inputs=None, outputs=None, **_kw):
                self.change_fns.append((fn, inputs or [], outputs or []))
                return self

            def click(self, fn, inputs=None, outputs=None, **_kw):
                self.click_fns.append((fn, inputs or [], outputs or []))
                return self

            def then(self, fn, inputs=None, outputs=None, **_kw):
                return self

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

        fake_gr = types.SimpleNamespace(
            Column=_FakeComp,
            Row=_FakeComp,
            Accordion=_FakeComp,
            Radio=_FakeComp,
            Checkbox=_FakeComp,
            Image=_FakeComp,
            Video=_FakeComp,
            Markdown=_FakeComp,
            File=_FakeComp,
            Slider=_FakeComp,
            Dropdown=_FakeComp,
            Textbox=_FakeComp,
            Button=_FakeComp,
            State=_FakeComp,
            Number=_FakeComp,
            update=lambda **kw: kw,
        )

        # Ensure ui_continuation imports our fake gradio cleanly without mutating global state.
        import importlib

        import forge_h3

        sentinel = object()
        saved_mod = sys.modules.get("forge_h3.ui_continuation", sentinel)
        saved_attr = getattr(forge_h3, "ui_continuation", sentinel)
        saved_ed_mod = sys.modules.get("forge_h3.ui_latent_editor", sentinel)
        saved_ed_attr = getattr(forge_h3, "ui_latent_editor", sentinel)
        try:
            with patch.dict(sys.modules, {"gradio": fake_gr}):
                sys.modules.pop("forge_h3.ui_latent_editor", None)
                sys.modules.pop("forge_h3.ui_continuation", None)
                importlib.import_module("forge_h3.ui_latent_editor")
                ui_continuation = importlib.import_module("forge_h3.ui_continuation")

            class _FakePanel(ui_continuation.ContinuationFields):
                def __init__(self):
                    self.tab = "txt2img"
                    self.is_img2img = False
                    self.saved = _FakeComp(value={})
                    self.start_frame_meta = _FakeComp(value=False)
                    self.end_frame_meta = _FakeComp(value=False)
                    self.audio = _FakeComp(value=True)
                    self.guide_video = _FakeComp(value=None)
                    self.guide_audio = _FakeComp(value=None)
                    self.soundtrack = _FakeComp(value="")
                    self.cont_direction = _FakeComp(value=self.extend.DIRECTION_FORWARD)
                    self.hires_scale = _FakeComp(value="Off")
                    self.hires_source_latent = _FakeComp(value=None)
                    self.extend = _load_extend()

                def accel_prompt_bar_row(self, _start_hidden):
                    return None

            _FakePanel.extend = self.extend
            panel = _FakePanel()
            hidden = []
            panel.continuation_prompt_bar(False, hidden.append)
            panel.continuation_accordion_fields(hidden.append)

            # ABI check: continuation_inputs length stays 14.
            self.assertEqual(len(panel.continuation_inputs), 14)

            # Preserved & new elem_ids + do_not_save_to_config on new controls.
            for comp in (
                panel.trim_mode,
                panel.trim_filmstrip,
                panel.trim_end_frame,
                panel.trim_preview_right,
                panel.trim_load_end_btn,
                panel.trim_bridge_btn,
            ):
                self.assertTrue(comp.do_not_save_to_config)
            self.assertEqual(panel.trim_source.elem_id, "txt2img_h3_trim_source")
            self.assertEqual(panel.trim_frames.elem_id, "txt2img_h3_trim_frames")
            self.assertEqual(panel.trim_preview.elem_id, "txt2img_h3_trim_preview")
            self.assertEqual(panel.trim_save_btn.elem_id, "txt2img_h3_trim_save")
            self.assertEqual(panel.trim_load_btn.elem_id, "txt2img_h3_trim_load")
            self.assertEqual(panel.trim_status.elem_id, "txt2img_h3_trim_status")

            panel.bind_continuation(_FakeComp(value=73), {}, lambda _p: True)

            on_source = panel.trim_source.change_fns[0][0]
            on_mode = panel.trim_mode.change_fns[0][0]
            on_save = panel.trim_save_btn.click_fns[0][0]
            on_load_end = panel.trim_load_end_btn.click_fns[0][0]
            on_bridge = panel.trim_bridge_btn.click_fns[0][0]

            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp) / "out"
                out_dir.mkdir()
                ckpt = out_dir / "scene.h3full.safetensors"
                mp4 = out_dir / "scene.mp4"
                mp4.write_bytes(b"mp4")
                self.extend.save_full_clip_checkpoint(
                    ckpt,
                    torch.randn(1, 24, 22, 4, 4),
                    None,
                    width=64,
                    height=64,
                    seed=1,
                    window_specs=[self.extend.window_spec_entry(0, 22, prompt="s", seed=1)],
                    previous_video=mp4.name,
                )

                with (
                    patch.object(self.extend, "extract_trim_filmstrip", return_value=(Image.new("RGB", (96, 64)), [0, 22])),
                    patch.object(self.extend, "extract_latent_preview_frame", return_value=Image.new("RGB", (64, 64))),
                ):
                    # Mode 1: Keep first half
                    res_first = on_source(str(ckpt), ui_continuation.TRIM_MODE_FIRST)
                    self.assertTrue(res_first[0]["visible"])  # trim_frames
                    self.assertFalse(res_first[1]["visible"])  # trim_end_frame
                    self.assertTrue(res_first[2]["visible"])  # trim_filmstrip
                    self.assertTrue(res_first[6]["visible"])  # trim_load_btn
                    self.assertFalse(res_first[7]["visible"])  # trim_load_end_btn
                    self.assertFalse(res_first[8]["visible"])  # trim_bridge_btn
                    self.assertNotIn(str(out_dir), res_first[9]["value"])

                    # Mode 2: Keep second half (front-trim)
                    res_second = on_mode(str(ckpt), ui_continuation.TRIM_MODE_SECOND, 39, 34)
                    self.assertFalse(res_second[0]["visible"])
                    self.assertTrue(res_second[1]["visible"])
                    self.assertTrue(res_second[7]["visible"])  # trim_load_end_btn
                    self.assertFalse(res_second[8]["visible"])  # trim_bridge_btn

                    # Mode 3: Excise middle (Bridge splice) — stale overlapping pair (39, 34) auto-adjusted!
                    res_excise = on_mode(str(ckpt), ui_continuation.TRIM_MODE_EXCISE, 39, 34)
                    self.assertTrue(res_excise[0]["visible"])
                    self.assertTrue(res_excise[1]["visible"])
                    self.assertGreater(res_excise[1]["value"], res_excise[0]["value"])
                    self.assertFalse(res_excise[6]["visible"])  # trim_load_btn
                    self.assertFalse(res_excise[7]["visible"])  # trim_load_end_btn
                    self.assertTrue(res_excise[8]["visible"])  # trim_bridge_btn

                with (
                    patch.object(media, "trim_video", side_effect=lambda _s, d, _k, **_kw: Path(d).write_bytes(b"l")),
                    patch.object(
                        media,
                        "trim_video_range",
                        side_effect=lambda _s, d, _a, _b=None, **_kw: Path(d).write_bytes(b"r"),
                    ),
                ):
                    # Save front-trim
                    save_res = on_save(str(ckpt), ui_continuation.TRIM_MODE_SECOND, 39, 17)
                    self.assertIn("scene_tail56f.h3full.safetensors", save_res["value"])
                    self.assertNotIn(str(out_dir), save_res["value"])

                    # Load front-trim as End anchor
                    end_res = on_load_end(str(ckpt), ui_continuation.TRIM_MODE_SECOND, 39, 34)
                    self.assertEqual(end_res[1]["value"], self.extend.ANCHOR_LATENT)
                    self.assertTrue(end_res[2].endswith("scene_tail39f.h3full.safetensors"))
                    self.assertNotIn(str(out_dir), end_res[0]["value"])

                    # 1-click Excise & Load into Bridge
                    bridge_res = on_bridge(str(ckpt), 22, 34)
                    self.assertEqual(bridge_res[1]["value"], self.extend.ANCHOR_LATENT)
                    self.assertTrue(bridge_res[2].endswith("scene_left22f.h3full.safetensors"))
                    self.assertEqual(bridge_res[3]["value"], self.extend.ANCHOR_LATENT)
                    self.assertTrue(bridge_res[4].endswith("scene_right39f.h3full.safetensors"))
                    self.assertNotIn(str(out_dir), bridge_res[0]["value"])
        finally:
            if saved_mod is sentinel:
                sys.modules.pop("forge_h3.ui_continuation", None)
            else:
                sys.modules["forge_h3.ui_continuation"] = saved_mod
            if saved_attr is sentinel:
                if hasattr(forge_h3, "ui_continuation"):
                    delattr(forge_h3, "ui_continuation")
            else:
                forge_h3.ui_continuation = saved_attr
            if saved_ed_mod is sentinel:
                sys.modules.pop("forge_h3.ui_latent_editor", None)
            else:
                sys.modules["forge_h3.ui_latent_editor"] = saved_ed_mod
            if saved_ed_attr is sentinel:
                if hasattr(forge_h3, "ui_latent_editor"):
                    delattr(forge_h3, "ui_latent_editor")
            else:
                forge_h3.ui_latent_editor = saved_ed_attr

    def test_filmstrip_mode_aware_footer_cache_and_font_fallback(self):
        ext = self.extend
        from PIL import Image, ImageFont

        from forge_h3 import media

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "clip73.h3full.safetensors"
            mp4 = Path(tmp) / "clip73.mp4"
            mp4.write_bytes(b"mp4")
            ext.save_full_clip_checkpoint(
                ckpt,
                torch.randn(1, 24, 22, 4, 4),
                None,
                width=64,
                height=64,
                seed=1,
                window_specs=[ext.window_spec_entry(0, 22, prompt="p", seed=1)],
                previous_video=mp4.name,
            )

            seen_reads: list[int] = []

            def fake_read_frame(_path, *, which="first", frame_index=None, ffmpeg=""):
                seen_reads.append(int(frame_index))
                return Image.new("RGB", (160, 96), (30, 120, 200))

            with (
                patch.object(media, "find_ffmpeg", return_value="ffmpeg"),
                patch.object(media, "read_frame", side_effect=fake_read_frame),
            ):
                sheet_first, idx_first = ext.extract_trim_filmstrip(
                    ckpt, allowed_roots=(tmp,), mode="first", selected_left=22, tile_width=224
                )
                self.assertEqual(idx_first, [0, 22, 39, 56, 72])
                self.assertEqual(seen_reads, [0, 22, 39, 56, 72])
                # Dedicated footer band sits strictly below thumbnail height (134px for 160x96 -> 224w).
                thumb_h = round(224 * 96 / 160)
                self.assertGreater(sheet_first.height, thumb_h + 40)
                # Bottom pixel of thumbnail area inside tile 0 keeps original blue video color (zero footer overlap).
                self.assertEqual(sheet_first.getpixel((20, 6 + thumb_h - 2)), (30, 120, 200))

                # Switching to second mode samples 17·m points [0, 17, 34, 51, 72] and reuses cached 0 & 72.
                seen_reads.clear()
                sheet_second, idx_second = ext.extract_trim_filmstrip(
                    ckpt, allowed_roots=(tmp,), mode="second", selected_right=34, tile_width=224
                )
                self.assertIsNotNone(sheet_second)
                self.assertEqual(idx_second, [0, 17, 34, 51, 72])
                self.assertEqual(seen_reads, [17, 34, 51])

                # Switching to excise mode combines both grids with ZERO extra frame decodes!
                seen_reads.clear()
                sheet_excise, idx_excise = ext.extract_trim_filmstrip(
                    ckpt, allowed_roots=(tmp,), mode="excise", selected_left=22, selected_right=51, tile_width=224
                )
                self.assertIsNotNone(sheet_excise)
                self.assertEqual(idx_excise, [0, 17, 22, 34, 39, 51, 56, 72])
                self.assertEqual(seen_reads, [])
                # 8 tiles arranged in balanced 2x4 grid -> height strictly exceeds 2 thumbnail rows + padding.
                self.assertGreater(sheet_excise.height, 2 * thumb_h + 3 * 6 + 60)

                # Cached recomposition changes highlighted tile border without decoding any frames.
                seen_reads.clear()
                sheet_re1, _ = ext.recompose_cached_trim_filmstrip(
                    ckpt, mode="excise", selected_left=22, selected_right=51, tile_width=224
                )
                sheet_re2, _ = ext.recompose_cached_trim_filmstrip(
                    ckpt, mode="excise", selected_left=39, selected_right=51, tile_width=224
                )
                self.assertIsNotNone(sheet_re1)
                self.assertIsNotNone(sheet_re2)
                self.assertNotEqual(sheet_re1.tobytes(), sheet_re2.tobytes())
                self.assertEqual(seen_reads, [])

            # Legacy Pillow font fallback (no truetype, load_default rejects size kwarg).
            sentinel_font = object()
            with (
                patch.object(ImageFont, "truetype", side_effect=OSError("no ttf")),
                patch.object(ImageFont, "load_default", side_effect=[TypeError("no size"), sentinel_font]),
            ):
                self.assertIs(ext._load_filmstrip_font(20), sentinel_font)

    def test_trim_checkpoints_record_saved_in_recent_latents(self):
        ext = self.extend
        from forge_h3 import recent_latents

        recent_latents.clear_recent()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "outputs"
            out_dir.mkdir()
            src_cont = out_dir / "solo.h3cont.safetensors"
            ext.save_single_window_checkpoint(
                src_cont, torch.randn(1, 24, 22, 4, 4), None, width=64, height=64, prompt="p", seed=1, frames=73
            )
            src_full = out_dir / "full.h3full.safetensors"
            ext.save_full_clip_checkpoint(
                src_full,
                torch.randn(1, 24, 22, 4, 4),
                None,
                width=64,
                height=64,
                seed=2,
                window_specs=[ext.window_spec_entry(0, 22, prompt="p", seed=2)],
            )

            recorded: list[tuple[str, bool]] = []
            orig_record = recent_latents.record_saved

            def spy_record(path, *, is_full=False):
                recorded.append((Path(path).name, bool(is_full)))
                return orig_record(path, is_full=is_full)

            with patch.object(recent_latents, "record_saved", side_effect=spy_record):
                trimmed_head, _ = ext.trim_checkpoint(src_cont, 39, allowed_roots=(out_dir,))
                trimmed_tail, _ = ext.trim_checkpoint_tail(src_cont, 17, allowed_roots=(out_dir,))
                (left_ckpt, _), (right_ckpt, _) = ext.excise_checkpoint_middle(
                    src_full, 22, 51, allowed_roots=(out_dir,)
                )

            self.assertEqual(
                recorded,
                [
                    (Path(trimmed_head).name, False),
                    (Path(trimmed_tail).name, False),
                    (Path(left_ckpt).name, True),
                    (Path(right_ckpt).name, True),
                ],
            )
            self.assertEqual(recent_latents.latest_saved(prefer_full=True), str(Path(right_ckpt).resolve()))
            recent_latents.clear_recent()

    def test_ui_continuation_c1_c2_c4_labels_hints_and_disabling(self):
        import importlib

        import forge_h3

        class _FakeComp:
            def __init__(self, *args, **kwargs):
                self.args = args
                self.kwargs = kwargs
                self.elem_id = kwargs.get("elem_id")
                self.visible = kwargs.get("visible", True)
                self.value = kwargs.get("value")
                self.do_not_save_to_config = False
                self.change_fns = []
                self.click_fns = []

            def change(self, fn, inputs=None, outputs=None, **_kw):
                self.change_fns.append((fn, inputs or [], outputs or []))
                return self

            def click(self, fn, inputs=None, outputs=None, **_kw):
                self.click_fns.append((fn, inputs or [], outputs or []))
                return self

            def then(self, fn, inputs=None, outputs=None, **_kw):
                return self

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

        rows: list[_FakeComp] = []

        def _fake_row(*args, **kwargs):
            comp = _FakeComp(*args, **kwargs)
            rows.append(comp)
            return comp

        fake_gr = types.SimpleNamespace(
            Column=_FakeComp,
            Row=_fake_row,
            Accordion=_FakeComp,
            Radio=_FakeComp,
            Checkbox=_FakeComp,
            Image=_FakeComp,
            Video=_FakeComp,
            Markdown=_FakeComp,
            File=_FakeComp,
            Slider=_FakeComp,
            Dropdown=_FakeComp,
            Textbox=_FakeComp,
            Button=_FakeComp,
            State=_FakeComp,
            Number=_FakeComp,
            update=lambda **kw: kw,
        )

        sentinel = object()
        saved_mod = sys.modules.get("forge_h3.ui_continuation", sentinel)
        saved_attr = getattr(forge_h3, "ui_continuation", sentinel)
        saved_ed_mod = sys.modules.get("forge_h3.ui_latent_editor", sentinel)
        saved_ed_attr = getattr(forge_h3, "ui_latent_editor", sentinel)
        try:
            with patch.dict(sys.modules, {"gradio": fake_gr}):
                sys.modules.pop("forge_h3.ui_latent_editor", None)
                sys.modules.pop("forge_h3.ui_continuation", None)
                importlib.import_module("forge_h3.ui_latent_editor")
                ui_continuation = importlib.import_module("forge_h3.ui_continuation")

            class _FakePanel(ui_continuation.ContinuationFields):
                def __init__(self):
                    self.tab = "txt2img"
                    self.is_img2img = False
                    self.saved = _FakeComp(value={})
                    self.start_frame_meta = _FakeComp(value=False)
                    self.end_frame_meta = _FakeComp(value=False)
                    self.audio = _FakeComp(value=True)
                    self.guide_video = _FakeComp(value=None)
                    self.guide_audio = _FakeComp(value=None)
                    self.soundtrack = _FakeComp(value="")
                    self.cont_direction = _FakeComp(value=self.extend.DIRECTION_FORWARD)
                    self.hires_scale = _FakeComp(value="Off")
                    self.hires_source_latent = _FakeComp(value=None)
                    self.extend = _load_extend()

                def accel_prompt_bar_row(self, _start_hidden):
                    return None

            _FakePanel.extend = self.extend
            panel = _FakePanel()
            hidden = []
            panel.continuation_prompt_bar(False, hidden.append)
            panel.continuation_accordion_fields(hidden.append)

            # C4: tuning row uses equal_height=False.
            tuning_row = next(r for r in rows if r.elem_id == "txt2img_h3_cont_tuning_row")
            self.assertIs(tuning_row.kwargs.get("equal_height"), False)

            panel.bind_continuation(_FakeComp(value=73), {}, lambda _p: True)
            on_source = panel.trim_source.change_fns[0][0]
            on_mode = panel.trim_mode.change_fns[0][0]
            on_sliders = panel.trim_frames.change_fns[0][0]

            with tempfile.TemporaryDirectory() as tmp:
                ckpt73 = Path(tmp) / "clip73.h3full.safetensors"
                ckpt39 = Path(tmp) / "clip39.h3cont.safetensors"
                ckpt22 = Path(tmp) / "clip22.h3cont.safetensors"
                self.extend.save_full_clip_checkpoint(
                    ckpt73,
                    torch.randn(1, 24, 22, 4, 4),
                    None,
                    width=64,
                    height=64,
                    seed=1,
                    window_specs=[self.extend.window_spec_entry(0, 22, prompt="s", seed=1)],
                )
                self.extend.save_single_window_checkpoint(
                    ckpt39, torch.randn(1, 24, 12, 4, 4), None, width=64, height=64, prompt="s", frames=39
                )
                self.extend.save_single_window_checkpoint(
                    ckpt22, torch.randn(1, 24, 7, 4, 4), None, width=64, height=64, prompt="s", frames=22
                )

                with (
                    patch.object(self.extend, "extract_trim_filmstrip", return_value=(None, [])) as mock_fs,
                    patch.object(self.extend, "extract_latent_preview_frame", return_value=None),
                ):
                    # C1: unavailable filmstrip hint + dynamic headers + C2 button labels.
                    res_first = on_source(str(ckpt73), ui_continuation.TRIM_MODE_FIRST)
                    self.assertEqual(mock_fs.call_args.kwargs["mode"], "first")
                    self.assertIn("17k+5 grid", res_first[2]["label"])
                    self.assertFalse(res_first[2]["visible"])
                    self.assertIn("Filmstrip preview unavailable", res_first[9]["value"])
                    self.assertEqual(res_first[5]["value"], "Trim & Save")
                    self.assertTrue(res_first[5]["interactive"])

                    res_second = on_mode(str(ckpt73), ui_continuation.TRIM_MODE_SECOND, 39, 34)
                    self.assertEqual(mock_fs.call_args.kwargs["mode"], "second")
                    self.assertIn("17·m grid", res_second[2]["label"])
                    self.assertEqual(res_second[5]["value"], "Trim & Save")
                    self.assertTrue(res_second[5]["interactive"])

                    res_excise = on_mode(str(ckpt73), ui_continuation.TRIM_MODE_EXCISE, 22, 51)
                    self.assertEqual(mock_fs.call_args.kwargs["mode"], "excise")
                    self.assertIn("17k+5 / 17·m grid", res_excise[2]["label"])
                    self.assertEqual(res_excise[5]["value"], "Excise & Save (L+R)")
                    self.assertTrue(res_excise[5]["interactive"])
                    self.assertTrue(res_excise[8]["interactive"])

                    # C2: overlapping slider pair (left=56, right=34) disables all action buttons.
                    sl_bad = on_sliders(str(ckpt73), ui_continuation.TRIM_MODE_EXCISE, 56, 34)
                    self.assertEqual(sl_bad[3]["value"], "Excise & Save (L+R)")
                    self.assertFalse(sl_bad[3]["interactive"])  # trim_save_btn
                    self.assertFalse(sl_bad[4]["interactive"])  # trim_load_btn
                    self.assertFalse(sl_bad[5]["interactive"])  # trim_load_end_btn
                    self.assertFalse(sl_bad[6]["interactive"])  # trim_bridge_btn
                    self.assertIn("must be greater than", sl_bad[7]["value"])

                    # C2: valid slider pair re-enables action buttons.
                    sl_ok = on_sliders(str(ckpt73), ui_continuation.TRIM_MODE_EXCISE, 22, 51)
                    self.assertTrue(sl_ok[3]["interactive"])
                    self.assertTrue(sl_ok[6]["interactive"])

                    # C2: short clips disable action buttons.
                    res_39 = on_source(str(ckpt39), ui_continuation.TRIM_MODE_EXCISE)
                    self.assertEqual(res_39[5]["value"], "Excise & Save (L+R)")
                    self.assertFalse(res_39[5]["interactive"])
                    self.assertFalse(res_39[8]["interactive"])
                    self.assertIn("too short", res_39[9]["value"])

                    res_22_first = on_source(str(ckpt22), ui_continuation.TRIM_MODE_FIRST)
                    self.assertFalse(res_22_first[5]["interactive"])
                    self.assertFalse(res_22_first[6]["interactive"])

                    res_22_second = on_source(str(ckpt22), ui_continuation.TRIM_MODE_SECOND)
                    self.assertFalse(res_22_second[5]["interactive"])
                    self.assertFalse(res_22_second[7]["interactive"])
        finally:
            if saved_mod is sentinel:
                sys.modules.pop("forge_h3.ui_continuation", None)
            else:
                sys.modules["forge_h3.ui_continuation"] = saved_mod
            if saved_attr is sentinel:
                if hasattr(forge_h3, "ui_continuation"):
                    delattr(forge_h3, "ui_continuation")
            else:
                forge_h3.ui_continuation = saved_attr
            if saved_ed_mod is sentinel:
                sys.modules.pop("forge_h3.ui_latent_editor", None)
            else:
                sys.modules["forge_h3.ui_latent_editor"] = saved_ed_mod
            if saved_ed_attr is sentinel:
                if hasattr(forge_h3, "ui_latent_editor"):
                    delattr(forge_h3, "ui_latent_editor")
            else:
                forge_h3.ui_latent_editor = saved_ed_attr

    def test_trim_and_shift_drop_subsumed_and_zero_progress_specs(self):
        ext = self.extend
        specs = [
            ext.window_spec_entry(0, 32, overlap_frames=0, prompt="win one", seed=1),
            ext.window_spec_entry(20, 52, overlap_frames=39, prompt="win two", seed=2),
        ]

        # Head-trim inside overlap region drops the zero-progress trailing spec.
        for keep_lat in (27, 22):
            trimmed = ext._trim_window_specs(specs, keep_lat)
            self.assertEqual(len(trimmed), 1)
            self.assertEqual((trimmed[0]["start_lat"], trimmed[0]["end_lat"]), (0, keep_lat))
            self.assertEqual(trimmed[0]["overlap_frames"], 0)
            self.assertEqual(trimmed[0]["prompt"], "win one")

        # Front-trim across overlap boundary drops the subsumed [0, 7] / [0, 12] stub.
        for drop_lat in (25, 20, 15):
            shifted = ext._shift_and_trim_window_specs(specs, drop_lat)
            expected_end = 52 - drop_lat
            if drop_lat >= 20:
                self.assertEqual(len(shifted), 1)
                self.assertEqual((shifted[0]["start_lat"], shifted[0]["end_lat"]), (0, expected_end))
                self.assertEqual(shifted[0]["overlap_frames"], 0)
                self.assertEqual(shifted[0]["prompt"], "win two")
            else:
                # drop_lat=15 -> [0, 17] and [5, 37] with overlap=12 (39f) < 17 and < 32
                self.assertEqual(len(shifted), 2)
                self.assertEqual((shifted[0]["start_lat"], shifted[0]["end_lat"], shifted[0]["overlap_frames"]), (0, 17, 0))
                self.assertEqual((shifted[1]["start_lat"], shifted[1]["end_lat"], shifted[1]["overlap_frames"]), (5, 37, 39))

    def test_excise_stitch_bridge_then_plan_upscale_windows(self):
        from forge_h3 import media, video_hires
        from forge_h3.native.streams import StreamShapes

        ext = self.extend
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "outputs"
            out_dir.mkdir()
            src = out_dir / "multi.h3full.safetensors"
            specs = [
                ext.window_spec_entry(0, 32, overlap_frames=0, prompt="first", seed=1),
                ext.window_spec_entry(20, 52, overlap_frames=39, prompt="second", seed=2),
            ]
            video = torch.zeros(1, 24, 52, 4, 4)
            audio = torch.zeros(1, 32, 2, round(ext.pixel_frames(52) / 24.0 * 40))
            ext.save_full_clip_checkpoint(src, video, audio, width=64, height=64, seed=1, window_specs=specs)

            # cut_start=56 (17 latents), cut_end=85 (drop=25 -> right=27 latents): exact boundary that
            # previously left a subsumed [0, 7] stub before [0, 27] and crashed with 39f vs 22f.
            with patch.object(media, "trim_video", return_value=Path("unused")), patch.object(
                media, "trim_video_range", return_value=Path("unused")
            ):
                (left_path, _), (right_path, _) = ext.excise_checkpoint_middle(
                    src, 56, 85, allowed_roots=(out_dir,)
                )

            left_state = ext.load_checkpoint(left_path)
            right_state = ext.load_checkpoint(right_path)
            self.assertEqual(len(right_state.window_specs), 1)
            self.assertEqual(
                (right_state.window_specs[0]["start_lat"], right_state.window_specs[0]["end_lat"]),
                (0, 27),
            )
            # Bridge middle (22 latent frames) stitched with 39f (12 latent) overlap on both sides.
            mid_v = torch.zeros(1, 24, 22, 4, 4)
            mid_a = torch.zeros(1, 32, 2, round(ext.pixel_frames(22) / 24.0 * 40))
            mid_specs = [ext.window_spec_entry(0, 22, overlap_frames=0, prompt="bridge", seed=9)]

            v1, a1, s1 = ext.stitch_latent_and_specs(
                left_state.video_latent, left_state.audio_latent, left_state.window_specs,
                mid_v, mid_a, mid_specs, overlap_frames=39,
            )
            v2, a2, s2 = ext.stitch_latent_and_specs(
                v1, a1, s1,
                right_state.video_latent, right_state.audio_latent, right_state.window_specs,
                overlap_frames=39,
            )
            stitched = ext.ContinuationState(
                path=out_dir / "stitched.h3full.safetensors",
                video_latent=v2, audio_latent=a2,
                frames=ext.pixel_frames(v2.shape[2]), width=64, height=64, seed=1,
                is_full=True, window_specs=tuple(s2),
            )
            planned = video_hires.plan_latent_upscale_windows(
                stitched, 1920, 1152, overlap_frames=39, token_budget=56_000
            )
            self.assertGreaterEqual(len(planned), 1)
            for idx in range(1, len(planned)):
                prev, cur = planned[idx - 1], planned[idx]
                ov_lat = ext.overlap_latent_t(cur.overlap_frames)
                self.assertGreater(ov_lat, 0)
                self.assertLess(ov_lat, cur.end_lat - cur.start_lat)
                self.assertLess(ov_lat, prev.end_lat - prev.start_lat)
                prev_v = v2[:, :, prev.start_lat:prev.end_lat]
                prev_a = video_hires.slice_source_audio_latent(a2, prev.start_lat, prev.frames)
                guide = ext.slice_tail(prev_v, prev_a, cur.overlap_frames)
                shapes = StreamShapes(
                    video=(1, 24, cur.end_lat - cur.start_lat, 4, 4),
                    audio=(1, 32, 2, round(cur.frames / 24.0 * 40)),
                )
                ext.pack_guide_latents(guide, shapes)


class TrimVideoPreviewAndAudioRepairTests(unittest.TestCase):
    def setUp(self):
        from forge_h3 import extend as ext

        self.extend = ext

    def test_compute_trim_preview_range_all_modes_and_clamping(self):
        ext = self.extend
        # First half (keep=56 of 124)
        self.assertEqual(ext.compute_trim_preview_range(124, "first", 56, 34, "selection")[:2], (0, 56))
        self.assertEqual(ext.compute_trim_preview_range(124, "Keep first half (cut tail)", 56, 34, "prev")[:2], (0, 56))
        self.assertEqual(ext.compute_trim_preview_range(124, "first", 56, 34, "next")[:2], (56, 124))
        self.assertEqual(ext.compute_trim_preview_range(124, "first", 56, 34, "around")[:2], (0, 124))
        # Second half (end_start=85 of 200)
        self.assertEqual(ext.compute_trim_preview_range(200, "second", 56, 85, "selection")[:2], (85, 200))
        self.assertEqual(ext.compute_trim_preview_range(200, "Keep second half (front-trim)", 56, 85, "prev")[:2], (13, 85))
        self.assertEqual(ext.compute_trim_preview_range(200, "second", 56, 85, "next")[:2], (85, 157))
        self.assertEqual(ext.compute_trim_preview_range(200, "second", 56, 85, "around")[:2], (13, 157))
        # Excise middle ([39, 119) of 200)
        self.assertEqual(ext.compute_trim_preview_range(200, "excise", 39, 119, "selection")[:2], (39, 119))
        self.assertEqual(ext.compute_trim_preview_range(200, "Excise middle (Bridge splice)", 39, 119, "prev")[:2], (0, 39))
        self.assertEqual(ext.compute_trim_preview_range(200, "excise", 39, 119, "next")[:2], (119, 191))
        self.assertEqual(ext.compute_trim_preview_range(200, "excise", 39, 119, "around")[:2], (0, 191))
        # Invalid cases
        with self.assertRaises(ext.H3Error):
            ext.compute_trim_preview_range(124, "excise", 56, 34, "selection")
        with self.assertRaises(ext.H3Error):
            ext.compute_trim_preview_range(124, "first", 56, 34, "bogus")
        with self.assertRaises(ext.H3Error):
            ext.compute_trim_preview_range(124, "first", 0, 34, "selection")

    def test_media_extract_preview_clip_flags_and_real_ffmpeg_smoke(self):
        import shutil
        import subprocess

        from forge_h3 import media

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.mp4"
            dst = Path(tmp) / "prev.mp4"
            src.write_bytes(b"fake")
            recorded = []

            def _fake_run(cmd, **_kw):
                recorded.append(list(cmd))
                Path(cmd[-1]).write_bytes(b"out")
                return types.SimpleNamespace(returncode=0, stderr=b"")

            info_audio = types.SimpleNamespace(has_audio=True)
            with (
                patch.object(media, "find_ffmpeg", return_value="ffmpeg"),
                patch.object(media, "probe_video", return_value=info_audio),
                patch.object(subprocess, "run", side_effect=_fake_run),
            ):
                media.extract_preview_clip(src, dst, 24, 72, max_width=640)
            cmd = recorded[0]
            self.assertIn("-ss", cmd)
            self.assertLess(cmd.index("-ss"), cmd.index("-i"))
            self.assertIn("-t", cmd)
            self.assertIn("aac", cmd)
            self.assertIn("trunc(min(iw,640)/2)*2", " ".join(cmd))

            # Validation errors
            with self.assertRaises(media.H3Error):
                media.extract_preview_clip(src, dst, -1, 10)
            with self.assertRaises(media.H3Error):
                media.extract_preview_clip(src, dst, 20, 20)
            with self.assertRaises(media.H3Error):
                media.extract_preview_clip(Path(tmp) / "missing.mp4", dst, 0, 10)

            # Real FFmpeg smoke test when ffmpeg binary is present on VM
            ffmpeg_exe = shutil.which("ffmpeg")
            if ffmpeg_exe:
                real_src = Path(tmp) / "real.mp4"
                real_dst = Path(tmp) / "real_prev.mp4"
                gen = subprocess.run(
                    [
                        ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-y",
                        "-f", "lavfi", "-i", "testsrc=duration=2:size=160x120:rate=24",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(real_src),
                    ],
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(gen.returncode, 0, gen.stderr.decode("utf-8", "replace"))
                out = media.extract_preview_clip(real_src, real_dst, 12, 36, ffmpeg=ffmpeg_exe, max_width=128)
                self.assertTrue(out.is_file())
                self.assertGreater(out.stat().st_size, 500)

    def test_render_trim_preview_video_cache_offset_eviction_and_taeh3(self):
        from PIL import Image

        from forge_h3 import media

        ext = self.extend
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            cache_dir = Path(tmp) / "cache"
            out_dir.mkdir()
            ckpt = out_dir / "seg.h3cont.safetensors"
            mp4 = out_dir / "seg.mp4"
            mp4.write_bytes(b"mp4")
            ext.save_checkpoint(
                ckpt,
                torch.zeros(1, 24, 17, 4, 4),
                None,
                frames=56,
                width=64,
                height=64,
                seed=1,
                previous_video=mp4.name,
                total_frames=100,
                is_full=False,
            )
            calls = []

            def _fake_extract(s_path, d_path, start_f, end_f, **_kw):
                calls.append((start_f, end_f))
                Path(d_path).write_bytes(b"preview")
                return Path(d_path)

            ext._cleanup_trim_video_previews()
            try:
                with patch.object(media, "extract_preview_clip", side_effect=_fake_extract):
                    p1, k1 = ext.render_trim_preview_video(
                        ckpt, 10, 30, allowed_roots=(out_dir,), cache_dir=cache_dir
                    )
                    # Cache hit avoids second extract
                    p2, k2 = ext.render_trim_preview_video(
                        ckpt, 10, 30, allowed_roots=(out_dir,), cache_dir=cache_dir
                    )
                    self.assertEqual((p1, k1), (p2, k2))
                    self.assertEqual(k1, "mp4")
                    # .h3cont prefix offset applied: (100 - 56) = 44 -> [54, 74)
                    self.assertEqual(calls, [(54, 74)])

                    # Fill beyond LRU cap (12) -> oldest file unlinked
                    old_first = Path(p1)
                    for end_f in range(31, 45):
                        ext.render_trim_preview_video(
                            ckpt, 10, end_f, allowed_roots=(out_dir,), cache_dir=cache_dir
                        )
                    self.assertFalse(old_first.exists())

                # TAEH3 fallback when MP4 missing
                mp4_missing_ckpt = out_dir / "nomp4.h3full.safetensors"
                ext.save_checkpoint(
                    mp4_missing_ckpt,
                    torch.zeros(1, 24, 17, 4, 4),
                    None,
                    frames=56,
                    width=64,
                    height=64,
                    seed=1,
                    is_full=True,
                    total_frames=56,
                )
                with (
                    patch.object(
                        ext, "_filmstrip_tiles_from_taeh3", return_value=[Image.new("RGB", (64, 64))] * 5
                    ),
                    patch.object(
                        media, "export_preview_frames", side_effect=lambda _t, d, **_kw: Path(d).write_bytes(b"t") or Path(d)
                    ) as mock_exp,
                ):
                    pt, kt = ext.render_trim_preview_video(
                        mp4_missing_ckpt, 0, 5, allowed_roots=(out_dir,), taesd_folder="dummy", cache_dir=cache_dir
                    )
                    self.assertEqual(kt, "taeh3")
                    self.assertTrue(Path(pt).is_file())
                    self.assertEqual(mock_exp.call_count, 1)

                # Neither MP4 nor TAEH3 -> H3Error (use uncached range 5..10)
                with self.assertRaises(ext.H3Error):
                    ext.render_trim_preview_video(
                        mp4_missing_ckpt, 5, 10, allowed_roots=(out_dir,), taesd_folder="", cache_dir=cache_dir
                    )
            finally:
                ext._cleanup_trim_video_previews()

    def test_ui_trim_playback_and_arm_audio_repair_callbacks(self):
        import importlib

        import forge_h3
        from forge_h3 import spot_repair

        class _FakeComp:
            def __init__(self, *args, **kwargs):
                self.args = args
                self.kwargs = kwargs
                self.elem_id = kwargs.get("elem_id")
                self.visible = kwargs.get("visible", True)
                self.value = kwargs.get("value")
                self.do_not_save_to_config = False
                self.change_fns = []
                self.click_fns = []

            def change(self, fn, inputs=None, outputs=None, **_kw):
                self.change_fns.append((fn, inputs or [], outputs or []))
                return self

            def click(self, fn, inputs=None, outputs=None, **_kw):
                self.click_fns.append((fn, inputs or [], outputs or []))
                return self

            def then(self, *_a, **_kw):
                return self

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

        fake_gr = types.SimpleNamespace(
            Column=_FakeComp,
            Row=_FakeComp,
            Accordion=_FakeComp,
            Radio=_FakeComp,
            Checkbox=_FakeComp,
            Image=_FakeComp,
            Video=_FakeComp,
            Markdown=_FakeComp,
            File=_FakeComp,
            Slider=_FakeComp,
            Dropdown=_FakeComp,
            Textbox=_FakeComp,
            Button=_FakeComp,
            State=_FakeComp,
            Number=_FakeComp,
            update=lambda **kw: kw,
        )
        sentinel = object()
        saved_mod = sys.modules.get("forge_h3.ui_continuation", sentinel)
        saved_attr = getattr(forge_h3, "ui_continuation", sentinel)
        saved_ed_mod = sys.modules.get("forge_h3.ui_latent_editor", sentinel)
        saved_ed_attr = getattr(forge_h3, "ui_latent_editor", sentinel)
        try:
            with patch.dict(sys.modules, {"gradio": fake_gr}):
                sys.modules.pop("forge_h3.ui_latent_editor", None)
                sys.modules.pop("forge_h3.ui_continuation", None)
                importlib.import_module("forge_h3.ui_latent_editor")
                ui_continuation = importlib.import_module("forge_h3.ui_continuation")

            class _FakePanel(ui_continuation.ContinuationFields):
                def __init__(self):
                    self.tab = "txt2img"
                    self.is_img2img = False
                    self.saved = _FakeComp(value={})
                    self.start_frame_meta = _FakeComp(value=False)
                    self.end_frame_meta = _FakeComp(value=False)
                    self.audio = _FakeComp(value=True)
                    self.guide_video = _FakeComp(value=None)
                    self.guide_audio = _FakeComp(value=None)
                    self.soundtrack = _FakeComp(value="")
                    self.cont_direction = _FakeComp(value=self.extend.DIRECTION_FORWARD)
                    self.cont_to = _FakeComp(value=None)
                    self.start_mode = _FakeComp(value=self.extend.ANCHOR_NONE)
                    self.start_frame = _FakeComp(value=None)
                    self.end_mode = _FakeComp(value=self.extend.ANCHOR_NONE)
                    self.start_frame_scale = _FakeComp(value=1.0)
                    self.end_frame_scale = _FakeComp(value=1.0)
                    self.hires_scale = _FakeComp(value="Off")
                    self.hires_source_latent = _FakeComp(value=None)

                extend = self.extend

                def accel_prompt_bar_row(self, _start_hidden):
                    return None

            panel = _FakePanel()
            hidden = []
            panel.continuation_prompt_bar(False, hidden.append)
            panel.continuation_accordion_fields(hidden.append)
            self.assertEqual(len(panel.continuation_inputs), 14)
            for comp in (
                panel.trim_play_prev_btn,
                panel.trim_play_sel_btn,
                panel.trim_play_next_btn,
                panel.trim_play_around_btn,
                panel.trim_video_preview,
                panel.trim_audio_repair_btn,
                panel.trim_clear_repair_btn,
            ):
                self.assertTrue(comp.do_not_save_to_config)
            self.assertEqual(panel.trim_video_preview.elem_id, "txt2img_h3_trim_video_preview")
            self.assertEqual(panel.trim_audio_repair_btn.elem_id, "txt2img_h3_trim_audio_repair")
            self.assertEqual(panel.trim_clear_repair_btn.elem_id, "txt2img_h3_trim_clear_repair")

            panel.bind_continuation(_FakeComp(value=73), {}, lambda _p: True)
            on_src_reset = panel.trim_source.change_fns[-1][0]
            on_mode_labels = panel.trim_mode.change_fns[-1][0]
            on_play_prev = panel.trim_play_prev_btn.click_fns[0][0]
            on_play_sel = panel.trim_play_sel_btn.click_fns[0][0]
            on_play_next = panel.trim_play_next_btn.click_fns[0][0]
            on_play_around = panel.trim_play_around_btn.click_fns[0][0]
            on_arm_audio = panel.trim_audio_repair_btn.click_fns[0][0]
            on_clear_repair = panel.trim_clear_repair_btn.click_fns[0][0]

            # Reset & mode label updates
            self.assertFalse(on_src_reset()["visible"])
            btn_upd, vid_upd = on_mode_labels(ui_continuation.TRIM_MODE_EXCISE)
            self.assertIn("Selection ±3s", btn_upd["value"])
            self.assertFalse(vid_upd["visible"])
            btn_upd2, _ = on_mode_labels(ui_continuation.TRIM_MODE_FIRST)
            self.assertIn("Across cut", btn_upd2["value"])

            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp) / "out"
                out_dir.mkdir()
                ckpt = out_dir / "scene.h3full.safetensors"
                self.extend.save_checkpoint(
                    ckpt,
                    torch.zeros(1, 24, 22, 4, 4),
                    torch.zeros(1, 32, 2, 122),
                    frames=73,
                    width=64,
                    height=64,
                    seed=1,
                    is_full=True,
                    total_frames=73,
                )
                with patch.object(
                    self.extend, "render_trim_preview_video", return_value=(str(out_dir / "p.mp4"), "taeh3")
                ):
                    for fn in (on_play_prev, on_play_sel, on_play_next, on_play_around):
                        v_out, s_out = fn(str(ckpt), ui_continuation.TRIM_MODE_EXCISE, 22, 51)
                        self.assertTrue(v_out["visible"])
                        self.assertIn("TAEH3 silent preview", s_out["value"])
                        self.assertNotIn(str(out_dir), s_out["value"])

                spot_repair.clear_all_jobs()
                try:
                    for mode, exp_in, exp_out in (
                        (ui_continuation.TRIM_MODE_FIRST, 0, 38),
                        (ui_continuation.TRIM_MODE_SECOND, 34, 72),
                        (ui_continuation.TRIM_MODE_EXCISE, 22, 50),
                    ):
                        msg = on_arm_audio(str(ckpt), mode, 39 if mode == ui_continuation.TRIM_MODE_FIRST else 22, 34 if mode == ui_continuation.TRIM_MODE_SECOND else 51)
                        self.assertIn("Audio Repair", msg["value"])
                        self.assertNotIn(str(out_dir), msg["value"])
                        armed = spot_repair.get_armed_job("txt2img")
                        self.assertIsNotNone(armed)
                        self.assertEqual(armed.spec.mode, "audio_repair")
                        self.assertEqual((armed.spec.in_frame, armed.spec.out_frame), (exp_in, exp_out))

                    cleared_msg = on_clear_repair()
                    self.assertIn("Cleared armed repair", cleared_msg["value"])
                    self.assertIsNone(spot_repair.get_armed_job("txt2img"))
                    noop_msg = on_clear_repair()
                    self.assertIn("No armed repair", noop_msg["value"])
                finally:
                    spot_repair.clear_all_jobs()
        finally:
            if saved_mod is sentinel:
                sys.modules.pop("forge_h3.ui_continuation", None)
            else:
                sys.modules["forge_h3.ui_continuation"] = saved_mod
            if saved_attr is sentinel:
                if hasattr(forge_h3, "ui_continuation"):
                    delattr(forge_h3, "ui_continuation")
            else:
                forge_h3.ui_continuation = saved_attr
            if saved_ed_mod is sentinel:
                sys.modules.pop("forge_h3.ui_latent_editor", None)
            else:
                sys.modules["forge_h3.ui_latent_editor"] = saved_ed_mod
            if saved_ed_attr is sentinel:
                if hasattr(forge_h3, "ui_latent_editor"):
                    delattr(forge_h3, "ui_latent_editor")
            else:
                forge_h3.ui_latent_editor = saved_ed_attr


if __name__ == "__main__":
    unittest.main()
