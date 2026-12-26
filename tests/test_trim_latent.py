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
            # 124f = 37 latents across 2 window specs: [0, 22) and [22, 37)
            video = torch.randn(1, 24, 37, 4, 4)
            specs = [
                ext.window_spec_entry(0, 22, overlap_frames=0, prompt="beat one", seed=1),
                ext.window_spec_entry(22, 37, overlap_frames=22, prompt="beat two", seed=2),
            ]
            ext.save_full_clip_checkpoint(
                src, video, None, width=64, height=64, seed=1, window_specs=specs
            )

            # Trim to 90f (27 latents): window 1 untouched, window 2 clamped to [22, 27).
            out_path, _ = ext.trim_checkpoint(src, 90, allowed_roots=(real_out_dir,))
            self.assertEqual(Path(out_path).parent, real_out_dir.resolve())
            self.assertTrue(out_path.endswith("movie_trim90f.h3full.safetensors"))
            loaded = ext.load_checkpoint(out_path)
            self.assertTrue(loaded.is_full)
            self.assertEqual(loaded.frames, 90)
            self.assertEqual(tuple(loaded.video_latent.shape), (1, 24, 27, 4, 4))
            self.assertEqual(len(loaded.window_specs), 2)
            self.assertEqual(loaded.window_specs[0]["end_lat"], 22)
            self.assertEqual(loaded.window_specs[1]["start_lat"], 22)
            self.assertEqual(loaded.window_specs[1]["end_lat"], 27)
            self.assertEqual(loaded.window_specs[1]["prompt"], "beat two")

            # Trim to 56f (17 latents): window 2 dropped completely.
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
            video = torch.randn(1, 24, 22, 4, 4)  # 73f
            ext.save_single_window_checkpoint(ckpt, video, None, width=64, height=64, prompt="p", seed=1, frames=73)

            img = ext.extract_latent_preview_frame(ckpt, frame_index=38, taesd_folder=str(taesd_dir))
            self.assertIsNotNone(img)
            self.assertEqual(img.size, (64, 64))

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


if __name__ == "__main__":
    unittest.main()
