"""Automated privacy-leak, portable relative-path, 48 fps+Upscale, and OOM phase regression tests."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import forge_stubs
import numpy as np
import torch

from forge_h3 import (
    extend,
    integration,
    media,
    temporal_desmear,
    video_export,
    video_save,
)
from forge_h3.contracts import FPS, SAMPLE_RATE, GenerationRequest, H3Error
from forge_h3.native import oom_diag
from forge_h3.run_state import (
    ContinuationRunState,
    DesmearRunState,
    H3RunState,
    MediaRunState,
)


class PortablePathAndResolutionTests(unittest.TestCase):
    def test_portable_video_path_relative_and_cross_platform(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            t2i = root / "txt2img-videos"
            i2i = root / "img2img-videos"
            day = i2i / "2026-12-26"
            day.mkdir(parents=True)
            t2i.mkdir(parents=True)

            same_mp4 = t2i / "00042-12345.mp4"
            same_mp4.write_bytes(b"mp4")
            sub_mp4 = day / "00043-99999.mp4"
            sub_mp4.write_bytes(b"mp4")

            # Same directory -> basename
            self.assertEqual(
                extend.portable_video_path(same_mp4, base_dir=t2i, allowed_roots=(t2i, i2i)),
                "00042-12345.mp4",
            )
            # Cross-tab allowed root -> shortest POSIX relative path under that root
            self.assertEqual(
                extend.portable_video_path(sub_mp4, base_dir=t2i, allowed_roots=(root, t2i, i2i)),
                "2026-12-26/00043-99999.mp4",
            )
            # Re-exported helper in video_save matches extend
            self.assertIs(video_save.portable_video_path, extend.portable_video_path)

            # Relative Windows-style path normalized to POSIX
            self.assertEqual(
                extend.portable_video_path(r"2026-12-26\00043-99999.mp4", base_dir=t2i),
                "2026-12-26/00043-99999.mp4",
            )

            # Windows absolute paths computed on Linux too (case-insensitive drive/dir)
            self.assertEqual(
                extend.portable_video_path(
                    r"F:\sd-webui-forge-neo\outputs\txt2img-videos\2026-12-26\00042-12345.mp4",
                    base_dir=r"f:\SD-WebUI-Forge-Neo\outputs\txt2img-videos",
                ),
                "2026-12-26/00042-12345.mp4",
            )
            self.assertEqual(
                extend.portable_video_path(
                    r"F:\sd-webui-forge-neo\outputs\img2img-videos\2026-12-26\00099.mp4",
                    base_dir=r"F:\sd-webui-forge-neo\outputs\txt2img-videos",
                    allowed_roots=(
                        r"F:\sd-webui-forge-neo\outputs",
                        r"F:\sd-webui-forge-neo\outputs\img2img-videos",
                    ),
                ),
                "2026-12-26/00099.mp4",
            )

            # Legitimate output tree containing a `gradio` directory preserves dated subfolder relative path
            gradio_out = root / "gradio" / "outputs"
            gradio_day = gradio_out / "2026-12-26"
            gradio_day.mkdir(parents=True)
            gradio_mp4 = gradio_day / "00001.mp4"
            gradio_mp4.write_bytes(b"mp4")
            self.assertEqual(
                extend.portable_video_path(gradio_mp4, base_dir=gradio_out),
                "2026-12-26/00001.mp4",
            )
            gradio_state = extend.ContinuationState(
                path=gradio_out / "00001.h3cont.safetensors",
                video_latent=torch.zeros(1, 24, 7, 4, 4),
                audio_latent=None,
                frames=22,
                width=64,
                height=64,
                previous_video="2026-12-26/00001.mp4",
            )
            resolved_gradio, note_gradio = extend.resolve_previous_video(gradio_state, allowed_roots=(gradio_out,))
            self.assertEqual(note_gradio, "")
            self.assertEqual(resolved_gradio, gradio_mp4)

            # Opt-out preserves raw string verbatim
            raw_win = r"F:\Users\Alice\sd-webui-forge-neo\outputs\00042.mp4"
            self.assertEqual(
                extend.portable_video_path(raw_win, base_dir=t2i, relative=False),
                raw_win,
            )

    def test_portable_video_path_fuzz_never_leaks_host_or_gradio_temp_paths(self):
        sensitive_inputs = [
            (r"C:\Users\Alice\AppData\Local\Temp\gradio\9f8e7d6c\clip.mp4", "clip.mp4"),
            ("/tmp/gradio/deadbeef1234/upload.mp4", "upload.mp4"),
            ("/var/folders/ab/cd1234/T/gradio/5678/sample.mp4", "sample.mp4"),
            ("/home/alice/.cache/gradio/abc/cached.mp4", "cached.mp4"),
            ("/custom/gradio/deadbeefcafebabe/hashed.mp4", "hashed.mp4"),
            (r"\Users\Alice\clip.mp4", "clip.mp4"),
            (r"F:\Users\Alice\Documents\private\clip.mp4", "clip.mp4"),
            ("/home/alice/secret_project/clip.mp4", "clip.mp4"),
            (r"\\fileserver\users\alice\clip.mp4", "clip.mp4"),
            (r"C:\Users\Alice\AppData\Local\Temp\gradio\9f8e7d6c\\", ""),
            ("../../etc/passwd", ""),
            (r"..\..\Windows\System32\cmd.exe", ""),
            ("/home/alice/../../etc/shadow", ""),
            ("evil\x00.mp4", ""),
        ]
        forbidden_tokens = ("Alice", "alice", "Users", "AppData", "gradio", "fileserver", "C:", "F:", "..", "\\")
        for raw, expected in sensitive_inputs:
            with self.subTest(raw=raw):
                cleaned = extend.portable_video_path(raw, base_dir="/unrelated/outputs", allowed_roots=("/unrelated",))
                self.assertEqual(cleaned, expected)
                for token in forbidden_tokens:
                    self.assertNotIn(token, cleaned)

    def test_resolve_previous_video_relative_posix_windows_legacy_and_traversal_blocking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            t2i = root / "txt2img-videos"
            i2i = root / "img2img-videos"
            sub = i2i / "2026-12-26"
            outside = root / "outside"
            for d in (t2i, sub, outside):
                d.mkdir(parents=True)

            local_mp4 = t2i / "00001-local.mp4"
            local_mp4.write_bytes(b"local")
            cross_mp4 = sub / "00002-cross.mp4"
            cross_mp4.write_bytes(b"cross")
            outside_mp4 = outside / "secret.mp4"
            outside_mp4.write_bytes(b"secret")
            ckpt_path = t2i / "00001-local.h3cont.safetensors"

            def make_state(prev: str):
                return extend.ContinuationState(
                    path=ckpt_path,
                    video_latent=torch.zeros(1, 24, 7, 4, 4),
                    audio_latent=None,
                    frames=22,
                    width=64,
                    height=64,
                    previous_video=prev,
                )

            # 1. Relative path in ckpt.parent
            res, note = extend.resolve_previous_video(make_state("00001-local.mp4"), allowed_roots=(t2i, i2i))
            self.assertEqual(note, "")
            self.assertEqual(res, local_mp4)

            # 2. Subdir POSIX relative path in allowed_roots
            res, note = extend.resolve_previous_video(make_state("2026-12-26/00002-cross.mp4"), allowed_roots=(t2i, i2i))
            self.assertEqual(note, "")
            self.assertEqual(res, cross_mp4)

            # 3. Windows-backslash relative path resolved on Linux
            res, note = extend.resolve_previous_video(
                make_state(r"2026-12-26\00002-cross.mp4"), allowed_roots=(t2i, i2i)
            )
            self.assertEqual(note, "")
            self.assertEqual(res, cross_mp4)

            # 4. Legacy absolute path backward compatibility
            res, note = extend.resolve_previous_video(make_state(str(cross_mp4)), allowed_roots=(t2i, i2i))
            self.assertEqual(note, "")
            self.assertEqual(res, cross_mp4)

            # 5. Path traversal strictly rejected
            for attack in (
                "../../etc/passwd",
                "../outside/secret.mp4",
                r"..\outside\secret.mp4",
                "2026-12-26/../../outside/secret.mp4",
                f"{t2i}/../outside/secret.mp4",
            ):
                with self.subTest(attack=attack):
                    res, note = extend.resolve_previous_video(make_state(attack), allowed_roots=(t2i, i2i))
                    self.assertIsNone(res)
                    self.assertIn("path traversal blocked", note.lower())

            # 6. Symlink escaping allowed_roots blocked
            if hasattr(os, "symlink"):
                escape_link = t2i / "escape.mp4"
                try:
                    os.symlink(outside_mp4, escape_link)
                except OSError:
                    pass
                else:
                    res, note = extend.resolve_previous_video(make_state("escape.mp4"), allowed_roots=(t2i, i2i))
                    self.assertIsNone(res)
                    self.assertIn("outside", note.lower())

            # 7. Foreign Windows absolute/rooted paths on POSIX never accidentally join onto ckpt.parent
            if os.name != "nt":
                for win_rooted in (
                    r"F:\Users\Alice\outputs\00001-local.mp4",
                    r"\Users\Alice\clip.mp4",
                    r"\00001-local.mp4",
                ):
                    with self.subTest(win_rooted=win_rooted):
                        res, note = extend.resolve_previous_video(make_state(win_rooted), allowed_roots=(t2i, i2i))
                        self.assertIsNone(res)
                        self.assertIn("not found", note.lower())

    def test_trim_checkpoint_stores_portable_relative_previous_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp).resolve() / "outputs"
            out_dir.mkdir()
            src_mp4 = out_dir / "clip.mp4"
            src_mp4.write_bytes(b"mp4")
            src_ckpt = out_dir / "clip.h3cont.safetensors"
            video = torch.zeros(1, 24, 22, 4, 4)  # 73 frames
            extend.save_single_window_checkpoint(
                src_ckpt, video, None, width=64, height=64, prompt="p", seed=1, frames=73,
                previous_video="clip.mp4",
            )

            def fake_trim(_src, dst, _keep, ffmpeg=""):
                Path(dst).write_bytes(b"trimmed")
                return Path(dst)

            with patch.object(media, "trim_video", side_effect=fake_trim):
                trimmed_rel, trimmed_mp4 = extend.trim_checkpoint(
                    src_ckpt, 56, allowed_roots=(out_dir,), relative_paths=True
                )
                loaded_rel = extend.load_checkpoint(trimmed_rel)
                self.assertEqual(loaded_rel.previous_video, Path(trimmed_mp4).name)
                resolved, note = extend.resolve_previous_video(loaded_rel, allowed_roots=(out_dir,))
                self.assertEqual(note, "")
                self.assertEqual(resolved, Path(trimmed_mp4).resolve())

                trimmed_abs, trimmed_mp4_2 = extend.trim_checkpoint(
                    src_ckpt, 39, allowed_roots=(out_dir,), relative_paths=False
                )
                loaded_abs = extend.load_checkpoint(trimmed_abs)
                self.assertEqual(loaded_abs.previous_video, str(Path(trimmed_mp4_2)))

    def test_video_save_respects_h3_relative_paths_toggle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            manual_dir = root / "videos"
            img2img_dir = root / "img2img-videos"
            img2img_dir.mkdir(parents=True)

            mp4 = img2img_dir / "00000-42-clip.mp4"
            mp4.write_bytes(b"video")
            ckpt = img2img_dir / f"00000-42-clip{extend.SUFFIX}"
            extend.save_checkpoint(
                ckpt,
                torch.zeros(1, 24, 7, 4, 4),
                None,
                frames=22,
                width=64,
                height=64,
                seed=42,
                previous_video="00000-42-clip.mp4",
                window_index=1,
                total_frames=22,
                direction=extend.DIRECTION_BACKWARD,
            )
            opts = types.SimpleNamespace(
                outdir_samples="",
                outdir_videos=str(manual_dir),
                use_save_to_dirs_for_ui=False,
                directories_filename_pattern="[date]",
                h3_relative_paths=False,
            )
            fake_gr = forge_stubs.module("gradio", update=lambda **kw: {"__update__": True, **kw})
            shared = forge_stubs.module("modules.shared", opts=opts)
            ui_common = forge_stubs.module("modules.ui_common", plaintext_to_html=lambda t: t)
            modules = forge_stubs.module("modules", shared=shared, ui_common=ui_common)
            with patch.dict(
                sys.modules,
                {"gradio": fake_gr, "modules": modules, "modules.shared": shared, "modules.ui_common": ui_common},
            ):
                update_abs, _ = video_save.save_h3_video_files(
                    {"h3_video_path": str(mp4), "h3_saved_files": [str(mp4), str(ckpt)]}
                )
                saved_abs_ckpt = extend.load_checkpoint(update_abs["value"][1])
                self.assertEqual(saved_abs_ckpt.previous_video, str(Path(update_abs["value"][0]).resolve()))
                self.assertEqual(saved_abs_ckpt.direction, extend.DIRECTION_BACKWARD)

                opts.h3_relative_paths = True
                update_rel, _ = video_save.save_h3_video_files(
                    {"h3_video_path": str(mp4), "h3_saved_files": [str(mp4), str(ckpt)]}
                )
                saved_rel_ckpt = extend.load_checkpoint(update_rel["value"][1])
                self.assertEqual(saved_rel_ckpt.previous_video, Path(update_rel["value"][0]).name)
                resolved, note = extend.resolve_previous_video(saved_rel_ckpt)
                self.assertEqual(note, "")
                self.assertEqual(resolved, Path(update_rel["value"][0]).resolve())


class MP4MetadataAndSidecarPrivacyTests(unittest.TestCase):
    def _run_write_video(
        self,
        tmp_dir: Path,
        *,
        embed_meta: bool,
        relative_paths: bool = True,
        with_upscale: bool = False,
        desmear_48fps: bool = False,
    ):
        target = tmp_dir / "00001-7-clip.mp4"
        n_frames = 44 if desmear_48fps else 22
        gen = types.SimpleNamespace(
            seed=7,
            frames=torch.zeros((n_frames, 3, 64, 64)),
            waveform=torch.zeros((2, round(22 / FPS * SAMPLE_RATE))),
            video_latent=torch.zeros((1, 24, 7, 4, 4)),
            audio_latent=torch.zeros((1, 32, 2, 37)),
        )
        req = GenerationRequest(width=64, height=64, frames=22, mode="fl2va", include_audio=True)
        secret_infotext = "PRIVATE_PROMPT_XYZ <lora:secret_lora:0.85>\nSteps: 8, Seed: 7"
        desmear_cfg = (
            temporal_desmear.DesmearSettings(
                mode=temporal_desmear.MODE_FULL_2X,
                steps=2,
                output_48fps=True,
            )
            if desmear_48fps
            else None
        )
        fake_p = types.SimpleNamespace(prompt="PRIVATE_PROMPT_XYZ <lora:secret_lora:0.85>", negative_prompt="PRIVATE_NEG", steps=8, sampler_name="Euler", scheduler="Simple", cfg_scale=1.0, h3_state=H3RunState(media=MediaRunState(upscale={"upscaler": "4x-UltraSharp", "scale": 2.0} if with_upscale else None), continuation=ContinuationRunState(settings=extend.ContinuationSettings(save_latent=True)), desmear=DesmearRunState(settings=desmear_cfg, model_path="fake_temporal.safetensors" if desmear_48fps else None)))
        processed = types.SimpleNamespace(infotexts=[secret_infotext], info=secret_infotext, comments="", video_path="")
        opts = types.SimpleNamespace(
            h3_ffmpeg_path="",
            h3_embed_mp4_metadata=embed_meta,
            h3_relative_paths=relative_paths,
            outdir_videos=str(tmp_dir / "videos"),
            outdir_samples="",
        )
        fake_shared = types.SimpleNamespace(opts=opts, state=types.SimpleNamespace(interrupted=False))
        export_calls: list[dict] = []

        def fake_export(frames, audio, output, **kwargs):
            export_calls.append({"frames": frames, "audio": audio, "output": Path(output), **kwargs})
            Path(output).write_bytes(b"mp4")
            return str(output)

        with (
            patch.dict(sys.modules, {"modules": types.SimpleNamespace(shared=fake_shared), "modules.shared": fake_shared}),
            patch.object(video_export, "video_target", return_value=target),
            patch.object(video_export, "export_video", side_effect=fake_export),
            patch.object(integration.upscale_module, "free_vram", lambda: None),
            patch.object(integration.upscale_module, "frame_function", lambda _chosen: (lambda frame: frame)),
        ):
            integration._write_video(fake_p, processed, req, gen)
        return target, export_calls, processed

    def test_embed_mp4_metadata_false_writes_empty_infotext_on_all_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _, calls_off, _ = self._run_write_video(root, embed_meta=False, with_upscale=True)
            self.assertEqual(len(calls_off), 2)
            for call in calls_off:
                self.assertEqual(call["infotext"], "")
                self.assertNotIn("PRIVATE_PROMPT", call["infotext"])
                self.assertNotIn("secret_lora", call["infotext"])

            _, calls_on, _ = self._run_write_video(root, embed_meta=True, with_upscale=True)
            self.assertEqual(len(calls_on), 2)
            for call in calls_on:
                self.assertIn("PRIVATE_PROMPT_XYZ", call["infotext"])
                self.assertIn("secret_lora", call["infotext"])

    def test_embed_mp4_metadata_false_on_continuation_stitch_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            prev_mp4 = root / "prev.mp4"
            prev_mp4.write_bytes(b"prev")
            target = root / "next.mp4"
            cont_src = extend.ContinuationState(
                path=root / "prev.h3cont.safetensors",
                video_latent=torch.zeros(1, 24, 12, 4, 4),
                audio_latent=None,
                frames=39,
                width=64,
                height=64,
                previous_video="prev.mp4",
                window_index=1,
                total_frames=39,
            )
            gen = types.SimpleNamespace(
                seed=9,
                frames=torch.zeros((39, 3, 64, 64)),
                waveform=None,
                video_latent=torch.zeros((1, 24, 12, 4, 4)),
                audio_latent=None,
            )
            req = GenerationRequest(width=64, height=64, frames=39, mode="fl2va", include_audio=False)
            secret = "TOP_SECRET_PROMPT <lora:hidden_lora:1.0>"
            fake_p = types.SimpleNamespace(prompt=secret, negative_prompt="", steps=8, sampler_name="Euler", scheduler="Simple", cfg_scale=1.0, h3_state=H3RunState(continuation=ContinuationRunState(settings=extend.ContinuationSettings(
                    save_latent=True,
                    continue_from=str(cont_src.path),
                    overlap_frames=22,
                    crossfade_frames=0,
                    stitch_previous=True,
                ), source=cont_src)))
            processed = types.SimpleNamespace(infotexts=[secret], info=secret, comments="", video_path="")
            opts = types.SimpleNamespace(
                h3_ffmpeg_path="",
                h3_embed_mp4_metadata=False,
                h3_relative_paths=True,
                outdir_videos=str(root / "videos"),
                outdir_samples="",
            )
            fake_shared = types.SimpleNamespace(opts=opts, state=types.SimpleNamespace(interrupted=False))
            seen_infotexts: list[str] = []

            def fake_export(_f, _a, out, **kw):
                seen_infotexts.append(kw.get("infotext", ""))
                Path(out).write_bytes(b"seg")
                return str(out)

            def fake_stitch(_a, _b, out, **kw):
                seen_infotexts.append(kw.get("infotext", ""))
                Path(out).write_bytes(b"stitched")
                return str(out)

            with (
                patch.dict(sys.modules, {"modules": types.SimpleNamespace(shared=fake_shared), "modules.shared": fake_shared}),
                patch.object(video_export, "video_target", return_value=target),
                patch.object(video_export, "export_video", side_effect=fake_export),
                patch.object(video_export, "stitch_videos", side_effect=fake_stitch),
            ):
                integration._write_video(fake_p, processed, req, gen)

            self.assertTrue(seen_infotexts)
            self.assertTrue(all(text == "" for text in seen_infotexts))
            saved_ckpt = extend.load_checkpoint(extend.continuation_path_for(target))
            self.assertEqual(saved_ckpt.previous_video, Path(processed.video_path).name)
            self.assertNotIn(str(root), saved_ckpt.previous_video)

    def test_upscale_48fps_passes_export_fps_and_syncs_audio_duration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _, calls, _ = self._run_write_video(root, embed_meta=True, with_upscale=True, desmear_48fps=True)
            self.assertEqual(len(calls), 2)
            primary_call, upscale_call = calls
            self.assertEqual(primary_call["fps"], 48)
            self.assertEqual(upscale_call["fps"], 48)
            self.assertTrue(upscale_call["output"].name.endswith("-upscaled.mp4"))
            self.assertEqual(len(upscale_call["frames"]), 44)

            # Verify media.export_video at fps=48 computes 48 fps framerate & exact 44/48 s audio sample count.
            seen_cmd: list[str] = []
            seen_wave_samples: list[int] = []

            class FakeStdin:
                def write(self, _data):
                    pass

                def close(self):
                    pass

            class FakePopen:
                def __init__(self, cmd, **_kw):
                    seen_cmd.extend(cmd)
                    Path(cmd[-1]).write_bytes(b"mp4")
                    self.stdin = FakeStdin()
                    self.returncode = 0

                def wait(self, timeout=None):
                    return 0

                def kill(self):
                    pass

            frames = np.zeros((44, 16, 16, 3), dtype=np.uint8)
            audio = np.zeros((2, round(22 / 24 * SAMPLE_RATE)), dtype=np.float32)
            out_mp4 = root / "upscaled_48.mp4"
            with (
                patch.object(media, "find_ffmpeg", return_value="ffmpeg"),
                patch.object(media, "_write_wave", side_effect=lambda _a, _p, samples: seen_wave_samples.append(samples)),
                patch.object(media.subprocess, "Popen", side_effect=FakePopen),
            ):
                media.export_video(frames, audio, out_mp4, fps=48, infotext="")
            self.assertEqual(seen_cmd[seen_cmd.index("-framerate") + 1], "48")
            self.assertEqual(seen_wave_samples, [round(44 / 48 * SAMPLE_RATE)])
            # Empty infotext writes empty comment=
            self.assertEqual(seen_cmd[seen_cmd.index("-metadata") + 1], "comment=")

    def test_strip_metadata_command_atomic_replace_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            src = root / "in.mp4"
            dst = root / "out.mp4"
            src.write_bytes(b"original-with-meta")
            seen_cmds: list[list[str]] = []

            def fake_run(cmd, **_kw):
                seen_cmds.append(cmd)
                Path(cmd[-1]).write_bytes(b"stripped-bytes")
                return types.SimpleNamespace(returncode=0, stderr=b"")

            with (
                patch.object(media, "find_ffmpeg", return_value="ffmpeg"),
                patch.object(media.subprocess, "run", side_effect=fake_run),
            ):
                res = media.strip_metadata(src, dst)
                self.assertEqual(res, dst.resolve())
                self.assertEqual(dst.read_bytes(), b"stripped-bytes")
                cmd = seen_cmds[-1]
                self.assertIn("-c", cmd)
                self.assertEqual(cmd[cmd.index("-c") + 1], "copy")
                self.assertIn("-map_metadata", cmd)
                self.assertEqual(cmd[cmd.index("-map_metadata") + 1], "-1")
                self.assertIn("-movflags", cmd)
                self.assertEqual(cmd[cmd.index("-movflags") + 1], "+faststart")

                # In-place strip (src == dst) succeeds atomically without leaving scratch dirs
                media.strip_metadata(src, src)
                self.assertEqual(src.read_bytes(), b"stripped-bytes")
                self.assertEqual(sorted(p.name for p in root.iterdir()), ["in.mp4", "out.mp4"])

            with self.assertRaises(H3Error):
                media.strip_metadata(root / "missing.mp4", dst)

            with (
                patch.object(media, "find_ffmpeg", return_value="ffmpeg"),
                patch.object(
                    media.subprocess,
                    "run",
                    return_value=types.SimpleNamespace(returncode=1, stderr=b"boom"),
                ),
            ):
                with self.assertRaisesRegex(H3Error, "metadata strip failed"):
                    media.strip_metadata(src, root / "fail.mp4")
                self.assertFalse((root / "fail.mp4").exists())

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/FFprobe required")
    def test_strip_metadata_real_ffmpeg_removes_comment_tag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            frames = np.zeros((6, 32, 32, 3), dtype=np.uint8)
            raw_mp4 = root / "tagged.mp4"
            clean_mp4 = root / "clean.mp4"
            media.export_video(frames, None, raw_mp4, infotext="SECRET_PROMPT <lora:hidden:1.0>")
            media.strip_metadata(raw_mp4, clean_mp4)
            probed = json.loads(
                subprocess.check_output(
                    [shutil.which("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(clean_mp4)]
                )
            )
            tags = probed.get("format", {}).get("tags", {})
            self.assertNotIn("comment", tags)
            self.assertNotIn("SECRET_PROMPT", json.dumps(probed))
            self.assertNotIn("hidden", json.dumps(probed))

    def test_sidecar_redacts_gradio_temp_paths_and_host_usernames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            out_mp4 = root / "00001-clip.mp4"
            req = GenerationRequest(width=64, height=64, frames=22, mode="fl2va", include_audio=False)
            gen = types.SimpleNamespace(seed=7)
            fake_p = types.SimpleNamespace(
                prompt="a cat",
                negative_prompt="",
                steps=8,
                sampler_name="Euler",
                scheduler="Simple",
                cfg_scale=1.0,
            )
            cont = extend.ContinuationSettings(save_latent=True, direction=extend.DIRECTION_BRIDGE)

            gradio_prev = r"C:\Users\Alice\AppData\Local\Temp\gradio\a1b2c3d4\start_clip.mp4"
            gradio_end = "/tmp/gradio/deadbeef/end_clip.mp4"

            sidecar_path = integration._write_video_sidecar(
                out_mp4,
                p=fake_p,
                request=req,
                generation=gen,
                continuation=cont,
                cont_source=None,
                vh=None,
                export_frames=np.zeros((22, 64, 64, 3), dtype=np.uint8),
                export_audio=None,
                total_frames=22,
                info_text="a cat",
                last_seed=7,
                saved_window_index=2,
                stitched_prev=gradio_prev,
                stitched_end=gradio_end,
                bridge_completed=True,
                relative_paths=True,
                video_roots=(root,),
            )
            data = json.loads(sidecar_path.read_text(encoding="utf-8"))
            self.assertEqual(data["continuation"]["previous_video"], "start_clip.mp4")
            self.assertEqual(data["continuation"]["end_video"], "end_clip.mp4")
            raw_json = sidecar_path.read_text(encoding="utf-8")
            for forbidden in ("Alice", "AppData", "Temp", "gradio", "a1b2c3d4", "deadbeef", "C:"):
                self.assertNotIn(forbidden, raw_json)

            # Opt-out preserves raw paths for legacy tooling
            sidecar_abs = integration._write_video_sidecar(
                out_mp4,
                p=fake_p,
                request=req,
                generation=gen,
                continuation=cont,
                cont_source=None,
                vh=None,
                export_frames=np.zeros((22, 64, 64, 3), dtype=np.uint8),
                export_audio=None,
                total_frames=22,
                info_text="a cat",
                last_seed=7,
                saved_window_index=2,
                stitched_prev=gradio_prev,
                stitched_end=gradio_end,
                bridge_completed=True,
                relative_paths=False,
                video_roots=(root,),
            )
            data_abs = json.loads(sidecar_abs.read_text(encoding="utf-8"))
            self.assertEqual(data_abs["continuation"]["previous_video"], gradio_prev)
            self.assertEqual(data_abs["continuation"]["end_video"], gradio_end)


class SettingsAndABITests(unittest.TestCase):
    def test_scripts_forge_h3_registers_privacy_options_and_abi_untouched(self):
        self.assertEqual(integration.PANEL_DESMEAR.stop, 62)
        self.assertEqual(integration.PANEL_CONT_EXTRAS.stop, 67)
        self.assertEqual(integration.PANEL_ASYNC_PREFETCH, 67)

        added: dict[str, object] = {}

        class FakeOptionInfo:
            def __init__(self, default, label, *args, section=None, **kwargs):
                self.default = default
                self.label = label
                self.section = section
                self.extra_info = ""

            def info(self, text):
                self.extra_info = text
                return self

        fake_opts = types.SimpleNamespace(add_option=lambda key, opt: added.__setitem__(key, opt))
        fake_shared = types.SimpleNamespace(opts=fake_opts, OptionInfo=FakeOptionInfo)
        fake_callbacks = types.SimpleNamespace(
            on_ui_settings=lambda fn: None,
            on_before_ui=lambda fn: None,
            on_after_component=lambda fn: None,
            on_ui_tabs=lambda fn: None,
            on_app_started=lambda fn: None,
            on_script_unloaded=lambda fn: None,
            on_infotext_pasted=lambda fn: None,
        )
        fake_scripts = types.SimpleNamespace(Script=type("Script", (), {}), AlwaysVisible=object(), MEDIA_TABS=())
        fake_gr = types.SimpleNamespace(Radio=object, Slider=object)
        fake_modules = types.SimpleNamespace(
            script_callbacks=fake_callbacks, scripts=fake_scripts, shared=fake_shared
        )

        script_path = Path(__file__).resolve().parents[1] / "scripts" / "forge_h3.py"
        spec = importlib.util.spec_from_file_location("_test_forge_h3_script", script_path)
        mod = importlib.util.module_from_spec(spec)
        with (
            patch.dict(
                sys.modules,
                {
                    "gradio": fake_gr,
                    "modules": fake_modules,
                    "modules.script_callbacks": fake_callbacks,
                    "modules.scripts": fake_scripts,
                    "modules.shared": fake_shared,
                },
            ),
            patch("forge_h3.reforge.available", return_value=False),
            patch("forge_h3.native.compat.check", return_value=["skip"]),
            patch("forge_h3.native.compat.report", return_value=None),
        ):
            spec.loader.exec_module(mod)
            mod.settings()

        self.assertIn("h3_embed_mp4_metadata", added)
        self.assertTrue(added["h3_embed_mp4_metadata"].default)
        self.assertEqual(added["h3_embed_mp4_metadata"].section, ("forge_h3", "MiniMax H3"))

        self.assertIn("h3_relative_paths", added)
        self.assertTrue(added["h3_relative_paths"].default)
        self.assertEqual(added["h3_relative_paths"].section, ("forge_h3", "MiniMax H3"))


class OOMDiagPhaseCoverageTests(unittest.TestCase):
    def test_text_encode_and_video_vae_encode_phases_and_exception_cleanup(self):
        stubs = forge_stubs.engine_modules()
        with patch.dict(sys.modules, stubs):
            import importlib

            sys.modules.pop("forge_h3.native.engine", None)
            engine_mod = importlib.import_module("forge_h3.native.engine")
            engine = object.__new__(engine_mod.MiniMaxH3Engine)
            engine.variant = "h3"
            engine.mode = "fl2va"
            engine.first_frame = None
            engine.last_frame = None
            engine.references = []
            engine.reference_videos = []
            engine.reference_audios = []
            engine.frame_instruction = 0
            engine.blank_window = None
            engine.positive_states = None

            seen_phases: list[str] = []

            class FakeTextEngine:
                def working_memory(self, _pics, _blocks):
                    return 0

                def __call__(self, prompt, **_kw):
                    seen_phases.append(oom_diag.current_phase())
                    if prompt == ["OOM"]:
                        raise RuntimeError("CUDA out of memory")
                    return [torch.zeros((1, 4, 8))]

            class FakeVideoVAE:
                def encode(self, pixels, device=None):
                    seen_phases.append(oom_diag.current_phase())
                    if pixels.shape[2] == 2:
                        raise RuntimeError("CUDA out of memory")
                    return torch.zeros((1, 24, 1, 2, 2))

            engine.text_processing_engine_h3 = FakeTextEngine()
            engine.forge_objects = types.SimpleNamespace(
                clip=types.SimpleNamespace(patcher=object()),
                vae=types.SimpleNamespace(
                    patcher=object(),
                    device=torch.device("cpu"),
                    vae_dtype=torch.float32,
                    first_stage_model=FakeVideoVAE(),
                ),
            )

            # 1. text_encode normal + OOM unwind
            engine.get_learned_conditioning(["hello"])
            self.assertEqual(seen_phases[-1], "text_encode")
            self.assertEqual(oom_diag.current_phase(), "")
            with self.assertRaises(RuntimeError):
                engine.get_learned_conditioning(["OOM"])
            self.assertEqual(seen_phases[-1], "text_encode")
            self.assertEqual(oom_diag.current_phase(), "")

            # 2. video_vae_encode via _encode_images normal + OOM unwind
            engine._encode_images([torch.zeros((1, 32, 32, 3))])
            self.assertEqual(seen_phases[-1], "video_vae_encode")
            self.assertEqual(oom_diag.current_phase(), "")

            # 3. video_vae_encode via _encode_video normal + OOM unwind
            engine._encode_video(torch.zeros((1, 32, 32, 3)))
            self.assertEqual(seen_phases[-1], "video_vae_encode")
            self.assertEqual(oom_diag.current_phase(), "")
            with self.assertRaises(RuntimeError):
                engine._encode_video(torch.zeros((2, 32, 32, 3)))
            self.assertEqual(seen_phases[-1], "video_vae_encode")
            self.assertEqual(oom_diag.current_phase(), "")

    def test_better_sound_phase_and_nesting_and_exception_cleanup(self):
        from forge_h3.native import better_sound

        seen_phases: list[str] = []

        class FakeDiT:
            def __init__(self, fail=False):
                self.fail = fail

            def condition_payload(self, *_args):
                return {}

            def forward_streams(self, x, *_args, **_kw):
                seen_phases.append(oom_diag.current_phase())
                if self.fail:
                    raise RuntimeError("CUDA out of memory")
                return [torch.zeros_like(x[0]), torch.zeros_like(x[1])]

        def run_case(fail: bool):
            unet = types.SimpleNamespace(
                model=types.SimpleNamespace(
                    diffusion_model=FakeDiT(fail=fail),
                    computation_dtype=torch.float32,
                    memory_required=lambda _s: 0,
                )
            )
            generation = types.SimpleNamespace(seed=1, refs=[], vision_spans=[], keyframes=[])

            def fake_encode_video(frames):
                with oom_diag.phase("video_vae_encode"):
                    seen_phases.append(oom_diag.current_phase())
                return torch.zeros((1, 24, 2, frames.shape[1] // 16, frames.shape[2] // 16))

            engine = types.SimpleNamespace(
                generation=generation,
                positive_states=torch.ones(4, 8),
                forge_objects_original=types.SimpleNamespace(unet=unet),
                first_frame=None,
                last_frame=None,
                _encode_video=fake_encode_video,
                _encode_images=lambda _imgs: [],
            )
            fake_mm = types.SimpleNamespace(
                load_models_gpu=lambda _m, memory_required=0: None,
                get_torch_device=lambda: torch.device("cpu"),
            )
            with (
                patch.dict(
                    sys.modules,
                    {
                        "backend": types.SimpleNamespace(memory_management=fake_mm),
                        "backend.memory_management": fake_mm,
                    },
                ),
                patch("builtins.print"),
            ):
                return better_sound.redo_with_engine(engine, torch.zeros((3, 5, 64, 64)), torch.zeros((1, 32, 2, 8)))

        run_case(fail=False)
        self.assertIn("better_sound > video_vae_encode", seen_phases)
        self.assertIn("better_sound", seen_phases)
        self.assertEqual(oom_diag.current_phase(), "")

        seen_phases.clear()
        with self.assertRaises(RuntimeError):
            run_case(fail=True)
        self.assertIn("better_sound", seen_phases)
        self.assertEqual(oom_diag.current_phase(), "")

    def test_oom_diag_scrubs_unc_windows_and_posix_paths(self):
        cleaned = oom_diag.sanitize_message(
            r"Failed reading \\nas01\private\alice\model.safetensors and F:\Users\Alice\a.mp4 and /home/alice/b.mp4"
        )
        for forbidden in ("nas01", "alice", "Alice", "model.safetensors", "a.mp4", "b.mp4"):
            self.assertNotIn(forbidden, cleaned)
        self.assertEqual(cleaned.count("<path>"), 3)


if __name__ == "__main__":
    unittest.main()
