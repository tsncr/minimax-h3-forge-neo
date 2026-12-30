"""Where the H3 video goes and what it is called: Forge Neo's own video folder and image naming rules (#14)."""

import json
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import forge_stubs
import torch

from forge_h3 import extend, integration


class FilenameGenerator:
    """modules.images.FilenameGenerator, for the few patterns these tests use."""

    def __init__(self, p, seed, prompt, image, zip=False, basename=""):
        self.seed, self.prompt = seed, prompt

    def apply(self, text):
        values = {"seed": self.seed, "date": "2026-12-06", "prompt_spaces": self.prompt,
                  "prompt_words": " ".join(self.prompt.split()[:3])}
        return re.sub(r"\[(\w+)\]", lambda m: str(values.get(m.group(1), m.group(0))), text)


def get_next_sequence_number(path, basename):
    # modules.images: the highest leading number among the folder's files, plus one
    result = -1
    for name in os.listdir(path):
        try:
            result = max(int(os.path.splitext(name)[0].split("-")[0]), result)
        except ValueError:
            pass
    return result + 1


class P:
    prompt = "a bird takes off"
    prompts = ["a bird takes off"]

    def __init__(self, **override):
        self.override_settings = override


class VideoTargetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.opts = types.SimpleNamespace(outdir_samples="", outdir_videos=str(self.root / "videos"), save_to_dirs=False,
                                          directories_filename_pattern="[date]", samples_filename_pattern="",
                                          save_images_add_number=True)
        images = forge_stubs.module("modules.images", FilenameGenerator=FilenameGenerator,
                                    get_next_sequence_number=get_next_sequence_number)
        shared = forge_stubs.module("modules.shared", opts=self.opts)
        modules = forge_stubs.module("modules", images=images, shared=shared)
        stubs = patch.dict(sys.modules, {"modules": modules, "modules.images": images, "modules.shared": shared})
        stubs.start()
        self.addCleanup(stubs.stop)

    def test_videos_folder_with_a_counter_that_keeps_counting(self):
        first = integration.video_target(P(), 123)
        self.assertEqual(first, (self.root / "txt2img-videos" / "00000-123-a bird takes off.mp4").resolve())
        first.write_bytes(b"")
        first.with_suffix(".json").write_text("{}")
        Path(str(first).replace(".mp4", "-upscaled.mp4")).write_bytes(b"")
        self.assertEqual(integration.video_target(P(), 7).name, "00001-7-a bird takes off.mp4")

    def test_img2img_uses_img2img_videos_folder(self):
        from forge_h3.run_state import ensure_run_state

        p = P()
        ensure_run_state(p).is_img2img = True
        target = integration.video_target(p, 99)
        self.assertEqual(target, (self.root / "img2img-videos" / "00000-99-a bird takes off.mp4").resolve())

        # Fallback to init_images when h3_is_img2img is absent
        p2 = P()
        p2.init_images = ["dummy"]
        self.assertEqual(integration.video_target(p2, 100).parent, (self.root / "img2img-videos").resolve())

    def test_custom_non_videos_outdir_nests_tab_folders(self):
        from forge_h3.run_state import ensure_run_state

        self.opts.outdir_videos = str(self.root / "clips")
        t2i = integration.video_target(P(), 1)
        p_i2i = P()
        ensure_run_state(p_i2i).is_img2img = True
        i2i = integration.video_target(p_i2i, 2)
        self.assertEqual(t2i.parent, (self.root / "clips" / "txt2img-videos").resolve())
        self.assertEqual(i2i.parent, (self.root / "clips" / "img2img-videos").resolve())
        self.assertEqual(integration.video_output_dirs(self.opts)[2], self.root / "clips")

    def test_image_subfolders_and_pattern(self):
        self.opts.save_to_dirs = True
        target = integration.video_target(P(), 42)
        self.assertEqual(target, (self.root / "txt2img-videos" / "2026-12-06" / "00000-42.mp4").resolve())
        self.opts.samples_filename_pattern = "[seed]-[prompt_words]"
        self.assertEqual(integration.video_target(P(), 42).name, "00000-42-a bird takes.mp4")
        # a pattern given with the request wins, as for images
        self.assertEqual(integration.video_target(P(samples_filename_pattern="h3-[seed]"), 42).name, "00000-h3-42.mp4")

    def test_single_output_directory_wins(self):
        self.opts.outdir_samples = str(self.root / "all")
        self.assertEqual(integration.video_target(P(), 1).parent, (self.root / "all").resolve())

    def test_without_the_counter_a_repeated_name_gets_a_suffix(self):
        self.opts.save_images_add_number = False
        self.opts.samples_filename_pattern = "[seed]"
        first = integration.video_target(P(), 5)
        self.assertEqual(first.name, "5.mp4")
        first.write_bytes(b"")
        self.assertEqual(integration.video_target(P(), 5).name, "5-1.mp4")


class ManualSaveVideoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manual_dir = self.root / "videos"
        self.txt2img_dir = self.root / "txt2img-videos"
        self.img2img_dir = self.root / "img2img-videos"
        self.img2img_dir.mkdir(parents=True)
        self.opts = types.SimpleNamespace(
            outdir_samples="",
            outdir_videos=str(self.manual_dir),
            use_save_to_dirs_for_ui=False,
            directories_filename_pattern="[date]",
        )
        fake_gr = forge_stubs.module("gradio", update=lambda **kw: {"__update__": True, **kw})
        images = forge_stubs.module("modules.images", FilenameGenerator=FilenameGenerator)
        shared = forge_stubs.module("modules.shared", opts=self.opts)
        ui_common = forge_stubs.module(
            "modules.ui_common",
            plaintext_to_html=lambda text: f"<p>{text}</p>",
            save_files=lambda js_data, imgs, make_zip, idx: ("ORIG", js_data, imgs, make_zip, idx),
        )
        processing = forge_stubs.module("modules.processing")

        class FakeProcessed:
            def js(self):
                return json.dumps({"prompt": "hi", "seed": 7})

        processing.Processed = FakeProcessed
        self.FakeProcessed = FakeProcessed
        self.ui_common = ui_common
        modules = forge_stubs.module(
            "modules", images=images, shared=shared, ui_common=ui_common, processing=processing
        )
        stubs = patch.dict(sys.modules, {
            "gradio": fake_gr,
            "modules": modules,
            "modules.images": images,
            "modules.shared": shared,
            "modules.ui_common": ui_common,
            "modules.processing": processing,
        })
        stubs.start()
        self.addCleanup(stubs.stop)

    def _make_clip(self, folder: Path, stem: str = "00000-42-clip"):
        folder.mkdir(parents=True, exist_ok=True)
        mp4 = folder / f"{stem}.mp4"
        mp4.write_bytes(b"video-bytes")
        sidecar = folder / f"{stem}.json"
        sidecar.write_text(json.dumps({"prompt": "clip"}), encoding="utf-8")
        ckpt = folder / f"{stem}{extend.SUFFIX}"
        extend.save_checkpoint(
            ckpt,
            torch.full((1, 24, 7, 8, 8), 0.25),
            torch.full((1, 32, 2, 37), 0.5),
            frames=22, width=128, height=128, seed=42,
            previous_video=str(mp4.resolve()), window_index=1, total_frames=22,
        )
        return mp4, sidecar, ckpt

    def test_copies_mp4_json_and_latent_with_rewritten_previous_video(self):
        mp4, sidecar, ckpt = self._make_clip(self.img2img_dir)
        update, html = integration.save_h3_video_files({
            "h3_video_path": str(mp4),
            "h3_saved_files": [str(mp4), str(sidecar), str(ckpt)],
            "prompt": "clip",
            "seed": 42,
        })
        self.assertTrue(update["visible"])
        saved = [Path(p) for p in update["value"]]
        self.assertEqual([p.name for p in saved], [
            "00000-42-clip.mp4",
            "00000-42-clip.json",
            f"00000-42-clip{extend.SUFFIX}",
        ])
        self.assertTrue(all(p.parent == self.manual_dir.resolve() for p in saved))
        self.assertEqual(saved[0].read_bytes(), b"video-bytes")
        self.assertEqual(json.loads(saved[1].read_text(encoding="utf-8"))["prompt"], "clip")
        copied_state = extend.load_checkpoint(saved[2])
        self.assertEqual(copied_state.previous_video, saved[0].name)
        resolved_prev, note = extend.resolve_previous_video(copied_state)
        self.assertEqual(note, "")
        self.assertEqual(resolved_prev, saved[0].resolve())
        self.assertIn("00000-42-clip.mp4", html)

    def test_collision_suffixes_all_sidecars_and_zip(self):
        mp4, sidecar, ckpt = self._make_clip(self.img2img_dir)
        payload = {
            "h3_video_path": str(mp4),
            "h3_saved_files": [str(mp4), str(sidecar), str(ckpt)],
        }
        first, _ = integration.save_h3_video_files(payload)
        second, _ = integration.save_h3_video_files(payload)
        zipped, _ = integration.save_h3_video_files(payload, do_make_zip=True)
        self.assertEqual(Path(first["value"][0]).name, "00000-42-clip.mp4")
        self.assertEqual([Path(p).name for p in second["value"]], [
            "00000-42-clip-1.mp4",
            "00000-42-clip-1.json",
            f"00000-42-clip-1{extend.SUFFIX}",
        ])
        self.assertEqual(Path(zipped["value"][0]).name, "00000-42-clip-2.zip")
        with ZipFile(zipped["value"][0], "r") as zf:
            self.assertEqual(sorted(zf.namelist()), sorted([
                "00000-42-clip-2.mp4",
                "00000-42-clip-2.json",
                f"00000-42-clip-2{extend.SUFFIX}",
            ]))
        copied_state = extend.load_checkpoint(zipped["value"][3])
        self.assertEqual(copied_state.previous_video, Path(zipped["value"][1]).name)
        resolved_zip_prev, zip_note = extend.resolve_previous_video(copied_state)
        self.assertEqual(zip_note, "")
        self.assertEqual(resolved_zip_prev, Path(zipped["value"][1]).resolve())

    def test_upscaled_video_saves_with_matching_sidecars(self):
        _mp4, sidecar, ckpt = self._make_clip(self.txt2img_dir)
        upscaled = self.txt2img_dir / "00000-42-clip-upscaled.mp4"
        upscaled.write_bytes(b"upscaled-bytes")
        update, _ = integration.save_h3_video_files({
            "h3_video_path": str(upscaled),
            "h3_saved_files": [str(upscaled), str(sidecar), str(ckpt)],
        })
        self.assertEqual([Path(p).name for p in update["value"]], [
            "00000-42-clip-upscaled.mp4",
            "00000-42-clip-upscaled.json",
            f"00000-42-clip-upscaled{extend.SUFFIX}",
        ])
        copied_state = extend.load_checkpoint(update["value"][2])
        self.assertEqual(copied_state.previous_video, Path(update["value"][0]).name)
        resolved_up_prev, up_note = extend.resolve_previous_video(copied_state)
        self.assertEqual(up_note, "")
        self.assertEqual(resolved_up_prev, Path(update["value"][0]).resolve())

    def test_save_to_dirs_for_ui_respects_safe_subfolder_and_blocks_traversal(self):
        mp4, sidecar, ckpt = self._make_clip(self.img2img_dir)
        self.opts.use_save_to_dirs_for_ui = True
        update, _ = integration.save_h3_video_files({
            "h3_video_path": str(mp4),
            "h3_saved_files": [str(mp4), str(sidecar), str(ckpt)],
            "prompt": "a bird",
            "seed": 42,
        })
        self.assertEqual(Path(update["value"][0]).parent, (self.manual_dir / "2026-12-06").resolve())

        for bad_pattern in ("../../escape", r"..\..\escape", r"\\server\share\x", "//server/share/x", r"C:\evil", "a\x00b"):
            self.opts.directories_filename_pattern = bad_pattern
            escaped, _ = integration.save_h3_video_files({
                "h3_video_path": str(mp4),
                "h3_saved_files": [str(mp4)],
                "prompt": "a bird",
                "seed": 42,
            })
            self.assertEqual(Path(escaped["value"][0]).parent, self.manual_dir.resolve(), bad_pattern)

    def test_rejects_outside_root_unc_null_and_disallowed_extensions(self):
        outside = self.root / "outside"
        outside.mkdir()
        evil_mp4 = outside / "evil.mp4"
        evil_mp4.write_bytes(b"evil")
        res_out, msg_out = integration.save_h3_video_files({"h3_video_path": str(evil_mp4)})
        self.assertFalse(res_out["visible"])
        self.assertIn("not found", msg_out)

        res_unc, _ = integration.save_h3_video_files({"h3_video_path": r"\\server\share\clip.mp4"})
        self.assertFalse(res_unc["visible"])

        res_null, _ = integration.save_h3_video_files({"h3_video_path": "clip\x00.mp4"})
        self.assertFalse(res_null["visible"])

        mp4, _, _ = self._make_clip(self.img2img_dir)
        secret_py = self.img2img_dir / "secret.py"
        secret_py.write_text("x = 1", encoding="utf-8")
        secret_txt = self.img2img_dir / "secret.txt"
        secret_txt.write_text("nope", encoding="utf-8")
        update, _ = integration.save_h3_video_files({
            "h3_video_path": str(mp4),
            "h3_saved_files": [str(mp4), str(secret_py), str(secret_txt), str(evil_mp4), "bad\x00.json"],
        })
        self.assertEqual([Path(p).name for p in update["value"]], [mp4.name])

    def test_rejects_cross_clip_and_duplicate_suffix_sidecars(self):
        mp4, sidecar, ckpt = self._make_clip(self.img2img_dir, "00000-42-clip")
        other_mp4, other_json, other_ckpt = self._make_clip(self.txt2img_dir, "00001-99-other")
        same_dir_other_json = self.img2img_dir / "00002-77-other.json"
        same_dir_other_json.write_text(json.dumps({"prompt": "other"}), encoding="utf-8")
        upper_json = self.img2img_dir / "00000-42-clip.JSON"
        upper_json.write_text(json.dumps({"prompt": "dup"}), encoding="utf-8")

        update, _ = integration.save_h3_video_files({
            "h3_video_path": str(mp4),
            "h3_saved_files": [
                str(mp4),
                str(sidecar),
                str(upper_json),          # duplicate .json suffix
                str(other_json),          # different dir & stem
                str(same_dir_other_json), # same dir, different stem
                str(other_ckpt),          # different dir & stem
                str(other_mp4),           # disallowed secondary .mp4
                str(ckpt),
            ],
        })
        saved = [Path(p) for p in update["value"]]
        self.assertEqual([p.name for p in saved], [
            "00000-42-clip.mp4",
            "00000-42-clip.json",
            f"00000-42-clip{extend.SUFFIX}",
        ])
        self.assertEqual(json.loads(saved[1].read_text(encoding="utf-8"))["prompt"], "clip")

    def test_processed_js_and_save_files_hooks_are_idempotent_and_scoped(self):
        wrapped_js = integration.wrap_processed_js(self.FakeProcessed.js)
        self.FakeProcessed.js = wrapped_js
        self.assertIs(integration.wrap_processed_js(self.FakeProcessed.js), wrapped_js)

        plain = self.FakeProcessed()
        self.assertNotIn("h3_video_path", json.loads(plain.js()))

        mp4, sidecar, _ = self._make_clip(self.img2img_dir)
        h3 = self.FakeProcessed()
        h3.h3_video_path = str(mp4)
        h3.h3_saved_files = [str(mp4), str(sidecar)]
        js_text = h3.js()
        parsed = json.loads(js_text)
        self.assertEqual(parsed["h3_video_path"], str(mp4))
        self.assertEqual(parsed["h3_saved_files"], [str(mp4), str(sidecar)])

        wrapped_save = integration.wrap_ui_save(self.ui_common.save_files)
        self.ui_common.save_files = wrapped_save
        self.assertIs(integration.wrap_ui_save(self.ui_common.save_files), wrapped_save)

        # Normal image saves and whitespace h3_video_path pass straight through untouched
        orig = self.ui_common.save_files(plain.js(), [("img.png",)], False, 0)
        self.assertEqual(orig[0], "ORIG")
        orig_plain = self.ui_common.save_files(json.dumps({"prompt": "hi"}), [], False, -1)
        self.assertEqual(orig_plain[0], "ORIG")
        orig_ws = self.ui_common.save_files(json.dumps({"h3_video_path": "   "}), [], False, -1)
        self.assertEqual(orig_ws[0], "ORIG")

        # H3 video save intercepts and copies files even if stale gallery images are present
        saved_update, _ = self.ui_common.save_files(js_text, [], False, -1)
        self.assertTrue(saved_update["visible"])
        self.assertEqual([Path(p).name for p in saved_update["value"]], [mp4.name, sidecar.name])

        saved_with_stale, _ = self.ui_common.save_files(js_text, [("stale.png",)], False, 0)
        self.assertTrue(saved_with_stale["visible"])
        self.assertEqual([Path(p).name for p in saved_with_stale["value"]], ["00000-42-clip-1.mp4", "00000-42-clip-1.json"])

    def test_manual_save_includes_full_latent_and_preserves_metadata(self):
        import torch

        mp4, sidecar, ckpt = self._make_clip(self.img2img_dir)
        full_ckpt = self.img2img_dir / f"00000-42-clip{extend.FULL_SUFFIX}"
        specs = [
            extend.window_spec_entry(0, 12, overlap_frames=0, prompt="first", seed=1),
            extend.window_spec_entry(5, 17, overlap_frames=22, prompt="second", seed=2),
        ]
        extend.save_checkpoint(
            full_ckpt, torch.zeros(1, 24, 17, 4, 4), torch.zeros(1, 32, 2, 93),
            frames=extend.pixel_frames(17), width=64, height=64,
            seed=2, previous_video=str(mp4), window_index=2,
            total_frames=extend.pixel_frames(17), is_full=True, window_specs=specs,
        )
        update, _ = integration.save_h3_video_files({
            "h3_video_path": str(mp4),
            "h3_saved_files": [str(mp4), str(sidecar), str(ckpt), str(full_ckpt)],
        })
        saved = [Path(p) for p in update["value"]]
        self.assertEqual([p.name for p in saved], [
            "00000-42-clip.mp4",
            "00000-42-clip.json",
            f"00000-42-clip{extend.SUFFIX}",
            f"00000-42-clip{extend.FULL_SUFFIX}",
        ])
        reloaded = extend.inspect_checkpoint(saved[3])
        self.assertTrue(reloaded.is_full)
        self.assertEqual(len(reloaded.window_specs), 2)
        self.assertEqual(reloaded.window_specs[1]["prompt"], "second")
        self.assertEqual(reloaded.previous_video, saved[0].name)
        resolved_full_prev, full_note = extend.resolve_previous_video(reloaded)
        self.assertEqual(full_note, "")
        self.assertEqual(resolved_full_prev, saved[0].resolve())


class RefinerTests(unittest.TestCase):
    def test_h3_drops_a_refiner_left_on(self):
        p = types.SimpleNamespace(refiner_checkpoint="wan2.2_low_noise.safetensors", refiner_switch_at=0.875)
        with patch("builtins.print") as printed:
            integration._drop_refiner(p)
        self.assertIsNone(p.refiner_checkpoint)
        self.assertIsNone(p.refiner_switch_at)
        printed.assert_called_once()

    def test_no_refiner_stays_quiet(self):
        p = types.SimpleNamespace(refiner_checkpoint="None", refiner_switch_at=None)
        with patch("builtins.print") as printed:
            integration._drop_refiner(p)
        printed.assert_not_called()


if __name__ == "__main__":
    unittest.main()
