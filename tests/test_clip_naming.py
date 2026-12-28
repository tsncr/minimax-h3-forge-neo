"""Tests for clip naming/subfolder tags, bundle-safe atomic latent rename, and Quick-Route wiring."""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import forge_stubs
import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

from forge_h3 import clip_naming, extend, integration, recent_latents, spot_repair
from forge_h3.contracts import H3Error


def _make_full_or_cont(
    path: Path,
    *,
    frames: int = 22,
    width: int = 32,
    height: int = 32,
    seed: int = 42,
    previous_video: str = "",
    end_video: str | None = None,
    is_full: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    lat_t = extend.latent_frames(frames)
    video = torch.arange(lat_t * (height // 16) * (width // 16) * 24, dtype=torch.float32).reshape(
        1, 24, lat_t, height // 16, width // 16
    )
    aud_t = max(1, round(frames / float(extend.FPS) * extend.AUDIO_LATENTS_PER_SECOND))
    audio = torch.linspace(-0.5, 0.5, extend.AUDIO_CHANNELS * 2 * aud_t, dtype=torch.float32).reshape(
        1, extend.AUDIO_CHANNELS, 2, aud_t
    )
    saved = extend.save_checkpoint(
        path,
        video,
        audio,
        frames=frames,
        width=width,
        height=height,
        seed=seed,
        previous_video=previous_video,
        is_full=is_full,
        total_frames=frames,
    )
    if end_video is not None:
        with safe_open(saved, framework="pt", device="cpu") as reader:
            meta = dict(reader.metadata() or {})
            tensors = {k: reader.get_tensor(k) for k in reader.keys()}
        meta["end_video"] = end_video
        save_file(tensors, saved, metadata=meta)
    return video, audio


def _read_meta(path: Path) -> dict[str, str]:
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        return dict(reader.metadata() or {})


def _solid_mask_b64(width: int, height: int) -> str:
    arr = np.full((height, width), 255, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class FakeFilenameGenerator:
    def __init__(self, p, seed, prompt, image, zip=False, basename=""):
        self.seed, self.prompt = seed, prompt

    def apply(self, text):
        import re

        values = {"seed": self.seed, "prompt_spaces": self.prompt, "prompt_words": self.prompt}
        return re.sub(r"\[(\w+)\]", lambda m: str(values.get(m.group(1), m.group(0))), text)


def _next_seq(path, basename):
    result = -1
    for name in os.listdir(path):
        try:
            result = max(int(os.path.splitext(name)[0].split("-")[0]), result)
        except ValueError:
            pass
    return result + 1


class SanitizeClipNameTests(unittest.TestCase):
    def tearDown(self):
        clip_naming.clear_clip_names()

    def test_empty_and_whitespace(self):
        self.assertEqual(clip_naming.sanitize_clip_name(""), ((), ""))
        self.assertEqual(clip_naming.sanitize_clip_name("   \t  "), ((), ""))
        self.assertEqual(clip_naming.sanitize_clip_name(None), ((), ""))
        self.assertEqual(clip_naming.format_display_tag("   "), "")

    def test_valid_names_and_subfolders(self):
        self.assertEqual(clip_naming.sanitize_clip_name("rooftop_decel_v2"), ((), "rooftop_decel_v2"))
        self.assertEqual(clip_naming.sanitize_clip_name("act1/rooftop_v2"), (("act1",), "rooftop_v2"))
        self.assertEqual(
            clip_naming.sanitize_clip_name("act1\\scene2/shot_03"),
            (("act1", "scene2"), "shot_03"),
        )
        self.assertEqual(
            clip_naming.sanitize_clip_name("a/b/c/final.v1"),
            (("a", "b", "c"), "final.v1"),
        )
        self.assertEqual(clip_naming.format_display_tag("act1\\scene2/shot_03"), "act1/scene2/shot_03")
        self.assertEqual(clip_naming.format_display_tag("solo_shot"), "solo_shot")

    def test_unsafe_chars_and_length_caps(self):
        folders, stem = clip_naming.sanitize_clip_name('  .bad<dir>:1./  ..not_dot"name?*|.  ')
        self.assertEqual(folders, ("bad_dir_1",))
        self.assertEqual(stem, "not_dot_name_")

        # Control chars replaced
        self.assertEqual(clip_naming.sanitize_clip_name("clip\x07\tname"), ((), "clip_name"))

        # Max depth 3 allowed, depth 4 rejected
        self.assertEqual(clip_naming.sanitize_clip_name("d1/d2/d3/clip")[0], ("d1", "d2", "d3"))
        with self.assertRaises(H3Error):
            clip_naming.sanitize_clip_name("d1/d2/d3/d4/clip")

        # Max 48 chars per segment, max 80 chars stem
        long_seg = "s" * 70
        long_stem = "x" * 120
        segs, st = clip_naming.sanitize_clip_name(f"{long_seg}/{long_stem}")
        self.assertEqual(len(segs[0]), 48)
        self.assertEqual(len(st), 80)

    def test_rejects_traversal_drive_unc_null_and_reserved(self):
        bad_inputs = [
            ".",
            "..",
            "../evil",
            "scene/../evil",
            "./evil",
            "scene/./evil",
            "...",
            "/abs/path",
            "\\abs\\path",
            "\\\\server\\share\\clip",
            "//server/share/clip",
            "C:clip",
            "C:\\clips\\shot",
            "c:/clips/shot",
            "scene/C:clip",
            "scene/",
            "scene\\",
            "a//b",
            "clip\x00evil",
            "CON",
            "prn",
            "Aux",
            "nul.txt",
            "COM1",
            "com9.mp4",
            "LPT1",
            "lpt9",
            "scene/CON/clip",
            "scene/aux.dir/clip",
        ]
        for raw in bad_inputs:
            with self.subTest(raw=raw):
                with self.assertRaises(H3Error):
                    clip_naming.sanitize_clip_name(raw)

    def test_per_tab_state_isolation(self):
        self.assertEqual(clip_naming.get_clip_name("txt2img"), "")
        self.assertEqual(clip_naming.set_clip_name("txt2img", "act1/hero"), "act1/hero")
        self.assertEqual(clip_naming.set_clip_name("img2img", "refine_v1"), "refine_v1")
        self.assertEqual(clip_naming.get_clip_name("txt2img"), "act1/hero")
        self.assertEqual(clip_naming.get_clip_name("img2img"), "refine_v1")
        # Invalid input clears safely rather than storing unsafe string
        self.assertEqual(clip_naming.set_clip_name("txt2img", "../escape"), "")
        self.assertEqual(clip_naming.get_clip_name("txt2img"), "")
        clip_naming.clear_clip_names()
        self.assertEqual(clip_naming.get_clip_name("img2img"), "")


class RenameLatentBundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "txt2img-videos"
        self.root.mkdir(parents=True)
        self.outside = Path(self.tmp.name) / "outside"
        self.outside.mkdir(parents=True)
        recent_latents.clear_recent()
        clip_naming.clear_clip_names()

        self.opts = types.SimpleNamespace(
            outdir_samples="",
            outdir_videos=str(Path(self.tmp.name) / "videos"),
            h3_relative_paths=True,
        )
        shared = forge_stubs.module("modules.shared", opts=self.opts)
        modules = forge_stubs.module("modules", shared=shared)
        p = patch.dict(sys.modules, {"modules": modules, "modules.shared": shared})
        p.start()
        self.addCleanup(p.stop)

    def tearDown(self):
        recent_latents.clear_recent()
        clip_naming.clear_clip_names()

    def _create_full_bundle(self, base_stem: str = "00001-demo") -> dict[str, Path]:
        files = {
            "mp4": self.root / f"{base_stem}.mp4",
            "stitched_mp4": self.root / f"{base_stem}-stitched.mp4",
            "upscaled_mp4": self.root / f"{base_stem}-upscaled.mp4",
            "stitched_upscaled_mp4": self.root / f"{base_stem}-stitched-upscaled.mp4",
            "upscaled_stitched_mp4": self.root / f"{base_stem}-upscaled-stitched.mp4",
            "json": self.root / f"{base_stem}.json",
            "stitched_json": self.root / f"{base_stem}-stitched.json",
            "cont": self.root / f"{base_stem}.h3cont.safetensors",
            "stitched_cont": self.root / f"{base_stem}-stitched.h3cont.safetensors",
            "full": self.root / f"{base_stem}.h3full.safetensors",
        }
        for key in ("mp4", "stitched_mp4", "upscaled_mp4", "stitched_upscaled_mp4", "upscaled_stitched_mp4"):
            files[key].write_bytes(f"data:{key}".encode())
        files["json"].write_text(
            json.dumps(
                {
                    "previous_video": f"{base_stem}.mp4",
                    "end_video": f"{base_stem}-stitched.mp4",
                    "prompt": "hello",
                }
            ),
            encoding="utf-8",
        )
        files["stitched_json"].write_text(
            json.dumps(
                {
                    "previous_video": str(files["stitched_mp4"]),
                    "end_video": f"txt2img-videos/{base_stem}-upscaled.mp4",
                }
            ),
            encoding="utf-8",
        )
        _make_full_or_cont(
            files["cont"],
            previous_video=f"{base_stem}.mp4",
            end_video=f"{base_stem}-upscaled.mp4",
            is_full=False,
        )
        _make_full_or_cont(
            files["stitched_cont"],
            previous_video=str(files["stitched_mp4"]),
            is_full=False,
        )
        self.expected_full_v, _ = _make_full_or_cont(
            files["full"],
            previous_video=f"{base_stem}-stitched.mp4",
            end_video=str(files["mp4"]),
            is_full=True,
        )
        # Unrelated files that MUST NOT be touched
        (self.root / "00002-other.mp4").write_bytes(b"other")
        (self.root / f"{base_stem}_repair.h3full.safetensors").write_bytes(b"repair")
        (self.root / f"{base_stem}_trim22f.mp4").write_bytes(b"trim")
        return files

    def test_rename_full_bundle_rewrites_pointers_and_updates_recent(self):
        files = self._create_full_bundle("00001-demo")
        result = clip_naming.rename_latent_bundle(
            str(files["full"]), "rooftop_decel_v2", allowed_roots=[self.root]
        )
        self.assertEqual(result["old_name"], "00001-demo.h3full.safetensors")
        self.assertEqual(result["new_name"], "rooftop_decel_v2")
        self.assertEqual(result["renamed_count"], len(files))

        expected_names = {
            "rooftop_decel_v2.mp4",
            "rooftop_decel_v2-stitched.mp4",
            "rooftop_decel_v2-upscaled.mp4",
            "rooftop_decel_v2-stitched-upscaled.mp4",
            "rooftop_decel_v2-upscaled-stitched.mp4",
            "rooftop_decel_v2.json",
            "rooftop_decel_v2-stitched.json",
            "rooftop_decel_v2.h3cont.safetensors",
            "rooftop_decel_v2-stitched.h3cont.safetensors",
            "rooftop_decel_v2.h3full.safetensors",
        }
        present = {p.name for p in self.root.iterdir()}
        self.assertTrue(expected_names.issubset(present))
        for old_p in files.values():
            self.assertFalse(old_p.exists())
        # Unrelated siblings untouched
        self.assertTrue((self.root / "00002-other.mp4").exists())
        self.assertTrue((self.root / "00001-demo_repair.h3full.safetensors").exists())
        self.assertTrue((self.root / "00001-demo_trim22f.mp4").exists())

        # Internal JSON pointers updated portably
        j1 = json.loads((self.root / "rooftop_decel_v2.json").read_text(encoding="utf-8"))
        self.assertEqual(j1["previous_video"], "rooftop_decel_v2.mp4")
        self.assertEqual(j1["end_video"], "rooftop_decel_v2-stitched.mp4")
        j2 = json.loads((self.root / "rooftop_decel_v2-stitched.json").read_text(encoding="utf-8"))
        self.assertEqual(j2["previous_video"], "rooftop_decel_v2-stitched.mp4")
        self.assertEqual(j2["end_video"], "rooftop_decel_v2-upscaled.mp4")

        # Internal safetensors metadata updated & tensors bit-exact
        m_full = _read_meta(self.root / "rooftop_decel_v2.h3full.safetensors")
        self.assertEqual(m_full["previous_video"], "rooftop_decel_v2-stitched.mp4")
        self.assertEqual(m_full["end_video"], "rooftop_decel_v2.mp4")
        loaded = extend.load_checkpoint(self.root / "rooftop_decel_v2.h3full.safetensors")
        self.assertTrue(torch.equal(loaded.video_latent, self.expected_full_v))

        m_cont = _read_meta(self.root / "rooftop_decel_v2.h3cont.safetensors")
        self.assertEqual(m_cont["previous_video"], "rooftop_decel_v2.mp4")
        self.assertEqual(m_cont["end_video"], "rooftop_decel_v2-upscaled.mp4")

        # recent_latents updated to #1 and requested for auto-select
        new_full = str((self.root / "rooftop_decel_v2.h3full.safetensors").resolve())
        self.assertEqual(recent_latents.latest_saved(prefer_full=True), new_full)
        self.assertEqual(recent_latents.pop_select_next(), new_full)

    def test_rename_into_subfolder_keeps_external_pointer_portable(self):
        prev_ext = self.root / "00000-prev.mp4"
        prev_ext.write_bytes(b"prev")
        ckpt = self.root / "00001-shot.h3full.safetensors"
        mp4 = self.root / "00001-shot.mp4"
        mp4.write_bytes(b"mp4")
        _make_full_or_cont(ckpt, previous_video="00000-prev.mp4", end_video="00001-shot.mp4")

        res = clip_naming.rename_latent_bundle(str(ckpt), "act1/beat2/hero_v3", allowed_roots=[self.root])
        self.assertEqual(res["new_name"], "act1/beat2/hero_v3")
        new_ckpt = self.root / "act1" / "beat2" / "hero_v3.h3full.safetensors"
        new_mp4 = self.root / "act1" / "beat2" / "hero_v3.mp4"
        self.assertTrue(new_ckpt.is_file())
        self.assertTrue(new_mp4.is_file())
        meta = _read_meta(new_ckpt)
        # External parent clip stays portable root-relative without ".."
        self.assertEqual(meta["previous_video"], "00000-prev.mp4")
        self.assertNotIn("..", meta["previous_video"])
        self.assertEqual(meta["end_video"], "hero_v3.mp4")
        # resolve_previous_video still finds it!
        state = extend.load_checkpoint(new_ckpt)
        resolved_prev, _ = extend.resolve_previous_video(state, allowed_roots=[self.root])
        self.assertEqual(resolved_prev, prev_ext.resolve())

    def test_collision_refuses_without_partial_rename_or_host_path(self):
        files = self._create_full_bundle("00001-demo")
        (self.root / "taken-upscaled.mp4").write_bytes(b"existing")
        with self.assertRaises(H3Error) as ctx:
            clip_naming.rename_latent_bundle(str(files["full"]), "taken", allowed_roots=[self.root])
        msg = str(ctx.exception)
        self.assertIn("taken-upscaled.mp4", msg)
        self.assertNotIn(str(self.root), msg)
        # Nothing renamed
        for p in files.values():
            self.assertTrue(p.exists())

        # Subfolder collision also refuses atomically
        sub = self.root / "sub"
        sub.mkdir()
        (sub / "taken-stitched.mp4").write_bytes(b"existing")
        with self.assertRaises(H3Error) as ctx2:
            clip_naming.rename_latent_bundle(str(files["full"]), "sub/taken", allowed_roots=[self.root])
        self.assertIn("taken-stitched.mp4", str(ctx2.exception))
        self.assertNotIn(str(self.root), str(ctx2.exception))
        for p in files.values():
            self.assertTrue(p.exists())

    def test_mid_rename_oserror_rolls_back(self):
        files = self._create_full_bundle("00001-demo")
        orig_rename = os.rename
        calls = {"count": 0}

        def flaky_rename(src, dst):
            calls["count"] += 1
            if calls["count"] == 3 and Path(dst).parent != Path(src).parent:
                raise OSError("simulated disk error")
            if calls["count"] == 3:
                raise OSError("simulated disk error")
            return orig_rename(src, dst)

        with patch("forge_h3.clip_naming.os.rename", side_effect=flaky_rename):
            with self.assertRaises(H3Error) as ctx:
                clip_naming.rename_latent_bundle(str(files["full"]), "rollback_dir/new_shot", allowed_roots=[self.root])
        self.assertNotIn(str(self.root), str(ctx.exception))
        for p in files.values():
            self.assertTrue(p.exists())
        self.assertFalse((self.root / "rollback_dir").exists())

    def test_outside_root_and_symlink_rejected(self):
        out_ckpt = self.outside / "leak.h3full.safetensors"
        _make_full_or_cont(out_ckpt)
        with self.assertRaises(H3Error):
            clip_naming.rename_latent_bundle(str(out_ckpt), "renamed", allowed_roots=[self.root])

        link_ckpt = self.root / "sym.h3full.safetensors"
        link_ckpt.symlink_to(out_ckpt)
        with self.assertRaises(H3Error):
            clip_naming.rename_latent_bundle(str(link_ckpt), "renamed", allowed_roots=[self.root])

        real_ckpt = self.root / "real.h3full.safetensors"
        _make_full_or_cont(real_ckpt)
        sym_dir = self.root / "symdir"
        sym_dir.symlink_to(self.outside)
        with self.assertRaises(H3Error):
            clip_naming.rename_latent_bundle(str(real_ckpt), "symdir/escaped", allowed_roots=[self.root])

    def test_accepts_gradio4_display_label_and_bare_basename(self):
        ckpt = self.root / "00007-labeltest.h3full.safetensors"
        _make_full_or_cont(ckpt)
        label = recent_latents.format_latent_label(ckpt)
        res = clip_naming.rename_latent_bundle(label, "by_label", allowed_roots=[self.root])
        self.assertEqual(res["new_name"], "by_label")
        self.assertTrue((self.root / "by_label.h3full.safetensors").is_file())

        res2 = clip_naming.rename_latent_bundle("by_label.h3full.safetensors", "by_bare", allowed_roots=[self.root])
        self.assertEqual(res2["new_name"], "by_bare")
        self.assertTrue((self.root / "by_bare.h3full.safetensors").is_file())

    def test_noop_rename_returns_zero_and_selects(self):
        ckpt = self.root / "same_name.h3full.safetensors"
        _make_full_or_cont(ckpt)
        res = clip_naming.rename_latent_bundle(str(ckpt), "same_name", allowed_roots=[self.root])
        self.assertEqual(res["renamed_count"], 0)
        self.assertEqual(recent_latents.pop_select_next(), str(ckpt.resolve()))


class NamingIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.opts = types.SimpleNamespace(
            outdir_samples="",
            outdir_videos=str(self.root / "videos"),
            save_to_dirs=False,
            directories_filename_pattern="[date]",
            samples_filename_pattern="",
            save_images_add_number=True,
            h3_relative_paths=True,
        )
        images = forge_stubs.module(
            "modules.images", FilenameGenerator=FakeFilenameGenerator, get_next_sequence_number=_next_seq
        )
        shared = forge_stubs.module("modules.shared", opts=self.opts)
        modules = forge_stubs.module("modules", images=images, shared=shared)
        p = patch.dict(sys.modules, {"modules": modules, "modules.images": images, "modules.shared": shared})
        p.start()
        self.addCleanup(p.stop)
        clip_naming.clear_clip_names()
        recent_latents.clear_recent()
        spot_repair.clear_job("txt2img")
        spot_repair.clear_job("img2img")

    def tearDown(self):
        clip_naming.clear_clip_names()
        recent_latents.clear_recent()
        spot_repair.clear_job("txt2img")
        spot_repair.clear_job("img2img")

    def test_video_target_with_and_without_clip_name_and_subfolder(self):
        class Proc:
            prompt = "neon rain"
            prompts = ["neon rain"]
            override_settings = {}

        # Blank -> default behavior unchanged
        default_t = integration.video_target(Proc(), 101)
        self.assertEqual(default_t.name, "00000-101-neon rain.mp4")

        # Named with subfolder -> applied cleanly & collision-free
        clip_naming.set_clip_name("txt2img", "sceneA/rooftop_v1")
        t1 = integration.video_target(Proc(), 202)
        self.assertEqual(t1, (self.root / "txt2img-videos" / "sceneA" / "00000-rooftop_v1-202.mp4").resolve())
        extend.full_latent_path_for(t1).write_bytes(b"full")
        t2 = integration.video_target(Proc(), 202)
        self.assertEqual(t2.name, "00001-rooftop_v1-202.mp4")

        # img2img tab isolation
        from forge_h3.run_state import ensure_run_state

        p_i2i = Proc()
        ensure_run_state(p_i2i).is_img2img = True
        self.assertEqual(integration.video_target(p_i2i, 303).name, "00000-303-neon rain.mp4")
        clip_naming.set_clip_name("img2img", "i2i_take")
        self.assertEqual(integration.video_target(p_i2i, 303).name, "00000-i2i_take-303.mp4")

        # Without sequence number -> collision appends -1
        self.opts.save_images_add_number = False
        clip_naming.set_clip_name("txt2img", "solo")
        s1 = integration.video_target(Proc(), 7)
        self.assertEqual(s1.name, "solo-7.mp4")
        s1.write_bytes(b"x")
        self.assertEqual(integration.video_target(Proc(), 7).name, "solo-7-1.mp4")

    def test_extend_trim_tail_excise_clip_name(self):
        vdir = self.root / "txt2img-videos"
        vdir.mkdir(parents=True)
        src = vdir / "00001-orig.h3full.safetensors"
        _make_full_or_cont(src, frames=56)

        # Default blank unchanged
        saved_def, _ = extend.trim_checkpoint(src, 22, allowed_roots=[vdir])
        self.assertEqual(Path(saved_def).name, "00001-orig_trim22f.h3full.safetensors")

        # Named head trim with subfolder
        saved_head, _ = extend.trim_checkpoint(src, 22, allowed_roots=[vdir], clip_name="cuts/intro_cut")
        self.assertEqual(Path(saved_head), (vdir / "cuts" / "intro_cut_trim22f.h3full.safetensors").resolve())

        # Named front-trim
        saved_tail, _ = extend.trim_checkpoint_tail(src, 17, allowed_roots=[vdir], clip_name="outro_cut")
        self.assertEqual(Path(saved_tail).name, "outro_cut_tail39f.h3full.safetensors")

        # Named excise
        (left_p, _), (right_p, _) = extend.excise_checkpoint_middle(
            src, 22, 34, allowed_roots=[vdir], clip_name="splice/bridge_pair"
        )
        self.assertEqual(Path(left_p), (vdir / "splice" / "bridge_pair_left22f.h3full.safetensors").resolve())
        self.assertEqual(Path(right_p), (vdir / "splice" / "bridge_pair_right22f.h3full.safetensors").resolve())

    def test_spot_repair_naming_with_and_without_clip_name(self):
        vdir = self.root / "txt2img-videos"
        vdir.mkdir(parents=True)
        src = vdir / "00003-base.h3full.safetensors"
        _make_full_or_cont(src, frames=22, width=32, height=32)

        spec = spot_repair.SpotRepairSpec(
            mode="repair",
            in_frame=0,
            out_frame=21,
            keyframes_b64={"0": _solid_mask_b64(32, 32)},
        )
        job = spot_repair.prepare_repair_job(src, spec, tab="txt2img")

        def noop_runner(seg_v, *_args, **_kwargs):
            return seg_v

        _, _, saved_def, _ = spot_repair.run_spot_repair(
            job, allowed_roots=[vdir], sampler_runner=noop_runner, tab="txt2img"
        )
        self.assertEqual(Path(saved_def).name, "00003-base_repair.h3full.safetensors")

        clip_naming.set_clip_name("txt2img", "fixes/hand_fix")
        _, _, saved_named, _ = spot_repair.run_spot_repair(
            job, allowed_roots=[vdir], sampler_runner=noop_runner, tab="txt2img"
        )
        self.assertEqual(Path(saved_named), (vdir / "fixes" / "hand_fix_repair.h3full.safetensors").resolve())


class QuickRouteClipNamingUITests(unittest.TestCase):
    def setUp(self):
        clip_naming.clear_clip_names()
        recent_latents.clear_recent()

    def tearDown(self):
        clip_naming.clear_clip_names()
        recent_latents.clear_recent()

    def test_panel_abi_62_and_clip_name_callbacks(self):
        from test_quick_route_and_infotext import (
            _fake_gradio_module,
            _isolated_fake_gradio,
        )

        fake_gr = _fake_gradio_module()
        with tempfile.TemporaryDirectory() as td:
            vdir = Path(td) / "txt2img-videos"
            vdir.mkdir(parents=True)
            ckpt = vdir / "00001-ui.h3full.safetensors"
            mp4 = vdir / "00001-ui.mp4"
            mp4.write_bytes(b"mp4")
            _make_full_or_cont(ckpt, previous_video="00001-ui.mp4")

            from forge_h3 import temporal_desmear

            with _isolated_fake_gradio(
                fake_gr, ("ui_media", "ui_latent_editor", "ui_continuation", "ui_accel", "ui_quick_route", "ui")
            ) as (_ui_media, _ui_latent_editor, _ui_cont, _ui_accel, ui_qr, ui), patch.object(
                temporal_desmear, "model_status", return_value=(False, "")
            ):
                ui.reset()
                self.addCleanup(ui.reset)
                with fake_gr.Blocks() as demo:
                    for _k, comp in (
                        ("txt2img_prompt", fake_gr.Textbox(elem_id="txt2img_prompt")),
                        ("txt2img_neg_prompt", fake_gr.Textbox(elem_id="txt2img_neg_prompt")),
                        ("txt2img_width", fake_gr.Slider(minimum=64, maximum=2048, value=512, elem_id="txt2img_width")),
                        ("txt2img_height", fake_gr.Slider(minimum=64, maximum=2048, value=512, elem_id="txt2img_height")),
                        ("txt2img_batch_size", fake_gr.Slider(minimum=1, maximum=8, value=1, elem_id="txt2img_batch_size")),
                        ("txt2img_batch_count", fake_gr.Slider(minimum=1, maximum=8, value=1, elem_id="txt2img_batch_count")),
                        ("txt2img_sampling", fake_gr.Dropdown(choices=["Euler"], value="Euler", elem_id="txt2img_sampling")),
                        ("txt2img_scheduler", fake_gr.Dropdown(choices=["Simple"], value="Simple", elem_id="txt2img_scheduler")),
                        ("txt2img_cfg_scale", fake_gr.Slider(minimum=1, maximum=24, value=1, elem_id="txt2img_cfg_scale")),
                        ("setting_sd_model_checkpoint", fake_gr.Dropdown(choices=[], elem_id="setting_sd_model_checkpoint")),
                        ("setting_sd_modules", fake_gr.Dropdown(choices=[], elem_id="setting_sd_modules")),
                    ):
                        ui.capture(comp)
                    panel = ui.Panel(False)
                    with patch.object(ui_qr, "allowed_video_roots", return_value=[vdir]):
                        panel.bind("test")

                # Hard ABI invariant: append-only len(Panel.inputs) == 68 (0..66 unchanged)
                self.assertEqual(integration.PANEL_DESMEAR.stop, 62)
                self.assertEqual(integration.PANEL_CONT_EXTRAS.stop, 67)
                self.assertEqual(len(panel.inputs), 68)
                self.assertEqual(len(panel.inputs), integration.PANEL_ASYNC_PREFETCH + 1)

                # New controls strictly outside Panel.inputs and inside prompt_bar
                self.assertIn(panel.clip_name_row, panel.prompt_bar.children)
                self.assertNotIn(panel.clip_name_input, panel.inputs)
                self.assertNotIn(panel.rename_latent_btn, panel.inputs)
                self.assertTrue(getattr(panel.clip_name_input, "do_not_save_to_config", False))

                # Unique labels check
                labels = []

                def walk(block):
                    children = getattr(block, "children", ())
                    if children:
                        for ch in children:
                            walk(ch)
                    elif getattr(block, "label", None) is not None:
                        labels.append(block.label)

                walk(demo)
                dups = sorted({lbl for lbl in labels if labels.count(lbl) > 1})
                self.assertEqual(dups, [], f"Duplicate UI labels: {dups}")

                # .change() updates per-tab clip name
                self.assertTrue(panel.clip_name_input.events)
                change_fn = panel.clip_name_input.events[0].fn
                change_fn("act1/rooftop_v2")
                self.assertEqual(clip_naming.get_clip_name(panel.tab), "act1/rooftop_v2")

                # .click() renames bundle with basename-only privacy-safe status
                self.assertTrue(panel.rename_latent_btn.events)
                rename_fn = panel.rename_latent_btn.events[0].fn
                with patch.object(ui_qr, "allowed_video_roots", return_value=[vdir]):
                    picker_upd, status_upd = rename_fn(str(ckpt), "act1/rooftop_v2")
                self.assertEqual(status_upd["value"], "Renamed 2 files → `act1/rooftop_v2`.")
                self.assertNotIn(str(vdir), status_upd["value"])
                new_ckpt = (vdir / "act1" / "rooftop_v2.h3full.safetensors").resolve()
                self.assertEqual(picker_upd["value"], str(new_ckpt))


if __name__ == "__main__":
    unittest.main()
