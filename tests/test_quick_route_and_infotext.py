"""Tests for zero-explorer quick-route latent picker, integration hook, and full infotext round-trip."""

from __future__ import annotations

import contextlib
import json
import os
import re
import struct
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from forge_h3 import (
    extend,
    infotext,
    integration,
    recent_latents,
    temporal_desmear,
    video_hires,
)
from forge_h3.contracts import H3Error


def _make_mp4_with_comment(comment: str) -> bytes:
    """Build a minimal valid ISO BMFF MP4 buffer with moov/udta/meta/ilst/©cmt UTF-8 payload."""
    def box(btype: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", 8 + len(payload)) + btype + payload

    data_box = box(b"data", struct.pack(">II", 1, 0) + comment.encode("utf-8"))
    cmt_box = box(b"\xa9cmt", data_box)
    ilst_box = box(b"ilst", cmt_box)
    meta_box = box(b"meta", b"\x00\x00\x00\x00" + ilst_box)
    udta_box = box(b"udta", meta_box)
    moov_box = box(b"moov", udta_box)
    ftyp_box = box(b"ftyp", b"isom\x00\x00\x02\x00isom")
    return ftyp_box + moov_box


def _fake_gradio_module() -> types.ModuleType:
    """Minimal Gradio stub capturing context tree, kwargs, and bound events for Panel ABI tests."""
    gr = types.ModuleType("gradio")
    ctx = types.SimpleNamespace(root_block=None, current=None)

    class _Context:
        pass

    _Context.root_block = None
    gr.context = types.SimpleNamespace(Context=_Context)
    gr.update = lambda **kw: {"__update__": True, **kw}

    class _Component:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            self.elem_id = kwargs.get("elem_id")
            self.elem_classes = kwargs.get("elem_classes")
            self.label = kwargs.get("label")
            self.value = kwargs.get("value", args[0] if args else None)
            self.visible = kwargs.get("visible", True)
            self.choices = kwargs.get("choices")
            self.allow_custom_value = kwargs.get("allow_custom_value", False)
            self.minimum = kwargs.get("minimum")
            self.maximum = kwargs.get("maximum")
            self.step = kwargs.get("step")
            self.interactive = kwargs.get("interactive", True)
            self.children = []
            self.events = []
            if ctx.current is not None and ctx.current is not self:
                ctx.current.children.append(self)

        def __enter__(self):
            self._prev = ctx.current
            ctx.current = self
            return self

        def __exit__(self, *exc):
            ctx.current = self._prev

        def _record(self, event_name, fn=None, inputs=None, outputs=None, **kw):
            ev = types.SimpleNamespace(name=event_name, fn=fn, inputs=inputs, outputs=outputs, kw=kw)
            self.events.append(ev)
            if _Context.root_block is not None:
                _Context.root_block.fns.append(ev)
            return self

        def click(self, fn=None, inputs=None, outputs=None, **kw):
            return self._record("click", fn, inputs, outputs, **kw)

        def change(self, fn=None, inputs=None, outputs=None, **kw):
            return self._record("change", fn, inputs, outputs, **kw)

        def upload(self, fn=None, inputs=None, outputs=None, **kw):
            return self._record("upload", fn, inputs, outputs, **kw)

        def then(self, fn=None, inputs=None, outputs=None, **kw):
            return self._record("then", fn, inputs, outputs, **kw)

        def load(self, fn=None, inputs=None, outputs=None, **kw):
            return self._record("load", fn, inputs, outputs, **kw)

    class _Blocks(_Component):
        def __init__(self, *args, **kwargs):
            self.fns = []
            super().__init__(*args, **kwargs)

        def __enter__(self):
            self._prev_root = _Context.root_block
            _Context.root_block = self
            return super().__enter__()

        def __exit__(self, *exc):
            super().__exit__(*exc)
            _Context.root_block = self._prev_root

    for name in (
        "Accordion", "Audio", "Button", "Checkbox", "Column", "Dropdown", "File",
        "Group", "Image", "Markdown", "Number", "Radio", "Row", "Slider",
        "State", "Textbox", "Video",
    ):
        setattr(gr, name, type(name, (_Component,), {}))
    gr.Blocks = _Blocks
    return gr


_FORGE_RE_PARAM = re.compile(r'\s*([\w \-/]+):\s*("(?:\\.|[^\\"])+"|[^,\n]*)(?:,|$)')


def _parse_infotext_kv(text: str) -> dict[str, str]:
    """Parse Forge's last-line infotext using Forge Neo's real `re_param` regex and JSON unquoting."""
    last = text.strip().splitlines()[-1]
    out: dict[str, str] = {}
    for key, val in _FORGE_RE_PARAM.findall(last):
        val = val.strip()
        if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
            val = json.loads(val)
        out[key.strip()] = val
    return out


@contextlib.contextmanager
def _isolated_fake_gradio(fake_gr, submodules: tuple[str, ...]):
    """Temporarily provide fake `gradio` and restore both `sys.modules` and `forge_h3` package attrs."""
    import importlib

    import forge_h3

    full_names = [f"forge_h3.{sub}" for sub in submodules]
    saved_modules = {name: sys.modules.get(name) for name in full_names}
    had_attr = {sub: hasattr(forge_h3, sub) for sub in submodules}
    saved_attrs = {sub: getattr(forge_h3, sub) for sub in submodules if had_attr[sub]}
    saved_gradio = sys.modules.get("gradio")
    try:
        sys.modules["gradio"] = fake_gr
        for name in full_names:
            sys.modules.pop(name, None)
        loaded = [importlib.import_module(name) for name in full_names]
        yield loaded
    finally:
        if saved_gradio is None:
            sys.modules.pop("gradio", None)
        else:
            sys.modules["gradio"] = saved_gradio
        for name, mod in saved_modules.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
        for sub in submodules:
            if had_attr[sub]:
                setattr(forge_h3, sub, saved_attrs[sub])
            elif hasattr(forge_h3, sub):
                delattr(forge_h3, sub)


class InfotextRoundTripTests(unittest.TestCase):
    def test_video_hires_label_roundtrip_and_bounds(self):
        cases = [
            video_hires.VideoHiresSettings(
                scale="0.5x", refiner=video_hires.REFINER_CURRENT, steps=2, strength=0.55
            ),
            video_hires.VideoHiresSettings(
                scale="0.6x", refiner=video_hires.REFINER_REGEN_2K, steps=4, strength=0.75
            ),
            video_hires.VideoHiresSettings(
                scale=video_hires.SCALE_FROM_LATENT, refiner=video_hires.REFINER_REGEN_2K, steps=6, strength=0.91
            ),
        ]
        for cfg in cases:
            with self.subTest(label=cfg.label()):
                params = {"H3 Frames": "73", "H3 Output": "Video", video_hires.INFOTEXT: cfg.label()}
                expected_scale = video_hires.SCALE_OFF if cfg.is_from_latent else cfg.scale
                self.assertEqual(infotext.pasted_hires_scale(params), expected_scale)
                self.assertEqual(infotext.pasted_hires_refiner(params), cfg.refiner)
                self.assertEqual(infotext.pasted_hires_steps(params), cfg.steps)
                self.assertAlmostEqual(infotext.pasted_hires_strength(params), cfg.strength, places=6)

        # Clamping out-of-range values to UI slider bounds (1..6, 0.20..0.91)
        self.assertEqual(infotext.pasted_hires_steps({"H3 2-Stage": "0.5x, 12 steps @ 0.55 (current)"}), 6)
        self.assertEqual(infotext.pasted_hires_steps({"H3 2-Stage": "0.5x, 0 steps @ 0.55 (current)"}), 1)
        self.assertEqual(infotext.pasted_hires_steps({"H3 2-Stage": "0.5x, -3 steps @ 0.55 (current)"}), 1)
        self.assertAlmostEqual(
            infotext.pasted_hires_strength({"H3 2-Stage": "0.5x, 2 steps @ 0.05 (current)"}), 0.20, places=6
        )
        self.assertAlmostEqual(
            infotext.pasted_hires_strength({"H3 2-Stage": "0.5x, 2 steps @ 1.50 (regen2k)"}), 0.91, places=6
        )

        # Malformed / NaN / Inf / unknown refiner / invalid scale / partial tokens
        for bad in ("0.5x, 2 steps @ nan (current)", "0.5x, 2 steps @ inf (current)", "0.5x, 2 steps @ -inf (current)"):
            self.assertIsNone(infotext.pasted_hires_strength({"H3 2-Stage": bad}), bad)
        self.assertIsNone(infotext.pasted_hires_strength({"H3 2-Stage": "0.5x, 2 steps @ 0.55abc (current)"}))
        self.assertIsNone(infotext.pasted_hires_steps({"H3 2-Stage": "0.5x, 3.5 steps @ 0.55 (current)"}))
        self.assertIsNone(infotext.pasted_hires_refiner({"H3 2-Stage": "0.5x, 2 steps @ 0.55 (unknown)"}))
        self.assertIsNone(infotext.pasted_hires_refiner({"H3 2-Stage": "0.5x, 2 steps @ 0.55 (current), extra"}))
        self.assertIsNone(infotext.pasted_hires_refiner({"H3 2-Stage": "9.0x, 2 steps @ 0.55 (current)"}))
        self.assertIsNone(infotext.pasted_hires_steps({"H3 2-Stage": "9.0x, 2 steps @ 0.55 (current)"}))
        self.assertIsNone(infotext.pasted_hires_strength({"H3 2-Stage": "9.0x, 2 steps @ 0.55 (current)"}))
        # Absent key on H3 video leaves user sliders intact (None)
        video_only = {"H3 Frames": "73", "H3 Output": "Video"}
        self.assertIsNone(infotext.pasted_hires_refiner(video_only))
        self.assertIsNone(infotext.pasted_hires_steps(video_only))
        self.assertIsNone(infotext.pasted_hires_strength(video_only))

    def test_desmear_label_roundtrip_defaults_and_bounds(self):
        for mode in temporal_desmear.MODE_CHOICES:
            if mode == temporal_desmear.MODE_OFF:
                continue
            for steps in (temporal_desmear.MIN_STEPS, 2, temporal_desmear.MAX_STEPS):
                for fps48 in (False, True):
                    cfg = temporal_desmear.DesmearSettings(mode=mode, steps=steps, output_48fps=fps48)
                    params = {"H3 Frames": "73", "H3 Output": "Video", temporal_desmear.INFOTEXT: cfg.label()}
                    self.assertEqual(infotext.pasted_desmear_mode(params), mode)
                    self.assertEqual(infotext.pasted_desmear_steps(params), steps)
                    self.assertIs(infotext.pasted_desmear_48fps(params), fps48)

        # Clamping and malformed
        self.assertEqual(
            infotext.pasted_desmear_steps({temporal_desmear.INFOTEXT: f"{temporal_desmear.MODE_AUTO}, 99 steps"}),
            temporal_desmear.MAX_STEPS,
        )
        self.assertEqual(
            infotext.pasted_desmear_steps({temporal_desmear.INFOTEXT: f"{temporal_desmear.MODE_AUTO}, -1 steps"}),
            temporal_desmear.MIN_STEPS,
        )
        self.assertIsNone(infotext.pasted_desmear_mode({temporal_desmear.INFOTEXT: "UnknownMode, 2 steps, 48 fps"}))
        self.assertIsNone(infotext.pasted_desmear_steps({temporal_desmear.INFOTEXT: "UnknownMode, 2 steps, 48 fps"}))
        self.assertIsNone(infotext.pasted_desmear_48fps({temporal_desmear.INFOTEXT: "UnknownMode, 2 steps, 48 fps"}))
        self.assertIsNone(
            infotext.pasted_desmear_steps({temporal_desmear.INFOTEXT: f"{temporal_desmear.MODE_FULL_2X}, bad"})
        )
        self.assertIs(
            infotext.pasted_desmear_48fps({temporal_desmear.INFOTEXT: f"{temporal_desmear.MODE_FULL_2X}, 2 steps"}),
            False,
        )

        # H3 Video reset defaults when key absent
        video_only = {"H3 Frames": "73", "H3 Output": "Video"}
        self.assertEqual(infotext.pasted_desmear_mode(video_only), temporal_desmear.MODE_OFF)
        self.assertIsNone(infotext.pasted_desmear_steps(video_only))
        self.assertIs(infotext.pasted_desmear_48fps(video_only), False)

    def test_continuation_label_roundtrip_defaults_and_bounds(self):
        cases = [
            extend.ContinuationSettings(save_latent=False),
            extend.ContinuationSettings(save_latent=True),
            extend.ContinuationSettings(
                save_latent=True, continue_from="a.h3cont.safetensors", overlap_frames=22, crossfade_frames=0
            ),
            extend.ContinuationSettings(
                save_latent=True, continue_from="a.h3cont.safetensors", direction=extend.DIRECTION_BACKWARD,
                overlap_frames=39, crossfade_frames=6,
            ),
            extend.ContinuationSettings(
                save_latent=True, continue_from="a.h3cont.safetensors", continue_to="b.h3cont.safetensors",
                direction=extend.DIRECTION_BRIDGE, overlap_frames=56, crossfade_frames=8,
            ),
            extend.ContinuationSettings(
                save_latent=True, windows=3, overlap_frames=5, crossfade_frames=2
            ),
        ]
        for cfg in cases:
            with self.subTest(label=cfg.label()):
                params = {"H3 Frames": "73", "H3 Output": "Video", extend.INFOTEXT: cfg.label()}
                self.assertEqual(infotext.pasted_cont_windows(params), cfg.windows)
                has_ov = cfg.windows > 1 or bool(cfg.continue_from) or bool(cfg.continue_to)
                if has_ov:
                    self.assertEqual(infotext.pasted_cont_overlap(params), extend.overlap_label(cfg.overlap_frames))
                    self.assertEqual(infotext.pasted_cont_crossfade(params), cfg.crossfade_frames)
                else:
                    self.assertIsNone(infotext.pasted_cont_overlap(params))
                    self.assertIsNone(infotext.pasted_cont_crossfade(params))

        # Clamping & unknown overlap / malformed
        self.assertEqual(infotext.pasted_cont_windows({extend.INFOTEXT: "99 windows, overlap 22f"}), extend.MAX_WINDOWS)
        self.assertEqual(infotext.pasted_cont_windows({extend.INFOTEXT: "0 windows"}), 1)
        self.assertIsNone(infotext.pasted_cont_overlap({extend.INFOTEXT: "2 windows, overlap 99f, fade 4f"}))
        self.assertEqual(infotext.pasted_cont_crossfade({extend.INFOTEXT: "2 windows, overlap 99f, fade 4f"}), 4)
        self.assertIsNone(infotext.pasted_cont_crossfade({extend.INFOTEXT: "overlap 99f"}))
        self.assertIsNone(infotext.pasted_cont_crossfade({extend.INFOTEXT: "overlap 22f, fade 3.5f"}))
        self.assertIsNone(infotext.pasted_cont_crossfade({extend.INFOTEXT: "overlap 22f, fade bad"}))
        self.assertEqual(infotext.pasted_cont_crossfade({extend.INFOTEXT: "overlap 5f, fade 99f"}), 5)
        self.assertEqual(infotext.pasted_cont_crossfade({extend.INFOTEXT: "overlap 5f, fade -2f"}), 0)
        self.assertEqual(infotext.pasted_cont_crossfade({extend.INFOTEXT: "overlap 5f"}), 0)
        self.assertIsNone(infotext.pasted_cont_windows({extend.INFOTEXT: "gibberish"}))
        self.assertIsNone(infotext.pasted_cont_overlap({extend.INFOTEXT: "gibberish"}))
        self.assertIsNone(infotext.pasted_cont_crossfade({extend.INFOTEXT: "gibberish"}))

        # H3 Video without key defaults windows -> 1, leaves overlap/crossfade None
        video_only = {"H3 Frames": "73", "H3 Output": "Video"}
        self.assertEqual(infotext.pasted_cont_windows(video_only), 1)
        self.assertIsNone(infotext.pasted_cont_overlap(video_only))
        self.assertIsNone(infotext.pasted_cont_crossfade(video_only))

    def test_non_h3_and_still_infotext_always_return_none(self):
        parsers = (
            infotext.pasted_hires_refiner,
            infotext.pasted_hires_steps,
            infotext.pasted_hires_strength,
            infotext.pasted_desmear_mode,
            infotext.pasted_desmear_steps,
            infotext.pasted_desmear_48fps,
            infotext.pasted_cont_windows,
            infotext.pasted_cont_overlap,
            infotext.pasted_cont_crossfade,
        )
        sdxl = {"Steps": "30", "Sampler": "DPM++ 2M", "Size": "1024x1024"}
        still = {"H3 Frames": "1", "H3 Output": "Still image"}
        still_stray = {
            "H3 Frames": "1",
            "H3 Output": "Still image",
            video_hires.INFOTEXT: "0.5x, 3 steps @ 0.6 (regen2k)",
            temporal_desmear.INFOTEXT: f"{temporal_desmear.MODE_AUTO}, 3 steps, 48 fps",
            extend.INFOTEXT: "2 windows, overlap 22f, fade 4f",
        }
        for params in ({}, sdxl, still, still_stray):
            for fn in parsers:
                with self.subTest(fn=fn.__name__, params=params):
                    self.assertIsNone(fn(params))

    def test_mp4_and_json_sidecar_end_to_end_roundtrip(self):
        hires_cfg = video_hires.VideoHiresSettings(
            scale="0.6x", refiner=video_hires.REFINER_REGEN_2K, steps=3, strength=0.72
        )
        desmear_cfg = temporal_desmear.DesmearSettings(
            mode=temporal_desmear.MODE_AUTO_2X, steps=4, output_48fps=True
        )
        cont_cfg = extend.ContinuationSettings(
            save_latent=True, windows=3, continue_from="prev.h3cont.safetensors",
            overlap_frames=39, crossfade_frames=7,
        )
        full_info = (
            "ocean waves\n"
            f"Steps: 8, Sampler: Euler, Size: 832x480, H3 Frames: 73, H3 Output: Video, "
            f"{video_hires.INFOTEXT}: {json.dumps(hires_cfg.label(), ensure_ascii=False)}, "
            f"{temporal_desmear.INFOTEXT}: {json.dumps(desmear_cfg.label(), ensure_ascii=False)}, "
            f"{extend.INFOTEXT}: {json.dumps(cont_cfg.label(), ensure_ascii=False)}, "
            f"{video_hires.ATTN_INFOTEXT}: H3 Sparse"
        )
        # MP4 comment round-trip
        mp4_text = infotext.extract_h3_infotext(_make_mp4_with_comment(full_info))
        self.assertEqual(mp4_text, full_info)
        mp4_params = _parse_infotext_kv(mp4_text)
        self.assertEqual(infotext.pasted_hires_scale(mp4_params), "0.6x")
        self.assertEqual(infotext.pasted_hires_refiner(mp4_params), video_hires.REFINER_REGEN_2K)
        self.assertEqual(infotext.pasted_hires_steps(mp4_params), 3)
        self.assertAlmostEqual(infotext.pasted_hires_strength(mp4_params), 0.72, places=6)
        self.assertEqual(infotext.pasted_desmear_mode(mp4_params), temporal_desmear.MODE_AUTO_2X)
        self.assertEqual(infotext.pasted_desmear_steps(mp4_params), 4)
        self.assertIs(infotext.pasted_desmear_48fps(mp4_params), True)
        self.assertEqual(infotext.pasted_cont_windows(mp4_params), 3)
        self.assertEqual(infotext.pasted_cont_overlap(mp4_params), extend.overlap_label(39))
        self.assertEqual(infotext.pasted_cont_crossfade(mp4_params), 7)

        # Structured JSON sidecar lacking `infotext`
        sidecar = json.dumps({
            "prompt": "ocean waves",
            "frames": 73,
            "steps": 8,
            "width": 832,
            "height": 480,
            "sampler": "Euler",
            "include_audio": True,
            "video_hires": hires_cfg.label(),
            "temporal_desmear": desmear_cfg.label(),
            "attention_mode": "H3 Sparse",
            "continuation": cont_cfg.label(),
        }).encode("utf-8")
        rebuilt = infotext.extract_h3_infotext(sidecar)
        self.assertIsNotNone(rebuilt)
        rebuilt_params = _parse_infotext_kv(rebuilt)
        self.assertEqual(infotext.pasted_hires_refiner(rebuilt_params), video_hires.REFINER_REGEN_2K)
        self.assertEqual(infotext.pasted_desmear_mode(rebuilt_params), temporal_desmear.MODE_AUTO_2X)
        self.assertIs(infotext.pasted_desmear_48fps(rebuilt_params), True)
        self.assertEqual(infotext.pasted_cont_windows(rebuilt_params), 3)
        self.assertEqual(infotext.pasted_cont_crossfade(rebuilt_params), 7)
        self.assertEqual(infotext.pasted_attention_mode(rebuilt_params), "H3 Sparse")


@unittest.skipIf(torch is None, "needs torch")
class RecentLatentsTests(unittest.TestCase):
    def setUp(self):
        recent_latents.clear_recent()

    def tearDown(self):
        recent_latents.clear_recent()

    def _write_ckpt(self, path: Path, *, frames: int = 22, width: int = 64, height: int = 64, is_full: bool = False):
        lat_t = (frames - 5) // 17 * 5 + 2
        video = torch.zeros(1, 24, lat_t, height // 16, width // 16)
        extend.save_checkpoint(
            path, video, None, frames=frames, width=width, height=height, seed=1, is_full=is_full
        )

    def test_ring_order_prefer_full_and_thread_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            p_full = root / "clip1.h3full.safetensors"
            p_cont = root / "clip2.h3cont.safetensors"
            recent_latents.record_saved(p_full, is_full=True)
            recent_latents.record_saved(p_cont, is_full=False)
            self.assertEqual(recent_latents.latest_saved(prefer_full=True), str(p_full))
            self.assertEqual(recent_latents.latest_saved(prefer_full=False), str(p_cont))

            # Recording an existing path moves it to front
            recent_latents.record_saved(p_full, is_full=True)
            self.assertEqual(recent_latents.latest_saved(prefer_full=False), str(p_full))

            # Concurrent writers never corrupt state
            def worker(idx: int):
                for j in range(25):
                    recent_latents.record_saved(root / f"w{idx}_{j}.h3cont.safetensors", is_full=False)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertIsNotNone(recent_latents.latest_saved(prefer_full=False))

            recent_latents.clear_recent()
            self.assertIsNone(recent_latents.latest_saved())

    def test_list_recent_latents_mtime_sort_dedup_limit_and_privacy_labels(self):
        with tempfile.TemporaryDirectory(prefix="alice_secret_dir_") as tmp:
            root = Path(tmp).resolve() / "outputs"
            sub = root / "2026-12-26"
            sub.mkdir(parents=True)

            older = root / "older.h3cont.safetensors"
            newer = sub / "newer.h3full.safetensors"
            corrupt = root / "corrupt.h3cont.safetensors"
            self._write_ckpt(older, frames=22, width=64, height=64, is_full=False)
            self._write_ckpt(newer, frames=39, width=96, height=64, is_full=True)
            corrupt.write_bytes(b"not a safetensors file")

            os.utime(older, (1000, 1000))
            os.utime(corrupt, (1500, 1500))
            os.utime(newer, (2000, 2000))

            # Also track `newer` in memory to confirm deduplication
            recent_latents.record_saved(newer, is_full=True)
            choices = recent_latents.list_recent_latents([root], limit=10)
            self.assertEqual([val for _lbl, val in choices], [str(newer), str(corrupt), str(older)])
            self.assertEqual(choices[0][0], "newer.h3full.safetensors (full · 39f · 96x64)")
            self.assertEqual(choices[1][0], "corrupt.h3cont.safetensors")
            self.assertEqual(choices[2][0], "older.h3cont.safetensors (cont · 22f · 64x64)")

            # Strict privacy: zero host directories or usernames in display labels
            for label, _val in choices:
                self.assertNotIn("alice", label.lower())
                self.assertNotIn(str(root), label)
                self.assertNotIn(os.sep, label)

            self.assertEqual(len(recent_latents.list_recent_latents([root], limit=2)), 2)
            self.assertEqual(recent_latents.list_recent_latents([root], limit=0), [])

    def test_default_limit_50_and_staging_dir_excluded_but_resolvable(self):
        with tempfile.TemporaryDirectory(prefix="alice_cap50_") as tmp:
            root = Path(tmp).resolve() / "outputs"
            root.mkdir()
            staging = root / recent_latents.UPLOAD_STAGING_DIRNAME
            staging.mkdir()

            for i in range(55):
                p = root / f"clip_{i:02d}.h3cont.safetensors"
                p.write_bytes(b"placeholder")
                os.utime(p, (1000 + i, 1000 + i))

            staged = staging / "deadbeef_uploaded.h3full.safetensors"
            staged.write_bytes(b"placeholder")
            os.utime(staged, (99999, 99999))

            # Default limit is 50 and unrecorded staging directory files are excluded from disk scan
            choices = recent_latents.list_recent_latents([root])
            self.assertEqual(len(choices), 50)
            self.assertFalse(any(recent_latents.UPLOAD_STAGING_DIRNAME in val for _lbl, val in choices))

            # ui_quick_route.refresh_choices also defaults to 50
            fake_gr = _fake_gradio_module()
            with _isolated_fake_gradio(fake_gr, ("ui_quick_route",)) as (ui_quick_route,):
                ref = ui_quick_route.refresh_choices([root])
                self.assertEqual(len(ref["choices"]), 50)

                # Once explicitly recorded (X-H3-Add-Recent: 1), it appears #1 and auto-selects on refresh
                recent_latents.record_saved(staged, is_full=True)
                recent_latents.request_select_next(staged)
                choices_with_added = recent_latents.list_recent_latents([root])
                self.assertEqual(choices_with_added[0][1], str(staged))
                ref2 = ui_quick_route.refresh_choices([root], current_value=ref["value"])
                self.assertEqual(ref2["value"], str(staged))
                self.assertIsNone(recent_latents.pop_select_next())

            # resolve_recent_latent() MUST still accept staged upload files strictly inside allowed_roots
            self.assertEqual(recent_latents.resolve_recent_latent(str(staged), [root]), str(staged))

    def test_resolve_recent_latent_rejects_attacks_and_never_leaks_paths(self):
        with tempfile.TemporaryDirectory(prefix="alice_host_") as tmp:
            base = Path(tmp).resolve()
            root = base / "outputs"
            outside = base / "outside"
            root.mkdir()
            outside.mkdir()
            valid = root / "ok.h3cont.safetensors"
            valid.write_bytes(b"x")
            outside_latent = outside / "secret.h3full.safetensors"
            outside_latent.write_bytes(b"x")
            plain = root / "model.safetensors"
            plain.write_bytes(b"x")
            subdir_fake = root / "fake.h3cont.safetensors"
            subdir_fake.mkdir()

            self.assertEqual(recent_latents.resolve_recent_latent(str(valid), [root]), str(valid))

            attacks = [
                "",
                None,
                f"{root}/evil\x00.h3cont.safetensors",
                f"{root}/../outside/secret.h3full.safetensors",
                r"..\outside\secret.h3full.safetensors",
                r"C:\Users\Alice\outputs\clip.h3cont.safetensors",
                r"C:\Users\Alice\\",
                r"\\fileserver\users\alice\clip.h3cont.safetensors",
                r"\Users\Alice\clip.h3cont.safetensors",
                "/home/alice/",
                "/home/alice",
                "/home/alice/..",
                "/home/alice/.",
                "/home/alice/secret_folder/..",
                "relative.h3cont.safetensors",
                str(root / "missing.h3cont.safetensors"),
                str(outside_latent),
                str(plain),
                str(subdir_fake),
            ]
            if hasattr(os, "symlink"):
                escape_link = root / "escape.h3full.safetensors"
                os.symlink(outside_latent, escape_link)
                attacks.append(str(escape_link))
                non_latent_target = root / "notes.txt"
                non_latent_target.write_text("hi", encoding="utf-8")
                bad_type_link = root / "disguised.h3cont.safetensors"
                os.symlink(non_latent_target, bad_type_link)
                attacks.append(str(bad_type_link))

            for attack in attacks:
                with self.subTest(attack=attack):
                    with self.assertRaises(H3Error) as ctx:
                        recent_latents.resolve_recent_latent(attack, [root])
                    msg = str(ctx.exception)
                    self.assertNotIn(str(base), msg)
                    self.assertNotIn("alice", msg.lower())
                    self.assertNotIn("secret_folder", msg.lower())
                    self.assertNotIn("users", msg.lower())
                    self.assertNotIn("fileserver", msg.lower())

            with self.assertRaises(H3Error):
                recent_latents.resolve_recent_latent(str(valid), [])

    def test_integration_finalize_records_saved_latents(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ckpt_path = root / "clip.h3cont.safetensors"
            full_path = root / "clip.h3full.safetensors"
            final_mp4 = root / "clip.mp4"
            video = torch.zeros(1, 24, 7, 4, 4)  # 22f, 64x64
            cont = extend.ContinuationSettings(save_latent=True, save_full_latent=True)
            p = types.SimpleNamespace(prompt="test prompt")
            request = types.SimpleNamespace(width=64, height=64)
            generation = types.SimpleNamespace(seed=42)
            processed = types.SimpleNamespace(comments="")

            # Case 1: single window -> only saved_latent written, saved_full_latent empty
            saved_l, saved_f = integration._finalize_continuation_checkpoints(
                p=p, processed=processed, request=request, generation=generation,
                continuation=cont, cont_source=None, end_source=None,
                stitched_prev="", stitched_end="", completed_windows=1,
                final_video_path=final_mp4, checkpoint_path=ckpt_path, full_checkpoint_path=full_path,
                saved_window_index=0, total_frames=22, last_seed=42,
                last_video_latent=video, last_audio_latent=None,
                full_video_latent=None, full_audio_latent=None, full_window_specs=[],
                video_roots=(root,),
            )
            self.assertTrue(saved_l)
            self.assertEqual(saved_f, "")
            self.assertEqual(recent_latents.latest_saved(prefer_full=True), str(Path(saved_l).resolve()))

            # Case 2: multi-window -> both saved_latent and saved_full_latent recorded
            specs = [
                extend.window_spec_entry(0, 7, overlap_frames=0, prompt="w1", seed=1),
                extend.window_spec_entry(2, 7, overlap_frames=5, prompt="w2", seed=2),
            ]
            saved_l2, saved_f2 = integration._finalize_continuation_checkpoints(
                p=p, processed=processed, request=request, generation=generation,
                continuation=cont, cont_source=None, end_source=None,
                stitched_prev="", stitched_end="", completed_windows=2,
                final_video_path=final_mp4, checkpoint_path=ckpt_path, full_checkpoint_path=full_path,
                saved_window_index=1, total_frames=39, last_seed=2,
                last_video_latent=video, last_audio_latent=None,
                full_video_latent=video, full_audio_latent=None, full_window_specs=specs,
                video_roots=(root,),
            )
            self.assertTrue(saved_l2)
            self.assertTrue(saved_f2)
            self.assertEqual(recent_latents.latest_saved(prefer_full=True), str(Path(saved_f2).resolve()))


class QuickRouteAndPanelAbiTests(unittest.TestCase):
    def setUp(self):
        recent_latents.clear_recent()

    def tearDown(self):
        recent_latents.clear_recent()

    def test_quick_route_callbacks_and_privacy(self):
        fake_gr = _fake_gradio_module()
        with _isolated_fake_gradio(fake_gr, ("ui_quick_route",)) as (ui_quick_route,):
            with tempfile.TemporaryDirectory(prefix="alice_route_") as tmp:
                root = Path(tmp).resolve() / "outputs"
                root.mkdir()
                ckpt = root / "scene.h3full.safetensors"
                if torch is not None:
                    video = torch.zeros(1, 24, 7, 4, 4)
                    extend.save_checkpoint(ckpt, video, None, frames=22, width=64, height=64, seed=1, is_full=True)
                else:
                    ckpt.write_bytes(b"placeholder")
                recent_latents.record_saved(ckpt, is_full=True)

                # Refresh keeps valid selection or picks newest
                ref = ui_quick_route.refresh_choices([root], current_value=None)
                self.assertEqual(ref["value"], str(ckpt))
                self.assertEqual(ref["choices"][0][1], str(ckpt))
                self.assertNotIn("alice", ref["choices"][0][0].lower())
                self.assertNotIn(str(root), ref["choices"][0][0])

                # Route selected item to all 4 targets
                s_mode, s_file, s_status = ui_quick_route.route_selected(str(ckpt), "start", [root])
                self.assertEqual(s_mode["value"], extend.ANCHOR_LATENT)
                self.assertEqual(s_file, str(ckpt))
                self.assertIn("scene.h3full.safetensors", s_status["value"])
                self.assertNotIn("alice", s_status["value"].lower())

                e_mode, e_file, e_status = ui_quick_route.route_selected(str(ckpt), "end", [root])
                self.assertEqual(e_mode["value"], extend.ANCHOR_LATENT)
                self.assertEqual(e_file, str(ckpt))
                self.assertTrue(e_status["visible"])

                f_scale, f_file, f_status = ui_quick_route.route_selected(None, "from_latent", [root])
                self.assertEqual(f_scale["value"], video_hires.SCALE_FROM_LATENT)
                self.assertEqual(f_file, str(ckpt))
                self.assertNotIn(str(root), f_status["value"])

                t_file, t_status = ui_quick_route.route_selected(None, "trim", [root])
                self.assertEqual(t_file, str(ckpt))
                self.assertNotIn(str(root), t_status["value"])

                # Invalid selection -> no-op updates + basename-only status
                bad = "/home/alice/secret/evil.h3cont.safetensors"
                bs_mode, bs_file, bs_status = ui_quick_route.route_selected(bad, "start", [root])
                self.assertNotIn("value", bs_mode)
                self.assertNotIn("value", bs_file)
                self.assertTrue(bs_status["visible"])
                self.assertNotIn("alice", bs_status["value"].lower())
                self.assertNotIn("/home/", bs_status["value"])

                # Empty tracker & no selection -> graceful message
                recent_latents.clear_recent()
                bt_file, bt_status = ui_quick_route.route_selected(None, "trim", [root])
                self.assertNotIn("value", bt_file)
                self.assertIn("No recent latent", bt_status["value"])

    def test_empty_state_placeholder_and_fallback_status_clarity(self):
        fake_gr = _fake_gradio_module()
        with _isolated_fake_gradio(fake_gr, ("ui_quick_route",)) as (ui_quick_route,):
            with tempfile.TemporaryDirectory(prefix="alice_empty_") as tmp:
                root = Path(tmp).resolve() / "outputs"
                root.mkdir()
                ref = ui_quick_route.refresh_choices([root], current_value=None)
                self.assertEqual(ref["value"], "")
                self.assertEqual(ref["choices"], [(ui_quick_route.EMPTY_PICKER_LABEL, "")])

                ckpt = root / "fallback.h3full.safetensors"
                ckpt.write_bytes(b"placeholder")
                recent_latents.record_saved(ckpt, is_full=True)

                # Explicit empty selection triggers fallback wording ("Routed latest saved ...")
                _t_file, fb_status = ui_quick_route.route_selected("", "trim", [root])
                self.assertIn("Routed latest saved", fb_status["value"])
                self.assertIn("`fallback.h3full.safetensors`", fb_status["value"])
                self.assertNotIn("alice", fb_status["value"].lower())

                # Explicit valid selection uses standard wording ("Routed `...`")
                _t_file2, sel_status = ui_quick_route.route_selected(str(ckpt), "trim", [root])
                self.assertTrue(sel_status["value"].startswith("Routed `fallback.h3full.safetensors`"))

    def test_js_python_reconstruct_infotext_parity(self):
        import shutil
        import subprocess

        if not shutil.which("node"):
            self.skipTest("node required for JS/Python parity test")
        js_path = Path(__file__).resolve().parent.parent / "javascript" / "h3_drop_infotext.js"
        payloads = [
            {
                "prompt": "ocean waves at dusk",
                "negative_prompt": "blurry",
                "steps": 8,
                "sampler": "Euler",
                "scheduler": "Simple",
                "cfg": 1,
                "seed": 42,
                "width": 832,
                "height": 480,
                "frames": 73,
                "fps": 24,
                "include_audio": True,
                "video_hires": "0.6x, 3 steps @ 0.72 (regen2k)",
                "temporal_desmear": "Auto (1x–4x), 4 steps, 48 fps",
                "attention_mode": "H3 Sparse",
                "continuation": '3 windows, "quoted": seam, overlap 39f, fade 7f',
            },
            {
                "prompt": "multiline\ncheck",
                "frames": 1,
                "seed": 7,
                "video_hires": "0.5x\n2 steps @ 0.55 (current)",
                "temporal_desmear": "   ",
                "attention_mode": "Default",
            },
        ]
        node_script = (
            "const fs = require('fs');"
            "const vm = require('vm');"
            f"const code = fs.readFileSync({json.dumps(str(js_path))}, 'utf8');"
            "const ctx = { TextDecoder, DataView, Uint8Array, ArrayBuffer, console, JSON, Number, String, Object, RegExp, Event };"
            "ctx.globalThis = ctx;"
            "vm.runInNewContext(code, ctx);"
            f"const payloads = {json.dumps(payloads, ensure_ascii=False)};"
            "process.stdout.write(JSON.stringify(payloads.map((p) => ctx.__h3DropInfotext.reconstructInfotext(p))));"
        )
        proc = subprocess.run(["node", "-e", node_script], capture_output=True, text=True, check=True)
        js_outputs = json.loads(proc.stdout)
        for obj, js_text in zip(payloads, js_outputs):
            with self.subTest(prompt=obj["prompt"]):
                py_text = infotext.reconstruct_infotext(obj)
                self.assertEqual(js_text, py_text)
                if obj["frames"] > 1:
                    py_kv = _parse_infotext_kv(py_text)
                    js_kv = _parse_infotext_kv(js_text)
                    for key in ("H3 2-Stage", "H3 De-Smear", "H3 Attention", "H3 Continuation"):
                        self.assertEqual(js_kv[key], py_kv[key])
                        self.assertEqual(js_kv[key], obj[{
                            "H3 2-Stage": "video_hires",
                            "H3 De-Smear": "temporal_desmear",
                            "H3 Attention": "attention_mode",
                            "H3 Continuation": "continuation",
                        }[key]])

    def test_panel_inputs_abi_quick_route_placement_and_infotext_wiring(self):
        fake_gr = _fake_gradio_module()
        with _isolated_fake_gradio(
            fake_gr, ("ui_media", "ui_latent_editor", "ui_continuation", "ui_accel", "ui_quick_route", "ui")
        ) as (_ui_media, _ui_latent_editor, _ui_continuation, _ui_accel, ui_quick_route, ui), patch.object(
            temporal_desmear, "model_status", return_value=(False, "")
        ):

            ui.reset()
            self.addCleanup(ui.reset)
            with fake_gr.Blocks() as demo:
                for name, comp in (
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
                panel.bind("test")

            # Strict append-only ABI check (0..66 unchanged, 67 = PANEL_ASYNC_PREFETCH)
            self.assertEqual(integration.PANEL_DESMEAR.stop, 62)
            self.assertEqual(integration.PANEL_CONT_EXTRAS.stop, 67)
            self.assertEqual(len(panel.inputs), 68)
            self.assertEqual(len(panel.inputs), integration.PANEL_ASYNC_PREFETCH + 1)
            self.assertEqual(panel.inputs[integration.PANEL_BLANK], [panel.blank, panel.blank_from, panel.blank_to])
            self.assertIs(panel.inputs[integration.PANEL_BETTER_SOUND], panel.better_sound)
            self.assertIs(panel.inputs[integration.PANEL_CONT_SAVE_FULL], panel.cont_save_full)
            self.assertIs(panel.inputs[integration.PANEL_HIRES_OVERRIDE_LORAS], panel.hires_override_loras)
            self.assertEqual(
                panel.inputs[integration.PANEL_DESMEAR],
                [panel.desmear_mode, panel.desmear_steps, panel.desmear_48fps],
            )
            self.assertEqual(
                panel.inputs[integration.PANEL_STRENGTHS],
                [panel.last_frame_strength, panel.ref_strength],
            )
            self.assertEqual(
                panel.inputs[integration.PANEL_CONT_EXTRAS],
                [panel.cont_auto_trim_frozen, panel.cont_match_luma, panel.cont_pin_end_overlap],
            )

            # Quick-route row lives inside prompt_bar and outside Panel.inputs
            self.assertIn(panel.quick_route_row, panel.prompt_bar.children)
            self.assertIn(panel.quick_route_status, panel.prompt_bar.children)
            self.assertIs(panel.quick_route_status.visible, False)
            self.assertIs(panel.recent_latent_picker.allow_custom_value, False)
            self.assertEqual(panel.recent_latent_picker.value, "")
            self.assertEqual(panel.recent_latent_picker.choices, [(ui_quick_route.EMPTY_PICKER_LABEL, "")])
            self.assertEqual(panel.recent_latent_picker.kwargs.get("placeholder"), ui_quick_route.EMPTY_PICKER_LABEL)
            self.assertTrue(getattr(panel.recent_latent_picker, "do_not_save_to_config", False))
            for comp in (
                panel.recent_latent_picker,
                panel.recent_latent_refresh_btn,
                panel.route_start_btn,
                panel.route_end_btn,
                panel.route_from_latent_btn,
                panel.route_trim_btn,
            ):
                self.assertNotIn(comp, panel.inputs)

            # Unique labels for Forge ui-config.json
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

            # Infotext fields wired (Panel.infotext_fields untouched, video_infotext_fields has 9 new entries)
            self.assertEqual(len(panel.infotext_fields), 4)
            vfields = [comp for comp, _fn in panel.video_infotext_fields]
            for expected_comp in (
                panel.hires_refiner,
                panel.hires_steps,
                panel.hires_strength,
                panel.desmear_mode,
                panel.desmear_steps,
                panel.desmear_48fps,
                panel.cont_windows,
                panel.cont_overlap,
                panel.cont_crossfade,
            ):
                self.assertIn(expected_comp, vfields)

            # Bindings registered for refresh + all 4 route buttons
            for btn in (
                panel.recent_latent_refresh_btn,
                panel.route_start_btn,
                panel.route_end_btn,
                panel.route_from_latent_btn,
                panel.route_trim_btn,
            ):
                self.assertTrue(any(ev.name == "click" for ev in btn.events), btn.elem_id)

            # Verify load event registered for refresh_recent
            self.assertTrue(
                any(ev.name == "load" and getattr(ev.fn, "__name__", "") == "refresh_recent" for ev in demo.fns)
            )


if __name__ == "__main__":
    unittest.main()
