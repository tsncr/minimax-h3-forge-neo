"""Tests for H3 Spot-Repair & Stretch Studio FastAPI routes, security/privacy, Quick-Route DOM & Panel ABI."""

from __future__ import annotations

import base64
import getpass
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from forge_h3 import (
    extend,
    integration,
    recent_latents,
    spot_repair,
    spot_repair_routes,
    temporal_desmear,
)
from tests.test_quick_route_and_infotext import (
    _fake_gradio_module,
    _isolated_fake_gradio,
)


def _make_png_bytes(width: int = 64, height: int = 64, color=(180, 90, 60)) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_mask_b64(width: int = 64, height: int = 64, fill: int = 255) -> str:
    arr = np.zeros((height, width), dtype=np.uint8)
    arr[height // 4 : (3 * height) // 4, width // 4 : (3 * width) // 4] = fill
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _write_full_ckpt(path: Path, *, frames: int = 56, width: int = 64, height: int = 64, with_audio: bool = True):
    lat_t = extend.latent_frames(frames)
    video = torch.zeros(1, 24, lat_t, height // 16, width // 16)
    audio = torch.zeros(1, 32, 2, max(1, extend.overlap_audio_t(frames))) if with_audio else None
    extend.save_checkpoint(path, video, audio, frames=frames, width=width, height=height, seed=7, is_full=True)


def _assert_no_host_leak(testcase: unittest.TestCase, text: str, *forbidden: str):
    low = text.lower()
    for token in forbidden:
        if token:
            testcase.assertNotIn(token.lower(), low, f"Leaked {token!r} in response: {text!r}")
    for marker in ("/home/", "/tmp/", "/users/", "/data/", "c:\\", "\\\\"):
        testcase.assertNotIn(marker, low, f"Leaked path marker {marker!r} in response: {text!r}")


class SpotRepairRoutesTests(unittest.TestCase):
    def setUp(self):
        spot_repair.clear_all_jobs()
        spot_repair_routes.clear_path_tokens()
        recent_latents.clear_recent()

        self._tmp = tempfile.TemporaryDirectory(prefix="alice_sr_routes_")
        self.base = Path(self._tmp.name).resolve()
        self.root = self.base / "outputs"
        self.outside = self.base / "outside"
        self.root.mkdir()
        self.outside.mkdir()

        self.ckpt = self.root / "hero_scene.h3full.safetensors"
        _write_full_ckpt(self.ckpt, frames=56, width=64, height=64, with_audio=True)
        self.outside_ckpt = self.outside / "secret_clip.h3full.safetensors"
        _write_full_ckpt(self.outside_ckpt, frames=22, width=64, height=64, with_audio=False)
        self.plain_file = self.root / "weights.safetensors"
        self.plain_file.write_bytes(b"not-a-latent")

        self.app = FastAPI()
        self.registered = spot_repair_routes.register_routes(self.app)
        self.client = TestClient(self.app)

        self._env_patch = patch.object(
            spot_repair_routes,
            "_env_settings",
            return_value=([self.root], "", "", True),
        )
        self._env_patch.start()
        self.username = getpass.getuser()

    def tearDown(self):
        self._env_patch.stop()
        spot_repair.clear_all_jobs()
        spot_repair_routes.clear_path_tokens()
        recent_latents.clear_recent()
        self._tmp.cleanup()

    def _forbidden_strings(self) -> tuple[str, ...]:
        items = [str(self.base), str(self.root), str(self.outside), "alice_sr_routes_"]
        if self.username and len(self.username) >= 3:
            items.append(self.username)
        return tuple(items)

    def test_register_routes_is_idempotent_and_handles_none(self):
        self.assertTrue(self.registered)
        # Second registration on the same app is a no-op
        self.assertFalse(spot_repair_routes.register_routes(self.app))
        # Even if state flag is cleared, existing route detection prevents duplicate registration
        self.app.state._h3_spot_repair_routes_registered = False
        self.assertFalse(spot_repair_routes.register_routes(self.app))
        paths = [p for p in self.app.openapi()["paths"] if p.startswith("/h3/spot_repair")]
        self.assertEqual(
            sorted(paths),
            [
                "/h3/spot_repair/apply",
                "/h3/spot_repair/capabilities",
                "/h3/spot_repair/clear",
                "/h3/spot_repair/filmstrip",
                "/h3/spot_repair/frame",
                "/h3/spot_repair/inspect",
                "/h3/spot_repair/sam_segment",
                "/h3/spot_repair/sam_track",
                "/h3/spot_repair/status",
                "/h3/spot_repair/upload",
            ],
        )
        # Count registered route entries (must be exactly 10, no duplicates)
        route_count = len(spot_repair_routes._iter_route_paths(self.app) & set(paths))
        self.assertEqual(route_count, 10)
        self.assertEqual(len([r for r in self.app.routes if getattr(r, "original_router", None) is not None]), 1)
        self.assertFalse(spot_repair_routes.register_routes(None))

    def test_capabilities_endpoint_sanitizes_models(self):
        with patch.object(
            spot_repair,
            "capabilities",
            return_value={
                "sam3_available": False,
                "sam3_text_available": False,
                "fun_controlnet_models": ["/home/alice/models/ControlNet/minimax_h3_fun_controlnet_union_2.0.safetensors"],
                "default_fps": 24,
            },
        ):
            res = self.client.get("/h3/spot_repair/capabilities")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["sam3_available"], False)
        self.assertEqual(body["sam3_text_available"], False)
        self.assertEqual(body["fun_controlnet_models"], ["minimax_h3_fun_controlnet_union_2.0.safetensors"])
        self.assertEqual(body["default_fps"], 24)
        _assert_no_host_leak(self, res.text, *self._forbidden_strings(), "alice")

    def test_inspect_returns_opaque_token_and_empty_path_uses_latest(self):
        recent_latents.record_saved(self.ckpt, is_full=True)
        res = self.client.post("/h3/spot_repair/inspect", json={"path": "", "tab": "txt2img"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["basename"], "hero_scene.h3full.safetensors")
        self.assertEqual(data["width"], 64)
        self.assertEqual(data["height"], 64)
        self.assertEqual(data["frames"], 56)
        self.assertEqual(data["fps"], 24)
        self.assertEqual(data["valid_left_cuts"], [22, 39])
        self.assertEqual(data["valid_right_starts"], [17, 34])
        self.assertFalse(data["has_mp4"])
        self.assertTrue(data["has_audio"])
        self.assertIsNone(data["armed_job"])
        # Must be an opaque token, NOT the raw host path
        self.assertNotEqual(data["path"], str(self.ckpt))
        self.assertNotIn(os.sep, data["path"])
        _assert_no_host_leak(self, res.text, *self._forbidden_strings())

        # Re-inspecting with the opaque token returns the same token and works cleanly
        res2 = self.client.post("/h3/spot_repair/inspect", json={"path": data["path"], "tab": "txt2img"})
        self.assertEqual(res2.status_code, 200)
        self.assertEqual(res2.json()["path"], data["path"])

    def test_frame_and_filmstrip_endpoints(self):
        token = self.client.post("/h3/spot_repair/inspect", json={"path": str(self.ckpt)}).json()["path"]
        png = _make_png_bytes(64, 64)
        with patch.object(spot_repair, "extract_single_frame_png", return_value=png):
            r_frame = self.client.get("/h3/spot_repair/frame", params={"path": token, "frame": 12})
        self.assertEqual(r_frame.status_code, 200)
        self.assertEqual(r_frame.headers["content-type"], "image/png")
        self.assertTrue(r_frame.content.startswith(b"\x89PNG"))

        # Negative & non-integer frame -> 400
        for bad_frame in (-3, "abc"):
            r_bad_f = self.client.get("/h3/spot_repair/frame", params={"path": token, "frame": bad_frame})
            self.assertEqual(r_bad_f.status_code, 400)
            _assert_no_host_leak(self, r_bad_f.text, *self._forbidden_strings())

        # Unavailable preview -> 404
        with patch.object(
            spot_repair,
            "extract_single_frame_png",
            side_effect=spot_repair.H3Error("Preview frame unavailable (no companion MP4 or TAEH3 decoder)."),
        ):
            r_404 = self.client.get("/h3/spot_repair/frame", params={"path": token, "frame": 0})
        self.assertEqual(r_404.status_code, 404)

        # Filmstrip all 3 modes (single-row wide horizontal strip)
        strip = Image.new("RGB", (896, 64), (40, 120, 200))
        for mode in ("first", "second", "excise"):
            with patch.object(spot_repair, "extract_timeline_filmstrip", return_value=strip):
                r_fs = self.client.get("/h3/spot_repair/filmstrip", params={"path": token, "mode": mode})
            self.assertEqual(r_fs.status_code, 200)
            self.assertEqual(r_fs.headers["content-type"], "image/png")
            self.assertTrue(r_fs.content.startswith(b"\x89PNG"))
            out_img = Image.open(io.BytesIO(r_fs.content))
            self.assertEqual(out_img.height, 64)
            self.assertGreater(out_img.width, out_img.height * 4)

        r_bad_mode = self.client.get("/h3/spot_repair/filmstrip", params={"path": token, "mode": "bogus"})
        self.assertEqual(r_bad_mode.status_code, 400)

        with patch.object(spot_repair, "extract_timeline_filmstrip", return_value=None):
            r_fs_404 = self.client.get("/h3/spot_repair/filmstrip", params={"path": token, "mode": "first"})
        self.assertEqual(r_fs_404.status_code, 404)

    def test_sam_segment_and_track_absent_503_and_present_200(self):
        token = self.client.post("/h3/spot_repair/inspect", json={"path": str(self.ckpt)}).json()["path"]

        # Absent -> HTTP 503
        with patch.object(
            spot_repair,
            "capabilities",
            return_value={"sam3_available": False, "sam3_text_available": False, "fun_controlnet_models": [], "default_fps": 24},
        ):
            r_seg = self.client.post(
                "/h3/spot_repair/sam_segment",
                json={"path": token, "frame": 10, "text": "hand", "points": [[16, 16, 1]], "box": None},
            )
            r_trk = self.client.post(
                "/h3/spot_repair/sam_track",
                json={"path": token, "in_frame": 10, "out_frame": 30, "seed_frame": 10, "text": "hand", "step": 5},
            )
        self.assertEqual(r_seg.status_code, 503)
        self.assertEqual(r_trk.status_code, 503)
        _assert_no_host_leak(self, r_seg.text + r_trk.text, *self._forbidden_strings())

        # Text-only when SAM3 present without text support -> HTTP 503
        with patch.object(
            spot_repair,
            "capabilities",
            return_value={"sam3_available": True, "sam3_text_available": False, "fun_controlnet_models": [], "default_fps": 24},
        ):
            r_txt_503 = self.client.post(
                "/h3/spot_repair/sam_segment",
                json={"path": token, "frame": 10, "text": "hand", "points": None, "box": None},
            )
        self.assertEqual(r_txt_503.status_code, 503)

        # Present -> HTTP 200
        fake_mask = np.zeros((64, 64), dtype=np.float32)
        fake_mask[16:48, 16:48] = 1.0
        fake_kf = {"10": _make_mask_b64(), "20": _make_mask_b64()}
        with (
            patch.object(
                spot_repair,
                "capabilities",
                return_value={"sam3_available": True, "sam3_text_available": True, "fun_controlnet_models": [], "default_fps": 24},
            ),
            patch.object(spot_repair, "extract_single_frame_png", return_value=_make_png_bytes(64, 64)),
            patch.object(spot_repair, "segment_frame_with_sam3", return_value=fake_mask) as mock_seg,
            patch.object(spot_repair, "track_range_with_sam3", return_value=(fake_kf, [10, 20], 25.0)) as mock_trk,
        ):
            r_seg_ok = self.client.post(
                "/h3/spot_repair/sam_segment",
                json={"path": token, "frame": 10, "text": "hand", "points": [[20, 20, 1]], "box": [10, 10, 50, 50]},
            )
            r_trk_ok = self.client.post(
                "/h3/spot_repair/sam_track",
                json={
                    "path": token,
                    "in_frame": 10,
                    "out_frame": 20,
                    "seed_frame": 10,
                    "text": "hand",
                    "seed_points": [[20, 20, 1]],
                    "seed_box": [10, 10, 50, 50],
                    "step": 0,
                },
            )
        self.assertEqual(r_seg_ok.status_code, 200)
        seg_body = r_seg_ok.json()
        self.assertTrue(seg_body["ok"])
        self.assertTrue(seg_body["mask_b64"])
        self.assertAlmostEqual(seg_body["coverage_pct"], 25.0, places=1)
        mock_seg.assert_called_once()

        self.assertEqual(r_trk_ok.status_code, 200)
        trk_body = r_trk_ok.json()
        self.assertTrue(trk_body["ok"])
        self.assertEqual(trk_body["tracked_frames"], [10, 20])
        self.assertEqual(set(trk_body["keyframes"].keys()), {"10", "20"})
        self.assertAlmostEqual(trk_body["coverage_pct"], 25.0, places=1)
        mock_trk.assert_called_once()

        # Dict points from Studio JS (with optional default label) normalize to canonical [[x, y, label], ...]
        with (
            patch.object(
                spot_repair,
                "capabilities",
                return_value={"sam3_available": True, "sam3_text_available": True, "fun_controlnet_models": [], "default_fps": 24},
            ),
            patch.object(spot_repair, "extract_single_frame_png", return_value=_make_png_bytes(64, 64)),
            patch.object(spot_repair, "segment_frame_with_sam3", return_value=fake_mask) as mock_seg_d,
            patch.object(spot_repair, "track_range_with_sam3", return_value=(fake_kf, [10, 20], 25.0)) as mock_trk_d,
        ):
            r_dict_seg = self.client.post(
                "/h3/spot_repair/sam_segment",
                json={
                    "path": token,
                    "frame": 10,
                    "points": [{"x": 0.5, "y": 0.25, "label": 1}, {"x": 0.1, "y": 0.9, "label": 0}, {"x": 0.2, "y": 0.3}],
                    "box": [0.1, 0.2, 0.8, 0.9],
                },
            )
            r_dict_trk = self.client.post(
                "/h3/spot_repair/sam_track",
                json={
                    "path": token,
                    "in_frame": 10,
                    "out_frame": 20,
                    "seed_frame": 10,
                    "seed_points": [{"x": 0.5, "y": 0.5, "label": 1}, [0.25, 0.75]],
                    "seed_box": [0.1, 0.2, 0.8, 0.9],
                },
            )
        self.assertEqual(r_dict_seg.status_code, 200, r_dict_seg.text)
        self.assertEqual(
            mock_seg_d.call_args.kwargs["points"],
            [[0.5, 0.25, 1.0], [0.1, 0.9, 0.0], [0.2, 0.3, 1.0]],
        )
        self.assertEqual(r_dict_trk.status_code, 200, r_dict_trk.text)
        self.assertEqual(
            mock_trk_d.call_args.kwargs["seed_points"],
            [[0.5, 0.5, 1.0], [0.25, 0.75, 1.0]],
        )

        # Invalid dict/list points -> HTTP 400
        bad_points_cases = [
            [{"x": 0.5}],
            [{"x": True, "y": 0.5, "label": 1}],
            [{"x": 0.5, "y": "nan", "label": 1}],
            [{"x": 0.5, "y": 0.5, "label": 2}],
            [{"x": 0.5, "y": 0.5, "label": True}],
            [[0.5, 0.5, 3]],
        ]
        for bad_pts in bad_points_cases:
            with self.subTest(bad_pts=bad_pts):
                r_bad = self.client.post(
                    "/h3/spot_repair/sam_segment",
                    json={"path": token, "frame": 10, "points": bad_pts},
                )
                self.assertEqual(r_bad.status_code, 400)

    def test_apply_all_three_modes_status_and_clear(self):
        token = self.client.post("/h3/spot_repair/inspect", json={"path": str(self.ckpt)}).json()["path"]
        mask_b64 = _make_mask_b64(64, 64)

        # Initial status is unarmed
        r_st0 = self.client.get("/h3/spot_repair/status", params={"tab": "txt2img"})
        self.assertEqual(r_st0.status_code, 200)
        self.assertEqual(r_st0.json(), {"armed": False, "summary": "", "mode": None, "basename": None})

        # 1) Repair mode
        r_rep = self.client.post(
            "/h3/spot_repair/apply",
            json={
                "tab": "txt2img",
                "path": token,
                "mode": "repair",
                "in_frame": 10,
                "out_frame": 30,
                "target_frames": None,
                "strength": 0.72,
                "steps": 6,
                "grow_px": 2,
                "feather_px": 4,
                "temporal_fade": 3,
                "invert": False,
                "pin_audio": True,
                "lock_background": False,
                "tracking_mode": "static",
                "keyframes": {"10": mask_b64},
            },
        )
        self.assertEqual(r_rep.status_code, 200)
        rep = r_rep.json()
        self.assertTrue(rep["ok"])
        self.assertTrue(rep["armed"])
        self.assertEqual(rep["mode"], "repair")
        self.assertEqual(rep["basename"], "hero_scene.h3full.safetensors")
        self.assertGreater(rep["area_pct"], 0.0)
        _assert_no_host_leak(self, r_rep.text, *self._forbidden_strings())

        # Status reflects armed job on txt2img only (img2img stays unarmed)
        self.assertTrue(self.client.get("/h3/spot_repair/status", params={"tab": "txt2img"}).json()["armed"])
        self.assertFalse(self.client.get("/h3/spot_repair/status", params={"tab": "img2img"}).json()["armed"])

        # Clear
        r_clr = self.client.post("/h3/spot_repair/clear", json={"tab": "txt2img"})
        self.assertEqual(r_clr.status_code, 200)
        self.assertTrue(r_clr.json()["cleared"])
        self.assertFalse(self.client.post("/h3/spot_repair/clear", json={"tab": "txt2img"}).json()["cleared"])
        self.assertFalse(self.client.get("/h3/spot_repair/status", params={"tab": "txt2img"}).json()["armed"])

        # 1b) Audio-only repair mode (no spatial mask keyframes required)
        r_aud = self.client.post(
            "/h3/spot_repair/apply",
            json={
                "tab": "txt2img",
                "path": token,
                "mode": "audio_repair",
                "in_frame": 10,
                "out_frame": 30,
                "strength": 1.0,
                "steps": 8,
                "keyframes": {},
            },
        )
        self.assertEqual(r_aud.status_code, 200, r_aud.text)
        aud = r_aud.json()
        self.assertTrue(aud["ok"])
        self.assertEqual(aud["mode"], "audio_repair")
        self.assertTrue(aud["armed"])
        self.assertIn("Audio Repair", aud["summary"])
        _assert_no_host_leak(self, r_aud.text, *self._forbidden_strings())
        self.assertEqual(self.client.post("/h3/spot_repair/clear", json={"tab": "txt2img"}).status_code, 200)

        # 2) Bridge BG Lock mode (real excision producing left/right checkpoints, returning basenames ONLY)
        r_br = self.client.post(
            "/h3/spot_repair/apply",
            json={
                "tab": "txt2img",
                "path": token,
                "mode": "bridge_bg_lock",
                "in_frame": 22,
                "out_frame": 34,
                "target_frames": 73,
                "strength": 0.8,
                "steps": 4,
                "grow_px": 0,
                "feather_px": 6,
                "temporal_fade": 2,
                "invert": False,
                "pin_audio": True,
                "lock_background": True,
                "tracking_mode": "static",
                "keyframes": {"22": mask_b64},
            },
        )
        self.assertEqual(r_br.status_code, 200, r_br.text)
        br = r_br.json()
        self.assertTrue(br["ok"])
        self.assertEqual(br["mode"], "bridge_bg_lock")
        self.assertEqual(br["target_frames"], 73)
        self.assertTrue(br["left_ckpt"])
        self.assertTrue(br["right_ckpt"])
        self.assertNotIn(os.sep, br["left_ckpt"])
        self.assertNotIn(os.sep, br["right_ckpt"])
        _assert_no_host_leak(self, r_br.text, *self._forbidden_strings())

        # Verify server-side armed job holds full paths for hidden Bridge sync
        armed = spot_repair.get_armed_job("txt2img")
        self.assertIsNotNone(armed)
        self.assertTrue(Path(armed.left_ckpt).is_file())
        self.assertTrue(Path(armed.right_ckpt).is_file())

        # 3) ControlNet mode — model absent fallback note
        fake_mask_mp4 = self.root / "hero_scene-mask.mp4"
        fake_mask_mp4.write_bytes(b"mp4")
        with (
            patch.object(spot_repair, "export_mask_video", return_value=str(fake_mask_mp4)),
            patch.object(spot_repair, "list_fun_controlnet_models", return_value=[]),
        ):
            r_cn_absent = self.client.post(
                "/h3/spot_repair/apply",
                json={
                    "tab": "txt2img",
                    "path": token,
                    "mode": "controlnet",
                    "in_frame": 10,
                    "out_frame": 30,
                    "keyframes": {"10": mask_b64},
                },
            )
        self.assertEqual(r_cn_absent.status_code, 200, r_cn_absent.text)
        cn_absent = r_cn_absent.json()
        self.assertIsNone(cn_absent["control_model"])
        self.assertTrue(cn_absent["fallback_note"])
        self.assertEqual(cn_absent["mask_mp4_name"], "hero_scene-mask.mp4")
        _assert_no_host_leak(self, r_cn_absent.text, *self._forbidden_strings())

        # 3b) ControlNet mode — model present
        with (
            patch.object(spot_repair, "export_mask_video", return_value=str(fake_mask_mp4)),
            patch.object(spot_repair, "list_fun_controlnet_models", return_value=["minimax_h3_fun_controlnet_union_2.0"]),
        ):
            r_cn_ok = self.client.post(
                "/h3/spot_repair/apply",
                json={
                    "tab": "txt2img",
                    "path": token,
                    "mode": "controlnet",
                    "in_frame": 10,
                    "out_frame": 30,
                    "keyframes": {"10": mask_b64},
                },
            )
        self.assertEqual(r_cn_ok.status_code, 200, r_cn_ok.text)
        cn_ok = r_cn_ok.json()
        self.assertEqual(cn_ok["control_model"], "minimax_h3_fun_controlnet_union_2.0")
        self.assertIsNone(cn_ok["fallback_note"])
        _assert_no_host_leak(self, r_cn_ok.text, *self._forbidden_strings())

    def test_adversarial_paths_and_dos_bounds_return_400_without_leaks(self):
        attacks = [
            f"{self.root}/../outside/secret_clip.h3full.safetensors",
            r"..\outside\secret_clip.h3full.safetensors",
            r"C:\Users\alice\outputs\secret_clip.h3full.safetensors",
            r"\\server\share\alice\secret_clip.h3full.safetensors",
            f"{self.root}/evil\x00.h3full.safetensors",
            str(self.outside_ckpt),
            str(self.plain_file),
            "unknown_opaque_token_xyz",
        ]
        if hasattr(os, "symlink"):
            escape_link = self.root / "escape.h3full.safetensors"
            os.symlink(self.outside_ckpt, escape_link)
            attacks.append(str(escape_link))

        for bad in attacks:
            with self.subTest(attack=bad):
                r_ins = self.client.post("/h3/spot_repair/inspect", json={"path": bad})
                self.assertEqual(r_ins.status_code, 400)
                _assert_no_host_leak(self, r_ins.text, *self._forbidden_strings(), "alice")

                r_frm = self.client.get("/h3/spot_repair/frame", params={"path": bad, "frame": 0})
                self.assertEqual(r_frm.status_code, 400)
                _assert_no_host_leak(self, r_frm.text, *self._forbidden_strings(), "alice")

        # Oversized mask & bad keyframe key DoS guards
        token = self.client.post("/h3/spot_repair/inspect", json={"path": str(self.ckpt)}).json()["path"]
        huge = "A" * (spot_repair_routes._MAX_SINGLE_MASK_B64 + 1)
        r_huge = self.client.post(
            "/h3/spot_repair/apply",
            json={"tab": "txt2img", "path": token, "mode": "repair", "in_frame": 0, "out_frame": 10, "keyframes": {"0": huge}},
        )
        self.assertEqual(r_huge.status_code, 400)
        _assert_no_host_leak(self, r_huge.text, *self._forbidden_strings())

        r_bad_key = self.client.post(
            "/h3/spot_repair/apply",
            json={"tab": "txt2img", "path": token, "mode": "repair", "in_frame": 0, "out_frame": 10, "keyframes": {"../x": "AA=="}},
        )
        self.assertEqual(r_bad_key.status_code, 400)

        r_nan = self.client.post(
            "/h3/spot_repair/apply",
            json={"tab": "txt2img", "path": token, "mode": "repair", "in_frame": 0, "out_frame": 10, "strength": "nan"},
        )
        self.assertEqual(r_nan.status_code, 400)

        r_tab = self.client.get("/h3/spot_repair/status", params={"tab": "invalid"})
        self.assertEqual(r_tab.status_code, 400)

    def test_sanitize_error_text_redacts_paths_and_username(self):
        user = getpass.getuser()
        raw = (
            f"Failed reading /home/{user}/secret/clip.h3full.safetensors "
            f"and C:\\Users\\{user}\\out\\a.mp4 and \\\\srv\\share\\b.png"
        )
        sanitized = spot_repair_routes._sanitize_error_text(raw)
        _assert_no_host_leak(self, sanitized, user)
        self.assertIn("clip.h3full.safetensors", sanitized)
        self.assertIn("a.mp4", sanitized)
        self.assertIn("b.png", sanitized)

        cases = [
            ("Cannot open /home/alice", "Cannot open <path>", ("alice", "/home/")),
            ("Cannot open /home/alice.", "Cannot open <path>.", ("alice", "/home/")),
            ("Cannot open /home/alice/", "Cannot open <path>", ("alice", "/home/")),
            ("Cannot open /Users/bob", "Cannot open <path>", ("bob", "/users/")),
            ("Cannot open /Users/bob/", "Cannot open <path>", ("bob", "/users/")),
            ("Cannot open C:\\Users\\alice", "Cannot open <path>", ("alice", "c:\\")),
            ("Cannot open C:\\Users\\alice\\", "Cannot open <path>", ("alice", "c:\\")),
            (
                "Error reading /users/bob/projects/clip.safetensors",
                "Error reading clip.safetensors",
                ("bob", "/users/", "projects"),
            ),
            (
                "Missing /Data/ai/forge/models/adetailer",
                "Missing adetailer",
                ("/data/", "ai/forge", "models/"),
            ),
            (
                "Cannot open /Workspace/alice/project/loras",
                "Cannot open loras",
                ("alice", "workspace", "project", "/"),
            ),
            (
                "Cannot open /application/alice/secret.safetensors",
                "Cannot open secret.safetensors",
                ("alice", "application", "/"),
            ),
            (
                "Cannot open /runbook/alice/bar.txt",
                "Cannot open bar.txt",
                ("alice", "runbook", "/"),
            ),
        ]
        for text, expected, forbidden in cases:
            with self.subTest(raw=text):
                out = spot_repair_routes._sanitize_error_text(text)
                self.assertEqual(out, expected)
                for bad in forbidden:
                    self.assertNotIn(bad.lower(), out.lower())

    def test_panel_inputs_abi_and_spot_repair_quick_route_dom_and_bridge_sync(self):
        fake_gr = _fake_gradio_module()
        with _isolated_fake_gradio(
            fake_gr, ("ui_media", "ui_latent_editor", "ui_continuation", "ui_accel", "ui_quick_route", "ui")
        ) as (_ui_media, _ui_latent_editor, _ui_continuation, _ui_accel, ui_quick_route, ui), patch.object(
            temporal_desmear, "model_status", return_value=(False, "")
        ):
            ui.reset()
            self.addCleanup(ui.reset)
            with fake_gr.Blocks():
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

            # Strict append-only ABI invariant (0..66 unchanged, 67 = PANEL_ASYNC_PREFETCH)
            self.assertEqual(integration.PANEL_DESMEAR.stop, 62)
            self.assertEqual(integration.PANEL_CONT_EXTRAS.stop, 67)
            self.assertEqual(len(panel.inputs), 68)
            self.assertEqual(len(panel.inputs), integration.PANEL_ASYNC_PREFETCH + 1)

            # New DOM contract elem_ids exist strictly outside Panel.inputs
            self.assertEqual(panel.route_spot_repair_btn.elem_id, "txt2img_h3_route_spot_repair")
            self.assertEqual(panel.spot_repair_badge.elem_id, "txt2img_h3_spot_repair_badge")
            self.assertEqual(panel.spot_repair_sync_bridge_btn.elem_id, "txt2img_h3_sr_sync_bridge")
            self.assertIs(panel.spot_repair_sync_group.visible, False)
            for comp in (
                panel.route_spot_repair_btn,
                panel.spot_repair_badge,
                panel.spot_repair_sync_group,
                panel.spot_repair_sync_bridge_btn,
            ):
                self.assertNotIn(comp, panel.inputs)

            # Hidden Bridge sync loads server-side ArmedSpotRepairJob using job.spec.mode
            left = self.root / "left.h3cont.safetensors"
            right = self.root / "right.h3cont.safetensors"
            _write_full_ckpt(left, frames=22)
            _write_full_ckpt(right, frames=22)
            job = spot_repair.ArmedSpotRepairJob(
                tab="txt2img",
                source_path=str(self.ckpt),
                spec=spot_repair.SpotRepairSpec(mode="bridge_bg_lock", in_frame=22, out_frame=34, target_frames=73),
                basename=self.ckpt.name,
                width=64,
                height=64,
                frames=56,
                area_pct=12.5,
                left_ckpt=str(left),
                right_ckpt=str(right),
            )
            spot_repair.arm_job("txt2img", job)
            s_mode, s_file, e_mode, e_file, status = ui_quick_route.sync_armed_bridge("txt2img", [self.root])
            self.assertEqual(s_mode["value"], extend.ANCHOR_LATENT)
            self.assertEqual(s_file, str(left.resolve()))
            self.assertEqual(e_mode["value"], extend.ANCHOR_LATENT)
            self.assertEqual(e_file, str(right.resolve()))
            self.assertIn("left.h3cont.safetensors", status["value"])
            self.assertIn("right.h3cont.safetensors", status["value"])
            _assert_no_host_leak(self, status["value"], *self._forbidden_strings())

    def test_upload_valid_corrupt_bad_ext_and_opaque_token_reuse(self):
        raw_valid = self.ckpt.read_bytes()
        res = self.client.post(
            "/h3/spot_repair/upload",
            content=raw_valid,
            headers={
                "Content-Type": "application/octet-stream",
                "X-H3-Filename": "uploaded%20scene.h3full.safetensors",
                "X-H3-Tab": "txt2img",
            },
        )
        self.assertEqual(res.status_code, 200, res.text)
        data = res.json()
        self.assertEqual(
            set(data.keys()),
            {
                "ok",
                "path",
                "basename",
                "width",
                "height",
                "frames",
                "fps",
                "valid_left_cuts",
                "valid_right_starts",
                "has_mp4",
                "has_audio",
                "armed_job",
            },
        )
        self.assertTrue(data["ok"])
        self.assertEqual(data["basename"], "uploaded scene.h3full.safetensors")
        self.assertEqual(data["width"], 64)
        self.assertEqual(data["height"], 64)
        self.assertEqual(data["frames"], 56)
        self.assertEqual(data["fps"], 24)
        self.assertTrue(data["has_audio"])
        self.assertNotIn(os.sep, data["path"])
        _assert_no_host_leak(self, res.text, *self._forbidden_strings())

        # Staged inside .h3_spot_repair_uploads and hidden from list_recent_latents
        staging = self.root / recent_latents.UPLOAD_STAGING_DIRNAME
        staged_files = list(staging.iterdir())
        self.assertEqual(len(staged_files), 1)
        self.assertTrue(staged_files[0].name.endswith(".h3full.safetensors"))
        self.assertFalse(
            any(recent_latents.UPLOAD_STAGING_DIRNAME in val for _lbl, val in recent_latents.list_recent_latents([self.root]))
        )

        # Opaque token from upload works cleanly on /frame and /apply
        token = data["path"]
        with patch.object(spot_repair, "extract_single_frame_png", return_value=_make_png_bytes(64, 64)):
            r_frame = self.client.get("/h3/spot_repair/frame", params={"path": token, "frame": 0})
        self.assertEqual(r_frame.status_code, 200)
        self.assertTrue(r_frame.content.startswith(b"\x89PNG"))

        r_apply = self.client.post(
            "/h3/spot_repair/apply",
            json={
                "tab": "txt2img",
                "path": token,
                "mode": "repair",
                "in_frame": 5,
                "out_frame": 20,
                "strength": 0.65,
                "steps": 4,
                "keyframes": {"5": _make_mask_b64(64, 64)},
            },
        )
        self.assertEqual(r_apply.status_code, 200, r_apply.text)
        _assert_no_host_leak(self, r_apply.text, *self._forbidden_strings())

        # Corrupt safetensors rejected with HTTP 400 basename-only error and cleaned up
        before_count = len(list(staging.iterdir()))
        r_corrupt = self.client.post(
            "/h3/spot_repair/upload",
            content=b"not-a-valid-safetensors-checkpoint",
            headers={
                "Content-Type": "application/octet-stream",
                "X-H3-Filename": "broken_clip.h3cont.safetensors",
            },
        )
        self.assertEqual(r_corrupt.status_code, 400)
        self.assertIn("broken_clip.h3cont.safetensors", r_corrupt.json()["error"])
        _assert_no_host_leak(self, r_corrupt.text, *self._forbidden_strings())
        self.assertEqual(len(list(staging.iterdir())), before_count)

        # Bad extensions, empty stem, missing header, empty body, invalid tab -> HTTP 400
        bad_cases = [
            (b"abc", {"X-H3-Filename": "weights.safetensors"}),
            (b"abc", {"X-H3-Filename": "video.mp4"}),
            (b"abc", {"X-H3-Filename": ".h3full.safetensors"}),
            (b"abc", {}),
            (b"", {"X-H3-Filename": "empty.h3full.safetensors"}),
            (raw_valid, {"X-H3-Filename": "ok.h3full.safetensors", "X-H3-Tab": "bogus"}),
        ]
        for content, hdrs in bad_cases:
            with self.subTest(headers=hdrs, size=len(content)):
                r_bad = self.client.post("/h3/spot_repair/upload", content=content, headers=hdrs)
                self.assertEqual(r_bad.status_code, 400)
                _assert_no_host_leak(self, r_bad.text, *self._forbidden_strings())
        self.assertEqual(len(list(staging.iterdir())), before_count)

        # Oversized Content-Length -> HTTP 413 without touching disk
        r_big = self.client.post(
            "/h3/spot_repair/upload",
            content=b"tiny",
            headers={
                "X-H3-Filename": "huge.h3full.safetensors",
                "Content-Length": str(spot_repair_routes._MAX_UPLOAD_BYTES + 1),
            },
        )
        self.assertEqual(r_big.status_code, 413)
        _assert_no_host_leak(self, r_big.text, *self._forbidden_strings())
        self.assertEqual(len(list(staging.iterdir())), before_count)

        # Traversal in X-H3-Filename never escapes staging dir
        r_trav = self.client.post(
            "/h3/spot_repair/upload",
            content=raw_valid,
            headers={"X-H3-Filename": "../escape_attempt.h3cont.safetensors"},
        )
        self.assertEqual(r_trav.status_code, 200, r_trav.text)
        self.assertEqual(r_trav.json()["basename"], "escape_attempt.h3cont.safetensors")
        self.assertFalse((self.base / "escape_attempt.h3cont.safetensors").exists())
        _assert_no_host_leak(self, r_trav.text, *self._forbidden_strings())

    def test_inspect_resolves_gradio4_display_label_basename_and_empty_placeholder(self):
        stitched_name = "00021-1378293211-stitched.h3full.safetensors"
        sub_a = self.root / "batch_a"
        sub_b = self.root / "batch_b"
        sub_a.mkdir()
        sub_b.mkdir()
        stitched_old = sub_a / stitched_name
        stitched_new = sub_b / stitched_name
        _write_full_ckpt(stitched_old, frames=39, width=64, height=64, with_audio=False)
        _write_full_ckpt(stitched_new, frames=56, width=64, height=64, with_audio=True)
        os.utime(stitched_old, (1000, 1000))
        os.utime(stitched_new, (5000, 5000))

        # Exact Gradio 4 dropdown display label (matches older clip specifically via exact metadata)
        label_old = f"{stitched_name} (full · 39f · 64x64)"
        r_old = self.client.post("/h3/spot_repair/inspect", json={"path": label_old, "tab": "txt2img"})
        self.assertEqual(r_old.status_code, 200, r_old.text)
        self.assertEqual(r_old.json()["basename"], stitched_name)
        self.assertEqual(r_old.json()["frames"], 39)
        _assert_no_host_leak(self, r_old.text, *self._forbidden_strings())

        # Exact Gradio 4 display label for newer clip
        label_new = f"{stitched_name} (full · 56f · 64x64)"
        r_new = self.client.post("/h3/spot_repair/inspect", json={"path": label_new, "tab": "txt2img"})
        self.assertEqual(r_new.status_code, 200, r_new.text)
        self.assertEqual(r_new.json()["frames"], 56)
        self.assertTrue(r_new.json()["has_audio"])
        _assert_no_host_leak(self, r_new.text, *self._forbidden_strings())

        # User-reported exact label format with different dims still falls back to matching bare basename (newest)
        r_live_fmt = self.client.post(
            "/h3/spot_repair/inspect",
            json={"path": f"{stitched_name} (full · 821f · 1024x576)", "tab": "txt2img"},
        )
        self.assertEqual(r_live_fmt.status_code, 200, r_live_fmt.text)
        self.assertEqual(r_live_fmt.json()["frames"], 56)
        _assert_no_host_leak(self, r_live_fmt.text, *self._forbidden_strings())

        # Bare safe basename resolves to newest matching clip inside allowed roots
        r_bare = self.client.post("/h3/spot_repair/inspect", json={"path": stitched_name, "tab": "txt2img"})
        self.assertEqual(r_bare.status_code, 200, r_bare.text)
        self.assertEqual(r_bare.json()["frames"], 56)
        _assert_no_host_leak(self, r_bare.text, *self._forbidden_strings())

        # Empty-picker placeholder labels behave as "" (falling back to latest saved)
        recent_latents.record_saved(self.ckpt, is_full=True)
        for placeholder in ("No recent latents yet — generate a clip or click ↻", "No recent H3 latents yet"):
            with self.subTest(placeholder=placeholder):
                r_ph = self.client.post("/h3/spot_repair/inspect", json={"path": placeholder, "tab": "txt2img"})
                self.assertEqual(r_ph.status_code, 200, r_ph.text)
                self.assertEqual(r_ph.json()["basename"], self.ckpt.name)

        # Traversal, outside basename, and disguised non-latent labels MUST still return HTTP 400
        for bad in (
            f"../{stitched_name}",
            f"..\\{stitched_name}",
            "evil.txt (full · 10f · 512x512)",
            "secret_clip.h3full.safetensors",
            "missing_clip.h3full.safetensors (full · 73f · 640x360)",
        ):
            with self.subTest(bad=bad):
                r_bad = self.client.post("/h3/spot_repair/inspect", json={"path": bad, "tab": "txt2img"})
                self.assertEqual(r_bad.status_code, 400)
                _assert_no_host_leak(self, r_bad.text, *self._forbidden_strings())

    def test_upload_inplace_match_preserves_mp4_and_add_recent_auto_selects(self):
        fake_gr = _fake_gradio_module()
        companion_mp4 = self.root / "hero_scene.mp4"
        companion_mp4.write_bytes(b"fake-mp4")
        newer = self.root / "newer_clip.h3full.safetensors"
        _write_full_ckpt(newer, frames=39, width=64, height=64, with_audio=False)
        os.utime(self.ckpt, (1000, 1000))
        os.utime(newer, (9000, 9000))

        staging = self.root / recent_latents.UPLOAD_STAGING_DIRNAME
        # 1) Exact match (basename + size + first-64KiB SHA-256) resolves in place with zero staged duplicate
        res_match = self.client.post(
            "/h3/spot_repair/upload",
            content=self.ckpt.read_bytes(),
            headers={
                "Content-Type": "application/octet-stream",
                "X-H3-Filename": self.ckpt.name,
                "X-H3-Tab": "txt2img",
                "X-H3-Add-Recent": "1",
            },
        )
        self.assertEqual(res_match.status_code, 200, res_match.text)
        mdata = res_match.json()
        self.assertTrue(mdata["ok"])
        self.assertTrue(mdata["has_mp4"])
        self.assertEqual(mdata["basename"], self.ckpt.name)
        self.assertEqual(list(staging.iterdir()), [])
        _assert_no_host_leak(self, res_match.text, *self._forbidden_strings())

        with _isolated_fake_gradio(fake_gr, ("ui_quick_route",)) as (ui_quick_route,):
            ref = ui_quick_route.refresh_choices([self.root], current_value=str(newer))
            self.assertEqual(ref["value"], str(self.ckpt))
            self.assertEqual(ref["choices"][0][1], str(self.ckpt))

            # 2) Outside-root upload (unique file) with X-H3-Add-Recent: 1 stages, appears #1, and auto-selects
            res_ext = self.client.post(
                "/h3/spot_repair/upload",
                content=self.outside_ckpt.read_bytes(),
                headers={
                    "Content-Type": "application/octet-stream",
                    "X-H3-Filename": "brand_new_drop.h3full.safetensors",
                    "X-H3-Tab": "img2img",
                    "X-H3-Add-Recent": "1",
                },
            )
            self.assertEqual(res_ext.status_code, 200, res_ext.text)
            _assert_no_host_leak(self, res_ext.text, *self._forbidden_strings())
            staged_files = list(staging.iterdir())
            self.assertEqual(len(staged_files), 1)
            staged_path = str(staged_files[0].resolve())

            listed = recent_latents.list_recent_latents([self.root])
            self.assertEqual(listed[0][1], staged_path)
            ref2 = ui_quick_route.refresh_choices([self.root], current_value=str(newer))
            self.assertEqual(ref2["value"], staged_path)
            self.assertEqual(ref2["choices"][0][1], staged_path)


if __name__ == "__main__":
    unittest.main()
