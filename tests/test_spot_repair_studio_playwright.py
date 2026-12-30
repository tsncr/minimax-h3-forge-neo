"""Headless Chromium Playwright test suite for H3 Spot-Repair & Stretch Studio.

Exercises javascript/h3_spot_repair_studio.js and .h3-sr-* rules in style.css
against a mocked Gradio H3 DOM and mocked /h3/spot_repair/* HTTP endpoints.
"""

from __future__ import annotations

import base64
import json
import re
import shutil
import struct
import subprocess
import unittest
import zlib
from pathlib import Path
from typing import Any

import pytest

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None

pytestmark = pytest.mark.slow

REPO_ROOT = Path(__file__).resolve().parent.parent
JS_FILE = REPO_ROOT / "javascript" / "h3_spot_repair_studio.js"
CSS_FILE = REPO_ROOT / "style.css"


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _solid_png(width: int, height: int, rgba: tuple[int, int, int, int]) -> bytes:
    """Create a valid PNG image using only stdlib struct+zlib."""
    r, g, b, a = rgba
    raw_row = b"\x00" + bytes([r, g, b, a]) * width
    raw = raw_row * height
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(raw, level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def _rect_mask_png(width: int, height: int, box: tuple[int, int, int, int]) -> bytes:
    """Create a grayscale-white-on-black RGBA PNG mask with a white rectangle."""
    x1, y1, x2, y2 = box
    rows = []
    for y in range(height):
        row = bytearray([0])
        in_y = y1 <= y < y2
        for x in range(width):
            if in_y and x1 <= x < x2:
                row.extend((255, 255, 255, 255))
            else:
                row.extend((0, 0, 0, 255))
        rows.append(bytes(row))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(b"".join(rows), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


MOCK_FRAME_PNG = _solid_png(320, 180, (42, 62, 92, 255))
MOCK_FILMSTRIP_PNG = _solid_png(640, 60, (56, 78, 108, 255))
MOCK_MASK_B64 = base64.b64encode(_rect_mask_png(160, 90, (40, 20, 110, 70))).decode("ascii")


def _build_mock_html() -> str:
    css = CSS_FILE.read_text(encoding="utf-8") if CSS_FILE.is_file() else ""
    return f"""<!DOCTYPE html>
<html lang="en" class="dark">
<head>
<meta charset="utf-8" />
<style>
  html, body {{ margin: 0; padding: 0; background: #0f172a; color: #e2e8f0; font-family: system-ui, sans-serif; }}
  .hide, .hidden {{ display: none !important; }}
  footer {{ display: none !important; }}
  #forge-host {{ padding: 12px; }}
</style>
<style>{css}</style>
<script>
  window.__uiLoadedCbs = [];
  window.__uiUpdateCbs = [];
  window.__forgeKeyLeaks = [];
  window.__bridgeSyncClicks = 0;
  window.__recentRefreshClicks = 0;
  window.onUiLoaded = function (cb) {{ window.__uiLoadedCbs.push(cb); }};
  window.onUiUpdate = function (cb) {{ window.__uiUpdateCbs.push(cb); }};
  window.__fireUiLoaded = function () {{ window.__uiLoadedCbs.forEach((cb) => cb()); }};
  window.__fireUiUpdate = function () {{ window.__uiUpdateCbs.forEach((cb) => cb()); }};
  document.addEventListener("keydown", function (e) {{
    const mod = e.ctrlKey || e.metaKey;
    const k = String(e.key || "").toLowerCase();
    if (e.key === "Escape" || e.key === "\\\\" || (mod && (k === "z" || k === "y"))) {{
      window.__forgeKeyLeaks.push({{ key: e.key, ctrl: Boolean(mod), shift: Boolean(e.shiftKey) }});
    }}
  }});
</script>
</head>
<body>
  <div id="forge-host">
    <section id="tab_txt2img">
      <textarea id="txt2img_prompt">original prompt</textarea>
      <div id="txt2img_h3_prompt_bar" class="h3-prompt-bar">
        <div id="txt2img_h3_quick_route_row" class="h3-bar-row h3-quick-route">
          <div id="txt2img_h3_recent_latent" class="h3-quick-route-picker">
            <div class="wrap">
              <select>
                <option value="demo_73f.h3full.safetensors" selected>demo_73f.h3full.safetensors</option>
              </select>
            </div>
          </div>
          <button type="button" id="txt2img_h3_recent_refresh" class="h3-quick-route-btn" onclick="window.__recentRefreshClicks += 1">↻</button>
          <button type="button" id="txt2img_h3_route_spot_repair" class="h3-quick-route-btn">→ Spot-Repair</button>
          <button type="button" id="txt2img_h3_sr_sync_bridge" hidden onclick="window.__bridgeSyncClicks += 1">sync</button>
        </div>
        <div id="txt2img_h3_spot_repair_badge" hidden></div>
      </div>
    </section>
    <section id="tab_img2img">
      <div id="img2img_h3_prompt_bar" class="h3-prompt-bar">
        <div id="img2img_h3_quick_route_row" class="h3-bar-row h3-quick-route">
          <div id="img2img_h3_recent_latent" class="h3-quick-route-picker">
            <div class="wrap"><select></select></div>
          </div>
          <button type="button" id="img2img_h3_recent_refresh" class="h3-quick-route-btn">↻</button>
          <button type="button" id="img2img_h3_route_spot_repair" class="h3-quick-route-btn">→ Spot-Repair</button>
          <button type="button" id="img2img_h3_sr_sync_bridge" hidden>sync</button>
        </div>
        <div id="img2img_h3_spot_repair_badge" hidden></div>
      </div>
    </section>
  </div>
</body>
</html>
"""


class SpotRepairStaticTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node is required for JS syntax checks")
    def test_node_check_passes(self):
        proc = subprocess.run(
            ["node", "--check", str(JS_FILE)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_strict_csp_hygiene_zero_unsafe_sinks_or_external_urls(self):
        src = JS_FILE.read_text(encoding="utf-8")
        forbidden_patterns = [
            (r"\binnerHTML\b", "innerHTML"),
            (r"\bouterHTML\b", "outerHTML"),
            (r"\binsertAdjacentHTML\b", "insertAdjacentHTML"),
            (r"\bdocument\.write\b", "document.write"),
            (r"\beval\s*\(", "eval("),
            (r"\bnew\s+Function\b", "new Function"),
            (r"https?://", "external URL"),
        ]
        for pattern, label in forbidden_patterns:
            with self.subTest(forbidden=label):
                self.assertIsNone(re.search(pattern, src), f"Found forbidden {label} in {JS_FILE.name}")


@unittest.skipIf(sync_playwright is None, "playwright is required for Chromium UI tests")
class SpotRepairPlaywrightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._pw = sync_playwright().start()
        try:
            cls._browser = cls._pw.chromium.launch(headless=True)
        except Exception as exc:  # pragma: no cover - env without Chromium
            cls._pw.stop()
            raise unittest.SkipTest(f"Chromium unavailable: {exc}") from exc

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "_browser", None) is not None:
            cls._browser.close()
        if getattr(cls, "_pw", None) is not None:
            cls._pw.stop()

    def _open_mock_studio(
        self,
        *,
        sam3_available: bool = True,
        fun_models: list[str] | None = None,
        initial_status: dict[str, Any] | None = None,
        apply_fallback_note: str | None = None,
        armed_job: dict[str, Any] | None = None,
        inspect_status: int = 200,
        inspect_error: str = "No recent latent found.",
        upload_handler_response: dict[str, Any] | None = None,
    ):
        page = self._browser.new_page(viewport={"width": 1440, "height": 900})
        self.addCleanup(page.close)

        console_errors: list[str] = []
        page_errors: list[str] = []
        recorded_requests: list[dict[str, Any]] = []
        server_status: dict[str, Any] = dict(
            initial_status or {"armed": False, "summary": "", "mode": None, "basename": None}
        )
        models = ["fun_control_v1.safetensors"] if fun_models is None else fun_models

        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        def _handle_route(route):
            req = route.request
            url = req.url
            if "/h3/spot_repair/capabilities" in url:
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps(
                        {
                            "sam3_available": sam3_available,
                            "sam3_text_available": sam3_available,
                            "fun_controlnet_models": models,
                            "default_fps": 24,
                        }
                    ),
                )
                return
            if "/h3/spot_repair/upload" in url:
                headers = {k.lower(): v for k, v in (req.headers or {}).items()}
                raw_bytes = req.post_data_buffer or b""
                recorded_requests.append(
                    {
                        "endpoint": "upload",
                        "headers": headers,
                        "size": len(raw_bytes),
                    }
                )
                fname = headers.get("x-h3-filename", "uploaded.h3full.safetensors")
                from urllib.parse import unquote

                decoded_name = unquote(fname)
                payload = upload_handler_response or {
                    "ok": True,
                    "path": "tok_uploaded_56f",
                    "basename": decoded_name,
                    "width": 512,
                    "height": 320,
                    "frames": 56,
                    "fps": 24,
                    "valid_left_cuts": [22, 39],
                    "valid_right_starts": [17, 34],
                    "has_mp4": False,
                    "has_audio": True,
                    "armed_job": None,
                }
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps(payload),
                )
                return
            if "/h3/spot_repair/inspect" in url:
                body = req.post_data_json or {}
                recorded_requests.append({"endpoint": "inspect", "body": body})
                if inspect_status != 200:
                    route.fulfill(
                        status=inspect_status,
                        content_type="application/json",
                        body=json.dumps({"ok": False, "error": inspect_error}),
                    )
                    return
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps(
                        {
                            "ok": True,
                            "path": "tok_demo_73f",
                            "basename": "demo_73f.h3full.safetensors",
                            "width": 640,
                            "height": 360,
                            "frames": 73,
                            "fps": 24,
                            "valid_left_cuts": [22, 39, 56],
                            "valid_right_starts": [34, 51, 68],
                            "has_mp4": True,
                            "has_audio": True,
                            "armed_job": armed_job,
                        }
                    ),
                )
                return
            if "/h3/spot_repair/frame" in url:
                route.fulfill(status=200, content_type="image/png", body=MOCK_FRAME_PNG)
                return
            if "/h3/spot_repair/filmstrip" in url:
                route.fulfill(status=200, content_type="image/png", body=MOCK_FILMSTRIP_PNG)
                return
            if "/h3/spot_repair/sam_segment" in url:
                body = req.post_data_json or {}
                recorded_requests.append({"endpoint": "sam_segment", "body": body})
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps({"ok": True, "mask_b64": MOCK_MASK_B64, "coverage_pct": 18.4}),
                )
                return
            if "/h3/spot_repair/sam_track" in url:
                body = req.post_data_json or {}
                recorded_requests.append({"endpoint": "sam_track", "body": body})
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps(
                        {
                            "ok": True,
                            "keyframes": {
                                "22": MOCK_MASK_B64,
                                "36": MOCK_MASK_B64,
                                "51": MOCK_MASK_B64,
                            },
                            "tracked_frames": [22, 36, 51],
                            "coverage_pct": 17.9,
                        }
                    ),
                )
                return
            if "/h3/spot_repair/apply" in url:
                body = req.post_data_json or {}
                recorded_requests.append({"endpoint": "apply", "body": body})
                mode = body.get("mode", "repair")
                summary = (
                    f"demo_73f.h3full.safetensors · f{body.get('in_frame')}–f{body.get('out_frame')}"
                    + (f" → {body.get('target_frames')}f" if body.get("target_frames") else "")
                )
                server_status.update(
                    {
                        "armed": True,
                        "mode": mode,
                        "summary": summary,
                        "basename": "demo_73f.h3full.safetensors",
                    }
                )
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps(
                        {
                            "ok": True,
                            "mode": mode,
                            "armed": True,
                            "summary": summary,
                            "basename": "demo_73f.h3full.safetensors",
                            "area_pct": 15.2,
                            "target_frames": body.get("target_frames"),
                            "left_ckpt": "left.safetensors" if mode == "bridge_bg_lock" else None,
                            "right_ckpt": "right.safetensors" if mode == "bridge_bg_lock" else None,
                            "mask_mp4_name": "mask.mp4",
                            "source_mp4_name": "source.mp4",
                            "control_model": models[0] if (mode == "controlnet" and models) else None,
                            "fallback_note": apply_fallback_note,
                        }
                    ),
                )
                return
            if "/h3/spot_repair/clear" in url:
                body = req.post_data_json or {}
                recorded_requests.append({"endpoint": "clear", "body": body})
                server_status.update({"armed": False, "summary": "", "mode": None, "basename": None})
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps({"ok": True, "cleared": True}),
                )
                return
            if "/h3/spot_repair/status" in url:
                route.fulfill(status=200, content_type="application/json", body=json.dumps(server_status))
                return
            route.abort()

        page.route("**/h3/spot_repair/**", _handle_route)
        # Use a same-origin synthetic HTML base URL so relative /h3/spot_repair/* requests hit page.route cleanly.
        page.route("http://forge.local/", lambda r: r.fulfill(status=200, content_type="text/html", body=_build_mock_html()))
        page.goto("http://forge.local/", wait_until="load")
        page.add_script_tag(content=JS_FILE.read_text(encoding="utf-8"))
        page.evaluate("window.__fireUiLoaded(); window.__fireUiUpdate();")
        page.wait_for_timeout(80)
        return page, console_errors, page_errors, recorded_requests

    def test_responsive_zero_overflow_across_three_viewports(self):
        page, console_errors, page_errors, _ = self._open_mock_studio()
        page.click("#txt2img_h3_route_spot_repair")
        page.wait_for_selector("#h3-spot-repair-modal.is-open")
        page.wait_for_function("() => document.getElementById('h3-sr-clip-chip').textContent.includes('demo_73f')")

        for width, height in ((1920, 1080), (1440, 900), (1280, 800)):
            with self.subTest(viewport=f"{width}x{height}"):
                page.set_viewport_size({"width": width, "height": height})
                page.wait_for_timeout(80)
                metrics = page.evaluate("""() => {
                    const selectors = [
                        '#h3-spot-repair-modal',
                        '.h3-sr-shell',
                        '.h3-sr-topbar',
                        '.h3-sr-body',
                        '.h3-sr-timeline',
                    ];
                    const overflows = {};
                    for (const sel of selectors) {
                        const n = document.querySelector(sel);
                        overflows[sel] = { sw: n.scrollWidth, cw: n.clientWidth };
                    }
                    const shell = document.querySelector('.h3-sr-shell').getBoundingClientRect();
                    const topBtns = [...document.querySelectorAll('.h3-sr-topbar button')];
                    const clippedRight = topBtns.filter((b) => b.getBoundingClientRect().right > shell.right + 1).length;
                    const tl = document.querySelector('.h3-sr-timeline');
                    return {
                        docOverflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
                        overflows,
                        clippedRight,
                        stageW: document.getElementById('h3-sr-canvas-stage').getBoundingClientRect().width,
                        timelineTag: tl ? tl.tagName : '',
                        timelineH: tl ? tl.getBoundingClientRect().height : 0,
                    };
                }""")
                self.assertLessEqual(metrics["docOverflow"], 1)
                self.assertEqual(metrics["clippedRight"], 0)
                self.assertGreater(metrics["stageW"], 320)
                self.assertNotEqual(metrics["timelineTag"], "FOOTER")
                self.assertGreater(metrics["timelineH"], 40)
                for sel, m in metrics["overflows"].items():
                    self.assertLessEqual(m["sw"], m["cw"] + 1, f"Horizontal overflow on {sel} at {width}x{height}: {m}")

        self.assertEqual(console_errors, [])
        self.assertEqual(page_errors, [])

    def test_paint_box_undo_redo_peek_and_keyboard_isolation(self):
        page, console_errors, page_errors, _ = self._open_mock_studio()
        page.click("#txt2img_h3_route_spot_repair")
        page.wait_for_selector("#h3-spot-repair-modal.is-open")
        page.wait_for_function("() => document.getElementById('h3-sr-clip-chip').textContent.includes('demo_73f')")

        def mask_alpha_sum() -> int:
            return page.evaluate("""() => {
                const c = document.getElementById('h3-sr-mask-canvas');
                const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                let s = 0;
                for (let i = 3; i < d.length; i += 4) s += d[i];
                return s;
            }""")

        self.assertEqual(mask_alpha_sum(), 0)
        box = page.locator("#h3-sr-preview-canvas").bounding_box()
        assert box is not None

        # Brush stroke
        page.mouse.move(box["x"] + box["width"] * 0.25, box["y"] + box["height"] * 0.35)
        page.mouse.down()
        page.mouse.move(box["x"] + box["width"] * 0.45, box["y"] + box["height"] * 0.45, steps=5)
        page.mouse.up()
        after_brush = mask_alpha_sum()
        self.assertGreater(after_brush, 1000)
        self.assertIn("Keyframe", page.text_content("#h3-sr-hud-source") or "")

        # Box drag increases masked area
        page.click("button[data-tool='box']")
        page.mouse.move(box["x"] + box["width"] * 0.55, box["y"] + box["height"] * 0.2)
        page.mouse.down()
        page.mouse.move(box["x"] + box["width"] * 0.85, box["y"] + box["height"] * 0.75, steps=4)
        page.mouse.up()
        after_box = mask_alpha_sum()
        self.assertGreater(after_box, after_brush)

        # Ctrl+Z undo reverts box, Ctrl+Shift+Z restores it, Ctrl+Y works after another undo
        page.keyboard.press("Control+z")
        self.assertEqual(mask_alpha_sum(), after_brush)
        page.keyboard.press("Control+Shift+z")
        self.assertEqual(mask_alpha_sum(), after_box)
        page.keyboard.press("Control+z")
        self.assertEqual(mask_alpha_sum(), after_brush)
        page.keyboard.press("Control+y")
        self.assertEqual(mask_alpha_sum(), after_box)

        # Hold backslash hides overlay and restores on release
        page.keyboard.down("\\")
        self.assertEqual(page.evaluate("() => document.getElementById('h3-sr-mask-canvas').style.opacity"), "0")
        page.keyboard.up("\\")
        self.assertEqual(page.evaluate("() => document.getElementById('h3-sr-mask-canvas').style.opacity"), "1")

        # Typing inside SAM3 prompt input must NOT hijack Space, \, comma, or period
        frame_before = page.evaluate("() => globalThis.__h3SpotRepairStudio.getStateSnapshot().currentFrame")
        page.fill("#h3-sr-sam-text-input", "a, b. c \\ d")
        page.keyboard.press("Space")
        page.wait_for_timeout(80)
        snap = page.evaluate("() => globalThis.__h3SpotRepairStudio.getStateSnapshot()")
        self.assertEqual(snap["currentFrame"], frame_before)
        self.assertFalse(snap["peekClean"])

        # Step frames outside text input via comma/period
        page.locator("#h3-sr-hud-frame").click()
        page.keyboard.press(".")
        self.assertEqual(
            page.evaluate("() => globalThis.__h3SpotRepairStudio.getStateSnapshot().currentFrame"),
            frame_before + 1,
        )
        page.keyboard.press(",")
        self.assertEqual(
            page.evaluate("() => globalThis.__h3SpotRepairStudio.getStateSnapshot().currentFrame"),
            frame_before,
        )

        # Verify zero leaks to mock Forge document key listener
        self.assertEqual(page.evaluate("() => window.__forgeKeyLeaks"), [])
        self.assertEqual(console_errors, [])
        self.assertEqual(page_errors, [])

    def test_sam3_text_click_track_flows_and_disabled_fallback(self):
        # 1) SAM3 available
        page, console_errors, page_errors, reqs = self._open_mock_studio(sam3_available=True)
        page.click("#txt2img_h3_route_spot_repair")
        page.wait_for_function("() => document.getElementById('h3-sr-clip-chip').textContent.includes('demo_73f')")

        page.click("button[data-tool='sam_text']")
        page.fill("#h3-sr-sam-text-input", "left hand")
        page.click("#h3-sr-sam-segment-btn")
        page.wait_for_function("() => (document.getElementById('h3-sr-sam-status').textContent || '').includes('18.4%')")
        seg_req = next(r for r in reqs if r["endpoint"] == "sam_segment")
        self.assertEqual(seg_req["body"]["text"], "left hand")

        # SAM3 Click (+ Include then - Exclude)
        page.click("button[data-tool='sam_click']")
        box = page.locator("#h3-sr-preview-canvas").bounding_box()
        assert box is not None
        page.mouse.click(box["x"] + box["width"] * 0.4, box["y"] + box["height"] * 0.4)
        page.wait_for_function(
            "() => true",
        )
        page.wait_for_timeout(80)
        page.click("button.h3-sr-seg-btn.is-exclude")
        page.mouse.click(box["x"] + box["width"] * 0.6, box["y"] + box["height"] * 0.6)
        page.wait_for_timeout(100)
        click_reqs = [r for r in reqs if r["endpoint"] == "sam_segment"]
        self.assertGreaterEqual(len(click_reqs), 3)
        labels = [p["label"] for p in click_reqs[-1]["body"]["points"]]
        self.assertEqual(labels, [1, 0])

        # SAM3 Track In -> Out
        page.click("button[data-track='sam3']")
        page.click("#h3-sr-sam-track-btn")
        page.wait_for_function("() => document.querySelectorAll('.h3-sr-kf-diamond').length >= 3")
        track_req = next(r for r in reqs if r["endpoint"] == "sam_track")
        self.assertIn("in_frame", track_req["body"])
        self.assertIn("out_frame", track_req["body"])
        self.assertEqual(console_errors, [])
        self.assertEqual(page_errors, [])

        # 2) SAM3 unavailable -> graceful disabled UI with hint
        page2, ce2, pe2, _ = self._open_mock_studio(sam3_available=False)
        page2.click("#txt2img_h3_route_spot_repair")
        page2.wait_for_function("() => document.getElementById('h3-sr-clip-chip').textContent.includes('demo_73f')")
        self.assertTrue(page2.locator("button[data-tool='sam_text']").is_disabled())
        self.assertTrue(page2.locator("button[data-tool='sam_click']").is_disabled())
        self.assertTrue(page2.locator("#h3-sr-sam-text-input").is_disabled())
        self.assertTrue(page2.locator("#h3-sr-sam-segment-btn").is_disabled())
        self.assertTrue(page2.locator("button[data-track='sam3']").is_disabled())
        self.assertIn("SAM3 not installed", page2.text_content("#h3-sr-sam-disabled-note") or "")
        self.assertEqual(ce2, [])
        self.assertEqual(pe2, [])

    def test_presets_controlnet_ready_and_fallback_plus_bridge_stretch_sync(self):
        # ControlNet ready
        page, ce, pe, _ = self._open_mock_studio(fun_models=["fun_control_v1.safetensors"])
        page.click("#txt2img_h3_route_spot_repair")
        page.wait_for_function("() => document.getElementById('h3-sr-clip-chip').textContent.includes('demo_73f')")
        page.click("button[data-preset='controlnet']")
        self.assertEqual(page.get_attribute("#h3-sr-controlnet-badge", "data-state"), "ready")
        self.assertIn("fun_control_v1.safetensors", page.text_content("#h3-sr-controlnet-badge") or "")
        self.assertEqual(ce, [])
        self.assertEqual(pe, [])

        # ControlNet absent fallback notice + Stretch/Insert bridge apply + hidden sync click
        page2, ce2, pe2, reqs = self._open_mock_studio(fun_models=[])
        page2.click("#txt2img_h3_route_spot_repair")
        page2.wait_for_function("() => document.getElementById('h3-sr-clip-chip').textContent.includes('demo_73f')")
        page2.click("button[data-preset='controlnet']")
        self.assertEqual(page2.get_attribute("#h3-sr-controlnet-badge", "data-state"), "fallback")
        self.assertIn("falls back to high-strength 3D latent", page2.text_content("#h3-sr-controlnet-badge") or "")

        page2.click("button[data-preset='bridge_bg_lock']")
        page2.select_option("#h3-sr-left-cut", "39")
        page2.select_option("#h3-sr-right-start", "51")
        page2.select_option("#h3-sr-target-frames", "90")
        delta = page2.text_content("#h3-sr-bridge-delta") or ""
        self.assertIn("Gap 12f (0.50s)", delta)
        self.assertIn("Stretch to 90f (+34f / +1.42s, 46f middle)", delta)
        self.assertTrue(page2.locator("#h3-sr-lock-bg").is_checked())

        page2.click("#h3-sr-apply-btn")
        page2.wait_for_selector("#h3-spot-repair-modal", state="hidden")
        apply_req = next(r for r in reqs if r["endpoint"] == "apply")
        self.assertEqual(apply_req["body"]["mode"], "bridge_bg_lock")
        self.assertEqual(apply_req["body"]["in_frame"], 39)
        self.assertEqual(apply_req["body"]["out_frame"], 51)
        self.assertEqual(apply_req["body"]["target_frames"], 90)
        self.assertTrue(apply_req["body"]["lock_background"])
        self.assertEqual(page2.evaluate("() => window.__bridgeSyncClicks"), 1)
        self.assertEqual(ce2, [])
        self.assertEqual(pe2, [])

    def test_timeline_apply_armed_badge_edit_clear_escape_focus_and_hydration(self):
        page, ce, pe, reqs = self._open_mock_studio(
            apply_fallback_note="Using high-strength 3D latent fallback."
        )
        trigger = page.locator("#txt2img_h3_route_spot_repair")
        trigger.click()
        page.wait_for_function("() => document.getElementById('h3-sr-clip-chip').textContent.includes('demo_73f')")

        # Update In / Out numerically and confirm outside span HUD badge
        page.fill("#h3-sr-in-frame", "22")
        page.locator("#h3-sr-in-frame").dispatch_event("change")
        page.fill("#h3-sr-out-frame", "56")
        page.locator("#h3-sr-out-frame").dispatch_event("change")
        self.assertIn("f22 – f56 (35f", page.text_content(".h3-sr-span-summary") or "")

        # Apply -> closes modal, restores focus to trigger, renders armed badge + fallback_note
        page.click("#h3-sr-apply-btn")
        page.wait_for_selector("#h3-spot-repair-modal", state="hidden")
        self.assertEqual(page.evaluate("() => document.activeElement?.id"), "txt2img_h3_route_spot_repair")
        badge = page.locator("#txt2img_h3_spot_repair_badge")
        self.assertTrue(badge.is_visible())
        badge_text = badge.text_content() or ""
        self.assertIn("demo_73f.h3full.safetensors", badge_text)
        self.assertIn("fallback", badge_text.lower())

        # Click Edit -> opens modal; Escape closes and restores focus to Edit button without leaking Escape
        badge.locator("button", has_text="Edit").click()
        page.wait_for_selector("#h3-spot-repair-modal.is-open")
        page.keyboard.press("Escape")
        page.wait_for_selector("#h3-spot-repair-modal", state="hidden")
        self.assertEqual(page.evaluate("() => document.activeElement?.textContent"), "Edit")
        self.assertEqual(page.evaluate("() => window.__forgeKeyLeaks"), [])

        # Click Clear -> sends POST /clear and hides badge
        badge.locator("button", has_text="Clear").click()
        page.wait_for_function("() => document.getElementById('txt2img_h3_spot_repair_badge').hidden === true")
        self.assertTrue(any(r["endpoint"] == "clear" for r in reqs))
        self.assertEqual(ce, [])
        self.assertEqual(pe, [])

        # Status hydration on fresh page load
        page2, ce2, pe2, _ = self._open_mock_studio(
            initial_status={
                "armed": True,
                "mode": "repair",
                "summary": "hydrated_clip.safetensors · f10–f40",
                "basename": "hydrated_clip.safetensors",
            }
        )
        page2.wait_for_function(
            "() => (document.getElementById('txt2img_h3_spot_repair_badge').textContent || '').includes('hydrated_clip')"
        )
        self.assertEqual(ce2, [])
        self.assertEqual(pe2, [])

    def test_ux_polish_regressions_hidden_track_dedupe_chip_and_1280_stretch(self):
        # 1) Armed badge strips redundant leading mode prefix
        page, ce, pe, _ = self._open_mock_studio(
            sam3_available=True,
            fun_models=["minimax_h3_fun_controlnet_union_v2.safetensors"],
            initial_status={
                "armed": True,
                "mode": "repair",
                "summary": "Spot-Repair rooftop_wave_73f.h3full.safetensors [f22–f56]",
                "basename": "rooftop_wave_73f.h3full.safetensors",
            },
        )
        page.wait_for_function(
            "() => (document.getElementById('txt2img_h3_spot_repair_badge').textContent || '').includes('rooftop_wave')"
        )
        badge_summary = page.text_content(".h3-sr-armed-summary") or ""
        self.assertFalse(badge_summary.lower().startswith("spot-repair"))
        self.assertTrue(badge_summary.startswith("rooftop_wave_73f"))

        # 2) Track In -> Out is strictly hidden in Static and Keyframes modes, visible in SAM3 mode
        page.click("#txt2img_h3_route_spot_repair")
        page.wait_for_function("() => document.getElementById('h3-sr-clip-chip').textContent.includes('demo_73f')")
        self.assertFalse(page.locator("#h3-sr-sam-track-btn").is_visible())
        page.click("button[data-track='keyframes']")
        self.assertFalse(page.locator("#h3-sr-sam-track-btn").is_visible())
        page.click("button[data-track='sam3']")
        self.assertTrue(page.locator("#h3-sr-sam-track-btn").is_visible())

        # 3) Placeholder fits cleanly at 1280x800
        self.assertEqual(page.get_attribute("#h3-sr-sam-text-input", "placeholder"), "e.g. left hand")

        # 4) ControlNet model name stays nowrap monospace with tooltip
        page.click("button[data-preset='controlnet']")
        cn_info = page.evaluate("""() => {
            const n = document.querySelector('#h3-sr-controlnet-badge .h3-sr-model-name');
            return n ? { text: n.textContent, title: n.title, ws: getComputedStyle(n).whiteSpace } : null;
        }""")
        self.assertIsNotNone(cn_info)
        self.assertEqual(cn_info["ws"], "nowrap")
        self.assertEqual(cn_info["text"], cn_info["title"])

        # 5) Clip dims/frames stay visible & tracking mode labels never truncate at 1920/1440/1280
        for width, height in ((1920, 1080), (1440, 900), (1280, 800)):
            with self.subTest(viewport=f"{width}x{height}"):
                page.set_viewport_size({"width": width, "height": height})
                page.wait_for_timeout(60)
                check = page.evaluate("""() => {
                    const meta = document.querySelector('#h3-sr-clip-chip .h3-sr-clip-meta');
                    const chip = document.getElementById('h3-sr-clip-chip').getBoundingClientRect();
                    const mr = meta.getBoundingClientRect();
                    const segs = [...document.querySelectorAll('button[data-track]')];
                    return {
                        metaText: meta.textContent,
                        metaVisible: mr.width > 20 && mr.right <= chip.right + 1,
                        segClips: segs.filter((b) => b.scrollWidth > b.clientWidth + 1).map((b) => b.textContent),
                        topBtns: [...document.querySelectorAll('.h3-sr-topbar button')].filter(
                            (b) => b.getBoundingClientRect().right > document.querySelector('.h3-sr-shell').getBoundingClientRect().right + 1
                        ).length,
                    };
                }""")
                self.assertIn("640×360", check["metaText"])
                self.assertTrue(check["metaVisible"], check)
                self.assertEqual(check["segClips"], [], f"Clipped tracking labels at {width}x{height}")
                self.assertEqual(check["topBtns"], 0)

        # 6) 1280x800 Stretch mode right rail has zero vertical overflow
        page.click("button[data-preset='bridge_bg_lock']")
        page.set_viewport_size({"width": 1280, "height": 800})
        page.wait_for_timeout(80)
        rr = page.evaluate("""() => {
            const el = document.querySelector('.h3-sr-rail-right');
            return { sh: el.scrollHeight, ch: el.clientHeight };
        }""")
        self.assertLessEqual(rr["sh"], rr["ch"] + 1, f"Right rail vertical overflow in Stretch mode at 1280x800: {rr}")
        self.assertEqual(ce, [])
        self.assertEqual(pe, [])

    def test_load_file_drag_drop_empty_state_fallback_and_display_label(self):
        # 1) Empty-state open when recent latent is empty and /inspect returns 400
        page, ce, pe, reqs = self._open_mock_studio(
            inspect_status=400,
            inspect_error="No recent latent found. Generate a clip first.",
        )
        # Clear mock recent select so initialSource is ""
        page.evaluate("() => { document.querySelector('#txt2img_h3_recent_latent select').innerHTML = ''; }")
        page.click("#txt2img_h3_route_spot_repair")
        page.wait_for_selector("#h3-spot-repair-modal.is-open")
        page.wait_for_selector("#h3-sr-empty-state:not([hidden])")
        self.assertIn(
            "Drop a .h3full / .h3cont file here or click Load file",
            page.text_content("#h3-sr-empty-state") or "",
        )
        self.assertTrue(page.locator("#h3-sr-apply-btn").is_disabled())
        self.assertTrue(page.locator("#h3-sr-load-file").is_visible())

        # Check top bar zero overflow/clipping at 1920/1440/1280 in empty state
        for width, height in ((1920, 1080), (1440, 900), (1280, 800)):
            with self.subTest(empty_viewport=f"{width}x{height}"):
                page.set_viewport_size({"width": width, "height": height})
                page.wait_for_timeout(50)
                metrics = page.evaluate("""() => {
                    const top = document.querySelector('.h3-sr-topbar');
                    const shell = document.querySelector('.h3-sr-shell').getBoundingClientRect();
                    const loadBtn = document.getElementById('h3-sr-load-file').getBoundingClientRect();
                    const btns = [...document.querySelectorAll('.h3-sr-topbar button')];
                    return {
                        sw: top.scrollWidth,
                        cw: top.clientWidth,
                        loadVisible: loadBtn.width > 30 && loadBtn.right <= shell.right + 1,
                        clippedBtns: btns.filter((b) => b.getBoundingClientRect().right > shell.right + 1).length,
                    };
                }""")
                self.assertLessEqual(metrics["sw"], metrics["cw"] + 1, metrics)
                self.assertTrue(metrics["loadVisible"], metrics)
                self.assertEqual(metrics["clippedBtns"], 0, metrics)

        # 2) Load file... button uploads raw application/octet-stream with X-H3-Filename + X-H3-Tab
        page.set_input_files(
            "#h3-sr-file-input",
            {
                "name": "my uploaded clip.h3full.safetensors",
                "mimeType": "application/octet-stream",
                "buffer": b"fake-valid-bytes",
            },
        )
        page.wait_for_function(
            "() => document.getElementById('h3-sr-clip-chip').textContent.includes('my uploaded clip.h3full.safetensors')"
        )
        upload_req = next(r for r in reqs if r["endpoint"] == "upload")
        self.assertEqual(upload_req["headers"].get("content-type"), "application/octet-stream")
        self.assertEqual(upload_req["headers"].get("x-h3-filename"), "my%20uploaded%20clip.h3full.safetensors")
        self.assertEqual(upload_req["headers"].get("x-h3-tab"), "txt2img")
        self.assertEqual(upload_req["size"], len(b"fake-valid-bytes"))
        self.assertFalse(page.locator("#h3-sr-apply-btn").is_disabled())
        self.assertFalse(page.locator("#h3-sr-empty-state").is_visible())

        # Paint a mask on the loaded clip to verify swapping via drag-drop resets old masks cleanly
        box = page.locator("#h3-sr-preview-canvas").bounding_box()
        assert box is not None
        page.mouse.move(box["x"] + box["width"] * 0.3, box["y"] + box["height"] * 0.3)
        page.mouse.down()
        page.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5, steps=4)
        page.mouse.up()
        self.assertGreater(
            page.evaluate("() => globalThis.__h3SpotRepairStudio.getStateSnapshot().keyframeCount"),
            0,
        )

        # 3) Drag invalid extension onto modal -> inline error, keeps current clip & mask intact
        page.evaluate("""() => {
            const modal = document.getElementById('h3-spot-repair-modal');
            const dt = new DataTransfer();
            dt.items.add(new File(['nope'], 'bad_video.mp4', { type: 'video/mp4' }));
            modal.dispatchEvent(new DragEvent('dragenter', { bubbles: true, cancelable: true, dataTransfer: dt }));
            modal.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: dt }));
        }""")
        page.wait_for_function(
            "() => (document.getElementById('h3-sr-status-text').textContent || '').includes('Unsupported file')"
        )
        self.assertIn("my uploaded clip", page.text_content("#h3-sr-clip-chip") or "")
        self.assertEqual(
            page.evaluate("() => globalThis.__h3SpotRepairStudio.getStateSnapshot().keyframeCount"),
            1,
        )
        self.assertFalse(
            page.evaluate("() => document.getElementById('h3-spot-repair-modal').classList.contains('is-drag-over')")
        )

        # 4) Drag valid .h3cont.safetensors onto modal -> highlights then swaps clip and resets mask
        page.evaluate("""() => {
            const modal = document.getElementById('h3-spot-repair-modal');
            const dt = new DataTransfer();
            dt.items.add(new File(['ok-data'], 'dropped_clip.h3cont.safetensors', { type: 'application/octet-stream' }));
            modal.dispatchEvent(new DragEvent('dragenter', { bubbles: true, cancelable: true, dataTransfer: dt }));
            window.__hadDragClass = modal.classList.contains('is-drag-over');
            modal.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: dt }));
        }""")
        self.assertTrue(page.evaluate("() => window.__hadDragClass"))
        page.wait_for_function(
            "() => document.getElementById('h3-sr-clip-chip').textContent.includes('dropped_clip.h3cont.safetensors')"
        )
        self.assertEqual(
            page.evaluate("() => globalThis.__h3SpotRepairStudio.getStateSnapshot().keyframeCount"),
            0,
        )
        unexpected_ce = [msg for msg in ce if "400 (Bad Request)" not in msg]
        self.assertEqual(unexpected_ce, [])
        self.assertEqual(pe, [])

        # 5) Gradio 4 display-label dropdown <input> + fallback trim_source + empty placeholder ignored
        page2, ce2, pe2, reqs2 = self._open_mock_studio(inspect_status=200)
        page2.evaluate("""() => {
            const wrap = document.querySelector('#txt2img_h3_recent_latent .wrap');
            wrap.innerHTML = '<input type="text" value="00021-1378293211-stitched.h3full.safetensors (full · 821f · 1024x576)" />';
        }""")
        page2.click("#txt2img_h3_route_spot_repair")
        page2.wait_for_function("() => document.getElementById('h3-sr-clip-chip').textContent.includes('demo_73f')")
        ins_label = next(r for r in reqs2 if r["endpoint"] == "inspect")
        self.assertEqual(
            ins_label["body"]["path"],
            "00021-1378293211-stitched.h3full.safetensors (full · 821f · 1024x576)",
        )
        page2.keyboard.press("Escape")
        page2.wait_for_selector("#h3-spot-repair-modal", state="hidden")

        # Empty placeholder ignored -> falls back to #txt2img_h3_trim_source loaded filename
        page2.evaluate("""() => {
            const input = document.querySelector('#txt2img_h3_recent_latent input');
            input.value = 'No recent H3 latents yet — click refresh';
            const src = document.createElement('div');
            src.id = 'txt2img_h3_trim_source';
            src.innerHTML = '<div class="file-preview"><a download="from_trim.h3full.safetensors">from_trim.h3full.safetensors</a></div>';
            document.getElementById('tab_txt2img').appendChild(src);
        }""")
        reqs2.clear()
        page2.click("#txt2img_h3_route_spot_repair")
        page2.wait_for_function("() => document.getElementById('h3-sr-clip-chip').textContent.includes('demo_73f')")
        ins_fb = next(r for r in reqs2 if r["endpoint"] == "inspect")
        self.assertEqual(ins_fb["body"]["path"], "from_trim.h3full.safetensors")
        self.assertEqual(ce2, [])
        self.assertEqual(pe2, [])

    def test_quick_route_drag_drop_highlight_add_recent_refresh_and_invalid_reject(self):
        page, ce, pe, reqs = self._open_mock_studio(inspect_status=200)

        # 1) Nested dragenter/dragleave keeps .h3-qr-drop-active until outer dragleave
        states = page.evaluate("""() => {
            const row = document.getElementById('txt2img_h3_quick_route_row');
            const picker = document.getElementById('txt2img_h3_recent_latent');
            const dt = new DataTransfer();
            dt.items.add(new File(['ok'], 'clip.h3full.safetensors', { type: 'application/octet-stream' }));
            row.dispatchEvent(new DragEvent('dragenter', { bubbles: true, cancelable: true, dataTransfer: dt }));
            const afterOuterEnter = row.classList.contains('h3-qr-drop-active');
            picker.dispatchEvent(new DragEvent('dragenter', { bubbles: true, cancelable: true, dataTransfer: dt }));
            const afterInnerEnter = row.classList.contains('h3-qr-drop-active');
            picker.dispatchEvent(new DragEvent('dragleave', { bubbles: true, cancelable: true, dataTransfer: dt }));
            const afterInnerLeave = row.classList.contains('h3-qr-drop-active');
            row.dispatchEvent(new DragEvent('dragleave', { bubbles: true, cancelable: true, dataTransfer: dt }));
            const afterOuterLeave = row.classList.contains('h3-qr-drop-active');
            return { afterOuterEnter, afterInnerEnter, afterInnerLeave, afterOuterLeave };
        }""")
        self.assertEqual(
            states,
            {
                "afterOuterEnter": True,
                "afterInnerEnter": True,
                "afterInnerLeave": True,
                "afterOuterLeave": False,
            },
        )

        # 2) Invalid .txt and .mp4 drops rejected cleanly without uploading, refreshing, or touching prompt
        for bad_name, mime in (("notes.txt", "text/plain"), ("video.mp4", "video/mp4")):
            page.evaluate(
                """([name, type]) => {
                    const picker = document.getElementById('txt2img_h3_recent_latent');
                    const dt = new DataTransfer();
                    dt.items.add(new File(['bad'], name, { type }));
                    picker.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: dt }));
                }""",
                [bad_name, mime],
            )
            page.wait_for_function(
                """(name) => (document.getElementById('h3-sr-qr-toast')?.textContent || '').includes(name)""",
                arg=bad_name,
            )
            self.assertEqual(page.evaluate("() => document.getElementById('h3-sr-qr-toast').dataset.kind"), "warn")
            self.assertEqual(page.input_value("#txt2img_prompt"), "original prompt")
            self.assertEqual(page.evaluate("() => window.__recentRefreshClicks"), 0)
            self.assertFalse(any(r["endpoint"] == "upload" for r in reqs))

        # 3) Valid .h3full.safetensors drop sends X-H3-Add-Recent: 1 and clicks refresh button once
        page.evaluate("""() => {
            const picker = document.getElementById('txt2img_h3_recent_latent');
            const dt = new DataTransfer();
            dt.items.add(new File(['latent-bytes'], 'dropped recent.h3full.safetensors', { type: 'application/octet-stream' }));
            picker.dispatchEvent(new DragEvent('dragenter', { bubbles: true, cancelable: true, dataTransfer: dt }));
            picker.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: dt }));
        }""")
        page.wait_for_function("() => window.__recentRefreshClicks === 1")
        upload_req = next(r for r in reqs if r["endpoint"] == "upload")
        self.assertEqual(upload_req["headers"].get("content-type"), "application/octet-stream")
        self.assertEqual(upload_req["headers"].get("x-h3-filename"), "dropped%20recent.h3full.safetensors")
        self.assertEqual(upload_req["headers"].get("x-h3-tab"), "txt2img")
        self.assertEqual(upload_req["headers"].get("x-h3-add-recent"), "1")
        self.assertEqual(upload_req["size"], len(b"latent-bytes"))
        self.assertFalse(
            page.evaluate("() => document.getElementById('txt2img_h3_quick_route_row').classList.contains('h3-qr-drop-active')")
        )
        self.assertEqual(page.evaluate("() => document.getElementById('h3-sr-qr-toast').dataset.kind"), "ok")
        self.assertEqual(page.input_value("#txt2img_prompt"), "original prompt")
        self.assertEqual(ce, [])
        self.assertEqual(pe, [])

    def test_real_filmstrip_and_bridge_scrubbing(self):
        import io
        import tempfile

        import torch

        from forge_h3 import extend, spot_repair

        # Build a REAL single-row PNG using spot_repair.extract_timeline_filmstrip() from a real MP4!
        with tempfile.TemporaryDirectory() as td:
            vdir = Path(td)
            ckpt = vdir / "rooftop_decel.h3full.safetensors"
            mp4 = vdir / "rooftop_decel.mp4"
            frames, width, height = 73, 320, 176
            lat_t = extend.latent_frames(frames)
            extend.save_checkpoint(
                ckpt,
                torch.zeros(1, 24, lat_t, height // 16, width // 16),
                None,
                frames=frames,
                width=width,
                height=height,
                is_full=True,
                total_frames=frames,
            )
            import av
            import numpy as np
            from PIL import Image, ImageDraw

            with av.open(str(mp4), mode="w") as container:
                stream = container.add_stream("mpeg4", rate=24)
                stream.width = width
                stream.height = height
                stream.pix_fmt = "yuv420p"
                for i in range(frames):
                    t = i / float(frames - 1)
                    # Vibrant cinematic twilight-to-amber sweep so every tile visibly differs
                    top = (int(24 + 210 * t), int(64 + 90 * (1 - abs(t - 0.5) * 1.6)), int(165 - 120 * t))
                    bot = (int(12 + 95 * t), int(30 + 145 * t), int(90 + 120 * (1 - t)))
                    arr = np.zeros((height, width, 3), dtype=np.uint8)
                    for y in range(height):
                        a = y / float(height - 1)
                        arr[y, :] = [int(top[c] * (1 - a) + bot[c] * a) for c in range(3)]
                    img = Image.fromarray(arr, mode="RGB")
                    draw = ImageDraw.Draw(img)
                    cx = int(40 + (width - 80) * t)
                    draw.ellipse((cx - 24, 58, cx + 24, 106), fill=(250, 224, 110), outline=(15, 23, 42), width=3)
                    draw.text((12, 12), f"f{i:02d}", fill=(255, 255, 255))
                    frame = av.VideoFrame.from_ndarray(np.asarray(img), format="rgb24")
                    for pkt in stream.encode(frame):
                        container.mux(pkt)
                for pkt in stream.encode():
                    container.mux(pkt)

            strip_img = spot_repair.extract_timeline_filmstrip(
                ckpt, allowed_roots=[vdir], num_tiles=14, tile_height=64
            )
            self.assertIsNotNone(strip_img)
            self.assertEqual(strip_img.height, 64)
            self.assertGreater(strip_img.width, strip_img.height * 4)
            buf = io.BytesIO()
            strip_img.save(buf, format="PNG")
            real_strip_png = buf.getvalue()

        page, ce, pe, _reqs = self._open_mock_studio()
        frame_requests: list[int] = []

        def intercept_media(route):
            url = route.request.url
            if "/h3/spot_repair/filmstrip" in url:
                route.fulfill(status=200, content_type="image/png", body=real_strip_png)
                return
            if "/h3/spot_repair/frame" in url:
                from urllib.parse import parse_qs, urlparse

                qs = parse_qs(urlparse(url).query)
                f_idx = int((qs.get("frame") or ["0"])[0])
                frame_requests.append(f_idx)
                # Return a distinct tinted frame so visual preview updates clearly
                t = max(0.0, min(1.0, f_idx / 72.0))
                im = Image.new(
                    "RGB",
                    (320, 180),
                    (int(28 + 185 * t), int(58 + 90 * (1 - abs(t - 0.5) * 1.5)), int(150 - 95 * t)),
                )
                b = io.BytesIO()
                im.save(b, format="PNG")
                route.fulfill(status=200, content_type="image/png", body=b.getvalue())
                return
            route.continue_()

        page.route("**/h3/spot_repair/filmstrip**", intercept_media)
        page.route("**/h3/spot_repair/frame**", intercept_media)

        page.click("#txt2img_h3_route_spot_repair")
        page.wait_for_selector("#h3-spot-repair-modal:not([hidden])")
        page.wait_for_function(
            """() => {
                const img = document.querySelector('.h3-sr-tl-filmstrip');
                return img && img.complete && img.naturalWidth > 0 && !img.hidden;
            }"""
        )

        # Verify single-row wide filmstrip with object-fit: fill
        fs_meta = page.evaluate("""() => {
            const img = document.querySelector('.h3-sr-tl-filmstrip');
            const cs = window.getComputedStyle(img);
            return {
                naturalWidth: img.naturalWidth,
                naturalHeight: img.naturalHeight,
                objectFit: cs.objectFit,
                hidden: img.hidden,
            };
        }""")
        self.assertEqual(fs_meta["naturalHeight"], 64)
        self.assertGreater(fs_meta["naturalWidth"], fs_meta["naturalHeight"] * 4)
        self.assertEqual(fs_meta["objectFit"], "fill")
        self.assertFalse(fs_meta["hidden"])

        # Switch to Stretch / Insert (Bridge) mode and confirm dynamic Set Left [ / Set Right ] labels
        page.click('.h3-sr-preset-btn[data-preset="bridge_bg_lock"]')
        self.assertEqual(page.text_content("#h3-sr-set-in-btn"), "Set Left [")
        self.assertEqual(page.text_content("#h3-sr-set-out-btn"), "Set Right ]")

        # Keyboard stepping: ArrowRight (+1), Shift+ArrowRight (+17), ArrowLeft (-1), Shift+ArrowLeft (-17)
        page.evaluate("() => { document.activeElement && document.activeElement.blur(); }")
        start_frame = int(page.text_content(".h3-sr-hud").split("f")[1].split()[0])
        page.keyboard.press("ArrowRight")
        page.wait_for_timeout(40)
        page.keyboard.press("Shift+ArrowRight")
        page.wait_for_timeout(40)
        after_fwd = int(page.text_content(".h3-sr-hud").split("f")[1].split()[0])
        self.assertEqual(after_fwd, min(72, start_frame + 18))

        page.keyboard.press("Shift+ArrowLeft")
        page.wait_for_timeout(40)
        page.keyboard.press("ArrowLeft")
        page.wait_for_timeout(40)
        after_back = int(page.text_content(".h3-sr-hud").split("f")[1].split()[0])
        self.assertEqual(after_back, start_frame)

        # Mouse-wheel scrubbing on #h3-sr-tl-track
        box = page.locator("#h3-sr-tl-track").bounding_box()
        page.mouse.move(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
        page.mouse.wheel(0, 120)
        page.wait_for_timeout(50)
        after_wheel = int(page.text_content(".h3-sr-hud").split("f")[1].split()[0])
        self.assertGreater(after_wheel, start_frame)

        # Dropdown change immediately previews exact cut/resume frame
        frame_requests.clear()
        page.select_option("#h3-sr-left-cut", "39")
        page.wait_for_timeout(50)
        self.assertIn(38, frame_requests)  # leftCut - 1
        page.select_option("#h3-sr-right-start", "68")
        page.wait_for_timeout(50)
        self.assertIn(68, frame_requests)

        # Drag Left handle toward ~25% of track -> snaps to valid_left_cuts (22) & syncs dropdown!
        in_box = page.locator(".h3-sr-tl-handle-in").bounding_box()
        page.mouse.move(in_box["x"] + in_box["width"] / 2, in_box["y"] + in_box["height"] / 2)
        page.mouse.down()
        page.mouse.move(box["x"] + box["width"] * 0.28, box["y"] + box["height"] / 2, steps=6)
        page.mouse.up()
        page.wait_for_timeout(50)
        self.assertEqual(page.input_value("#h3-sr-left-cut"), "22")

        # Drag Right handle toward ~72% of track -> snaps to valid_right_starts (51) & syncs dropdown!
        out_box = page.locator(".h3-sr-tl-handle-out").bounding_box()
        page.mouse.move(out_box["x"] + out_box["width"] / 2, out_box["y"] + out_box["height"] / 2)
        page.mouse.down()
        page.mouse.move(box["x"] + box["width"] * 0.72, box["y"] + box["height"] / 2, steps=6)
        page.mouse.up()
        page.wait_for_timeout(50)
        self.assertEqual(page.input_value("#h3-sr-right-start"), "51")

        # Capture visual verification screenshots at 1440x900 and 1280x800
        shot_dir = Path(
            "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
            "7543786d-ecab-4de3-b251-eb0ec2b4e571/scratch/playtest/spot_repair_filmstrip"
        )
        shot_dir.mkdir(parents=True, exist_ok=True)
        page.set_viewport_size({"width": 1440, "height": 900})
        page.wait_for_timeout(120)
        self.assertFalse(
            page.evaluate("() => document.documentElement.scrollWidth > document.documentElement.clientWidth")
        )
        self.assertFalse(
            page.evaluate(
                "() => { const t = document.querySelector('.h3-sr-transport'); return t.scrollWidth > t.clientWidth + 1; }"
            )
        )
        page.screenshot(path=str(shot_dir / "bridge_filmstrip_1440x900.png"))

        page.set_viewport_size({"width": 1280, "height": 800})
        page.wait_for_timeout(120)
        self.assertFalse(
            page.evaluate("() => document.documentElement.scrollWidth > document.documentElement.clientWidth")
        )
        self.assertFalse(
            page.evaluate(
                "() => { const t = document.querySelector('.h3-sr-transport'); return t.scrollWidth > t.clientWidth + 1; }"
            )
        )
        page.screenshot(path=str(shot_dir / "bridge_filmstrip_1280x800.png"))

        # Test [ and ] shortcuts snap current frame in Bridge mode (refresh track box at 1280x800)
        box = page.locator("#h3-sr-tl-track").bounding_box()
        page.select_option("#h3-sr-left-cut", "22")
        page.select_option("#h3-sr-right-start", "68")
        page.mouse.click(box["x"] + box["width"] * 0.54, box["y"] + box["height"] * 0.5)
        page.wait_for_timeout(50)
        page.keyboard.press("[")
        page.wait_for_timeout(50)
        self.assertEqual(page.input_value("#h3-sr-left-cut"), "39")

        page.mouse.click(box["x"] + box["width"] * 0.72, box["y"] + box["height"] * 0.5)
        page.wait_for_timeout(50)
        page.keyboard.press("]")
        page.wait_for_timeout(50)
        self.assertEqual(page.input_value("#h3-sr-right-start"), "51")

        # Test clicking Set Left [ / Set Right ] buttons directly
        page.mouse.click(box["x"] + box["width"] * 0.29, box["y"] + box["height"] * 0.5)
        page.wait_for_timeout(50)
        page.click("#h3-sr-set-in-btn")
        page.wait_for_timeout(50)
        self.assertEqual(page.input_value("#h3-sr-left-cut"), "22")

        page.mouse.click(box["x"] + box["width"] * 0.94, box["y"] + box["height"] * 0.5)
        page.wait_for_timeout(50)
        page.click("#h3-sr-set-out-btn")
        page.wait_for_timeout(50)
        self.assertEqual(page.input_value("#h3-sr-right-start"), "68")

        # Typing in an editable input MUST NOT trigger frame stepping or cut snapping
        frame_before_typing = int(page.text_content(".h3-sr-hud").split("f")[1].split()[0])
        page.click("#h3-sr-sam-text-input")
        page.keyboard.type("a [test] ")
        page.keyboard.press("ArrowLeft")
        page.keyboard.press("Shift+ArrowRight")
        self.assertEqual(page.input_value("#h3-sr-left-cut"), "22")
        self.assertEqual(page.input_value("#h3-sr-right-start"), "68")
        frame_after_typing = int(page.text_content(".h3-sr-hud").split("f")[1].split()[0])
        self.assertEqual(frame_after_typing, frame_before_typing)

        # Switching back to Repair mode restores Set In [ / Set Out ] labels
        page.click('.h3-sr-preset-btn[data-preset="repair"]')
        self.assertEqual(page.text_content("#h3-sr-set-in-btn"), "Set In [")
        self.assertEqual(page.text_content("#h3-sr-set-out-btn"), "Set Out ]")

        self.assertEqual(ce, [])
        self.assertEqual(pe, [])


if __name__ == "__main__":
    unittest.main()
