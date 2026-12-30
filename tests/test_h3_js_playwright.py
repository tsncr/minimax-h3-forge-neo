"""Headless Chromium Playwright test suite for all MiniMax H3 JavaScript files.

Tests javascript/h3_drop_infotext.js, javascript/h3_frame_crop.js, and
javascript/h3_window_bar.js against a realistic mocked Forge Neo Gradio DOM.
"""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import unittest
from pathlib import Path

import pytest

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None

pytestmark = pytest.mark.slow

REPO_ROOT = Path(__file__).resolve().parent.parent
JS_DIR = REPO_ROOT / "javascript"
CSS_FILE = REPO_ROOT / "style.css"
JS_FILES = (
    JS_DIR / "h3_drop_infotext.js",
    JS_DIR / "h3_frame_crop.js",
    JS_DIR / "h3_window_bar.js",
)


def _mp4_box(box_type: bytes, payload: bytes) -> bytes:
    assert len(box_type) == 4
    return struct.pack(">I", 8 + len(payload)) + box_type + payload


def _build_mp4_with_comment(comment: str) -> bytes:
    """Construct a minimal valid MP4 container carrying a UTF-8 ©cmt metadata atom."""
    ftyp = _mp4_box(b"ftyp", b"isom\x00\x00\x02\x00isommp41")
    data_payload = struct.pack(">II", 1, 0) + comment.encode("utf-8")
    data_box = _mp4_box(b"data", data_payload)
    cmt_box = _mp4_box(b"\xa9cmt", data_box)
    ilst_box = _mp4_box(b"ilst", cmt_box)
    # FullBox header (4 zero bytes version/flags) before children inside meta
    meta_box = _mp4_box(b"meta", b"\x00\x00\x00\x00" + ilst_box)
    udta_box = _mp4_box(b"udta", meta_box)
    moov_box = _mp4_box(b"moov", udta_box)
    return ftyp + moov_box


def _svg_data_uri(width: int, height: int, color: str = "#3a6ea5") -> str:
    svg = (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' "
        f"viewBox='0 0 {width} {height}'>"
        f"<rect width='100%' height='100%' fill='{color}'/>"
        f"</svg>"
    )
    return "data:image/svg+xml;utf8," + svg.replace("#", "%23")


MOCK_GRADIO_HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  .hide, .hidden {{ display: none !important; }}
  .frame-host {{ position: relative; width: 320px; height: 240px; }}
  .frame-host img {{ width: 320px; height: 240px; object-fit: contain; display: block; }}
  .acc-body {{ display: none; }}
  .acc.open > .acc-body {{ display: block; }}
</style>
<style>{CSS_FILE.read_text(encoding="utf-8") if CSS_FILE.is_file() else ""}</style>
<script>
  window.__uiLoadedCbs = [];
  window.__uiUpdateCbs = [];
  window.__updateInputCalls = [];
  window.onUiLoaded = function (cb) {{ window.__uiLoadedCbs.push(cb); }};
  window.onUiUpdate = function (cb) {{ window.__uiUpdateCbs.push(cb); }};
  window.updateInput = function (el) {{ window.__updateInputCalls.push({{ id: el.id || el.closest('[id]')?.id, value: el.value }}); }};
  window.__fireUiLoaded = function () {{ window.__uiLoadedCbs.forEach((cb) => cb()); }};
  window.__fireUiUpdate = function () {{ window.__uiUpdateCbs.forEach((cb) => cb()); }};
  window.__toggleAcc = function (id) {{
    const acc = document.getElementById(id);
    const btn = acc.querySelector(':scope > button.label-wrap');
    const isOpen = acc.classList.toggle('open');
    btn.classList.toggle('open', isOpen);
    btn.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
  }};
</script>
</head>
<body>
  <section id="tab_txt2img">
    <div id="txt2img_prompt_row">
      <div id="txt2img_prompt">
        <div class="prompt-inner">
          <textarea id="txt2img_prompt_textarea"></textarea>
        </div>
      </div>
    </div>

    <div id="txt2img_width"><input type="number" value="640" /></div>
    <div id="txt2img_height"><input type="number" value="640" /></div>

    <div id="txt2img_h3_panel" class="acc">
      <button type="button" class="label-wrap" aria-expanded="false" onclick="window.__toggleAcc('txt2img_h3_panel')">MiniMax H3</button>
      <div class="acc-body">
        <div id="txt2img_h3_prompt_bar" class="h3-prompt-bar">
          <div id="txt2img_h3_accel_row" class="h3-bar-row h3-accel-row">
            <div id="txt2img_h3_desmear_mode">
              <label>De-Smear</label>
              <select><option selected>Off</option><option>Auto (1x–4x)</option></select>
            </div>
          </div>
          <div id="txt2img_h3_quick_route_row" class="h3-bar-row h3-quick-route">
            <div id="txt2img_h3_recent_latent" class="h3-quick-route-picker"><div class="wrap"><select></select></div></div>
            <button type="button" id="txt2img_h3_recent_refresh" class="h3-quick-route-btn h3-quick-route-refresh">↻</button>
            <button type="button" id="txt2img_h3_route_start" class="h3-quick-route-btn">→ Start</button>
            <button type="button" id="txt2img_h3_route_end" class="h3-quick-route-btn">→ End</button>
            <button type="button" id="txt2img_h3_route_from_latent" class="h3-quick-route-btn">→ From-latent</button>
            <button type="button" id="txt2img_h3_route_trim" class="h3-quick-route-btn">→ Trim</button>
          </div>
          <div id="txt2img_h3_route_status" class="h3-bar-status h3-quick-route-status">
            <p>Routed <code>demo_73f.h3full.safetensors</code> → Trim.</p>
          </div>
        </div>

        <div id="txt2img_h3_accel" class="acc">
          <button type="button" class="label-wrap" aria-expanded="false" onclick="window.__toggleAcc('txt2img_h3_accel')">Speed</button>
          <div class="acc-body">Speed content</div>
        </div>

        <div id="txt2img_h3_continuation" class="acc">
          <button type="button" class="label-wrap" aria-expanded="false" onclick="window.__toggleAcc('txt2img_h3_continuation')">Continuation</button>
          <div class="acc-body">
            <div>Continuation content</div>
            <div id="txt2img_h3_trim_acc" class="acc">
              <button type="button" class="label-wrap" aria-expanded="false" onclick="window.__toggleAcc('txt2img_h3_trim_acc')">Trim / Salvage / Splice latent</button>
              <div class="acc-body">
                <div id="txt2img_h3_trim_status"></div>
              </div>
            </div>
          </div>
        </div>

        <div id="txt2img_h3_start_frame">
          <div class="frame-host">
            <img id="start_frame_img" src="{_svg_data_uri(1600, 900)}" />
          </div>
        </div>
        <div id="txt2img_h3_start_frame_scale">
          <label><input type="radio" name="t2i_start_scale" value="Crop and resize" checked /> Crop and resize</label>
          <label><input type="radio" name="t2i_start_scale" value="Just resize" /> Just resize</label>
        </div>

        <div id="txt2img_h3_last_frame">
          <div class="frame-host">
            <img id="end_frame_img" src="{_svg_data_uri(600, 1200, '#a53a6e')}" />
          </div>
        </div>
        <div id="txt2img_h3_end_frame_scale">
          <label><input type="radio" name="t2i_end_scale" value="Crop and resize" checked /> Crop and resize</label>
          <label><input type="radio" name="t2i_end_scale" value="Just resize" /> Just resize</label>
        </div>

        <div id="txt2img_h3_start_latent_preview">
          <div class="frame-host">
            <img id="start_lat_img" src="{_svg_data_uri(1600, 900, '#3aa56e')}" />
          </div>
        </div>
        <div id="txt2img_h3_end_latent_preview">
          <div class="frame-host">
            <img id="end_lat_img" src="{_svg_data_uri(600, 1200, '#a58a3a')}" />
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- img2img intentionally omits #img2img_prompt_row to exercise the wrap fallback -->
  <section id="tab_img2img">
    <div id="img2img_prompt">
      <div class="img2img-drop-zone">
        <textarea id="img2img_prompt_textarea"></textarea>
      </div>
    </div>
    <div id="img2img_width"><input type="number" value="640" /></div>
    <div id="img2img_height"><input type="number" value="640" /></div>
    <div id="img2img_h3_prompt_bar" class="h3-prompt-bar">
      <span>i2i bar</span>
      <button type="button" id="img2img_h3_route_trim" class="h3-quick-route-btn">→ Trim</button>
    </div>
    <div id="img2img_h3_panel" class="acc">
      <button type="button" class="label-wrap" aria-expanded="false" onclick="window.__toggleAcc('img2img_h3_panel')">MiniMax H3</button>
      <div class="acc-body">
        <div id="img2img_h3_continuation" class="acc">
          <button type="button" class="label-wrap" aria-expanded="false" onclick="window.__toggleAcc('img2img_h3_continuation')">Continuation</button>
          <div class="acc-body">
            <div id="img2img_h3_trim_acc" class="acc">
              <button type="button" class="label-wrap" aria-expanded="false" onclick="window.__toggleAcc('img2img_h3_trim_acc')">Trim / Salvage / Splice latent</button>
              <div class="acc-body"></div>
            </div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <div id="unrelated_area"><textarea id="unrelated_textarea">keep me</textarea></div>
</body>
</html>
"""


class JsSyntaxTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node is required for JS syntax checks")
    def test_node_check_passes_for_all_h3_scripts(self):
        for js_file in JS_FILES:
            with self.subTest(script=js_file.name):
                self.assertTrue(js_file.is_file(), f"Missing {js_file}")
                proc = subprocess.run(
                    ["node", "--check", str(js_file)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)


@unittest.skipIf(sync_playwright is None, "playwright is required for Chromium JS tests")
class H3PlaywrightDomTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._pw = sync_playwright().start()
        try:
            cls._browser = cls._pw.chromium.launch(headless=True)
        except Exception as exc:  # pragma: no cover - environment without chromium binary
            cls._pw.stop()
            raise unittest.SkipTest(f"Chromium browser unavailable for Playwright: {exc}") from exc

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "_browser", None) is not None:
            cls._browser.close()
        if getattr(cls, "_pw", None) is not None:
            cls._pw.stop()

    def _open_mock_page(self):
        page = self._browser.new_page(viewport={"width": 1280, "height": 900})
        self.addCleanup(page.close)
        console_errors: list[str] = []
        page_errors: list[str] = []
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        page.set_content(MOCK_GRADIO_HTML, wait_until="load")
        # Open the H3 panel so Start/End frame slots are visible for layout geometry measurements.
        page.evaluate("window.__toggleAcc('txt2img_h3_panel')")
        for js_file in JS_FILES:
            page.add_script_tag(content=js_file.read_text(encoding="utf-8"))
        page.evaluate("window.__fireUiLoaded(); window.__fireUiUpdate();")
        page.evaluate("new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))")
        return page, console_errors, page_errors

    def test_all_scripts_load_with_zero_console_or_page_errors(self):
        page, console_errors, page_errors = self._open_mock_page()
        globals_ok = page.evaluate(
            "() => ({ drop: Boolean(globalThis.__h3DropInfotext), crop: Boolean(globalThis.__h3FrameCrop) })"
        )
        self.assertEqual(globals_ok, {"drop": True, "crop": True})
        self.assertEqual(console_errors, [])
        self.assertEqual(page_errors, [])

    def test_window_bar_relocation_idempotency_counter_and_accordion_jumps(self):
        page, console_errors, page_errors = self._open_mock_page()

        # Relocation: txt2img after #txt2img_prompt_row ("row"), img2img after #img2img_prompt ("wrap").
        reloc = page.evaluate("""() => {
            const tRow = document.getElementById('txt2img_prompt_row');
            const tBar = document.getElementById('txt2img_h3_prompt_bar');
            const iWrap = document.getElementById('img2img_prompt');
            const iBar = document.getElementById('img2img_h3_prompt_bar');
            return {
                tNextIsBar: tRow.nextElementSibling === tBar,
                tTarget: tBar.dataset.h3Relocated,
                iNextIsBar: iWrap.nextElementSibling === iBar,
                iTarget: iBar.dataset.h3Relocated,
                tWinBars: document.querySelectorAll('#txt2img_h3_window_bar').length,
                iWinBars: document.querySelectorAll('#img2img_h3_window_bar').length,
            };
        }""")
        self.assertEqual(
            reloc,
            {
                "tNextIsBar": True,
                "tTarget": "row",
                "iNextIsBar": True,
                "iTarget": "wrap",
                "tWinBars": 1,
                "iWinBars": 1,
            },
        )

        # Idempotency under repeated Gradio DOM mutations and onUiUpdate ticks.
        same_bar = page.evaluate("""() => {
            const first = document.getElementById('txt2img_h3_window_bar');
            const promptBar = document.getElementById('txt2img_h3_prompt_bar');
            for (let i = 0; i < 5; i++) {
                const dummy = document.createElement('span');
                dummy.className = 'gradio-mut';
                promptBar.appendChild(dummy);
                window.__fireUiUpdate();
            }
            return new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => {
                resolve({
                    sameNode: document.getElementById('txt2img_h3_window_bar') === first,
                    count: document.querySelectorAll('#txt2img_h3_window_bar').length,
                    firstChildIsBar: promptBar.firstElementChild === first,
                });
            })));
        }""")
        self.assertEqual(same_bar, {"sameNode": True, "count": 1, "firstChildIsBar": True})

        # Empty prompt disables + Add window button.
        self.assertTrue(page.locator("#txt2img_h3_window_bar .h3-win-add").is_disabled())
        self.assertEqual(page.locator("#txt2img_h3_window_bar .h3-win-count").text_content(), "1 window")

        # Typing a prompt enables + Add window; clicking it appends --- and calls updateInput.
        page.fill("#txt2img_prompt_textarea", "sunset beach")
        self.assertFalse(page.locator("#txt2img_h3_window_bar .h3-win-add").is_disabled())
        page.click("#txt2img_h3_window_bar .h3-win-add")
        self.assertEqual(page.input_value("#txt2img_prompt_textarea"), "sunset beach\n\n---\n\n")
        update_calls = page.evaluate("() => window.__updateInputCalls.length")
        self.assertGreaterEqual(update_calls, 1)

        # 3 inline windows -> multi-window badge.
        page.fill("#txt2img_prompt_textarea", "beat 1\n---\nbeat 2\n---\nbeat 3")
        self.assertEqual(page.locator("#txt2img_h3_window_bar .h3-win-count").text_content(), "3 windows (---)")
        self.assertIn("is-multi", page.locator("#txt2img_h3_window_bar .h3-win-count").get_attribute("class"))

        # 13 inline windows (> MAX_WINDOWS=12) -> warning class and disabled add button.
        thirteen = "\n---\n".join(f"w{i}" for i in range(13))
        page.fill("#txt2img_prompt_textarea", thirteen)
        self.assertEqual(page.locator("#txt2img_h3_window_bar .h3-win-count").text_content(), "13 windows (max 12)")
        self.assertIn("is-warn", page.locator("#txt2img_h3_window_bar .h3-win-count").get_attribute("class"))
        self.assertTrue(page.locator("#txt2img_h3_window_bar .h3-win-add").is_disabled())

        # Accordion jump buttons open collapsed Speed and Continuation accordions.
        self.assertFalse(page.evaluate("() => document.getElementById('txt2img_h3_accel').classList.contains('open')"))
        page.locator("#txt2img_h3_window_bar button", has_text="Speed").click()
        self.assertTrue(page.evaluate("() => document.getElementById('txt2img_h3_accel').classList.contains('open')"))

        self.assertFalse(page.evaluate("() => document.getElementById('txt2img_h3_continuation').classList.contains('open')"))
        page.locator("#txt2img_h3_window_bar button", has_text="Finer options").click()
        self.assertTrue(page.evaluate("() => document.getElementById('txt2img_h3_continuation').classList.contains('open')"))

        self.assertEqual(console_errors, [])
        self.assertEqual(page_errors, [])

    def test_frame_crop_overlay_geometry_and_aspect_calculations(self):
        page, console_errors, page_errors = self._open_mock_page()

        # Verify pure geometry helper math inside Chromium.
        geom = page.evaluate("""() => ({
            wide: globalThis.__h3FrameCrop.computeCropOverlay(1600, 900, 640, 640),
            tall: globalThis.__h3FrameCrop.computeCropOverlay(600, 1200, 640, 640),
            exact: globalThis.__h3FrameCrop.computeCropOverlay(1280, 720, 640, 360),
            invalid: globalThis.__h3FrameCrop.computeCropOverlay(0, 900, 640, 640),
            contained: globalThis.__h3FrameCrop.computeContainedRect(320, 240, 1600, 900, 'contain'),
        })""")
        self.assertEqual(geom["wide"]["axis"], "x")
        self.assertEqual(geom["wide"]["cropPx"], 700)
        self.assertAlmostEqual(geom["wide"]["keepFrac"], 900 / 1600, places=6)
        self.assertEqual(geom["tall"]["axis"], "y")
        self.assertEqual(geom["tall"]["cropPx"], 600)
        self.assertAlmostEqual(geom["tall"]["keepFrac"], 600 / 1200, places=6)
        self.assertEqual(geom["exact"]["axis"], "none")
        self.assertIsNone(geom["invalid"])
        self.assertAlmostEqual(geom["contained"]["width"], 320.0, places=3)
        self.assertAlmostEqual(geom["contained"]["height"], 180.0, places=3)
        self.assertAlmostEqual(geom["contained"]["top"], 30.0, places=3)

        # Live DOM overlays at 640x640: Start frame (1600x900) crops L/R, End frame (600x1200) crops T/B,
        # and alwaysCrop Start/End latent previews render automatically without a scale radio.
        overlays = page.evaluate("""() => {
            const read = (id) => {
                const ov = document.querySelector(`#${id} .h3-crop-overlay`);
                if (!ov) return null;
                return {
                    display: ov.style.display,
                    width: ov.style.width,
                    height: ov.style.height,
                    top: ov.style.top,
                    badge: ov.querySelector('.h3-crop-badge')?.textContent,
                    keepW: ov.querySelector('.h3-crop-keep')?.style.width,
                    keepH: ov.querySelector('.h3-crop-keep')?.style.height,
                };
            };
            return {
                start: read('txt2img_h3_start_frame'),
                end: read('txt2img_h3_last_frame'),
                startLat: read('txt2img_h3_start_latent_preview'),
                endLat: read('txt2img_h3_end_latent_preview'),
            };
        }""")
        self.assertEqual(overlays["start"]["display"], "block")
        self.assertEqual(overlays["start"]["badge"], "Crop L/R −700px")
        self.assertEqual(overlays["start"]["keepW"], "56.25%")
        self.assertEqual(overlays["start"]["width"], "320px")
        self.assertEqual(overlays["start"]["height"], "180px")
        self.assertEqual(overlays["start"]["top"], "30px")

        self.assertEqual(overlays["end"]["display"], "block")
        self.assertEqual(overlays["end"]["badge"], "Crop T/B −600px")
        self.assertEqual(overlays["end"]["keepH"], "50%")

        self.assertEqual(overlays["startLat"]["display"], "block")
        self.assertEqual(overlays["startLat"]["badge"], "Crop L/R −700px")
        self.assertEqual(overlays["endLat"]["display"], "block")
        self.assertEqual(overlays["endLat"]["badge"], "Crop T/B −600px")

        # Switching Start frame scale to "Just resize" hides Start overlay while End stays visible.
        page.click('#txt2img_h3_start_frame_scale input[value="Just resize"]')
        page.evaluate("new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))")
        self.assertEqual(
            page.evaluate("() => document.querySelector('#txt2img_h3_start_frame .h3-crop-overlay').style.display"),
            "none",
        )
        self.assertEqual(
            page.evaluate("() => document.querySelector('#txt2img_h3_last_frame .h3-crop-overlay').style.display"),
            "block",
        )

        # Changing target size to 1280x720 (exact 16:9) hides 1600x900 Start latent preview overlay
        # and recalculates 600x1200 End frame crop to round(1200 - 600 / (16/9)) = 863px.
        page.fill("#txt2img_width input", "1280")
        page.fill("#txt2img_height input", "720")
        page.evaluate("new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))")
        updated = page.evaluate("""() => ({
            startLatDisplay: document.querySelector('#txt2img_h3_start_latent_preview .h3-crop-overlay').style.display,
            endBadge: document.querySelector('#txt2img_h3_last_frame .h3-crop-badge').textContent,
        })""")
        self.assertEqual(updated["startLatDisplay"], "none")
        self.assertEqual(updated["endBadge"], "Crop T/B −863px")

        self.assertEqual(console_errors, [])
        self.assertEqual(page_errors, [])

    def test_drop_infotext_routes_mp4_and_json_and_ignores_unrelated_drops(self):
        page, console_errors, page_errors = self._open_mock_page()

        mp4_infotext = "cinematic owl in snow\nSteps: 12, Sampler: Euler, H3 Frames: 73, H3 FPS: 24"
        mp4_bytes = list(_build_mp4_with_comment(mp4_infotext))

        # 1) dragover + drop valid MP4 onto #txt2img_prompt textarea.
        drag_result = page.evaluate("""([bytes]) => {
            const ta = document.getElementById('txt2img_prompt_textarea');
            const file = new File([new Uint8Array(bytes)], 'clip.mp4', { type: 'video/mp4' });
            const dt = new DataTransfer();
            dt.items.add(file);
            const over = new DragEvent('dragover', { bubbles: true, cancelable: true, dataTransfer: dt });
            ta.dispatchEvent(over);
            const drop = new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: dt });
            ta.dispatchEvent(drop);
            return { overPrevented: over.defaultPrevented, dropPrevented: drop.defaultPrevented };
        }""", [mp4_bytes])
        self.assertTrue(drag_result["overPrevented"])
        self.assertTrue(drag_result["dropPrevented"])
        page.wait_for_function(
            "(expected) => document.getElementById('txt2img_prompt_textarea').value === expected",
            arg=mp4_infotext,
        )

        # 2) Drop JSON sidecar with direct infotext field.
        direct_json = json.dumps({"infotext": "json direct prompt\nSteps: 8, H3 Frames: 22"})
        page.evaluate("""(raw) => {
            const ta = document.getElementById('txt2img_prompt_textarea');
            const file = new File([raw], 'sidecar.json', { type: 'application/json' });
            const dt = new DataTransfer();
            dt.items.add(file);
            ta.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: dt }));
        }""", direct_json)
        page.wait_for_function(
            "() => document.getElementById('txt2img_prompt_textarea').value === 'json direct prompt\\nSteps: 8, H3 Frames: 22'"
        )

        # 3) Drop JSON sidecar WITHOUT infotext field -> reconstructed from structured fields.
        struct_json = json.dumps({
            "prompt": "reconstructed neon train",
            "negative_prompt": "blurry",
            "steps": 10,
            "sampler": "Euler",
            "seed": 77,
            "width": 640,
            "height": 384,
            "frames": 56,
            "fps": 48,
            "include_audio": True,
        })
        page.evaluate("""(raw) => {
            const ta = document.getElementById('txt2img_prompt_textarea');
            const file = new File([raw], 'meta.json', { type: 'application/json' });
            const dt = new DataTransfer();
            dt.items.add(file);
            ta.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: dt }));
        }""", struct_json)
        page.wait_for_function(
            "() => document.getElementById('txt2img_prompt_textarea').value.includes('reconstructed neon train')"
        )
        reconstructed = page.input_value("#txt2img_prompt_textarea")
        self.assertIn("Negative prompt: blurry", reconstructed)
        self.assertIn("H3 Frames: 56", reconstructed)
        self.assertIn("H3 FPS: 48", reconstructed)
        self.assertIn("H3 Output: Video", reconstructed)

        # 4) Drop MP4 without infotext markers -> leaves existing textarea value intact.
        non_info_mp4 = list(_build_mp4_with_comment("plain comment with no markers"))
        page.evaluate("""([bytes]) => {
            const ta = document.getElementById('txt2img_prompt_textarea');
            const file = new File([new Uint8Array(bytes)], 'plain.mp4', { type: 'video/mp4' });
            const dt = new DataTransfer();
            dt.items.add(file);
            ta.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: dt }));
        }""", [non_info_mp4])
        page.wait_for_timeout(150)
        self.assertEqual(page.input_value("#txt2img_prompt_textarea"), reconstructed)

        # 5) Drop MP4 onto child container inside #img2img_prompt routes to #img2img_prompt_textarea,
        #    while dropping on #unrelated_textarea is ignored.
        page.evaluate("""([bytes]) => {
            const file = new File([new Uint8Array(bytes)], 'i2i.mp4', { type: 'video/mp4' });
            const dt1 = new DataTransfer();
            dt1.items.add(file);
            document.querySelector('#img2img_prompt .img2img-drop-zone')
                .dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: dt1 }));

            const dt2 = new DataTransfer();
            dt2.items.add(file);
            document.getElementById('unrelated_textarea')
                .dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: dt2 }));
        }""", [mp4_bytes])
        page.wait_for_function(
            "(expected) => document.getElementById('img2img_prompt_textarea').value === expected",
            arg=mp4_infotext,
        )
        self.assertEqual(page.input_value("#unrelated_textarea"), "keep me")

        self.assertEqual(console_errors, [])
        self.assertEqual(page_errors, [])

    def test_structured_json_drop_emits_all_h3_params_with_quoting(self):
        page, console_errors, page_errors = self._open_mock_page()
        struct_json = json.dumps({
            "prompt": "rainy neon alley",
            "steps": 8,
            "sampler": "Euler",
            "width": 960,
            "height": 576,
            "frames": 73,
            "include_audio": True,
            "video_hires": "0.6x, 3 steps @ 0.72 (regen2k)",
            "temporal_desmear": "Auto (1x–4x), 4 steps, 48 fps",
            "attention_mode": "H3 Sparse",
            "continuation": '2 windows, "cut": clean, overlap 22f, fade 4f',
        })
        page.evaluate("""(raw) => {
            const ta = document.getElementById('txt2img_prompt_textarea');
            const file = new File([raw], 'full_meta.json', { type: 'application/json' });
            const dt = new DataTransfer();
            dt.items.add(file);
            ta.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: dt }));
        }""", struct_json)
        page.wait_for_function(
            "() => document.getElementById('txt2img_prompt_textarea').value.includes('H3 Continuation:')"
        )
        reconstructed = page.input_value("#txt2img_prompt_textarea")
        self.assertIn('H3 2-Stage: "0.6x, 3 steps @ 0.72 (regen2k)"', reconstructed)
        self.assertIn('H3 De-Smear: "Auto (1x–4x), 4 steps, 48 fps"', reconstructed)
        self.assertIn("H3 Attention: H3 Sparse", reconstructed)
        self.assertIn('H3 Continuation: "2 windows, \\"cut\\": clean, overlap 22f, fade 4f"', reconstructed)
        self.assertEqual(console_errors, [])
        self.assertEqual(page_errors, [])

    def test_route_trim_auto_opens_nested_accordions_and_styles_code_pill(self):
        page, console_errors, page_errors = self._open_mock_page()

        # Close txt2img panel so all 3 nested accordions start collapsed.
        page.evaluate("window.__toggleAcc('txt2img_h3_panel')")
        for tab in ("txt2img", "img2img"):
            before = page.evaluate(f"""() => ({{
                panel: document.getElementById('{tab}_h3_panel').classList.contains('open'),
                cont: document.getElementById('{tab}_h3_continuation').classList.contains('open'),
                trim: document.getElementById('{tab}_h3_trim_acc').classList.contains('open'),
            }})""")
            self.assertEqual(before, {"panel": False, "cont": False, "trim": False}, tab)

            page.click(f"#{tab}_h3_route_trim", force=True)
            after = page.evaluate(f"""() => ({{
                panel: document.getElementById('{tab}_h3_panel').classList.contains('open'),
                cont: document.getElementById('{tab}_h3_continuation').classList.contains('open'),
                trim: document.getElementById('{tab}_h3_trim_acc').classList.contains('open'),
            }})""")
            self.assertEqual(after, {"panel": True, "cont": True, "trim": True}, tab)

        # Verify code pill styling on routed filename.
        pill = page.evaluate("""() => {
            const code = document.querySelector('#txt2img_h3_route_status code');
            if (!code) return null;
            const cs = getComputedStyle(code);
            return { bg: cs.backgroundColor, radius: cs.borderRadius, border: cs.borderTopStyle };
        }""")
        self.assertIsNotNone(pill)
        self.assertNotEqual(pill["bg"], "rgba(0, 0, 0, 0)")
        self.assertEqual(pill["radius"], "4px")
        self.assertEqual(pill["border"], "solid")

        # Verify tooltips populated on quick-route buttons.
        trim_tip = page.get_attribute("#txt2img_h3_route_trim", "title")
        self.assertTrue(trim_tip and "latest saved" in trim_tip.lower())
        self.assertEqual(console_errors, [])
        self.assertEqual(page_errors, [])

    def test_add_window_separator_preserves_ctrl_z_undo_stack(self):
        page, console_errors, page_errors = self._open_mock_page()
        ta = page.locator("#img2img_prompt_textarea")
        ta.click()
        page.keyboard.type("First line second part")
        page.keyboard.press("Control+z")
        page.fill("#img2img_prompt_textarea", "Window one scene   ")
        page.click("#img2img_h3_window_bar .h3-win-add")
        self.assertEqual(page.input_value("#img2img_prompt_textarea"), "Window one scene\n\n---\n\n")
        page.keyboard.press("Control+z")
        after_undo = page.input_value("#img2img_prompt_textarea")
        self.assertNotIn("First line", after_undo)
        self.assertNotIn("---", after_undo)
        self.assertTrue(after_undo.startswith("Window one scene"))
        self.assertEqual(console_errors, [])
        self.assertEqual(page_errors, [])

    def test_recent_latent_auto_refresh_on_trim_status_and_accordion_open(self):
        page, console_errors, page_errors = self._open_mock_page()
        page.evaluate("""() => {
            window.__refreshClicks = 0;
            document.getElementById('txt2img_h3_recent_refresh').addEventListener('click', () => {
                window.__refreshClicks += 1;
            });
        }""")
        # Rapid trim_status updates should coalesce into a single auto-refresh click.
        page.evaluate("""() => {
            const st = document.getElementById('txt2img_h3_trim_status');
            st.textContent = 'Trimming...';
            st.textContent = 'Saved clip_left.h3full.safetensors';
        }""")
        page.wait_for_timeout(250)
        self.assertEqual(page.evaluate("() => window.__refreshClicks"), 1)

        # Wait past cooldown, then open #txt2img_h3_trim_acc -> triggers 1 refresh; closing does not.
        page.wait_for_timeout(1300)
        page.evaluate("window.__toggleAcc('txt2img_h3_trim_acc')")
        page.wait_for_timeout(250)
        self.assertEqual(page.evaluate("() => window.__refreshClicks"), 2)
        page.evaluate("window.__toggleAcc('txt2img_h3_trim_acc')")
        page.wait_for_timeout(250)
        self.assertEqual(page.evaluate("() => window.__refreshClicks"), 2)
        self.assertEqual(console_errors, [])
        self.assertEqual(page_errors, [])

    def test_compact_layout_desmear_nowrap_and_button_min_height_at_1280(self):
        page, console_errors, page_errors = self._open_mock_page()
        page.set_viewport_size({"width": 1280, "height": 800})
        page.evaluate("new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))")
        info = page.evaluate("""() => {
            const dsLabel = document.querySelector('#txt2img_h3_desmear_mode > label');
            const btns = [...document.querySelectorAll('#txt2img_h3_prompt_bar .h3-win-btn, #txt2img_h3_prompt_bar .h3-quick-route-btn')];
            const bar = document.getElementById('txt2img_h3_prompt_bar');
            const qr = document.getElementById('txt2img_h3_quick_route_row');
            return {
                desmearWhiteSpace: getComputedStyle(dsLabel).whiteSpace,
                desmearH: dsLabel.getBoundingClientRect().height,
                minBtnH: Math.min(...btns.map((b) => b.getBoundingClientRect().height)),
                btnCount: btns.length,
                barH: bar.getBoundingClientRect().height,
                qrBottom: qr.getBoundingClientRect().bottom,
            };
        }""")
        self.assertEqual(info["desmearWhiteSpace"], "nowrap")
        self.assertLess(info["desmearH"], 24)
        self.assertGreaterEqual(info["btnCount"], 7)
        self.assertGreaterEqual(info["minBtnH"], 24)
        self.assertLess(info["qrBottom"], 800)
        self.assertEqual(console_errors, [])
        self.assertEqual(page_errors, [])

    def test_drop_drag_highlight_and_privacy_safe_toast(self):
        page, console_errors, page_errors = self._open_mock_page()
        secret_prompt = "SECRET_PROMPT_TOKEN_98765"
        mp4_bytes = list(_build_mp4_with_comment(f"{secret_prompt}\nSteps: 8, H3 Frames: 22"))

        # dragover highlights textarea; dragleave clears highlight.
        over_state = page.evaluate("""([bytes]) => {
            const ta = document.getElementById('txt2img_prompt_textarea');
            const file = new File([new Uint8Array(bytes)], 'private_user_clip.mp4', { type: 'video/mp4' });
            const dt = new DataTransfer();
            dt.items.add(file);
            ta.dispatchEvent(new DragEvent('dragover', { bubbles: true, cancelable: true, dataTransfer: dt }));
            const hasDuring = ta.classList.contains('h3-drop-active');
            ta.dispatchEvent(new DragEvent('dragleave', { bubbles: true, cancelable: true, relatedTarget: document.body }));
            const hasAfterLeave = ta.classList.contains('h3-drop-active');
            return { hasDuring, hasAfterLeave };
        }""", [mp4_bytes])
        self.assertEqual(over_state, {"hasDuring": True, "hasAfterLeave": False})

        # drop valid MP4 -> clears highlight, shows ok toast with zero prompt/filename text.
        page.evaluate("""([bytes]) => {
            const ta = document.getElementById('txt2img_prompt_textarea');
            const file = new File([new Uint8Array(bytes)], 'private_user_clip.mp4', { type: 'video/mp4' });
            const dt = new DataTransfer();
            dt.items.add(file);
            ta.dispatchEvent(new DragEvent('dragover', { bubbles: true, cancelable: true, dataTransfer: dt }));
            ta.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: dt }));
        }""", [mp4_bytes])
        page.wait_for_function("() => document.querySelector('#h3-drop-toast.is-visible') !== null")
        toast_ok = page.evaluate("""() => {
            const t = document.getElementById('h3-drop-toast');
            return {
                text: t.textContent,
                kind: t.dataset.kind,
                highlightCleared: !document.getElementById('txt2img_prompt_textarea').classList.contains('h3-drop-active'),
            };
        }""")
        self.assertTrue(toast_ok["highlightCleared"])
        self.assertEqual(toast_ok["kind"], "ok")
        self.assertIn("extracted", toast_ok["text"].lower())
        self.assertNotIn(secret_prompt, toast_ok["text"])
        self.assertNotIn("private_user_clip", toast_ok["text"])

        # drop non-metadata JSON -> shows warn toast.
        page.evaluate("""() => {
            const ta = document.getElementById('txt2img_prompt_textarea');
            const file = new File(['{"hello":"world"}'], 'secret_notes.json', { type: 'application/json' });
            const dt = new DataTransfer();
            dt.items.add(file);
            ta.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: dt }));
        }""")
        page.wait_for_function(
            "() => document.getElementById('h3-drop-toast')?.dataset.kind === 'warn'"
        )
        warn_text = page.evaluate("() => document.getElementById('h3-drop-toast').textContent")
        self.assertIn("no h3 metadata", warn_text.lower())
        self.assertNotIn("secret_notes", warn_text)
        self.assertEqual(console_errors, [])
        self.assertEqual(page_errors, [])


if __name__ == "__main__":
    unittest.main()
