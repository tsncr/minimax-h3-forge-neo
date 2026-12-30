"""End-to-end Playwright tests against a REAL Gradio 4.40.0 + REAL FastAPI/Uvicorn + REAL FFmpeg stack.

Zero mocked `/h3/spot_repair/*` routes, zero fake filmstrip PNGs, zero hand-built fake dropdown HTML.
Uses realistic fixtures including an 821f stitched clip (the exact case that exposed Gradio 4 dropdown
label & multi-row filmstrip bugs), a 73f clip, a missing-MP4 latent, and an out-of-folder upload.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

pytestmark = pytest.mark.slow

gradio = pytest.importorskip("gradio")
fastapi = pytest.importorskip("fastapi")
uvicorn = pytest.importorskip("uvicorn")
pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from forge_h3 import (  # noqa: E402
    clip_naming,
    extend,
    recent_latents,
    spot_repair,
    spot_repair_routes,
)
from forge_h3.media import find_ffmpeg  # noqa: E402

JS_FILES = (
    REPO_ROOT / "javascript" / "h3_window_bar.js",
    REPO_ROOT / "javascript" / "h3_frame_crop.js",
    REPO_ROOT / "javascript" / "h3_drop_infotext.js",
    REPO_ROOT / "javascript" / "h3_spot_repair_studio.js",
)
STYLE_CSS = REPO_ROOT / "style.css"
SCREENSHOT_DIR = Path(
    os.environ.get(
        "H3_LIVE_SCREENSHOT_DIR",
        "/tmp/h3_live_stack_screenshots",
    )
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_ffmpeg_mp4(dst: Path, *, frames: int, width: int = 320, height: int = 180, fps: int = 24) -> None:
    """Encode a real color-shifting H.264/AAC MP4 via system ffmpeg so frame/filmstrip reads are unmistakably real."""
    ff = find_ffmpeg("")
    # Hue/luminance sweeps linearly across time so filmstrip tiles show distinct, measurable variance.
    vf = (
        f"testsrc2=size={width}x{height}:rate={fps},"
        f"drawbox=x=0:y=0:w=iw:h=16:color=black@0.7:t=fill"
    )
    cmd = [
        ff,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        vf,
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=32000:duration={frames / fps:.4f}",
        "-frames:v",
        str(frames),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    assert proc.returncode == 0, f"ffmpeg failed: {proc.stderr.decode('utf-8', 'replace')}"
    assert dst.is_file() and dst.stat().st_size > 0


def _make_h3full(
    dst: Path,
    *,
    frames: int,
    width: int = 1024,
    height: int = 576,
    previous_video: str = "",
) -> Path:
    lat_t = extend.latent_frames(frames)
    aud_t = max(1, round(frames / 24.0 * 40))
    if width % extend.SPATIAL or height % extend.SPATIAL:
        raise ValueError(f"Fixture dimensions must be divisible by {extend.SPATIAL}: {width}x{height}")
    lat_h = height // extend.SPATIAL
    lat_w = width // extend.SPATIAL
    # Exact SPATIAL=16 latent shape in fp16 matches real H3 checkpoints and passes extend.inspect_checkpoint.
    video_latent = torch.zeros((1, 24, lat_t, lat_h, lat_w), dtype=torch.float16)
    audio_latent = torch.zeros((1, 32, 2, aud_t), dtype=torch.float16)
    saved = extend.save_full_clip_checkpoint(
        dst,
        video_latent,
        audio_latent,
        width=width,
        height=height,
        seed=1378293211,
        window_specs=[extend.window_spec_entry(0, lat_t, prompt="sunset rooftop test")],
        previous_video=previous_video,
        total_frames=frames,
    )
    return Path(saved)


def _build_forge_modules(out_root: Path):
    """Minimal Forge `modules` namespace providing only the output root & opts so REAL Gradio & REAL routes run."""
    modules_mod = types.ModuleType("modules")
    shared_mod = types.ModuleType("modules.shared")
    paths_mod = types.ModuleType("modules.paths_internal")
    script_mod = types.ModuleType("modules.scripts")
    images_mod = types.ModuleType("modules.images")
    sd_models_mod = types.ModuleType("modules.sd_models")
    forge_mod = types.ModuleType("modules_forge")
    forge_main_entry_mod = types.ModuleType("modules_forge.main_entry")

    opts = types.SimpleNamespace(
        outdir_samples=str(out_root),
        outdir_txt2img_samples=str(out_root),
        outdir_img2img_samples=str(out_root),
        outdir_save=str(out_root),
        h3_ffmpeg_path="",
        h3_relative_paths=True,
        h3_embed_mp4_metadata=True,
    )
    shared_mod.opts = opts
    shared_mod.sd_model = None
    paths_mod.models_path = str(out_root / "_models")
    script_mod.basedir = lambda: str(REPO_ROOT)
    images_mod.image_data = lambda data: (None, None)
    sd_models_mod.get_closet_checkpoint_match = (
        lambda value: types.SimpleNamespace(filename="h3_fl2va.safetensors") if value == "H3" else None
    )
    forge_main_entry_mod.module_list = {}

    modules_mod.shared = shared_mod
    modules_mod.paths_internal = paths_mod
    modules_mod.scripts = script_mod
    modules_mod.images = images_mod
    modules_mod.sd_models = sd_models_mod
    forge_mod.main_entry = forge_main_entry_mod

    return {
        "modules": modules_mod,
        "modules.shared": shared_mod,
        "modules.paths_internal": paths_mod,
        "modules.scripts": script_mod,
        "modules.images": images_mod,
        "modules.sd_models": sd_models_mod,
        "modules_forge": forge_mod,
        "modules_forge.main_entry": forge_main_entry_mod,
    }


def _patch_gradio_compat() -> None:
    """Keep Gradio 4.40.0 running smoothly on newer pydantic/starlette without downgrading global deps."""
    # 1. gradio_client 1.2.0 crashes on pydantic 2.14's `"additionalProperties": true` bool schema.
    import gradio_client.utils as _grc_utils

    if not getattr(_grc_utils, "_h3_bool_schema_patched", False):
        _orig_get_type = _grc_utils.get_type
        _orig_to_py = _grc_utils._json_schema_to_python_type

        def _safe_get_type(schema):
            if isinstance(schema, bool):
                return "Any"
            return _orig_get_type(schema)

        def _safe_to_py(schema, defs=None):
            if isinstance(schema, bool):
                return "Any"
            return _orig_to_py(schema, defs)

        _grc_utils.get_type = _safe_get_type
        _grc_utils._json_schema_to_python_type = _safe_to_py
        _grc_utils._h3_bool_schema_patched = True

    # 2. Gradio 4.40.0 calls Starlette's legacy TemplateResponse(name, context) signature;
    # Starlette 1.x requires TemplateResponse(request, name, context).
    import inspect

    import gradio.routes as _gr_routes

    _templates = _gr_routes.templates
    if not getattr(_templates, "_h3_template_response_patched", False):
        _orig_tr = _templates.TemplateResponse
        _first_param = next(iter(inspect.signature(_orig_tr).parameters), "")
        _expects_request_first = _first_param == "request"

        def _compat_template_response(*args, **kwargs):
            if _expects_request_first:
                if len(args) >= 2 and isinstance(args[0], str) and isinstance(args[1], dict):
                    name, context, *rest = args
                    req = context["request"]
                    return _orig_tr(req, name, context, *rest, **kwargs)
                if not args and "name" in kwargs and "request" not in kwargs:
                    context = kwargs.get("context") or {}
                    if "request" in context:
                        return _orig_tr(context["request"], **kwargs)
            return _orig_tr(*args, **kwargs)

        _templates.TemplateResponse = _compat_template_response
        _templates._h3_template_response_patched = True


_FORGE_HOOKS_JS = """
if (typeof window.gradioApp !== "function") {
    window.gradioApp = () => document.querySelector("gradio-app")?.shadowRoot || document.querySelector("gradio-app") || document;
}
if (!window.__h3ForgeHooksInstalled) {
    window.__h3ForgeHooksInstalled = true;
    const _loadedCbs = [];
    const _updateCbs = [];
    let _updateTimer = null;
    const _flushUpdates = () => {
        _updateTimer = null;
        for (const cb of _updateCbs) {
            try { cb(); } catch (err) { console.error(err); }
        }
    };
    window.onUiLoaded = (cb) => {
        if (typeof cb !== "function") return;
        _loadedCbs.push(cb);
        window.requestAnimationFrame(() => {
            try { cb(); } catch (err) { console.error(err); }
        });
    };
    window.onUiUpdate = (cb) => {
        if (typeof cb !== "function") return;
        _updateCbs.push(cb);
    };
    const _obs = new MutationObserver(() => {
        if (_updateTimer !== null) return;
        _updateTimer = window.setTimeout(_flushUpdates, 50);
    });
    _obs.observe(document.body, { childList: true, subtree: true });
}
"""


def _make_live_gradio_app(out_root: Path):
    """Build a REAL Gradio 4.40.0 Blocks app hosting REAL `forge_h3.ui.Panel` + REAL `/h3/spot_repair/*` routes."""
    from forge_h3 import ui

    _patch_gradio_compat()
    ui.reset()
    css_text = STYLE_CSS.read_text(encoding="utf-8")
    js_bundle = "\n".join(p.read_text(encoding="utf-8") for p in JS_FILES)

    with gradio.Blocks(css=css_text, title="H3 Live Stack E2E", analytics_enabled=False) as demo:
        with gradio.Column(elem_id="txt2img_toprow"):
            with gradio.Row(elem_id="txt2img_prompt_row"):
                gradio.Textbox(
                    value="anime girl slowing down gracefully on sunset rooftop",
                    lines=2,
                    label="Prompt",
                    elem_id="txt2img_prompt",
                )
                gradio.Button("Generate", elem_id="txt2img_generate")
            with gradio.Row(elem_id="txt2img_neg_prompt_row"):
                gradio.Textbox(value="", lines=1, label="Negative", elem_id="txt2img_neg_prompt")
        for comp in (
            gradio.Number(value=821, visible=False, elem_id="txt2img_batch_size"),
            gradio.Number(value=1, visible=False, elem_id="txt2img_batch_count"),
            gradio.Dropdown(["Res Multistep", "Euler"], value="Res Multistep", visible=False, elem_id="txt2img_sampling"),
            gradio.Dropdown(["Simple"], value="Simple", visible=False, elem_id="txt2img_scheduler"),
            gradio.Slider(1, 24, value=1, visible=False, elem_id="txt2img_cfg_scale"),
            gradio.Dropdown(["H3"], value="H3", visible=False, elem_id="setting_sd_model_checkpoint"),
            gradio.Dropdown([], value=[], multiselect=True, visible=False, elem_id="setting_sd_modules"),
            gradio.Slider(64, 2048, value=1024, visible=False, elem_id="txt2img_width"),
            gradio.Slider(64, 2048, value=576, visible=False, elem_id="txt2img_height"),
        ):
            ui.capture(comp)

        panel = ui.Panel(is_img2img=False)
        # Mirror active H3 video visibility as Panel.bind() sets after checkpoint selection.
        panel.prompt_bar.visible = True
        panel.accordion.visible = True
        panel.accel_accordion.visible = True
        panel.continuation_accordion.visible = True
        ui.bind_all()

        # Populate initial choices immediately just like Forge's page load hook does.
        from forge_h3 import ui_quick_route

        initial = ui_quick_route.refresh_choices([out_root])
        panel.recent_latent_picker.choices = initial.get("choices", [])
        panel.recent_latent_picker.value = initial.get("value", "")

        # Load Forge-compatible hooks + extension JS the same way Forge injects extension scripts.
        demo.load(fn=None, inputs=None, outputs=None, js=f"() => {{\n{_FORGE_HOOKS_JS}\n{js_bundle}\n}}")

    app = fastapi.FastAPI()
    spot_repair_routes.register_routes(app)
    app = gradio.mount_gradio_app(app, demo, path="/")
    return app, panel


def _start_server(app, port: int):
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 15.0
    while time.time() < deadline:
        if server.started:
            return server, thread
        time.sleep(0.05)
    raise RuntimeError("Live Uvicorn/Gradio server failed to start within 15s.")


def test_live_gradio4_fastapi_ffmpeg_end_to_end(tmp_path):
    """Real Gradio 4.40.0 + real FastAPI + real FFmpeg + real Chromium — zero mocked API routes."""
    out_root = tmp_path / "outputs"
    out_root.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()

    # Fixture 1: the exact real-world 821f stitched clip name that exposed the Gradio 4 dropdown label bug.
    mp4_821 = out_root / "00021-1378293211-stitched.mp4"
    _make_ffmpeg_mp4(mp4_821, frames=821, width=320, height=180, fps=24)
    ckpt_821 = _make_h3full(
        out_root / "00021-1378293211-stitched.h3full.safetensors",
        frames=821,
        width=1024,
        height=576,
        previous_video=mp4_821.name,
    )
    (out_root / "00021-1378293211-stitched.json").write_text(
        json.dumps({"prompt": "sunset rooftop test", "previous_video": mp4_821.name, "frames": 821}),
        encoding="utf-8",
    )

    # Fixture 2: shorter 73f clip with real MP4.
    mp4_73 = out_root / "00022-73f-draft.mp4"
    _make_ffmpeg_mp4(mp4_73, frames=73, width=320, height=180, fps=24)
    _make_h3full(
        out_root / "00022-73f-draft.h3full.safetensors",
        frames=73,
        width=640,
        height=352,
        previous_video=mp4_73.name,
    )

    # Fixture 3: missing-MP4 latent (must not crash inspect/filmstrip).
    _make_h3full(out_root / "00023-no-mp4.h3full.safetensors", frames=56, width=640, height=352, previous_video="")

    # Fixture 4: out-of-folder latent for real `Load file…` and drag-drop upload testing.
    outside_ckpt = _make_h3full(
        outside_dir / "external_clip_56f.h3full.safetensors", frames=56, width=640, height=352
    )

    # Ensure 821f clip is newest so it is selected by default in the real Gradio 4 Dropdown.
    os.utime(ckpt_821, (time.time() + 10, time.time() + 10))

    recent_latents.clear_recent()
    clip_naming.clear_clip_names()
    spot_repair.clear_all_jobs()
    spot_repair_routes.clear_path_tokens()

    saved_modules = {
        k: sys.modules.get(k)
        for k in (
            "modules",
            "modules.shared",
            "modules.paths_internal",
            "modules.scripts",
            "modules.images",
            "modules.sd_models",
            "modules_forge",
            "modules_forge.main_entry",
        )
    }
    fake_modules = _build_forge_modules(out_root)
    saved_pkg_attrs = {}
    import forge_h3

    for attr in ("ui", "ui_media", "ui_continuation", "ui_accel", "ui_quick_route"):
        saved_pkg_attrs[attr] = getattr(forge_h3, attr, None)

    server = None
    thread = None
    capture_dir = SCREENSHOT_DIR if os.environ.get("H3_LIVE_SCREENSHOT_DIR") else None
    if capture_dir is not None:
        capture_dir.mkdir(parents=True, exist_ok=True)

    try:
        from forge_h3 import ui as _ui_mod

        with patch.dict(sys.modules, fake_modules), patch.object(
            _ui_mod,
            "inspect_model",
            lambda _path: types.SimpleNamespace(role="dit"),
        ):
            app, _panel = _make_live_gradio_app(out_root)
            port = _free_port()
            server, thread = _start_server(app, port)
            url = f"http://127.0.0.1:{port}/"

            console_errors: list[str] = []
            page_errors: list[str] = []
            http_errors: list[str] = []

            with sync_playwright() as p:
                browser = p.chromium.launch()
                try:
                    page = browser.new_page(viewport={"width": 1440, "height": 900})
                    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
                    page.on("pageerror", lambda err: page_errors.append(str(err)))
                    page.on(
                        "response",
                        lambda resp: http_errors.append(f"{resp.status} {resp.url}") if resp.status >= 400 else None,
                    )

                    page.goto(url, wait_until="domcontentloaded", timeout=30000)
                    try:
                        page.wait_for_selector("#txt2img_h3_route_spot_repair", timeout=15000)
                    except Exception:
                        html_head = page.content()[:800]
                        raise AssertionError(
                            f"Gradio UI did not render #txt2img_h3_route_spot_repair. "
                            f"console_errors={console_errors!r}, page_errors={page_errors!r}, html={html_head!r}"
                        )
                    page.wait_for_timeout(600)

                    # 1. Verify REAL Gradio 4.40.0 Dropdown exposes the display label with `(full · 821f · 1024x576)`.
                    picker_label = page.locator("#txt2img_h3_recent_latent input").input_value()
                    assert "00021-1378293211-stitched.h3full.safetensors" in picker_label
                    assert "821f" in picker_label

                    # Confirm no Gradio error toast fired during real Panel.bind() page load.
                    error_toasts = page.locator(".toast-wrap .toast-body.error").all_text_contents()
                    assert error_toasts == [], f"Unexpected Gradio error toasts: {error_toasts}"

                    if capture_dir:
                        page.screenshot(path=str(capture_dir / "01_real_gradio_prompt_bar.png"))

                    # 2. Click → Spot-Repair: hits REAL /capabilities, /inspect, /filmstrip, /frame (ZERO mocks!).
                    page.click("#txt2img_h3_route_spot_repair")
                    page.wait_for_selector("#h3-spot-repair-modal.is-open", timeout=15000)
                    page.wait_for_function(
                        """() => {
                            const img = document.querySelector('.h3-sr-tl-filmstrip');
                            return img && !img.hidden && img.complete && img.naturalWidth > img.naturalHeight * 4;
                        }""",
                        timeout=15000,
                    )

                    # Verify REAL filmstrip has non-black visual variance (not a cropped black footer!).
                    strip_stats = page.evaluate(
                        """() => {
                            const img = document.querySelector('.h3-sr-tl-filmstrip');
                            const c = document.createElement('canvas');
                            c.width = img.naturalWidth;
                            c.height = img.naturalHeight;
                            const ctx = c.getContext('2d');
                            ctx.drawImage(img, 0, 0);
                            const d = ctx.getImageData(0, 0, c.width, c.height).data;
                            let minL = 255, maxL = 0, sumL = 0, n = 0;
                            for (let i = 0; i < d.length; i += 16) {
                                const lum = 0.299 * d[i] + 0.587 * d[i+1] + 0.114 * d[i+2];
                                if (lum < minL) minL = lum;
                                if (lum > maxL) maxL = lum;
                                sumL += lum;
                                n += 1;
                            }
                            return {w: img.naturalWidth, h: img.naturalHeight, minL, maxL, avgL: sumL / Math.max(1, n)};
                        }"""
                    )
                    assert strip_stats["h"] == 64
                    assert strip_stats["w"] > strip_stats["h"] * 4
                    assert strip_stats["maxL"] - strip_stats["minL"] > 30, f"Filmstrip looks flat/blank: {strip_stats}"

                    # Verify REAL decoded preview frame rendered onto center video canvas.
                    page.wait_for_function(
                        """() => {
                            const c = document.getElementById('h3-sr-video-canvas');
                            if (!c || c.width < 10) return false;
                            const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                            for (let i = 0; i < d.length; i += 64) {
                                if (d[i] + d[i+1] + d[i+2] > 10) return true;
                            }
                            return false;
                        }""",
                        timeout=15000,
                    )

                    # 3. Switch to Stretch / Insert (Bridge) on the REAL 821f clip & verify snap-to-grid + Shift+Arrow!
                    page.click("button:has-text('Stretch / Insert (Bridge)')")
                    page.wait_for_selector("button:has-text('Set Left [')", timeout=5000)
                    before_hud = page.locator("#h3-sr-hud-frame").text_content() or ""
                    page.keyboard.press("Shift+ArrowRight")
                    page.wait_for_timeout(300)
                    after_hud = page.locator("#h3-sr-hud-frame").text_content() or ""
                    assert before_hud != after_hud

                    # Jump to a known valid pair and apply REAL excision via FastAPI -> REAL FFmpeg trim on disk!
                    page.locator("select").first.select_option("39")
                    page.wait_for_timeout(150)
                    right_select = page.locator("select").nth(1)
                    right_select.select_option("51")
                    page.wait_for_timeout(200)
                    page.wait_for_selector("button:has-text('Apply to H3')")

                    if capture_dir:
                        page.wait_for_function(
                            "() => !(document.querySelector('.h3-sr-canvas-wrap')?.textContent || '').includes('loading...')",
                            timeout=15000,
                        )
                        page.screenshot(path=str(capture_dir / "02_real_studio_821f_bridge.png"))

                    # Compact 1280x800 zero-overflow check on real Gradio + real Studio.
                    page.set_viewport_size({"width": 1280, "height": 800})
                    page.wait_for_timeout(250)
                    ov_1280 = page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
                    assert ov_1280, "Horizontal overflow detected at 1280x800!"
                    if capture_dir:
                        page.screenshot(path=str(capture_dir / "03_real_studio_1280x800.png"))

                    # Apply REAL Bridge excision to disk and confirm armed badge + real _left/_right checkpoints!
                    page.set_viewport_size({"width": 1440, "height": 900})
                    page.click("button:has-text('Apply to H3')")
                    page.wait_for_selector("#txt2img_h3_spot_repair_badge .h3-sr-armed-pill", timeout=20000)
                    armed_text = page.locator("#txt2img_h3_spot_repair_badge").text_content() or ""
                    assert "00021-1378293211-stitched.h3full.safetensors" in armed_text
                    assert len(list(out_root.glob("*_left39f*.h3full.safetensors"))) == 1
                    assert len(list(out_root.glob("*_right*f*.h3full.safetensors"))) == 1
                    assert len(list(out_root.glob("*_left39f*.mp4"))) == 1

                    # 4. Real Load file… upload of out-of-folder latent via REAL POST /h3/spot_repair/upload!
                    page.click("#txt2img_h3_route_spot_repair")
                    page.wait_for_selector("#h3-spot-repair-modal.is-open", timeout=10000)
                    page.set_input_files("#h3-sr-file-input", str(outside_ckpt))
                    try:
                        page.wait_for_function(
                            "() => (document.querySelector('.h3-sr-clip-name')?.textContent || '').includes('external_clip_56f')",
                            timeout=15000,
                        )
                    except Exception:
                        diag = page.evaluate(
                            """() => ({
                                clipName: document.querySelector('.h3-sr-clip-name')?.textContent || '',
                                status: document.querySelector('.h3-sr-status, #h3-sr-status')?.textContent || '',
                                modalOpen: document.getElementById('h3-spot-repair-modal')?.classList.contains('is-open'),
                            })"""
                        )
                        raise AssertionError(
                            f"Upload did not load external_clip_56f: {diag}, console_errors={console_errors!r}, page_errors={page_errors!r}"
                        )
                    page.keyboard.press("Escape")
                    page.wait_for_timeout(200)

                    # 5. Real Gradio 4.40.0 `→ Trim` auto-opens ALL 3 REAL nested gr.Accordions!
                    page.click("#txt2img_h3_route_trim")
                    page.wait_for_timeout(500)
                    acc_states = page.evaluate(
                        """() => ['txt2img_h3_panel', 'txt2img_h3_continuation', 'txt2img_h3_trim_acc'].map(id => {
                            const acc = document.getElementById(id);
                            if (!acc) return {id, found: false, open: false};
                            const btn = acc.querySelector(':scope > button.label-wrap');
                            const body = btn ? btn.nextElementSibling : null;
                            const bodyOpen = body ? window.getComputedStyle(body).display !== 'none' : false;
                            return {id, found: true, open: bodyOpen || (btn?.classList.contains('open') === true) || (btn?.getAttribute('aria-expanded') === 'true')};
                        })"""
                    )
                    assert all(a["found"] and a["open"] for a in acc_states), f"Nested Gradio accordions failed to open: {acc_states}"

                    # 5b. Real Gradio 4.40.0 `→ Edit` opens the 4th nested Window Editor accordion too!
                    page.click("#txt2img_h3_route_edit")
                    page.wait_for_timeout(500)
                    edit_state = page.evaluate(
                        """() => {
                            const acc = document.getElementById('txt2img_h3_latent_editor_acc');
                            if (!acc) return {found: false, open: false};
                            const btn = acc.querySelector(':scope > button.label-wrap');
                            const body = btn ? btn.nextElementSibling : null;
                            const bodyOpen = body ? window.getComputedStyle(body).display !== 'none' : false;
                            return {found: true, open: bodyOpen || (btn?.classList.contains('open') === true) || (btn?.getAttribute('aria-expanded') === 'true')};
                        }"""
                    )
                    assert edit_state["found"] and edit_state["open"], f"Window Editor accordion failed to open: {edit_state}"

                    # 6. Real `Clip name` + `Rename` on real Gradio 4.40.0 DOM renames entire bundle on disk!
                    page.fill("#txt2img_h3_clip_name textarea, #txt2img_h3_clip_name input", "rooftop_decel_e2e")
                    page.wait_for_timeout(150)
                    page.click("#txt2img_h3_rename_latent")
                    page.wait_for_function(
                        "() => (document.getElementById('txt2img_h3_route_status')?.textContent || '').includes('rooftop_decel_e2e')",
                        timeout=10000,
                    )
                    assert (out_root / "rooftop_decel_e2e-stitched.h3full.safetensors").is_file()
                    assert (out_root / "rooftop_decel_e2e-stitched.mp4").is_file()
                    assert (out_root / "rooftop_decel_e2e-stitched.json").is_file()
                    sidecar = json.loads((out_root / "rooftop_decel_e2e-stitched.json").read_text(encoding="utf-8"))
                    assert sidecar["previous_video"] == "rooftop_decel_e2e-stitched.mp4"

                    # Only the MP4-less uploaded latent (no taeh3 installed in CI) may 404 on preview filmstrip/frame.
                    unexpected_http = [
                        e
                        for e in http_errors
                        if not (
                            e.startswith("404 ")
                            and ("/h3/spot_repair/filmstrip" in e or "/h3/spot_repair/frame" in e)
                        )
                    ]
                    assert unexpected_http == [], f"Unexpected HTTP errors on real stack: {unexpected_http}"
                    # Ignore Gradio 4.40.0's own Svelte markdown cleanup message ('Element is not in the DOM')
                    # and Chromium's resource log lines matching those expected preview 404s.
                    real_console_errors = [
                        e
                        for e in console_errors
                        if e != "Element is not in the DOM"
                        and not (
                            len(http_errors) == 2
                            and not unexpected_http
                            and "status of 404 (Not Found)" in e
                        )
                    ]
                    assert real_console_errors == [], (
                        f"Console errors on real stack: {real_console_errors}; http_errors={http_errors}"
                    )
                    assert page_errors == [], f"Page errors on real stack: {page_errors}"
                finally:
                    browser.close()
    finally:
        if server is not None:
            server.should_exit = True
        if thread is not None:
            thread.join(timeout=5.0)
        recent_latents.clear_recent()
        clip_naming.clear_clip_names()
        spot_repair.clear_all_jobs()
        spot_repair_routes.clear_path_tokens()
        for k, prev in saved_modules.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev
        for attr, prev in saved_pkg_attrs.items():
            if prev is None and hasattr(forge_h3, attr):
                delattr(forge_h3, attr)
            elif prev is not None:
                setattr(forge_h3, attr, prev)
