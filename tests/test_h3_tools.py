"""Comprehensive pytest suite for tools/h3_orphan_reaper.py and tools/h3-media-lab.html."""

from __future__ import annotations

import base64
import importlib.util
import json
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
REAPER_PATH = REPO_ROOT / "tools" / "h3_orphan_reaper.py"
MEDIA_LAB_PATH = REPO_ROOT / "tools" / "h3-media-lab.html"


def _load_reaper_module():
    spec = importlib.util.spec_from_file_location("h3_orphan_reaper", REAPER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


reaper = _load_reaper_module()


# ---------------------------------------------------------------------------
# Pure-stdlib synthetic binary fixture builders (no torch/safetensors/ffmpeg)
# ---------------------------------------------------------------------------

def make_safetensors_bytes(
    metadata: dict[str, str],
    tensors: dict[str, tuple[str, list[int], int]] | None = None,
    *,
    pad_payload_bytes: int = 0,
) -> bytes:
    """Build a valid safetensors binary: 8-byte uint64 LE header length + JSON + tensor bytes.

    `tensors` maps name -> (dtype, shape, byte_length).
    """
    header: dict[str, Any] = {"__metadata__": metadata}
    offset = 0
    for name, (dtype, shape, nbytes) in (tensors or {}).items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    payload_len = max(offset, pad_payload_bytes)
    return struct.pack("<Q", len(header_bytes)) + header_bytes + (b"\x00" * payload_len)


def _mp4_box(box_type: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), box_type) + payload


def make_mp4_bytes(comment: str | None = None, *, mdat_size: int = 128, moov_after_mdat: bool = False) -> bytes:
    """Build a valid ISO BMFF MP4 with `moov/udta/meta/ilst/©cmt` Forge infotext."""
    ftyp = _mp4_box(b"ftyp", b"isom\x00\x00\x02\x00isom")
    mdat = _mp4_box(b"mdat", b"\x00" * mdat_size)
    udta_children = b""
    if comment is not None:
        data_payload = struct.pack(">II", 1, 0) + comment.encode("utf-8")
        cmt_item = _mp4_box(b"\xa9cmt", _mp4_box(b"data", data_payload))
        ilst = _mp4_box(b"ilst", cmt_item)
        hdlr = _mp4_box(b"hdlr", b"\x00" * 24)
        meta = _mp4_box(b"meta", b"\x00\x00\x00\x00" + hdlr + ilst)
        udta_children = meta
    moov = _mp4_box(b"moov", _mp4_box(b"udta", udta_children))
    return (ftyp + mdat + moov) if moov_after_mdat else (ftyp + moov + mdat)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def make_png_bytes(
    width: int = 16,
    height: int = 12,
    *,
    rgb: tuple[int, int, int] = (40, 160, 240),
    text_chunks: dict[str, str] | None = None,
    itxt_chunks: dict[str, str] | None = None,
) -> bytes:
    """Build a real displayable RGB PNG with optional `tEXt` and `iTXt` metadata chunks."""
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    row = b"\x00" + bytes(rgb) * width
    raw_scanlines = row * height
    idat = _png_chunk(b"IDAT", zlib.compress(raw_scanlines))
    meta_chunks = []
    for k, v in (text_chunks or {}).items():
        meta_chunks.append(_png_chunk(b"tEXt", k.encode("latin-1") + b"\x00" + v.encode("latin-1")))
    for k, v in (itxt_chunks or {}).items():
        # keyword \0 comp_flag(0) comp_method(0) lang \0 translated_kw \0 utf8_text
        payload = k.encode("latin-1") + b"\x00\x00\x00\x00\x00" + v.encode("utf-8")
        meta_chunks.append(_png_chunk(b"iTXt", payload))
    iend = _png_chunk(b"IEND", b"")
    return sig + ihdr + b"".join(meta_chunks) + idat + iend


def _h3_meta(
    *,
    frames: int = 56,
    total_frames: int | None = None,
    width: int = 1024,
    height: int = 576,
    seed: int = 42,
    previous_video: str = "",
    direction: str = "Forward",
    is_full: bool = False,
    has_audio: bool = True,
    window_specs: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
    meta = {
        "format": "forge_h3_continuation_v1",
        "fps": "24",
        "frames": str(frames),
        "total_frames": str(total_frames or frames),
        "width": str(width),
        "height": str(height),
        "has_audio": "1" if has_audio else "0",
        "seed": str(seed),
        "previous_video": previous_video,
        "window_index": "0",
        "full_clip": "1" if is_full else "0",
        "direction": direction,
    }
    if window_specs is not None:
        meta["window_specs"] = json.dumps(window_specs)
    return meta


# ---------------------------------------------------------------------------
# PART 1: tools/h3_orphan_reaper.py tests
# ---------------------------------------------------------------------------

def test_reaper_header_only_safetensors_parser(tmp_path: Path):
    specs = [
        {
            "start_lat": 0,
            "end_lat": 17,
            "frames": 56,
            "overlap_frames": 0,
            "prompt": "<lora:cinematic_h3:0.8> neon fox leaping across rooftops",
            "seed": 1337,
        }
    ]
    cont = tmp_path / "fox.h3cont.safetensors"
    cont.write_bytes(
        make_safetensors_bytes(
            _h3_meta(frames=56, width=1024, height=576, seed=1337, direction="Forward", window_specs=specs),
            tensors={
                "video_latent": ("F32", [1, 24, 17, 36, 64], 256),
                "audio_latent": ("F32", [1, 32, 2, 93], 128),
            },
            pad_payload_bytes=512 * 1024,
        )
    )

    info = reaper.parse_h3_latent_metadata(cont)
    assert info.error == ""
    assert info.format_tag == "forge_h3_continuation_v1"
    assert info.frames == 56
    assert info.width == 1024
    assert info.height == 576
    assert info.seed == 1337
    assert info.has_audio is True
    assert info.direction == "Forward"
    assert info.is_full is False
    assert info.video_shape == (1, 24, 17, 36, 64)
    assert info.audio_shape == (1, 32, 2, 93)
    assert info.loras == ["<lora:cinematic_h3:0.8>"]
    assert len(info.window_specs) == 1


def test_reaper_orphan_detection_sibling_previous_video_and_valid_pairs(tmp_path: Path):
    # 1. Valid sibling pair (.mp4 + .h3cont.safetensors)
    (tmp_path / "valid_sibling.mp4").write_bytes(make_mp4_bytes("valid clip\nSteps: 8, H3 Frames: 56"))
    (tmp_path / "valid_sibling.h3cont.safetensors").write_bytes(
        make_safetensors_bytes(_h3_meta(frames=56, seed=10))
    )

    # 2. Valid via previous_video (no matching sibling .mp4, but previous_video points to existing mp4)
    base_mp4 = tmp_path / "base_clip.mp4"
    base_mp4.write_bytes(make_mp4_bytes("base clip\nSteps: 8, H3 Frames: 56"))
    (tmp_path / "extended_run.h3full.safetensors").write_bytes(
        make_safetensors_bytes(_h3_meta(frames=107, seed=11, previous_video=str(base_mp4), is_full=True))
    )

    # 3. Orphan .h3cont.safetensors (companion .mp4 deleted, no previous_video)
    orphan_cont = tmp_path / "deleted_clip.h3cont.safetensors"
    orphan_cont.write_bytes(make_safetensors_bytes(_h3_meta(frames=56, seed=12)))

    # 4. Orphan .h3full.safetensors (previous_video also deleted)
    orphan_full = tmp_path / "deleted_full.h3full.safetensors"
    orphan_full.write_bytes(
        make_safetensors_bytes(
            _h3_meta(frames=124, seed=13, previous_video=str(tmp_path / "also_deleted.mp4"), is_full=True)
        )
    )

    # 5. Corrupt .h3cont.safetensors
    corrupt = tmp_path / "corrupt.h3cont.safetensors"
    corrupt.write_bytes(b"\xff\xff\xff\xff\x00\x00\x00\x00not_json")

    report = reaper.scan_outputs([tmp_path])
    assert report.scanned_latents == 5
    assert report.valid_latents == 2

    flagged = {rec.path.name: rec.kind for rec in report.orphans}
    assert flagged == {
        "deleted_clip.h3cont.safetensors": "orphan_latent",
        "deleted_full.h3full.safetensors": "orphan_latent",
        "corrupt.h3cont.safetensors": "corrupt_latent",
    }


def test_reaper_broken_and_orphan_json_sidecars(tmp_path: Path):
    # Valid paired sidecar
    (tmp_path / "good.mp4").write_bytes(make_mp4_bytes("good\nSteps: 8, H3 Frames: 39"))
    (tmp_path / "good.json").write_text(
        json.dumps({"prompt": "good", "frames": 39, "seed": 7, "width": 832, "height": 480}),
        encoding="utf-8",
    )

    # Orphan H3 sidecar (missing mp4)
    (tmp_path / "orphan_sc.json").write_text(
        json.dumps({"prompt": "missing video", "frames": 56, "seed": 8, "include_audio": True}),
        encoding="utf-8",
    )

    # Corrupt JSON
    (tmp_path / "broken.json").write_text("{invalid json", encoding="utf-8")

    # Unrelated non-H3 JSON config file must NOT be flagged
    (tmp_path / "model_profiles.json").write_text(json.dumps({"profiles": ["h3"]}), encoding="utf-8")

    report = reaper.scan_outputs([tmp_path])
    flagged = {rec.path.name: rec.kind for rec in report.orphans}
    assert flagged == {
        "orphan_sc.json": "orphan_json",
        "broken.json": "corrupt_json",
    }


def test_reaper_windows_style_paths(tmp_path: Path):
    sub = tmp_path / "txt2img-videos"
    sub.mkdir()
    existing_mp4 = sub / "00001-42.mp4"
    existing_mp4.write_bytes(make_mp4_bytes("win clip\nSteps: 8, H3 Frames: 56"))

    # Windows absolute path pointing to relocated file inside scan root -> preserved!
    (sub / "win_abs_valid.h3cont.safetensors").write_bytes(
        make_safetensors_bytes(
            _h3_meta(previous_video=r"C:\ForgeNeo\outputs\txt2img-videos\00001-42.mp4")
        )
    )

    # Windows relative backslash path -> preserved!
    (tmp_path / "win_rel_valid.h3cont.safetensors").write_bytes(
        make_safetensors_bytes(_h3_meta(previous_video=r"txt2img-videos\00001-42.mp4"))
    )

    # Windows path pointing to missing file -> flagged!
    (sub / "win_missing.h3cont.safetensors").write_bytes(
        make_safetensors_bytes(_h3_meta(previous_video=r"D:\Outputs\deleted_video.mp4"))
    )

    # UNC network path -> blocked safely and flagged as orphan!
    (sub / "win_unc.h3cont.safetensors").write_bytes(
        make_safetensors_bytes(_h3_meta(previous_video=r"\\evil-host\share\00001-42.mp4"))
    )

    report = reaper.scan_outputs([tmp_path])
    flagged = {rec.path.name for rec in report.orphans}
    assert flagged == {"win_missing.h3cont.safetensors", "win_unc.h3cont.safetensors"}
    assert report.valid_latents == 2


def test_reaper_dry_run_safety_and_quarantine_undo_manifest(tmp_path: Path):
    scan_dir = tmp_path / "outputs"
    dir1 = scan_dir / "batch1"
    dir2 = scan_dir / "batch2"
    dir1.mkdir(parents=True)
    dir2.mkdir(parents=True)

    # Valid pair that must NEVER be touched
    valid_mp4 = dir1 / "keep.mp4"
    valid_lat = dir1 / "keep.h3cont.safetensors"
    valid_mp4.write_bytes(make_mp4_bytes("keep\nSteps: 8, H3 Frames: 39"))
    valid_lat.write_bytes(make_safetensors_bytes(_h3_meta(frames=39, seed=1)))

    # Two orphans in separate folders sharing the same filename (tests collision safety!)
    orphan1 = dir1 / "same_name.h3cont.safetensors"
    orphan2 = dir2 / "same_name.h3cont.safetensors"
    orphan_json = dir2 / "dangling.json"
    b1 = make_safetensors_bytes(_h3_meta(frames=56, seed=101))
    b2 = make_safetensors_bytes(_h3_meta(frames=73, seed=202))
    b3 = json.dumps({"prompt": "dangling", "frames": 56, "seed": 303}).encode("utf-8")
    orphan1.write_bytes(b1)
    orphan2.write_bytes(b2)
    orphan_json.write_bytes(b3)

    # 1. Default DRY-RUN must leave EVERY file untouched
    rc = reaper.main([str(scan_dir)])
    assert rc == 0
    assert valid_lat.is_file()
    assert orphan1.is_file()
    assert orphan2.is_file()
    assert orphan_json.is_file()

    # 2. Explicit --quarantine moves ONLY orphans and writes manifest + undo script
    qdir = tmp_path / "quarantine"
    rc = reaper.main([str(scan_dir), "--quarantine", str(qdir)])
    assert rc == 0
    assert valid_mp4.is_file()
    assert valid_lat.is_file()
    assert not orphan1.exists()
    assert not orphan2.exists()
    assert not orphan_json.exists()

    manifest_path = qdir / "quarantine_manifest.json"
    undo_script = qdir / "undo_quarantine.py"
    assert manifest_path.is_file()
    assert undo_script.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema"] == "h3_orphan_quarantine_v1"
    assert len(manifest["entries"]) == 3

    # 3. Running generated undo_quarantine.py --dry-run does not move files yet
    dry = subprocess.run([sys.executable, str(undo_script), "--dry-run"], capture_output=True, text=True, check=True)
    assert "[DRY-RUN]" in dry.stdout
    assert not orphan1.exists()

    # 4. Running generated undo_quarantine.py restores every single file with exact bytes
    res = subprocess.run([sys.executable, str(undo_script)], capture_output=True, text=True, check=True)
    assert "[RESTORED]" in res.stdout
    assert orphan1.read_bytes() == b1
    assert orphan2.read_bytes() == b2
    assert orphan_json.read_bytes() == b3


def test_reaper_find_dupes_partial_and_full_sha256(tmp_path: Path):
    # Create files > 3 * 64 KiB so partial hash only inspects head/mid/tail and full hash disambiguates!
    size = 300 * 1024
    base_data = bytearray(b"A" * size)
    # Identical pair
    f1 = tmp_path / "lora_a.safetensors"
    f2 = tmp_path / "sub" / "lora_a_copy.safetensors"
    f2.parent.mkdir()
    f1.write_bytes(base_data)
    f2.write_bytes(base_data)

    # Same size, identical head/mid/tail 64 KiB, but 1 byte different at offset 80 KiB (between head & mid!)
    # Partial SHA-256 will collide, and full SHA-256 MUST reject it!
    diff_inner = bytearray(base_data)
    diff_inner[80 * 1024] = ord("Z")
    f3 = tmp_path / "lora_same_size_diff_inner.safetensors"
    f3.write_bytes(diff_inner)

    # Unique size file (skipped immediately without hashing)
    (tmp_path / "unique.safetensors").write_bytes(b"X" * 1024)

    groups = reaper.find_duplicates([tmp_path])
    assert len(groups) == 1
    assert groups[0].size_bytes == size
    assert groups[0].reclaimable_bytes == size
    assert {p.name for p in groups[0].paths} == {"lora_a.safetensors", "lora_a_copy.safetensors"}


def test_reaper_gallery_xss_escaping_redact_and_playwright_filters(tmp_path: Path):
    xss_payload = '</script><script>window.__xss_hit=1</script><img src=x onerror="window.__xss_hit=2">'
    secret_prompt = f"top secret prompt {xss_payload} <lora:cyberpunk_v2:0.9>"

    mp4_a = tmp_path / "clip_a.mp4"
    mp4_a.write_bytes(make_mp4_bytes(f"{secret_prompt}\nSteps: 10, Seed: 777, Size: 1024x576, H3 Frames: 56"))
    (tmp_path / "clip_a.json").write_text(
        json.dumps({
            "prompt": secret_prompt,
            "negative_prompt": f"bad {xss_payload}",
            "seed": 777,
            "width": 1024,
            "height": 576,
            "frames": 56,
            "fps": 24,
            "include_audio": True,
        }),
        encoding="utf-8",
    )
    (tmp_path / "clip_a.h3full.safetensors").write_bytes(
        make_safetensors_bytes(_h3_meta(frames=56, width=1024, height=576, seed=777, is_full=True))
    )

    mp4_b = tmp_path / "clip_b.mp4"
    mp4_b.write_bytes(make_mp4_bytes("ocean waves <lora:water_fx:0.7>\nSteps: 8, Seed: 888, Size: 832x480, H3 Frames: 39"))

    gallery_normal = tmp_path / "gallery.html"
    gallery_redacted = tmp_path / "gallery_redacted.html"

    assert reaper.main([str(tmp_path), "--gallery", str(gallery_normal)]) == 0
    assert reaper.main([str(tmp_path), "--gallery", str(gallery_redacted), "--redact-prompts"]) == 0

    raw_normal = gallery_normal.read_text(encoding="utf-8")
    raw_redacted = gallery_redacted.read_text(encoding="utf-8")

    # Verify strict CSP and no raw script breakout
    assert 'http-equiv="Content-Security-Policy"' in raw_normal
    assert "</script><script>" not in raw_normal
    assert "<img src=x onerror=" not in raw_normal

    # Verify --redact-prompts strips prompt text completely
    assert "top secret prompt" not in raw_redacted
    assert "[REDACTED]" in raw_redacted
    assert "Prompts Redacted" in raw_redacted

    # Verify gallery renders cleanly & interactively in headless Chromium with ZERO XSS execution
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        console_errors: list[str] = []
        page_errors: list[str] = []
        network_reqs: list[str] = []
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.on("request", lambda req: network_reqs.append(req.url) if req.url.startswith(("http://", "https://")) else None)

        page.goto(gallery_normal.resolve().as_uri(), wait_until="load")
        assert page.evaluate("window.__xss_hit") is None
        assert console_errors == []
        assert page_errors == []
        assert network_reqs == []

        # Both clips rendered
        assert page.locator(".card").count() == 2
        # XSS payload must appear strictly as literal escaped text inside prompt-box
        assert "<script>window.__xss_hit=1</script>" in page.locator(".prompt-box").first.text_content()

        # Filter by LoRA
        page.select_option("#filterLora", "<lora:cyberpunk_v2:0.9>")
        assert page.locator(".card").count() == 1
        assert "clip_a.mp4" in page.locator(".card-title").first.text_content()

        # Reset LoRA, filter by latent=none
        page.select_option("#filterLora", "")
        page.select_option("#filterLatent", "none")
        assert page.locator(".card").count() == 1
        assert "clip_b.mp4" in page.locator(".card-title").first.text_content()

        # Filter by seed
        page.select_option("#filterLatent", "all")
        page.fill("#filterSeed", "777")
        assert page.locator(".card").count() == 1

        browser.close()


# ---------------------------------------------------------------------------
# PART 2: tools/h3-media-lab.html headless Python Playwright tests
# ---------------------------------------------------------------------------

EXPECTED_CSP = (
    "default-src 'none'; "
    "script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; "
    "img-src blob: data:; "
    "media-src blob:; "
    "connect-src 'none';"
)


@pytest.fixture(scope="module")
def playwright_browser():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        yield browser
        browser.close()


def _open_media_lab(browser):
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    console_errors: list[str] = []
    page_errors: list[str] = []
    external_requests: list[str] = []

    page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: page_errors.append(str(e)))
    page.on(
        "request",
        lambda r: external_requests.append(r.url) if r.url.startswith(("http://", "https://")) else None,
    )
    page.goto(MEDIA_LAB_PATH.resolve().as_uri(), wait_until="load")
    return page, console_errors, page_errors, external_requests


def test_media_lab_csp_lock_and_zero_errors(playwright_browser):
    page, console_errors, page_errors, external_requests = _open_media_lab(playwright_browser)
    try:
        csp = page.locator('meta[http-equiv="Content-Security-Policy"]').get_attribute("content")
        assert csp == EXPECTED_CSP
        assert console_errors == []
        assert page_errors == []
        assert external_requests == []
        assert page.evaluate("typeof window.H3MediaLab === 'object'") is True
    finally:
        page.close()


def test_media_lab_binary_parsers_and_side_by_side_diff(playwright_browser, tmp_path: Path):
    page, console_errors, page_errors, external_requests = _open_media_lab(playwright_browser)
    try:
        # 1. Synthetic .h3cont.safetensors (Slot A) vs .h3full.safetensors (Slot B)
        #    Give Slot A a 1 MiB dummy tensor tail to prove header-only file.slice (< 2 KiB read)!
        cont_path = tmp_path / "shotA.h3cont.safetensors"
        cont_path.write_bytes(
            make_safetensors_bytes(
                _h3_meta(
                    frames=56,
                    width=1024,
                    height=576,
                    seed=1001,
                    direction="Forward",
                    has_audio=True,
                    window_specs=[
                        {
                            "start_lat": 0,
                            "end_lat": 17,
                            "frames": 56,
                            "overlap_frames": 0,
                            "prompt": "<lora:neon_fox:0.8> cyberpunk fox running in rain",
                            "seed": 1001,
                        }
                    ],
                ),
                tensors={
                    "video_latent": ("F32", [1, 24, 17, 36, 64], 512),
                    "audio_latent": ("F32", [1, 32, 2, 93], 256),
                },
                pad_payload_bytes=1024 * 1024,
            )
        )

        full_path = tmp_path / "shotB.h3full.safetensors"
        full_path.write_bytes(
            make_safetensors_bytes(
                _h3_meta(
                    frames=107,
                    total_frames=107,
                    width=1280,
                    height=720,
                    seed=2002,
                    direction="Bridge",
                    is_full=True,
                    has_audio=False,
                    window_specs=[
                        {
                            "start_lat": 0,
                            "end_lat": 17,
                            "frames": 56,
                            "overlap_frames": 0,
                            "prompt": "<lora:neon_fox:0.8> <lora:bridge_smooth:0.6> cyberpunk fox leaping",
                            "seed": 2002,
                        },
                        {
                            "start_lat": 17,
                            "end_lat": 32,
                            "frames": 51,
                            "overlap_frames": 22,
                            "prompt": "<lora:bridge_smooth:0.6> landing softly on neon roof",
                            "seed": 2003,
                        },
                    ],
                ),
                tensors={"video_latent": ("F32", [1, 24, 32, 45, 80], 512)},
            )
        )

        page.set_input_files("#fileInputA", str(cont_path))
        page.set_input_files("#fileInputB", str(full_path))
        page.wait_for_function(
            "() => Boolean(window.H3MediaLab.state.slots.A.meta && window.H3MediaLab.state.slots.B.meta)"
        )

        meta_a = page.evaluate("window.H3MediaLab.state.slots.A.meta")
        meta_b = page.evaluate("window.H3MediaLab.state.slots.B.meta")

        # Verify header-only slice read (did NOT read the 1 MiB payload!)
        assert meta_a["fileSize"] > 1024 * 1024
        assert meta_a["bytesRead"] < 4096
        assert meta_a["frames"] == 56
        assert meta_a["width"] == 1024
        assert meta_a["height"] == 576
        assert meta_a["direction"] == "Forward"
        assert meta_a["hasAudio"] is True
        assert meta_a["loras"] == ["<lora:neon_fox:0.8>"]

        assert meta_b["frames"] == 107
        assert meta_b["width"] == 1280
        assert meta_b["height"] == 720
        assert meta_b["direction"] == "Bridge"
        assert meta_b["hasAudio"] is False
        assert len(meta_b["windowSpecs"]) == 2
        assert "<lora:bridge_smooth:0.6>" in meta_b["loras"]

        # Verify Parameter Diff table highlights differences
        diff_rows = page.locator("#diffTableBody tr.is-diff").count()
        assert diff_rows >= 6
        assert "diffs" in page.locator("#diffCountBadge").text_content()

        # Verify "Diffs only" checkbox filters table to only diff rows
        total_rows_before = page.locator("#diffTableBody tr").count()
        page.check("#chkDiffOnly")
        total_rows_after = page.locator("#diffTableBody tr").count()
        assert total_rows_after == diff_rows
        assert total_rows_after < total_rows_before
        page.uncheck("#chkDiffOnly")

        # 2. Synthetic MP4 with moov/udta/meta/ilst/©cmt (Slot A) vs .json sidecar with XSS text (Slot B)
        page.click("#btnClearA")
        page.click("#btnClearB")

        mp4_info = (
            "golden hour drone shot <lora:film_grain:0.5>\n"
            "Negative prompt: blurry, watermark\n"
            "Steps: 12, Sampler: Euler, Schedule type: Simple, CFG scale: 1.5, Seed: 4242, "
            "Size: 1024x576, H3 Frames: 73, H3 FPS: 24, H3 Audio: True, H3 Output: Video"
        )
        mp4_path = tmp_path / "drone.mp4"
        mp4_path.write_bytes(make_mp4_bytes(mp4_info, mdat_size=256 * 1024, moov_after_mdat=True))

        json_path = tmp_path / "drone_alt.json"
        json_path.write_text(
            json.dumps({
                "prompt": 'golden hour drone shot <img src=x onerror="window.__lab_xss=1">',
                "negative_prompt": "blurry",
                "steps": 8,
                "sampler": "Euler",
                "scheduler": "Simple",
                "cfg": 1.0,
                "seed": 9999,
                "width": 1024,
                "height": 576,
                "frames": 73,
                "fps": 24,
                "include_audio": False,
            }),
            encoding="utf-8",
        )

        page.set_input_files("#fileInputA", str(mp4_path))
        page.set_input_files("#fileInputB", str(json_path))
        page.wait_for_function(
            "() => Boolean(window.H3MediaLab.state.slots.A.meta && window.H3MediaLab.state.slots.B.meta)"
        )

        mp4_meta = page.evaluate("window.H3MediaLab.state.slots.A.meta")
        json_meta = page.evaluate("window.H3MediaLab.state.slots.B.meta")
        # Verify MP4 skipped the 256 KiB mdat payload
        assert mp4_meta["bytesRead"] < 4096
        assert mp4_meta["seed"] == 4242
        assert mp4_meta["frames"] == 73
        assert mp4_meta["steps"] == "12"
        assert mp4_meta["loras"] == ["<lora:film_grain:0.5>"]

        assert json_meta["seed"] == 9999
        assert json_meta["hasAudio"] is False
        assert page.evaluate("window.__lab_xss") is None

        # 3. Real PNG with tEXt parameters (Slot A) vs PNG with iTXt parameters (Slot B)
        page.click("#btnClearA")
        page.click("#btnClearB")

        png_a = tmp_path / "still_a.png"
        png_a.write_bytes(
            make_png_bytes(
                24,
                16,
                rgb=(30, 140, 250),
                text_chunks={
                    "parameters": "cat in space\nNegative prompt: lowres\nSteps: 10, Seed: 111, Size: 24x16"
                },
            )
        )
        png_b = tmp_path / "still_b.png"
        png_b.write_bytes(
            make_png_bytes(
                24,
                16,
                rgb=(250, 120, 40),
                itxt_chunks={
                    "parameters": "cat in café 日本語\nNegative prompt: lowres\nSteps: 14, Seed: 222, Size: 24x16"
                },
            )
        )

        page.set_input_files("#fileInputA", str(png_a))
        page.set_input_files("#fileInputB", str(png_b))
        page.wait_for_function(
            "() => Boolean(window.H3MediaLab.state.slots.A.meta && window.H3MediaLab.state.slots.B.meta)"
        )

        pmeta_a = page.evaluate("window.H3MediaLab.state.slots.A.meta")
        pmeta_b = page.evaluate("window.H3MediaLab.state.slots.B.meta")
        assert pmeta_a["sourceType"] == "PNG (tEXt/iTXt)"
        assert pmeta_a["width"] == 24 and pmeta_a["height"] == 16
        assert pmeta_a["seed"] == 111
        assert pmeta_a["prompt"] == "cat in space"

        assert pmeta_b["width"] == 24 and pmeta_b["height"] == 16
        assert pmeta_b["seed"] == 222
        assert "café 日本語" in pmeta_b["prompt"]

        assert console_errors == []
        assert page_errors == []
        assert external_requests == []
    finally:
        page.close()


def test_media_lab_17k_plus_5_calculator_controls_and_frame_export(playwright_browser, tmp_path: Path):
    page, console_errors, page_errors, external_requests = _open_media_lab(playwright_browser)
    try:
        # 1. Verify 17k+5 calculator math & interactive salvage chips
        page.fill("#calcTotalFrames", "107")
        page.fill("#calcTargetFrame", "64")

        summary = page.locator("#calcSummary").text_content()
        assert "32 video latents" in summary
        assert "Safe trim <= : 56f (17L" in summary
        assert "Next grid >= : 73f (22L" in summary

        chip_frames = page.evaluate(
            "Array.from(document.querySelectorAll('#calcTrimChips .trim-chip')).map(b => Number(b.dataset.trimFrames))"
        )
        assert chip_frames == [22, 39, 56, 73, 90]

        # 2. Verify scrubber renders 17k+5 tick marks and clicking tick 56 seeks to frame 56
        ticks = page.evaluate(
            "Array.from(document.querySelectorAll('#scrubberTicks .h3-tick')).map(t => Number(t.dataset.frame24))"
        )
        assert ticks[:6] == [5, 22, 39, 56, 73, 90]
        page.locator('#scrubberTicks .h3-tick[data-frame24="56"]').click()
        assert page.locator("#curFrameLabel").text_content() == "56"
        assert "17k+5 EXACT (17L)" in page.locator("#gridAlignBadge").text_content()

        # 3. Verify frame stepping (`.` / `,`), wipe slider toggle (`W`), audio solo (`B`/`M`), Loop Seam (`L`)
        page.keyboard.press(".")
        assert page.locator("#curFrameLabel").text_content() == "57"
        page.keyboard.press(",")
        assert page.locator("#curFrameLabel").text_content() == "56"

        page.keyboard.press("w")
        assert page.evaluate("window.H3MediaLab.state.viewMode") == "wipe"
        assert "visible" in (page.locator("#wipeDivider").get_attribute("class") or "")

        page.keyboard.press("b")
        assert page.locator("#audioStatusPill").text_content() == "Solo B"
        page.keyboard.press("m")
        assert page.locator("#audioStatusPill").text_content() == "Muted"

        page.keyboard.press("l")
        assert page.evaluate("window.H3MediaLab.state.loopSeam") is True
        assert "ON" in page.locator("#btnLoopSeam").text_content()

        # 4. Load real PNGs into Slot A & Slot B and test 1-click Export Exact Current Frame as PNG
        png_a = tmp_path / "export_a.png"
        png_b = tmp_path / "export_b.png"
        png_a.write_bytes(make_png_bytes(32, 20, rgb=(20, 200, 120)))
        png_b.write_bytes(make_png_bytes(32, 20, rgb=(220, 80, 40)))

        page.set_input_files("#fileInputA", str(png_a))
        page.set_input_files("#fileInputB", str(png_b))
        page.wait_for_function(
            "() => document.getElementById('imgA').naturalWidth === 32 && document.getElementById('imgB').naturalWidth === 32"
        )

        # Export Slot A native-resolution PNG
        page.select_option("#selExportSlot", "A")
        page.click("#btnExportFrame")
        page.wait_for_function("() => window.H3MediaLab.state.lastExport !== null")

        exported = page.evaluate("window.H3MediaLab.state.lastExport")
        assert exported["width"] == 32
        assert exported["height"] == 20
        assert exported["frame"] == 56
        assert exported["filename"] == "export_a_f0056_32x20.png"
        assert exported["dataUrl"].startswith("data:image/png;base64,")
        raw_png = base64.b64decode(exported["dataUrl"].split(",", 1)[1])
        assert raw_png[:8] == b"\x89PNG\r\n\x1a\n"
        # Verify IHDR width/height inside exported PNG binary
        w_out, h_out = struct.unpack(">II", raw_png[16:24])
        assert (w_out, h_out) == (32, 20)
        assert page.locator("#exportStatusPill").text_content() == "Exported PNG"

        # Export Wipe composite PNG
        page.select_option("#selExportSlot", "WIPE")
        page.click("#btnExportFrame")
        page.wait_for_function(
            "() => Boolean(window.H3MediaLab.state.lastExport && window.H3MediaLab.state.lastExport.filename.startsWith('h3_wipe_compare'))"
        )
        wipe_export = page.evaluate("window.H3MediaLab.state.lastExport")
        assert wipe_export["width"] == 32
        assert wipe_export["height"] == 20

        assert console_errors == []
        assert page_errors == []
        assert external_requests == []
    finally:
        page.close()


# ---------------------------------------------------------------------------
# PART 3: Adversarial audit regression tests
# ---------------------------------------------------------------------------

def test_reaper_preserves_json_arrays_upscaled_stitched_and_bridge_end_video(tmp_path: Path):
    # 1. Valid non-H3 JSON array file must NOT be flagged as corrupt_json
    styles_json = tmp_path / "styles_list.json"
    styles_json.write_text(json.dumps([{"name": "cinematic"}, {"name": "anime"}]), encoding="utf-8")

    # 2. Valid -upscaled, -stitched, and -stitched-upscaled companion MP4 variants
    (tmp_path / "shot1-upscaled.mp4").write_bytes(make_mp4_bytes("shot1\nSteps: 8, H3 Frames: 56"))
    (tmp_path / "shot1.h3cont.safetensors").write_bytes(make_safetensors_bytes(_h3_meta(frames=56, seed=1)))

    (tmp_path / "shot2-stitched.mp4").write_bytes(make_mp4_bytes("shot2\nSteps: 8, H3 Frames: 107"))
    (tmp_path / "shot2.h3full.safetensors").write_bytes(
        make_safetensors_bytes(_h3_meta(frames=107, seed=2, is_full=True))
    )

    (tmp_path / "shot3-stitched-upscaled.mp4").write_bytes(make_mp4_bytes("shot3\nSteps: 8, H3 Frames: 107"))
    (tmp_path / "shot3-stitched.h3full.safetensors").write_bytes(
        make_safetensors_bytes(_h3_meta(frames=107, seed=3, is_full=True))
    )

    # 3. Bridge JSON sidecar referencing existing end_video (no sibling mp4, empty previous_video)
    end_mp4 = tmp_path / "target_end.mp4"
    end_mp4.write_bytes(make_mp4_bytes("end clip\nSteps: 8, H3 Frames: 56"))
    bridge_json = tmp_path / "bridge_only.json"
    bridge_json.write_text(
        json.dumps({
            "prompt": "bridge transition",
            "frames": 56,
            "seed": 44,
            "direction": "Bridge",
            "previous_video": "",
            "end_video": str(end_mp4),
        }),
        encoding="utf-8",
    )

    # 4. Bridge JSON sidecar whose end_video is ALSO missing -> should still be flagged as orphan_json
    orphan_bridge = tmp_path / "orphan_bridge.json"
    orphan_bridge.write_text(
        json.dumps({
            "prompt": "orphan bridge",
            "frames": 56,
            "seed": 45,
            "direction": "Bridge",
            "previous_video": "",
            "end_video": str(tmp_path / "missing_end.mp4"),
        }),
        encoding="utf-8",
    )

    report = reaper.scan_outputs([tmp_path])
    flagged = {rec.path.name: rec.kind for rec in report.orphans}
    assert flagged == {"orphan_bridge.json": "orphan_json"}
    assert report.valid_latents == 3


def test_media_lab_corrupt_compressed_itxt_safetensors_roots_and_rapid_reload(
    playwright_browser, tmp_path: Path
):
    page, console_errors, page_errors, external_requests = _open_media_lab(playwright_browser)
    try:
        # 1. Corrupt compressed PNG iTXt payload (invalid zlib bytes) must NOT trigger pageerror
        sig = b"\x89PNG\r\n\x1a\n"
        ihdr = _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0))
        bad_itxt = _png_chunk(
            b"iTXt",
            b"parameters\x00\x01\x00\x00\x00\xde\xad\xbe\xef\x00\x01\x02",
        )
        idat = _png_chunk(b"IDAT", zlib.compress((b"\x00" + b"\x10\x20\x30" * 8) * 8))
        iend = _png_chunk(b"IEND", b"")
        corrupt_png = tmp_path / "corrupt_itxt.png"
        corrupt_png.write_bytes(sig + ihdr + bad_itxt + idat + iend)

        page.set_input_files("#fileInputA", str(corrupt_png))
        page.wait_for_function("() => window.H3MediaLab.state.slots.A.meta !== null")
        assert page.evaluate("window.H3MediaLab.state.slots.A.meta.width") == 8

        # Rapid reload onto same slot to verify detach-before-revoke produces zero console errors
        png_ok = tmp_path / "ok_reload.png"
        png_ok.write_bytes(make_png_bytes(16, 12, rgb=(10, 200, 100)))
        for _ in range(3):
            page.set_input_files("#fileInputA", str(png_ok))
            page.wait_for_function("() => window.H3MediaLab.state.slots.A.meta?.fileName === 'ok_reload.png'")

        # 2. Safetensors with array JSON root `[]` and `null` root must reject cleanly without pageerror
        arr_st = tmp_path / "arr_root.h3cont.safetensors"
        arr_hdr = b"[1,2,3]"
        arr_st.write_bytes(struct.pack("<Q", len(arr_hdr)) + arr_hdr + b"\x00" * 16)

        null_st = tmp_path / "null_root.h3cont.safetensors"
        null_hdr = b"null"
        null_st.write_bytes(struct.pack("<Q", len(null_hdr)) + null_hdr + b"\x00" * 16)

        arr_meta_st = tmp_path / "arr_meta.h3cont.safetensors"
        arr_meta_hdr = json.dumps({"__metadata__": ["not", "a", "dict"]}).encode("utf-8")
        arr_meta_st.write_bytes(struct.pack("<Q", len(arr_meta_hdr)) + arr_meta_hdr + b"\x00" * 16)

        page.click("#btnClearA")
        page.click("#btnClearB")

        page.set_input_files("#fileInputA", str(arr_st))
        page.wait_for_function("() => window.H3MediaLab.state.slots.A.meta?.fileName === 'arr_root.h3cont.safetensors'")
        assert page.evaluate("window.H3MediaLab.state.slots.A.meta.sourceType") == "Parse Error"

        page.set_input_files("#fileInputB", str(null_st))
        page.wait_for_function("() => window.H3MediaLab.state.slots.B.meta?.fileName === 'null_root.h3cont.safetensors'")
        assert page.evaluate("window.H3MediaLab.state.slots.B.meta.sourceType") == "Parse Error"

        page.click("#btnClearA")
        page.set_input_files("#fileInputA", str(arr_meta_st))
        page.wait_for_function("() => window.H3MediaLab.state.slots.A.meta?.fileName === 'arr_meta.h3cont.safetensors'")
        assert page.evaluate("window.H3MediaLab.state.slots.A.meta.sourceType") == "h3cont.safetensors"

        assert console_errors == []
        assert page_errors == []
        assert external_requests == []
    finally:
        page.close()


def test_media_lab_loop_seam_ended_resume_seam_slot_b_and_audiocontext_cleanup(
    playwright_browser, tmp_path: Path
):
    page, console_errors, page_errors, external_requests = _open_media_lab(playwright_browser)
    try:
        # 1. Verify Loop Seam Tester uses seamSlot="B" as sync master, ignores secondary ended,
        #    and resumes playback (calls .play()) after EOF wrap while state.playing is true.
        result = page.evaluate(
            """() => {
                const lab = window.H3MediaLab;
                const vA = document.getElementById("videoA");
                const vB = document.getElementById("videoB");

                lab.state.slots.A.mediaKind = "video";
                lab.state.slots.B.mediaKind = "video";
                lab.state.slots.A.duration = 4.0;
                lab.state.slots.B.duration = 6.0;

                let pausedA = false;
                let pausedB = false;
                let timeA = 3.9;
                let timeB = 5.95;
                let playCallsA = 0;
                let playCallsB = 0;

                Object.defineProperty(vA, "duration", { configurable: true, get: () => 4.0 });
                Object.defineProperty(vB, "duration", { configurable: true, get: () => 6.0 });
                Object.defineProperty(vA, "paused", { configurable: true, get: () => pausedA });
                Object.defineProperty(vB, "paused", { configurable: true, get: () => pausedB });
                Object.defineProperty(vA, "currentTime", { configurable: true, get: () => timeA, set: (v) => { timeA = v; } });
                Object.defineProperty(vB, "currentTime", { configurable: true, get: () => timeB, set: (v) => { timeB = v; } });
                vA.play = () => { playCallsA += 1; pausedA = false; return Promise.resolve(); };
                vB.play = () => { playCallsB += 1; pausedB = false; return Promise.resolve(); };
                vA.pause = () => { pausedA = true; };
                vB.pause = () => { pausedB = true; };

                // Enable Loop Seam on Slot B
                lab.setLoopSeam(true);
                const sel = document.getElementById("selSeamSlot");
                sel.value = "B";
                sel.dispatchEvent(new Event("change"));
                lab.state.playing = true;

                const masterIsB = lab.getSyncMasterVideo() === vB;

                // Secondary video (A) ends first -> must NOT wrap or stop playback!
                pausedA = true;
                vA.dispatchEvent(new Event("ended"));
                const timeBAfterSecondaryEnd = timeB;
                const playingAfterSecondaryEnd = lab.state.playing;

                // Master video (B) reaches EOF and browser pauses it before dispatching `ended`
                pausedB = true;
                timeB = 6.0;
                vB.dispatchEvent(new Event("ended"));

                return {
                    masterIsB,
                    timeBAfterSecondaryEnd,
                    playingAfterSecondaryEnd,
                    wrappedTimeB: timeB,
                    wrappedTimeA: timeA,
                    resumedB: !pausedB,
                    resumedA: !pausedA,
                    playCallsB,
                    playCallsA,
                    stillPlaying: lab.state.playing,
                    seamPhase: lab.state.seamPhase,
                };
            }"""
        )

        assert result["masterIsB"] is True
        assert result["timeBAfterSecondaryEnd"] == 5.95
        assert result["playingAfterSecondaryEnd"] is True
        assert result["wrappedTimeB"] == 0
        assert result["wrappedTimeA"] == 0
        assert result["resumedB"] is True
        assert result["resumedA"] is True
        assert result["playCallsB"] >= 1
        assert result["stillPlaying"] is True
        assert result["seamPhase"] == "head"

        # 2. Verify AudioContext in decodeWaveformPeaks is closed in finally even when decodeAudioData rejects
        page.evaluate(
            """() => {
                window.__audioCtxStats = { created: 0, closed: 0 };
                const Orig = window.AudioContext;
                window.AudioContext = function MockAudioContext() {
                    window.__audioCtxStats.created += 1;
                    return {
                        decodeAudioData: () => Promise.reject(new Error("silent clip")),
                        close: () => {
                            window.__audioCtxStats.closed += 1;
                            return Promise.resolve();
                        },
                    };
                };
                window.__origAudioCtx = Orig;
            }"""
        )
        mp4_silent = tmp_path / "silent_clip.mp4"
        mp4_silent.write_bytes(make_mp4_bytes("silent\nSteps: 8, H3 Frames: 56"))
        page.set_input_files("#fileInputA", str(mp4_silent))
        page.wait_for_function(
            "() => window.__audioCtxStats.created >= 1 && window.__audioCtxStats.closed === window.__audioCtxStats.created"
        )
        stats = page.evaluate("window.__audioCtxStats")
        assert stats["created"] >= 1
        assert stats["closed"] == stats["created"]

        assert console_errors == []
        assert page_errors == []
        assert external_requests == []
    finally:
        page.close()


# ---------------------------------------------------------------------------
# PART 4: Track A UX backlog regression tests (A1-A14)
# ---------------------------------------------------------------------------

def test_reaper_a1_a2_a3_missing_root_nested_quarantine_and_undo_errors(tmp_path: Path, capsys):
    # A1: Nonexistent scan root exits 2 with stderr message (and file root also exits 2)
    missing = tmp_path / "does_not_exist"
    assert reaper.main([str(missing)]) == 2
    err = capsys.readouterr().err
    assert "does not exist" in err

    not_a_dir = tmp_path / "single.txt"
    not_a_dir.write_text("hi", encoding="utf-8")
    assert reaper.main([str(not_a_dir)]) == 2
    assert "not a directory" in capsys.readouterr().err

    # A2: Nested --quarantine dir inside scan root is pruned on subsequent dry-run
    scan_root = tmp_path / "outputs"
    scan_root.mkdir()
    (scan_root / "orphan.h3cont.safetensors").write_bytes(make_safetensors_bytes(_h3_meta(frames=56, seed=1)))
    nested_q = scan_root / "_quarantine"
    assert reaper.main([str(scan_root), "--quarantine", str(nested_q)]) == 0
    capsys.readouterr()

    assert (nested_q / "quarantine_manifest.json").is_file()
    report_after = reaper.scan_outputs([scan_root])
    assert report_after.orphans == []
    assert report_after.scanned_latents == 0

    # A3: --undo on empty/nonexistent/corrupt manifest exits 1 cleanly with no traceback
    empty_dir = tmp_path / "empty_q"
    empty_dir.mkdir()
    assert reaper.main(["--undo", str(empty_dir)]) == 1
    undo_err = capsys.readouterr().err
    assert "quarantine_manifest.json" in undo_err
    assert "undo_quarantine.py" in undo_err

    assert reaper.main(["--undo", str(tmp_path / "missing_q")]) == 1
    assert "quarantine_manifest.json" in capsys.readouterr().err

    bad_q = tmp_path / "bad_q"
    bad_q.mkdir()
    (bad_q / "quarantine_manifest.json").write_text("{bad json", encoding="utf-8")
    assert reaper.main(["--undo", str(bad_q)]) == 1
    assert "Invalid quarantine manifest" in capsys.readouterr().err

    # A3: --undo prints per-file skip reason when destination already exists
    (scan_root / "orphan.h3cont.safetensors").write_bytes(b"existing-conflict")
    assert reaper.main(["--undo", str(nested_q)]) == 0
    undo_out = capsys.readouterr().out
    assert "[SKIP] Destination exists (use --force to overwrite):" in undo_out
    assert "0 restored, 1 skipped." in undo_out


def test_reaper_a4_a5_a7_redact_loras_end_video_priority_mp4_dupes_and_bare_hint(tmp_path: Path, capsys):
    # A5: Bridge end_video sidecar must NOT overwrite target clip's own primary sidecar (either order)
    target_mp4 = tmp_path / "00021-bridge-end.mp4"
    target_mp4.write_bytes(make_mp4_bytes("real target\nSteps: 8, Seed: 111, H3 Frames: 56"))
    (tmp_path / "00021-bridge-end.json").write_text(
        json.dumps({"prompt": "real target prompt", "frames": 56, "seed": 111, "include_audio": True}),
        encoding="utf-8",
    )
    # Earlier filename referencing target_mp4 via end_video
    (tmp_path / "00001-bridge-early.json").write_text(
        json.dumps({"prompt": "bridge early", "frames": 56, "seed": 999, "end_video": str(target_mp4)}),
        encoding="utf-8",
    )
    # Later filename referencing target_mp4 via end_video
    (tmp_path / "00099-bridge-late.json").write_text(
        json.dumps({"prompt": "bridge late", "frames": 56, "seed": 888, "end_video": str(target_mp4)}),
        encoding="utf-8",
    )

    # A4: Redacted gallery must strip extracted <lora:...> tags from JSON, dropdown, and badges
    lora_mp4 = tmp_path / "00030-lora-clip.mp4"
    lora_mp4.write_bytes(make_mp4_bytes("neon alley <lora:secret_style:0.8>\nSteps: 10, Seed: 222, H3 Frames: 56"))

    # A7: Duplicate MP4 detected + bare .h3cont/.h3full hint + orphan/dupe overlap note
    dup_mp4 = tmp_path / "00040-lora-clip-copy.mp4"
    dup_mp4.write_bytes(lora_mp4.read_bytes())

    orphan_lat_bytes = make_safetensors_bytes(_h3_meta(frames=56, seed=333))
    (tmp_path / "orphan_a.h3cont.safetensors").write_bytes(orphan_lat_bytes)
    (tmp_path / "orphan_b.h3cont.safetensors").write_bytes(orphan_lat_bytes)

    gallery_redacted = tmp_path / "gallery_redacted.html"
    assert reaper.main([str(tmp_path), "--find-dupes", "--gallery", str(gallery_redacted), "--redact-prompts"]) == 0
    out = capsys.readouterr().out
    assert "00030-lora-clip.mp4" in out
    assert "00040-lora-clip-copy.mp4" in out
    assert "do not sum orphan and duplicate byte totals" in out

    raw_redacted = gallery_redacted.read_text(encoding="utf-8")
    assert "<lora:" not in raw_redacted.lower()
    assert "\\u003clora:" not in raw_redacted.lower()
    assert "secret_style" not in raw_redacted

    report = reaper.scan_outputs([tmp_path])
    target_item = next(it for it in report.gallery_items if it.name == "00021-bridge-end.mp4")
    assert target_item.prompt == "real target prompt"
    assert target_item.seed == 111
    assert report.orphans and {r.path.name for r in report.orphans} == {
        "orphan_a.h3cont.safetensors",
        "orphan_b.h3cont.safetensors",
    }

    # Bare .h3cont/.h3full hint when 0 properly suffixed latents exist
    bare_dir = tmp_path / "bare"
    bare_dir.mkdir()
    (bare_dir / "old_style.h3cont").write_bytes(b"dummy")
    assert reaper.main([str(bare_dir)]) == 0
    bare_out = capsys.readouterr().out
    assert "bare .h3cont/.h3full file(s)" in bare_out
    assert ".h3cont.safetensors" in bare_out


def test_reaper_a6_gallery_wrapping_sort_clear_and_copy_prompt(playwright_browser, tmp_path: Path):
    mp4_a = tmp_path / "alpha_very_long_filename_00001_neon_rain_extended_take.mp4"
    mp4_a.write_bytes(
        make_mp4_bytes(
            "prompt alpha line 1\nline 2 with extra details\nline 3 more context\nline 4 footer <lora:style_a:0.6>\nSteps: 8, Seed: 101, Size: 1024x576, H3 Frames: 56",
            mdat_size=4096,
        )
    )
    mp4_b = tmp_path / "beta.mp4"
    mp4_b.write_bytes(
        make_mp4_bytes("prompt beta\nSteps: 8, Seed: 202, Size: 832x480, H3 Frames: 107", mdat_size=512)
    )
    gallery_path = tmp_path / "gallery.html"
    gallery_redacted = tmp_path / "gallery_red.html"
    assert reaper.main([str(tmp_path), "--gallery", str(gallery_path)]) == 0
    assert reaper.main([str(tmp_path), "--gallery", str(gallery_redacted), "--redact-prompts"]) == 0

    page = playwright_browser.new_page(viewport={"width": 1280, "height": 800})
    try:
        console_errors: list[str] = []
        page_errors: list[str] = []
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: page_errors.append(str(e)))
        page.goto(gallery_path.resolve().as_uri(), wait_until="load")

        # Overflow wrap & nowrap tokens + flex-column margin-top auto aligns bottoms
        assert page.evaluate("getComputedStyle(document.querySelector('.card-path')).overflowWrap") == "anywhere"
        assert page.evaluate("getComputedStyle(document.querySelector('.card-path .nowrap')).whiteSpace") == "nowrap"
        assert page.evaluate("document.documentElement.scrollWidth <= 1280") is True
        kv_bottoms = page.evaluate(
            """() => Array.from(document.querySelectorAll('.kv-row')).map(el => Math.round(el.getBoundingClientRect().bottom))"""
        )
        assert len(kv_bottoms) == 2 and kv_bottoms[0] == kv_bottoms[1]
        margins = page.evaluate(
            """() => Array.from(document.querySelectorAll('.kv-row')).map(el => parseFloat(getComputedStyle(el).marginTop))"""
        )
        assert max(margins) > 0

        # Sort by most frames puts beta.mp4 (107f) first
        page.select_option("#sortBy", "frames_desc")
        first_title = page.locator(".card-title").first.text_content()
        assert first_title == "beta.mp4"

        # Sort by largest puts alpha (4096 mdat) first
        page.select_option("#sortBy", "size_desc")
        assert page.locator(".card-title").first.text_content() == mp4_a.name

        # Copy prompt button present when not redacted
        assert page.locator(".copy-prompt-btn").count() == 2
        page.locator(".copy-prompt-btn").first.click()
        assert page.locator(".copy-prompt-btn").first.text_content() == "Copied!"

        # Filter to empty state and reset via Clear filters button inside empty state
        page.fill("#filterQuery", "nonexistent_token_xyz")
        assert page.locator(".empty button").is_visible()
        page.locator(".empty button").click()
        assert page.locator(".card").count() == 2

        # Redacted gallery omits Copy prompt button and LoRA badges
        page.goto(gallery_redacted.resolve().as_uri(), wait_until="load")
        assert page.locator(".copy-prompt-btn").count() == 0
        assert page.locator("#filterLora option").count() == 1
        assert console_errors == []
        assert page_errors == []
    finally:
        page.close()


def test_media_lab_a8_a9_a10_layout_prewrap_and_seam_labels(playwright_browser, tmp_path: Path):
    page = playwright_browser.new_page(viewport={"width": 1280, "height": 800})
    try:
        console_errors: list[str] = []
        page_errors: list[str] = []
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: page_errors.append(str(e)))
        page.goto(MEDIA_LAB_PATH.resolve().as_uri(), wait_until="load")

        # A8: Load long-named MP4 + .h3full + .json into both slots at 1280x800 -> zero horizontal overflow
        long_a = tmp_path / "very_long_shot_alpha_2026_12_26_draft_960x576_24fps_take_00042.mp4"
        long_b = tmp_path / "very_long_shot_beta_2026_12_26_hires_1920x1152_48fps_take_00099.mp4"
        long_a.write_bytes(make_mp4_bytes("a\nSteps: 8, H3 Frames: 73, H3 FPS: 24, Size: 960x576"))
        long_b.write_bytes(make_mp4_bytes("b\nSteps: 8, H3 Frames: 192, H3 FPS: 48, Size: 1920x1152"))
        full_a = tmp_path / "alpha.h3full.safetensors"
        full_b = tmp_path / "beta.h3full.safetensors"
        full_a.write_bytes(make_safetensors_bytes(_h3_meta(frames=73, width=960, height=576, is_full=True)))
        full_b.write_bytes(make_safetensors_bytes(_h3_meta(frames=192, width=1920, height=1152, is_full=True)))
        js_b = tmp_path / "beta.json"
        js_b.write_text(json.dumps({"prompt": "b", "frames": 192, "fps": 48, "seed": 2}), encoding="utf-8")

        page.set_input_files("#fileInputA", [str(long_a), str(full_a)])
        page.set_input_files("#fileInputB", [str(long_b), str(full_b), str(js_b)])
        page.wait_for_function("() => Boolean(window.H3MediaLab.state.slots.A.meta && window.H3MediaLab.state.slots.B.meta)")

        scroll_w = page.evaluate("document.documentElement.scrollWidth")
        assert scroll_w <= 1280
        box_load_b = page.locator("#btnLoadB").bounding_box()
        box_clear_b = page.locator("#btnClearB").bounding_box()
        assert box_load_b is not None and box_load_b["x"] + box_load_b["width"] <= 1280
        assert box_clear_b is not None and box_clear_b["x"] + box_clear_b["width"] <= 1280

        # A9: pre-wrap on .calc-summary and .export-meta
        assert page.evaluate("getComputedStyle(document.getElementById('calcSummary')).whiteSpace") == "pre-wrap"
        assert page.evaluate("getComputedStyle(document.getElementById('exportMeta')).whiteSpace") == "pre-wrap"

        # A10: SEAM and HEAD labels on empty canvas do not overlap vertically
        calls = page.evaluate(
            """() => {
                const orig = CanvasRenderingContext2D.prototype.fillText;
                const log = [];
                CanvasRenderingContext2D.prototype.fillText = function(text, x, y) {
                    log.push({ text: String(text), x, y });
                    return orig.call(this, text, x, y);
                };
                window.H3MediaLab.clearSlot('A');
                window.H3MediaLab.clearSlot('B');
                CanvasRenderingContext2D.prototype.fillText = orig;
                return log;
            }"""
        )
        seam_lbl = next(c for c in calls if c["text"] == "SEAM")
        head_lbl = next(c for c in calls if c["text"].startswith("HEAD"))
        assert head_lbl["y"] - seam_lbl["y"] >= 12
        assert console_errors == []
        assert page_errors == []
    finally:
        page.close()


def test_media_lab_a11_a12_a13_a14_mismatch_fps_errors_diff_and_keys(playwright_browser, tmp_path: Path):
    page, console_errors, page_errors, external_requests = _open_media_lab(playwright_browser)
    try:
        # A12: Dropping unsupported .txt onto populated slot preserves slot.meta and shows inline error
        png_ok = tmp_path / "ref.png"
        png_ok.write_bytes(make_png_bytes(16, 12, rgb=(20, 120, 220)))
        bad_txt = tmp_path / "notes_not_media.txt"
        bad_txt.write_text("hello world", encoding="utf-8")

        page.set_input_files("#fileInputB", str(png_ok))
        page.wait_for_function("() => window.H3MediaLab.state.slots.B.meta?.fileName === 'ref.png'")
        page.set_input_files("#fileInputB", str(bad_txt))
        page.wait_for_function("() => document.getElementById('slotBError').classList.contains('visible')")
        assert page.evaluate("window.H3MediaLab.state.slots.B.meta.fileName") == "ref.png"
        assert "has-error" in (page.locator("#dropZoneB").get_attribute("class") or "")
        assert "Unsupported file type" in (page.locator("#slotBError").text_content() or "")

        # Corrupt JSON into cleared slot shows inline error AND stores Parse Error
        bad_json = tmp_path / "corrupt.json"
        bad_json.write_text("{broken", encoding="utf-8")
        page.click("#btnClearB")
        assert "has-error" not in (page.locator("#dropZoneB").get_attribute("class") or "")
        page.set_input_files("#fileInputB", str(bad_json))
        page.wait_for_function("() => document.getElementById('slotBError').classList.contains('visible')")
        assert page.evaluate("window.H3MediaLab.state.slots.B.meta.sourceType") == "Parse Error"

        # A13: Key alias deduplication & punctuation-insensitive token diff
        mp4_a = tmp_path / "cmp_a.mp4"
        mp4_a.write_bytes(
            make_mp4_bytes(
                "fox running\nNegative prompt: blur, smear, watermark\n"
                "Steps: 8, Seed: 10, Size: 960x576, H3 Frames: 73, H3 FPS: 24, "
                "H3 Continuation: Forward, H3 Video Hires: 2x, H3 Temporal Desmear: Soft"
            )
        )
        json_b = tmp_path / "cmp_b.json"
        json_b.write_text(
            json.dumps({
                "prompt": "fox leaping",
                "negative_prompt": "blur, smear watermark",
                "steps": 8,
                "seed": 20,
                "width": 1920,
                "height": 1152,
                "frames": 192,
                "fps": 48,
                "direction": "Bridge",
                "video_hires": "2x",
                "temporal_desmear": "Strong",
            }),
            encoding="utf-8",
        )
        page.click("#btnClearA")
        page.click("#btnClearB")
        page.set_input_files("#fileInputA", str(mp4_a))
        page.set_input_files("#fileInputB", str(json_b))
        page.wait_for_function("() => Boolean(window.H3MediaLab.state.slots.A.meta && window.H3MediaLab.state.slots.B.meta)")

        # A11: Loading Slot B (48fps) must NOT flip global state.fps when Slot A (24fps) is loaded
        assert page.evaluate("window.H3MediaLab.state.fps") == 24

        keys = page.evaluate("Array.from(document.querySelectorAll('#diffTableBody tr')).map(tr => tr.dataset.paramKey)")
        assert "Direction" in keys and "H3 Continuation" not in keys
        assert "Video Hires" in keys and "H3 Video Hires" not in keys
        assert "Temporal Desmear" in keys and "H3 Temporal Desmear" not in keys

        # Punctuation-insensitive token diff: "smear," vs "smear" must NOT be flagged changed
        neg_changed_tokens = page.evaluate(
            """() => {
                const row = document.querySelector('#diffTableBody tr[data-param-key="Negative Prompt"]');
                return Array.from(row.querySelectorAll('.diff-tok-changed, .diff-tok-added')).map(el => el.textContent);
            }"""
        )
        assert all("smear" not in t for t in neg_changed_tokens)

        # A11: Mismatched FPS/duration HUD frame math, sync master, and seam highlight placement
        mismatch = page.evaluate(
            """() => {
                const lab = window.H3MediaLab;
                const vA = document.getElementById("videoA");
                const vB = document.getElementById("videoB");
                lab.state.slots.A.mediaKind = "video";
                lab.state.slots.B.mediaKind = "video";
                lab.state.slots.A.duration = 3.05;
                lab.state.slots.B.duration = 4.00;
                lab.state.slots.A.meta.fps = 24;
                lab.state.slots.B.meta.fps = 48;
                lab.state.fps = 24;
                lab.state.totalFrames = 96; // 4.00s @ 24fps
                Object.defineProperty(vA, "duration", { configurable: true, get: () => 3.05 });
                Object.defineProperty(vB, "duration", { configurable: true, get: () => 4.00 });
                Object.defineProperty(vA, "currentTime", { configurable: true, get: () => 1.50, set: () => {} });
                Object.defineProperty(vB, "currentTime", { configurable: true, get: () => 1.50, set: () => {} });
                lab.setLoopSeam(false);
                const masterNonLoop = lab.getSyncMasterVideo() === vB;
                lab.setLoopSeam(true);
                const sel = document.getElementById("selSeamSlot");
                sel.value = "A";
                sel.dispatchEvent(new Event("change"));
                lab.seekToFrame(36); // 1.5s
                const hudA = document.getElementById("hudA").textContent;
                const hudB = document.getElementById("hudB").textContent;
                const tailLeft = document.getElementById("seamZoneTail").style.left;
                return { masterNonLoop, hudA, hudB, tailLeft };
            }"""
        )
        assert mismatch["masterNonLoop"] is True
        assert "F 0036" in mismatch["hudA"]
        assert "F 0072" in mismatch["hudB"]
        # Clip A tail starts at (3.05 - 1.50) / 4.00 = 38.75% (NOT 62.5%)
        assert mismatch["tailLeft"].startswith("38.75")

        # A14: ArrowLeft/ArrowRight, [ / ] 17k+5 jump, mute toggle, wipeDivider arrows, copy cut button, clear A pill reset
        page.evaluate("window.H3MediaLab.seekToFrame(40)")
        page.keyboard.press("ArrowRight")
        assert page.locator("#curFrameLabel").text_content() == "41"
        page.keyboard.press("ArrowLeft")
        assert page.locator("#curFrameLabel").text_content() == "40"
        page.keyboard.press("]")
        assert page.locator("#curFrameLabel").text_content() == "56"
        page.keyboard.press("[")
        assert page.locator("#curFrameLabel").text_content() == "39"

        # Mute toggle restores prior mode
        page.keyboard.press("b")
        assert page.locator("#audioStatusPill").text_content() == "Solo B"
        page.keyboard.press("m")
        assert page.locator("#audioStatusPill").text_content() == "Muted"
        page.keyboard.press("m")
        assert page.locator("#audioStatusPill").text_content() == "Solo B"

        # Wipe divider arrow keys adjust wipePct without stepping frames
        page.keyboard.press("w")
        frame_before = page.locator("#curFrameLabel").text_content()
        page.locator("#wipeDivider").focus()
        page.keyboard.press("ArrowRight")
        assert page.evaluate("window.H3MediaLab.state.wipePct") == 52
        assert page.locator("#curFrameLabel").text_content() == frame_before

        # Copy cut frame button
        page.click("#btnCopyCutFrames")
        assert page.evaluate("window.H3MediaLab.state.lastCopiedCutFrames") == "39"
        assert "Copied 39f!" in (page.locator("#btnCopyCutFrames").text_content() or "")

        # Clearing Slot A resets audioStatusPill when in Solo A
        page.keyboard.press("a")
        assert page.locator("#audioStatusPill").text_content() == "Solo A"
        page.click("#btnClearA")
        assert page.locator("#audioStatusPill").text_content() != "Solo A"

        assert console_errors == []
        assert page_errors == []
        assert external_requests == []
    finally:
        page.close()
