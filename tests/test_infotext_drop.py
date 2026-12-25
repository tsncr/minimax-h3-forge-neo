"""Unit tests for H3 MP4/JSON infotext extraction, JS drag-to-prompt reader, and paste-field helpers."""

import base64
import json
import shutil
import struct
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import forge_stubs

from forge_h3 import infotext, integration

ROOT = Path(__file__).resolve().parents[1]
JS_PATH = ROOT / "javascript" / "h3_drop_infotext.js"


def _box(box_type: bytes, payload: bytes, *, large: bool = False, open_ended: bool = False) -> bytes:
    if open_ended:
        return struct.pack(">I4s", 0, box_type) + payload
    if large:
        return struct.pack(">I4sQ", 1, box_type, 16 + len(payload)) + payload
    return struct.pack(">I4s", 8 + len(payload), box_type) + payload


def _ilst_item(item_type: bytes, text: str, *, utf16: bool = False) -> bytes:
    if utf16:
        data_payload = struct.pack(">II", 2, 0) + text.encode("utf-16-be")
    else:
        data_payload = struct.pack(">II", 1, 0) + text.encode("utf-8")
    return _box(item_type, _box(b"data", data_payload))


def _qt_cmt_box(text: str) -> bytes:
    raw = text.encode("utf-8")
    return _box(b"\xa9cmt", struct.pack(">HH", len(raw), 0) + raw)


def _make_mp4(
    comment: str | None = None,
    *,
    description: str | None = None,
    utf16: bool = False,
    raw_meta: bool = False,
    qt_direct: bool = False,
    moov_after_mdat: bool = False,
    large_moov: bool = False,
    open_ended_moov: bool = False,
) -> bytes:
    ftyp = _box(b"ftyp", b"isom\x00\x00\x02\x00isom")
    mdat = _box(b"mdat", b"\x00" * 64)
    udta_items = []
    if qt_direct and comment is not None:
        udta_items.append(_qt_cmt_box(comment))
    else:
        ilst_items = []
        if comment is not None:
            ilst_items.append(_ilst_item(b"\xa9cmt", comment, utf16=utf16))
        if description is not None:
            ilst_items.append(_ilst_item(b"\xa9des", description, utf16=utf16))
        if ilst_items:
            ilst = _box(b"ilst", b"".join(ilst_items))
            hdlr = _box(b"hdlr", b"\x00" * 24)
            meta_payload = (hdlr + ilst) if raw_meta else (b"\x00\x00\x00\x00" + hdlr + ilst)
            udta_items.append(_box(b"meta", meta_payload))
    udta = _box(b"udta", b"".join(udta_items))
    moov = _box(b"moov", udta, large=large_moov, open_ended=open_ended_moov)
    if moov_after_mdat:
        return ftyp + mdat + moov
    return ftyp + moov + mdat


SAMPLE_INFO = (
    "a neon fox leaps\n"
    "Negative prompt: blurry, ugly\n"
    "Steps: 8, Sampler: Euler, Schedule type: Simple, CFG scale: 1.0, Seed: 42, "
    "Size: 1024x576, H3 Frames: 124, H3 FPS: 24, H3 Audio: True, H3 Output: Video"
)


class Mp4CommentTests(unittest.TestCase):
    def test_standard_fullbox_utf8_and_utf16(self):
        self.assertEqual(infotext.read_mp4_comment(_make_mp4(SAMPLE_INFO)), SAMPLE_INFO)
        utf16_info = "café 日本語\nSteps: 8, H3 Frames: 39"
        self.assertEqual(infotext.read_mp4_comment(_make_mp4(utf16_info, utf16=True)), utf16_info)

    def test_raw_meta_non_faststart_large_and_open_ended(self):
        self.assertEqual(infotext.read_mp4_comment(_make_mp4(SAMPLE_INFO, raw_meta=True)), SAMPLE_INFO)
        self.assertEqual(infotext.read_mp4_comment(_make_mp4(SAMPLE_INFO, moov_after_mdat=True)), SAMPLE_INFO)
        self.assertEqual(infotext.read_mp4_comment(_make_mp4(SAMPLE_INFO, large_moov=True)), SAMPLE_INFO)
        self.assertEqual(infotext.read_mp4_comment(_make_mp4(SAMPLE_INFO, open_ended_moov=True)), SAMPLE_INFO)

    def test_description_and_quicktime_direct_fallbacks(self):
        self.assertEqual(infotext.read_mp4_comment(_make_mp4(None, description=SAMPLE_INFO)), SAMPLE_INFO)
        self.assertEqual(infotext.read_mp4_comment(_make_mp4("cmt", description="des")), "cmt")
        self.assertEqual(infotext.read_mp4_comment(_make_mp4(SAMPLE_INFO, qt_direct=True)), SAMPLE_INFO)

    def test_missing_corrupt_and_zero_size_boxes_do_not_crash(self):
        self.assertIsNone(infotext.read_mp4_comment(_make_mp4(None)))
        self.assertIsNone(infotext.read_mp4_comment(b""))
        self.assertIsNone(infotext.read_mp4_comment(b"\x00\x00\x00\x04ftyp"))
        self.assertIsNone(infotext.read_mp4_comment(b"\x00\x00\x00\x01moov\x00\x00"))
        self.assertIsNone(infotext.read_mp4_comment(b"\x00\x00\x00\x01moov" + b"\x00" * 8))
        # truncated moov
        full = _make_mp4(SAMPLE_INFO)
        self.assertIsNone(infotext.read_mp4_comment(full[:20]))


class JsonInfotextTests(unittest.TestCase):
    def test_prefers_embedded_infotext(self):
        raw = json.dumps({"prompt": "ignored", "infotext": SAMPLE_INFO}).encode("utf-8")
        self.assertEqual(infotext.extract_json_infotext(raw), SAMPLE_INFO)
        self.assertEqual(infotext.extract_h3_infotext(b"\xef\xbb\xbf  " + raw), SAMPLE_INFO)

    def test_reconstructs_when_infotext_missing(self):
        sidecar = {
            "prompt": "ocean waves at dusk",
            "negative_prompt": "blurry",
            "seed": 123,
            "width": 1024,
            "height": 576,
            "frames": 124,
            "fps": 24,
            "steps": 8,
            "sampler": "Euler",
            "scheduler": "Simple",
            "cfg": 1.0,
            "include_audio": True,
        }
        rebuilt = infotext.extract_json_infotext(json.dumps(sidecar))
        self.assertIsNotNone(rebuilt)
        self.assertIn("ocean waves at dusk", rebuilt)
        self.assertIn("Negative prompt: blurry", rebuilt)
        self.assertIn("Size: 1024x576", rebuilt)
        self.assertIn("H3 Frames: 124", rebuilt)
        self.assertIn("H3 Audio: True", rebuilt)
        self.assertIn("H3 Output: Video", rebuilt)

        still = dict(sidecar, frames=1, include_audio=False)
        still_rebuilt = infotext.extract_json_infotext(json.dumps(still))
        self.assertIn("H3 Output: Still image", still_rebuilt)
        self.assertIn("H3 Audio: False", still_rebuilt)

        newline_sidecar = dict(sidecar, sampler="Euler\nEvil: 1", scheduler="Simple\r\nBad: 2")
        nl_rebuilt = infotext.extract_json_infotext(json.dumps(newline_sidecar))
        self.assertIn("Sampler: Euler Evil: 1", nl_rebuilt)
        self.assertIn("Schedule type: Simple Bad: 2", nl_rebuilt)

    def test_ignores_non_h3_invalid_deep_and_oversized_json(self):
        self.assertIsNone(infotext.extract_json_infotext(json.dumps({"hello": "world"})))
        self.assertIsNone(infotext.extract_json_infotext(json.dumps({"prompt": "only prompt"})))
        self.assertIsNone(infotext.extract_json_infotext(json.dumps([1, 2, 3])))
        self.assertIsNone(infotext.extract_json_infotext("{broken"))
        deep = b'{"a":' * 15000 + b"1" + b"}" * 15000
        self.assertIsNone(infotext.extract_h3_infotext(deep))
        big = b'{"infotext": "' + (b"a" * infotext.MAX_JSON_BYTES) + b'"}'
        self.assertIsNone(infotext.extract_json_infotext(big))
        self.assertIsNone(infotext.extract_h3_infotext(b"\x89PNG\r\n\x1a\nfake"))
        self.assertIsNone(infotext.extract_h3_infotext(_make_mp4("Shot on iPhone")))
        self.assertEqual(infotext.extract_h3_infotext(_make_mp4(SAMPLE_INFO)), SAMPLE_INFO)


class PasteHelpersAndHooksTests(unittest.TestCase):
    def test_pasted_field_helpers(self):
        self.assertEqual(infotext.pasted_output({"H3 Output": "video"}), "Video")
        self.assertEqual(infotext.pasted_output({"H3 Output": "Still Image"}), "Still image")
        self.assertIsNone(infotext.pasted_output({"H3 Output": "unknown"}))
        self.assertIsNone(infotext.pasted_output({}))

        self.assertIs(infotext.pasted_audio({"H3 Audio": "True"}), True)
        self.assertIs(infotext.pasted_audio({"H3 Audio": "false"}), False)
        self.assertIs(infotext.pasted_audio({"H3 Audio": "1"}), True)
        self.assertIs(infotext.pasted_audio({"H3 Audio": "0"}), False)
        self.assertIsNone(infotext.pasted_audio({"H3 Audio": "maybe"}))
        self.assertIsNone(infotext.pasted_audio({}))

        self.assertEqual(infotext.pasted_audio_shift({"H3 Audio shift": "6.5"}), 6.5)
        self.assertEqual(infotext.pasted_audio_shift({"H3 Audio shift": "999"}), 20.0)
        self.assertEqual(infotext.pasted_audio_shift({"H3 Audio shift": "0"}), 1.0)
        self.assertEqual(infotext.pasted_audio_shift({"H3 Frames": "124", "H3 Output": "Video"}), 3.0)
        self.assertIsNone(infotext.pasted_audio_shift({"H3 Frames": "1", "H3 Output": "Still image"}))
        self.assertIsNone(infotext.pasted_audio_shift({"H3 Frames": "1"}))
        self.assertIsNone(infotext.pasted_audio_shift({"Steps": "20"}))

        choices = ["None", "Lanczos", "R-ESRGAN 4x+"]
        self.assertEqual(infotext.pasted_upscaler({"H3 Upscaler": "Lanczos"}, choices), "Lanczos")
        self.assertIsNone(infotext.pasted_upscaler({"H3 Upscaler": "Missing"}, choices))
        self.assertEqual(infotext.pasted_upscaler({"H3 Frames": "124"}, choices), "None")
        self.assertIsNone(infotext.pasted_upscaler({"H3 Frames": "1"}, choices))
        self.assertIsNone(infotext.pasted_upscaler({"Steps": "20"}, choices))

        self.assertEqual(infotext.pasted_upscale_by({"H3 Upscale by": "2.0"}, 4.0), 2.0)
        self.assertEqual(infotext.pasted_upscale_by({"H3 Upscale by": "9.0"}, 4.0), 4.0)
        self.assertEqual(infotext.pasted_upscale_by({"H3 Upscale by": "0.5"}, 4.0), 1.0)
        self.assertIsNone(infotext.pasted_upscale_by({"H3 Upscale by": "nan"}, 4.0))
        self.assertIsNone(infotext.pasted_upscale_by({}, 4.0))

    def test_apply_h3_pasted_params_respects_active_flag_and_bad_values(self):
        params = {"H3 Frames": "124", "H3 Output": "Video", "Batch size": "1"}
        infotext.apply_h3_pasted_params(params, h3_video_active=False)
        self.assertEqual(params["Batch size"], "1")

        infotext.apply_h3_pasted_params(params, h3_video_active=True)
        self.assertEqual(params["Batch size"], "124")

        still = {"H3 Frames": "124", "H3 Output": "Still image", "Batch size": "4"}
        infotext.apply_h3_pasted_params(still, h3_video_active=True)
        self.assertEqual(still["Batch size"], "1")

        implicit_still = {"H3 Frames": "1", "Batch size": "4"}
        infotext.apply_h3_pasted_params(implicit_still, h3_video_active=True)
        self.assertEqual(implicit_still["Batch size"], "1")

        unaligned = {"H3 Frames": "100", "Batch size": "1"}
        infotext.apply_h3_pasted_params(unaligned, h3_video_active=True)
        self.assertEqual(int(unaligned["Batch size"]), 107)

        for bad in ("inf", "-inf", "1e400", "nan"):
            bad_params = {"H3 Frames": bad, "Batch size": "2"}
            infotext.apply_h3_pasted_params(bad_params, h3_video_active=True)
            self.assertEqual(bad_params["Batch size"], "2")

        non_h3 = {"Steps": "20", "Batch size": "4"}
        infotext.apply_h3_pasted_params(non_h3, h3_video_active=True)
        self.assertEqual(non_h3["Batch size"], "4")

    def test_wrap_image_data_and_on_infotext_pasted(self):
        calls = []

        def orig(data):
            calls.append(data)
            return ("ORIG", None)

        wrapped = integration.wrap_image_data(orig)
        self.assertIs(integration.wrap_image_data(wrapped), wrapped)

        mp4 = _make_mp4(SAMPLE_INFO)
        self.assertEqual(wrapped(mp4), (SAMPLE_INFO, None))
        js_bytes = json.dumps({"infotext": SAMPLE_INFO}).encode("utf-8")
        self.assertEqual(wrapped(js_bytes), (SAMPLE_INFO, None))
        png = b"\x89PNG\r\n\x1a\nfake"
        self.assertEqual(wrapped(png), ("ORIG", None))
        non_h3_mp4 = _make_mp4("Shot on iPhone")
        self.assertEqual(wrapped(non_h3_mp4), ("ORIG", None))
        self.assertEqual(calls, [png, non_h3_mp4])

        fake_opts = types.SimpleNamespace(sd_model_checkpoint="minimax_h3.safetensors", forge_additional_modules=[])
        fake_shared = forge_stubs.module("modules.shared", opts=fake_opts)
        fake_modules = forge_stubs.module("modules", shared=fake_shared)
        dit_info = types.SimpleNamespace(role="dit", variant="standard")
        params = {"H3 Frames": "124", "Batch size": "1"}
        with patch.dict(sys.modules, {"modules": fake_modules, "modules.shared": fake_shared}), \
                patch.object(integration, "checkpoint_info", return_value=types.SimpleNamespace(filename="h3.safetensors")), \
                patch.object(integration, "inspect_model", return_value=dit_info), \
                patch.object(integration, "module_paths", return_value=[]), \
                patch.object(integration, "resolve_components", return_value=types.SimpleNamespace(variant="h3")):
            integration.on_infotext_pasted(SAMPLE_INFO, params)
        self.assertEqual(params["Batch size"], "124")

        # Misconfigured modules (H3Error) fail closed so Batch size is not overwritten
        params_err = {"H3 Frames": "124", "Batch size": "1"}
        with patch.dict(sys.modules, {"modules": fake_modules, "modules.shared": fake_shared}), \
                patch.object(integration, "checkpoint_info", return_value=types.SimpleNamespace(filename="h3.safetensors")), \
                patch.object(integration, "inspect_model", return_value=dit_info), \
                patch.object(integration, "module_paths", return_value=[]), \
                patch.object(integration, "resolve_components", side_effect=integration.H3Error("bad modules")):
            integration.on_infotext_pasted(SAMPLE_INFO, params_err)
        self.assertEqual(params_err["Batch size"], "1")

        params_img = {"H3 Frames": "124", "Batch size": "1"}
        with patch.dict(sys.modules, {"modules": fake_modules, "modules.shared": fake_shared}), \
                patch.object(integration, "checkpoint_info", return_value=types.SimpleNamespace(filename="h3i.safetensors")), \
                patch.object(integration, "inspect_model", return_value=types.SimpleNamespace(role="dit", variant="image")):
            integration.on_infotext_pasted(SAMPLE_INFO, params_img)
        self.assertEqual(params_img["Batch size"], "1")


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class JsDropInfotextTests(unittest.TestCase):
    def test_js_mp4_and_json_parsers_match_python(self):
        cases = {
            "utf8": base64.b64encode(_make_mp4(SAMPLE_INFO)).decode("ascii"),
            "utf16": base64.b64encode(_make_mp4("café 日本語\nSteps: 8", utf16=True)).decode("ascii"),
            "raw_meta": base64.b64encode(_make_mp4(SAMPLE_INFO, raw_meta=True)).decode("ascii"),
            "after_mdat": base64.b64encode(_make_mp4(SAMPLE_INFO, moov_after_mdat=True)).decode("ascii"),
            "large": base64.b64encode(_make_mp4(SAMPLE_INFO, large_moov=True)).decode("ascii"),
            "open_ended": base64.b64encode(_make_mp4(SAMPLE_INFO, open_ended_moov=True)).decode("ascii"),
            "qt_direct": base64.b64encode(_make_mp4(SAMPLE_INFO, qt_direct=True)).decode("ascii"),
            "desc": base64.b64encode(_make_mp4(None, description=SAMPLE_INFO)).decode("ascii"),
            "missing": base64.b64encode(_make_mp4(None)).decode("ascii"),
        }
        script = f"""
const fs = require("fs");
const assert = require("assert");
eval(fs.readFileSync({json.dumps(str(JS_PATH))}, "utf8"));
const api = globalThis.__h3DropInfotext;
const cases = {json.dumps(cases)};
function makeFile(b64) {{
    const buf = Buffer.from(b64, "base64");
    const u8 = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    return {{
        size: u8.byteLength,
        slice(a, b) {{
            const sub = u8.slice(a, b);
            return {{ async arrayBuffer() {{ return sub.buffer.slice(sub.byteOffset, sub.byteOffset + sub.byteLength); }} }};
        }}
    }};
}}
(async () => {{
    const expected = {json.dumps(SAMPLE_INFO)};
    assert.strictEqual(await api.readMp4CommentFromFile(makeFile(cases.utf8)), expected);
    assert.strictEqual(await api.readMp4CommentFromFile(makeFile(cases.utf16)), "café 日本語\\nSteps: 8");
    assert.strictEqual(await api.readMp4CommentFromFile(makeFile(cases.raw_meta)), expected);
    assert.strictEqual(await api.readMp4CommentFromFile(makeFile(cases.after_mdat)), expected);
    assert.strictEqual(await api.readMp4CommentFromFile(makeFile(cases.large)), expected);
    assert.strictEqual(await api.readMp4CommentFromFile(makeFile(cases.open_ended)), expected);
    assert.strictEqual(await api.readMp4CommentFromFile(makeFile(cases.qt_direct)), expected);
    assert.strictEqual(await api.readMp4CommentFromFile(makeFile(cases.desc)), expected);
    assert.strictEqual(await api.readMp4CommentFromFile(makeFile(cases.missing)), null);
    assert.strictEqual(api.looksLikeInfotext(expected), true);
    assert.strictEqual(api.looksLikeInfotext("Shot on iPhone"), false);

    // JSON extraction + reconstruction
    assert.strictEqual(api.extractJsonInfotext(JSON.stringify({{ infotext: expected }})), expected);
    const rebuilt = api.extractJsonInfotext(JSON.stringify({{
        prompt: "waves", negative_prompt: "blur", seed: 7, width: 512, height: 512,
        frames: 39, fps: 24, steps: 8, sampler: "Euler", scheduler: "Simple", cfg: 1, include_audio: true
    }}));
    assert(rebuilt.includes("waves"));
    assert(rebuilt.includes("Negative prompt: blur"));
    assert(rebuilt.includes("H3 Frames: 39"));
    assert(rebuilt.includes("H3 Output: Video"));
    const stillRebuilt = api.extractJsonInfotext(JSON.stringify({{
        prompt: "portrait", frames: 1, include_audio: false
    }}));
    assert(stillRebuilt.includes("H3 Output: Still image"));
    assert.strictEqual(api.extractJsonInfotext(JSON.stringify({{ unrelated: 1 }})), null);
    assert.strictEqual(api.extractJsonInfotext("{{broken"), null);
    assert.strictEqual(api.fileKind({{ name: "clip.MP4", type: "" }}), "mp4");
    assert.strictEqual(api.fileKind({{ name: "clip.JSON", type: "" }}), "json");
    assert.strictEqual(api.fileKind({{ name: "pic.png", type: "image/png" }}), null);
}})().catch((err) => {{ console.error(err); process.exit(1); }});
"""
        proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"node failed:\n{proc.stderr}\n{proc.stdout}")


class AccelInfotextTests(unittest.TestCase):
    def test_pasted_hires_scale_and_attention_mode(self):
        self.assertEqual(infotext.pasted_hires_scale({"H3 2-Stage": "0.5x, 3 steps @ 0.55 (current)"}), "0.5x")
        self.assertEqual(infotext.pasted_hires_scale({"H3 2-Stage": "0.6x, 4 steps @ 0.75 (regen2k)"}), "0.6x")
        self.assertEqual(infotext.pasted_hires_scale({"H3 Frames": "124", "H3 Output": "Video"}), "Off")
        self.assertIsNone(infotext.pasted_hires_scale({"H3 Frames": "1", "H3 Output": "Still image"}))
        self.assertIsNone(infotext.pasted_hires_scale({}))
        self.assertIsNone(infotext.pasted_hires_scale({"H3 2-Stage": "9.0x, bad"}))

        self.assertEqual(infotext.pasted_attention_mode({"H3 Attention": "Veda 90%"}), "Veda 90%")
        self.assertEqual(infotext.pasted_attention_mode({"H3 Attention": "H3 Sparse"}), "H3 Sparse")
        self.assertEqual(infotext.pasted_attention_mode({"H3 Frames": "124", "H3 Output": "Video"}), "Default")
        self.assertIsNone(infotext.pasted_attention_mode({"H3 Frames": "1", "H3 Output": "Still image"}))
        self.assertIsNone(infotext.pasted_attention_mode({}))
        self.assertIsNone(infotext.pasted_attention_mode({"H3 Attention": "Unknown"}))
        self.assertEqual(
            infotext.pasted_hires_scale({"H3 2-Stage": "From latent, 2 steps @ 0.55 (current)"}),
            "Off",
        )


if __name__ == "__main__":
    unittest.main()
