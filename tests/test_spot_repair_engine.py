"""Unit and integration tests for forge_h3.spot_repair and minimal integration.py hooks."""

from __future__ import annotations

import base64
import io
import sys
import types
from pathlib import Path

import av
import numpy as np
import pytest
import torch
from PIL import Image

from forge_h3 import extend, integration, recent_latents, spot_repair, temporal_desmear
from forge_h3.contracts import H3Error
from forge_h3.run_state import ContinuationRunState, H3RunState, SpotRepairRunState


def _make_mask_b64(mask_hw: np.ndarray, *, data_url: bool = False) -> str:
    b64 = spot_repair.encode_mask_b64(mask_hw)
    return f"data:image/png;base64,{b64}" if data_url else b64


def _write_test_mp4(path: Path, frames: int, width: int, height: int, fps: int = 24) -> Path:
    with av.open(str(path), mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for i in range(frames):
            rgb = np.zeros((height, width, 3), dtype=np.uint8)
            rgb[..., 0] = (i * 5) % 256
            rgb[..., 1] = 100
            rgb[..., 2] = 200
            vf = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(vf):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def _make_latent_ckpt(
    directory: Path,
    name: str,
    *,
    frames: int = 73,
    width: int = 64,
    height: int = 64,
    is_full: bool = True,
    with_audio: bool = True,
    with_mp4: bool = False,
) -> Path:
    lat_t = extend.latent_frames(frames)
    lat_h = height // extend.SPATIAL
    lat_w = width // extend.SPATIAL
    gen = torch.Generator().manual_seed(1234)
    video_latent = torch.randn((1, 24, lat_t, lat_h, lat_w), generator=gen, dtype=torch.float32)
    audio_latent = None
    if with_audio:
        aud_t = max(4, round(frames / 24.0 * extend.AUDIO_LATENTS_PER_SECOND))
        audio_latent = torch.randn((1, extend.AUDIO_CHANNELS, extend.AUDIO_STEREO, aud_t), generator=gen, dtype=torch.float32)
    suffix = extend.FULL_SUFFIX if is_full else extend.SUFFIX
    ckpt_path = directory / f"{name}{suffix}"
    prev_video = ""
    if with_mp4:
        mp4_path = directory / f"{name}.mp4"
        _write_test_mp4(mp4_path, frames, width, height)
        prev_video = mp4_path.name
    extend.save_checkpoint(
        ckpt_path,
        video_latent,
        audio_latent,
        frames=frames,
        width=width,
        height=height,
        seed=42,
        previous_video=prev_video,
        window_index=1,
        total_frames=frames,
        is_full=is_full,
    )
    return ckpt_path


@pytest.fixture(autouse=True)
def _clean_registry():
    spot_repair.clear_all_jobs()
    recent_latents.clear_recent()
    yield
    spot_repair.clear_all_jobs()
    recent_latents.clear_recent()


# ---------------------------------------------------------------------------
# Registry & Privacy
# ---------------------------------------------------------------------------


def test_registry_and_privacy_safe_public_dict(tmp_path):
    secret_dir = tmp_path / "home" / "alice" / "private_outputs"
    secret_dir.mkdir(parents=True)
    src = secret_dir / "anime_73f.h3full.safetensors"
    mask_mp4 = secret_dir / "anime_73f_mask.mp4"
    spec = spot_repair.SpotRepairSpec(
        mode="controlnet", in_frame=22, out_frame=56, strength=0.75, steps=4
    )
    job = spot_repair.ArmedSpotRepairJob(
        tab="txt2img",
        source_path=str(src),
        spec=spec,
        basename=src.name,
        width=512,
        height=512,
        frames=73,
        area_pct=18.42,
        left_ckpt=str(secret_dir / "left.h3full.safetensors"),
        right_ckpt=str(secret_dir / "right.h3full.safetensors"),
        mask_mp4=str(mask_mp4),
        source_mp4=str(secret_dir / "anime_73f.mp4"),
        control_model="fun_union_v2.safetensors",
    )
    spot_repair.arm_job("txt2img", job)
    assert spot_repair.get_armed_job("txt2img") is job
    assert spot_repair.get_armed_job("img2img") is None

    pub = spot_repair.job_public_dict(job)
    assert pub is not None
    serialized = repr(pub)
    assert "alice" not in serialized
    assert str(secret_dir) not in serialized
    assert pub["basename"] == "anime_73f.h3full.safetensors"
    assert pub["left_ckpt"] == "left.h3full.safetensors"
    assert pub["mask_mp4_name"] == "anime_73f_mask.mp4"

    summary = spot_repair.job_summary(job)
    assert "anime_73f.h3full.safetensors" in summary
    assert "alice" not in summary

    status = spot_repair.job_status_dict("txt2img")
    assert status["armed"] is True
    assert status["mode"] == "controlnet"

    assert spot_repair.clear_job("txt2img") is True
    assert spot_repair.clear_job("txt2img") is False
    assert spot_repair.job_status_dict("txt2img")["armed"] is False


def test_summary_formats():
    repair_job = spot_repair.ArmedSpotRepairJob(
        tab="txt2img",
        source_path="/tmp/x/anime_73f.h3full.safetensors",
        spec=spot_repair.SpotRepairSpec(mode="repair", in_frame=22, out_frame=56, strength=0.75),
        basename="anime_73f.h3full.safetensors",
        width=512,
        height=512,
        frames=73,
        area_pct=18.4,
    )
    assert spot_repair.job_summary(repair_job) == "Spot-Repair anime_73f.h3full.safetensors [f22–f56] · 18.4% · str 0.75"

    bridge_job = spot_repair.ArmedSpotRepairJob(
        tab="img2img",
        source_path="/tmp/x/anime_73f.h3full.safetensors",
        spec=spot_repair.SpotRepairSpec(
            mode="bridge_bg_lock", in_frame=39, out_frame=51, target_frames=90, lock_background=True
        ),
        basename="anime_73f.h3full.safetensors",
        width=512,
        height=512,
        frames=73,
        area_pct=20.0,
    )
    assert spot_repair.job_summary(bridge_job) == "Stretch Bridge anime_73f.h3full.safetensors [f39→f51] → 90f (bg locked)"


def test_spec_rejects_invalid_mode():
    with pytest.raises(H3Error):
        spot_repair.SpotRepairSpec(mode="invalid_mode")


# ---------------------------------------------------------------------------
# Mask Decode / Refinement / DoS Protection
# ---------------------------------------------------------------------------


def test_decode_encode_mask_roundtrip_and_data_url():
    src = np.zeros((32, 48), dtype=np.float32)
    src[8:24, 12:36] = 1.0
    b64 = _make_mask_b64(src, data_url=True)
    decoded = spot_repair.decode_mask_b64(b64, 96, 64)
    assert decoded.shape == (64, 96)
    assert decoded.dtype == np.float32
    assert float(decoded.min()) >= 0.0 and float(decoded.max()) <= 1.0
    assert float(decoded[32, 48]) > 0.9
    assert float(decoded[0, 0]) < 0.05


def test_decode_mask_rgba_alpha_and_dos_limits():
    rgba = np.full((16, 16, 4), 255, dtype=np.uint8)
    rgba[..., 3] = 0
    rgba[4:12, 4:12, 3] = 255
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    out = spot_repair.decode_mask_b64(b64, 16, 16)
    assert float(out[0, 0]) == 0.0
    assert float(out[8, 8]) == 1.0

    # Oversized payload rejected before decode.
    with pytest.raises(H3Error):
        spot_repair.decode_mask_b64("A" * (spot_repair.MAX_MASK_B64_CHARS + 10), 16, 16)

    # Invalid base64 rejected cleanly.
    with pytest.raises(H3Error):
        spot_repair.decode_mask_b64("not!!!valid_base64", 16, 16)

    # Excessive target pixels rejected.
    with pytest.raises(H3Error):
        spot_repair.decode_mask_b64(b64, 10000, 10000)


def test_apply_spatial_refinement_grow_shrink_feather_invert():
    base = np.zeros((64, 64), dtype=np.float32)
    base[24:40, 24:40] = 1.0

    grown = spot_repair.apply_spatial_refinement(base, grow_px=4)
    assert grown.sum() > base.sum()

    # Large grow step (> 15) uses multi-pass clamping cleanly.
    grown_big = spot_repair.apply_spatial_refinement(base, grow_px=20)
    assert grown_big.sum() > grown.sum()

    shrunk = spot_repair.apply_spatial_refinement(base, grow_px=-4)
    assert shrunk.sum() < base.sum()

    feathered = spot_repair.apply_spatial_refinement(base, feather_px=3)
    assert np.any((feathered > 0.05) & (feathered < 0.95))

    inverted = spot_repair.apply_spatial_refinement(base, invert=True)
    assert np.allclose(inverted, 1.0 - base, atol=1e-5)


# ---------------------------------------------------------------------------
# Temporal Interpolation, Freeze Outside [In, Out], and 5k+2 Token Mapping
# ---------------------------------------------------------------------------


def test_interpolate_static_and_exact_zero_outside_range():
    m = np.zeros((32, 32), dtype=np.float32)
    m[10:22, 10:22] = 1.0
    seq = spot_repair.interpolate_mask_sequence(
        {"10": _make_mask_b64(m)},
        total_frames=56,
        width=32,
        height=32,
        in_frame=18,
        out_frame=35,
        temporal_fade=3,
        invert=True,  # Even with invert=True, outside [in_frame, out_frame] MUST be 0.0!
    )
    assert seq.shape == (56, 32, 32)
    assert np.all(seq[:18] == 0.0)
    assert np.all(seq[36:] == 0.0)
    # Ramp at edges
    assert float(seq[18, 0, 0]) < float(seq[22, 0, 0])
    assert float(seq[35, 0, 0]) < float(seq[30, 0, 0])
    assert np.isclose(float(seq[25, 0, 0]), 1.0, atol=1e-4)
    assert np.isclose(float(seq[25, 16, 16]), 0.0, atol=1e-4)


def test_interpolate_multi_keyframe_centroid_morph_no_double_ghost():
    m0 = np.zeros((64, 64), dtype=np.float32)
    m0[24:40, 8:24] = 1.0  # left side
    m1 = np.zeros((64, 64), dtype=np.float32)
    m1[24:40, 40:56] = 1.0  # right side

    seq = spot_repair.interpolate_mask_sequence(
        {"10": _make_mask_b64(m0), "30": _make_mask_b64(m1)},
        total_frames=40,
        width=64,
        height=64,
        in_frame=10,
        out_frame=30,
    )
    mid = seq[20]
    # Moving subject should sit near center (x=24..40), NOT leave disconnected ghosts at x=12 and x=52.
    assert float(mid[32, 32]) > 0.8
    assert float(mid[32, 12]) < 0.1
    assert float(mid[32, 52]) < 0.1


def test_compile_latent_mask_respects_5k2_spans():
    frames = 73
    lat_t = extend.latent_frames(frames)  # 22 tokens
    # Activate only frames [22, 38] -> covers a strict middle subset of tokens.
    px = np.zeros((frames, 64, 64), dtype=np.float32)
    px[22:39, 16:48, 16:48] = 1.0
    lat_m = spot_repair.compile_latent_mask(px, lat_t, 8, 8)
    assert lat_m.shape == (1, 1, lat_t, 8, 8)
    assert lat_m.dtype == torch.float32

    spans = temporal_desmear.token_frame_spans(lat_t)
    for tok, (s, e) in enumerate(spans):
        if e < 22 or s > 38:
            assert torch.all(lat_m[0, 0, tok] == 0.0), f"Token {tok} span ({s},{e}) leaked outside [22,38]"
        else:
            assert float(lat_m[0, 0, tok].max()) > 0.0


# ---------------------------------------------------------------------------
# Bridge BG-Lock Tensors
# ---------------------------------------------------------------------------


def test_build_bridge_bg_lock_tensors_preserves_anchors_and_lerps_bg():
    left_v = torch.full((1, 24, 12, 8, 8), 1.0, dtype=torch.float32)
    left_v[:, :, -1:] = 2.0  # distinct edge frame
    right_v = torch.full((1, 24, 12, 8, 8), 5.0, dtype=torch.float32)
    right_v[:, :, :1] = 6.0  # distinct edge frame

    spatial_mask = np.zeros((64, 64), dtype=np.float32)
    spatial_mask[16:48, 16:48] = 1.0

    pinned, mask = spot_repair.build_bridge_bg_lock_tensors(left_v, right_v, 17, 5, spatial_mask)
    assert pinned.shape == (1, 24, 17, 8, 8)
    assert mask.shape == (1, 1, 17, 8, 8)
    # Left overlap frozen bit-exact
    assert torch.all(mask[:, :, :5] == 0.0)
    assert torch.equal(pinned[:, :, :5], left_v[:, :, -5:])
    # Right overlap frozen bit-exact
    assert torch.all(mask[:, :, -5:] == 0.0)
    assert torch.equal(pinned[:, :, -5:], right_v[:, :, :5])
    # Middle frames linearly interpolate from 2.0 -> 6.0
    mids = pinned[0, 0, 5:12, 0, 0]
    expected = torch.tensor([2.0 + (i + 1) / 8.0 * 4.0 for i in range(7)])
    assert torch.allclose(mids, expected, atol=1e-5)
    # Spatial mask applied in middle
    assert float(mask[0, 0, 8, 0, 0]) == 0.0
    assert float(mask[0, 0, 8, 4, 4]) == 1.0


# ---------------------------------------------------------------------------
# Window-Localized 3D Latent Spot-Repair
# ---------------------------------------------------------------------------


def test_run_spot_repair_bit_exact_outside_mask_and_saves_unique_ckpt(tmp_path):
    ckpt = _make_latent_ckpt(tmp_path, "clip73", frames=73, width=64, height=64, is_full=True)
    orig = extend.load_checkpoint(ckpt)

    # Mask only a small center square in frames [22, 30]
    m = np.zeros((64, 64), dtype=np.float32)
    m[16:48, 16:48] = 1.0
    spec = spot_repair.SpotRepairSpec(
        mode="repair",
        in_frame=22,
        out_frame=30,
        strength=0.6,
        steps=2,
        keyframes_b64={"22": _make_mask_b64(m)},
    )
    job = spot_repair.prepare_repair_job(ckpt, spec, tab="txt2img")

    calls = []

    def _fake_runner(seg_v, seg_m, seg_a, **kwargs):
        calls.append((seg_v.shape[2], seg_a.shape[-1] if seg_a is not None else 0))
        # Return drastically modified tensor to prove blending/freezing works bit-exact.
        return seg_v + 100.0

    repaired_v, _a, saved1, _mp4 = spot_repair.run_spot_repair(job, output_dir=tmp_path, sampler_runner=_fake_runner)
    assert len(calls) >= 1
    for seg_len, _ in calls:
        assert seg_len >= 7 and (seg_len - 2) % 5 == 0

    px = spot_repair.interpolate_mask_sequence(
        spec.keyframes_b64, 73, 64, 64, in_frame=22, out_frame=30
    )
    lat_m = spot_repair.compile_latent_mask(
        px, orig.video_latent.shape[2], orig.video_latent.shape[3], orig.video_latent.shape[4]
    )
    # Bit-exact preservation wherever latent_mask == 0
    assert torch.equal(repaired_v[lat_m.expand_as(repaired_v) == 0], orig.video_latent[lat_m.expand_as(repaired_v) == 0])
    # Active positions actually modified
    assert not torch.equal(repaired_v[lat_m.expand_as(repaired_v) > 0], orig.video_latent[lat_m.expand_as(repaired_v) > 0])
    assert Path(saved1).is_file()
    assert "_repair" in Path(saved1).name
    assert recent_latents.latest_saved(prefer_full=True) == str(Path(saved1).resolve())

    # Second run creates a unique filename without clobbering saved1
    _v2, _a2, saved2, _ = spot_repair.run_spot_repair(job, output_dir=tmp_path, sampler_runner=_fake_runner)
    assert saved2 != saved1
    assert Path(saved2).is_file()


def test_run_spot_repair_chunks_long_spans_and_calls_courtesy_offload(tmp_path, monkeypatch):
    ckpt = _make_latent_ckpt(tmp_path, "clip107", frames=107, width=64, height=64, is_full=True)
    m = np.ones((64, 64), dtype=np.float32)
    spec = spot_repair.SpotRepairSpec(
        mode="repair", in_frame=5, out_frame=100, keyframes_b64={"5": _make_mask_b64(m)}
    )
    job = spot_repair.prepare_repair_job(ckpt, spec, tab="txt2img")

    offload_calls = []
    monkeypatch.setattr(spot_repair, "courtesy_offload_sam3", lambda: offload_calls.append(1) or True)
    seen_spans = []

    def _fake_runner(seg_v, seg_m, seg_a, **kwargs):
        seen_spans.append(int(seg_v.shape[2]))
        return seg_v

    spot_repair.run_spot_repair(
        job, output_dir=tmp_path, max_lat_override=12, sampler_runner=_fake_runner
    )
    assert len(offload_calls) == 1
    assert len(seen_spans) >= 2
    assert all(span <= 12 and (span - 2) % 5 == 0 for span in seen_spans)


# ---------------------------------------------------------------------------
# Mask MP4 Export (PyAV round-trip) & Single-Frame PNG Extraction
# ---------------------------------------------------------------------------


def test_export_mask_video_pyav_roundtrip_and_odd_dims(tmp_path):
    masks = np.zeros((10, 33, 47), dtype=np.float32)  # odd dims test padding safety
    masks[2:8, 10:25, 15:35] = 1.0
    out_mp4 = tmp_path / "exported_mask.mp4"
    result = spot_repair.export_mask_video(masks, out_mp4, fps=24, ffmpeg="")
    assert result == str(out_mp4.resolve())
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    # Ensure no leftover scratch files
    assert not list(tmp_path.glob(".h3_mask_*.mp4"))

    with av.open(str(out_mp4), mode="r") as container:
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    assert len(frames) == 10
    assert frames[0].shape[0] == 34 and frames[0].shape[1] == 48
    assert float(frames[0].mean()) < 10.0
    assert float(frames[5][16, 24].mean()) > 200.0


def test_extract_single_frame_png_pyav(tmp_path):
    ckpt = _make_latent_ckpt(tmp_path, "preview_clip", frames=22, width=64, height=48, with_mp4=True)
    png_bytes = spot_repair.extract_single_frame_png(ckpt, 5, allowed_roots=[tmp_path], ffmpeg="")
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    with Image.open(io.BytesIO(png_bytes)) as img:
        assert img.size == (64, 48)


def test_inspect_and_prepare_controlnet_and_bridge(tmp_path):
    ckpt = _make_latent_ckpt(tmp_path, "studio_clip", frames=73, width=64, height=64, with_mp4=True)
    info = spot_repair.inspect_latent_info(ckpt, tab="txt2img", allowed_roots=[tmp_path])
    assert info["basename"] == ckpt.name
    assert info["frames"] == 73
    assert info["has_mp4"] is True
    assert info["has_audio"] is True
    assert str(tmp_path) not in repr(info)

    # ControlNet mode exports mask MP4 & attaches fallback note when no model installed
    m = np.ones((64, 64), dtype=np.float32)
    cn_spec = spot_repair.SpotRepairSpec(
        mode="controlnet", in_frame=10, out_frame=30, keyframes_b64={"10": _make_mask_b64(m)}
    )
    cn_job = spot_repair.prepare_controlnet_job(ckpt, cn_spec, tab="txt2img", allowed_roots=[tmp_path], ffmpeg="")
    assert Path(cn_job.mask_mp4).is_file()
    assert cn_job.fallback_note != ""

    # Bridge bg-lock mode excises Left/Right checkpoints cleanly
    valid_left = info["valid_left_cuts"]
    valid_right = info["valid_right_starts"]
    left_cut = valid_left[1]  # e.g. 39
    right_start = next(r for r in valid_right if r > left_cut)
    br_spec = spot_repair.SpotRepairSpec(
        mode="bridge_bg_lock",
        in_frame=left_cut,
        out_frame=right_start,
        target_frames=56,
        lock_background=True,
        keyframes_b64={"0": _make_mask_b64(m)},
    )
    br_job = spot_repair.prepare_bridge_bg_lock_job(
        ckpt, br_spec, tab="img2img", allowed_roots=[tmp_path], ffmpeg="", relative_paths=True
    )
    assert Path(br_job.left_ckpt).is_file()
    assert Path(br_job.right_ckpt).is_file()
    assert spot_repair.get_armed_job("img2img") is br_job


# ---------------------------------------------------------------------------
# Optional SAM3 Integration (Absent, Mocked, Always Offload in Finally)
# ---------------------------------------------------------------------------


def test_sam3_absent_is_graceful(monkeypatch):
    monkeypatch.delitem(sys.modules, "photobash_core", raising=False)
    monkeypatch.delitem(sys.modules, "photobash_core.utils", raising=False)
    monkeypatch.delitem(sys.modules, "photobash_core.sam_backend", raising=False)
    assert spot_repair.courtesy_offload_sam3() is False
    caps = spot_repair.sam3_capabilities()
    assert caps == {"sam3_available": False, "sam3_text_available": False}
    with pytest.raises(spot_repair.SAM3UnavailableError):
        spot_repair.segment_frame_with_sam3(np.zeros((32, 32, 3), dtype=np.uint8), text="cat")


def test_sam3_track_always_offloads_in_finally(tmp_path, monkeypatch):
    ckpt = _make_latent_ckpt(tmp_path, "sam_clip", frames=39, width=64, height=64, with_mp4=True)
    offload_calls = []

    fake_core = types.ModuleType("photobash_core")
    fake_core.courtesy_offload_vram = lambda: offload_calls.append("offload") or ["sam"]

    seen_calls = []
    fake_sam = types.ModuleType("photobash_core.sam_backend")
    fake_sam.get_status_snapshot = lambda: {"sam_mode": "sam3_semantic", "sam_text_supported": True}

    def _fake_segment(rgb, *, text=None, points=None, box=None):
        seen_calls.append((text, points, box))
        mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
        mask[16:48, 16:48] = 255
        return mask, "sam3"

    fake_sam.segment = _fake_segment
    monkeypatch.setitem(sys.modules, "photobash_core", fake_core)
    monkeypatch.setitem(sys.modules, "photobash_core.sam_backend", fake_sam)

    caps = spot_repair.sam3_capabilities()
    assert caps == {"sam3_available": True, "sam3_text_available": True}

    kfs, tracked, cov = spot_repair.track_range_with_sam3(
        ckpt, in_frame=0, out_frame=38, text="hero", allowed_roots=[tmp_path], ffmpeg=""
    )
    assert len(tracked) == spot_repair.MAX_SAM_TRACK_FRAMES
    assert set(kfs.keys()) == {str(f) for f in tracked}
    assert cov > 0.0
    assert offload_calls == ["offload"]

    # Now verify offload STILL happens when segment raises!
    def _boom_segment(rgb, **kwargs):
        raise RuntimeError("boom")

    fake_sam.segment = _boom_segment
    with pytest.raises(H3Error):
        spot_repair.track_range_with_sam3(
            ckpt, in_frame=0, out_frame=20, text="hero", allowed_roots=[tmp_path], ffmpeg=""
        )
    assert offload_calls == ["offload", "offload"]


def test_sam3_normalizes_points_labels_and_box_to_pixels(tmp_path, monkeypatch):
    received = []
    fake_sam = types.ModuleType("photobash_core.sam_backend")

    def _real_style_segment(rgb, *, points=None, labels=None, box=None, text=None):
        received.append({"points": points, "labels": labels, "box": box, "text": text})
        m = np.zeros(rgb.shape[:2], dtype=np.uint8)
        m[10:30, 20:50] = 255
        return m, "sam3"

    fake_sam.segment = _real_style_segment
    monkeypatch.setitem(sys.modules, "photobash_core.sam_backend", fake_sam)

    rgb = np.zeros((60, 80, 3), dtype=np.uint8)
    # 1. Normalized dict points + normalized box (exact Studio JS payload shape)
    spot_repair.segment_frame_with_sam3(
        rgb,
        points=[{"x": 0.5, "y": 0.25, "label": 1}, {"x": 0.75, "y": 0.5, "label": 0}],
        box=[0.1, 0.2, 0.8, 0.9],
    )
    assert received[-1]["points"] == [[40.0, 15.0], [60.0, 30.0]]
    assert received[-1]["labels"] == [1, 0]
    assert received[-1]["box"] == [8.0, 12.0, 64.0, 54.0]

    # 2. Canonical [x, y, label] and [x, y] lists (exact routes payload shape)
    spot_repair.segment_frame_with_sam3(
        rgb,
        points=[[0.25, 0.5, 0], [0.5, 0.5]],
        box=[0.8, 0.9, 0.1, 0.2],  # reversed corners auto-sorted
    )
    assert received[-1]["points"] == [[20.0, 30.0], [40.0, 30.0]]
    assert received[-1]["labels"] == [0, 1]
    assert received[-1]["box"] == [8.0, 12.0, 64.0, 54.0]

    # 3. Simple mock WITHOUT `labels` parameter stays compatible
    no_labels_calls = []

    def _simple_segment(rgb_img, *, text=None, points=None, box=None):
        no_labels_calls.append((points, box))
        return np.ones(rgb_img.shape[:2], dtype=np.float32)

    fake_sam.segment = _simple_segment
    spot_repair.segment_frame_with_sam3(rgb, points=[{"x": 0.5, "y": 0.5, "label": 1}])
    assert no_labels_calls == [([[40.0, 30.0]], None)]

    # 4. track_range_with_sam3 scales normalized seed_box to pixel coords before propagation
    received.clear()
    fake_sam.segment = _real_style_segment
    ckpt = _make_latent_ckpt(tmp_path, "sam_norm_clip", frames=22, width=80, height=64, with_mp4=True)
    spot_repair.track_range_with_sam3(
        ckpt,
        in_frame=0,
        out_frame=2,
        seed_points=[{"x": 0.5, "y": 0.5, "label": 1}],
        seed_box=[0.25, 0.25, 0.75, 0.75],
        allowed_roots=[tmp_path],
        ffmpeg="",
    )
    assert len(received) == 3
    assert received[0]["points"] == [[40.0, 32.0]]
    assert received[0]["labels"] == [1]
    assert received[0]["box"] == [20.0, 16.0, 60.0, 48.0]
    # Subsequent frames propagate pixel bbox from _bbox_from_mask (not 0..1)
    assert received[1]["box"][2] > 1.0 and received[1]["box"][3] > 1.0
    assert received[1]["labels"] is None


# ---------------------------------------------------------------------------
# integration.py Hooks
# ---------------------------------------------------------------------------


def test_integration_bridge_bg_lock_and_clear():
    left_v = torch.full((1, 24, 12, 8, 8), 1.0)
    right_v = torch.full((1, 24, 12, 8, 8), 4.0)
    m = np.zeros((64, 64), dtype=np.float32)
    m[16:48, 16:48] = 1.0

    gen = types.SimpleNamespace(
        shapes=types.SimpleNamespace(video=(1, 24, 17, 8, 8)),
        pinned_video=None,
        video_denoise_mask=None,
    )
    engine = types.SimpleNamespace(generation=gen)
    p = types.SimpleNamespace(sd_model=engine, extra_generation_params={}, h3_state=H3RunState(continuation=ContinuationRunState(source=types.SimpleNamespace(video_latent=left_v), end_source=types.SimpleNamespace(video_latent=right_v)), spot_repair=SpotRepairRunState(bridge_bg_pinned=False)))
    job = spot_repair.ArmedSpotRepairJob(
        tab="txt2img",
        source_path="/tmp/clip.h3full.safetensors",
        spec=spot_repair.SpotRepairSpec(
            mode="bridge_bg_lock",
            in_frame=22,
            out_frame=34,
            target_frames=56,
            lock_background=True,
            keyframes_b64={"0": _make_mask_b64(m)},
        ),
        basename="clip.h3full.safetensors",
        width=64,
        height=64,
        frames=73,
        area_pct=25.0,
    )
    cont = types.SimpleNamespace(overlap_frames=22)

    integration._apply_bridge_bg_lock(p, engine, job, cont)
    assert p.h3_state.spot_repair.bridge_bg_pinned is True
    assert gen.pinned_video is not None and gen.video_denoise_mask is not None
    assert spot_repair.INFOTEXT in p.extra_generation_params

    integration._clear_bridge_bg_lock(p)
    assert p.h3_state.spot_repair.bridge_bg_pinned is False
    assert gen.pinned_video is None and gen.video_denoise_mask is None


def _write_gradient_mp4(path: Path, *, frames: int = 39, width: int = 128, height: int = 72) -> bool:
    try:
        import av
    except Exception:
        return False
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=24)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for i in range(frames):
            t = i / float(max(1, frames - 1))
            r = int(round(30 + 200 * t))
            g = int(round(180 * (1.0 - abs(t - 0.5) * 1.8)))
            b = int(round(220 - 180 * t))
            arr = np.full((height, width, 3), (r, max(20, g), b), dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return True


def test_extract_timeline_filmstrip_ffmpeg_pyav_and_taeh3_fallbacks(tmp_path):
    from unittest.mock import patch

    frames, width, height = 39, 128, 64
    ckpt = tmp_path / "clip.h3full.safetensors"
    mp4 = tmp_path / "clip.mp4"
    lat_t = extend.latent_frames(frames)
    video_lat = torch.zeros(1, 24, lat_t, height // 16, width // 16)
    extend.save_checkpoint(
        ckpt, video_lat, None, frames=frames, width=width, height=height, is_full=True, total_frames=frames
    )

    has_mp4 = _write_gradient_mp4(mp4, frames=frames, width=width, height=height)
    if has_mp4:
        # Tier 1/2 real MP4 via FFmpeg (or PyAV if ffmpeg absent)
        strip = spot_repair.extract_timeline_filmstrip(
            ckpt, allowed_roots=[tmp_path], num_tiles=14, tile_height=64
        )
        assert strip is not None
        assert strip.height == 64
        assert strip.width > strip.height * 4
        arr = np.asarray(strip)
        assert float(arr.mean()) > 20.0
        # Left tile vs right tile reflect linear frame progression
        left_px = arr[32, 20].astype(np.float32)
        right_px = arr[32, arr.shape[1] - 20].astype(np.float32)
        assert float(np.abs(left_px - right_px).sum()) > 100.0

        # Tier 2 forced PyAV fallback when FFmpeg helper returns None
        with patch.object(extend, "_filmstrip_tiles_from_video", return_value=None):
            strip_pyav = spot_repair.extract_timeline_filmstrip(
                ckpt, allowed_roots=[tmp_path], num_tiles=14, tile_height=64
            )
        assert strip_pyav is not None
        assert strip_pyav.height == 64
        assert strip_pyav.width > strip_pyav.height * 4
        assert float(np.asarray(strip_pyav).mean()) > 20.0

    # Tier 3 forced TAEH3 fallback when companion MP4 unavailable
    fake_tiles = [Image.new("RGB", (width, height), (i * 15, 80, 220 - i * 12)) for i in range(14)]
    with (
        patch.object(extend, "_filmstrip_tiles_from_video", return_value=None),
        patch.object(spot_repair, "_filmstrip_tiles_from_pyav", return_value=None),
        patch.object(extend, "_filmstrip_tiles_from_taeh3", return_value=fake_tiles),
    ):
        strip_tae = spot_repair.extract_timeline_filmstrip(
            ckpt, allowed_roots=[tmp_path], taesd_folder="dummy", num_tiles=14, tile_height=64
        )
    assert strip_tae is not None
    assert strip_tae.height == 64
    assert strip_tae.width > strip_tae.height * 4
    arr_tae = np.asarray(strip_tae)
    assert float(np.abs(arr_tae[32, 16].astype(float) - arr_tae[32, -16].astype(float)).sum()) > 100.0


def test_prepare_audio_repair_job_validation_and_summary(tmp_path):
    frames, width, height = 56, 64, 64
    lat_t = extend.latent_frames(frames)
    at = round(frames / 24.0 * extend.AUDIO_LATENTS_PER_SECOND)
    ckpt = tmp_path / "voice.h3full.safetensors"
    extend.save_checkpoint(
        ckpt,
        torch.zeros(1, 24, lat_t, height // 16, width // 16),
        torch.zeros(1, 32, 2, at),
        frames=frames, width=width, height=height, is_full=True, total_frames=frames,
    )
    spot_repair.clear_all_jobs()
    try:
        spec = spot_repair.SpotRepairSpec(mode="audio_repair", in_frame=12, out_frame=35, strength=1.0, steps=8)
        job = spot_repair.prepare_audio_repair_job(ckpt, spec, tab="txt2img")
        assert job.spec.mode == "audio_repair"
        assert job.spec.keyframes_b64 == {}
        assert job.spec.pin_audio is False
        assert "Audio Repair" in spot_repair.job_summary(job)
        assert "f12–f35" in spot_repair.job_summary(job)
        assert spot_repair.is_in_place_repair_mode(job.spec.mode) is True

        # Out-of-range rejected
        with pytest.raises(spot_repair.H3Error):
            spot_repair.prepare_audio_repair_job(
                ckpt, spot_repair.SpotRepairSpec(mode="audio_repair", in_frame=10, out_frame=frames), tab="txt2img"
            )

        # Silent source rejects partial range, allows full clip
        silent = tmp_path / "silent.h3full.safetensors"
        extend.save_checkpoint(
            silent,
            torch.zeros(1, 24, lat_t, height // 16, width // 16),
            None,
            frames=frames, width=width, height=height, is_full=True, total_frames=frames,
        )
        with pytest.raises(spot_repair.H3Error):
            spot_repair.prepare_audio_repair_job(
                silent, spot_repair.SpotRepairSpec(mode="audio_repair", in_frame=10, out_frame=20), tab="txt2img"
            )
        full_job = spot_repair.prepare_audio_repair_job(
            silent, spot_repair.SpotRepairSpec(mode="audio_repair", in_frame=0, out_frame=frames - 1), tab="txt2img"
        )
        assert full_job.spec.mode == "audio_repair"
    finally:
        spot_repair.clear_all_jobs()


def test_build_audio_repair_sigmas_pdd_full_strength():
    spec_full = spot_repair.SpotRepairSpec(mode="audio_repair", in_frame=0, out_frame=20, strength=1.0, steps=8)
    sigmas = spot_repair._build_audio_repair_sigmas(spec_full, 12.0, pdd_heads=32)
    assert len(sigmas) == 8
    assert abs(sigmas[0] - 1.0) < 1e-6
    assert all(sigmas[i] > sigmas[i + 1] for i in range(len(sigmas) - 1))

    spec_part = spot_repair.SpotRepairSpec(mode="audio_repair", in_frame=0, out_frame=20, strength=0.6, steps=3)
    sigmas_p = spot_repair._build_audio_repair_sigmas(spec_part, 12.0, pdd_heads=32)
    assert len(sigmas_p) == 3
    assert sigmas_p[0] < 1.0


def test_run_audio_repair_preserves_video_and_unmasked_audio_multi_window(tmp_path):
    frames, width, height = 73, 64, 64
    lat_t = extend.latent_frames(frames)  # 22
    at = round(frames / 24.0 * extend.AUDIO_LATENTS_PER_SECOND)  # 122
    src_v = torch.arange(lat_t, dtype=torch.float32).view(1, 1, lat_t, 1, 1).expand(1, 24, lat_t, 4, 4).clone()
    src_a = torch.arange(at, dtype=torch.float32).view(1, 1, 1, at).expand(1, 32, 2, at).clone()
    ckpt = tmp_path / "scene.h3full.safetensors"
    extend.save_checkpoint(
        ckpt, src_v, src_a, frames=frames, width=width, height=height, is_full=True, total_frames=frames
    )

    spec = spot_repair.SpotRepairSpec(mode="audio_repair", in_frame=24, out_frame=48, strength=1.0, steps=8)
    job = spot_repair.prepare_audio_repair_job(ckpt, spec, tab="txt2img")
    seen_masks = []
    seen_prev_prefix = []

    def _fake_runner(seg_v, seg_a, audio_mask, **_kw):
        seen_masks.append(audio_mask.clone())
        seen_prev_prefix.append(seg_a.clone())
        return torch.where(audio_mask > 0, torch.full_like(seg_a, 999.0), seg_a)

    # Force max_lat_override=12 so the span splits across 2 windows.
    rep_v, rep_a, saved_ckpt, _out_mp4 = spot_repair.run_spot_repair(
        job, max_lat_override=12, sampler_runner=_fake_runner, output_dir=tmp_path
    )
    assert "audiorepair" in Path(saved_ckpt).name
    torch.testing.assert_close(rep_v, src_v, atol=0.0, rtol=0.0)
    rep_a_start = round(24 / 24.0 * extend.AUDIO_LATENTS_PER_SECOND)
    rep_a_end = round(49 / 24.0 * extend.AUDIO_LATENTS_PER_SECOND)
    # Audio outside [rep_a_start, rep_a_end) is bit-exact untouched.
    torch.testing.assert_close(rep_a[..., :rep_a_start], src_a[..., :rep_a_start], atol=0.0, rtol=0.0)
    torch.testing.assert_close(rep_a[..., rep_a_end:], src_a[..., rep_a_end:], atol=0.0, rtol=0.0)
    # Audio inside [rep_a_start, rep_a_end) was replaced with 999.0.
    assert bool((rep_a[..., rep_a_start:rep_a_end] == 999.0).all())
    assert len(seen_masks) >= 1
    assert all(bool((m == 0).any() or (rep_a_start == 0 and rep_a_end == at)) for m in seen_masks)
    spot_repair.clear_all_jobs()


def test_run_audio_repair_segment_sets_video_mask_zero_and_audio_mask(tmp_path):
    from unittest.mock import patch

    from forge_h3 import sampler_hooks
    from forge_h3.native.streams import StreamShapes

    seg_v = torch.full((1, 24, 7, 4, 4), 3.0, dtype=torch.float32)
    seg_a = torch.full((1, 32, 2, 37), 5.0, dtype=torch.float32)
    audio_mask = torch.zeros((1, 1, 2, 37), dtype=torch.float32)
    audio_mask[:, :, :, 10:20] = 1.0
    shapes = StreamShapes(video=(1, 24, 7, 4, 4), audio=(1, 32, 2, 37))

    class _Eng:
        video_shift = 12.0
        audio_shift = 3.0
        generation = None

        def prepare(self, *_a, **_k):
            self.generation = types.SimpleNamespace(shapes=shapes, audio_scale=4.0, pinned_audio=None)
            return (1, 1, shapes.video_size + 32 * 2 * 37)

        def pdd_heads(self):
            return 32

    eng = _Eng()
    captured = {}

    def _fake_euler(_p, _e, **kw):
        captured["video_mask"] = kw["video_mask"].clone()
        captured["audio_mask"] = kw["audio_mask"].clone()
        captured["pinned_audio"] = eng.generation.pinned_audio.clone()
        out_a_scaled = torch.full_like(seg_a, 7.0 * 4.0)
        return shapes.pack(seg_v, out_a_scaled)

    from forge_h3 import continuation_runner

    spec = spot_repair.SpotRepairSpec(mode="audio_repair", in_frame=0, out_frame=21, strength=1.0, steps=8)
    with (
        patch.object(sampler_hooks, "run_masked_euler_pass", side_effect=_fake_euler),
        patch.object(continuation_runner, "is_interrupted", return_value=False),
    ):
        out_a = spot_repair._run_audio_repair_segment(
            seg_v, seg_a, audio_mask,
            p=types.SimpleNamespace(), engine=eng, spec=spec,
            width=64, height=64, seed=42, cur_c=None, cur_uc=None, image_cond=None,
            setup_attention_fn=lambda _p: None, reserve_video_fn=lambda _p: None,
            reserve_low_rank_fn=None, init_dev=torch.device("cpu"), init_dtype=torch.float32,
        )
    assert bool((captured["video_mask"] == 0.0).all())
    torch.testing.assert_close(captured["audio_mask"], audio_mask)
    torch.testing.assert_close(captured["pinned_audio"], seg_a)
    torch.testing.assert_close(out_a[..., :10], seg_a[..., :10])
    torch.testing.assert_close(out_a[..., 10:20], torch.full_like(out_a[..., 10:20], 7.0))
    torch.testing.assert_close(out_a[..., 20:], seg_a[..., 20:])


def test_mask_noise_for_pin_and_audio_denoise_mask_integration():
    from forge_h3 import sampler_hooks
    from forge_h3.native.streams import StreamShapes

    shapes = StreamShapes(video=(1, 24, 7, 4, 4), audio=(1, 32, 2, 37))
    raw_v = torch.randn(*shapes.video)
    raw_a = torch.randn(*shapes.audio)
    raw_noise = shapes.pack(raw_v, raw_a)
    pin_v = torch.full_like(raw_v, 2.0)
    pin_a = torch.full_like(raw_a, 3.0)
    vm = torch.zeros((1, 1, 7, 4, 4))
    am = torch.zeros((1, 1, 2, 37))
    am[:, :, :, 10:20] = 1.0
    masked = sampler_hooks.mask_noise_for_pin(
        shapes, raw_noise, pin_v, vm, device=torch.device("cpu"), dtype=torch.float32,
        pinned_audio=pin_a, audio_mask=am, audio_scale=4.0,
    )
    mv, ma = shapes.unpack(masked)
    torch.testing.assert_close(mv, pin_v)
    torch.testing.assert_close(ma[..., :10], torch.full_like(ma[..., :10], 12.0))
    torch.testing.assert_close(ma[..., 10:20], raw_a[..., 10:20])
    torch.testing.assert_close(ma[..., 20:], torch.full_like(ma[..., 20:], 12.0))


def test_generation_request_allow_long_frames():
    from forge_h3.contracts import GenerationRequest, H3Error

    # 515 = 17*30 + 5 > 362
    with pytest.raises(H3Error):
        GenerationRequest(width=256, height=256, frames=515, output="Video", include_audio=True)
    req = GenerationRequest(
        width=256, height=256, frames=515, output="Video", include_audio=True, allow_long_frames=True
    )
    assert req.frames == 515
    # Non-grid length is still rejected even when allow_long_frames=True
    with pytest.raises(H3Error):
        GenerationRequest(
            width=256, height=256, frames=500, output="Video", include_audio=True, allow_long_frames=True
        )


def test_media_remux_video_with_audio_flags_and_real_ffmpeg_smoke(tmp_path):
    import shutil
    import subprocess
    from unittest.mock import patch

    from forge_h3 import media

    src = tmp_path / "src.mp4"
    dst = tmp_path / "out.mp4"
    src.write_bytes(b"fake")
    audio = np.zeros((2, 32000), dtype=np.float32)
    recorded = []

    def _fake_run(cmd, **_kw):
        recorded.append(list(cmd))
        Path(cmd[-1]).write_bytes(b"muxed")
        return types.SimpleNamespace(returncode=0, stderr=b"")

    with (
        patch.object(media, "find_ffmpeg", return_value="ffmpeg"),
        patch.object(subprocess, "run", side_effect=_fake_run),
    ):
        out = media.remux_video_with_audio(src, audio, dst, infotext="H3 Audio Repair")
    assert out == str(dst.resolve())
    cmd = recorded[0]
    assert "-c:v" in cmd and cmd[cmd.index("-c:v") + 1] == "copy"
    assert "-c:a" in cmd and cmd[cmd.index("-c:a") + 1] == "aac"
    assert "-shortest" in cmd
    assert "comment=H3 Audio Repair" in cmd

    ffmpeg_exe = shutil.which("ffmpeg")
    if ffmpeg_exe:
        real_src = tmp_path / "real.mp4"
        real_dst = tmp_path / "real_out.mp4"
        gen = subprocess.run(
            [
                ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "testsrc=duration=1:size=128x96:rate=24",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(real_src),
            ],
            capture_output=True,
            check=False,
        )
        assert gen.returncode == 0, gen.stderr.decode("utf-8", "replace")
        res = media.remux_video_with_audio(real_src, audio, real_dst, ffmpeg=ffmpeg_exe, infotext="smoke")
        assert Path(res).is_file() and Path(res).stat().st_size > 500


def test_install_repair_sampler_sets_remux_flags_for_long_audio_repair(tmp_path):
    from unittest.mock import patch

    from forge_h3.native.streams import StreamShapes
    from forge_h3.run_state import H3RunState

    frames, width, height = 413, 64, 64  # 17*24 + 5 > 362
    lat_t = extend.latent_frames(frames)
    at = round(frames / 24.0 * extend.AUDIO_LATENTS_PER_SECOND)
    ckpt = tmp_path / "long.h3full.safetensors"
    mp4 = tmp_path / "long.mp4"
    mp4.write_bytes(b"mp4")
    extend.save_checkpoint(
        ckpt,
        torch.zeros(1, 24, lat_t, height // 16, width // 16),
        torch.zeros(1, 32, 2, at),
        frames=frames, width=width, height=height, is_full=True, total_frames=frames,
        previous_video=mp4.name,
    )
    job = spot_repair.prepare_audio_repair_job(
        ckpt,
        spot_repair.SpotRepairSpec(mode="audio_repair", in_frame=100, out_frame=200, strength=1.0, steps=8),
        tab="txt2img",
    )
    shapes = StreamShapes(video=(1, 24, lat_t, height // 16, width // 16), audio=(1, 32, 2, at))

    class _Eng:
        generation = None

        def prepare(self, *_a, **_k):
            self.generation = types.SimpleNamespace(
                shapes=shapes, audio_scale=4.0, pinned_audio=None,
                skip_video_decode=False, skip_audio_decode=True,
            )

    class _Sampler:
        def sample(self, *_a, **_k):
            return None

    eng = _Eng()
    p = types.SimpleNamespace(sampler=_Sampler(), seeds=[42], extra_generation_params={}, h3_state=H3RunState())
    spot_repair.install_repair_sampler(
        p, types.SimpleNamespace(), job, eng,
        setup_attention_fn=lambda _p: None, reserve_video_fn=lambda _p: None,
        allowed_roots=(tmp_path,),
    )
    fake_out = (torch.zeros(1, 24, lat_t, 4, 4), torch.zeros(1, 32, 2, at), str(tmp_path / "saved.h3full.safetensors"), str(mp4))
    with patch.object(spot_repair, "run_spot_repair", return_value=fake_out):
        packed = p.sampler.sample(p, torch.zeros(1, 1, 1, 8), "c", "uc")
    assert packed is not None
    assert p.h3_state.spot_repair.remux_source_mp4 == str(mp4.resolve())
    assert eng.generation.skip_video_decode is True
    assert eng.generation.skip_audio_decode is False
    spot_repair.clear_all_jobs()
