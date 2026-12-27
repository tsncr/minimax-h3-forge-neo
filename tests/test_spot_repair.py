"""Memory-efficiency and streaming tests for forge_h3.spot_repair."""

from __future__ import annotations

import shutil
import subprocess
import tracemalloc
from unittest import mock

import av
import numpy as np
import pytest
import torch

from forge_h3 import extend, spot_repair


def _mask_b64(mask_hw: np.ndarray) -> str:
    return spot_repair.encode_mask_b64(mask_hw)


# ---------------------------------------------------------------------------
# Streaming latent mask compilation & area calculation parity + low peak RAM
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("invert", [False, True])
def test_compile_latent_mask_streaming_matches_dense_single_keyframe(invert):
    frames, h, w = 73, 64, 96
    lat_t, lat_h, lat_w = extend.latent_frames(frames), h // 16, w // 16
    m = np.zeros((h, w), dtype=np.float32)
    m[16:48, 24:72] = 1.0
    kfs = {"20": _mask_b64(m)}

    dense = spot_repair.interpolate_mask_sequence(
        kfs, frames, w, h, in_frame=18, out_frame=50, grow_px=3, feather_px=2, temporal_fade=4, invert=invert
    )
    expected_lat = spot_repair.compile_latent_mask(dense, lat_t, lat_h, lat_w)
    streamed_lat = spot_repair.compile_latent_mask_from_keyframes(
        kfs, frames, w, h, lat_t, lat_h, lat_w,
        in_frame=18, out_frame=50, grow_px=3, feather_px=2, temporal_fade=4, invert=invert,
    )

    assert streamed_lat.shape == expected_lat.shape
    assert torch.allclose(streamed_lat, expected_lat, atol=1e-5)
    # Exact zero tokens stay bit-exact zero
    assert torch.equal(streamed_lat == 0.0, expected_lat == 0.0)

    expected_area = spot_repair.compute_mask_area_pct(dense, 18, 50)
    streamed_area = spot_repair.compute_mask_area_pct_from_keyframes(
        kfs, frames, w, h, in_frame=18, out_frame=50, grow_px=3, feather_px=2, temporal_fade=4, invert=invert
    )
    assert abs(streamed_area - expected_area) < 1e-4


def test_compile_latent_mask_streaming_matches_dense_multi_keyframe_and_empty():
    frames, h, w = 56, 64, 64
    lat_t, lat_h, lat_w = extend.latent_frames(frames), 4, 4
    m0 = np.zeros((h, w), dtype=np.float32)
    m0[16:32, 8:24] = 1.0
    m1 = np.zeros((h, w), dtype=np.float32)
    m1[24:48, 36:56] = 1.0
    kfs = {"10": _mask_b64(m0), "35": _mask_b64(m1)}

    dense = spot_repair.interpolate_mask_sequence(
        kfs, frames, w, h, in_frame=5, out_frame=45, grow_px=2, feather_px=2, temporal_fade=3
    )
    expected = spot_repair.compile_latent_mask(dense, lat_t, lat_h, lat_w)
    streamed = spot_repair.compile_latent_mask_from_keyframes(
        kfs, frames, w, h, lat_t, lat_h, lat_w,
        in_frame=5, out_frame=45, grow_px=2, feather_px=2, temporal_fade=3,
    )
    assert torch.allclose(streamed, expected, atol=1e-5)
    assert torch.equal(streamed == 0.0, expected == 0.0)

    # Empty keyframes with invert=True and invert=False
    for inv in (False, True):
        dense_e = spot_repair.interpolate_mask_sequence({}, frames, w, h, in_frame=10, out_frame=30, invert=inv)
        exp_e = spot_repair.compile_latent_mask(dense_e, lat_t, lat_h, lat_w)
        str_e = spot_repair.compile_latent_mask_from_keyframes(
            {}, frames, w, h, lat_t, lat_h, lat_w, in_frame=10, out_frame=30, invert=inv
        )
        assert torch.allclose(str_e, exp_e, atol=1e-5)
        assert torch.equal(str_e == 0.0, exp_e == 0.0)


def test_compile_latent_mask_from_keyframes_stays_low_ram_for_large_clip():
    # A dense [400, 512, 512] float32 buffer would allocate 400 MiB (> 419 MB).
    # Streaming downsampling must keep peak Python/NumPy heap well under 20 MiB!
    frames, h, w = 400, 512, 512
    lat_t, lat_h, lat_w = extend.latent_frames(frames), h // 16, w // 16
    m = np.zeros((h, w), dtype=np.float32)
    m[128:384, 128:384] = 1.0
    kfs = {"100": _mask_b64(m)}

    tracemalloc.start()
    try:
        out = spot_repair.compile_latent_mask_from_keyframes(
            kfs, frames, w, h, lat_t, lat_h, lat_w, in_frame=80, out_frame=320, temporal_fade=4
        )
        _cur, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert out.shape == (1, 1, lat_t, lat_h, lat_w)
    assert float(out.max()) > 0.9
    # Must be tiny compared to the 400 MiB dense volume
    assert peak_bytes < 20 * 1024 * 1024, f"Peak traced RAM too high: {peak_bytes / (1024 * 1024):.1f} MiB"


def test_run_spot_repair_avoids_dense_mask_materialization(tmp_path):
    frames, w, h = 73, 64, 64
    lat_t = extend.latent_frames(frames)
    gen = torch.Generator().manual_seed(7)
    v_lat = torch.randn((1, 24, lat_t, h // 16, w // 16), generator=gen, dtype=torch.float32)
    ckpt = tmp_path / "src.h3full.safetensors"
    extend.save_checkpoint(ckpt, v_lat, None, frames=frames, width=w, height=h, is_full=True, total_frames=frames)

    m = np.zeros((h, w), dtype=np.float32)
    m[16:48, 16:48] = 1.0
    spec = spot_repair.SpotRepairSpec(mode="repair", in_frame=20, out_frame=40, keyframes_b64={"20": _mask_b64(m)})

    with mock.patch.object(spot_repair, "interpolate_mask_sequence", side_effect=AssertionError("dense mask allocated")):
        job = spot_repair.prepare_repair_job(ckpt, spec, tab="txt2img")
        assert abs(job.area_pct - 25.0) < 0.5
        repaired_v, _a, saved_ckpt, _mp4 = spot_repair.run_spot_repair(
            job,
            output_dir=tmp_path,
            sampler_runner=lambda seg_v, seg_m, seg_a, **kw: seg_v + 5.0,
        )

    assert repaired_v.shape == v_lat.shape
    assert (tmp_path / saved_ckpt).is_file()
    # Unmasked tokens remain bit-exact
    lat_m = spot_repair.compile_latent_mask_from_keyframes(
        spec.keyframes_b64, frames, w, h, lat_t, h // 16, w // 16, in_frame=20, out_frame=40
    )
    assert torch.equal(repaired_v[lat_m.expand_as(repaired_v) == 0], v_lat[lat_m.expand_as(v_lat) == 0])
    assert not torch.equal(repaired_v[lat_m.expand_as(repaired_v) > 0], v_lat[lat_m.expand_as(v_lat) > 0])


# ---------------------------------------------------------------------------
# Streaming 1-channel gray FFmpeg mask MP4 export
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg required")
def test_export_mask_video_streams_gray_frames_to_ffmpeg_stdin(tmp_path):
    masks = np.zeros((14, 33, 47), dtype=np.float32)
    masks[3:10, 8:24, 12:36] = 1.0
    out_mp4 = tmp_path / "gray_mask.mp4"

    real_popen = subprocess.Popen
    captured_cmds: list[list[str]] = []
    written_chunks: list[tuple[type, int]] = []

    class _SpyStdin:
        def __init__(self, inner):
            self._inner = inner

        def write(self, data):
            written_chunks.append((type(data), len(data)))
            return self._inner.write(data)

        def close(self):
            return self._inner.close()

    def _spy_popen(cmd, **kw):
        captured_cmds.append(cmd)
        proc = real_popen(cmd, **kw)
        if proc.stdin is not None:
            proc.stdin = _SpyStdin(proc.stdin)
        return proc

    with mock.patch("forge_h3.spot_repair.subprocess.Popen", side_effect=_spy_popen):
        saved = spot_repair.export_mask_video(masks, out_mp4, fps=24, ffmpeg=shutil.which("ffmpeg"))

    assert saved == str(out_mp4.resolve())
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    # Uses 1-channel gray input (never rgb24) and fast x264 preset
    pix_indices = [i for i, tok in enumerate(cmd) if tok == "-pix_fmt"]
    assert cmd[pix_indices[0] + 1] == "gray"
    assert "rgb24" not in cmd
    assert "-preset" in cmd and cmd[cmd.index("-preset") + 1] == "fast"
    # Streamed 14 individual 1-channel frames (33*47 = 1551 bytes each) via memoryview
    assert written_chunks == [(memoryview, 33 * 47)] * 14
    # No stray temp or log files
    assert list(tmp_path.iterdir()) == [out_mp4]

    with av.open(str(out_mp4), mode="r") as container:
        decoded = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    assert len(decoded) == 14
    assert decoded[0].shape == (34, 48, 3)
    assert float(decoded[0].mean()) < 10.0
    assert float(decoded[6][16, 24].mean()) > 200.0
    assert float(decoded[12].mean()) < 10.0


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg required")
def test_prepare_controlnet_job_streams_mask_without_dense_allocation(tmp_path):
    frames, w, h = 39, 64, 64
    lat_t = extend.latent_frames(frames)
    ckpt = tmp_path / "cn_src.h3full.safetensors"
    extend.save_checkpoint(
        ckpt, torch.zeros((1, 24, lat_t, h // 16, w // 16)), None,
        frames=frames, width=w, height=h, is_full=True, total_frames=frames,
    )
    m = np.zeros((h, w), dtype=np.float32)
    m[16:48, 16:48] = 1.0
    spec = spot_repair.SpotRepairSpec(mode="controlnet", in_frame=5, out_frame=25, keyframes_b64={"5": _mask_b64(m)})

    with mock.patch.object(spot_repair, "interpolate_mask_sequence", side_effect=AssertionError("dense mask allocated")):
        job = spot_repair.prepare_controlnet_job(ckpt, spec, tab="txt2img", allowed_roots=[tmp_path], ffmpeg=shutil.which("ffmpeg"))

    assert job.mask_mp4 and (tmp_path / job.mask_mp4).is_file()
    with av.open(job.mask_mp4, mode="r") as container:
        decoded = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    assert len(decoded) == frames
    assert float(decoded[0].mean()) < 10.0
    assert float(decoded[15][32, 32].mean()) > 200.0
    assert float(decoded[35].mean()) < 10.0


def test_streaming_mask_cache_does_not_corrupt_alternating_ephemeral_frames():
    """Regression test: freshly allocated frames must never collide via freed CPython addresses."""
    frames, h, w = 22, 32, 32
    lat_t, lat_h, lat_w = extend.latent_frames(frames), 2, 2
    values = [0.2 if (i % 2 == 0) else 0.9 for i in range(frames)]

    def _ephemeral_iter(*args, **kwargs):
        for i, val in enumerate(values):
            # Yield a freshly allocated temporary array each iteration so CPython can recycle addresses.
            yield i, np.full((h, w), val, dtype=np.float32)

    dense = np.stack([np.full((h, w), val, dtype=np.float32) for val in values], axis=0)
    expected_lat = spot_repair.compile_latent_mask(dense, lat_t, lat_h, lat_w)

    with mock.patch.object(spot_repair, "iter_mask_frames", side_effect=_ephemeral_iter):
        got_lat = spot_repair.compile_latent_mask_from_keyframes(
            {}, frames, w, h, lat_t, lat_h, lat_w, in_frame=0, out_frame=frames - 1
        )
    assert torch.allclose(got_lat, expected_lat, atol=1e-6)

    with mock.patch.object(spot_repair, "iter_mask_frames", side_effect=_ephemeral_iter):
        stream = spot_repair._MaskSequenceStream({}, frames, w, h, in_frame=0, out_frame=frames - 1)
        got_u8 = [frame.copy() for frame in stream.iter_uint8_frames()]
    expected_u8 = [round(v * 255.0) for v in values]
    assert [int(f[0, 0]) for f in got_u8] == expected_u8
