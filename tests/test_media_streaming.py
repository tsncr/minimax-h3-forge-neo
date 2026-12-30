"""Tests for StreamingVideoWriter, NVENC detection/fallback, and single-pass bridge stitching."""

from __future__ import annotations

import json
import shutil
import subprocess
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from forge_h3 import continuation_runner, media
from forge_h3.contracts import FPS, SAMPLE_RATE, GenerationCancelled, H3Error


def _ffprobe(path: str | Path) -> dict:
    out = subprocess.check_output(
        [
            shutil.which("ffprobe"),
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ]
    )
    return json.loads(out)


def _synthetic_frames(count: int, height: int = 64, width: int = 96, base_r: int = 40) -> np.ndarray:
    frames = np.zeros((count, height, width, 3), dtype=np.uint8)
    ramp = np.linspace(base_r, min(240, base_r + 120), count).astype(np.uint8)
    frames[..., 0] = ramp[:, None, None]
    frames[..., 1] = 128
    frames[..., 2] = 255 - ramp[:, None, None]
    return frames


def _synthetic_audio(num_frames: int, *, fps: int = FPS, sample_rate: int = SAMPLE_RATE, freq: float = 440.0) -> np.ndarray:
    n = round(num_frames / float(fps) * sample_rate)
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    wave = (np.sin(2.0 * np.pi * freq * t) * 0.15).astype(np.float32)
    return np.stack([wave, wave], axis=0)


# ---------------------------------------------------------------------------
# NVENC detection & fallback
# ---------------------------------------------------------------------------


def test_video_encoder_defaults_x264_and_respects_opt_in_nvenc(monkeypatch):
    fake_exe = "/fake/bin/ffmpeg-test"

    # 1. Default without Forge Settings / h3_use_nvenc=False -> libx264
    monkeypatch.setattr(media, "_nvenc_opted_in", lambda: False)
    assert media._video_encoder_args(fake_exe) == ["-c:v", "libx264", "-preset", "fast", "-crf", "18"]
    assert media._video_encoder_args(fake_exe, width=1920, height=1080) == [
        "-c:v", "libx264", "-preset", "fast", "-crf", "18"
    ]

    # 2. Opt-in h3_use_nvenc=True -> h264_nvenc with -rc vbr -b:v 0 for <=4096 px
    monkeypatch.setattr(media, "_nvenc_opted_in", lambda: True)
    assert media._video_encoder_args(fake_exe, width=1920, height=1080) == [
        "-c:v", "h264_nvenc", "-rc", "vbr", "-b:v", "0", "-preset", "p4", "-cq", "18"
    ]

    # 3. Explicit allow_nvenc=False always overrides opt-in
    assert media._video_encoder_args(fake_exe, width=1920, height=1080, allow_nvenc=False) == [
        "-c:v", "libx264", "-preset", "fast", "-crf", "18"
    ]


# ---------------------------------------------------------------------------
# StreamingVideoWriter end-to-end with real FFmpeg
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg/FFprobe required")
def test_streaming_video_writer_e2e_audio_metadata_and_pixel_parity(tmp_path):
    chunk1 = _synthetic_frames(12, 64, 96, base_r=20)
    chunk2 = _synthetic_frames(10, 64, 96, base_r=100)
    all_frames = np.concatenate([chunk1, chunk2], axis=0)
    audio = _synthetic_audio(len(all_frames))
    out_path = tmp_path / "streamed.mp4"

    with media.StreamingVideoWriter(fps=FPS, scratch_parent=tmp_path) as writer:
        assert writer.write_frames(np.empty((0, 64, 96, 3), dtype=np.uint8)) == 0
        assert writer.frame_count == 0
        assert writer.write_frames(chunk1) == 12
        # Test non-contiguous slice input as well
        assert writer.write_frames(chunk2[:, :, ::-1, :][:, :, ::-1, :]) == 10
        assert writer.frame_count == 22
        assert (writer.width, writer.height) == (96, 64)
        saved = writer.finalize(
            out_path,
            audio=audio,
            sample_rate=SAMPLE_RATE,
            metadata={"comment": "Seed: 42, H3 Stream: yes"},
        )

    assert saved == str(out_path.resolve())
    assert out_path.is_file()
    # Zero leftover scratch folders
    assert list(tmp_path.iterdir()) == [out_path]

    info = _ffprobe(out_path)
    v_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    a_stream = next(s for s in info["streams"] if s["codec_type"] == "audio")
    assert int(v_stream["nb_frames"]) == 22
    assert (int(v_stream["width"]), int(v_stream["height"])) == (96, 64)
    assert v_stream["r_frame_rate"] == "24/1"
    assert int(a_stream["channels"]) == 2
    assert info["format"]["tags"]["comment"] == "Seed: 42, H3 Stream: yes"

    # Verify decoded frames match streamed RGB content
    decoded = subprocess.check_output(
        [shutil.which("ffmpeg"), "-v", "error", "-i", str(out_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    decoded_arr = np.frombuffer(decoded, dtype=np.uint8).reshape(-1, 64, 96, 3)
    assert decoded_arr.shape == all_frames.shape
    assert float(np.abs(decoded_arr.astype(int) - all_frames.astype(int)).mean()) < 4.0

    # Verify decoded audio is non-silent
    decoded_a = subprocess.check_output(
        [shutil.which("ffmpeg"), "-v", "error", "-i", str(out_path), "-map", "0:a:0", "-f", "f32le", "-acodec", "pcm_f32le", "-"]
    )
    samples = np.frombuffer(decoded_a, dtype="<f4")
    assert float(np.sqrt(np.mean(samples**2))) > 0.05


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg/FFprobe required")
def test_streaming_video_writer_silent_and_str_metadata(tmp_path):
    frames = _synthetic_frames(15, 64, 64, base_r=60)
    out_path = tmp_path / "silent_stream.mp4"

    writer = media.StreamingVideoWriter(fps=FPS)
    writer.write_frames(frames[:7])
    writer.write_frames(frames[7:])
    writer.finalize(out_path, audio=None, metadata="Plain infotext")

    info = _ffprobe(out_path)
    assert [s["codec_type"] for s in info["streams"]] == ["video"]
    assert int(info["streams"][0]["nb_frames"]) == 15
    assert info["format"]["tags"]["comment"] == "Plain infotext"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg required")
def test_streaming_video_writer_abort_and_error_cleanup(tmp_path):
    writer = media.StreamingVideoWriter(fps=FPS, scratch_parent=tmp_path)
    writer.write_frames(_synthetic_frames(6, 64, 64))
    scratch_dir = writer._scratch_dir
    proc = writer._proc
    assert scratch_dir is not None and scratch_dir.is_dir()
    assert proc is not None

    writer.abort()
    # Idempotent second abort
    writer.abort()
    assert not scratch_dir.exists()
    assert proc.poll() is not None
    assert list(tmp_path.iterdir()) == []

    # Writing or finalizing after abort raises cleanly
    with pytest.raises(H3Error, match="already closed"):
        writer.write_frames(_synthetic_frames(2, 64, 64))
    with pytest.raises(H3Error, match="already closed"):
        writer.finalize(tmp_path / "never.mp4")

    # Context manager aborts on exception inside `with`
    with pytest.raises(RuntimeError, match="boom"):
        with media.StreamingVideoWriter(fps=FPS, scratch_parent=tmp_path) as w2:
            w2.write_frames(_synthetic_frames(4, 64, 64))
            raise RuntimeError("boom")
    assert list(tmp_path.iterdir()) == []

    # Cancellation during write_frames aborts cleanly
    calls = []
    with pytest.raises(GenerationCancelled):
        with media.StreamingVideoWriter(
            fps=FPS,
            scratch_parent=tmp_path,
            cancelled=lambda: calls.append(1) or len(calls) > 2,
        ) as w3:
            w3.write_frames(_synthetic_frames(8, 64, 64))
    assert list(tmp_path.iterdir()) == []

    # Mismatched dimensions mid-stream aborts cleanly
    with pytest.raises(H3Error, match="equal, even"):
        with media.StreamingVideoWriter(fps=FPS, scratch_parent=tmp_path) as w4:
            w4.write_frames(_synthetic_frames(3, 64, 64))
            w4.write_frames(_synthetic_frames(3, 64, 96))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg required")
def test_streaming_video_writer_uses_memoryview_zero_copy(tmp_path):
    written_types: list[type] = []
    real_popen = subprocess.Popen

    class _SpyStdin:
        def __init__(self, inner):
            self._inner = inner

        def write(self, data):
            written_types.append(type(data))
            return self._inner.write(data)

        def close(self):
            return self._inner.close()

    def _spy_popen(cmd, **kw):
        proc = real_popen(cmd, **kw)
        if proc.stdin is not None and "-i" in cmd and "pipe:0" in cmd and "-f" in cmd and "null" not in cmd:
            proc.stdin = _SpyStdin(proc.stdin)
        return proc

    out_path = tmp_path / "zerocopy.mp4"
    with mock.patch("forge_h3.media.subprocess.Popen", side_effect=_spy_popen):
        with media.StreamingVideoWriter(fps=FPS, scratch_parent=tmp_path) as writer:
            writer.write_frames(_synthetic_frames(5, 64, 64))
            writer.finalize(out_path)
    assert written_types == [memoryview] * 5
    assert out_path.is_file()


# ---------------------------------------------------------------------------
# Single-pass stitch_three_videos & _stitch_bridge
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg/FFprobe required")
@pytest.mark.parametrize(
    ("b_start", "b_end", "with_audio"),
    [
        (6, 6, True),
        (6, 6, False),
        (0, 6, True),
        (6, 0, True),
    ],
)
def test_stitch_bridge_single_pass_ffmpeg_e2e(tmp_path, b_start, b_end, with_audio):
    prev_path = tmp_path / "prev.mp4"
    end_path = tmp_path / "end.mp4"
    bridge_out = tmp_path / "bridge.mp4"

    # Build real start/end MP4s (24 frames each = 1.0s)
    prev_frames_n = 24
    end_frames_n = 24
    media.export_video(
        _synthetic_frames(prev_frames_n, 64, 64, base_r=20),
        _synthetic_audio(prev_frames_n, freq=330.0) if with_audio else None,
        prev_path,
    )
    media.export_video(
        _synthetic_frames(end_frames_n, 64, 64, base_r=140),
        _synthetic_audio(end_frames_n, freq=550.0) if with_audio else None,
        end_path,
    )

    # Bridge raw clip = 56 frames with 12-frame overlap on each end -> 32 trimmed middle frames
    overlap = 12
    raw_frames = _synthetic_frames(56, 64, 64, base_r=80)
    raw_audio = _synthetic_audio(56, freq=440.0) if with_audio else None
    export_frames = raw_frames[overlap:-overlap]
    overlap_samples = round(overlap / float(FPS) * SAMPLE_RATE)
    export_audio = raw_audio[:, overlap_samples:-overlap_samples] if raw_audio is not None else None
    media.export_video(export_frames, export_audio, bridge_out)

    # Count actual FFmpeg stitch_three_videos filter_complex invocations
    real_run = subprocess.run
    filter_complex_calls = []

    def _spy_run(cmd, **kw):
        if "-filter_complex" in cmd:
            filter_complex_calls.append(cmd)
        return real_run(cmd, **kw)

    processed = types.SimpleNamespace(comments="")
    # Use short prev/end only when testing asymmetric fade (when b_start == 0, pretend prev_total_frames == 4)
    prev_total = 4 if b_start == 0 else prev_frames_n
    end_total = 4 if b_end == 0 else end_frames_n
    blend = 6
    blend_samples = round(blend / float(FPS) * SAMPLE_RATE)

    with mock.patch("forge_h3.media.subprocess.run", side_effect=_spy_run):
        final_path, total_frames, stitched_prev = continuation_runner._stitch_bridge(
            str(bridge_out),
            raw_frames,
            raw_audio,
            export_frames,
            overlap,
            blend,
            overlap_samples,
            blend_samples,
            str(prev_path),
            prev_total,
            str(end_path),
            end_total,
            info_text="Bridge Single Pass",
            cancelled=lambda: False,
            processed=processed,
            ffmpeg="",
            export_video_fn=media.export_video,
            stitch_videos_fn=media.stitch_videos,
        )

    # Exactly ONE FFmpeg filter_complex pass (never two sequential passes!); audio muxes via 4th -i lossless WAV.
    assert len(filter_complex_calls) == 1
    cmd = filter_complex_calls[0]
    assert cmd.count("-i") == (4 if with_audio else 3)
    assert stitched_prev == str(prev_path)
    assert Path(final_path).is_file()
    assert total_frames == prev_total + len(export_frames) + end_total

    info = _ffprobe(final_path)
    v_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert int(v_stream["nb_frames"]) > len(export_frames)
    if with_audio:
        assert any(s["codec_type"] == "audio" for s in info["streams"])
    else:
        assert not any(s["codec_type"] == "audio" for s in info["streams"])
    assert info["format"]["tags"]["comment"] == "Bridge Single Pass"
    # Verify no temp sibling files left behind
    assert not list(tmp_path.glob("*-bridge-*.mp4"))


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg/FFprobe required")
def test_nvenc_4096_dim_guard_and_runtime_fallback(tmp_path, monkeypatch):
    exe = shutil.which("ffmpeg")
    assert exe
    monkeypatch.setattr(media, "_nvenc_opted_in", lambda: True)

    # <= 4096px selects h264_nvenc VBR CQ 18; > 4096px skips h264_nvenc cleanly
    assert media._video_encoder_args(exe, width=4096, height=2160) == [
        "-c:v", "h264_nvenc", "-rc", "vbr", "-b:v", "0", "-preset", "p4", "-cq", "18"
    ]
    assert media._video_encoder_args(exe, width=4098, height=2160) == ["-c:v", "libx264", "-preset", "fast", "-crf", "18"]
    assert media._video_encoder_args(exe, width=2048, height=4098) == ["-c:v", "libx264", "-preset", "fast", "-crf", "18"]

    # Runtime NVENC failure in export_video cleanly retries with libx264
    frames = _synthetic_frames(12, 64, 64)
    real_popen = subprocess.Popen
    export_encoders: list[str] = []

    def _fail_nvenc_popen(cmd, **kw):
        if "-c:v" in cmd:
            enc = cmd[cmd.index("-c:v") + 1]
            export_encoders.append(enc)
            if enc == "h264_nvenc":
                cmd = [c if c != "h264_nvenc" else "no-such-nvenc-encoder" for c in cmd]
        return real_popen(cmd, **kw)

    out_export = tmp_path / "fallback_export.mp4"
    with mock.patch("forge_h3.media.subprocess.Popen", side_effect=_fail_nvenc_popen):
        media.export_video(frames, None, out_export, ffmpeg=exe)
    assert export_encoders == ["h264_nvenc", "libx264"]
    assert out_export.is_file()
    assert int(_ffprobe(out_export)["streams"][0]["nb_frames"]) == 12

    # Runtime NVENC failure in StreamingVideoWriter (_start OSError and first-chunk BrokenPipeError) falls back to libx264
    stream_encoders_start: list[str] = []

    def _fail_nvenc_start(cmd, **kw):
        if "-c:v" in cmd:
            enc = cmd[cmd.index("-c:v") + 1]
            stream_encoders_start.append(enc)
            if enc == "h264_nvenc":
                raise OSError("nvenc unavailable")
        return real_popen(cmd, **kw)

    out_stream_start = tmp_path / "fallback_stream_start.mp4"
    with mock.patch("forge_h3.media.subprocess.Popen", side_effect=_fail_nvenc_start):
        with media.StreamingVideoWriter(fps=FPS, ffmpeg=exe, scratch_parent=tmp_path) as writer:
            writer.write_frames(frames)
            writer.finalize(out_stream_start)
    assert stream_encoders_start == ["h264_nvenc", "libx264", "copy"]
    assert int(_ffprobe(out_stream_start)["streams"][0]["nb_frames"]) == 12

    stream_encoders_pipe: list[str] = []

    def _fail_nvenc_pipe(cmd, **kw):
        if "-c:v" in cmd:
            enc = cmd[cmd.index("-c:v") + 1]
            stream_encoders_pipe.append(enc)
            if enc == "h264_nvenc":
                bad = mock.MagicMock()
                bad.stdin.write.side_effect = BrokenPipeError("nvenc session limit")
                bad.wait.return_value = 1
                bad.poll.return_value = 1
                return bad
        return real_popen(cmd, **kw)

    out_stream_pipe = tmp_path / "fallback_stream_pipe.mp4"
    with mock.patch("forge_h3.media.subprocess.Popen", side_effect=_fail_nvenc_pipe):
        with media.StreamingVideoWriter(fps=FPS, ffmpeg=exe, scratch_parent=tmp_path) as writer:
            writer.write_frames(frames)
            writer.finalize(out_stream_pipe)
    assert stream_encoders_pipe == ["h264_nvenc", "libx264", "copy"]
    assert int(_ffprobe(out_stream_pipe)["streams"][0]["nb_frames"]) == 12

    # Runtime NVENC failure in stitch_videos & stitch_three_videos cleanly retries with libx264
    seg1 = tmp_path / "s1.mp4"
    seg2 = tmp_path / "s2.mp4"
    seg3 = tmp_path / "s3.mp4"
    monkeypatch.setattr(media, "_nvenc_opted_in", lambda: False)
    media.export_video(_synthetic_frames(20, 64, 64, base_r=20), None, seg1, ffmpeg=exe)
    media.export_video(_synthetic_frames(20, 64, 64, base_r=80), None, seg2, ffmpeg=exe)
    media.export_video(_synthetic_frames(20, 64, 64, base_r=140), None, seg3, ffmpeg=exe)

    monkeypatch.setattr(media, "_nvenc_opted_in", lambda: True)
    real_run = subprocess.run
    stitch_encoders: list[str] = []

    def _fail_nvenc_run(cmd, **kw):
        if "-c:v" in cmd:
            enc = cmd[cmd.index("-c:v") + 1]
            stitch_encoders.append(enc)
            if enc == "h264_nvenc":
                return subprocess.CompletedProcess(cmd, 1, b"", b"nvenc session limit reached")
        return real_run(cmd, **kw)

    out_stitch2 = tmp_path / "fallback_stitch2.mp4"
    out_stitch3 = tmp_path / "fallback_stitch3.mp4"
    with mock.patch("forge_h3.media.subprocess.run", side_effect=_fail_nvenc_run):
        media.stitch_videos(seg1, seg2, out_stitch2, crossfade_frames=4, first_frames=20, ffmpeg=exe)
        media.stitch_three_videos(
            seg1, seg2, seg3, out_stitch3,
            crossfade_first=4, crossfade_second=4, first_frames=20, middle_frames=20, ffmpeg=exe,
        )
    assert stitch_encoders == ["h264_nvenc", "libx264", "h264_nvenc", "libx264"]
    assert out_stitch2.is_file()
    assert out_stitch3.is_file()


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg/FFprobe required")
def test_streaming_video_writer_infotext_and_privacy_empty_metadata(tmp_path):
    frames = _synthetic_frames(8, 64, 64, base_r=50)
    tagged = tmp_path / "tagged.mp4"
    clean = tmp_path / "clean.mp4"

    with media.StreamingVideoWriter(fps=FPS, scratch_parent=tmp_path) as w1:
        w1.write_frames(frames)
        w1.finalize(tagged, audio=None, infotext="Prompt text\nSteps: 8, Seed: 7")

    info_tagged = _ffprobe(tagged)
    assert info_tagged["format"]["tags"]["comment"] == "Prompt text\nSteps: 8, Seed: 7"

    # Empty infotext="" (privacy mode h3_embed_mp4_metadata=False) writes empty comment= like export_video
    seen_mux_cmds: list[list[str]] = []
    real_run = subprocess.run

    def _spy_run(cmd, **kw):
        seen_mux_cmds.append(list(cmd))
        return real_run(cmd, **kw)

    with mock.patch("forge_h3.media.subprocess.run", side_effect=_spy_run):
        with media.StreamingVideoWriter(fps=FPS, scratch_parent=tmp_path) as w2:
            w2.write_frames(frames)
            w2.finalize(clean, audio=None, metadata="")

    assert len(seen_mux_cmds) == 1
    cmd = seen_mux_cmds[0]
    assert "-metadata" in cmd
    assert cmd[cmd.index("-metadata") + 1] == "comment="
    info_clean = _ffprobe(clean)
    assert info_clean.get("format", {}).get("tags", {}).get("comment", "") == ""
