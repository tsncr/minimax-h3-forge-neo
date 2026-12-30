"""Energy-aware audio seam welding, RMS gain matching, cumulative budgeting, and lossless WAV sidecars."""

from __future__ import annotations

import os
import secrets
import subprocess
import wave
from pathlib import Path

import numpy as np

from .contracts import FPS, SAMPLE_RATE, H3Error

AUDIO_SIDECAR_SUFFIX = ".h3audio.wav"
SMART_AUDIO_SEAM_SETTING = "h3_smart_audio_seam"
LOSSLESS_AUDIO_SIDECAR_SETTING = "h3_lossless_audio_sidecar"
AUDIO_LATENTS_PER_SECOND = 40
GAIN_CLAMP = (0.707, 1.414)  # +/- 3 dB
GAIN_DECAY_SECONDS = 1.0


def _read_bool_setting(name: str, default: bool = True) -> bool:
    try:
        from modules import shared

        opts = getattr(shared, "opts", None)
        if opts is None:
            return default
        getter = getattr(opts, "get", None)
        if callable(getter):
            return bool(getter(name, default))
        return bool(getattr(opts, name, default))
    except Exception:
        return default


def smart_audio_seam_enabled() -> bool:
    """Return True when smart-weld low-energy splice + RMS gain matching is enabled (default True)."""
    return _read_bool_setting(SMART_AUDIO_SEAM_SETTING, True)


def lossless_audio_sidecar_enabled() -> bool:
    """Return True when lossless 32 kHz stereo PCM `.h3audio.wav` sidecars are enabled (default True)."""
    return _read_bool_setting(LOSSLESS_AUDIO_SIDECAR_SETTING, True)


def audio_sidecar_path_for(video_path: str | Path) -> Path:
    """Return the companion `.h3audio.wav` sidecar path for a generated MP4."""
    p = Path(video_path)
    return p.with_name(p.stem + AUDIO_SIDECAR_SUFFIX)


def _normalize_stereo(audio: np.ndarray, label: str = "audio") -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[0] not in (1, 2) or arr.shape[1] == 0:
        raise H3Error(f"H3 {label} must have shape [channels, samples] with one or two channels.")
    if not np.isfinite(arr).all():
        raise H3Error(f"H3 {label} contains NaN or Inf samples.")
    if arr.shape[0] == 1:
        return np.repeat(arr, 2, axis=0)
    return arr


def _align_samples(audio: np.ndarray, expected_samples: int | None) -> np.ndarray:
    if expected_samples is None or expected_samples <= 0:
        return audio
    target = int(expected_samples)
    if audio.shape[1] == target:
        return audio
    if audio.shape[1] > target:
        return audio[:, :target].copy()
    out = np.zeros((audio.shape[0], target), dtype=np.float32)
    out[:, : audio.shape[1]] = audio
    return out


def save_audio_sidecar(
    audio: np.ndarray,
    video_path: str | Path,
    *,
    expected_samples: int | None = None,
    sample_rate: int = SAMPLE_RATE,
) -> Path:
    """Atomically write a lossless 16-bit stereo PCM `.h3audio.wav` sidecar next to `video_path`."""
    target = audio_sidecar_path_for(video_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    stereo = _normalize_stereo(audio, "audio sidecar")
    aligned = _align_samples(stereo, expected_samples)
    sr = max(1, int(sample_rate or SAMPLE_RATE))
    pcm = np.rint(np.clip(aligned, -1.0, 1.0).T * 32767.0).astype("<i2")
    tmp = target.with_name(f".{target.name}.{secrets.token_hex(4)}.tmp")
    try:
        with wave.open(str(tmp), "wb") as writer:
            writer.setnchannels(2)
            writer.setsampwidth(2)
            writer.setframerate(sr)
            writer.writeframes(pcm.tobytes())
        os.replace(tmp, target)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def load_audio_sidecar(
    video_path: str | Path,
    *,
    expected_samples: int | None = None,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray | None:
    """Load a companion `.h3audio.wav` sidecar into float32 `[2, N]`, or None if absent/unusable."""
    sidecar = audio_sidecar_path_for(video_path)
    if not sidecar.is_file():
        return None
    sr = max(1, int(sample_rate or SAMPLE_RATE))
    try:
        with wave.open(str(sidecar), "rb") as reader:
            if reader.getframerate() != sr or reader.getsampwidth() != 2:
                return None
            channels = reader.getnchannels()
            if channels not in (1, 2):
                return None
            raw = reader.readframes(reader.getnframes())
    except (OSError, wave.Error, EOFError):
        return None
    if not raw:
        return None
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0
    if channels == 1:
        stereo = np.stack([pcm, pcm], axis=0)
    else:
        total_frames = pcm.size // 2
        if total_frames == 0:
            return None
        stereo = pcm[: total_frames * 2].reshape(total_frames, 2).T.copy()
    if not np.isfinite(stereo).all():
        return None
    if expected_samples is not None and expected_samples > 0:
        return _align_samples(stereo, expected_samples)
    return stereo


def decode_audio_pcm_from_video(
    video_path: str | Path,
    *,
    expected_samples: int | None = None,
    ffmpeg: str = "",
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray | None:
    """Decode audio from an MP4 once into stereo float32 `[2, N]` via FFmpeg, or None if silent/failed."""
    from . import media

    src = Path(video_path)
    if not src.is_file():
        return None
    sr = max(1, int(sample_rate or SAMPLE_RATE))
    try:
        executable = media.find_ffmpeg(ffmpeg)
        info = media.probe_video(src, executable)
        if not info.has_audio:
            return None
        cmd = [
            executable, "-v", "error", "-i", str(src),
            "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(sr), "-",
        ]
        result = subprocess.run(
            cmd, capture_output=True, check=False, timeout=180,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        return None
    if result.returncode != 0 or not result.stdout:
        return None
    data = np.frombuffer(result.stdout, dtype=np.float32)
    frames = data.size // 2
    if frames == 0:
        return None
    stereo = data[: frames * 2].reshape(frames, 2).T.copy()
    if not np.isfinite(stereo).all():
        return None
    if expected_samples is not None and expected_samples > 0:
        return _align_samples(stereo, expected_samples)
    return stereo


def load_or_decode_audio(
    video_path: str | Path,
    *,
    expected_samples: int | None = None,
    ffmpeg: str = "",
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray | None, bool]:
    """Return `(pcm_stereo, from_sidecar)`, preferring a lossless `.h3audio.wav` sidecar when present."""
    pcm = load_audio_sidecar(video_path, expected_samples=expected_samples, sample_rate=sample_rate)
    if pcm is not None:
        return pcm, True
    decoded = decode_audio_pcm_from_video(
        video_path, expected_samples=expected_samples, ffmpeg=ffmpeg, sample_rate=sample_rate
    )
    return decoded, False


def trim_audio_sidecar(
    src_video: str | Path,
    dst_video: str | Path,
    start_frame: int,
    keep_frames: int,
) -> Path | None:
    """Trim a companion `.h3audio.wav` sidecar to match a trimmed MP4 range; no-op if absent."""
    pcm = load_audio_sidecar(src_video)
    if pcm is None or keep_frames <= 0:
        return None
    s0 = max(0, round(int(start_frame) / float(FPS) * SAMPLE_RATE))
    s1 = round((int(start_frame) + int(keep_frames)) / float(FPS) * SAMPLE_RATE)
    if s0 >= pcm.shape[1] or s1 <= s0:
        return None
    sliced = pcm[:, s0 : min(s1, pcm.shape[1])]
    return save_audio_sidecar(sliced, dst_video, expected_samples=max(1, s1 - s0))


def cumulative_audio_latent_overlap(
    acc_steps: int,
    next_steps: int,
    target_total_frames: int,
    default_overlap_steps: int,
) -> int:
    """Choose the audio latent overlap step count from cumulative video frame position to stop drift."""
    if next_steps <= 1:
        return 0
    target_at = round(int(target_total_frames) / float(FPS) * AUDIO_LATENTS_PER_SECOND)
    desired_ov = int(acc_steps) + int(next_steps) - target_at
    lo = max(1, int(default_overlap_steps) - 1)
    hi = min(int(next_steps) - 1, int(default_overlap_steps) + 1)
    if lo > hi:
        return max(1, min(int(next_steps) - 1, int(default_overlap_steps)))
    return max(lo, min(hi, desired_ov))


def _mix_qsin(prev_seg: np.ndarray, next_seg: np.ndarray) -> np.ndarray:
    blend = prev_seg.shape[1]
    theta = (np.arange(1, blend + 1, dtype=np.float32) / float(blend + 1)) * (np.pi * 0.5)
    return np.clip(prev_seg * np.cos(theta)[None, :] + next_seg * np.sin(theta)[None, :], -1.0, 1.0)


def find_smart_weld_offset(
    prev_ov: np.ndarray,
    next_ov: np.ndarray,
    blend_samples: int,
    *,
    sample_rate: int = SAMPLE_RATE,
) -> int:
    """Pick the quietest low-energy offset inside an overlap window, snapped near a zero crossing."""
    ov_len = min(int(prev_ov.shape[1]), int(next_ov.shape[1]))
    blend = max(1, int(blend_samples))
    if ov_len <= blend:
        return 0
    margin = min((ov_len - blend) // 3, round(0.06 * sample_rate))
    lo = margin
    hi = ov_len - blend - margin
    if hi <= lo:
        lo, hi = 0, ov_len - blend
    p = prev_ov[:, :ov_len].astype(np.float32, copy=False)
    n = next_ov[:, :ov_len].astype(np.float32, copy=False)
    energy = 0.5 * (np.mean(p * p, axis=0) + np.mean(n * n, axis=0))
    csum = np.empty(ov_len + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(energy, dtype=np.float64, out=csum[1:])

    step = max(1, min(128, blend // 4))
    ks = np.arange(lo, hi + 1, step, dtype=np.int64)
    if ks[-1] != hi:
        ks = np.append(ks, hi)
    win_energy = (csum[ks + blend] - csum[ks]) / float(blend)
    mid = 0.5 * float(lo + hi)
    bias = 1e-6 * ((ks.astype(np.float64) - mid) / float(max(1, ov_len))) ** 2
    k_best = int(ks[int(np.argmin(win_energy + bias))])

    snap = min(96, margin) if margin > 0 else min(96, max(0, (hi - lo) // 2))
    if snap > 0:
        s_lo = max(lo, k_best - snap)
        s_hi = min(hi, k_best + snap)
        half = blend // 2
        mono = np.mean(p, axis=0)
        z_region = np.abs(mono[s_lo + half : s_hi + half + 1])
        if z_region.size > 0:
            k_best = s_lo + int(np.argmin(z_region))
    return max(0, min(ov_len - blend, k_best))


def match_seam_gain(
    prev_before: np.ndarray,
    next_audio: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
    clamp: tuple[float, float] = GAIN_CLAMP,
    decay_seconds: float = GAIN_DECAY_SECONDS,
) -> np.ndarray:
    """Smoothly match `next_audio`'s starting RMS level to `prev_before`'s ending RMS, decaying to 1.0."""
    if prev_before.shape[1] == 0 or next_audio.shape[1] == 0:
        return next_audio
    win = min(round(0.15 * sample_rate), prev_before.shape[1], next_audio.shape[1])
    if win < 32:
        return next_audio
    rms_prev = float(np.sqrt(np.mean(prev_before[:, -win:].astype(np.float32) ** 2)))
    rms_next = float(np.sqrt(np.mean(next_audio[:, :win].astype(np.float32) ** 2)))
    if rms_prev < 1e-3 or rms_next < 1e-3:
        return next_audio
    ratio = rms_prev / rms_next
    if abs(ratio - 1.0) <= 0.06:
        return next_audio
    gain = float(np.clip(ratio, clamp[0], clamp[1]))
    decay_n = min(next_audio.shape[1], max(1, round(decay_seconds * sample_rate)))
    out = next_audio.astype(np.float32, copy=True)
    t = np.arange(decay_n, dtype=np.float32) / float(decay_n)
    curve = 1.0 + (gain - 1.0) * 0.5 * (1.0 + np.cos(np.pi * t))
    out[:, :decay_n] = np.clip(out[:, :decay_n] * curve[None, :], -1.0, 1.0)
    return out


def smart_weld_append(
    prev_audio: np.ndarray,
    next_audio: np.ndarray,
    overlap_samples: int,
    crossfade_samples: int,
    *,
    gain_match: bool = True,
    smart_weld: bool = True,
) -> np.ndarray:
    """Append `next_audio` onto `prev_audio` with exact length `len(prev) + len(next) - overlap_samples`."""
    prev = np.asarray(prev_audio, dtype=np.float32)
    nxt = np.asarray(next_audio, dtype=np.float32)
    if prev.ndim != 2 or nxt.ndim != 2 or prev.shape[0] != nxt.shape[0]:
        raise H3Error("Cannot stitch H3 continuation audio with mismatched channel layouts.")
    if overlap_samples < 0 or overlap_samples >= nxt.shape[1]:
        raise H3Error(f"Invalid audio overlap ({overlap_samples}) for clip with {nxt.shape[1]} samples.")
    if overlap_samples == 0 or crossfade_samples <= 0 or prev.shape[1] == 0:
        return np.concatenate([prev, nxt[:, overlap_samples:]], axis=1)

    if prev.shape[1] < overlap_samples:
        blend = max(0, min(int(crossfade_samples), prev.shape[1], overlap_samples))
        if blend == 0:
            return np.concatenate([prev, nxt[:, overlap_samples:]], axis=1)
        tail_in = nxt[:, overlap_samples - blend :]
        if gain_match:
            tail_in = match_seam_gain(prev[:, :-blend], tail_in)
        mixed = _mix_qsin(prev[:, -blend:], tail_in[:, :blend])
        return np.concatenate([prev[:, :-blend], mixed, tail_in[:, blend:]], axis=1)

    ov = overlap_samples
    blend = max(0, min(int(crossfade_samples), ov))
    if blend == 0:
        return np.concatenate([prev, nxt[:, ov:]], axis=1)

    k = (
        find_smart_weld_offset(prev[:, -ov:], nxt[:, :ov], blend)
        if smart_weld
        else (ov - blend)
    )
    split = prev.shape[1] - ov + k
    prev_prefix = prev[:, :split]
    next_from_k = nxt[:, k:]
    if gain_match:
        next_from_k = match_seam_gain(prev_prefix, next_from_k)
    mixed = _mix_qsin(prev[:, split : split + blend], next_from_k[:, :blend])
    return np.concatenate([prev_prefix, mixed, next_from_k[:, blend:]], axis=1)


def smart_weld_prepend(
    prev_audio: np.ndarray,
    acc_audio: np.ndarray,
    overlap_samples: int,
    crossfade_samples: int,
    *,
    gain_match: bool = True,
    smart_weld: bool = True,
) -> np.ndarray:
    """Prepend `prev_audio` before `acc_audio` with exact length `len(prev) - overlap_samples + len(acc)`."""
    prev = np.asarray(prev_audio, dtype=np.float32)
    acc = np.asarray(acc_audio, dtype=np.float32)
    if prev.ndim != 2 or acc.ndim != 2 or prev.shape[0] != acc.shape[0]:
        raise H3Error("Cannot stitch H3 continuation audio with mismatched channel layouts.")
    if overlap_samples < 0 or overlap_samples >= prev.shape[1]:
        raise H3Error(f"Invalid audio overlap ({overlap_samples}) for clip with {prev.shape[1]} samples.")
    ov_start = prev.shape[1] - overlap_samples
    if overlap_samples == 0 or crossfade_samples <= 0 or acc.shape[1] == 0:
        return np.concatenate([prev[:, :ov_start], acc], axis=1)

    if acc.shape[1] < overlap_samples:
        blend = max(0, min(int(crossfade_samples), overlap_samples, acc.shape[1]))
        if blend == 0:
            return np.concatenate([prev[:, :ov_start], acc], axis=1)
        head_new = prev[:, :ov_start]
        acc_in = match_seam_gain(head_new, acc) if gain_match else acc
        mixed = _mix_qsin(prev[:, ov_start : ov_start + blend], acc_in[:, :blend])
        return np.concatenate([head_new, mixed, acc_in[:, blend:]], axis=1)

    ov = overlap_samples
    blend = max(0, min(int(crossfade_samples), ov))
    if blend == 0:
        return np.concatenate([prev[:, :ov_start], acc], axis=1)

    k = (
        find_smart_weld_offset(prev[:, ov_start:], acc[:, :ov], blend)
        if smart_weld
        else 0
    )
    prev_prefix = prev[:, : ov_start + k]
    acc_from_k = acc[:, k:]
    if gain_match:
        acc_from_k = match_seam_gain(prev_prefix, acc_from_k)
    mixed = _mix_qsin(prev[:, ov_start + k : ov_start + k + blend], acc_from_k[:, :blend])
    return np.concatenate([prev_prefix, mixed, acc_from_k[:, blend:]], axis=1)


def smart_weld_loop(
    source_audio: np.ndarray,
    bridge_audio: np.ndarray,
    overlap_samples: int,
    crossfade_samples: int,
    *,
    target_samples: int,
    gain_match: bool = True,
    smart_weld: bool = True,
) -> np.ndarray:
    """Assemble a seamless loop soundtrack (source + bridge) with sample-exact wrap continuity."""
    merged = smart_weld_append(
        source_audio,
        bridge_audio,
        overlap_samples,
        crossfade_samples,
        gain_match=gain_match,
        smart_weld=smart_weld,
    )
    ov = min(int(overlap_samples), merged.shape[1] // 2)
    core_len = merged.shape[1] - ov
    if ov <= 0 or core_len <= ov:
        return _align_samples(merged, target_samples)
    out = merged[:, :core_len].copy()
    tail_ov = merged[:, core_len:]
    head_ov = merged[:, :ov]
    blend = max(0, min(int(crossfade_samples), ov))
    if blend > 0:
        k = find_smart_weld_offset(tail_ov, head_ov, blend) if smart_weld else 0
        if k > 0:
            out[:, :k] = tail_ov[:, :k]
        head_seg = head_ov[:, k : k + blend]
        if gain_match and k > 0:
            head_seg = match_seam_gain(tail_ov[:, :k], head_seg)
        elif gain_match:
            head_seg = match_seam_gain(out[:, -min(core_len, round(0.15 * SAMPLE_RATE)) :], head_seg)
        out[:, k : k + blend] = _mix_qsin(tail_ov[:, k : k + blend], head_seg)
    return _align_samples(out, target_samples)


def smart_weld_wrap_inplace(
    audio: np.ndarray,
    overlap_samples: int,
    crossfade_samples: int,
    *,
    gain_match: bool = True,
    smart_weld: bool = True,
) -> np.ndarray:
    """Close an anchor-only loop soundtrack by welding its trailing overlap onto its head."""
    arr = np.asarray(audio, dtype=np.float32)
    ov = min(int(overlap_samples), arr.shape[1] // 2)
    core_len = arr.shape[1] - ov
    if ov <= 0 or core_len <= 0:
        return arr
    out = arr[:, :core_len].copy()
    tail_ov = arr[:, core_len:]
    head_ov = arr[:, :ov]
    blend = max(0, min(int(crossfade_samples), ov))
    if blend <= 0:
        return out
    k = find_smart_weld_offset(tail_ov, head_ov, blend) if smart_weld else 0
    if k > 0:
        out[:, :k] = tail_ov[:, :k]
    head_seg = head_ov[:, k : k + blend]
    if gain_match:
        ref = tail_ov[:, :k] if k > 0 else out[:, -min(core_len, round(0.15 * SAMPLE_RATE)) :]
        head_seg = match_seam_gain(ref, head_seg)
    out[:, k : k + blend] = _mix_qsin(tail_ov[:, k : k + blend], head_seg)
    return out
