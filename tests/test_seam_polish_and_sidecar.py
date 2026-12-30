"""Unit and real-FFmpeg E2E tests for smart-weld audio seams, lossless .h3audio.wav sidecars,
cumulative audio-latent budgeting, and progressive YCbCr + 4x4 local seam color correction."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from forge_h3 import audio_seam, extend, media, seam_color
from forge_h3.contracts import FPS, SAMPLE_RATE


def _sine(start_frame: int, n_frames: int, *, freq: float = 440.0, amp: float = 0.5) -> np.ndarray:
    start_s = round(start_frame / float(FPS) * SAMPLE_RATE)
    n_s = round(n_frames / float(FPS) * SAMPLE_RATE)
    t = np.arange(start_s, start_s + n_s, dtype=np.float64) / float(SAMPLE_RATE)
    w = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return np.stack([w, w], axis=0)


def _probe_streams(path: Path) -> tuple[int, float, float]:
    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(path)],
        text=True,
    )
    streams = json.loads(raw)["streams"]
    v = next(s for s in streams if s["codec_type"] == "video")
    a = next(s for s in streams if s["codec_type"] == "audio")
    return int(v["nb_frames"]), float(v["duration"]), float(a["duration"])


def _decode_pcm(path: Path) -> np.ndarray:
    raw = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(SAMPLE_RATE), "-",
        ]
    )
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T


class AudioSeamUnitTests(unittest.TestCase):
    def test_find_smart_weld_offset_chooses_quiet_valley(self):
        ov_len = extend.overlap_audio_samples(22)
        blend = round(0.035 * SAMPLE_RATE)
        rng = np.random.default_rng(7)
        loud = rng.normal(0.0, 0.5, size=(2, ov_len)).astype(np.float32)
        prev_ov = loud.copy()
        next_ov = loud.copy()
        # Carve a quiet valley around offset 12000..15000 (well inside search margins).
        prev_ov[:, 12000:15000] *= 0.01
        next_ov[:, 12000:15000] *= 0.01
        k = audio_seam.find_smart_weld_offset(prev_ov, next_ov, blend)
        self.assertGreaterEqual(k, 11800)
        self.assertLessEqual(k + blend, 15200)

    def test_match_seam_gain_matches_clamps_decays_and_skips_silence(self):
        n = round(1.5 * SAMPLE_RATE)
        t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
        base = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        prev = np.stack([base, base], axis=0)
        # +2.5 dB quieter/louder -> ratio ~0.75 (within +/-3 dB clamp)
        louder = prev * 1.3335
        matched = audio_seam.match_seam_gain(prev, louder)
        rms_prev = float(np.sqrt(np.mean(prev[:, -4800:] ** 2)))
        rms_start = float(np.sqrt(np.mean(matched[:, :4800] ** 2)))
        self.assertAlmostEqual(rms_start, rms_prev, delta=0.02)
        # After 1.0 s decay, gain returns to 1.0.
        tail_ratio = float(np.sqrt(np.mean(matched[:, -4800:] ** 2)) / np.sqrt(np.mean(louder[:, -4800:] ** 2)))
        self.assertAlmostEqual(tail_ratio, 1.0, delta=0.01)

        # Extreme +12 dB jump clamps gain to 0.707 (-3 dB).
        huge = prev * 4.0
        clamped = audio_seam.match_seam_gain(prev, huge)
        ratio = float(clamped[0, 100] / huge[0, 100])
        self.assertAlmostEqual(ratio, audio_seam.GAIN_CLAMP[0], delta=0.01)

        # Silence is untouched.
        silent = np.zeros_like(prev)
        self.assertIs(audio_seam.match_seam_gain(silent, louder), louder)
        self.assertIs(audio_seam.match_seam_gain(prev, silent), silent)

    def test_smart_weld_append_prepend_loop_exact_lengths_and_phase(self):
        n_f, ov_f = 56, 22
        ov_s = extend.overlap_audio_samples(ov_f)
        blend_s = round(0.035 * SAMPLE_RATE)

        n1 = round(n_f / float(FPS) * SAMPLE_RATE)
        total_s = 2 * n1 - ov_s
        t = np.arange(total_s, dtype=np.float64) / float(SAMPLE_RATE)
        w = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        expected_app = np.stack([w, w], axis=0)
        a1 = expected_app[:, :n1].copy()
        a2 = expected_app[:, n1 - ov_s : total_s].copy()
        app = audio_seam.smart_weld_append(a1, a2, ov_s, blend_s)
        self.assertEqual(app.shape, (2, total_s))
        pre = audio_seam.smart_weld_prepend(a1, a2, ov_s, blend_s)
        self.assertEqual(pre.shape, (2, total_s))
        # Equal-power cos/sin on identical coherent 0.5-amp sine waves peaks at 0.5*sqrt(2) (~+0.207) inside the 35 ms blend.
        for label, out_a in (("append", app), ("prepend", pre)):
            diff = np.abs(out_a - expected_app)
            self.assertLess(float(np.max(diff)), 0.22, label)
            corr = float(np.corrcoef(out_a[0], expected_app[0])[0, 1])
            self.assertGreater(corr, 0.999, label)
            # Far from the overlap, error is near zero (< 1e-4).
            self.assertLess(float(np.max(diff[:, :20000])), 1e-4, label)
            self.assertLess(float(np.max(diff[:, -20000:])), 1e-4, label)

        # Bridge-shaped loop (source P=56, bridge B = ov + 34 + ov = 78 -> loop = 90f)
        m_f = 34
        src = _sine(0, n_f)
        bridge = _sine(n_f - ov_f, ov_f + m_f + ov_f)
        target_s = round((n_f + m_f) / float(FPS) * SAMPLE_RATE)
        loop_a = audio_seam.smart_weld_loop(src, bridge, ov_s, blend_s, target_samples=target_s)
        self.assertEqual(loop_a.shape, (2, target_s))
        self.assertTrue(np.isfinite(loop_a).all())
        # Check continuity right across the wrap boundary L-1 -> 0 (no click).
        edge_jump = float(np.abs(loop_a[0, 0] - loop_a[0, -1]))
        self.assertLess(edge_jump, 0.15)

    def test_cumulative_audio_latent_budgeting_zero_drift_over_six_windows(self):
        # Six 56-frame (17-latent) windows with 22-frame (7-latent) overlap -> 226f total -> exact 377 audio steps.
        acc_v = torch.zeros(1, 24, 17, 4, 4)
        acc_a = torch.zeros(1, 32, 2, round(56 / float(FPS) * 40))
        for _ in range(5):
            next_v = torch.zeros(1, 24, 17, 4, 4)
            next_a = torch.zeros(1, 32, 2, round(56 / float(FPS) * 40))
            acc_v, acc_a = extend.append_latent_window(acc_v, acc_a, next_v, next_a, overlap_frames=22)
        total_frames = extend.pixel_frames(acc_v.shape[2])
        self.assertEqual(total_frames, 226)
        self.assertEqual(int(acc_a.shape[-1]), round(total_frames / float(FPS) * 40))

    def test_audio_sidecar_save_load_and_trim_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mp4 = root / "clip.mp4"
            trimmed_mp4 = root / "clip_trim.mp4"
            audio = _sine(0, 56, amp=0.4)
            expected = round(56 / float(FPS) * SAMPLE_RATE)
            wav = audio_seam.save_audio_sidecar(audio, mp4, expected_samples=expected)
            self.assertEqual(wav.name, "clip.h3audio.wav")
            loaded = audio_seam.load_audio_sidecar(mp4, expected_samples=expected)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.shape, (2, expected))
            self.assertLess(float(np.max(np.abs(loaded - audio))), 1e-4)

            trimmed_wav = audio_seam.trim_audio_sidecar(mp4, trimmed_mp4, 17, 22)
            self.assertIsNotNone(trimmed_wav)
            loaded_trim = audio_seam.load_audio_sidecar(trimmed_mp4)
            self.assertEqual(loaded_trim.shape, (2, round(22 / float(FPS) * SAMPLE_RATE)))

            # Non-existent sidecar returns None cleanly.
            self.assertIsNone(audio_seam.load_audio_sidecar(root / "missing.mp4"))
            self.assertIsNone(audio_seam.trim_audio_sidecar(root / "missing.mp4", trimmed_mp4, 0, 10))


class SeamColorUnitTests(unittest.TestCase):
    def test_autodetect_skips_matching_frames(self):
        prev = np.full((8, 64, 64, 3), 120, dtype=np.uint8)
        nxt = np.full((24, 64, 64, 3), 120, dtype=np.uint8)
        out = seam_color.correct_seam_color(prev, nxt, decay_frames=12)
        self.assertIs(out, nxt)

    def test_global_luma_and_chroma_shift_decays_over_12_frames(self):
        prev = np.full((8, 64, 64, 3), [120, 120, 120], dtype=np.uint8)
        nxt = np.full((24, 64, 64, 3), [140, 130, 120], dtype=np.uint8)
        out = seam_color.correct_seam_color(prev, nxt, decay_frames=12)
        # Frame 0 is pulled tightly toward prev; frame 12+ is untouched.
        err_before = float(np.mean(np.abs(nxt[0].astype(float) - prev[-1].astype(float))))
        err_after = float(np.mean(np.abs(out[0].astype(float) - prev[-1].astype(float))))
        self.assertLess(err_after, err_before * 0.25)
        self.assertTrue(np.array_equal(out[12:], nxt[12:]))

    def test_local_4x4_flash_correction_fixes_left_half_only(self):
        prev = np.full((8, 64, 64, 3), 100, dtype=np.uint8)
        nxt = np.full((24, 64, 64, 3), 100, dtype=np.uint8)
        nxt[:, :, :32, :] = 114  # left-half localized flash
        out = seam_color.correct_seam_color(prev, nxt, decay_frames=12)
        left_err_before = float(np.mean(np.abs(nxt[0, :, :24].astype(float) - 100.0)))
        left_err_after = float(np.mean(np.abs(out[0, :, :24].astype(float) - 100.0)))
        right_err_after = float(np.mean(np.abs(out[0, :, 40:].astype(float) - 100.0)))
        self.assertLess(left_err_after, left_err_before * 0.5)
        self.assertLess(right_err_after, 3.0)

    def test_reverse_mode_corrects_trailing_frames(self):
        head_anchor = np.full((8, 64, 64, 3), 100, dtype=np.uint8)
        preceding = np.full((24, 64, 64, 3), 120, dtype=np.uint8)
        out = seam_color.correct_seam_color(head_anchor, preceding, decay_frames=12, reverse=True)
        # First 12 frames untouched; final frame pulled close to 100.
        self.assertTrue(np.array_equal(out[:12], preceding[:12]))
        self.assertLess(abs(float(np.mean(out[-1])) - 100.0), 4.0)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/FFprobe required")
class ChainedExternalAudioFFmpegTests(unittest.TestCase):
    def test_four_hop_chained_continuation_with_sidecar_zero_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seg_f, b = 56, 6
            ov_s = round(b / float(FPS) * SAMPLE_RATE)
            blend_s = round(0.035 * SAMPLE_RATE)
            frames = np.full((seg_f, 64, 64, 3), 110, dtype=np.uint8)

            segs = []
            pcms = []
            for idx in range(4):
                p = root / f"seg{idx}.mp4"
                a = _sine(idx * (seg_f - b), seg_f)
                media.export_video(frames, a, p, fps=FPS)
                audio_seam.save_audio_sidecar(a, p, expected_samples=round(seg_f / float(FPS) * SAMPLE_RATE))
                segs.append(p)
                pcms.append(a)

            cur_vid = segs[0]
            cur_frames = seg_f
            cur_pcm = audio_seam.load_audio_sidecar(cur_vid)
            for idx in range(1, 4):
                out_vid = root / f"chain_{idx}.mp4"
                cur_pcm = audio_seam.smart_weld_append(cur_pcm, pcms[idx], ov_s, blend_s)
                expected_f = cur_frames + seg_f - b
                wav = audio_seam.save_audio_sidecar(
                    cur_pcm, out_vid, expected_samples=round(expected_f / float(FPS) * SAMPLE_RATE)
                )
                media.stitch_videos(
                    cur_vid, segs[idx], out_vid, crossfade_frames=b, first_frames=cur_frames,
                    fps=FPS, external_audio_wav=wav,
                )
                cur_vid = out_vid
                cur_frames = expected_f

            nb, vd, ad = _probe_streams(cur_vid)
            self.assertEqual(nb, 4 * seg_f - 3 * b)
            self.assertLess(abs(ad - vd), 0.05)

            pcm = _decode_pcm(cur_vid)[0]
            win = int(0.01 * SAMPLE_RATE)
            steady_rms = float(np.sqrt(np.mean(pcm[SAMPLE_RATE // 2 : SAMPLE_RATE] ** 2)))
            for hop in (1, 2, 3):
                seam_f = hop * (seg_f - b) + b // 2
                center = round(seam_f / float(FPS) * SAMPLE_RATE)
                reg = pcm[max(0, center - int(0.15 * SAMPLE_RATE)) : min(len(pcm), center + int(0.15 * SAMPLE_RATE))]
                rms_vals = [float(np.sqrt(np.mean(reg[i : i + win] ** 2))) for i in range(0, len(reg) - win + 1, win // 2)]
                self.assertGreaterEqual(min(rms_vals), 0.75 * steady_rms, f"hop {hop} RMS dipped: {min(rms_vals):.4f}")

    def test_stitch_three_and_loop_accept_external_audio_wav(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s_f, m_f, b = 56, 46, 6
            frames_s = np.full((s_f, 64, 64, 3), 100, dtype=np.uint8)
            frames_b = np.full((b + m_f + b, 64, 64, 3), 140, dtype=np.uint8)
            p_s = root / "s.mp4"
            p_b = root / "b.mp4"
            p_e = root / "e.mp4"
            a_s = _sine(0, s_f)
            a_b = _sine(s_f - b, b + m_f + b)
            a_e = _sine(s_f + m_f - b, s_f)
            media.export_video(frames_s, a_s, p_s, fps=FPS)
            media.export_video(frames_b, a_b, p_b, fps=FPS)
            media.export_video(frames_s, a_e, p_e, fps=FPS)

            out3 = root / "three.mp4"
            wav3 = audio_seam.save_audio_sidecar(
                _sine(0, s_f + m_f + s_f), out3,
                expected_samples=round((s_f + m_f + s_f) / float(FPS) * SAMPLE_RATE),
            )
            media.stitch_three_videos(
                p_s, p_b, p_e, out3,
                crossfade_first=b, crossfade_second=b,
                first_frames=s_f, middle_frames=b + m_f + b, fps=FPS,
                external_audio_wav=wav3,
            )
            nb3, vd3, ad3 = _probe_streams(out3)
            self.assertEqual(nb3, s_f + m_f + s_f)
            self.assertLess(abs(ad3 - vd3), 0.05)

            out_loop = root / "loop.mp4"
            wav_l = audio_seam.save_audio_sidecar(
                _sine(0, s_f + m_f), out_loop,
                expected_samples=round((s_f + m_f) / float(FPS) * SAMPLE_RATE),
            )
            media.stitch_loop_videos(
                p_s, p_b, out_loop,
                crossfade_frames=b, first_frames=s_f, bridge_frames=m_f, fps=FPS,
                external_audio_wav=wav_l,
            )
            nbl, vdl, adl = _probe_streams(out_loop)
            self.assertEqual(nbl, s_f + m_f)
            self.assertLess(abs(adl - vdl), 0.05)

    def test_forge_settings_registered(self):
        import importlib.util

        added = {}
        fake_opts = types.SimpleNamespace(add_option=lambda key, opt: added.__setitem__(key, opt))
        fake_shared = types.SimpleNamespace(
            opts=fake_opts,
            OptionInfo=lambda default, label, *_a, **_kw: types.SimpleNamespace(
                default=default, label=label, info=lambda _text: types.SimpleNamespace(default=default, label=label)
            ),
        )
        fake_scripts = types.SimpleNamespace(Script=object, AlwaysVisible=True, MEDIA_TABS=("video",))
        fake_callbacks = types.SimpleNamespace(
            on_ui_settings=lambda *_a: None,
            on_before_ui=lambda *_a: None,
            on_after_component=lambda *_a: None,
            on_ui_tabs=lambda *_a: None,
            on_app_started=lambda *_a: None,
            on_script_unloaded=lambda *_a: None,
            on_infotext_pasted=lambda *_a: None,
        )
        fake_modules = types.SimpleNamespace(shared=fake_shared, scripts=fake_scripts, script_callbacks=fake_callbacks)
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "forge_h3.py"
        spec = importlib.util.spec_from_file_location("_test_forge_h3_settings", script_path)
        mod = importlib.util.module_from_spec(spec)
        with patch.dict(
            sys.modules,
            {
                "modules": fake_modules,
                "modules.shared": fake_shared,
                "modules.scripts": fake_scripts,
                "modules.script_callbacks": fake_callbacks,
            },
        ):
            spec.loader.exec_module(mod)
            mod.settings()
        self.assertIn(audio_seam.SMART_AUDIO_SEAM_SETTING, added)
        self.assertIn(audio_seam.LOSSLESS_AUDIO_SIDECAR_SETTING, added)
        self.assertTrue(added[audio_seam.SMART_AUDIO_SEAM_SETTING].default)
        self.assertTrue(added[audio_seam.LOSSLESS_AUDIO_SIDECAR_SETTING].default)


if __name__ == "__main__":
    unittest.main()
