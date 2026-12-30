"""CPU unit tests for clean-latent overlapping continuation (forge_h3/extend.py and integration hooks)."""

import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from forge_h3 import extend, integration, media, video_export
from forge_h3.contracts import GenerationCancelled, GenerationRequest, H3Error
from forge_h3.native.layout import PackedLayout
from forge_h3.run_state import ContinuationRunState, H3RunState, MediaRunState


@contextmanager
def _patch_loop_env(fake_shared=None, *, rng_fill: float = 0.0, extra_modules=None, sparse_side_effect=None):
    fake_rng = SimpleNamespace(
        ImageRNG=lambda shape, seeds, **kw: SimpleNamespace(
            next=lambda: torch.full((1, *shape), rng_fill) if rng_fill else torch.zeros(1, *shape)
        )
    )
    if fake_shared is None:
        fake_shared = SimpleNamespace(state=SimpleNamespace(interrupted=False, skipped=False))
    fake_patches = SimpleNamespace(begin_sampling=lambda: None, end_sampling=lambda: None)
    extra = dict(extra_modules or {})
    fake_modules = SimpleNamespace(rng=fake_rng, shared=fake_shared, **extra)
    sys_mods = {
        "modules": fake_modules,
        "modules.rng": fake_rng,
        "modules.shared": fake_shared,
        "forge_h3.native.patches": fake_patches,
    }
    for name, mod in extra.items():
        sys_mods[f"modules.{name}"] = mod
    sparse_kwargs = {"side_effect": sparse_side_effect} if sparse_side_effect is not None else {}
    with mock.patch.dict("sys.modules", sys_mods), mock.patch(
        "forge_h3.video_export._set_sparse_attention", **sparse_kwargs
    ):
        yield fake_shared


def _stream_shapes(frames: int, width: int, height: int, audio: bool = True):
    audio_t = round(frames / 24 * 40) if audio else 0
    video = (1, 24, extend.latent_frames(frames), height // 16, width // 16)
    return SimpleNamespace(video=video, audio=(1, 32, 2, audio_t),
                           video_size=video[1] * video[2] * video[3] * video[4])


class _Generation:
    def __init__(self, shapes, seed, audio_scale):
        self.shapes = shapes
        self.seed = seed
        self.audio_scale = audio_scale
        self.frames = None
        self.waveform = None
        self.video_latent = None
        self.audio_latent = None


class ExtendMathAndValidationTests(unittest.TestCase):
    def test_overlap_choices_are_exact_17m_plus_5_phase_aligned(self):
        expected = {5: (2, 8), 22: (7, 37), 39: (12, 65), 56: (17, 93)}
        for frames, (lat_t, aud_t) in expected.items():
            self.assertEqual(extend.overlap_latent_t(frames), lat_t)
            self.assertEqual(extend.overlap_audio_t(frames), aud_t)
            shapes = _stream_shapes(frames, 128, 128, audio=True)
            self.assertEqual(shapes.video[2], lat_t)
            self.assertEqual(shapes.audio[-1], aud_t)
            extend.check_phase_alignment(_stream_shapes(124, 128, 128).video[2], lat_t)

    def test_invalid_overlaps_rejected(self):
        for bad in (0, -5, 4, 6, 17, 21, 23, 38):
            with self.assertRaises(H3Error):
                extend.validate_overlap_frames(bad)
        with self.assertRaises(H3Error):
            extend.check_phase_alignment(37, 5)  # 5 is not 5m + 2
        with self.assertRaises(H3Error):
            extend.check_phase_alignment(7, 12)  # tail longer than source

    def test_parse_overlap_labels_and_ints(self):
        self.assertEqual(extend.parse_overlap_frames(None), extend.DEFAULT_OVERLAP_FRAMES)
        self.assertEqual(extend.parse_overlap_frames("22 frames (0.92 s)"), 22)
        self.assertEqual(extend.parse_overlap_frames("39 frames (1.63 s)"), 39)
        self.assertEqual(extend.parse_overlap_frames(5), 5)
        with self.assertRaises(H3Error):
            extend.parse_overlap_frames("bad")

    def test_slice_tail_exact_values_and_errors(self):
        video = torch.arange(1 * 24 * 37 * 8 * 8, dtype=torch.float32).reshape(1, 24, 37, 8, 8)
        audio = torch.arange(1 * 32 * 2 * 207, dtype=torch.float32).reshape(1, 32, 2, 207)
        tail = extend.slice_tail(video, audio, 22)
        self.assertEqual(tail["resolved_frame_index"], 0)
        self.assertEqual(tail["overlap_frames"], 22)
        self.assertTrue(torch.equal(tail["latent"], video[:, :, -7:, :, :]))
        self.assertTrue(torch.equal(tail["audio_latent"], audio[:, :, :, -37:]))

        silent = extend.slice_tail(video, None, 5)
        self.assertNotIn("audio_latent", silent)
        self.assertEqual(silent["latent"].shape[2], 2)

        with self.assertRaises(H3Error):
            extend.slice_tail(video, audio[:, :, :, :10], 22)

        bad_video = video.clone()
        bad_video[0, 0, 0, 0, 0] = float("nan")
        with self.assertRaises(H3Error):
            extend.slice_tail(bad_video, audio, 22)

    def test_pack_guide_latents_and_packed_layout_with_refs(self):
        video = torch.randn(1, 24, 37, 8, 8)
        audio = torch.randn(1, 32, 2, 207)
        tail = extend.slice_tail(video, audio, 22)
        shapes = _stream_shapes(124, 128, 128, audio=True)
        packed = extend.pack_guide_latents(tail, shapes)
        self.assertEqual(packed["resolved_frame_index"], 0)
        self.assertEqual(tuple(packed["latent"].shape), (1, 24, 7, 8, 8))
        self.assertEqual(tuple(packed["audio_latent"].shape), (1, 32, 2, 37))

        # Verify PackedLayout accepts raw continuation keyframes AND Ref2VA refs together, pinning cond rows.
        refs = [{"kind": "image", "latent_h": 8, "latent_w": 8, "latent": torch.randn(1, 24, 1, 8, 8)}]
        layout = PackedLayout(16, 37, 8, 8, 207, keyframes=[packed], refs=refs)
        kinds = [kind for _, _, kind in layout.segments]
        self.assertIn("cond", kinds)
        self.assertIn("cond_audio", kinds)
        self.assertIn("ref_img", kinds)
        self.assertEqual(int((~layout.img_update).sum()), 7 * 4 * 4 + 1 * 4 * 4)
        self.assertEqual(int((~layout.audio_update).sum()), 37 * 2)

        with self.assertRaises(H3Error):
            extend.pack_guide_latents({**tail, "resolved_frame_index": 5}, shapes)
        with self.assertRaises(H3Error):
            extend.pack_guide_latents(tail, _stream_shapes(22, 128, 128))
        with self.assertRaises(H3Error):
            extend.pack_guide_latents(tail, _stream_shapes(124, 160, 128))


class ExtendCheckpointAndBlendingTests(unittest.TestCase):
    def test_checkpoint_round_trip_and_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.h3cont.safetensors"
            video = torch.randn(1, 24, 37, 8, 8, dtype=torch.float32)
            audio = torch.randn(1, 32, 2, 207, dtype=torch.float32)
            saved = extend.save_checkpoint(
                path, video, audio, frames=124, width=128, height=128,
                seed=42, previous_video="/tmp/prev.mp4", window_index=1,
            )
            state = extend.load_checkpoint(saved)
            self.assertTrue(torch.equal(state.video_latent, video))
            self.assertTrue(torch.equal(state.audio_latent, audio))
            self.assertEqual(state.frames, 124)
            self.assertEqual((state.width, state.height), (128, 128))
            self.assertEqual(state.seed, 42)
            self.assertEqual(state.previous_video, "/tmp/prev.mp4")
            self.assertEqual(state.window_index, 1)

            self.assertIn("124 frames", extend.summarize_checkpoint(saved))
            with self.assertRaises(H3Error):
                extend.load_checkpoint(Path(tmp) / "missing.safetensors")

            from safetensors.torch import save_file
            wrong = Path(tmp) / "wrong.safetensors"
            save_file({"video_latent": video}, str(wrong), metadata={"format": "other"})
            with self.assertRaises(H3Error):
                extend.load_checkpoint(wrong)

    def test_parse_window_prompts(self):
        prompts = extend.parse_window_prompts("First beat", "Second beat\n---\nThird beat", 4)
        self.assertEqual(prompts, ["First beat", "Second beat", "Third beat", "Third beat"])
        self.assertEqual(extend.parse_window_prompts("Only one", "Ignored", 1), ["Only one"])
        self.assertEqual(extend.parse_window_prompts("Repeat me", "", 3), ["Repeat me"] * 3)

    def test_video_and_audio_blending_exact_lengths(self):
        prev_v = np.zeros((124, 32, 32, 3), dtype=np.uint8)
        next_v = np.full((124, 32, 32, 3), 255, dtype=np.uint8)
        out_v = extend.blend_video_append(prev_v, next_v, overlap_frames=22, crossfade_frames=6)
        self.assertEqual(out_v.shape, (226, 32, 32, 3))
        # Blend region ramps strictly monotonically from 0 toward 255.
        seam = out_v[118:124, 0, 0, 0]
        self.assertTrue(np.all(np.diff(seam.astype(int)) > 0))
        self.assertEqual(int(out_v[117, 0, 0, 0]), 0)
        self.assertEqual(int(out_v[124, 0, 0, 0]), 255)

        hard_v = extend.blend_video_append(prev_v, next_v, overlap_frames=22, crossfade_frames=0)
        self.assertEqual(hard_v.shape, (226, 32, 32, 3))
        self.assertEqual(int(hard_v[123, 0, 0, 0]), 0)
        self.assertEqual(int(hard_v[124, 0, 0, 0]), 255)

        n_samples = round(124 / 24 * 32000)
        ov_samples = extend.overlap_audio_samples(22)
        prev_a = np.ones((2, n_samples), dtype=np.float32) * 0.5
        next_a = np.ones((2, n_samples), dtype=np.float32) * 0.5
        out_a = extend.blend_audio_append(prev_a, next_a, ov_samples, round(6 / 24 * 32000))
        self.assertEqual(out_a.shape, (2, 2 * n_samples - ov_samples))
        self.assertTrue(np.isfinite(out_a).all())
        # Equal-power crossfade preserves energy around the midpoint (~0.707 for identical coherent DC).
        self.assertGreater(float(out_a[0, n_samples - 10]), 0.4)

        # _audio_blend_counts caps crossfade duration to 35 ms (1120 samples at 32 kHz).
        ov_s, blend_s = extend._audio_blend_counts(22, 6)
        self.assertEqual(ov_s, ov_samples)
        self.assertEqual(blend_s, round(0.035 * 32000))
        self.assertEqual(extend._audio_blend_counts(22, 0), (ov_samples, 0))

        # append_window / prepend_window keep exact lengths; test legacy end/start alignment and smart-weld path.
        from unittest import mock

        from forge_h3 import audio_seam

        marker_prev = np.zeros((2, n_samples), dtype=np.float32)
        marker_next = np.ones((2, n_samples), dtype=np.float32)
        dummy_v = np.zeros((124, 8, 8, 3), dtype=np.uint8)
        with mock.patch.object(audio_seam, "smart_audio_seam_enabled", return_value=False):
            _, win_app_a = extend.append_window(dummy_v, marker_prev, dummy_v, marker_next, overlap_frames=22, crossfade_frames=6)
            self.assertEqual(win_app_a.shape, (2, 2 * n_samples - ov_samples))
            self.assertEqual(float(win_app_a[0, n_samples - blend_s - 1]), 0.0)
            self.assertGreater(float(win_app_a[0, n_samples - blend_s]), 0.0)

            _, win_pre_a = extend.prepend_window(dummy_v, marker_next, dummy_v, marker_prev, overlap_frames=22, crossfade_frames=6)
            self.assertEqual(win_pre_a.shape, (2, 2 * n_samples - ov_samples))
            ov_start = n_samples - ov_samples
            self.assertEqual(float(win_pre_a[0, ov_start - 1]), 0.0)
            self.assertGreater(float(win_pre_a[0, ov_start + blend_s - 1]), 0.0)
            self.assertEqual(float(win_pre_a[0, ov_start + blend_s]), 1.0)

        with mock.patch.object(audio_seam, "smart_audio_seam_enabled", return_value=True):
            _, win_app_sw = extend.append_window(dummy_v, marker_prev, dummy_v, marker_next, overlap_frames=22, crossfade_frames=6)
            _, win_pre_sw = extend.prepend_window(dummy_v, marker_next, dummy_v, marker_prev, overlap_frames=22, crossfade_frames=6)
            self.assertEqual(win_app_sw.shape, (2, 2 * n_samples - ov_samples))
            self.assertEqual(win_pre_sw.shape, (2, 2 * n_samples - ov_samples))

    def test_slice_tail_audio_alignment_across_frame_residues(self):
        # Verify N % 3 residues align to round((N - overlap) / 24 * 40), reducing max error to <= 8.33 ms.
        cases = [
            (56, 17, 22, 93, 57, 36),
            (124, 37, 22, 207, 170, 37),
            (141, 42, 22, 235, 198, 37),
            (158, 47, 22, 263, 227, 36),
            (73, 22, 5, 122, 113, 9),
        ]
        for frames, lat_t, ov, tot_at, expected_start, expected_len in cases:
            with self.subTest(frames=frames, overlap=ov):
                video = torch.zeros(1, 24, lat_t, 4, 4)
                audio = torch.arange(tot_at, dtype=torch.float32).view(1, 1, 1, tot_at).expand(1, 32, 2, tot_at).contiguous()
                tail = extend.slice_tail(video, audio, ov)
                self.assertEqual(int(tail["audio_latent"].shape[-1]), expected_len)
                self.assertEqual(int(tail["audio_latent"][0, 0, 0, 0]), expected_start)

        # Fallback to trailing overlap_audio_t when audio length does not match expected frame-grid length.
        video_56 = torch.zeros(1, 24, 17, 4, 4)
        nonstandard_audio = torch.arange(100, dtype=torch.float32).view(1, 1, 1, 100).expand(1, 32, 2, 100).contiguous()
        tail_fb = extend.slice_tail(video_56, nonstandard_audio, 22)
        self.assertEqual(int(tail_fb["audio_latent"].shape[-1]), extend.overlap_audio_t(22))
        self.assertTrue(torch.equal(tail_fb["audio_latent"], nonstandard_audio[:, :, :, -extend.overlap_audio_t(22):]))

    def test_validate_request_rules(self):
        req_fl2va = GenerationRequest(width=128, height=128, frames=124, mode="fl2va")
        req_ref = GenerationRequest(width=128, height=128, frames=124, mode="ref2va", references=1)
        req_still = GenerationRequest(width=128, height=128, output="Still image", mode="fl2va")

        resumed = extend.parse_settings([True, "/tmp/prev.h3cont.safetensors", 1, "22 frames (0.92 s)", 6, True, ""])
        self.assertTrue(resumed.active)
        extend.validate_request(resumed, req_fl2va, is_img2img=False, has_guide=False)
        extend.validate_request(resumed, req_ref, is_img2img=True, has_guide=False)

        save_only = extend.ContinuationSettings(save_latent=True)
        extend.validate_request(save_only, req_still, is_img2img=False, has_guide=False)
        from forge_h3 import continuation_runner

        self.assertIsNone(
            continuation_runner.prepare_continuation_request(
                types.SimpleNamespace(h3_state=H3RunState(media=MediaRunState(guide=None))), req_still, save_only, is_img2img=False, soundtrack=None
            )
        )
        with self.assertRaises(H3Error):
            extend.validate_request(resumed, req_still, is_img2img=False, has_guide=False)
        with self.assertRaises(H3Error):
            extend.validate_request(resumed, req_fl2va, is_img2img=True, has_guide=False)
        with self.assertRaises(H3Error):
            extend.validate_request(resumed, req_fl2va, is_img2img=False, has_guide=True)

        too_short = GenerationRequest(width=128, height=128, frames=22, mode="fl2va")
        with self.assertRaises(H3Error):
            extend.validate_request(resumed, too_short, is_img2img=False, has_guide=False)


class ExtendLoopAndStitchTests(unittest.TestCase):
    def test_run_continuation_windows_defers_last_frame_and_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "out.h3cont.safetensors"
            shapes = _stream_shapes(22, 128, 128, audio=True)
            win_calls = []

            class FakeEngine:
                def __init__(self):
                    self.first_frame = torch.zeros(1, 128, 128, 3)
                    self.last_frame = None
                    self.guide_latents = None
                    self.capture_latents = False
                    self.generation = _Generation(shapes=shapes, seed=100, audio_scale=4.0)

                def set_guide_latents(self, gl):
                    self.guide_latents = gl

                def set_capture_latents(self, enabled):
                    self.capture_latents = enabled

                def get_learned_conditioning(self, prompts):
                    return [torch.zeros(4, 8)]

                def prepare(self, frames, width, height, seed):
                    win_calls.append({
                        "seed": seed,
                        "has_last": self.last_frame is not None,
                        "guide_lat_t": self.guide_latents["latent"].shape[2] if self.guide_latents else 0,
                    })
                    self.generation = _Generation(shapes=shapes, seed=seed, audio_scale=4.0)
                    return (1, 1, shapes.video_size + shapes.audio[1] * shapes.audio[2] * shapes.audio[3])

                def decode_first_stage(self, samples):
                    self.generation.frames = torch.full((22, 3, 128, 128), 0.5)
                    self.generation.waveform = torch.zeros((2, round(22 / 24 * 32000)))
                    self.generation.video_latent = torch.randn(*shapes.video)
                    self.generation.audio_latent = torch.randn(*shapes.audio)

            engine = FakeEngine()
            deferred_last = torch.ones(1, 128, 128, 3)
            settings = extend.ContinuationSettings(
                save_latent=True, windows=3, overlap_frames=5, crossfade_frames=2,
                window_prompts="Beat two\n---\nBeat three",
            )
            request = GenerationRequest(width=128, height=128, frames=22, mode="fl2va", last_frame=True)
            seen_prompts = []

            def fake_sample(p_arg, x, c, uc):
                seen_prompts.append(p_arg.prompt)
                return torch.zeros_like(x)

            fake_p = SimpleNamespace(prompt="Beat one", negative_prompt="", seeds=[100], steps=4, cfg_scale=1.0, rng=None, h3_state=H3RunState(captured_sample_call={"fn": fake_sample, "args": (None, torch.zeros(1, 1, 1, 10), "c1", "uc1"), "kwargs": {}}, continuation=ContinuationRunState(deferred_last=deferred_last)))
            with _patch_loop_env():
                frames, audio, vid_lat, aud_lat, completed, last_seed, was_interrupted = integration._run_continuation_windows(
                    fake_p, request, settings, engine,
                    np.zeros((22, 128, 128, 3), dtype=np.uint8),
                    np.zeros((2, round(22 / 24 * 32000)), dtype=np.float32),
                    torch.randn(*shapes.video), torch.randn(*shapes.audio), ckpt,
                )
            self.assertEqual(completed, 3)
            self.assertEqual(last_seed, 102)
            self.assertFalse(was_interrupted)
            self.assertEqual(tuple(vid_lat.shape), shapes.video)
            self.assertEqual(tuple(aud_lat.shape), shapes.audio)
            # 22 + (22 - 5) + (22 - 5) = 56 exact frames
            self.assertEqual(frames.shape, (56, 128, 128, 3))
            self.assertEqual(audio.shape[0], 2)
            self.assertEqual(seen_prompts, ["Beat two", "Beat three"])
            # Window 2 had no last_frame; final window 3 restored deferred_last.
            self.assertEqual(win_calls, [
                {"seed": 101, "has_last": False, "guide_lat_t": 2},
                {"seed": 102, "has_last": True, "guide_lat_t": 2},
            ])
            self.assertEqual(fake_p.prompt, "Beat one")
            self.assertTrue(ckpt.is_file())
            self.assertEqual(extend.load_checkpoint(ckpt).window_index, 3)

    def test_previous_video_path_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"
            other = Path(tmp) / "other"
            root.mkdir()
            other.mkdir()
            good = root / "prev.mp4"
            bad_ext = root / "prev.txt"
            outside = other / "evil.mp4"
            good.write_bytes(b"ok")
            bad_ext.write_bytes(b"no")
            outside.write_bytes(b"no")
            ckpt_path = root / "prev.h3cont.safetensors"
            video = torch.zeros(1, 24, 7, 8, 8)

            def make_state(prev):
                return extend.ContinuationState(
                    path=ckpt_path, video_latent=video, audio_latent=None,
                    frames=22, width=128, height=128, previous_video=prev,
                )

            resolved, note = extend.resolve_previous_video(make_state(str(good)))
            self.assertEqual(resolved, good.resolve())
            self.assertEqual(note, "")

            resolved_bad, note_bad = extend.resolve_previous_video(make_state(str(outside)))
            self.assertIsNone(resolved_bad)
            self.assertIn("outside", note_bad)

            resolved_unc, note_unc = extend.resolve_previous_video(make_state(r"\\attacker\share\a.mp4"))
            self.assertIsNone(resolved_unc)
            self.assertIn("network path", note_unc)

            resolved_ext, note_ext = extend.resolve_previous_video(make_state(str(bad_ext)))
            self.assertIsNone(resolved_ext)
            self.assertIn(".mp4", note_ext)

    def test_load_checkpoint_rejects_corrupt_metadata_and_bad_dims(self):
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as tmp:
            bad_meta = Path(tmp) / "bad_meta.h3cont.safetensors"
            save_file({"video_latent": torch.zeros(1, 24, 7, 8, 8)}, str(bad_meta),
                      metadata={"format": extend.FORMAT_TAG, "frames": "abc"})
            with self.assertRaises(H3Error):
                extend.load_checkpoint(bad_meta)

            bad_dims = Path(tmp) / "bad_dims.h3cont.safetensors"
            save_file({"video_latent": torch.zeros(1, 24, 7, 8, 8)}, str(bad_dims),
                      metadata={"format": extend.FORMAT_TAG, "frames": "22", "width": "129", "height": "128"})
            with self.assertRaises(H3Error):
                extend.load_checkpoint(bad_dims)

            bad_audio = Path(tmp) / "bad_audio.h3cont.safetensors"
            save_file({"video_latent": torch.zeros(1, 24, 7, 8, 8)}, str(bad_audio),
                      metadata={"format": extend.FORMAT_TAG, "frames": "22", "has_audio": "1"})
            with self.assertRaises(H3Error):
                extend.load_checkpoint(bad_audio)

    def test_encode_window_conditioning_preserves_negative_flag(self):
        seen = []

        class FakeSdCond(list):
            def __init__(self, items, is_negative_prompt=False):
                super().__init__(items)
                self.is_negative_prompt = is_negative_prompt

        fake_parser = SimpleNamespace(
            SdConditioning=FakeSdCond,
            get_learned_conditioning=lambda eng, prompts, steps: seen.append(("neg", prompts.is_negative_prompt, list(prompts))),
            get_multicond_learned_conditioning=lambda eng, prompts, steps: seen.append(("pos", prompts.is_negative_prompt, list(prompts))),
        )
        fake_p = SimpleNamespace(steps=8)
        with mock.patch.dict("sys.modules", {"modules": SimpleNamespace(prompt_parser=fake_parser),
                                             "modules.prompt_parser": fake_parser}):
            integration._encode_window_conditioning(fake_p, None, "hello", negative=False)
            integration._encode_window_conditioning(fake_p, None, "bad", negative=True)
        self.assertEqual(seen, [("pos", False, ["hello"]), ("neg", True, ["bad"])])

    def test_format_plan_resume_and_multi_window(self):
        both = extend.parse_settings([False, "/tmp/a.h3cont.safetensors", 3, "22 frames (0.92 s)", 6, True, ""])
        plan = extend.format_plan(124, both)
        self.assertIn("+306 frames", plan)
        self.assertIn("3 windows", plan)
        self.assertIn("auto-saved", plan)
        self.assertIn("must be greater", extend.format_plan(22, both))

    def test_windows_reencode_when_first_frame_and_guide_clear(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "out.h3cont.safetensors"
            shapes = _stream_shapes(22, 128, 128, audio=True)
            encoded = []
            sparse_calls = []

            class FakeEngine:
                def __init__(self):
                    self.first_frame = torch.zeros(1, 128, 128, 3)
                    self.last_frame = None
                    self.guide = "window1_guide"
                    self.guide_latents = None
                    self.capture_latents = False
                    self.generation = _Generation(shapes=shapes, seed=10, audio_scale=4.0)

                def set_guide(self, g):
                    self.guide = g

                def set_guide_latents(self, gl):
                    self.guide_latents = gl

                def set_capture_latents(self, enabled):
                    self.capture_latents = enabled

                def get_learned_conditioning(self, prompts):
                    encoded.append((list(prompts), getattr(prompts, "is_negative_prompt", False),
                                    self.first_frame is not None, self.guide))
                    return [torch.zeros(4, 8)]

                def prepare(self, frames, width, height, seed):
                    self.generation = _Generation(shapes=shapes, seed=seed, audio_scale=4.0)
                    return (1, 1, shapes.video_size + shapes.audio[1] * shapes.audio[2] * shapes.audio[3])

                def decode_first_stage(self, samples):
                    self.generation.frames = torch.full((22, 3, 128, 128), 0.5)
                    self.generation.waveform = torch.zeros((2, round(22 / 24 * 32000)))
                    self.generation.video_latent = torch.randn(*shapes.video)
                    self.generation.audio_latent = torch.randn(*shapes.audio)

            engine = FakeEngine()
            settings = extend.ContinuationSettings(save_latent=True, windows=2, overlap_frames=5, crossfade_frames=2)
            request = GenerationRequest(width=128, height=128, frames=22, mode="fl2va", first_frame=True)
            fake_p = SimpleNamespace(prompt="Same prompt", negative_prompt="neg", seeds=[10], steps=4, cfg_scale=2.0, rng=None, h3_state=H3RunState(captured_sample_call={"fn": lambda p_arg, x, c, uc: torch.zeros_like(x),
                                             "args": (None, torch.zeros(1, 1, 1, 10), "c1", "uc1"), "kwargs": {}}, continuation=ContinuationRunState(deferred_last=None)))
            class FakeSdCond(list):
                def __init__(self, items, is_negative_prompt=False):
                    super().__init__(items)
                    self.is_negative_prompt = is_negative_prompt

            fake_parser = SimpleNamespace(
                SdConditioning=FakeSdCond,
                get_learned_conditioning=lambda eng, prompts, steps: eng.get_learned_conditioning(prompts),
                get_multicond_learned_conditioning=lambda eng, prompts, steps: eng.get_learned_conditioning(prompts),
            )
            with _patch_loop_env(
                extra_modules={"prompt_parser": fake_parser},
                sparse_side_effect=lambda p_: sparse_calls.append(True),
            ):
                _, _, _, _, completed, _, _ = integration._run_continuation_windows(
                    fake_p, request, settings, engine,
                    np.zeros((22, 128, 128, 3), dtype=np.uint8),
                    np.zeros((2, round(22 / 24 * 32000)), dtype=np.float32),
                    torch.randn(*shapes.video), torch.randn(*shapes.audio), ckpt,
                )
            self.assertEqual(completed, 2)
            self.assertEqual(len(sparse_calls), 1)
            # Both pos and neg re-encoded on Window 2 with exact negative flag, and guide cleared.
            self.assertEqual(encoded, [
                (["Same prompt"], False, False, None),
                (["neg"], True, False, None),
            ])
            # Original guide restored after loop.
            self.assertEqual(engine.guide, "window1_guide")

    def test_interrupt_during_final_window_preserves_clean_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "out.h3cont.safetensors"
            shapes = _stream_shapes(22, 128, 128, audio=True)
            win1_video = torch.ones(*shapes.video)
            win1_audio = torch.ones(*shapes.audio)
            decode_calls = []

            class FakeEngine:
                def __init__(self):
                    self.first_frame = None
                    self.last_frame = None
                    self.guide = None
                    self.guide_latents = None
                    self.capture_latents = False
                    self.generation = _Generation(shapes=shapes, seed=7, audio_scale=4.0)

                def set_guide(self, g):
                    self.guide = g

                def set_guide_latents(self, gl):
                    self.guide_latents = gl

                def set_capture_latents(self, enabled):
                    self.capture_latents = enabled

                def prepare(self, frames, width, height, seed):
                    self.generation = _Generation(shapes=shapes, seed=seed, audio_scale=4.0)
                    return (1, 1, shapes.video_size + shapes.audio[1] * shapes.audio[2] * shapes.audio[3])

                def decode_first_stage(self, samples):
                    decode_calls.append(samples)

            fake_shared = SimpleNamespace(state=SimpleNamespace(interrupted=False, skipped=False))

            def interrupt_mid_sample(p_arg, x, c, uc):
                fake_shared.state.interrupted = True
                return torch.zeros_like(x)

            engine = FakeEngine()
            settings = extend.ContinuationSettings(save_latent=True, windows=2, overlap_frames=5, crossfade_frames=2)
            request = GenerationRequest(width=128, height=128, frames=22, mode="fl2va")
            fake_p = SimpleNamespace(prompt="One", negative_prompt="", seeds=[7], steps=4, cfg_scale=1.0, rng=None, h3_state=H3RunState(captured_sample_call={"fn": interrupt_mid_sample,
                                             "args": (None, torch.zeros(1, 1, 1, 10), "c1", "uc1"), "kwargs": {}}, continuation=ContinuationRunState(deferred_last=None)))
            with _patch_loop_env(fake_shared=fake_shared):
                frames, _, vid_lat, _, completed, last_seed, was_interrupted = integration._run_continuation_windows(
                    fake_p, request, settings, engine,
                    np.zeros((22, 128, 128, 3), dtype=np.uint8),
                    np.zeros((2, round(22 / 24 * 32000)), dtype=np.float32),
                    win1_video, win1_audio, ckpt,
                )
            self.assertTrue(was_interrupted)
            self.assertEqual(completed, 1)
            self.assertEqual(last_seed, 7)
            self.assertEqual(len(decode_calls), 0)
            self.assertEqual(frames.shape, (22, 128, 128, 3))
            self.assertTrue(torch.equal(vid_lat, win1_video))
            saved = extend.load_checkpoint(ckpt)
            self.assertEqual(saved.window_index, 1)
            self.assertTrue(torch.equal(saved.video_latent, win1_video))

    def test_stitch_videos_command_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "a.mp4"
            second = Path(tmp) / "b.mp4"
            out = Path(tmp) / "out.mp4"
            first.write_bytes(b"a")
            second.write_bytes(b"b")
            info = media.VideoInfo(128, 128, 5.0, True)

            def fake_run(cmd, **_kw):
                Path(cmd[-1]).write_bytes(b"ok")
                return SimpleNamespace(returncode=0, stderr=b"")

            with mock.patch("forge_h3.media.find_ffmpeg", return_value="ffmpeg"), \
                    mock.patch("forge_h3.media.probe_video", return_value=info), \
                    mock.patch("forge_h3.media.subprocess.run", side_effect=fake_run) as run_mock:
                media.stitch_videos(first, second, out, crossfade_frames=0)
                cmd_copy = run_mock.call_args[0][0]
                self.assertIn("concat", cmd_copy)
                self.assertIn("copy", cmd_copy)

                media.stitch_videos(first, second, out, crossfade_frames=6, first_frames=120)
                cmd_fade = run_mock.call_args[0][0]
                self.assertIn("-filter_complex", cmd_fade)
                self.assertTrue(any("xfade=" in arg and "acrossfade=" in arg for arg in cmd_fade))

            # Too-short clip raises instead of silently concatenating pre-sliced overlap frames.
            short = media.VideoInfo(128, 128, 0.1, True)
            with self.assertRaises(H3Error):
                with mock.patch("forge_h3.media.find_ffmpeg", return_value="ffmpeg"), \
                        mock.patch("forge_h3.media.probe_video", return_value=short):
                    media.stitch_videos(first, second, out, crossfade_frames=6)

            # One-sided audio raises cleanly instead of silently stripping audio.
            silent = media.VideoInfo(128, 128, 5.0, False)
            with self.assertRaises(H3Error):
                with mock.patch("forge_h3.media.find_ffmpeg", return_value="ffmpeg"), \
                        mock.patch("forge_h3.media.probe_video", side_effect=[info, silent]):
                    media.stitch_videos(first, second, out, crossfade_frames=0)

            with self.assertRaises(GenerationCancelled):
                with mock.patch("forge_h3.media.find_ffmpeg", return_value="ffmpeg"), \
                        mock.patch("forge_h3.media.probe_video", return_value=info):
                    media.stitch_videos(first, second, out, cancelled=lambda: True)

    def test_inline_prompts_split_and_resolve(self):
        self.assertEqual(extend.split_inline_prompts(""), [])
        self.assertEqual(extend.split_inline_prompts("Single shot --- not a separator line"), ["Single shot --- not a separator line"])
        self.assertEqual(extend.split_inline_prompts("\n---\nOnly one\n---\n"), ["Only one"])
        self.assertEqual(
            extend.split_inline_prompts("Win 1\n\n---\n\nWin 2\n  ----  \nWin 3"),
            ["Win 1", "Win 2", "Win 3"],
        )

        # Default settings auto-expand from lone --- separators in the main prompt.
        base = extend.ContinuationSettings()
        updated, first, split = extend.resolve_inline_prompts(base, "Win 1\n\n---\n\nWin 2\n\n---\n\nWin 3")
        self.assertTrue(split)
        self.assertEqual(first, "Win 1")
        self.assertEqual(updated.windows, 3)
        self.assertTrue(updated.save_latent)
        self.assertEqual(extend.parse_window_prompts(first, updated.window_prompts, updated.windows),
                         ["Win 1", "Win 2", "Win 3"])

        # Explicit Windows > 1 is respected instead of being overwritten by block count.
        explicit_win = extend.ContinuationSettings(windows=2, overlap_frames=39, crossfade_frames=2)
        updated2, first2, split2 = extend.resolve_inline_prompts(explicit_win, "A\n---\nB\n---\nC")
        self.assertTrue(split2)
        self.assertEqual(first2, "A")
        self.assertEqual(updated2.windows, 2)
        self.assertEqual((updated2.overlap_frames, updated2.crossfade_frames), (39, 2))
        self.assertEqual(extend.parse_window_prompts(first2, updated2.window_prompts, updated2.windows), ["A", "B"])

        # Non-empty Next window prompts box always takes precedence.
        with_extra = extend.ContinuationSettings(windows=2, window_prompts="Panel Win 2")
        same, raw, did_split = extend.resolve_inline_prompts(with_extra, "A\n---\nB")
        self.assertFalse(did_split)
        self.assertIs(same, with_extra)
        self.assertEqual(raw, "A\n---\nB")

        # Single block and non-separator prompts pass through untouched.
        same2, raw2, did_split2 = extend.resolve_inline_prompts(base, "Just one window")
        self.assertFalse(did_split2)
        self.assertEqual(raw2, "Just one window")
        self.assertFalse(same2.active)

        # More than MAX_WINDOWS inline blocks clamps cleanly.
        many = "\n---\n".join(f"W{i}" for i in range(extend.MAX_WINDOWS + 4))
        clamped, first_m, did_split_m = extend.resolve_inline_prompts(base, many)
        self.assertTrue(did_split_m)
        self.assertEqual(first_m, "W0")
        self.assertEqual(clamped.windows, extend.MAX_WINDOWS)

    def test_backward_direction_parse_and_settings(self):
        self.assertEqual(extend.parse_direction(None), extend.DIRECTION_FORWARD)
        self.assertEqual(extend.parse_direction(""), extend.DIRECTION_FORWARD)
        self.assertEqual(extend.parse_direction("forward"), extend.DIRECTION_FORWARD)
        self.assertEqual(extend.parse_direction("Backward"), extend.DIRECTION_BACKWARD)
        self.assertEqual(extend.parse_direction("  BACKWARD  "), extend.DIRECTION_BACKWARD)
        with self.assertRaises(H3Error):
            extend.parse_direction("sideways")

        # 7-item legacy API slice defaults cleanly to Forward.
        legacy = extend.parse_settings([False, "/tmp/a.h3cont.safetensors", 1, "22 frames (0.92 s)", 6, True, ""])
        self.assertEqual(legacy.direction, extend.DIRECTION_FORWARD)
        self.assertFalse(legacy.is_backward)

        # 8-item slice enables Backward and preserves it through resolve_inline_prompts.
        back = extend.parse_settings([False, "/tmp/a.h3cont.safetensors", 1, "22 frames (0.92 s)", 6, True, "", "Backward"])
        self.assertTrue(back.is_backward)
        self.assertIn("resumed backward", back.label())
        resolved, first, did_split = extend.resolve_inline_prompts(back, "Earlier 1\n---\nEarlier 2")
        self.assertTrue(did_split)
        self.assertEqual(first, "Earlier 1")
        self.assertEqual(resolved.direction, extend.DIRECTION_BACKWARD)
        self.assertEqual(resolved.windows, 2)
        self.assertIn("prepend -204 frames", extend.format_plan(124, resolved))

        # Backward selected without a latent file prompts user cleanly.
        idle_back = extend.ContinuationSettings(direction=extend.DIRECTION_BACKWARD)
        self.assertFalse(idle_back.active)
        self.assertIn(".h3cont.safetensors", extend.format_plan(124, idle_back))

        # Metadata sidecar omits direction for Forward and records Backward.
        fwd_meta = extend.metadata_sidecar_text("a.mp4", 102, 226, 2)
        self.assertNotIn("direction", fwd_meta["continuation"])
        bwd_meta = extend.metadata_sidecar_text("b.mp4", 102, 226, 2, direction=extend.DIRECTION_BACKWARD)
        self.assertEqual(bwd_meta["continuation"]["direction"], extend.DIRECTION_BACKWARD)

    def test_slice_head_phase_alignment_and_pack(self):
        target_frames = 124
        vid = torch.arange(1 * 24 * 37 * 4 * 4, dtype=torch.float32).reshape(1, 24, 37, 4, 4)
        aud = torch.arange(1 * 32 * 2 * 207, dtype=torch.float32).reshape(1, 32, 2, 207)
        for overlap in extend.OVERLAP_CHOICES:
            vt = extend.overlap_latent_t(overlap)
            at = extend.overlap_audio_t(overlap)
            guide = extend.slice_head(vid, aud, overlap, target_frames)
            self.assertEqual(guide["resolved_frame_index"], target_frames - overlap)
            self.assertEqual(tuple(guide["latent"].shape), (1, 24, vt, 4, 4))
            self.assertTrue(torch.equal(guide["latent"], vid[:, :, :vt, :, :]))
            self.assertEqual(tuple(guide["audio_latent"].shape), (1, 32, 2, at))
            self.assertTrue(torch.equal(guide["audio_latent"], aud[:, :, :, :at]))

            # Verify pack_guide_latents accepts the backward anchor frame and trims audio to fit.
            class _Shapes:
                video = (1, 24, 37, 4, 4)
                audio = (1, 32, 2, 207)

            packed = extend.pack_guide_latents(guide, _Shapes())
            self.assertEqual(packed["resolved_frame_index"], target_frames - overlap)
            expected_room = int(207 - extend.FRAME_RESCALE * (target_frames - overlap))
            self.assertEqual(packed["audio_latent"].shape[-1], min(at, expected_room))

        # Arbitrary middle frame index is rejected.
        bad_guide = extend.slice_head(vid, aud, 22, target_frames)
        bad_guide["resolved_frame_index"] = 50

        class _Shapes2:
            video = (1, 24, 37, 4, 4)
            audio = (1, 32, 2, 207)

        with self.assertRaises(H3Error):
            extend.pack_guide_latents(bad_guide, _Shapes2())

        # Target frames must exceed overlap.
        with self.assertRaises(H3Error):
            extend.slice_head(vid, aud, 22, 22)

    def test_prepend_video_and_audio_blending(self):
        # Prepend earlier window (0..123) before later accumulated clip (100..223) with 22f overlap.
        prev = np.zeros((124, 4, 4, 3), dtype=np.uint8)
        acc = np.full((124, 4, 4, 3), 200, dtype=np.uint8)
        hard = extend.blend_video_prepend(prev, acc, overlap_frames=22, crossfade_frames=0)
        self.assertEqual(hard.shape, (226, 4, 4, 3))
        self.assertTrue(np.all(hard[:102] == 0))
        self.assertTrue(np.all(hard[102:] == 200))

        faded = extend.blend_video_prepend(prev, acc, overlap_frames=22, crossfade_frames=6)
        self.assertEqual(faded.shape, (226, 4, 4, 3))
        self.assertTrue(np.all(faded[:102] == 0))
        self.assertTrue(np.all(faded[108:] == 200))
        ramp = faded[102:108, 0, 0, 0].tolist()
        self.assertEqual(ramp, sorted(ramp))
        self.assertGreater(ramp[0], 0)
        self.assertLess(ramp[-1], 200)

        # Equal-power audio prepend preserves exact length and smooth transition.
        ov_s = extend.overlap_audio_samples(22)
        prev_a = np.ones((2, 165333), dtype=np.float32) * 0.25
        acc_a = np.ones((2, 165333), dtype=np.float32) * 0.75
        out_a = extend.blend_audio_prepend(prev_a, acc_a, ov_s, crossfade_samples=8000)
        self.assertEqual(out_a.shape, (2, 165333 - ov_s + 165333))
        self.assertTrue(np.allclose(out_a[:, :165333 - ov_s], 0.25))
        self.assertTrue(np.allclose(out_a[:, 165333 - ov_s + 8000:], 0.75))

        # High-level prepend_window wrapper.
        wf, wa = extend.prepend_window(acc, acc_a, prev, prev_a, overlap_frames=22, crossfade_frames=6)
        self.assertEqual(wf.shape[0], 226)
        self.assertIsNotNone(wa)
        self.assertEqual(wa.shape[1], 165333 - ov_s + 165333)

    def test_backward_validate_request(self):
        class _Req:
            def __init__(self, mode="fl2va", last_frame=False, output="Video", frames=124):
                self.mode = mode
                self.last_frame = last_frame
                self.output = output
                self.frames = frames

        back = extend.ContinuationSettings(continue_from="a.h3cont.safetensors", direction=extend.DIRECTION_BACKWARD)
        # Backward rejects last_frame (end is pinned by saved latent).
        with self.assertRaises(H3Error):
            extend.validate_request(back, _Req(last_frame=True), is_img2img=False, has_guide=False)
        # Backward allows img2img first_frame in FL2VA mode (full bridge from image into saved clip).
        extend.validate_request(back, _Req(last_frame=False), is_img2img=True, has_guide=False)
        # Backward still rejects Guide accordion.
        with self.assertRaises(H3Error):
            extend.validate_request(back, _Req(last_frame=False), is_img2img=False, has_guide=True)

    def test_export_and_stitch_backward_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_target = Path(tmp) / "part_back.mp4"
            later_clip = Path(tmp) / "part_later.mp4"
            later_clip.write_bytes(b"mp4")

            frames = np.zeros((124, 8, 8, 3), dtype=np.uint8)
            frames[:102] = 10   # new earlier frames
            frames[102:] = 200  # overlap region matching start of later_clip
            audio_len = round(124 / extend.FPS * extend.SAMPLE_RATE)
            audio = np.ones((2, audio_len), dtype=np.float32) * 0.1
            audio[:, -extend.overlap_audio_samples(22):] = 0.9

            settings = extend.ContinuationSettings(
                save_latent=True,
                continue_from=str(Path(tmp) / "part_later.h3cont.safetensors"),
                windows=1,
                overlap_frames=22,
                crossfade_frames=6,
                stitch_previous=True,
                direction=extend.DIRECTION_BACKWARD,
            )
            processed = types.SimpleNamespace(comments="")
            exported_calls = []
            stitched_calls = []

            def fake_export(f, a, target, **_kw):
                exported_calls.append((f.copy(), None if a is None else a.copy(), str(target)))
                return str(target)

            def fake_stitch(first, second, target, **kw):
                stitched_calls.append((str(first), str(second), str(target), kw))
                return str(target)

            fake_shared = types.SimpleNamespace(opts=types.SimpleNamespace(h3_ffmpeg_path=""))
            with mock.patch.dict(sys.modules, {"modules": types.SimpleNamespace(shared=fake_shared)}), \
                    mock.patch.object(video_export, "export_video", side_effect=fake_export), \
                    mock.patch.object(video_export, "stitch_videos", side_effect=fake_stitch):
                output_path, final_path, exp_f, exp_a, total_f, stitched_prev = (
                    integration._export_and_stitch_continuation(
                        out_target, frames, audio, settings, str(later_clip), 124, "", lambda: False, processed
                    )
                )

            self.assertEqual(output_path, str(out_target))
            self.assertEqual(total_f, 102 + 124)
            self.assertEqual(stitched_prev, str(later_clip))
            self.assertEqual(exp_f.shape[0], 102)
            self.assertTrue(np.all(exp_f == 10))
            self.assertEqual(exp_a.shape[1], audio_len - extend.overlap_audio_samples(22))
            self.assertTrue(np.allclose(exp_a, 0.1))

            # First export is the trimmed new head; second export is blend_tmp (102 + 6 = 108 frames).
            self.assertEqual(len(exported_calls), 2)
            self.assertEqual(exported_calls[1][0].shape[0], 108)
            self.assertTrue(np.all(exported_calls[1][0][:102] == 10))
            self.assertTrue(np.all(exported_calls[1][0][102:] == 200))

            # Stitch puts blend_tmp FIRST and later_clip SECOND!
            self.assertEqual(len(stitched_calls), 1)
            first_in, second_in, stitched_out, kw = stitched_calls[0]
            self.assertIn("-blend.mp4", first_in)
            self.assertEqual(second_in, str(later_clip))
            self.assertEqual(stitched_out, final_path)
            self.assertEqual(kw["crossfade_frames"], 6)
            self.assertEqual(kw["first_frames"], 108)

    def test_capture_and_restore_both_sampler_methods(self):
        class FakeSampler:
            def sample(self, p, x, c, uc):
                return ("txt2img", x)

            def sample_img2img(self, p, x, noise, c, uc, image_conditioning=None):
                return ("img2img", x, noise)

        sampler = FakeSampler()
        orig_sample = sampler.sample
        orig_i2i = sampler.sample_img2img
        p = SimpleNamespace(sampler=sampler, h3_state=H3RunState(captured_sample_call=None))

        integration._capture_continuation_sample(p)
        self.assertNotEqual(sampler.sample, orig_sample)
        self.assertNotEqual(sampler.sample_img2img, orig_i2i)

        # Restoring before entering either wrapper puts both back.
        integration._restore_continuation_sampler(p)
        self.assertEqual(sampler.sample, orig_sample)
        self.assertEqual(sampler.sample_img2img, orig_i2i)

        # Calling sample_img2img captures kind="sample_img2img" and restores both methods immediately.
        integration._capture_continuation_sample(p)
        res = sampler.sample_img2img(p, "init0", "noise0", "c0", "uc0", image_conditioning="ic0")
        self.assertEqual(res, ("img2img", "init0", "noise0"))
        self.assertEqual(sampler.sample, orig_sample)
        self.assertEqual(sampler.sample_img2img, orig_i2i)
        self.assertEqual(p.h3_state.captured_sample_call["kind"], "sample_img2img")
        self.assertEqual(p.h3_state.captured_sample_call["kwargs"], {"image_conditioning": "ic0"})

    def test_img2img_continuation_replays_shifted_args_and_clears_first_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "i2i.h3cont.safetensors"
            shapes = _stream_shapes(22, 128, 128, audio=True)
            encoded = []
            sampled = []

            class FakeEngine:
                def __init__(self):
                    self.first_frame = torch.zeros(1, 128, 128, 3)
                    self.last_frame = None
                    self.guide = None
                    self.guide_latents = None
                    self.capture_latents = False
                    self.generation = _Generation(shapes=shapes, seed=42, audio_scale=4.0)

                def set_guide(self, g):
                    self.guide = g

                def set_guide_latents(self, gl):
                    self.guide_latents = gl

                def set_capture_latents(self, enabled):
                    self.capture_latents = enabled

                def get_learned_conditioning(self, prompts):
                    encoded.append((list(prompts), self.first_frame is not None))
                    return f"cond:{prompts[0]}"

                def prepare(self, frames, width, height, seed):
                    self.generation = _Generation(shapes=shapes, seed=seed, audio_scale=4.0)
                    return (1, 1, shapes.video_size + shapes.audio[1] * shapes.audio[2] * shapes.audio[3])

                def decode_first_stage(self, samples):
                    self.generation.frames = torch.full((22, 3, 128, 128), 0.5)
                    self.generation.waveform = torch.zeros((2, round(22 / 24 * 32000)))
                    self.generation.video_latent = torch.randn(*shapes.video)
                    self.generation.audio_latent = torch.randn(*shapes.audio)

            def fake_i2i(p_arg, x, noise, c, uc, image_conditioning=None):
                sampled.append({
                    "p_init_zero": float(p_arg.init_latent.abs().sum()) == 0.0,
                    "x_zero": float(x.abs().sum()) == 0.0,
                    "noise_val": float(noise.mean()),
                    "c": c,
                    "uc": uc,
                    "ic": image_conditioning,
                })
                return noise

            engine = FakeEngine()
            settings = extend.ContinuationSettings(
                save_latent=True, windows=2, overlap_frames=5, crossfade_frames=2, window_prompts="Second beat"
            )
            request = GenerationRequest(width=128, height=128, frames=22, mode="fl2va", first_frame=True)
            fake_p = SimpleNamespace(prompt="First beat", negative_prompt="neg", seeds=[42], steps=8, cfg_scale=1.0, rng=None, init_latent=torch.ones(1, 1, 1, 10), h3_state=H3RunState(captured_sample_call={
                    "kind": "sample_img2img",
                    "fn": fake_i2i,
                    "args": (None, torch.zeros(1, 1, 1, 10), torch.full((1, 1, 1, 10), 2.0), "c1", "uc1"),
                    "kwargs": {"image_conditioning": "ic1"},
                }, continuation=ContinuationRunState(deferred_last=None, deferred_first=None)))
            with _patch_loop_env(rng_fill=3.0):
                _, _, _, _, completed, last_seed, was_interrupted = integration._run_continuation_windows(
                    fake_p, request, settings, engine,
                    np.zeros((22, 128, 128, 3), dtype=np.uint8),
                    np.zeros((2, round(22 / 24 * 32000)), dtype=np.float32),
                    torch.randn(*shapes.video), torch.randn(*shapes.audio), ckpt,
                )

            self.assertFalse(was_interrupted)
            self.assertEqual(completed, 2)
            self.assertEqual(last_seed, 43)
            self.assertEqual(encoded, [(["Second beat"], False)])
            self.assertEqual(sampled, [{
                "p_init_zero": True,
                "x_zero": True,
                "noise_val": 3.0,
                "c": "cond:Second beat",
                "uc": "uc1",
                "ic": "ic1",
            }])


class BridgeModeTests(unittest.TestCase):
    def test_direction_settings_and_stale_end_path_ignored(self):
        self.assertEqual(extend.parse_direction("bridge"), extend.DIRECTION_BRIDGE)
        self.assertEqual(extend.parse_direction("  BRIDGE "), extend.DIRECTION_BRIDGE)
        with self.assertRaises(H3Error):
            extend.parse_direction("sideways")

        # 8-item legacy tuple still defaults continue_to to ""
        legacy = extend.parse_settings([False, "/tmp/a.h3cont.safetensors", 1, "22 frames (0.92 s)", 6, True, "", "Forward"])
        self.assertEqual(legacy.continue_to, "")
        self.assertFalse(legacy.is_bridge)

        # Switching away from Bridge ignores a stale hidden cont_to file path
        fwd = extend.parse_settings([
            False, "/tmp/a.h3cont.safetensors", 1, "22 frames (0.92 s)", 6, True, "",
            "Forward", "/tmp/b.h3cont.safetensors",
        ])
        self.assertEqual(fwd.continue_to, "")
        self.assertFalse(fwd.is_bridge)

        bridge = extend.parse_settings([
            False, "/tmp/a.h3cont.safetensors", 1, "5 frames (0.21 s)", 2, True, "",
            "Bridge", "/tmp/b.h3cont.safetensors",
        ])
        self.assertTrue(bridge.is_bridge)
        self.assertTrue(bridge.active)
        self.assertTrue(bridge.save_latent)
        self.assertEqual(bridge.continue_from, "/tmp/a.h3cont.safetensors")
        self.assertEqual(bridge.continue_to, "/tmp/b.h3cont.safetensors")
        self.assertIn("bridged", bridge.label())

        # resolve_inline_prompts keeps continue_to intact
        resolved, first, split = extend.resolve_inline_prompts(bridge, "Mid one\n---\nMid two")
        self.assertTrue(split)
        self.assertEqual(first, "Mid one")
        self.assertEqual(resolved.windows, 2)
        self.assertEqual(resolved.continue_to, "/tmp/b.h3cont.safetensors")

    def test_validate_request_bridge_rules(self):
        req_fl2va = GenerationRequest(width=128, height=128, frames=124, mode="fl2va")
        req_ref = GenerationRequest(width=128, height=128, frames=124, mode="ref2va", references=1)
        req_last = GenerationRequest(width=128, height=128, frames=124, mode="fl2va", last_frame=True)
        req_short = GenerationRequest(width=128, height=128, frames=39, mode="fl2va")

        bridge = extend.ContinuationSettings(
            save_latent=True, continue_from="a.h3cont.safetensors", continue_to="b.h3cont.safetensors",
            windows=1, overlap_frames=22, crossfade_frames=6, direction=extend.DIRECTION_BRIDGE,
        )
        extend.validate_request(bridge, req_fl2va, is_img2img=False, has_guide=False)
        extend.validate_request(bridge, req_ref, is_img2img=True, has_guide=False)

        with self.assertRaises(H3Error):
            extend.validate_request(bridge, req_fl2va, is_img2img=True, has_guide=False)
        with self.assertRaises(H3Error):
            extend.validate_request(bridge, req_last, is_img2img=False, has_guide=False)
        with self.assertRaises(H3Error):
            extend.validate_request(bridge, req_fl2va, is_img2img=False, has_guide=True)
        with self.assertRaises(H3Error):
            extend.validate_request(bridge, req_short, is_img2img=False, has_guide=False)

        missing_end = extend.ContinuationSettings(
            save_latent=True, continue_from="a.h3cont.safetensors", continue_to="",
            direction=extend.DIRECTION_BRIDGE,
        )
        with self.assertRaises(H3Error):
            extend.validate_request(missing_end, req_fl2va, is_img2img=False, has_guide=False)

        missing_start = extend.ContinuationSettings(
            save_latent=True, continue_from="", continue_to="b.h3cont.safetensors",
            direction=extend.DIRECTION_BRIDGE,
        )
        with self.assertRaises(H3Error):
            extend.validate_request(missing_start, req_fl2va, is_img2img=False, has_guide=False)

    def test_pack_guide_latents_list_and_packed_layout_bridge_with_refs(self):
        shapes = _stream_shapes(124, 128, 128, audio=True)
        vid_a = torch.randn(*shapes.video)
        aud_a = torch.randn(*shapes.audio)
        vid_b = torch.randn(*shapes.video)
        aud_b = torch.randn(*shapes.audio)

        start_tail = extend.slice_tail(vid_a, aud_a, 22)
        end_head = extend.slice_head(vid_b, aud_b, 22, 124)
        self.assertEqual(start_tail["resolved_frame_index"], 0)
        self.assertEqual(end_head["resolved_frame_index"], 102)

        self.assertEqual(extend.pack_guide_latents_list(None, shapes), [])
        packed_single = extend.pack_guide_latents_list(start_tail, shapes)
        self.assertEqual(len(packed_single), 1)

        packed = extend.pack_guide_latents_list([start_tail, end_head], shapes)
        self.assertEqual([g["resolved_frame_index"] for g in packed], [0, 102])
        self.assertEqual(tuple(packed[0]["latent"].shape), (1, 24, 7, 8, 8))
        self.assertEqual(tuple(packed[1]["latent"].shape), (1, 24, 7, 8, 8))

        # Two cond video/audio segments + Ref2VA ref image + target video/audio in PackedLayout
        refs = [{"kind": "image", "latent_h": 8, "latent_w": 8, "latent": torch.randn(1, 24, 1, 8, 8)}]
        layout = PackedLayout(16, 37, 8, 8, 207, keyframes=packed, refs=refs)
        kinds = [kind for _, _, kind in layout.segments]
        self.assertEqual(kinds.count("cond"), 2)
        self.assertEqual(kinds.count("cond_audio"), 2)
        self.assertEqual(kinds.count("ref_img"), 1)
        self.assertEqual(int((~layout.img_update).sum()), (7 + 7 + 1) * 4 * 4)
        self.assertEqual(int((~layout.audio_update).sum()), (37 + 37) * 2)

        # Reject duplicate anchor index
        with self.assertRaises(H3Error):
            extend.pack_guide_latents_list([start_tail, start_tail], shapes)

        # Reject overlapping start + end spans whose sum >= target latent length
        big_start = extend.slice_tail(vid_a, aud_a, 22)
        big_end = extend.slice_head(vid_b, aud_b, 22, 39)
        with self.assertRaises(H3Error):
            extend.pack_guide_latents_list([big_start, big_end], _stream_shapes(39, 128, 128, audio=True))

    def test_format_plan_infotext_sidecar_and_bridge_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            a_path = Path(tmp) / "a.h3cont.safetensors"
            b_path = Path(tmp) / "b.h3cont.safetensors"
            c_path = Path(tmp) / "c.h3cont.safetensors"
            extend.save_checkpoint(a_path, torch.zeros(1, 24, 7, 8, 8), torch.zeros(1, 32, 2, 37),
                                   frames=22, width=128, height=128)
            extend.save_checkpoint(b_path, torch.zeros(1, 24, 7, 8, 8), None,
                                   frames=22, width=128, height=128)
            extend.save_checkpoint(c_path, torch.zeros(1, 24, 7, 10, 8), torch.zeros(1, 32, 2, 37),
                                   frames=22, width=128, height=160)

            summary_ok = extend.summarize_bridge_checkpoints(a_path, a_path)
            self.assertIn("Start `a.h3cont.safetensors`", summary_ok)
            self.assertIn("End `a.h3cont.safetensors`", summary_ok)
            self.assertNotIn("Warning", summary_ok)

            summary_missing = extend.summarize_bridge_checkpoints(a_path, "")
            self.assertIn("End latent: not loaded.", summary_missing)

            summary_aud = extend.summarize_bridge_checkpoints(a_path, b_path)
            self.assertIn("audio mismatch", summary_aud)

            summary_dim = extend.summarize_bridge_checkpoints(a_path, c_path)
            self.assertIn("size mismatch", summary_dim)

            state_a = extend.load_checkpoint(a_path)
            state_b = extend.load_checkpoint(b_path)
            bridge = extend.ContinuationSettings(
                save_latent=True, continue_from=str(a_path), continue_to=str(b_path),
                windows=1, overlap_frames=22, crossfade_frames=6, direction=extend.DIRECTION_BRIDGE,
            )
            info = extend.plan_infotext(bridge, state_a, state_b)
            self.assertEqual(info[extend.LATENT_INFOTEXT], "a.h3cont.safetensors")
            self.assertEqual(info[extend.LATENT_END_INFOTEXT], "b.h3cont.safetensors")

            plan = extend.format_plan(124, bridge)
            self.assertIn("bridge +80 frames", plan)
            self.assertIn("start/end overlaps", plan)

            bridge_2w = extend.ContinuationSettings(
                save_latent=True, continue_from=str(a_path), continue_to=str(b_path),
                windows=2, overlap_frames=22, crossfade_frames=6, direction=extend.DIRECTION_BRIDGE,
            )
            # 2 * (124 - 22) - 22 = 182
            self.assertIn("bridge +182 frames", extend.format_plan(124, bridge_2w))

            idle_bridge = extend.ContinuationSettings(direction=extend.DIRECTION_BRIDGE)
            self.assertIn("load both Start and End", extend.format_plan(124, idle_bridge))
            self.assertIn("twice the overlap", extend.format_plan(39, bridge))

            side = extend.metadata_sidecar_text(
                "a.mp4", 80, 328, 3, direction=extend.DIRECTION_BRIDGE, end_video="b.mp4"
            )
            self.assertEqual(side["continuation"]["direction"], extend.DIRECTION_BRIDGE)
            self.assertEqual(side["continuation"]["end_video"], "b.mp4")

    def test_export_and_stitch_bridge_two_pass_and_fallbacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip_a = root / "clip_a.mp4"
            clip_b = root / "clip_b.mp4"
            clip_a.write_bytes(b"a")
            clip_b.write_bytes(b"b")
            out_target = root / "bridge.mp4"
            settings = extend.ContinuationSettings(
                save_latent=True, continue_from="a.h3cont.safetensors", continue_to="b.h3cont.safetensors",
                overlap_frames=22, crossfade_frames=6, stitch_previous=True, direction=extend.DIRECTION_BRIDGE,
            )
            frames = np.zeros((124, 32, 32, 3), dtype=np.uint8)
            frames[:22] = 10
            frames[22:102] = 128
            frames[102:] = 240
            audio_len = round(124 / 24 * 32000)
            audio = np.full((2, audio_len), 0.25, dtype=np.float32)

            exported_calls = []
            stitched_calls = []

            def fake_export(f, a, target, **kw):
                exported_calls.append((f.copy(), None if a is None else a.copy(), Path(target)))
                Path(target).write_bytes(b"mp4")
                return str(target)

            def fake_stitch(first_in, second_in, target, **kw):
                stitched_calls.append((Path(first_in), Path(second_in), Path(target), kw))
                Path(target).write_bytes(b"stitched")
                return str(target)

            fake_shared = types.SimpleNamespace(opts=types.SimpleNamespace(h3_ffmpeg_path=""))
            processed = SimpleNamespace(comments="")

            with mock.patch.dict(sys.modules, {"modules": types.SimpleNamespace(shared=fake_shared)}), \
                    mock.patch.object(video_export, "export_video", side_effect=fake_export), \
                    mock.patch.object(video_export, "stitch_videos", side_effect=fake_stitch):
                output_path, final_path, exp_f, exp_a, total_f, stitched_prev = (
                    integration._export_and_stitch_continuation(
                        out_target, frames, audio, settings, str(clip_a), 124, "", lambda: False, processed,
                        end_video_path=str(clip_b), end_total_frames=124, bridge_completed=True,
                    )
                )

            self.assertEqual(output_path, str(out_target))
            self.assertTrue(final_path.endswith("bridge-stitched.mp4"))
            self.assertEqual(stitched_prev, str(clip_a))
            # Standalone trimmed middle = 124 - 2*22 = 80 frames; total = 124 + 80 + 124 = 328
            self.assertEqual(exp_f.shape[0], 80)
            self.assertTrue(np.all(exp_f == 128))
            self.assertEqual(exp_a.shape[1], audio_len - 2 * extend.overlap_audio_samples(22))
            self.assertEqual(total_f, 328)
            # blend_tmp = 6 + 80 + 6 = 92 frames
            self.assertEqual(len(exported_calls), 2)
            self.assertEqual(exported_calls[1][0].shape[0], 92)
            self.assertTrue(np.all(exported_calls[1][0][:6] == 10))
            self.assertTrue(np.all(exported_calls[1][0][6:86] == 128))
            self.assertTrue(np.all(exported_calls[1][0][86:] == 240))
            # Two-pass stitch: (clip_a + blend_tmp) -> mid_tmp; (mid_tmp + clip_b) -> stitched_target
            self.assertEqual(len(stitched_calls), 2)
            self.assertEqual(stitched_calls[0][0], clip_a)
            self.assertIn("-bridge-blend.mp4", stitched_calls[0][1].name)
            self.assertIn("-bridge-mid.mp4", stitched_calls[0][2].name)
            self.assertEqual(stitched_calls[0][3]["crossfade_frames"], 6)
            self.assertEqual(stitched_calls[0][3]["first_frames"], 124)
            self.assertEqual(stitched_calls[1][0], stitched_calls[0][2])
            self.assertEqual(stitched_calls[1][1], clip_b)
            self.assertEqual(stitched_calls[1][3]["crossfade_frames"], 6)
            self.assertEqual(stitched_calls[1][3]["first_frames"], 124 + 80 + 6)
            # Temp files cleaned up
            self.assertFalse(exported_calls[1][2].exists())
            self.assertFalse(stitched_calls[0][2].exists())

            # Only End clip present
            exported_calls.clear()
            stitched_calls.clear()
            with mock.patch.dict(sys.modules, {"modules": types.SimpleNamespace(shared=fake_shared)}), \
                    mock.patch.object(video_export, "export_video", side_effect=fake_export), \
                    mock.patch.object(video_export, "stitch_videos", side_effect=fake_stitch):
                _, _, _, _, total_end_only, prev_end_only = integration._export_and_stitch_continuation(
                    out_target, frames, audio, settings, "", 0, "", lambda: False, SimpleNamespace(comments=""),
                    end_video_path=str(clip_b), end_total_frames=124, bridge_completed=True,
                )
            self.assertEqual(total_end_only, 204)
            self.assertEqual(prev_end_only, "")
            self.assertEqual(len(stitched_calls), 1)
            self.assertEqual(stitched_calls[0][1], clip_b)
            self.assertEqual(stitched_calls[0][3]["first_frames"], 80 + 6)
            self.assertEqual(exported_calls[1][0].shape[0], 86)

            # Interrupted before final window (bridge_completed=False) trims only Start overlap
            exported_calls.clear()
            stitched_calls.clear()
            with mock.patch.dict(sys.modules, {"modules": types.SimpleNamespace(shared=fake_shared)}), \
                    mock.patch.object(video_export, "export_video", side_effect=fake_export), \
                    mock.patch.object(video_export, "stitch_videos", side_effect=fake_stitch):
                _, _, exp_part, _, total_part, _ = integration._export_and_stitch_continuation(
                    out_target, frames, audio, settings, str(clip_a), 124, "", lambda: False,
                    SimpleNamespace(comments=""),
                    end_video_path=str(clip_b), end_total_frames=124, bridge_completed=False,
                )
            self.assertEqual(exp_part.shape[0], 102)
            self.assertEqual(total_part, 226)
            self.assertEqual(len(stitched_calls), 1)
            self.assertEqual(stitched_calls[0][0], clip_a)

    def test_multi_window_bridge_attaches_deferred_end_head_on_final_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "bridge.h3cont.safetensors"
            shapes = _stream_shapes(22, 128, 128, audio=True)
            seen_guides = []

            class FakeEngine:
                def __init__(self):
                    self.first_frame = None
                    self.last_frame = None
                    self.guide = None
                    self.guide_latents = None
                    self.capture_latents = False
                    self.generation = _Generation(shapes=shapes, seed=50, audio_scale=4.0)

                def set_guide(self, g):
                    self.guide = g

                def set_guide_latents(self, gl):
                    self.guide_latents = gl

                def set_capture_latents(self, enabled):
                    self.capture_latents = enabled

                def get_learned_conditioning(self, prompts):
                    return [torch.zeros(4, 8)]

                def prepare(self, frames, width, height, seed):
                    seen_guides.append(self.guide_latents)
                    self.generation = _Generation(shapes=shapes, seed=seed, audio_scale=4.0)
                    return (1, 1, shapes.video_size + shapes.audio[1] * shapes.audio[2] * shapes.audio[3])

                def decode_first_stage(self, samples):
                    self.generation.frames = torch.full((22, 3, 128, 128), 0.5)
                    self.generation.waveform = torch.zeros((2, round(22 / 24 * 32000)))
                    self.generation.video_latent = torch.randn(*shapes.video)
                    self.generation.audio_latent = torch.randn(*shapes.audio)

            end_head = extend.slice_head(torch.randn(*shapes.video), torch.randn(*shapes.audio), 5, 22)
            engine = FakeEngine()
            settings = extend.ContinuationSettings(
                save_latent=True, continue_from="a.h3cont.safetensors", continue_to="b.h3cont.safetensors",
                windows=3, overlap_frames=5, crossfade_frames=2, direction=extend.DIRECTION_BRIDGE,
                window_prompts="Mid 2\n---\nMid 3",
            )
            request = GenerationRequest(width=128, height=128, frames=22, mode="fl2va")
            fake_p = SimpleNamespace(prompt="Mid 1", negative_prompt="", seeds=[50], steps=4, cfg_scale=1.0, rng=None, h3_state=H3RunState(captured_sample_call={
                    "fn": lambda p_arg, x, c, uc: torch.zeros_like(x),
                    "args": (None, torch.zeros(1, 1, 1, 10), "c1", "uc1"),
                    "kwargs": {},
                }, continuation=ContinuationRunState(deferred_last=None, deferred_first=None, end_head=end_head)))
            with _patch_loop_env():
                _, _, _, _, completed, _, was_interrupted = integration._run_continuation_windows(
                    fake_p, request, settings, engine,
                    np.zeros((22, 128, 128, 3), dtype=np.uint8),
                    np.zeros((2, round(22 / 24 * 32000)), dtype=np.float32),
                    torch.randn(*shapes.video), torch.randn(*shapes.audio), ckpt,
                )

            self.assertFalse(was_interrupted)
            self.assertEqual(completed, 3)
            # Window 2 gets only tail_guide (dict); Window 3 (final) gets [tail_guide, end_head]
            self.assertIsInstance(seen_guides[0], dict)
            self.assertEqual(seen_guides[0]["resolved_frame_index"], 0)
            self.assertIsInstance(seen_guides[1], list)
            self.assertEqual([g["resolved_frame_index"] for g in seen_guides[1]], [0, 17])
            self.assertIsNone(fake_p.h3_state.continuation.end_head)

    def test_audit_fixes_overlap_error_cleanup_and_asymmetric_xfade(self):
        # Exact summed overlap frame count (22 + 22 = 44, not 39)
        shapes_39 = _stream_shapes(39, 128, 128, audio=True)
        vid = torch.zeros(1, 24, 37, 8, 8)
        aud = torch.zeros(1, 32, 2, 207)
        s_tail = extend.slice_tail(vid, aud, 22)
        e_head = extend.slice_head(vid, aud, 22, 39)
        with self.assertRaises(H3Error) as ctx:
            extend.pack_guide_latents_list([s_tail, e_head], shapes_39)
        self.assertIn("44 frames", str(ctx.exception))

        # resolve_previous_video uses custom label="end video"
        with tempfile.TemporaryDirectory() as tmp:
            state = extend.ContinuationState(
                path=Path(tmp) / "end.h3cont.safetensors",
                video_latent=torch.zeros(1, 24, 7, 8, 8),
                audio_latent=None, frames=22, width=128, height=128,
                previous_video=str(Path(tmp) / "missing_end.mp4"),
            )
            resolved, note = extend.resolve_previous_video(state, label="end video")
            self.assertIsNone(resolved)
            self.assertIn("End video not found", note)

            # Asymmetric crossfade (short Start clip skips start fade, keeps end fade) + temp cleanup on exception
            root = Path(tmp)
            clip_a = root / "a.mp4"
            clip_b = root / "b.mp4"
            clip_a.write_bytes(b"a")
            clip_b.write_bytes(b"b")
            out_target = root / "bridge.mp4"
            settings = extend.ContinuationSettings(
                save_latent=True, continue_from="a.h3cont.safetensors", continue_to="b.h3cont.safetensors",
                overlap_frames=22, crossfade_frames=6, stitch_previous=True, direction=extend.DIRECTION_BRIDGE,
            )
            frames = np.zeros((124, 32, 32, 3), dtype=np.uint8)
            audio = np.zeros((2, round(124 / 24 * 32000)), dtype=np.float32)
            created_tmps = []
            stitched = []

            def fake_export(f, a, target, **kw):
                created_tmps.append((f.shape[0], Path(target)))
                Path(target).write_bytes(b"mp4")
                return str(target)

            def fake_stitch(first_in, second_in, target, **kw):
                stitched.append((Path(first_in), Path(second_in), Path(target), kw))
                Path(target).write_bytes(b"stitched")
                return str(target)

            fake_shared = types.SimpleNamespace(opts=types.SimpleNamespace(h3_ffmpeg_path=""))
            proc = SimpleNamespace(comments="")
            with mock.patch.dict(sys.modules, {"modules": types.SimpleNamespace(shared=fake_shared)}), \
                    mock.patch.object(video_export, "export_video", side_effect=fake_export), \
                    mock.patch.object(video_export, "stitch_videos", side_effect=fake_stitch):
                integration._export_and_stitch_continuation(
                    out_target, frames, audio, settings, str(clip_a), 4, "", lambda: False, proc,
                    end_video_path=str(clip_b), end_total_frames=124, bridge_completed=True,
                )
            # Start clip (4f) <= fade (6f), so start fade=0 and end fade=6 -> blend_tmp = 80 + 6 = 86 frames
            self.assertEqual(created_tmps[1][0], 86)
            self.assertEqual(stitched[0][3]["crossfade_frames"], 0)
            self.assertEqual(stitched[1][3]["crossfade_frames"], 6)
            self.assertEqual(stitched[1][3]["first_frames"], 4 + 80 + 6)
            self.assertIn("skipped crossfade", proc.comments)
            self.assertFalse(created_tmps[1][1].exists())
            self.assertFalse(stitched[0][2].exists())

            # Temp files cleaned up even when Pass 2 stitch raises
            created_tmps.clear()
            stitched.clear()

            def boom_on_second(first_in, second_in, target, **kw):
                stitched.append(Path(target))
                if len(stitched) == 1:
                    Path(target).write_bytes(b"mid")
                    return str(target)
                raise H3Error("simulated ffmpeg failure")

            with mock.patch.dict(sys.modules, {"modules": types.SimpleNamespace(shared=fake_shared)}), \
                    mock.patch.object(video_export, "export_video", side_effect=fake_export), \
                    mock.patch.object(video_export, "stitch_videos", side_effect=boom_on_second):
                with self.assertRaises(H3Error):
                    integration._export_and_stitch_continuation(
                        out_target, frames, audio, settings, str(clip_a), 124, "", lambda: False,
                        SimpleNamespace(comments=""),
                        end_video_path=str(clip_b), end_total_frames=124, bridge_completed=True,
                    )
            self.assertFalse(created_tmps[1][1].exists())
            self.assertFalse(stitched[0].exists())

    def test_write_video_bridge_checkpoint_and_sidecar_window_index_match(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip_a = root / "clip_a.mp4"
            clip_b = root / "clip_b.mp4"
            clip_a.write_bytes(b"a")
            clip_b.write_bytes(b"b")
            target = root / "bridge.mp4"
            vid_a = torch.zeros(1, 24, 37, 8, 8)
            vid_b = torch.ones(1, 24, 37, 8, 8)
            aud_a = torch.zeros(1, 32, 2, 207)
            aud_b = torch.ones(1, 32, 2, 207)
            src_a = extend.ContinuationState(
                path=root / "a.h3cont.safetensors", video_latent=vid_a, audio_latent=aud_a,
                frames=124, width=128, height=128, seed=1, previous_video=str(clip_a),
                window_index=1, total_frames=124,
            )
            src_b = extend.ContinuationState(
                path=root / "b.h3cont.safetensors", video_latent=vid_b, audio_latent=aud_b,
                frames=124, width=128, height=128, seed=9, previous_video=str(clip_b),
                window_index=2, total_frames=124,
            )
            settings = extend.ContinuationSettings(
                save_latent=True, continue_from=str(src_a.path), continue_to=str(src_b.path),
                windows=1, overlap_frames=22, crossfade_frames=6, stitch_previous=True,
                direction=extend.DIRECTION_BRIDGE,
            )
            request = GenerationRequest(width=128, height=128, frames=124, mode="fl2va", include_audio=True)
            gen = _Generation(shapes=_stream_shapes(124, 128, 128, audio=True), seed=5, audio_scale=4.0)
            gen.frames = torch.zeros((124, 3, 128, 128))
            gen.waveform = torch.zeros((2, round(124 / 24 * 32000)))
            gen.video_latent = torch.full((1, 24, 37, 8, 8), 0.5)
            gen.audio_latent = torch.full((1, 32, 2, 207), 0.5)
            fake_p = SimpleNamespace(prompt="bridge", negative_prompt="", steps=8, sampler_name="Euler", scheduler="Simple", cfg_scale=1.0, h3_state=H3RunState(continuation=ContinuationRunState(settings=settings, source=src_a, end_source=src_b)))
            processed = SimpleNamespace(infotexts=[""], info="", comments="", video_path="")
            fake_shared = types.SimpleNamespace(
                opts=types.SimpleNamespace(h3_ffmpeg_path=""),
                state=types.SimpleNamespace(interrupted=False),
            )

            def fake_export(f, a, out, **kw):
                Path(out).write_bytes(b"mp4")
                return str(out)

            def fake_stitch(first_in, second_in, out, **kw):
                Path(out).write_bytes(b"stitched")
                return str(out)

            with mock.patch.dict(sys.modules, {"modules": types.SimpleNamespace(shared=fake_shared)}), \
                    mock.patch.object(video_export, "video_target", return_value=target), \
                    mock.patch.object(video_export, "export_video", side_effect=fake_export), \
                    mock.patch.object(video_export, "stitch_videos", side_effect=fake_stitch):
                integration._write_video(fake_p, processed, request, gen)

            ckpt = extend.load_checkpoint(extend.continuation_path_for(target))
            sidecar = json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
            # Saved latent is Clip B (all ones) so future Forward continues from the true end!
            self.assertTrue(torch.equal(ckpt.video_latent, vid_b))
            self.assertEqual(ckpt.window_index, 4)  # 1 (src_a) + 1 (bridge) + 2 (src_b)
            self.assertEqual(sidecar["continuation"]["window_index"], ckpt.window_index)
            self.assertEqual(sidecar["continuation"]["direction"], extend.DIRECTION_BRIDGE)
            self.assertEqual(sidecar["continuation"]["end_video"], clip_b.name)
            resolved_prev, prev_note = extend.resolve_previous_video(ckpt)
            self.assertEqual(prev_note, "")
            self.assertEqual(resolved_prev, Path(processed.video_path).resolve())
            self.assertEqual(ckpt.total_frames, 328)
            self.assertEqual(sidecar["continuation"]["total_frames"], 328)

    def test_allowed_video_roots_cross_tab_and_manual_save_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manual_dir = root / "videos"
            txt2img_dir = root / "txt2img-videos"
            img2img_dir = root / "img2img-videos"
            outside_dir = root / "outside"
            for d in (manual_dir, txt2img_dir, img2img_dir / "2026-12-24", outside_dir):
                d.mkdir(parents=True, exist_ok=True)
            opts = types.SimpleNamespace(outdir_samples="", outdir_videos=str(manual_dir))
            roots = integration.allowed_video_roots(opts, txt2img_dir)

            # img2img (including date subfolder) -> txt2img
            i2i_mp4 = img2img_dir / "2026-12-24" / "clip.mp4"
            i2i_mp4.write_bytes(b"mp4")
            state_i2i = extend.ContinuationState(
                path=txt2img_dir / "clip.h3cont.safetensors",
                video_latent=torch.zeros(1, 24, 7, 8, 8),
                audio_latent=None, frames=22, width=128, height=128,
                previous_video=str(i2i_mp4),
            )
            resolved_i2i, note_i2i = extend.resolve_previous_video(state_i2i, allowed_roots=roots)
            self.assertEqual(resolved_i2i, i2i_mp4.resolve())
            self.assertEqual(note_i2i, "")

            # manual videos/ keeper -> txt2img
            kept_mp4 = manual_dir / "kept.mp4"
            kept_mp4.write_bytes(b"mp4")
            state_kept = extend.ContinuationState(
                path=txt2img_dir / "kept.h3cont.safetensors",
                video_latent=torch.zeros(1, 24, 7, 8, 8),
                audio_latent=None, frames=22, width=128, height=128,
                previous_video=str(kept_mp4),
            )
            resolved_kept, note_kept = extend.resolve_previous_video(state_kept, allowed_roots=roots)
            self.assertEqual(resolved_kept, kept_mp4.resolve())
            self.assertEqual(note_kept, "")

            # outside root -> blocked
            evil_mp4 = outside_dir / "evil.mp4"
            evil_mp4.write_bytes(b"mp4")
            state_evil = extend.ContinuationState(
                path=txt2img_dir / "evil.h3cont.safetensors",
                video_latent=torch.zeros(1, 24, 7, 8, 8),
                audio_latent=None, frames=22, width=128, height=128,
                previous_video=str(evil_mp4),
            )
            resolved_evil, note_evil = extend.resolve_previous_video(state_evil, allowed_roots=roots)
            self.assertIsNone(resolved_evil)
            self.assertIn("outside", note_evil)


class UnifiedAnchorBarTests(unittest.TestCase):
    def _save(self, path: Path, *, frames=22, width=128, height=128, audio=True):
        shapes = _stream_shapes(frames, width, height, audio=audio)
        vid = torch.zeros(*shapes.video)
        aud = torch.zeros(*shapes.audio) if audio else None
        extend.save_checkpoint(path, vid, aud, frames=frames, width=width, height=height, seed=7)
        return path

    def test_inspect_checkpoint_header_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with_audio = self._save(root / "a.h3cont.safetensors", frames=22, width=128, height=160, audio=True)
            silent = self._save(root / "s.h3cont.safetensors", frames=22, width=128, height=128, audio=False)

            sum_a = extend.inspect_checkpoint(with_audio)
            self.assertEqual((sum_a.frames, sum_a.width, sum_a.height, sum_a.has_audio, sum_a.seed),
                             (22, 128, 160, True, 7))
            sum_s = extend.inspect_checkpoint(silent)
            self.assertEqual((sum_s.frames, sum_s.width, sum_s.height, sum_s.has_audio), (22, 128, 128, False))

            with self.assertRaises(H3Error):
                extend.inspect_checkpoint(root / "missing.h3cont.safetensors")

            bad = root / "bad.h3cont.safetensors"
            bad.write_bytes(b"not-a-safetensors")
            with self.assertRaises(H3Error):
                extend.inspect_checkpoint(bad)

            from safetensors.torch import save_file
            wrong_fmt = root / "wrong.h3cont.safetensors"
            save_file({"video_latent": torch.zeros(1, 24, 7, 8, 8)}, str(wrong_fmt), metadata={"format": "other"})
            with self.assertRaises(H3Error):
                extend.inspect_checkpoint(wrong_fmt)

            missing_vid = root / "novid.h3cont.safetensors"
            save_file({"other": torch.zeros(1)}, str(missing_vid), metadata={"format": extend.FORMAT_TAG, "fps": "24"})
            with self.assertRaises(H3Error):
                extend.inspect_checkpoint(missing_vid)

    def test_resolve_anchor_settings_all_nine_combinations_and_stale_files(self):
        cases = [
            ("None", "None", "Forward", "", ""),
            ("None", "Frame", "Forward", "", ""),
            ("None", "Latent", "Backward", "end.h3cont.safetensors", ""),
            ("Frame", "None", "Forward", "", ""),
            ("Frame", "Frame", "Forward", "", ""),
            ("Frame", "Latent", "Backward", "end.h3cont.safetensors", ""),
            ("Latent", "None", "Forward", "start.h3cont.safetensors", ""),
            ("Latent", "Frame", "Forward", "start.h3cont.safetensors", ""),
            ("Latent", "Latent", "Bridge", "start.h3cont.safetensors", "end.h3cont.safetensors"),
        ]
        for s_mode, e_mode, exp_dir, exp_from, exp_to in cases:
            cfg = extend.resolve_anchor_settings(
                s_mode, e_mode, False, "start.h3cont.safetensors", "end.h3cont.safetensors",
                1, "22 frames (0.92 s)", 6, True,
            )
            self.assertEqual((cfg.direction, cfg.continue_from, cfg.continue_to), (exp_dir, exp_from, exp_to),
                             f"{s_mode} -> {e_mode}")

    def test_panel_frames_and_panel_continuation_with_anchors_and_legacy(self):
        base = [None] * 40
        base[28] = "last_img"
        base[29] = True
        base[31] = False  # save_latent
        base[32] = "start.h3cont.safetensors"
        base[33] = 1
        base[34] = "22 frames (0.92 s)"
        base[35] = 6
        base[36] = True  # stitch_previous
        base[37] = ""
        base[38] = "Forward"
        base[39] = "end.h3cont.safetensors"

        # Legacy 40-arg call stays backward compatible
        legacy_frames = integration.panel_frames(base)
        self.assertNotIn("first_frame", legacy_frames)
        self.assertEqual(legacy_frames["last_frame"], "last_img")
        legacy_cont = integration.panel_continuation(base)
        self.assertEqual(legacy_cont.direction, "Forward")
        self.assertEqual(legacy_cont.continue_to, "")

        # Partial PANEL_ANCHORS (43-arg legacy) with end_mode=None clears stale last_frame and scales
        partial_frames = integration.panel_frames(base + ["None", None, None])
        self.assertIsNone(partial_frames["first_frame"])
        self.assertIsNone(partial_frames["last_frame"])
        self.assertIsNone(partial_frames["first_frame_scale"])
        self.assertIsNone(partial_frames["last_frame_scale"])

        # With PANEL_ANCHORS: Start=Frame + End=Latent ignores stale last_img, end scale, and start latent
        anchored = base + ["Frame", "start_img", "Latent", "Just resize", "Just resize"]
        af = integration.panel_frames(anchored)
        self.assertEqual(af["first_frame"], "start_img")
        self.assertEqual(af["first_frame_scale"], "Just resize")
        self.assertIsNone(af["last_frame"])
        self.assertIsNone(af["last_frame_scale"])
        ac = integration.panel_continuation(anchored)
        self.assertEqual((ac.direction, ac.continue_from, ac.continue_to),
                         ("Backward", "end.h3cont.safetensors", ""))

        # Start=Frame + End=Frame forwards both scale modes
        both_frames = base + ["Frame", "start_img", "Frame", "Crop and resize", "Just resize"]
        bff = integration.panel_frames(both_frames)
        self.assertEqual(bff["first_frame_scale"], "Crop and resize")
        self.assertEqual(bff["last_frame_scale"], "Just resize")

        # Bridge ignores stale last_img, start_img, and scales
        bridge = base + ["Latent", "start_img", "Latent", "Just resize", "Just resize"]
        bf = integration.panel_frames(bridge)
        self.assertIsNone(bf["first_frame"])
        self.assertIsNone(bf["last_frame"])
        self.assertIsNone(bf["first_frame_scale"])
        self.assertIsNone(bf["last_frame_scale"])
        bc = integration.panel_continuation(bridge)
        self.assertEqual((bc.direction, bc.continue_from, bc.continue_to),
                         ("Bridge", "start.h3cont.safetensors", "end.h3cont.safetensors"))

    def test_evaluate_anchors_compatibility_checks_and_summaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = self._save(root / "a<b>.h3cont.safetensors", frames=22, width=128, height=128, audio=True)
            b_ok = self._save(root / "b.h3cont.safetensors", frames=22, width=128, height=128, audio=True)
            b_size = self._save(root / "b_size.h3cont.safetensors", frames=22, width=160, height=128, audio=True)
            b_silent = self._save(root / "b_silent.h3cont.safetensors", frames=22, width=128, height=128, audio=False)

            # Idle stays quiet
            d, status, _ = extend.evaluate_anchors(start_mode="None", end_mode="None")
            self.assertEqual((d, status), ("Forward", ""))

            # Missing hints
            _, st_miss, _ = extend.evaluate_anchors(start_mode="Latent", end_mode="None")
            self.assertIn("Drop a Start latent", st_miss)
            _, st_miss_f, _ = extend.evaluate_anchors(start_mode="Frame", end_mode="None", is_img2img=False)
            self.assertIn("Drop a Start frame", st_miss_f)

            # Valid Bridge summary + HTML escaping
            d, st_ok, plan = extend.evaluate_anchors(
                start_mode="Latent", end_mode="Latent", start_latent_path=a, end_latent_path=b_ok,
                frames=124, width=128, height=128, include_audio=True, stitch_previous=True,
                overlap=22, crossfade=6,
            )
            self.assertEqual(d, "Bridge")
            self.assertIn("✓", st_ok)
            self.assertIn("a&lt;b&gt;.h3cont.safetensors", st_ok)
            self.assertIn("auto-stitch", st_ok)
            self.assertIn("bridge +80 frames", plan)

            # Bridge size + audio mismatches + slider mismatch + Guide conflict + short frames
            _, st_bad, _ = extend.evaluate_anchors(
                start_mode="Latent", end_mode="Latent", start_latent_path=a, end_latent_path=b_size,
                frames=39, width=256, height=256, include_audio=False, has_guide=True,
                overlap=22, crossfade=6,
            )
            self.assertIn("Bridge size mismatch", st_bad)
            self.assertIn("Size mismatch: Start latent", st_bad)
            self.assertIn("Include generated audio is off", st_bad)
            self.assertIn("twice the overlap", st_bad)
            self.assertIn("Guide", st_bad)

            # Bridge audio mismatch between Start & End
            _, st_aud, _ = extend.evaluate_anchors(
                start_mode="Latent", end_mode="Latent", start_latent_path=a, end_latent_path=b_silent,
                frames=124, width=128, height=128, include_audio=True, overlap=22, crossfade=6,
            )
            self.assertIn("Bridge audio mismatch", st_aud)
            self.assertIn("End latent is silent", st_aud)

            # Ref2VA frame conflict & img2img FL2VA Start latent conflict
            _, st_ref, _ = extend.evaluate_anchors(
                start_mode="Frame", end_mode="Frame", mode="ref2va", is_img2img=False,
            )
            self.assertIn("Ref2VA", st_ref)
            _, st_i2i, _ = extend.evaluate_anchors(
                start_mode="Latent", end_mode="None", start_latent_path=a, mode="fl2va", is_img2img=True,
                frames=124, width=128, height=128, include_audio=True,
            )
            self.assertIn("img2img input image conflicts", st_i2i)

            # Corrupt checkpoint
            corrupt = root / "corrupt.h3cont.safetensors"
            corrupt.write_bytes(b"oops")
            _, st_corrupt, _ = extend.evaluate_anchors(
                start_mode="Latent", end_mode="None", start_latent_path=corrupt,
                frames=124, width=128, height=128, include_audio=True,
            )
            self.assertIn("Invalid Start latent", st_corrupt)

    def test_txt2img_first_frame_validate_request_and_keyframes_helper(self):
        from PIL import Image

        from forge_h3 import keyframes

        img = Image.new("RGB", (200, 100), (10, 20, 30))
        resized = keyframes.first_frame(SimpleNamespace(), 128, 128, img)
        self.assertEqual(resized.size, (128, 128))
        self.assertIsNone(keyframes.first_frame(SimpleNamespace(), 128, 128, None))

        # Forward latent + txt2img Start frame (request.first_frame=True) rejected in FL2VA
        fwd = extend.ContinuationSettings(save_latent=True, continue_from="a.h3cont.safetensors", direction="Forward")
        req_first = GenerationRequest(width=128, height=128, frames=124, mode="fl2va", first_frame=True)
        with self.assertRaises(H3Error):
            extend.validate_request(fwd, req_first, is_img2img=False, has_guide=False)

        # Backward latent + txt2img Start frame allowed!
        back = extend.ContinuationSettings(save_latent=True, continue_from="b.h3cont.safetensors", direction="Backward")
        extend.validate_request(back, req_first, is_img2img=False, has_guide=False)

    def test_resolve_previous_video_blocks_null_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "clip.h3cont.safetensors"
            state = extend.ContinuationState(
                path=ckpt,
                video_latent=torch.zeros(1, 24, 7, 8, 8),
                audio_latent=None,
                frames=22,
                width=128,
                height=128,
                previous_video="evil\x00.mp4",
            )
            resolved, note = extend.resolve_previous_video(state, allowed_roots=[tmp])
            self.assertIsNone(resolved)
            self.assertIn("invalid path", note)

    def test_inspect_and_load_checkpoint_parity_and_nan_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            shapes = _stream_shapes(22, 128, 128, audio=True)
            ok_path = Path(tmp) / "ok.h3cont.safetensors"
            nan_path = Path(tmp) / "nan.h3cont.safetensors"
            extend.save_checkpoint(
                ok_path, torch.zeros(*shapes.video), torch.zeros(*shapes.audio),
                frames=22, width=128, height=128, seed=7, previous_video="ok.mp4", window_index=2, total_frames=44,
            )
            summary = extend.inspect_checkpoint(ok_path)
            loaded = extend.load_checkpoint(ok_path)
            self.assertEqual(summary.path, loaded.path)
            self.assertEqual((summary.frames, summary.width, summary.height), (loaded.frames, loaded.width, loaded.height))
            self.assertEqual((summary.seed, summary.window_index, summary.total_frames), (7, 2, 44))
            self.assertEqual(summary.previous_video, loaded.previous_video)
            self.assertTrue(summary.has_audio)
            self.assertIsNotNone(loaded.audio_latent)

            # save_checkpoint rejects NaN, so write one directly via safetensors to verify load_checkpoint rejects it
            from safetensors.torch import save_file
            bad_vid = torch.zeros(*shapes.video)
            bad_vid[0, 0, 0, 0, 0] = float("nan")
            save_file(
                {"video_latent": bad_vid},
                str(nan_path),
                metadata={
                    "format": extend.FORMAT_TAG, "fps": str(extend.FPS), "frames": "22",
                    "width": "128", "height": "128", "has_audio": "0",
                },
            )
            # Header-only inspect succeeds without deserializing tensors; full load rejects NaN.
            self.assertFalse(extend.inspect_checkpoint(nan_path).has_audio)
            with self.assertRaises(H3Error):
                extend.load_checkpoint(nan_path)


class FullLatentTests(unittest.TestCase):
    def test_full_checkpoint_roundtrip_and_window_specs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"clip{extend.FULL_SUFFIX}"
            vid = torch.randn(1, 24, 22, 8, 8)
            aud = torch.randn(1, 32, 2, 122)
            specs = [
                extend.window_spec_entry(0, 12, overlap_frames=0, prompt="win one", seed=10),
                extend.window_spec_entry(5, 22, overlap_frames=22, prompt="win two", seed=11),
            ]
            extend.save_checkpoint(
                path, vid, aud,
                frames=extend.pixel_frames(22), width=128, height=128,
                seed=11, previous_video="clip.mp4", window_index=2,
                total_frames=extend.pixel_frames(22), is_full=True, window_specs=specs,
            )
            summary = extend.inspect_checkpoint(path)
            loaded = extend.load_checkpoint(path)
            self.assertTrue(summary.is_full)
            self.assertTrue(loaded.is_full)
            self.assertEqual(len(summary.window_specs), 2)
            self.assertEqual(summary.window_specs[0]["prompt"], "win one")
            self.assertEqual(loaded.window_specs[1]["prompt"], "win two")
            self.assertEqual(loaded.window_specs[1]["overlap_frames"], 22)
            # Backwards-compatible with continuation tail/head slicing
            tail = extend.slice_tail(loaded.video_latent, loaded.audio_latent, 22)
            head = extend.slice_head(loaded.video_latent, loaded.audio_latent, 22, 39)
            self.assertEqual(tail["latent"].shape[2], 7)
            self.assertEqual(head["latent"].shape[2], 7)

    def test_append_and_prepend_latent_windows_keep_phase_alignment(self):
        v1 = torch.full((1, 24, 17, 6, 8), 1.0)
        v2 = torch.full((1, 24, 17, 6, 8), 3.0)
        a1 = torch.full((1, 32, 2, 93), 0.25)
        a2 = torch.full((1, 32, 2, 93), 0.75)

        app_v, app_a = extend.append_latent_window(v1, a1, v2, a2, overlap_frames=22)
        self.assertEqual(app_v.shape, (1, 24, 27, 6, 8))  # 17 + 17 - 7 = 27 = 5*5 + 2
        self.assertEqual((app_v.shape[2] - 2) % 5, 0)
        self.assertTrue(torch.isfinite(app_v).all())
        self.assertAlmostEqual(float(app_v[0, 0, 0, 0, 0]), 1.0)
        self.assertAlmostEqual(float(app_v[0, 0, -1, 0, 0]), 3.0)
        self.assertEqual(app_a.shape, (1, 32, 2, round(90 / 24 * 40)))
        self.assertTrue(torch.isfinite(app_a).all())

        pre_v, pre_a = extend.prepend_latent_window(v2, a2, v1, a1, overlap_frames=22)
        self.assertEqual(pre_v.shape, (1, 24, 27, 6, 8))
        self.assertAlmostEqual(float(pre_v[0, 0, 0, 0, 0]), 1.0)
        self.assertAlmostEqual(float(pre_v[0, 0, -1, 0, 0]), 3.0)
        self.assertEqual(pre_a.shape, (1, 32, 2, round(90 / 24 * 40)))

    def test_save_full_latent_default_true_and_override(self):
        default_s = extend.parse_settings([True, "", 2, 22, 6, True, "", "Forward", ""])
        self.assertTrue(default_s.save_full_latent)
        off_s = extend.parse_settings([True, "", 2, 22, 6, True, "", "Forward", "", False])
        self.assertFalse(off_s.save_full_latent)
        anchor_off = extend.resolve_anchor_settings(
            "None", "None", True, "", "", 2, 22, 6, True, "", save_full_latent=False
        )
        self.assertFalse(anchor_off.save_full_latent)

    def test_single_window_h3cont_preserves_prompt_for_from_latent(self):
        from forge_h3 import video_hires

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"single{extend.SUFFIX}"
            vid = torch.zeros(1, 24, 12, 8, 8)
            extend.save_checkpoint(
                path, vid, None,
                frames=39, width=128, height=128, seed=42,
                window_specs=[extend.window_spec_entry(0, 12, overlap_frames=0, prompt="single shot prompt", seed=42)],
            )
            loaded = extend.load_checkpoint(path)
            self.assertFalse(loaded.is_full)
            specs = extend.source_window_specs(loaded)
            self.assertEqual(len(specs), 1)
            self.assertEqual(specs[0]["prompt"], "single shot prompt")
            plan = video_hires.plan_latent_upscale_windows(loaded, 256, 256)
            self.assertEqual(video_hires.resolve_from_latent_prompts("", plan), ["single shot prompt"])

    def test_sibling_video_for_and_extract_latent_preview_frame(self):
        from unittest import mock

        from PIL import Image

        extend._LATENT_PREVIEW_CACHE.clear()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "outputs"
            upload_dir = root / "gradio_upload"
            out_dir.mkdir()
            upload_dir.mkdir()

            mp4 = out_dir / "clip.mp4"
            mp4.write_bytes(b"fake")
            ckpt_cont = upload_dir / f"clip{extend.SUFFIX}"
            extend.save_checkpoint(
                ckpt_cont, torch.zeros(1, 24, 12, 36, 64), None,
                frames=39, width=1024, height=576, seed=1,
                previous_video=str(mp4), total_frames=100, is_full=False,
            )

            seen_calls = []

            def fake_read(path, *, which="first", frame_index=None, ffmpeg=""):
                seen_calls.append((Path(path).resolve(), which, frame_index))
                return Image.new("RGB", (1920, 1080), (12, 34, 56))

            with mock.patch("forge_h3.media.read_frame", side_effect=fake_read):
                # Start anchor uses last frame, resized back to latent (1024, 576)
                im_start = extend.extract_latent_preview_frame(
                    {"path": str(ckpt_cont)}, which="last", allowed_roots=[out_dir]
                )
                # Cached second call does not invoke read_frame again
                im_start_cached = extend.extract_latent_preview_frame(
                    {"path": str(ckpt_cont)}, which="last", allowed_roots=[out_dir]
                )
                # End anchor on non-full stitched .h3cont seeks to total_frames - frames
                im_end = extend.extract_latent_preview_frame(
                    {"path": str(ckpt_cont)}, which="first", allowed_roots=[out_dir]
                )

            self.assertEqual(im_start.size, (1024, 576))
            self.assertIs(im_start, im_start_cached)
            self.assertEqual(im_end.size, (1024, 576))
            self.assertEqual(
                seen_calls,
                [
                    (mp4.resolve(), "last", None),
                    (mp4.resolve(), "first", 61),
                ],
            )

            # Sibling .mp4 fallback when previous_video metadata is empty
            sib_mp4 = out_dir / "sib.mp4"
            sib_mp4.write_bytes(b"fake")
            sib_ckpt = out_dir / f"sib{extend.FULL_SUFFIX}"
            extend.save_checkpoint(
                sib_ckpt, torch.zeros(1, 24, 12, 24, 40), None,
                frames=39, width=640, height=384, seed=2,
                previous_video="", is_full=True,
            )
            self.assertEqual(extend.sibling_video_for(sib_ckpt), sib_mp4.resolve())
            with mock.patch("forge_h3.media.read_frame", side_effect=fake_read):
                im_sib = extend.extract_latent_preview_frame(sib_ckpt, which="first")
            self.assertEqual(im_sib.size, (640, 384))
            self.assertEqual(seen_calls[-1], (sib_mp4.resolve(), "first", None))

            # Empty / missing / invalid files return None cleanly
            self.assertIsNone(extend.extract_latent_preview_frame("", which="last"))
            self.assertIsNone(extend.extract_latent_preview_frame(root / "missing.h3cont.safetensors", which="last"))
            bad = root / "bad.h3cont.safetensors"
            bad.write_text("not safetensors")
            self.assertIsNone(extend.extract_latent_preview_frame(bad, which="last"))
            self.assertIsNone(extend.extract_latent_preview_frame(sib_ckpt, which="invalid"))

    def test_full_latent_path_for_strips_all_latent_suffixes(self):
        base = Path("/tmp/clips/scene")
        expected = Path("/tmp/clips/scene.h3full.safetensors").resolve()
        self.assertEqual(extend.full_latent_path_for(base.with_suffix(".mp4")), expected)
        self.assertEqual(extend.full_latent_path_for(Path(f"{base}{extend.SUFFIX}")), expected)
        self.assertEqual(extend.full_latent_path_for(Path(f"{base}{extend.FULL_SUFFIX}")), expected)

    def test_attach_lora_tags_if_missing(self):
        self.assertEqual(
            extend.attach_lora_tags_if_missing("next scene", "<lora:acc:1.0> first scene"),
            "<lora:acc:1.0> next scene",
        )
        self.assertEqual(
            extend.attach_lora_tags_if_missing("<lora:custom:0.5> next scene", "<lora:acc:1.0> first scene"),
            "<lora:custom:0.5> next scene",
        )
        self.assertEqual(extend.attach_lora_tags_if_missing("next scene", "plain prompt"), "next scene")

    def test_backward_checkpoint_roundtrips_direction_and_preview_seek(self):
        from unittest import mock

        from PIL import Image

        extend._LATENT_PREVIEW_CACHE.clear()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mp4 = root / "back.mp4"
            mp4.write_bytes(b"fake")
            ckpt = root / f"back{extend.SUFFIX}"
            extend.save_checkpoint(
                ckpt, torch.zeros(1, 24, 12, 36, 64), None,
                frames=39, width=1024, height=576, seed=7,
                previous_video=str(mp4), total_frames=100, is_full=False,
                direction=extend.DIRECTION_BACKWARD,
            )
            summary = extend.inspect_checkpoint(ckpt)
            loaded = extend.load_checkpoint(ckpt)
            self.assertEqual(summary.direction, extend.DIRECTION_BACKWARD)
            self.assertEqual(loaded.direction, extend.DIRECTION_BACKWARD)

            seen_calls = []

            def fake_read(path, *, which="first", frame_index=None, ffmpeg=""):
                seen_calls.append((Path(path).resolve(), which, frame_index))
                return Image.new("RGB", (1024, 576), (0, 0, 0))

            with mock.patch("forge_h3.media.read_frame", side_effect=fake_read):
                extend.extract_latent_preview_frame(ckpt, which="first")
                extend.extract_latent_preview_frame(ckpt, which="last")

            self.assertEqual(
                seen_calls,
                [
                    (mp4.resolve(), "first", 0),
                    (mp4.resolve(), "first", 38),
                ],
            )

    def test_stitch_latent_and_specs_append_and_prepend(self):
        v1 = torch.zeros(1, 24, 12, 8, 8)
        v2 = torch.ones(1, 24, 12, 8, 8)
        s1 = [extend.window_spec_entry(0, 12, overlap_frames=0, prompt="first", seed=1)]
        s2 = [extend.window_spec_entry(0, 12, overlap_frames=0, prompt="second", seed=2)]

        # 22f overlap = 7 latents -> 12 + 12 - 7 = 17 latents
        app_v, app_a, app_specs = extend.stitch_latent_and_specs(
            v1, None, s1, v2, None, s2, overlap_frames=22, prepend=False
        )
        self.assertIsNone(app_a)
        self.assertEqual(tuple(app_v.shape), (1, 24, 17, 8, 8))
        self.assertEqual([(s["start_lat"], s["end_lat"], s["overlap_frames"]) for s in app_specs], [(0, 12, 0), (5, 17, 22)])

        pre_v, pre_a, pre_specs = extend.stitch_latent_and_specs(
            v2, None, s2, v1, None, s1, overlap_frames=22, prepend=True
        )
        self.assertIsNone(pre_a)
        self.assertEqual(tuple(pre_v.shape), (1, 24, 17, 8, 8))
        self.assertEqual([(s["start_lat"], s["end_lat"], s["overlap_frames"]) for s in pre_specs], [(0, 12, 0), (5, 17, 22)])

    def test_frames_to_uint8_sliced_parity_and_non_mutating(self):
        from forge_h3 import continuation_runner

        gen = torch.Generator().manual_seed(123)
        raw = torch.randn((37, 3, 24, 32), generator=gen, dtype=torch.float32) * 0.75 + 0.5
        snapshot = raw.clone()
        expected = raw.clamp(0, 1).mul(255).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous().numpy()

        for chunk in (16, 7, 1, 64):
            got = continuation_runner.frames_to_uint8(raw, chunk_size=chunk)
            self.assertEqual(got.dtype, np.uint8)
            self.assertEqual(got.shape, expected.shape)
            self.assertTrue(np.array_equal(got, expected))
        # Input tensor must not be mutated in-place
        self.assertTrue(torch.equal(raw, snapshot))

        # Empty frame tensor
        empty = torch.zeros((0, 3, 16, 16), dtype=torch.float32)
        got_empty = continuation_runner.frames_to_uint8(empty)
        self.assertEqual(got_empty.shape, (0, 16, 16, 3))
        self.assertEqual(got_empty.dtype, np.uint8)

    def test_run_continuation_windows_batch_prompt_cache_and_cleanup(self):
        from forge_h3 import detail

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "batch_cache.h3cont.safetensors"
            shapes = _stream_shapes(22, 128, 128, audio=True)
            timeline = []
            gens = []

            class FakeSdCond(list):
                def __init__(self, items, is_negative_prompt=False):
                    super().__init__(items)
                    self.is_negative_prompt = is_negative_prompt

            class FakeEngine:
                def __init__(self):
                    self.first_frame = None
                    self.last_frame = None
                    self.guide = None
                    self.guide_latents = None
                    self.capture_latents = False
                    self.generation = _Generation(shapes=shapes, seed=10, audio_scale=4.0)

                def set_guide(self, g):
                    self.guide = g

                def set_guide_latents(self, gl):
                    self.guide_latents = gl

                def set_capture_latents(self, enabled):
                    self.capture_latents = enabled

                def get_learned_conditioning(self, prompts):
                    is_neg = getattr(prompts, "is_negative_prompt", False)
                    text = list(prompts)[0]
                    timeline.append(("encode", is_neg, text, self.first_frame is not None, self.last_frame is not None))
                    return (is_neg, text, self.last_frame is not None)

                def prepare(self, frames, width, height, seed):
                    g = _Generation(shapes=shapes, seed=seed, audio_scale=4.0)
                    g.pinned_audio = torch.zeros(1)
                    self.generation = g
                    gens.append(g)
                    return (1, 1, shapes.video_size + shapes.audio[1] * shapes.audio[2] * shapes.audio[3])

                def decode_first_stage(self, samples):
                    self.generation.frames = torch.full((22, 3, 128, 128), 0.5)
                    self.generation.waveform = torch.zeros((2, round(22 / 24 * 32000)))
                    self.generation.video_latent = torch.randn(*shapes.video)
                    self.generation.audio_latent = torch.randn(*shapes.audio)

            fake_parser = SimpleNamespace(
                SdConditioning=FakeSdCond,
                get_learned_conditioning=lambda eng, prompts, steps: eng.get_learned_conditioning(prompts),
                get_multicond_learned_conditioning=lambda eng, prompts, steps: eng.get_learned_conditioning(prompts),
            )
            engine = FakeEngine()
            deferred_last = torch.ones(1, 128, 128, 3)
            # 5 windows: Beat A (win 1 already encoded), Beat B, Beat C, Beat B (repeat), <lora> Beat C (final with last_frame)
            settings = extend.ContinuationSettings(
                save_latent=True,
                windows=5,
                overlap_frames=5,
                crossfade_frames=2,
                window_prompts="Beat B\n---\nBeat C\n---\nBeat B\n---\n<lora:demo:0.8> Beat C",
            )
            request = GenerationRequest(width=128, height=128, frames=22, mode="fl2va", last_frame=True)

            def fake_sample(p_arg, x, c, uc):
                timeline.append(("sample", p_arg.seeds[0], c, uc))
                return torch.zeros_like(x)

            fake_p = SimpleNamespace(prompt="Beat A", negative_prompt="bad", seeds=[10], steps=4, cfg_scale=2.0, rng=None, h3_state=H3RunState(captured_sample_call={
                    "fn": fake_sample,
                    "args": (None, torch.zeros(1, 1, 1, 10), "c1", "uc1"),
                    "kwargs": {},
                }, continuation=ContinuationRunState(deferred_last=deferred_last)))
            clear_calls = []
            with (
                _patch_loop_env(extra_modules={"prompt_parser": fake_parser}),
                mock.patch.object(detail, "clear_lora_cache", side_effect=lambda: clear_calls.append(1)),
            ):
                _frames, _audio, _v, _a, completed, last_seed, was_interrupted = integration._run_continuation_windows(
                    fake_p, request, settings, engine,
                    np.zeros((22, 128, 128, 3), dtype=np.uint8),
                    np.zeros((2, round(22 / 24 * 32000)), dtype=np.float32),
                    torch.randn(*shapes.video), torch.randn(*shapes.audio), ckpt,
                )

            self.assertEqual(completed, 5)
            self.assertEqual(last_seed, 14)
            self.assertFalse(was_interrupted)
            self.assertEqual(len(clear_calls), 1)

            # All encodes must occur in one contiguous batch BEFORE any Window 2..5 sampling!
            kinds = [entry[0] for entry in timeline]
            first_sample_idx = kinds.index("sample")
            self.assertTrue(all(k == "encode" for k in kinds[:first_sample_idx]))
            self.assertTrue(all(k == "sample" for k in kinds[first_sample_idx:]))

            encode_events = [entry for entry in timeline if entry[0] == "encode"]
            # Unique missing positive prompts: (Beat B, F, F), (Beat C, F, F), (Beat C, F, T)
            # Unique missing negative prompts: (bad, F, T) (since (bad, F, F) was cached from Window 1!)
            self.assertEqual(
                encode_events,
                [
                    ("encode", False, "Beat B", False, False),
                    ("encode", False, "Beat C", False, False),
                    ("encode", False, "Beat C", False, True),
                    ("encode", True, "bad", False, True),
                ],
            )

            # Every window generation had its intermediates released
            self.assertEqual(len(gens), 4)
            for g in gens:
                self.assertIsNone(g.frames)
                self.assertIsNone(g.waveform)
                self.assertIsNone(g.pinned_audio)

    def test_blend_video_append_prepend_parity_and_latent_prefix_cache(self):
        rng = np.random.default_rng(77)
        a = rng.integers(0, 256, size=(28, 16, 20, 3), dtype=np.uint8)
        b = rng.integers(0, 256, size=(28, 16, 20, 3), dtype=np.uint8)

        # Reference blend_video_append (crossfade=6)
        blend = 6
        ov = 12
        alpha = (np.arange(1, blend + 1, dtype=np.float32) / float(blend + 1))[:, None, None, None]
        ref_mix = np.clip(
            np.rint(a[-blend:].astype(np.float32) * (1.0 - alpha) + b[ov - blend:ov].astype(np.float32) * alpha),
            0,
            255,
        ).astype(np.uint8)
        ref_append = np.concatenate([a[:-blend], ref_mix, b[ov:]], axis=0)
        got_append = extend.blend_video_append(a, b, overlap_frames=ov, crossfade_frames=blend)
        self.assertTrue(np.array_equal(got_append, ref_append))

        # Reference blend_video_prepend (crossfade=6)
        ov_start = len(a) - ov
        ref_pre_mix = np.clip(
            np.rint(a[ov_start:ov_start + blend].astype(np.float32) * (1.0 - alpha) + b[:blend].astype(np.float32) * alpha),
            0,
            255,
        ).astype(np.uint8)
        ref_prepend = np.concatenate([a[:ov_start], ref_pre_mix, b[blend:]], axis=0)
        got_prepend = extend.blend_video_prepend(a, b, overlap_frames=ov, crossfade_frames=blend)
        self.assertTrue(np.array_equal(got_prepend, ref_prepend))

        # Verify chained stitching preserves shape and catches NaN in both new and mutated accumulated tensors
        w1 = torch.randn(1, 24, 12, 4, 4)
        w2 = torch.randn(1, 24, 12, 4, 4)
        w3 = torch.randn(1, 24, 12, 4, 4)
        w4 = torch.randn(1, 24, 12, 4, 4)
        spec1 = [extend.window_spec_entry(0, 12, overlap_frames=0, prompt="p1", seed=1)]
        acc, _, specs = extend.stitch_latent_and_specs(
            w1, None, spec1, w2, None, [extend.window_spec_entry(0, 12, overlap_frames=22)], overlap_frames=22
        )
        acc, _, specs = extend.stitch_latent_and_specs(
            acc, None, specs, w3, None, [extend.window_spec_entry(0, 12, overlap_frames=22)], overlap_frames=22
        )
        acc, _, specs = extend.stitch_latent_and_specs(
            acc, None, specs, w4, None, [extend.window_spec_entry(0, 12, overlap_frames=22)], overlap_frames=22
        )
        self.assertEqual(int(acc.shape[2]), 27)

        # Newly appended NaN window is still caught
        bad_w = torch.randn(1, 24, 12, 4, 4)
        bad_w[0, 0, 0, 0, 0] = float("nan")
        with self.assertRaises(H3Error):
            extend.blend_video_latent_append(acc, bad_w, overlap_frames=22)

        # In-place mutation of accumulated tensor is caught
        acc[0, 0, 0, 0, 0] = float("inf")
        with self.assertRaises(H3Error):
            extend.blend_video_latent_append(acc, torch.randn(1, 24, 12, 4, 4), overlap_frames=22)

    def test_validate_and_stitch_under_inference_mode(self):
        with torch.inference_mode():
            v1 = torch.randn(1, 24, 12, 4, 4)
            v2 = torch.randn(1, 24, 12, 4, 4)
            a1 = torch.randn(1, 32, 2, 60)
            a2 = torch.randn(1, 32, 2, 60)
            self.assertTrue(v1.is_inference())
            extend.validate_video_latent(v1)
            extend.validate_audio_latent(a1)
            out_v, out_a = extend.append_latent_window(v1, a1, v2, a2, overlap_frames=22)
            self.assertEqual(tuple(out_v.shape), (1, 24, 17, 4, 4))
            self.assertIsNotNone(out_a)
            bad = torch.randn(1, 24, 12, 4, 4)
            bad[0, 0, 0, 0, 0] = float("nan")
            with self.assertRaises(H3Error):
                extend.validate_video_latent(bad)


if __name__ == "__main__":
    unittest.main()
