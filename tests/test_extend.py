"""CPU unit tests for clean-latent overlapping continuation (forge_h3/extend.py and integration hooks)."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from forge_h3 import extend, integration, media
from forge_h3.contracts import GenerationCancelled, GenerationRequest, H3Error
from forge_h3.native.layout import PackedLayout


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

    def test_validate_request_rules(self):
        req_fl2va = GenerationRequest(width=128, height=128, frames=124, mode="fl2va")
        req_ref = GenerationRequest(width=128, height=128, frames=124, mode="ref2va", references=1)
        req_still = GenerationRequest(width=128, height=128, output="Still image", mode="fl2va")

        resumed = extend.parse_settings([True, "/tmp/prev.h3cont.safetensors", 1, "22 frames (0.92 s)", 6, True, ""])
        self.assertTrue(resumed.active)
        extend.validate_request(resumed, req_fl2va, is_img2img=False, has_guide=False)
        extend.validate_request(resumed, req_ref, is_img2img=True, has_guide=False)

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

            fake_p = SimpleNamespace(
                prompt="Beat one", negative_prompt="", seeds=[100], steps=4, cfg_scale=1.0, rng=None,
                h3_continuation_deferred_last=deferred_last,
                h3_continuation_sample_call={"fn": fake_sample, "args": (None, torch.zeros(1, 1, 1, 10), "c1", "uc1"), "kwargs": {}},
            )
            fake_rng = SimpleNamespace(ImageRNG=lambda shape, seeds, **kw: SimpleNamespace(next=lambda: torch.zeros(1, *shape)))
            fake_shared = SimpleNamespace(state=SimpleNamespace(interrupted=False, skipped=False))

            fake_patches = SimpleNamespace(begin_sampling=lambda: None, end_sampling=lambda: None)
            fake_modules = SimpleNamespace(rng=fake_rng, shared=fake_shared)
            with mock.patch.dict("sys.modules", {
                "modules": fake_modules,
                "modules.rng": fake_rng,
                "modules.shared": fake_shared,
                "forge_h3.native.patches": fake_patches,
            }), mock.patch("forge_h3.integration._set_sparse_attention"):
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
            fake_p = SimpleNamespace(
                prompt="Same prompt", negative_prompt="neg", seeds=[10], steps=4, cfg_scale=2.0, rng=None,
                h3_continuation_deferred_last=None,
                h3_continuation_sample_call={"fn": lambda p_arg, x, c, uc: torch.zeros_like(x),
                                             "args": (None, torch.zeros(1, 1, 1, 10), "c1", "uc1"), "kwargs": {}},
            )
            class FakeSdCond(list):
                def __init__(self, items, is_negative_prompt=False):
                    super().__init__(items)
                    self.is_negative_prompt = is_negative_prompt

            fake_parser = SimpleNamespace(
                SdConditioning=FakeSdCond,
                get_learned_conditioning=lambda eng, prompts, steps: eng.get_learned_conditioning(prompts),
                get_multicond_learned_conditioning=lambda eng, prompts, steps: eng.get_learned_conditioning(prompts),
            )
            fake_rng = SimpleNamespace(ImageRNG=lambda shape, seeds, **kw: SimpleNamespace(next=lambda: torch.zeros(1, *shape)))
            fake_shared = SimpleNamespace(state=SimpleNamespace(interrupted=False, skipped=False))
            fake_patches = SimpleNamespace(begin_sampling=lambda: None, end_sampling=lambda: None)
            fake_modules = SimpleNamespace(rng=fake_rng, shared=fake_shared, prompt_parser=fake_parser)
            with mock.patch.dict("sys.modules", {
                "modules": fake_modules, "modules.rng": fake_rng, "modules.shared": fake_shared,
                "modules.prompt_parser": fake_parser,
                "forge_h3.native.patches": fake_patches,
            }), mock.patch("forge_h3.integration._set_sparse_attention", side_effect=lambda p_: sparse_calls.append(True)):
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
            fake_p = SimpleNamespace(
                prompt="One", negative_prompt="", seeds=[7], steps=4, cfg_scale=1.0, rng=None,
                h3_continuation_deferred_last=None,
                h3_continuation_sample_call={"fn": interrupt_mid_sample,
                                             "args": (None, torch.zeros(1, 1, 1, 10), "c1", "uc1"), "kwargs": {}},
            )
            fake_rng = SimpleNamespace(ImageRNG=lambda shape, seeds, **kw: SimpleNamespace(next=lambda: torch.zeros(1, *shape)))
            fake_patches = SimpleNamespace(begin_sampling=lambda: None, end_sampling=lambda: None)
            fake_modules = SimpleNamespace(rng=fake_rng, shared=fake_shared)
            with mock.patch.dict("sys.modules", {
                "modules": fake_modules, "modules.rng": fake_rng, "modules.shared": fake_shared,
                "forge_h3.native.patches": fake_patches,
            }), mock.patch("forge_h3.integration._set_sparse_attention"):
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


if __name__ == "__main__":
    unittest.main()
