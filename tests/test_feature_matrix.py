"""Pairwise and triple feature-interaction tests for MiniMax H3 on CPU.

Covers cross-module interactions that single-module unit tests can miss:
- Pure-PyTorch comfy_kitchen shim mathematical fidelity (RMSNorm + split-half RoPE, ConvRot INT8)
- Bridge x De-Smear 48 fps x overlap trimming & hold-map frame alignment
- From-latent multi-window x LoRA override x prompt-per-window x dynamic VRAM chunking
- Trim/Salvage .h3full -> Start anchor continuation -> re-stitching
- Mid-step interrupt during step 0 & step 1+ + decode_first_stage video fast-exit vs still preservation
- OOM diagnostics phase nesting & privacy sanitization during simulated OOM
- Upscale + De-Smear 48 fps export regression (integration._write_video passes fps=export_fps)
"""

from __future__ import annotations

import io
import json
import math
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import forge_stubs
import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None

try:
    from safetensors.torch import save_file
except ImportError:
    save_file = None

from forge_h3 import video_export
from forge_h3.run_state import DesmearRunState, H3RunState, MediaRunState


class _FakeInterruptedException(BaseException):
    pass


class _FakeSyncEvent:
    def __init__(self, idx: int, sync_log: list[int], on_sync=None):
        self.idx = idx
        self._sync_log = sync_log
        self._on_sync = on_sync

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        self._sync_log.append(self.idx)
        if self._on_sync is not None:
            self._on_sync(self.idx)


@unittest.skipIf(torch is None, "needs torch")
class ComfyKitchenShimMathTests(unittest.TestCase):
    """Verify the pure-PyTorch comfy_kitchen shim implements exact math, not pass-through no-ops."""

    def test_rms_rope_split_half_matches_explicit_rmsnorm_and_rotation(self):
        from forge_h3.native.dit import rope_rotation_table

        torch.manual_seed(7)
        b, s, h, d = 1, 11, 4, 64
        rot_dim = 48
        q = torch.randn(b, s, h, d, dtype=torch.float32)
        k = torch.randn(b, s, h, d, dtype=torch.float32)
        qw = torch.randn(d, dtype=torch.float32) * 0.5 + 1.0
        kw = torch.randn(d, dtype=torch.float32) * 0.5 + 1.0
        half_angles = torch.randn(s, rot_dim // 2, dtype=torch.float32)
        angles = torch.cat([half_angles, half_angles], dim=-1)
        freqs = rope_rotation_table(angles, torch.float32)

        def ref(x, w):
            normed = F.rms_norm(x.float(), (d,), weight=w.float(), eps=1e-5)
            cos = torch.cos(half_angles)[None, :, None, :]
            sin = torch.sin(half_angles)[None, :, None, :]
            first = normed[..., : rot_dim // 2]
            second = normed[..., rot_dim // 2 : rot_dim]
            r0 = first * cos - second * sin
            r1 = first * sin + second * cos
            return torch.cat([r0, r1, normed[..., rot_dim:]], dim=-1)

        expected_q = ref(q, qw)
        expected_k = ref(k, kw)

        q_in, k_in = q.clone(), k.clone()
        forge_stubs.rms_rope_split_half_(q_in, k_in, freqs, qw, kw, epsilon=1e-5, rot_dim=rot_dim)
        torch.testing.assert_close(q_in, expected_q, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(k_in, expected_k, atol=1e-6, rtol=1e-6)

        # Ensure rotation actually modified the rotated slice (not a no-op).
        plain_q = F.rms_norm(q, (d,), weight=qw, eps=1e-5)
        self.assertGreater(float((q_in[..., :rot_dim] - plain_q[..., :rot_dim]).abs().max()), 0.1)
        torch.testing.assert_close(q_in[..., rot_dim:], plain_q[..., rot_dim:], atol=1e-6, rtol=1e-6)

        # Shared-weight 4-arg form (used by video_vae.py and sol_vae.py).
        q2, k2 = q.clone(), k.clone()
        forge_stubs.rms_rope_split_half_(q2, k2, freqs, qw, epsilon=1e-5, rot_dim=rot_dim)
        torch.testing.assert_close(k2, ref(k, qw), atol=1e-6, rtol=1e-6)

    def test_convrot_int8_roundtrip_and_non_override_contract(self):
        torch.manual_seed(3)
        weight = torch.randn(64, 256, dtype=torch.float32)
        q, scale = forge_stubs.quantize_int8_convrot_weight(weight, group_size=64)
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(tuple(scale.shape), (64, 1))
        recon = forge_stubs.dequantize_int8_convrot_weight(q, scale, group_size=64)
        rel_err = float((recon - weight).norm() / weight.norm())
        self.assertLess(rel_err, 0.02)

        # install_comfy_kitchen_shim must NEVER override a pre-existing comfy_kitchen module.
        sentinel = types.ModuleType("comfy_kitchen")
        sentinel.real_marker = True
        with patch.dict(sys.modules, {"comfy_kitchen": sentinel}):
            self.assertFalse(forge_stubs.install_comfy_kitchen_shim())
            self.assertIs(sys.modules["comfy_kitchen"], sentinel)


@unittest.skipIf(torch is None, "needs torch")
class BridgeDesmear48FpsInteractionTests(unittest.TestCase):
    """Bridge x De-Smear 48 fps x overlap trimming & hold-map frame alignment."""

    def test_bridge_48fps_hold_map_alignment_overlap_trim_and_stitch(self):
        from forge_h3 import continuation_runner, extend, temporal_desmear
        from forge_h3.contracts import FPS, SAMPLE_RATE

        # 73-frame base clip (4 blocks of 17 + 5 tail) with mixed 1x/2x/4x dilation.
        base_frames = 73
        holds = temporal_desmear.build_block_holds(base_frames, [1, 2, 4, 2, 1])
        dilated_len = sum(holds)
        self.assertEqual((dilated_len - 5) % temporal_desmear.LEGAL_STEP, 0)

        # 48 fps (multiplier=2) maps dilated video -> exact 2 * 73 = 146 frames, bounded within decoded clip.
        indices = temporal_desmear.hold_map_frame_indices(holds, multiplier=2)
        self.assertEqual(len(indices), base_frames * 2)
        self.assertEqual(indices, sorted(indices))
        self.assertLess(indices[-1], dilated_len)

        # Inside a 4x-dilated block (base frame 34), sub-frame pair steps by 4 // 2 = 2 frames.
        idx_34_a, idx_34_b = indices[34 * 2], indices[34 * 2 + 1]
        self.assertEqual(idx_34_b - idx_34_a, 2)

        # Construct synthetic 48 fps frames stamped with frame index + matching 24 fps-clock audio.
        dilated_video = np.arange(dilated_len, dtype=np.uint8)[:, None, None, None]
        dilated_video = np.broadcast_to(dilated_video, (dilated_len, 8, 8, 3)).copy()
        frames_48 = dilated_video[indices]
        self.assertEqual(frames_48.shape[0], 146)

        audio_samples = round(base_frames / FPS * SAMPLE_RATE)
        audio = np.linspace(-0.5, 0.5, audio_samples, dtype=np.float32)[None, :].repeat(2, axis=0)

        overlap = 22
        crossfade = 4
        cont = extend.ContinuationSettings(
            continue_from="start.h3cont.safetensors",
            continue_to="end.h3cont.safetensors",
            direction=extend.DIRECTION_BRIDGE,
            overlap_frames=overlap,
            crossfade_frames=crossfade,
            stitch_previous=True,
        )
        self.assertTrue(cont.is_bridge)

        exported_calls: list[dict] = []
        stitched_calls: list[dict] = []

        def fake_export(fr, aud, out_path, **kwargs):
            exported_calls.append({"frames": len(fr), "audio": None if aud is None else aud.shape[1],
                                   "path": str(out_path), **kwargs})
            Path(out_path).write_bytes(b"mp4")
            return str(out_path)

        def fake_stitch(a, b, out_path, **kwargs):
            stitched_calls.append({"a": str(a), "b": str(b), "path": str(out_path), **kwargs})
            Path(out_path).write_bytes(b"mp4")
            return str(out_path)

        processed = types.SimpleNamespace(comments="")
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "bridge.mp4"
            prev_mp4 = Path(tmp) / "start.mp4"
            end_mp4 = Path(tmp) / "end.mp4"
            prev_mp4.write_bytes(b"start")
            end_mp4.write_bytes(b"end")

            (_out, final_path, exp_frames, exp_audio, total_frames, stitched_prev) = (
                continuation_runner.export_and_stitch_continuation(
                    out_path,
                    frames_48,
                    audio,
                    cont,
                    str(prev_mp4),
                    prev_total_frames=56,
                    info_text="bridge info",
                    cancelled=lambda: False,
                    processed=processed,
                    end_video_path=str(end_mp4),
                    end_total_frames=39,
                    bridge_completed=True,
                    ffmpeg="ffmpeg",
                    export_video_fn=fake_export,
                    stitch_videos_fn=fake_stitch,
                    fps=48,
                )
            )

        # Bridge trims 22*2 = 44 frames off both ends -> 146 - 88 = 58 frames at 48 fps (29 base frames).
        self.assertEqual(len(exp_frames), (base_frames - 2 * overlap) * 2)
        expected_audio_len = audio_samples - 2 * extend.overlap_audio_samples(overlap)
        self.assertEqual(exp_audio.shape[1], expected_audio_len)
        # Video duration (58/48 s) and audio duration match within 1 video frame.
        self.assertAlmostEqual(len(exp_frames) / 48.0, exp_audio.shape[1] / float(SAMPLE_RATE), delta=1.0 / 24.0)

        # Total reported base frames: 56 (start) + 29 (bridge) + 39 (end) = 124.
        self.assertEqual(total_frames, 56 + 29 + 39)
        self.assertEqual(stitched_prev, str(prev_mp4))
        self.assertTrue(final_path.endswith("bridge-stitched.mp4"))

        # Exported main + blend temp both received fps=48; blend temp adds crossfade*2 on each side.
        self.assertEqual(len(exported_calls), 2)
        self.assertEqual(exported_calls[0]["fps"], 48)
        self.assertEqual(exported_calls[0]["frames"], 58)
        self.assertEqual(exported_calls[1]["fps"], 48)
        self.assertEqual(exported_calls[1]["frames"], 58 + 2 * (crossfade * 2))

        # Both stitch steps received fps=48 and base-24fps first_frames counts.
        self.assertEqual(len(stitched_calls), 2)
        self.assertEqual(stitched_calls[0]["fps"], 48)
        self.assertEqual(stitched_calls[0]["crossfade_frames"], crossfade)
        self.assertEqual(stitched_calls[0]["first_frames"], 56)
        self.assertEqual(stitched_calls[1]["fps"], 48)
        self.assertEqual(stitched_calls[1]["crossfade_frames"], crossfade)
        self.assertEqual(stitched_calls[1]["first_frames"], 56 + 29 + crossfade)

    def test_bridge_interrupted_before_end_falls_back_to_single_sided_48fps_trim(self):
        from forge_h3 import continuation_runner, extend

        cont = extend.ContinuationSettings(
            continue_from="start.h3cont.safetensors",
            continue_to="end.h3cont.safetensors",
            direction=extend.DIRECTION_BRIDGE,
            overlap_frames=22,
            crossfade_frames=4,
            stitch_previous=True,
        )
        # 56 base frames -> 112 frames at 48 fps.
        frames_48 = np.zeros((112, 8, 8, 3), dtype=np.uint8)
        stitched_calls = []

        def fake_export(fr, aud, out_path, **kwargs):
            Path(out_path).write_bytes(b"mp4")
            return str(out_path)

        def fake_stitch(a, b, out_path, **kwargs):
            stitched_calls.append((str(a), str(b), kwargs))
            Path(out_path).write_bytes(b"mp4")
            return str(out_path)

        processed = types.SimpleNamespace(comments="")
        with tempfile.TemporaryDirectory() as tmp:
            prev_mp4 = Path(tmp) / "start.mp4"
            end_mp4 = Path(tmp) / "end.mp4"
            prev_mp4.write_bytes(b"start")
            end_mp4.write_bytes(b"end")
            _, _, exp_frames, _, total_frames, _ = continuation_runner.export_and_stitch_continuation(
                Path(tmp) / "partial.mp4",
                frames_48,
                None,
                cont,
                str(prev_mp4),
                prev_total_frames=39,
                info_text="",
                cancelled=lambda: False,
                processed=processed,
                end_video_path=str(end_mp4),
                end_total_frames=39,
                bridge_completed=False,
                ffmpeg="ffmpeg",
                export_video_fn=fake_export,
                stitch_videos_fn=fake_stitch,
                fps=48,
            )

        # Single-sided trim: 112 - 44 = 68 frames at 48 fps (34 base frames), only stitched with start.mp4.
        self.assertEqual(len(exp_frames), 68)
        self.assertEqual(total_frames, 39 + 34)
        self.assertEqual(len(stitched_calls), 1)
        self.assertEqual(stitched_calls[0][0], str(prev_mp4))
        self.assertEqual(stitched_calls[0][2]["fps"], 48)


@unittest.skipIf(torch is None or save_file is None, "needs torch and safetensors")
class FromLatentMultiWindowInteractionTests(unittest.TestCase):
    """From-latent multi-window x LoRA override x prompt-per-window x dynamic VRAM chunking."""

    def test_vram_budget_chunking_with_lora_override_and_prompt_per_window(self):
        from forge_h3 import extend, video_hires

        # Dynamic VRAM scaling: 12 GB budget < 24 GB budget < 48 GB budget.
        b_12 = video_hires.refine_token_budget(12 * 1024**3)
        b_24 = video_hires.refine_token_budget(24 * 1024**3)
        b_48 = video_hires.refine_token_budget(48 * 1024**3)
        self.assertLess(b_12, b_24)
        self.assertLessEqual(b_24, b_48)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "draft.h3full.safetensors"
            # 2 source windows: [0, 22) and [15, 37) (7-latent / 22f overlap) -> 37 latents total (124 base frames).
            # At 1920x1152 (60x36 patches = 2160 tokens/latent), a 12 GB budget forces each 22-lat window to sub-chunk.
            video = torch.randn(1, 24, 37, 12, 20)
            audio = torch.randn(1, 32, 2, round(extend.pixel_frames(37) / 24.0 * 40))
            specs = [
                extend.window_spec_entry(0, 22, overlap_frames=0, prompt="sunrise meadow <lora:styleA:0.8>", seed=101),
                extend.window_spec_entry(15, 37, overlap_frames=22, prompt="stormy ocean <lora:styleB:0.5>", seed=202),
            ]
            extend.save_full_clip_checkpoint(ckpt, video, audio, width=320, height=192, seed=101, window_specs=specs)
            source = extend.load_checkpoint(ckpt)

        # Low VRAM (12 GB) splits the 2 source windows into >2 phase-aligned sub-chunks at 1920x1152.
        low_windows = video_hires.plan_latent_upscale_windows(source, 1920, 1152, token_budget=b_12)
        high_windows = video_hires.plan_latent_upscale_windows(source, 1920, 1152, token_budget=b_48)
        self.assertGreater(len(low_windows), len(high_windows))
        self.assertGreaterEqual(len(low_windows), 4)
        for win in low_windows:
            lat_len = win.end_lat - win.start_lat
            self.assertEqual((lat_len - 2) % 5, 0)
            self.assertIn(win.source_window_index, (0, 1))

        # 1) LoRA merge (override_loras=False) with LoRA-only prompt preserves per-source prompts and merges LoRAs on win 0 only.
        merged_prompts = video_hires.resolve_from_latent_prompts(
            "<lora:detail:0.6>", low_windows, override_loras=False
        )
        self.assertEqual(len(merged_prompts), len(low_windows))
        for tag in ("<lora:styleA:0.8>", "<lora:styleB:0.5>", "<lora:detail:0.6>"):
            self.assertIn(tag, merged_prompts[0])
        self.assertIn("sunrise meadow", merged_prompts[0])
        for w, pr in zip(low_windows[1:], merged_prompts[1:]):
            self.assertNotIn("<lora:", pr)
            self.assertEqual(pr, "sunrise meadow" if w.source_window_index == 0 else "stormy ocean")

        # 2) LoRA override (override_loras=True) drops latent LoRAs, keeps only prompt-box LoRA on win 0.
        overridden_prompts = video_hires.resolve_from_latent_prompts(
            "<lora:detail:0.6>", low_windows, override_loras=True
        )
        self.assertIn("<lora:detail:0.6>", overridden_prompts[0])
        self.assertNotIn("styleA", overridden_prompts[0])
        self.assertNotIn("styleB", overridden_prompts[0])
        self.assertIn("sunrise meadow", overridden_prompts[0])

        # 3) Inline `---` prompts map per source_window_index across auto-chunked sub-windows!
        inline_prompts = video_hires.resolve_from_latent_prompts(
            "golden forest <lora:cinema:0.7>\n---\nneon city", low_windows, override_loras=True
        )
        self.assertIn("<lora:cinema:0.7>", inline_prompts[0])
        self.assertIn("golden forest", inline_prompts[0])
        for w, pr in zip(low_windows[1:], inline_prompts[1:]):
            self.assertNotIn("<lora:", pr)
            self.assertEqual(pr, "golden forest" if w.source_window_index == 0 else "neon city")

    def test_run_from_latent_windows_reencodes_changed_prompts_and_stitches_specs(self):
        from forge_h3 import continuation_runner, extend, video_hires

        # 3 planned sub-windows across 2 source prompts: [0,12) "beat A", [7,19) "beat A", [14,26) "beat B"
        # Overlap between windows is 5 latents -> pixel_frames(5) = 17? Wait: use legal 7-latent (22f) overlap!
        # [0, 17) (56f), [10, 27) (56f, overlap 7 lat=22f), [20, 37) (56f, overlap 7 lat=22f) -> total 37 lat (124f).
        source_video = torch.randn(1, 24, 37, 4, 4)
        source_audio = torch.randn(1, 32, 2, round(124 / 24.0 * 40))
        source_state = extend.ContinuationState(
            path=Path("draft.h3full.safetensors"),
            video_latent=source_video,
            audio_latent=source_audio,
            width=64,
            height=64,
            frames=124,
            seed=10,
            previous_video="",
            window_index=1,
            total_frames=124,
            is_full=True,
        )
        windows = [
            video_hires.LatentUpscaleWindow(0, 17, 56, 0, "beat A <lora:a:1>", 10, 0),
            video_hires.LatentUpscaleWindow(10, 27, 56, 22, "beat A", 11, 0),
            video_hires.LatentUpscaleWindow(20, 37, 56, 22, "beat B", 12, 1),
        ]
        prompts = ["<lora:detail:0.5> beat A", "beat A", "beat B"]

        encoded_prompts: list[str] = []
        pinned_guides: list[dict | None] = []

        class FakeEngine:
            def __init__(self):
                self.first_frame = None
                self.last_frame = None
                self.guide = None
                self.guide_latents = None
                self.capture_latents = False
                self.forge_objects = types.SimpleNamespace(
                    unet=object(),
                    vae=types.SimpleNamespace(
                        device=torch.device("cpu"),
                        vae_dtype=torch.float32,
                        first_stage_model=types.SimpleNamespace(
                            decode=lambda z: torch.zeros(1, 3, extend.pixel_frames(int(z.shape[2])), int(z.shape[3]) * 16, int(z.shape[4]) * 16)
                        ),
                    ),
                )
                self.audio_vae = types.SimpleNamespace(
                    device=torch.device("cpu"),
                    first_stage_model=types.SimpleNamespace(
                        decode=lambda _a: torch.zeros(1, 2, round(124 / 24.0 * 32000))
                    ),
                )
                self.generation = types.SimpleNamespace(
                    seed=10,
                    audio_scale=1.0,
                    shapes=types.SimpleNamespace(
                        video=(1, 24, 17, 4, 4),
                        audio=(1, 32, 2, round(56 / 24.0 * 40)),
                        unpack=lambda ref: (ref.clone(), torch.randn(1, 32, 2, round(56 / 24.0 * 40))),
                    ),
                    frames=torch.zeros(56, 3, 64, 64),
                    waveform=torch.zeros(2, round(56 / 24.0 * 32000)),
                    video_latent=torch.randn(1, 24, 17, 4, 4),
                    audio_latent=torch.randn(1, 32, 2, round(56 / 24.0 * 40)),
                )

            def set_guide_latents(self, g):
                self.guide_latents = g
                pinned_guides.append(g)

            def set_capture_latents(self, flag):
                self.capture_latents = flag

            def decode_first_stage(self, refined):
                self.generation.frames = torch.zeros(56, 3, 64, 64)
                self.generation.waveform = torch.zeros(2, round(56 / 24.0 * 32000))
                self.generation.video_latent = refined.clone()
                self.generation.audio_latent = torch.randn(1, 32, 2, round(56 / 24.0 * 40))

        engine = FakeEngine()
        p = types.SimpleNamespace(steps=4, cfg_scale=1.0, negative_prompt="", h3_state=H3RunState(captured_sample_call={
                "kind": "sample",
                "args": (None, torch.zeros(1, 1, 1, 8), "c0", "uc0"),
                "kwargs": {},
            }))
        request = types.SimpleNamespace(width=64, height=64, frames=56, include_audio=True)
        settings = video_hires.VideoHiresSettings(scale=video_hires.SCALE_FROM_LATENT)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "out.h3cont.safetensors"
            full_ckpt = Path(tmp) / "out.h3full.safetensors"
            with (
                patch.object(continuation_runner, "is_interrupted", return_value=False),
                patch.object(
                    continuation_runner,
                    "encode_window_conditioning",
                    side_effect=lambda _p, _e, text, negative=False: encoded_prompts.append(text) or f"cond:{text}",
                ),
                patch("forge_h3.video_hires_decoupled._upscale_or_copy", side_effect=lambda v, *_a, **_k: v.clone()),
                patch(
                    "forge_h3.video_hires_decoupled._refine_video_chunked",
                    side_effect=lambda *_a, upscaled_video, **_k: upscaled_video.clone(),
                ),
            ):
                (frames, audio, _last_v, _last_a, full_v, _full_a, full_specs, completed, last_seed, interrupted) = (
                    video_hires.run_from_latent_windows(
                        p,
                        request,
                        settings,
                        engine,
                        source_state=source_state,
                        windows=windows,
                        prompts=prompts,
                        first_frames=np.zeros((56, 64, 64, 3), dtype=np.uint8),
                        first_audio=np.zeros((2, round(56 / 24.0 * 32000)), dtype=np.float32),
                        first_video_latent=torch.randn(1, 24, 17, 4, 4),
                        first_audio_latent=torch.randn(1, 32, 2, round(56 / 24.0 * 40)),
                        upscaler_path="",
                        regen_lora=None,
                        crossfade_frames=4,
                        checkpoint_path=ckpt,
                        full_checkpoint_path=full_ckpt,
                        save_latent=True,
                        save_full_latent=True,
                        setup_attention_fn=lambda *_a, **_k: None,
                        reserve_video_fn=lambda *_a, **_k: None,
                    )
                )

        self.assertFalse(interrupted)
        self.assertEqual(completed, 3)
        self.assertEqual(last_seed, 12)
        # Window 1 had same stripped text "beat A" -> no re-encode; Window 2 changed to "beat B" -> re-encoded once!
        self.assertEqual(encoded_prompts, ["beat B"])
        # Decoupled Phase 2 pins the 7-latent overlap in-place, so no redundant cond tail_guide is attached.
        self.assertEqual(pinned_guides, [None, None])
        # Total stitched frames: 56 + (56 - 22) + (56 - 22) = 124; latents: 17 + 10 + 10 = 37.
        self.assertEqual(len(frames), 124)
        self.assertIsNotNone(audio)
        self.assertEqual(tuple(full_v.shape), (1, 24, 37, 4, 4))
        self.assertEqual(len(full_specs), 3)
        self.assertEqual([(s["start_lat"], s["end_lat"]) for s in full_specs], [(0, 17), (10, 27), (20, 37)])


@unittest.skipIf(torch is None or save_file is None, "needs torch and safetensors")
class TrimToStartAnchorContinuationTests(unittest.TestCase):
    """Trim/Salvage .h3full -> Start anchor continuation -> re-stitching."""

    def test_trim_h3full_then_start_anchor_continue_and_restitch(self):
        from forge_h3 import continuation_runner, extend, media

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "outputs"
            out_dir.mkdir()
            orig_mp4 = out_dir / "movie.mp4"
            orig_mp4.write_bytes(b"orig-mp4")
            src_full = out_dir / "movie.h3full.safetensors"

            # Original 2-window .h3full: 124f (37 latents): [0, 22) and [22, 37).
            torch.manual_seed(11)
            orig_v = torch.randn(1, 24, 37, 4, 4)
            orig_a = torch.randn(1, 32, 2, round(124 / 24.0 * 40))
            orig_specs = [
                extend.window_spec_entry(0, 22, overlap_frames=0, prompt="act 1", seed=1),
                extend.window_spec_entry(22, 37, overlap_frames=22, prompt="act 2", seed=2),
            ]
            extend.save_full_clip_checkpoint(
                src_full,
                orig_v,
                orig_a,
                width=64,
                height=64,
                seed=1,
                previous_video=orig_mp4.name,
                window_specs=orig_specs,
            )

            # Step 1: Trim/salvage to 73f (22 latents) along with companion MP4.
            def fake_trim_video(src_vid, dst_vid, keep_frames, **_kwargs):
                Path(dst_vid).write_bytes(f"trimmed-{keep_frames}".encode())
                return Path(dst_vid)

            with patch.object(media, "trim_video", side_effect=fake_trim_video):
                trimmed_ckpt, trimmed_mp4 = extend.trim_checkpoint(src_full, 73, allowed_roots=(out_dir,))

            self.assertTrue(Path(trimmed_ckpt).is_file())
            self.assertTrue(Path(trimmed_mp4).is_file())
            trimmed_state = extend.load_checkpoint(trimmed_ckpt)
            self.assertTrue(trimmed_state.is_full)
            self.assertEqual(trimmed_state.frames, 73)
            self.assertEqual(tuple(trimmed_state.video_latent.shape), (1, 24, 22, 4, 4))
            self.assertEqual(len(trimmed_state.window_specs), 1)

            # Step 2: Load trimmed .h3full as Start anchor; resolve previous_video and slice tail.
            resolved_prev, note = extend.resolve_previous_video(trimmed_state, allowed_roots=(out_dir,))
            self.assertEqual(note, "")
            self.assertEqual(resolved_prev.resolve(), Path(trimmed_mp4).resolve())

            tail = extend.slice_tail(trimmed_state.video_latent, trimmed_state.audio_latent, overlap_frames=22)
            self.assertEqual(tail["resolved_frame_index"], 0)
            self.assertEqual(tuple(tail["latent"].shape), (1, 24, 7, 4, 4))

            # Step 3: Generate a new 56f (17-latent) continuation window and re-stitch latents + video.
            next_v = torch.randn(1, 24, 17, 4, 4)
            next_a = torch.randn(1, 32, 2, round(56 / 24.0 * 40))
            next_specs = [extend.window_spec_entry(0, 17, overlap_frames=22, prompt="act 2 redo", seed=99)]
            stitched_v, stitched_a, stitched_specs = extend.stitch_latent_and_specs(
                trimmed_state.video_latent,
                trimmed_state.audio_latent,
                trimmed_state.window_specs,
                next_v,
                next_a,
                next_specs,
                overlap_frames=22,
            )
            # 22 + 17 - 7 = 32 latents (107 frames).
            self.assertEqual(tuple(stitched_v.shape), (1, 24, 32, 4, 4))
            self.assertEqual(extend.pixel_frames(stitched_v.shape[2]), 107)
            self.assertIsNotNone(stitched_a)
            self.assertEqual(len(stitched_specs), 2)
            self.assertEqual(stitched_specs[0]["end_lat"], 22)
            self.assertEqual((stitched_specs[1]["start_lat"], stitched_specs[1]["end_lat"]), (15, 32))

            # Re-stitch MP4 via continuation_runner against the trimmed MP4.
            cont = extend.ContinuationSettings(
                continue_from=trimmed_ckpt,
                overlap_frames=22,
                crossfade_frames=4,
                stitch_previous=True,
            )
            stitch_calls = []

            def fake_export(fr, aud, out_p, **_kw):
                Path(out_p).write_bytes(b"mp4")
                return str(out_p)

            def fake_stitch(a, b, out_p, **kw):
                stitch_calls.append((str(a), str(b), kw))
                Path(out_p).write_bytes(b"mp4")
                return str(out_p)

            processed = types.SimpleNamespace(comments="")
            _, final_mp4, exp_frames, _, total_frames, stitched_prev = (
                continuation_runner.export_and_stitch_continuation(
                    out_dir / "continued.mp4",
                    np.zeros((56, 64, 64, 3), dtype=np.uint8),
                    np.zeros((2, round(56 / 24.0 * 32000)), dtype=np.float32),
                    cont,
                    str(resolved_prev),
                    prev_total_frames=trimmed_state.total_frames or trimmed_state.frames,
                    info_text="continued",
                    cancelled=lambda: False,
                    processed=processed,
                    ffmpeg="ffmpeg",
                    export_video_fn=fake_export,
                    stitch_videos_fn=fake_stitch,
                )
            )
            self.assertEqual(len(exp_frames), 56 - 22)
            self.assertEqual(total_frames, 73 + 34)
            self.assertEqual(stitched_prev, str(resolved_prev))
            self.assertTrue(final_mp4.endswith("continued-stitched.mp4"))
            self.assertEqual(stitch_calls[0][0], str(resolved_prev))
            self.assertEqual(stitch_calls[0][2]["first_frames"], 73)


@unittest.skipIf(torch is None, "needs torch")
class MidStepInterruptAndDecodeFastExitTests(unittest.TestCase):
    """Mid-step interrupt during step 0 & step 1+ + decode_first_stage video fast-exit vs still preservation."""

    def setUp(self):
        from tests import forge_stubs

        forge_stubs.install_comfy_kitchen_shim()

    def _fake_forge_state_modules(self, state):
        modules_pkg = types.ModuleType("modules")
        shared_mod = types.ModuleType("modules.shared")
        shared_mod.state = state
        samplers_mod = types.ModuleType("modules.sd_samplers_common")
        samplers_mod.InterruptedException = _FakeInterruptedException
        return {
            "modules": modules_pkg,
            "modules.shared": shared_mod,
            "modules.sd_samplers_common": samplers_mod,
        }

    def test_dit_midstep_interrupt_step0_and_step1_plus(self):
        from test_native import tiny_dit

        from forge_h3.native import progress
        from forge_h3.native.streams import stream_shapes

        dit = tiny_dit(17)
        # Add extra blocks so we can prove blocks after the interrupt point never execute.
        shapes = stream_shapes(frames=22, width=96, height=64)
        dit.generation = types.SimpleNamespace(
            shapes=shapes,
            keyframes=[],
            refs=[],
            vision_spans=[],
            seed=0,
            audio_scale=4.0,
            controls=[],
            sparse=None,
            veda=None,
            blank=None,
        )
        packed = torch.randn(1, 1, 1, shapes.video_size + math.prod(shapes.audio[1:]))
        cond = torch.randn(1, 5, 48)
        t = torch.tensor([900.0])

        # Step 0: interrupt triggers during block 1; current_latent starts None and gets populated.
        state = types.SimpleNamespace(interrupted=False, skipped=False, current_latent=None)
        blocks_run: list[int] = []
        orig_blocks = list(dit.blocks)

        def wrap_block(idx, blk):
            def forward_wrap(*args, **kwargs):
                blocks_run.append(idx)
                if idx == 0:
                    state.interrupted = True
                return blk(*args, **kwargs)
            return forward_wrap

        with (
            patch.dict(sys.modules, self._fake_forge_state_modules(state)),
            patch.object(orig_blocks[0], "forward", side_effect=wrap_block(0, orig_blocks[0].forward)),
            patch.object(orig_blocks[1], "forward", side_effect=wrap_block(1, orig_blocks[1].forward)),
        ):
            with self.assertRaises(_FakeInterruptedException):
                dit(packed, t, cond)

        self.assertEqual(blocks_run, [0])
        self.assertIsNotNone(state.current_latent)
        self.assertTrue(torch.equal(state.current_latent, packed.detach()))

        # Step 1+: state.current_latent already holds previous step's latent; interrupt MUST NOT overwrite it.
        prev_step_latent = torch.full_like(packed, 7.0)
        state.current_latent = prev_step_latent
        state.interrupted = True
        blocks_run.clear()
        with (
            patch.dict(sys.modules, self._fake_forge_state_modules(state)),
            patch.object(orig_blocks[0], "forward", side_effect=wrap_block(0, orig_blocks[0].forward)),
            patch.object(progress, "current", return_value=None),
        ):
            with self.assertRaises(_FakeInterruptedException):
                dit(packed, t, cond)

        self.assertEqual(blocks_run, [])
        self.assertIs(state.current_latent, prev_step_latent)

    def test_decode_first_stage_fast_exits_on_interrupted_video_but_preserves_still(self):
        with patch.dict(sys.modules, forge_stubs.engine_modules()):
            sys.modules.pop("forge_h3.native.engine", None)
            import importlib

            engine_mod = importlib.import_module("forge_h3.native.engine")
            from forge_h3.native.streams import stream_shapes

            state = types.SimpleNamespace(interrupted=True, skipped=False, current_latent=None)
            vae_calls: list[tuple] = []
            audio_calls: list[tuple] = []
            hook_calls: list[int] = []

            class DummyVAE:
                def decode(self, z):
                    vae_calls.append(tuple(z.shape))
                    t = z.shape[2]
                    return torch.full((1, 3, t, z.shape[3] * 16, z.shape[4] * 16), 0.5)

            class DummyAudioVAE:
                def decode(self, a):
                    audio_calls.append(tuple(a.shape))
                    return torch.zeros(1, 2, 1600)

            def make_engine(frames_n: int):
                eng = object.__new__(engine_mod.MiniMaxH3Engine)
                shapes = stream_shapes(frames=frames_n, width=64, height=64)
                eng.generation = engine_mod.Generation(shapes=shapes, seed=0, audio_scale=4.0)
                eng.forge_objects = types.SimpleNamespace(
                    vae=types.SimpleNamespace(patcher=None, device="cpu", vae_dtype=torch.float32,
                                              first_stage_model=DummyVAE()),
                )
                eng.audio_vae = types.SimpleNamespace(
                    patcher=None, device="cpu", first_stage_model=DummyAudioVAE()
                )
                eng.steppe = None
                eng.output_scale = 1.0
                eng.capture_latents = False
                eng.stage2_hook = lambda _e, x: (hook_calls.append(1), x)[1]
                packed = torch.zeros(1, 1, 1, shapes.video_size + math.prod(shapes.audio[1:]))
                return eng, packed

            with patch.dict(sys.modules, self._fake_forge_state_modules(state)):
                # 1) Interrupted VIDEO -> fast-exit: skips stage2_hook, video VAE, and audio VAE!
                vid_eng, vid_x = make_engine(22)
                out_vid = vid_eng.decode_first_stage(vid_x)
                self.assertEqual(tuple(out_vid.shape), (1, 3, 1, 1))
                self.assertIsNone(vid_eng.stage2_hook)
                self.assertIsNone(vid_eng.generation.frames)
                self.assertEqual(hook_calls, [])
                self.assertEqual(vae_calls, [])
                self.assertEqual(audio_calls, [])

                # 2) Interrupted STILL (1 frame) -> preserves partial still decode!
                still_eng, still_x = make_engine(1)
                still_eng.stage2_hook = None
                out_still = still_eng.decode_first_stage(still_x)
                self.assertEqual(tuple(out_still.shape), (1, 3, 64, 64))
                self.assertIsNotNone(still_eng.generation.frames)
                self.assertEqual(len(vae_calls), 1)
                self.assertEqual(audio_calls, [])


class OOMDiagNestingAndSanitizationTests(unittest.TestCase):
    """OOM diagnostics phase nesting & sanitization during simulated OOM."""

    def test_nested_phases_captured_during_oom_and_scrubbed_on_unwind(self):
        from forge_h3.native import oom_diag

        oom_diag._seen_ids.clear()

        fake_backend = types.ModuleType("backend")
        fake_mm = types.ModuleType("backend.memory_management")
        fake_mm.current_loaded_models = []
        fake_mm.is_oom = lambda e: "out of memory" in str(e).lower()
        fake_backend.memory_management = fake_mm

        secret_prompt = "TOP_SECRET_USER_PROMPT_9911"
        secret_neg = "TOP_SECRET_NEGATIVE_PROMPT_8822"
        fake_modules = types.ModuleType("modules")
        fake_shared = types.ModuleType("modules.shared")
        fake_shared.opts = types.SimpleNamespace(live_previews_enable=False)
        fake_shared.sd_model = types.SimpleNamespace(
            is_h3=True,
            variant="h3",
            prompt=secret_prompt,
            negative_prompt=secret_neg,
            checkpoint_path=r"C:\Users\Alice\models\private_model.safetensors",
            generation=types.SimpleNamespace(
                shapes=types.SimpleNamespace(video=(1, 24, 22, 48, 80), audio=(1, 32, 2, 122)),
                keyframes=[],
                refs=[],
                vision_spans=[],
                controls=[],
                sparse=None,
                veda=None,
                pinned_video=None,
                pinned_audio=None,
                prompt=secret_prompt,
                negative_prompt=secret_neg,
            ),
            pdd_heads=lambda: 1,
            forge_objects=types.SimpleNamespace(vae=types.SimpleNamespace(vae_dtype="torch.bfloat16")),
        )
        fake_modules.shared = fake_shared

        captured = io.StringIO()
        with patch.dict(
            sys.modules,
            {
                "backend": fake_backend,
                "backend.memory_management": fake_mm,
                "modules": fake_modules,
                "modules.shared": fake_shared,
            },
        ):
            oom_diag.install()
            with redirect_stdout(captured):
                with self.assertRaises(RuntimeError):
                    with oom_diag.phase("video_hires_stage2"):
                        with oom_diag.phase("dit_blocks"):
                            try:
                                raise RuntimeError(
                                    r"CUDA out of memory. Tried to allocate 1.25 GiB loading "
                                    r"C:\Users\Alice\models\secret_lora.safetensors and /home/alice/private.txt"
                                )
                            except RuntimeError as exc:
                                # Forge Neo calls memory_management.is_oom(exc) while still inside the active phase.
                                self.assertTrue(fake_mm.is_oom(exc))
                                raise

        # Stack must be completely unwound after exception.
        self.assertEqual(oom_diag.current_phase(), "")

        report = captured.getvalue()
        self.assertIn("=== OOM Diagnostics", report)
        self.assertIn("video_hires_stage2 > dit_blocks", report)
        self.assertIn("CUDA out of memory", report)
        self.assertIn("<path>", report)
        for leak in (secret_prompt, secret_neg, "Alice", "alice", "secret_lora", "private.txt", "private_model"):
            self.assertNotIn(leak, report)


@unittest.skipIf(torch is None, "needs torch")
class Upscale48FpsExportRegressionTests(unittest.TestCase):
    """Regression test: integration._write_video passes fps=export_fps on the Upscale export path."""

    def test_upscale_with_48fps_desmear_passes_fps_48_to_upscaled_export(self):
        from forge_h3 import integration, temporal_desmear
        from forge_h3 import upscale as upscale_module

        export_calls: list[dict] = []

        def fake_export_video(frames, audio, target, **kwargs):
            export_calls.append({
                "frames": len(frames),
                "audio_samples": None if audio is None else audio.shape[1],
                "target": str(target),
                "fps": kwargs.get("fps"),
                "has_transform": kwargs.get("transform") is not None,
            })
            Path(target).write_bytes(b"mp4")
            return str(target)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "outputs"
            out_dir.mkdir()
            target_mp4 = out_dir / "00001-42.mp4"

            fake_modules = types.ModuleType("modules")
            fake_shared = types.ModuleType("modules.shared")
            fake_shared.opts = types.SimpleNamespace(
                h3_ffmpeg_path="ffmpeg",
                h3_embed_mp4_metadata=True,
                h3_relative_paths=True,
                outdir_samples=str(out_dir),
            )
            fake_shared.state = types.SimpleNamespace(interrupted=False, skipped=False)
            fake_modules.shared = fake_shared

            # 22 base frames at 48 fps = 44 frames; stereo audio for 22/24 s.
            frames_t = torch.full((44, 3, 16, 16), 0.5, dtype=torch.float32)
            waveform_t = torch.zeros((2, round(22 / 24.0 * 32000)), dtype=torch.float32)
            generation = types.SimpleNamespace(
                frames=frames_t,
                waveform=waveform_t,
                video_latent=None,
                audio_latent=None,
                seed=42,
            )
            request = types.SimpleNamespace(
                width=16,
                height=16,
                frames=22,
                include_audio=True,
                output="Video",
                mode="fl2va",
                variant="h3",
                first_frame=False,
                last_frame=False,
                references=0,
            )
            p = types.SimpleNamespace(prompt="fast runner", negative_prompt="", steps=8, sampler_name="Euler", scheduler="Simple", cfg_scale=1.0, sd_model=types.SimpleNamespace(generation=generation), h3_state=H3RunState(media=MediaRunState(upscale=("FakeUpscaler", 2.0), controls=[]), desmear=DesmearRunState(settings=temporal_desmear.DesmearSettings(
                    mode=temporal_desmear.MODE_FULL_2X, steps=2, output_48fps=True
                ), model_path="minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors")))
            processed = types.SimpleNamespace(
                infotexts=["fast runner\nSteps: 8"],
                comments="",
                video_path="",
                h3_video_path="",
                h3_saved_files=[],
            )

            with (
                patch.dict(sys.modules, {"modules": fake_modules, "modules.shared": fake_shared}),
                patch.object(video_export, "video_target", return_value=target_mp4),
                patch.object(video_export, "export_video", side_effect=fake_export_video),
                patch.object(upscale_module, "free_vram", lambda: None),
                patch.object(upscale_module, "frame_function", return_value=lambda frame: frame),
            ):
                integration._write_video(p, processed, request, generation)

            self.assertEqual(len(export_calls), 2)
            base_call, up_call = export_calls
            self.assertEqual(base_call["fps"], 48)
            self.assertEqual(base_call["frames"], 44)
            self.assertFalse(base_call["has_transform"])

            # Upscale export MUST ALSO pass fps=48 with identical frame/audio counts (never half-speed 24 fps!).
            self.assertEqual(up_call["fps"], 48)
            self.assertEqual(up_call["frames"], 44)
            self.assertEqual(up_call["audio_samples"], base_call["audio_samples"])
            self.assertTrue(up_call["has_transform"])
            self.assertTrue(up_call["target"].endswith("-upscaled.mp4"))

            sidecar = json.loads(target_mp4.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(sidecar["fps"], 48)


if __name__ == "__main__":
    unittest.main()
