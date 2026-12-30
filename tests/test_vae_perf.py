"""CPU unit tests for Wave 1 VAE, LatentUpscaler3D, and Temporal De-Smear performance optimizations."""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F


class SolVAEPerfTests(unittest.TestCase):
    def _tiny_sol_decoder(self, layers=2):
        from forge_h3.native.sol_vae import SolDecoder

        torch.manual_seed(0)
        decoder = SolDecoder(num_layers=layers, heads=2, dim_head=64)
        with torch.no_grad():
            for name, p in decoder.named_parameters():
                nn.init.normal_(p, std=0.5 if ("register" in name or "scale" in name or "norm" in name) else 0.08)
        return decoder.requires_grad_(False)

    def test_window_plan_interior_and_edge_parity_against_dense_sol(self):
        from test_wan2gp_vae import dense_sol

        from forge_h3.native import sol_vae

        decoder = self._tiny_sol_decoder(layers=2)
        # Test: (a) exact multiple of WINDOW=16 (32x32: even all interior, odd has interior + edge),
        #       (b) unaligned with interior + edge (34x36),
        #       (c) all edge (6x8).
        for frames, h, w in ((2, 20, 22), (3, 6, 8)):
            z = torch.randn(1, 24, frames, h, w)
            parts = []
            with torch.inference_mode():
                decoder(z, parts.append, torch.float32)
                expected = dense_sol(decoder, z)
            decoded = torch.cat(parts, dim=2)
            torch.testing.assert_close(decoded, expected, atol=3e-5, rtol=1e-4)

        # Verify pure-integer window plan geometry directly.
        ev_valid, ev_int, ev_edge = sol_vae._window_plan(32, 32, 0, torch.device("cpu"))
        self.assertIsNone(ev_valid)
        self.assertIsNone(ev_int)
        self.assertIsNone(ev_edge)

        odd_valid, odd_int, odd_edge = sol_vae._window_plan(32, 32, sol_vae.WINDOW // 2, torch.device("cpu"))
        # 32 + 8 = 40 -> padded 48 -> 3x3 = 9 windows; only center (1, 1) = idx 4 is fully interior.
        self.assertEqual(odd_int.tolist(), [4])
        self.assertEqual(odd_edge.tolist(), [0, 1, 2, 3, 5, 6, 7, 8])
        self.assertEqual(tuple(odd_valid.shape), (8, sol_vae.WINDOW * sol_vae.WINDOW))

    def test_interior_windows_dispatch_in_single_unmasked_sdpa_and_proj_out_hoisted(self):
        decoder = self._tiny_sol_decoder(layers=2)
        sol_vae = sys.modules[decoder.__class__.__module__]
        kernels = sol_vae.kernels
        # 48x48 even layer has 3x3 = 9 interior windows and 0 edge windows; odd layer has 2x2 = 4 interior + 12 edge.
        z = torch.randn(1, 24, 3, 48, 48)
        sdpa_calls = []
        orig_sdpa = F.scaled_dot_product_attention

        def spy_sdpa(q, k, v, attn_mask=None, **kwargs):
            sdpa_calls.append((q.shape[0], q.shape[2], attn_mask is not None))
            return orig_sdpa(q, k, v, attn_mask=attn_mask, **kwargs)

        proj_out_calls = 0
        orig_wb = kernels.weight_and_bias

        def spy_wb(layer, ref):
            nonlocal proj_out_calls
            if layer is decoder.proj_out:
                proj_out_calls += 1
            return orig_wb(layer, ref)

        parts = []
        # Even with tiny SCORE_BYTES (would force per_call=1 if chunked), unmasked interior windows run in ONE batch!
        with (
            patch.object(sol_vae, "SCORE_BYTES", 1),
            patch.object(F, "scaled_dot_product_attention", side_effect=spy_sdpa),
            patch.object(kernels, "weight_and_bias", side_effect=spy_wb),
            torch.inference_mode(),
        ):
            decoder(z, parts.append, torch.float32)

        # proj_out weight_and_bias hoisted once outside the 3-frame loop.
        self.assertEqual(proj_out_calls, 1)
        # Filter out global-token attention (lq == 5).
        win_calls = [(batch, is_masked) for batch, lq, is_masked in sdpa_calls if lq > 5]
        # Layer 0 (even): 1 unmasked batched call with all 9 interior windows, 0 masked calls.
        # Layer 1 (odd, 1 temporal window for T=3 with time_shift=2): 1 unmasked call (batch=4) + 12 masked calls.
        unmasked_batches = [b for b, m in win_calls if not m]
        masked_batches = [b for b, m in win_calls if m]
        self.assertEqual(unmasked_batches, [9, 4])
        self.assertEqual(len(masked_batches), 12)

    def test_sol_video_vae_keep_frame_indices_and_emit_chunk_parity(self):
        from forge_h3.native.sol_vae import SolVideoVAE

        model = SolVideoVAE(ch=32, num_layers=0)
        model.decoder = self._tiny_sol_decoder(layers=1)
        with torch.no_grad():
            for p in model.post_quant_conv.parameters():
                nn.init.normal_(p, std=0.2)
        model.requires_grad_(False)

        z = torch.randn(1, 24, 7, 3, 4)  # 22 pixel frames
        with torch.inference_mode():
            full = model.decode(z)

        # 24fps sparse De-Smear indices + 48fps duplicate indices.
        for indices in ([0, 2, 5, 11, 21], [0, 0, 3, 3, 10, 15, 21, 21]):
            finalized_frames = 0
            orig_finalize = model._finalize_pixels

            def count_finalize(part, orig=orig_finalize):
                nonlocal finalized_frames
                finalized_frames += part.shape[2]
                return orig(part)

            with patch.object(model, "_finalize_pixels", side_effect=count_finalize), torch.inference_mode():
                selected = model.decode(z, keep_frame_indices=indices)
            self.assertEqual(tuple(selected.shape), (1, 3, len(indices), 48, 64))
            torch.testing.assert_close(selected, full[:, :, indices], atol=0.0, rtol=0.0)
            # Dropped frames & duplicates are never finalized twice on GPU.
            self.assertEqual(finalized_frames, len(set(indices)))

        # Streaming emit_chunk (full and filtered).
        chunks = []
        with torch.inference_mode():
            ret = model.decode(z, emit_chunk=chunks.append)
        self.assertIsNone(ret)
        torch.testing.assert_close(torch.cat(chunks, dim=2), full, atol=0.0, rtol=0.0)

        filtered_chunks = []
        indices = [0, 0, 4, 17, 21]
        with torch.inference_mode():
            ret = model.decode(z, keep_frame_indices=indices, emit_chunk=filtered_chunks.append)
        self.assertIsNone(ret)
        torch.testing.assert_close(torch.cat(filtered_chunks, dim=2), full[:, :, indices], atol=0.0, rtol=0.0)


class VideoVAEPerfTests(unittest.TestCase):
    def _make_fake_tiled_vae(self, *, token_drop=3, clip_length=17, tile_size=128, tile_overlap_min=32):
        from forge_h3.native.video_vae import MiniMaxH3VideoVAE

        vae = MiniMaxH3VideoVAE(
            ch=32,
            num_layers=0,
            clip_length=clip_length,
            token_drop=token_drop,
            tile_size=tile_size,
            tile_overlap_min=tile_overlap_min,
        )

        # Deterministic per-voxel decoder so multi-tile blending & temporal overlaps are sensitive to every frame/pixel.
        def fake_decode_pixels(group):
            _b, _, t, h, w = group.shape
            t_out = t * vae.vae_ratio_t
            h_out = h * vae.vae_ratio
            w_out = w * vae.vae_ratio
            # Combine channel mean with explicit temporal/spatial ramps so any misalignment is immediately caught.
            base = group[:, :3].mean(dim=2, keepdim=True)
            base = F.interpolate(base, size=(t_out, h_out, w_out), mode="nearest")
            t_ramp = torch.arange(t_out, dtype=group.dtype, device=group.device).view(1, 1, t_out, 1, 1) * 0.03
            return (base * 0.1 + t_ramp).contiguous()

        vae._decode_pixels = fake_decode_pixels
        return vae

    def test_tiled_decode_live_slicing_bit_exact_and_reduces_canvas_frames(self):
        vae = self._make_fake_tiled_vae()
        # 256x320 pixels -> 16x20 latent -> 3x3 = 9 spatial tiles with overlaps in both Y and X (tile=128, overlap=32).
        torch.manual_seed(7)
        for t_lat in (2, 6, 7, 12):
            z = torch.randn(1, 24, t_lat, 16, 20)
            blend_frame_counts = []
            orig_blend = vae.blend

            def spy_blend(a, b, extent, dim, orig=orig_blend):
                if dim in (-2, -1):
                    blend_frame_counts.append(b.shape[2])
                return orig(a, b, extent, dim)

            with patch.object(vae, "blend", side_effect=spy_blend), torch.inference_mode():
                fast_out = vae.decode(z)

            # Reference: bypass pre-slicing by overriding _adaptive_decode on the instance.
            ref_vae = self._make_fake_tiled_vae()
            ref_vae._adaptive_decode = lambda clip_z, m=ref_vae: m.tiled_decode(clip_z)
            with torch.inference_mode():
                ref_out = ref_vae.decode(z)

            self.assertTrue(torch.equal(fast_out, ref_out), f"Mismatch at t_lat={t_lat}")
            # For 7-token chunks (28 raw frames), live slicing cuts spatial blend & canvas to 22 frames (-21.4%).
            self.assertTrue(all(f <= 22 for f in blend_frame_counts), blend_frame_counts)

        # Also verify token_drop=0 (single-split edge case).
        vae_no_drop = self._make_fake_tiled_vae(token_drop=0, clip_length=17)
        z = torch.randn(1, 24, 6, 16, 16)
        with torch.inference_mode():
            out_fast = vae_no_drop.decode(z)
        ref_no_drop = self._make_fake_tiled_vae(token_drop=0, clip_length=17)
        ref_no_drop._adaptive_decode = lambda clip_z, m=ref_no_drop: m.tiled_decode(clip_z)
        with torch.inference_mode():
            out_ref = ref_no_drop.decode(z)
        self.assertTrue(torch.equal(out_fast, out_ref))

    def test_four_frame_sliced_finalize_keep_indices_and_emit_chunk_bit_exact(self):
        vae = self._make_fake_tiled_vae()
        torch.manual_seed(11)
        z = torch.randn(1, 24, 7, 12, 16)  # 22 frames, 192x256 -> 2x2 tiles with tile_size=128

        slice_sizes = []
        orig_finalize = vae._finalize_pixels

        def spy_finalize(part):
            slice_sizes.append(part.shape[2])
            return orig_finalize(part)

        with patch.object(vae, "_finalize_pixels", side_effect=spy_finalize), torch.inference_mode():
            full = vae.decode(z)
        self.assertEqual(tuple(full.shape), (1, 3, 22, 192, 256))
        self.assertTrue(slice_sizes and max(slice_sizes) <= 4, f"Expected <=4 frame slices, got {slice_sizes}")

        # keep_frame_indices (24fps sparse + 48fps duplicate + empty).
        for indices in ([0, 4, 16, 17, 21], [0, 0, 1, 1, 17, 17, 21, 21], []):
            fin_frames = 0

            def count_finalize(part, orig=orig_finalize):
                nonlocal fin_frames
                fin_frames += part.shape[2]
                return orig(part)

            with patch.object(vae, "_finalize_pixels", side_effect=count_finalize), torch.inference_mode():
                kept = vae.decode(z, keep_frame_indices=indices)
            self.assertEqual(tuple(kept.shape), (1, 3, len(indices), 192, 256))
            self.assertTrue(torch.equal(kept, full[:, :, indices]))
            self.assertEqual(fin_frames, len(set(indices)))

        # Streaming emit_chunk (full & filtered).
        chunks = []
        with torch.inference_mode():
            res = vae.decode(z, emit_chunk=chunks.append)
        self.assertIsNone(res)
        self.assertTrue(all(c.shape[2] <= 4 for c in chunks))
        self.assertTrue(torch.equal(torch.cat(chunks, dim=2), full))

        filtered = []
        idx_48 = [0, 0, 5, 17, 17, 21]
        with torch.inference_mode():
            res = vae.decode(z, keep_frame_indices=idx_48, emit_chunk=filtered.append)
        self.assertIsNone(res)
        self.assertTrue(torch.equal(torch.cat(filtered, dim=2), full[:, :, idx_48]))

        # Validation guards.
        with self.assertRaises(IndexError):
            vae.decode(z, keep_frame_indices=[0, 22])
        with self.assertRaises(ValueError):
            vae.decode(z, keep_frame_indices=[5, 2], emit_chunk=lambda _c: None)


class AudioVAEChunkedDecodeTests(unittest.TestCase):
    def test_short_clip_uses_single_pass_and_long_clip_chunks_cleanly(self):
        from forge_h3.native import audio_vae

        torch.manual_seed(0)
        vae = audio_vae.MiniMaxH3AudioVAE(
            encoder_dim=8,
            encoder_rates=(2, 2),
            latent_dim=16,
            decoder_dim=128,
            vae_latent_channels=4,
        )
        # Replace BigVGAN with a tiny 4x upsampling conv decoder so real Conv1d/ConvTranspose1d runs fast on CPU.
        vae.decoder = nn.Sequential(
            nn.Conv1d(16, 8, kernel_size=7, padding=3),
            nn.SiLU(),
            nn.ConvTranspose1d(8, 1, kernel_size=8, stride=4, padding=2),
            nn.Tanh(),
        )
        vae.latents_mean.zero_()
        vae.latents_std.fill_(1.0)
        vae.eval().requires_grad_(False)

        # Short clip (<= chunk threshold) runs exact single-pass path.
        z_short = torch.randn(1, 4, 2, 48)
        calls = []
        orig_dec = vae.decoder.forward

        def spy_dec(x):
            calls.append(x.shape[-1])
            return orig_dec(x)

        with patch.object(vae.decoder, "forward", side_effect=spy_dec), torch.inference_mode():
            out_short = vae.decode(z_short)
        self.assertEqual(calls, [48])
        self.assertEqual(tuple(out_short.shape), (1, 2, 48 * 4))

        # Chunked decode on a longer clip matches single-pass smoothly with zero boundary clicks!
        z_long = torch.randn(1, 4, 2, 110)
        with torch.inference_mode():
            ref_long = vae.decode(z_long)  # 110 <= 640 -> exact single pass

        vae.decode_chunk_tokens = 32
        vae.decode_overlap_tokens = 16
        calls.clear()
        with patch.object(vae.decoder, "forward", side_effect=spy_dec), torch.inference_mode():
            chunked_long = vae.decode(z_long)
        self.assertGreater(len(calls), 1)
        self.assertTrue(all(c <= 32 + 16 for c in calls), calls)
        self.assertEqual(tuple(chunked_long.shape), tuple(ref_long.shape))
        self.assertGreaterEqual(float(chunked_long.min()), -1.0)
        self.assertLessEqual(float(chunked_long.max()), 1.0)
        # Receptive field of kernel=7 + ConvTranspose(k=8, s=4) is <= 4 tokens; guard=4 tokens -> exact match!
        torch.testing.assert_close(chunked_long, ref_long, atol=1e-5, rtol=1e-4)

    def test_default_640_threshold_splits_1500_token_clip_and_preserves_dc_gain(self):
        from forge_h3.native import audio_vae

        vae = audio_vae.MiniMaxH3AudioVAE(
            encoder_dim=8,
            encoder_rates=(2, 4, 4, 5, 5),
            latent_dim=8,
            decoder_dim=128,
            vae_latent_channels=4,
        )
        vae.latents_mean.zero_()
        vae.latents_std.fill_(1.0)
        # Constant-signal mock decoder verifies 0 dB gain across Hann overlap-add at default 640/16 settings.
        seen_chunks = []

        class ConstDecoder(nn.Module):
            def forward(self, x):
                seen_chunks.append(x.shape[-1])
                return torch.full((x.shape[0], 1, x.shape[-1] * 800), 0.5, dtype=x.dtype, device=x.device)

        vae.dec_in_proj = nn.Identity()
        vae.decoder = ConstDecoder()

        z = torch.zeros(1, 4, 2, 1500)
        out = vae.decode(z)
        self.assertEqual(tuple(out.shape), (1, 2, 1500 * 800))
        self.assertEqual(seen_chunks, [648, 656, 228])
        torch.testing.assert_close(out, torch.full_like(out, 0.5), atol=1e-6, rtol=0.0)


class LatentUpscalerAndDetailPerfTests(unittest.TestCase):
    def test_inplace_ops_match_out_of_place_reference_and_preserve_input(self):
        from forge_h3.native import latent_upscaler

        torch.manual_seed(0)
        model = latent_upscaler.LatentUpscaler3D(channels=32, blocks=2).eval().requires_grad_(False)
        for p in model.parameters():
            nn.init.normal_(p, std=0.05)

        x = torch.randn(1, 24, 5, 4, 6)
        x_orig = x.clone()
        with torch.no_grad():
            out_inplace = model(x, 8, 12)
        self.assertTrue(torch.equal(x, x_orig))

        # Compute out-of-place reference with identical weights.
        with torch.no_grad():
            scale = (8 / 4 + 12 / 6) / 2.0
            emb = model.embed(torch.full((1, 1), scale - 1.0))
            h = model.conv_in(x)
            for stack in (model.in_blocks, model.out_blocks):
                for blk in stack:
                    if isinstance(blk, latent_upscaler.ResBlock):
                        r = blk.in_layers[2](F.silu(blk.in_layers[0](h)))
                        sc, sh = blk.emb_layers(emb)[:, :, None, None, None].chunk(2, dim=1)
                        r = blk.out_norm(r) * (1 + sc) + sh
                        h = h + blk.out_layers[2](F.silu(r))
                    else:
                        h = h + blk.pwconv(blk.dwconv(F.silu(blk.norm(h))))
                if stack is model.in_blocks:
                    h = F.interpolate(h, size=(5, 8, 12), mode="trilinear", align_corners=False)
            out_ref = model.conv_out(F.silu(model.norm_out(h)))

        torch.testing.assert_close(out_inplace, out_ref, atol=1e-6, rtol=1e-5)

    def test_temporal_halo_chunking_parity_and_working_memory_cap(self):
        from forge_h3.native import latent_upscaler

        torch.manual_seed(3)
        model = latent_upscaler.LatentUpscaler3D(channels=32, blocks=1).eval().requires_grad_(False)
        for p in model.parameters():
            nn.init.normal_(p, std=0.02)

        latent = torch.randn(1, 24, 30, 4, 6)
        out_single = latent_upscaler.upscale(model, latent, 8, 12, force_chunked=False)
        out_chunked = latent_upscaler.upscale(model, latent, 8, 12, force_chunked=True)
        self.assertEqual(tuple(out_chunked.shape), tuple(out_single.shape))
        self.assertTrue(torch.isfinite(out_chunked).all())
        # 3D GroupNorm stats vary slightly with temporal window length (~2e-3 on unit-std latents * LATENTS_STD).
        torch.testing.assert_close(out_chunked, out_single, atol=5e-3, rtol=5e-2)

        # Auto-chunk trigger at T=30, 72x128 (276,480 voxels > 200,000) calls model with sub_T <= 32.
        seen_t = []

        class SpyUpscaler(nn.Module):
            def forward(self, x, h, w):
                seen_t.append(x.shape[2])
                return torch.zeros(x.shape[0], x.shape[1], x.shape[2], h, w, dtype=x.dtype, device=x.device)

        big_lat = torch.zeros(1, 24, 46, 2, 2)
        latent_upscaler.upscale(SpyUpscaler(), big_lat, 72, 128)
        self.assertEqual(seen_t, [26, 32, 12])

        # working_memory reflects ~2.5x in-place reduction and caps eff_frames to 32 when chunking triggers.
        mem_short = latent_upscaler.working_memory((1, 24, 10, 36, 64), 72, 128, torch.bfloat16)
        mem_32 = latent_upscaler.working_memory((1, 24, 32, 36, 64), 72, 128, torch.bfloat16)
        mem_120 = latent_upscaler.working_memory((1, 24, 120, 36, 64), 72, 128, torch.bfloat16)
        self.assertLess(mem_short, mem_32)
        self.assertEqual(mem_120, mem_32)

    def test_temporal_chunk_cosine_blend_partition_of_unity_and_smoothing(self):
        from forge_h3.native import latent_upscaler

        # Constant-output model confirms exact partition of unity across chunk seams.
        class ConstUpscaler(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv_in = nn.Conv3d(24, 24, 1)

            def forward(self, x, h, w):
                return torch.full((x.shape[0], x.shape[1], x.shape[2], h, w), 3.0, dtype=torch.float32)

        const_model = ConstUpscaler().eval()
        inp = torch.zeros(1, 24, 46, 2, 2)
        out_const = latent_upscaler.upscale(const_model, inp, 4, 4, force_chunked=True)
        mean, std = latent_upscaler._channel_stats(out_const)
        expected_const = torch.full_like(out_const, 3.0) * std + mean
        torch.testing.assert_close(out_const, expected_const, atol=1e-5, rtol=1e-5)

        # Distinct per-chunk values blend smoothly across [c0 - blend, c0 + blend) instead of jumping at t=20.
        seen_t = []

        class StepUpscaler(nn.Module):
            def forward(self, x, h, w):
                val = float(len(seen_t))
                seen_t.append(int(x.shape[2]))
                return torch.full((x.shape[0], x.shape[1], x.shape[2], h, w), val, dtype=torch.float32)

        out_step = latent_upscaler.upscale(StepUpscaler(), inp, 4, 4, force_chunked=True)
        self.assertEqual(seen_t, [26, 32, 12])
        unnorm = (out_step - mean) / std
        profile = unnorm[0, 0, :, 0, 0]
        # Blend region across boundary t=20 is [18, 22): strictly monotonic transition from 0.0 -> 1.0.
        self.assertAlmostEqual(float(profile[17]), 0.0, places=5)
        self.assertAlmostEqual(float(profile[22]), 1.0, places=5)
        self.assertTrue(bool((profile[18:22] > 0.0).all() and (profile[18:22] < 1.0).all()))
        self.assertTrue(bool((profile[19:22] > profile[18:21]).all()))
        # Max single-frame step inside the blend is strictly smaller than the hard step jump (1.0).
        self.assertLess(float((profile[18:23] - profile[17:22]).abs().max()), 0.6)

    def test_detail_cache_cap_apply_lora_to_unet_and_filebacked_upscaler(self):
        from forge_h3 import detail
        from forge_h3.native import filebacked, latent_upscaler

        # 1. _lora_patches_cache stays capped at 1 entry.
        backend_mod = types.ModuleType("backend")
        patcher_mod = types.ModuleType("backend.patcher")
        lora_mod = types.ModuleType("backend.patcher.lora")
        base_mod = types.ModuleType("backend.patcher.base")
        utils_mod = types.ModuleType("backend.utils")
        mm_mod = types.ModuleType("backend.memory_management")

        lora_mod.load_lora = lambda converted, _km: ({"p": converted["k"]}, [])
        utils_mod.load_torch_file = lambda path: {"k": torch.tensor([len(str(path))])}
        backend_mod.patcher = patcher_mod
        patcher_mod.lora = lora_mod
        patcher_mod.base = base_mod
        backend_mod.utils = utils_mod
        backend_mod.memory_management = mm_mod

        stubs = {
            "backend": backend_mod,
            "backend.patcher": patcher_mod,
            "backend.patcher.lora": lora_mod,
            "backend.patcher.base": base_mod,
            "backend.utils": utils_mod,
            "backend.memory_management": mm_mod,
        }
        detail.clear_lora_cache()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                p1 = Path(tmp) / "a.safetensors"
                p2 = Path(tmp) / "b.safetensors"
                p1.write_bytes(b"aaaa")
                p2.write_bytes(b"bbbbbbbb")
                with patch.dict(sys.modules, stubs), patch.object(detail, "convert_lora", side_effect=lambda sd: (sd, {})):
                    detail.lora_patches(str(p1))
                    self.assertEqual(len(detail._lora_patches_cache), 1)
                    detail.lora_patches(str(p2))
                    self.assertEqual(len(detail._lora_patches_cache), 1)

                    # 2. apply_lora_to_unet clones once and returns (patched_unet, count).
                    class FakeUnet:
                        def __init__(self):
                            self.clones = 0
                            self.added = []

                        def clone(self):
                            self.clones += 1
                            copy_u = FakeUnet()
                            copy_u.added = list(self.added)
                            return copy_u

                        def add_patches(self, filename, patches, strength_patch, online_mode):
                            self.added.append((filename, patches, strength_patch, online_mode))
                            return ["w1", "w2"]

                    base_unet = FakeUnet()
                    patched, count = detail.apply_lora_to_unet(base_unet, str(p2))
                    self.assertIsNot(patched, base_unet)
                    self.assertEqual(base_unet.clones, 1)
                    self.assertEqual(count, 2)
                    self.assertEqual(len(patched.added), 1)
                    self.assertEqual(len(base_unet.added), 0)
        finally:
            detail.clear_lora_cache()

        # 3. _upscaler_model applies filebacked.keep_file_backed so CPU offload restores original file views.
        tiny = latent_upscaler.LatentUpscaler3D(channels=32, blocks=1).to(torch.bfloat16).eval()
        sd = {k: v.detach().clone() for k, v in tiny.state_dict().items()}
        orig_ptr = sd["conv_in.weight"].untyped_storage().data_ptr()

        class FakeModelPatcher:
            def __init__(self, model, load_device, offload_device):
                self.model = model
                self.load_device = load_device
                self.offload_device = offload_device

        utils_mod.load_torch_file = lambda _p: sd
        base_mod.ModelPatcher = FakeModelPatcher
        mm_mod.get_torch_device = lambda: torch.device("cpu")
        mm_mod.unet_offload_device = lambda: torch.device("cpu")
        mm_mod.should_use_bf16 = lambda *_a, **_k: True

        detail._upscaler.clear()
        try:
            with patch.dict(sys.modules, stubs), patch.object(
                filebacked, "keep_file_backed", wraps=filebacked.keep_file_backed
            ) as spy_kfb:
                patcher = detail._upscaler_model("fake_upscaler.safetensors")
            spy_kfb.assert_called_once()
            # Move to meta (stand-in for GPU) and back to CPU -> original file-backed storage pointer restored!
            patcher.model.to("meta")
            patcher.model.to("cpu")
            self.assertEqual(patcher.model.conv_in.weight.untyped_storage().data_ptr(), orig_ptr)
        finally:
            detail._upscaler.clear()


class TemporalDesmearPerfTests(unittest.TestCase):
    def test_disjoint_burst_grouping_skips_calm_middle_and_caps_mem_req_with_oom_retry(self):
        from forge_h3 import temporal_desmear as td
        from forge_h3.native import oom_recovery, temporal_upscaler

        # Disjoint bursts at block 0 and block 7 (8 blocks total -> 37 tokens, 124 frames).
        dils = [2, 1, 1, 1, 1, 1, 1, 2]
        self.assertEqual(td._group_dilation_runs(dils, 2), [(0, 1, [0]), (6, 7, [7])])
        # Overlapping-halo bursts at 0 and 2 merge, while disjoint burst at 6 stays separate.
        self.assertEqual(td._group_dilation_runs([2, 1, 2, 1, 1, 1, 2], 2), [(0, 3, [0, 2]), (5, 6, [6])])

        # Verify TemporalLatentUpscaler.memory_required caps t_max to 40 when expand_temporal chunks.
        with torch.device("meta"):
            full_model = temporal_upscaler.TemporalLatentUpscaler(channels=512, in_blocks=1, out_blocks=1)
        mem_40 = full_model.memory_required((1, 24, 20, 48, 80), 40, torch.bfloat16)
        mem_200 = full_model.memory_required((1, 24, 20, 48, 80), 200, torch.bfloat16)
        self.assertEqual(mem_200, mem_40)
        # Small spatial grid (below 110_000 voxels) stays uncapped because expand_temporal does not chunk.
        mem_small_40 = full_model.memory_required((1, 24, 20, 8, 8), 40, torch.bfloat16)
        mem_small_200 = full_model.memory_required((1, 24, 20, 8, 8), 200, torch.bfloat16)
        self.assertGreater(mem_small_200, mem_small_40)

        # End-to-end expand_blocks with disjoint bursts: calm blocks 2..5 never expanded, mem_req uses max sub-run,
        # and simulated CUDA OOM retries via oom_recovery.run_vae_decode!
        video = torch.arange(37, dtype=torch.float32).view(1, 1, 37, 1, 1).expand(1, 24, 37, 4, 4).clone()
        world_len = (37 - 2) // 5 * td.LEGAL_STEP + 5

        class FakeTemporalModel:
            native_4x = True

            def __init__(self):
                self.conv_in = types.SimpleNamespace(weight=torch.zeros(1))
                self.mem_calls = []

            def memory_required(self, shape, out_t, dtype=torch.bfloat16):
                self.mem_calls.append((shape[2], out_t))
                return int(shape[2] + out_t) * 1024

        fake_model = FakeTemporalModel()
        fake_patcher = types.SimpleNamespace(load_device=torch.device("cpu"))
        load_reqs = []
        unload_calls = []
        seen_sub_spans = []
        attempts = 0

        def fake_expand_temporal(_model, sub_src, *, ratio, source_times, target_times, t_embed_max=None):
            nonlocal attempts
            seen_sub_spans.append((int(sub_src.shape[2]), len(target_times), float(sub_src[0, 0, 0, 0, 0])))
            if attempts == 0:
                attempts += 1
                raise RuntimeError("CUDA out of memory")
            return torch.full((1, 24, len(target_times), 4, 4), float(sub_src[0, 0, 0, 0, 0]) + 100.0)

        backend_mod = types.ModuleType("backend")
        mm_mod = types.ModuleType("backend.memory_management")
        mm_mod.load_models_gpu = lambda models, memory_required=0: load_reqs.append(memory_required)
        mm_mod.unload_all_models = lambda: unload_calls.append(True)
        backend_mod.memory_management = mm_mod

        oom_recovery.reset()
        with (
            patch.dict(sys.modules, {"backend": backend_mod, "backend.memory_management": mm_mod}),
            patch.object(td, "_load_model_patcher", return_value=(fake_patcher, fake_model, torch.bfloat16)),
            patch.object(temporal_upscaler, "expand_temporal", side_effect=fake_expand_temporal),
        ):
            out = td.expand_blocks(video, dils, world_len, "fake.safetensors")

        # Expected total tokens from build_block_holds(124, [2,1,1,1,1,1,1,2]) -> 47 tokens.
        holds = td.build_block_holds(world_len, dils)
        expected_t = (sum(holds) - 5) // 17 * 5 + 2
        self.assertEqual(tuple(out.shape), (1, 24, expected_t, 4, 4))
        # OOM happened on first attempt and recovered cleanly on second attempt.
        self.assertEqual(len(unload_calls), 1)
        self.assertEqual(len(load_reqs), 2)
        self.assertEqual(oom_recovery.snapshot()["recoveries"], 1)
        # Only the two small sub-runs (12 tok starting at 0, and 7 tok starting at 30) were expanded — never all 37!
        self.assertEqual(fake_model.mem_calls, [(12, 27), (7, 17)])
        self.assertEqual(load_reqs[0], (12 + 27) * 1024)
        self.assertTrue(all(span[0] <= 12 for span in seen_sub_spans), seen_sub_spans)
        # Calm middle tokens (blocks 1..6 -> original tokens 5..34) stayed untouched.
        self.assertTrue(torch.equal(out[:, :, 10:40], video[:, :, 5:35]))
        # Burst blocks got values from their respective sub-runs (run 0 started at tok 0 -> 100.0; run 1 started at tok 30 -> 130.0).
        self.assertTrue((out[:, :, :10] == 100.0).all())
        self.assertTrue((out[:, :, 40:] == 130.0).all())

    def test_load_model_patcher_cache_cap_and_filebacked(self):
        from safetensors.torch import save_file

        from forge_h3 import temporal_desmear as td
        from forge_h3.native import filebacked, temporal_upscaler

        self.assertEqual(td._MAX_CACHED, 1)

        small = temporal_upscaler.TemporalLatentUpscaler(channels=32, in_blocks=1, out_blocks=1).to(torch.bfloat16)
        backend_mod = types.ModuleType("backend")
        patcher_mod = types.ModuleType("backend.patcher")
        base_mod = types.ModuleType("backend.patcher.base")
        mm_mod = types.ModuleType("backend.memory_management")

        class FakeModelPatcher:
            def __init__(self, model, load_device, offload_device):
                self.model = model
                self.load_device = load_device
                self.offload_device = offload_device

        base_mod.ModelPatcher = FakeModelPatcher
        mm_mod.get_torch_device = lambda: torch.device("cpu")
        mm_mod.unet_offload_device = lambda: torch.device("cpu")
        backend_mod.patcher = patcher_mod
        patcher_mod.base = base_mod
        backend_mod.memory_management = mm_mod
        stubs = {
            "backend": backend_mod,
            "backend.patcher": patcher_mod,
            "backend.patcher.base": base_mod,
            "backend.memory_management": mm_mod,
        }

        td._PATCHER_CACHE.clear()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                p1 = Path(tmp) / "m1.safetensors"
                p2 = Path(tmp) / "m2.safetensors"
                save_file(small.state_dict(), str(p1))
                save_file(small.state_dict(), str(p2))
                with patch.dict(sys.modules, stubs), patch.object(
                    filebacked, "keep_file_backed", wraps=filebacked.keep_file_backed
                ) as spy_kfb:
                    _patcher1, model1, _ = td._load_model_patcher(str(p1))
                    orig_ptr = model1.conv_in.weight.untyped_storage().data_ptr()
                    model1.to("meta")
                    model1.to("cpu")
                    self.assertEqual(model1.conv_in.weight.untyped_storage().data_ptr(), orig_ptr)
                    self.assertEqual(len(td._PATCHER_CACHE), 1)
                    td._load_model_patcher(str(p2))
                    self.assertEqual(len(td._PATCHER_CACHE), 1)
                    self.assertEqual(spy_kfb.call_count, 2)
        finally:
            td._PATCHER_CACHE.clear()


if __name__ == "__main__":
    unittest.main()
