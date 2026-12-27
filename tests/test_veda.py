"""Unit and CPU integration tests for Veda sparse attention and Forge bridge."""

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "needs torch")
class VedaLayoutAndRunnerTests(unittest.TestCase):
    def _load_veda(self):
        if "comfy_kitchen" not in sys.modules:
            sys.modules["comfy_kitchen"] = types.ModuleType("comfy_kitchen")
        from forge_h3.native import dit, layout
        from forge_h3.native.veda import bridge
        from forge_h3.native.veda import settings as veda_settings
        from forge_h3.native.veda.backends import base as backend_base
        from forge_h3.native.veda.core import bundle as veda_bundle
        from forge_h3.native.veda.core import (
            h3_layout,
            reference,
            selection,
            tiling,
        )
        from forge_h3.native.veda.core import plans as veda_plans

        return (dit, layout, bridge, veda_settings, backend_base, veda_bundle, h3_layout, veda_plans, reference, selection, tiling)

    def test_h3_layout_describe_matches_packed_layout_variants(self):
        _, layout, _, _, _, _, h3_layout, _, _, _, _ = self._load_veda()
        # T2VA
        t2va = layout.PackedLayout(text_len=32, latent_t=7, latent_h=8, latent_w=12, audio_t=16)
        spec = h3_layout.describe(t2va)
        self.assertEqual(spec.target.grid, (7, 4, 6))
        self.assertEqual(spec.references, ())
        self.assertEqual(spec.seq_len, t2va.seq_len)

        # FL2VA with keyframes
        kfs = [
            {"resolved_frame_index": 0, "latent": torch.zeros(1, 24, 1, 8, 12)},
            {"resolved_frame_index": 21, "latent": torch.zeros(1, 24, 1, 8, 12)},
        ]
        fl2va = layout.PackedLayout(text_len=24, latent_t=7, latent_h=8, latent_w=12, audio_t=16, keyframes=kfs)
        spec_fl = h3_layout.describe(fl2va)
        self.assertEqual(spec_fl.target.grid, (7, 4, 6))
        self.assertEqual(len(spec_fl.references), 2)
        self.assertEqual(spec_fl.references[0].kind, "cond")
        self.assertEqual(spec_fl.references[0].grid, (1, 4, 6))

        # Ref2VA with image + audio ref
        refs = [
            {"kind": "image", "latent_h": 6, "latent_w": 8, "latent": torch.zeros(1, 24, 1, 6, 8)},
            {"kind": "audio", "ref_audio_t": 10, "audio_latent": torch.zeros(1, 32, 2, 10)},
        ]
        ref2va = layout.PackedLayout(text_len=20, latent_t=7, latent_h=8, latent_w=12, audio_t=16, refs=refs)
        spec_ref = h3_layout.describe(ref2va)
        self.assertEqual(spec_ref.target.grid, (7, 4, 6))
        self.assertEqual(len(spec_ref.references), 1)
        self.assertEqual(spec_ref.references[0].kind, "ref_img")
        self.assertEqual(spec_ref.references[0].grid, (1, 3, 4))

    def test_veda_runner_cpu_attention_priority_and_dense_overrides(self):
        (dit, layout, bridge, veda_settings, backend_base, veda_bundle, _h3_layout, veda_plans, reference, selection, tiling) = self._load_veda()

        class RefBackend(backend_base.Backend):
            name = "ref-cpu"
            display = "Ref CPU"
            dtypes = (torch.float32, torch.bfloat16)
            tolerance = 1e-4

            def attend(self, q, k, v, block_mask, tile_layout):
                return reference.block_sparse_attention(q, k, v, block_mask, tile_layout)

        heads, head_dim = 2, 128
        num_layers = 2
        shape = tiling.TileShape(4, 4, 8)
        plan = veda_plans.TilePlan(
            name="test",
            grid=(5, 4, 4),
            shapes=[shape],
            head_shape=[[0] * heads for _ in range(num_layers)],
        )
        bundle = veda_bundle.PredictorBundle(
            path="fake.safetensors",
            num_layers=num_layers,
            num_heads=heads,
            head_dim=head_dim,
            generated=selection.Budget(tiles=2),
            reference=selection.Budget.sparsity(0.0),
            plans=veda_plans.PlanTable([plan]),
            proj_q=[torch.randn(heads, 3 * head_dim, head_dim, dtype=torch.bfloat16) for _ in range(num_layers)],
            proj_k=[torch.randn(heads, 3 * head_dim, head_dim, dtype=torch.bfloat16) for _ in range(num_layers)],
            metadata={"step": "600"},
        )
        settings = veda_settings.VedaSettings(
            generated=selection.Budget(tiles=2),
            reference=selection.Budget.sparsity(0.0),
            dense_layers=frozenset({1}),
            dense_steps=frozenset({0}),
        )
        runner = bridge.VedaRunner(bundle, settings, backend=RefBackend())

        packed = layout.PackedLayout(text_len=16, latent_t=5, latent_h=8, latent_w=8, audio_t=8)
        attn = dit.Attention(hidden=heads * head_dim, heads=heads, head_dim=head_dim, eps=1e-5).to(torch.bfloat16)
        x = torch.randn(packed.seq_len, heads * head_dim, dtype=torch.bfloat16)
        rope = None
        # With rope_freqs=None, Veda is ineligible (falls through cleanly).
        self.assertFalse(runner.eligible(attn, x, rope, {"minimax_h3_layout": packed, "block_index": 0}))

        # Dummy non-None rope_freqs checks eligibility rules with block/step overrides.
        sigmas = torch.tensor([1.0, 0.5, 0.0])
        dummy_rope = torch.zeros(1, packed.seq_len, 1, 1, 2, 2, dtype=torch.bfloat16)
        # Step 0 is in dense_steps -> ineligible
        self.assertFalse(
            runner.eligible(
                attn, x, dummy_rope,
                {"minimax_h3_layout": packed, "block_index": 0, "sigmas": torch.tensor([1.0]), "sample_sigmas": sigmas},
            )
        )
        # Block 1 is in dense_layers -> ineligible
        self.assertFalse(
            runner.eligible(
                attn, x, dummy_rope,
                {"minimax_h3_layout": packed, "block_index": 1, "sigmas": torch.tensor([0.5]), "sample_sigmas": sigmas},
            )
        )
        # Step 1, block 0 -> eligible and runs CPU reference attention
        opts = {"minimax_h3_layout": packed, "block_index": 0, "sigmas": torch.tensor([0.5]), "sample_sigmas": sigmas}
        self.assertTrue(runner.eligible(attn, x, dummy_rope, opts))
        q = torch.randn(packed.seq_len, heads, head_dim, dtype=torch.bfloat16)
        k = torch.randn(packed.seq_len, heads, head_dim, dtype=torch.bfloat16)
        v = torch.randn(packed.seq_len, heads, head_dim, dtype=torch.bfloat16)
        out = runner.attention(q, k, v, opts)
        self.assertEqual(out.shape, (packed.seq_len, heads, head_dim))
        self.assertIn("1 sparse", runner.summary())
        runner.finish()
        self.assertEqual(runner.summary(), "")

    def test_veda_takes_priority_over_sparse_in_attention_forward(self):
        dit, layout, _, _, _, _, _, _, _, _, _ = self._load_veda()
        packed = layout.PackedLayout(text_len=8, latent_t=2, latent_h=4, latent_w=4, audio_t=4)
        attn = dit.Attention(hidden=32, heads=2, head_dim=16, eps=1e-5)
        x = torch.randn(packed.seq_len, 32)
        rope = torch.zeros(1, packed.seq_len, 1, 1, 2, 2)
        called = []

        class FakeVeda:
            def eligible(self, *_a):
                return True

            def attention(self, q, k, v, _opts):
                called.append("veda")
                return v

        class FakeSparse:
            def eligible(self, *_a):
                called.append("sparse_eligible")
                return True

            def attention(self, *_a):
                called.append("sparse")
                return x

        with patch.object(dit.kernels.ck, "rms_rope_split_half_", create=True):
            attn(x, rope_freqs=rope, transformer_options={"minimax_h3_veda": FakeVeda(), "minimax_h3_sparse": FakeSparse()})
        self.assertEqual(called, ["veda"])

    def test_probe_status_and_parse_options(self):
        _, _, bridge, _, _, veda_bundle, _, veda_plans, _, selection, tiling = self._load_veda()
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(bridge.importlib.util, "find_spec", return_value=None):
                ok, msg = bridge.probe_veda_status("fl2va", folder=tmp)
                self.assertFalse(ok)
                self.assertIn("triton", msg)

            with patch.object(bridge.importlib.util, "find_spec", return_value=object()), \
                 patch.object(bridge.torch.cuda, "is_available", return_value=False):
                ok, msg = bridge.probe_veda_status("fl2va", folder=tmp)
                self.assertTrue(ok)
                self.assertIn("auto-download", msg)
                (Path(tmp) / bridge.T2VA_PREDICTOR).write_bytes(b"")
                ok2, msg2 = bridge.probe_veda_status("fl2va", folder=tmp)
                self.assertTrue(ok2)
                self.assertEqual(msg2, "Veda ready")

        plan = veda_plans.TilePlan("test", (5, 4, 4), [tiling.TileShape(4, 4, 8)], [[0]])
        bundle = veda_bundle.PredictorBundle(
            path="p.safetensors", num_layers=1, num_heads=1, head_dim=128,
            generated=selection.Budget.sparsity(90.0), reference=selection.Budget.sparsity(0.0),
            plans=veda_plans.PlanTable([plan]), proj_q=[], proj_k=[], metadata={},
        )
        parsed = bridge.parse_veda_options(
            bridge.VedaOptions(video_sparsity="85%", ref_sparsity="0%", full_steps="0, 2-3", full_layers="1"),
            bundle,
        )
        self.assertEqual(parsed.dense_steps, frozenset({0, 2, 3}))
        self.assertEqual(parsed.dense_layers, frozenset({1}))
        self.assertTrue(parsed.reference.keeps_all)

        parsed_tiles = bridge.parse_veda_options(bridge.VedaOptions(video_sparsity="32"), bundle)
        self.assertEqual(parsed_tiles.generated, selection.Budget(tiles=32.0))
        self.assertIn("32", bridge.SPARSITY_CHOICES)
        self.assertIn("24", bridge.SPARSITY_CHOICES)

    def test_generation_video_tokens_and_small_grid_skip(self):
        _, _, bridge, _, _, _, _, _, _, _, _ = self._load_veda()
        from forge_h3 import integration

        small_gen = types.SimpleNamespace(
            shapes=types.SimpleNamespace(video=(1, 24, 37, 24, 38)),
            veda=None,
            sparse=None,
        )
        full_gen = types.SimpleNamespace(
            shapes=types.SimpleNamespace(video=(1, 24, 37, 40, 64)),
            veda=None,
            sparse=None,
        )
        self.assertEqual(bridge.generation_video_tokens(small_gen), 8436)
        self.assertEqual(bridge.generation_video_tokens(full_gen), 23680)
        self.assertEqual(bridge.generation_video_tokens(types.SimpleNamespace(shapes=None)), 0)

        sentinel = object()
        req = types.SimpleNamespace(output="Video", mode="fl2va")

        # Small grid (608x384x124f = 8436 tok < 16384): Veda skipped cleanly, stays dense.
        p_small = types.SimpleNamespace(
            sd_model=types.SimpleNamespace(generation=small_gen, mode="fl2va"),
            h3_request=req,
            h3_attention_mode=bridge.ATTN_VEDA,
            h3_veda_options=bridge.VedaOptions(),
        )
        with patch.object(bridge, "create_runner", return_value=sentinel) as mock_create:
            integration._set_sparse_attention(p_small)
            mock_create.assert_not_called()
        self.assertIsNone(small_gen.veda)

        # Full grid (1024x640x124f = 23680 tok >= 16384): Veda enabled.
        p_full = types.SimpleNamespace(
            sd_model=types.SimpleNamespace(generation=full_gen, mode="fl2va"),
            h3_request=req,
            h3_attention_mode=bridge.ATTN_VEDA,
            h3_veda_options=bridge.VedaOptions(),
        )
        with patch.object(bridge, "create_runner", return_value=sentinel) as mock_create:
            integration._set_sparse_attention(p_full)
            mock_create.assert_called_once()
        self.assertIs(full_gen.veda, sentinel)

    def test_veda_runner_caches_sample_sigmas_host_list(self):
        _, _, bridge, veda_settings, backend_base, veda_bundle, _, veda_plans, _, selection, tiling = self._load_veda()

        class NoopBackend(backend_base.Backend):
            name = "noop"
            display = "Noop"
            dtypes = (torch.float32,)
            tolerance = 1e-4

            def attend(self, q, _k, _v, _m, _l):
                return q

        plan = veda_plans.TilePlan("test", (5, 4, 4), [tiling.TileShape(4, 4, 8)], [[0]])
        bundle = veda_bundle.PredictorBundle(
            path="fake.safetensors", num_layers=1, num_heads=1, head_dim=128,
            generated=selection.Budget(tiles=2), reference=selection.Budget.sparsity(0.0),
            plans=veda_plans.PlanTable([plan]),
            proj_q=[torch.zeros(1, 384, 128)], proj_k=[torch.zeros(1, 384, 128)], metadata={},
        )
        runner = bridge.VedaRunner(
            bundle,
            veda_settings.VedaSettings(generated=selection.Budget(tiles=2), reference=selection.Budget.sparsity(0.0)),
            backend=NoopBackend(),
        )
        sigmas = torch.tensor([1.0, 0.75, 0.5, 0.0])
        self.assertEqual(runner._resolve_step({"sigmas": torch.tensor([1.0]), "sample_sigmas": sigmas}), 0)
        cached = runner._cached_sigmas_list
        self.assertEqual(cached, [1.0, 0.75, 0.5, 0.0])
        self.assertEqual(runner._resolve_step({"sigmas": torch.tensor([0.75]), "sample_sigmas": sigmas}), 1)
        self.assertIs(runner._cached_sigmas_list, cached)
        self.assertEqual(runner._resolve_step({"sigmas": torch.tensor([0.5]), "sample_sigmas": sigmas}), 2)
        self.assertIs(runner._cached_sigmas_list, cached)
        other = torch.tensor([1.0, 0.5, 0.0])
        self.assertEqual(runner._resolve_step({"sigmas": torch.tensor([0.5]), "sample_sigmas": other}), 1)
        self.assertIsNot(runner._cached_sigmas_list, cached)

    def test_cached_tile_layout_tables_and_predictor_pooling_parity(self):
        _, _, _, _, _, _, _, _, _, _, tiling = self._load_veda()
        from forge_h3.native.veda.core import predictor

        # Reference span (1x8x16 = 128 -> 1 full tile) + target span (5x8x8 = 320 -> partial tiles)
        # plus 70 leading + 40 middle = 110 global tokens (1 partial global tile).
        spans = [
            tiling.TiledSpan(70, (1, 8, 16), tiling.TileShape(1, 8, 16)),
            tiling.TiledSpan(238, (5, 8, 8), tiling.TileShape(4, 4, 8)),
        ]
        seq_len = 238 + 320
        tl = tiling.build_tile_layout(spans, seq_len, "cpu")

        expected_valid_ids = torch.nonzero(tl.kv_ok).view(-1).to(torch.int32)
        expected_global_ids = expected_valid_ids[expected_valid_ids >= tl.n_video_tiles]
        self.assertEqual(tl.n_valid_tiles, int(expected_valid_ids.numel()))
        self.assertTrue(torch.equal(tl.valid_tile_ids, expected_valid_ids))
        self.assertTrue(torch.equal(tl.valid_global_ids, expected_global_ids))

        # valid_key_blocks matches 64-row expansion of valid_count
        offsets = torch.arange(2, dtype=torch.int32) * 64
        expected_vkb = (tl.valid_count[:, None] - offsets).clamp(0, 64).flatten().to(torch.int32)
        self.assertTrue(torch.equal(tl.valid_key_blocks, expected_vkb))

        # partial_valid matches per-partial-video-tile valid slot mask
        expected_pv = (
            torch.arange(tiling.TILE_SIZE)[None, :]
            < tl.valid_count.index_select(0, tl.partial_video_tiles)[:, None]
        )[:, :, None, None]
        self.assertTrue(torch.equal(tl.partial_valid, expected_pv))

        # pool_video_tiles matches reference masked mean/max/min bit-for-bit
        gen = torch.Generator().manual_seed(7)
        x = torch.randn(seq_len, 3, 128, generator=gen, dtype=torch.bfloat16)
        heads = torch.arange(3)
        x_t = tiling.gather_tiles(x, tl, heads)
        got = predictor.pool_video_tiles(x_t, tl)

        tiles = x_t[: tl.n_video_tiles * tiling.TILE_SIZE].view(tl.n_video_tiles, tiling.TILE_SIZE, 3, 128)
        slot_mask = (
            torch.arange(tiling.TILE_SIZE)[None, :] < tl.valid_count[: tl.n_video_tiles, None]
        )[:, :, None, None]
        ref_mean = tiles.sum(dim=1, dtype=torch.float32) / tl.valid_count[: tl.n_video_tiles].clamp(min=1).float()[:, None, None]
        ref_max = tiles.masked_fill(~slot_mask, float("-inf")).amax(dim=1).float()
        ref_min = tiles.masked_fill(~slot_mask, float("inf")).amin(dim=1).float()
        ref = torch.cat([ref_mean, ref_max, ref_min], dim=-1)
        ref = torch.where(tl.kv_ok[: tl.n_video_tiles, None, None], ref, 0.0).permute(1, 0, 2).contiguous()
        self.assertTrue(torch.equal(got, ref))

    def test_sparse_tile_index_list_parity_and_reference_attention(self):
        _, layout_mod, _, _, backend_base, veda_bundle, h3_layout, veda_plans, reference, selection, tiling = self._load_veda()
        from forge_h3.native.veda.core import engine as veda_engine

        # Cover: (1) single block with global tiles + fractional budget,
        # (2) ref + target two blocks with global tiles,
        # (3) zero global tiles, (4) keeps_all, (5) empty tile (~kv_ok).
        cases = [
            (
                "single_block_with_globals",
                [tiling.TiledSpan(32, (5, 8, 8), tiling.TileShape(4, 4, 8))],
                32 + 320 + 40,
                selection.Budget(tiles=2.3),
                selection.Budget.sparsity(0.0),
            ),
            (
                "ref_and_target_with_globals",
                [
                    tiling.TiledSpan(70, (1, 8, 16), tiling.TileShape(1, 8, 16)),
                    tiling.TiledSpan(238, (5, 8, 8), tiling.TileShape(4, 4, 8)),
                ],
                238 + 320,
                selection.Budget(tiles=2.4),
                selection.Budget(tiles=1),
            ),
            (
                "no_global_tiles",
                [tiling.TiledSpan(0, (5, 8, 8), tiling.TileShape(4, 4, 8))],
                320,
                selection.Budget(tiles=2.5),
                selection.Budget.sparsity(0.0),
            ),
            (
                "keeps_all_video",
                [tiling.TiledSpan(16, (4, 8, 8), tiling.TileShape(4, 4, 8))],
                16 + 256 + 16,
                selection.Budget.sparsity(0.0),
                selection.Budget.sparsity(0.0),
            ),
        ]

        gen = torch.Generator().manual_seed(42)
        for name, spans, seq_len, gen_budget, ref_budget in cases:
            with self.subTest(case=name):
                tl = tiling.build_tile_layout(spans, seq_len, "cpu")
                heads = 3
                scores = torch.randn(heads, tl.n_video_tiles, tl.n_video_tiles, generator=gen)
                blocks = selection.column_blocks(tl, gen_budget, ref_budget)
                idx, keep = selection.select(scores.clone(), tl, blocks)

                mask = selection.block_mask(idx, keep, tl) & tl.kv_ok
                ref_index, ref_count = selection.tile_index_list(mask)
                wide_index, wide_count = selection.tile_index_list(mask, widest=tl.n_valid_tiles)
                sp_index, sp_count = selection.sparse_tile_index_list(idx, keep, tl)

                self.assertTrue(torch.equal(sp_count, ref_count))
                self.assertTrue(torch.equal(wide_count, ref_count))
                for h in range(heads):
                    for q_tile in range(tl.n_tiles):
                        c = int(ref_count[h, q_tile].item())
                        self.assertTrue(torch.equal(sp_index[h, q_tile, :c], ref_index[h, q_tile, :c]))
                        self.assertTrue(torch.equal(wide_index[h, q_tile, :c], ref_index[h, q_tile, :c]))

                # Reconstruct dense mask from sparse_tile_index_list and verify exact
                # reference.block_sparse_attention equivalence.
                recon_mask = torch.zeros_like(mask)
                for h in range(heads):
                    for q_tile in range(tl.n_tiles):
                        c = int(sp_count[h, q_tile].item())
                        recon_mask[h, q_tile, sp_index[h, q_tile, :c].long()] = True
                self.assertTrue(torch.equal(recon_mask, mask))

                x = torch.randn(3, seq_len, heads, 128, generator=gen, dtype=torch.bfloat16)
                h_idx = torch.arange(heads)
                q_t, k_t, v_t = (tiling.gather_tiles(t, tl, h_idx) for t in x)
                out_ref = reference.block_sparse_attention(q_t, k_t, v_t, mask, tl)
                out_sp = reference.block_sparse_attention(q_t, k_t, v_t, recon_mask, tl)
                self.assertTrue(torch.equal(out_ref, out_sp))

        # Synthetic layout with an empty video tile (~kv_ok) verifies empty-tile filtering.
        base_tl = tiling.build_tile_layout([tiling.TiledSpan(10, (5, 8, 8), tiling.TileShape(4, 4, 8))], 10 + 320 + 20, "cpu")
        vc = base_tl.valid_count.clone()
        vc[1] = 0
        kv_ok = vc > 0
        empty_tl = tiling.TileLayout(
            perm=base_tl.perm,
            valid_count=vc,
            n_video_tiles=base_tl.n_video_tiles,
            n_ref_tiles=base_tl.n_ref_tiles,
            n_global_tiles=base_tl.n_global_tiles,
            ref_tokens=base_tl.ref_tokens,
            target_tokens=base_tl.target_tokens,
            seq_len=base_tl.seq_len,
            gather_index=base_tl.gather_index,
            scatter_index=base_tl.scatter_index,
            pad_slots=base_tl.pad_slots,
            partial_tiles=base_tl.partial_tiles,
            partial_video_tiles=base_tl.partial_video_tiles,
            kv_ok=kv_ok,
            full_tile=(vc == tiling.TILE_SIZE),
            slot_valid=base_tl.slot_valid,
        )
        scores_e = torch.randn(2, empty_tl.n_video_tiles, empty_tl.n_video_tiles, generator=gen)
        blocks_e = selection.column_blocks(empty_tl, selection.Budget(tiles=2), selection.Budget.sparsity(0.0))
        idx_e, keep_e = selection.select(scores_e.clone(), empty_tl, blocks_e)
        mask_e = selection.block_mask(idx_e, keep_e, empty_tl) & empty_tl.kv_ok
        ref_idx_e, ref_cnt_e = selection.tile_index_list(mask_e)
        sp_idx_e, sp_cnt_e = selection.sparse_tile_index_list(idx_e, keep_e, empty_tl)
        self.assertTrue(torch.equal(sp_cnt_e, ref_cnt_e))
        for h in range(2):
            for q_tile in range(empty_tl.n_tiles):
                c = int(ref_cnt_e[h, q_tile].item())
                self.assertTrue(torch.equal(sp_idx_e[h, q_tile, :c], ref_idx_e[h, q_tile, :c]))

        # End-to-end VedaEngine parity: backend with attend_sparse + v_dtype=float16 vs RefBackend.
        class DenseRefBackend(backend_base.Backend):
            name = "dense-ref"
            display = "Dense Ref"
            dtypes = (torch.bfloat16,)

            def attend(self, q, k, v, block_mask, tl):
                return reference.block_sparse_attention(q, k, v, block_mask, tl)

        class SparseRefBackend(backend_base.Backend):
            name = "sparse-ref"
            display = "Sparse Ref"
            dtypes = (torch.bfloat16,)
            v_dtype = torch.float16

            def __init__(self):
                self.saw_v_fp16 = False
                self.sparse_calls = 0

            def attend(self, q, k, v, block_mask, tl):
                raise AssertionError("VedaEngine should dispatch to attend_sparse when present")

            def attend_sparse(self, q, k, v, idx, keep, tl):
                self.sparse_calls += 1
                self.saw_v_fp16 = v.dtype == torch.float16
                tile_idx, count = selection.sparse_tile_index_list(idx, keep, tl)
                heads_n = q.shape[1]
                mask_rec = torch.zeros(heads_n, tl.n_tiles, tl.n_tiles, dtype=torch.bool, device=q.device)
                for h in range(heads_n):
                    for qt in range(tl.n_tiles):
                        c = int(count[h, qt].item())
                        mask_rec[h, qt, tile_idx[h, qt, :c].long()] = True
                return reference.block_sparse_attention(q, k, v, mask_rec, tl)

        heads, dim = 2, 128
        plan = veda_plans.TilePlan("test", (5, 4, 4), [tiling.TileShape(4, 4, 8)], [[0] * heads])
        bundle = veda_bundle.PredictorBundle(
            path="fake.safetensors", num_layers=1, num_heads=heads, head_dim=dim,
            generated=selection.Budget(tiles=2), reference=selection.Budget.sparsity(0.0),
            plans=veda_plans.PlanTable([plan]),
            proj_q=[torch.randn(heads, 3 * dim, dim, generator=gen, dtype=torch.bfloat16)],
            proj_k=[torch.randn(heads, 3 * dim, dim, generator=gen, dtype=torch.bfloat16)],
            metadata={},
        )
        packed = layout_mod.PackedLayout(text_len=16, latent_t=5, latent_h=8, latent_w=8, audio_t=8)
        spec = h3_layout.describe(packed)
        q = torch.randn(packed.seq_len, heads, dim, generator=gen, dtype=torch.bfloat16)
        k = torch.randn(packed.seq_len, heads, dim, generator=gen, dtype=torch.bfloat16)
        v = torch.randn(packed.seq_len, heads, dim, generator=gen, dtype=torch.bfloat16)

        eng_dense = veda_engine.VedaEngine(bundle, selection.Budget(tiles=2), selection.Budget.sparsity(0.0), DenseRefBackend(), torch.device("cpu"))
        sparse_be = SparseRefBackend()
        eng_sparse = veda_engine.VedaEngine(bundle, selection.Budget(tiles=2), selection.Budget.sparsity(0.0), sparse_be, torch.device("cpu"))

        out_dense = eng_dense.attention(q, k, v, layer=0, spec=spec, plan=plan)
        with patch.object(selection, "block_mask", side_effect=AssertionError("block_mask should be bypassed")):
            out_sparse = eng_sparse.attention(q, k, v, layer=0, spec=spec, plan=plan)

        self.assertGreater(sparse_be.sparse_calls, 0)
        self.assertTrue(sparse_be.saw_v_fp16)
        # v was cast bf16 -> fp16; max error stays well within 1e-3
        self.assertLess((out_dense.float() - out_sparse.float()).abs().max().item(), 1e-3)

    def test_select_avoids_clone_on_single_fp32_block(self):
        _, _, _, _, _, _, _, _, _, selection, tiling = self._load_veda()
        tl = tiling.build_tile_layout([tiling.TiledSpan(16, (5, 8, 8), tiling.TileShape(4, 4, 8))], 16 + 320 + 16, "cpu")
        blocks = selection.column_blocks(tl, selection.Budget(tiles=2), selection.Budget.sparsity(0.0))
        scores = torch.randn(2, tl.n_video_tiles, tl.n_video_tiles, dtype=torch.float32)
        scores_copy = scores.clone()
        idx_ref, keep_ref = selection.select(scores_copy, tl, blocks)
        with patch.object(torch.Tensor, "clone", side_effect=AssertionError("unexpected clone on single fp32 block")):
            idx, keep = selection.select(scores, tl, blocks)
        self.assertTrue(torch.equal(idx, idx_ref))
        self.assertTrue(torch.equal(keep, keep_ref))

    def test_minimax_h3_sigma_avoids_sigmas_sync(self):
        _, _, bridge, veda_settings, backend_base, veda_bundle, _, veda_plans, _, selection, tiling = self._load_veda()

        class NoopBackend(backend_base.Backend):
            name = "noop"
            display = "Noop"
            dtypes = (torch.float32,)

            def attend(self, q, _k, _v, _m, _l):
                return q

        class ForbidSyncTensor:
            """Proxy object whose flatten/item/float would fail if touched."""

            def flatten(self):
                raise AssertionError("sigmas.flatten() should not be called when minimax_h3_sigma is set")

            def __getitem__(self, _idx):
                raise AssertionError("sigmas[0] should not be called when minimax_h3_sigma is set")

        plan = veda_plans.TilePlan("test", (5, 4, 4), [tiling.TileShape(4, 4, 8)], [[0]])
        bundle = veda_bundle.PredictorBundle(
            path="fake.safetensors", num_layers=1, num_heads=1, head_dim=128,
            generated=selection.Budget(tiles=2), reference=selection.Budget.sparsity(0.0),
            plans=veda_plans.PlanTable([plan]),
            proj_q=[torch.zeros(1, 384, 128)], proj_k=[torch.zeros(1, 384, 128)], metadata={},
        )
        runner = bridge.VedaRunner(
            bundle,
            veda_settings.VedaSettings(generated=selection.Budget(tiles=2), reference=selection.Budget.sparsity(0.0)),
            backend=NoopBackend(),
        )
        sample_sigmas = [1.0, 0.75, 0.5, 0.0]
        bad_sigmas = ForbidSyncTensor()

        # With sample_sigmas present, minimax_h3_sigma resolves step without touching sigmas
        self.assertEqual(
            runner._resolve_step({"minimax_h3_sigma": 0.5, "sigmas": bad_sigmas, "sample_sigmas": sample_sigmas}),
            2,
        )
        # Also works when sigmas is a real torch.Tensor whose .item() is forbidden
        real_sigmas = torch.tensor([0.75])
        with patch.object(torch.Tensor, "flatten", side_effect=AssertionError("unexpected flatten/sync on sigmas")):
            self.assertEqual(
                runner._resolve_step({"minimax_h3_sigma": 0.75, "sigmas": real_sigmas, "sample_sigmas": sample_sigmas}),
                1,
            )
        # Block-0 fallback path (no sample_sigmas) also uses minimax_h3_sigma without touching sigmas
        self.assertEqual(
            runner._resolve_step({"minimax_h3_sigma": 1.0, "sigmas": bad_sigmas, "block_index": 0, "minimax_h3_item": 0}),
            0,
        )
        self.assertEqual(
            runner._resolve_step({"minimax_h3_sigma": 0.5, "sigmas": bad_sigmas, "block_index": 0, "minimax_h3_item": 0}),
            1,
        )

    def test_gather_and_scatter_tiles_pytorch_parity_and_cast(self):
        _, _, _, _, _, _, _, _, _, _, tiling = self._load_veda()
        spans = [
            tiling.TiledSpan(24, (1, 8, 16), tiling.TileShape(1, 8, 16)),
            tiling.TiledSpan(170, (5, 8, 8), tiling.TileShape(4, 4, 8)),
        ]
        seq_len = 170 + 320 + 17
        tl = tiling.build_tile_layout(spans, seq_len, "cpu")
        heads_total, dim = 6, 128
        gen = torch.Generator().manual_seed(11)
        # Non-contiguous strides (transposed from [H, S, D])
        x_base = torch.randn(heads_total, seq_len, dim, generator=gen, dtype=torch.bfloat16)
        x = x_base.transpose(0, 1)
        self.assertFalse(x.is_contiguous())

        # Verify gather_tiles with default dtype and fused out_dtype=float16 across head chunks
        out_plus1 = torch.full((seq_len + 1, heads_total, dim), -99.0, dtype=torch.bfloat16)
        out_exact = torch.full((seq_len, heads_total, dim), -99.0, dtype=torch.bfloat16)
        for chunk in (torch.tensor([0, 2, 5]), torch.tensor([1, 3, 4])):
            g_bf16 = tiling.gather_tiles(x, tl, chunk)
            self.assertEqual(g_bf16.dtype, torch.bfloat16)
            self.assertEqual(g_bf16.shape, (tl.num_slots, len(chunk), dim))
            # Padding slots must be exact zeros
            self.assertTrue((g_bf16[tl.pad_slots] == 0).all())
            # Real slots must match x[perm, chunk]
            real = tl.perm >= 0
            self.assertTrue(torch.equal(g_bf16[real], x[tl.perm[real]][:, chunk]))

            # out_dtype=torch.float16 must match g_bf16.to(torch.float16) bit-for-bit
            g_fp16 = tiling.gather_tiles(x, tl, chunk, out_dtype=torch.float16)
            self.assertEqual(g_fp16.dtype, torch.float16)
            self.assertTrue((g_fp16[tl.pad_slots] == 0).all())
            self.assertTrue(torch.equal(g_fp16, g_bf16.to(torch.float16)))

            # Scatter back into both [S + 1, H, D] and [S, H, D]
            tiling.scatter_tiles_(out_plus1, g_bf16, tl, chunk)
            tiling.scatter_tiles_(out_exact, g_bf16, tl, chunk)

        self.assertTrue(torch.equal(out_plus1[:seq_len], x))
        self.assertTrue(torch.equal(out_exact, x))

    def test_stats_streamlined_default_and_chunk_bytes_no_mem_get_info(self):
        _, _, _, _, backend_base, veda_bundle, _, veda_plans, _, selection, tiling = self._load_veda()
        from forge_h3.native.veda.core import engine as veda_engine

        tl = tiling.build_tile_layout([tiling.TiledSpan(16, (5, 8, 8), tiling.TileShape(4, 4, 8))], 16 + 320 + 20, "cpu")
        keep = torch.tensor([[[True, False, True], [True, True, False]]])
        # Expand to [2, n_video_tiles, 3]
        keep = keep[:, :1, :].expand(2, tl.n_video_tiles, 3).contiguous()

        s_default = veda_engine.Stats()
        s_verbose = veda_engine.Stats(verbose=True)
        s_default.add(keep, tl)
        s_verbose.add(keep, tl)

        self.assertAlmostEqual(s_default.kept_fraction(), s_verbose.kept_fraction(), places=6)
        self.assertAlmostEqual(s_default.compute_fraction(), s_verbose.compute_fraction(), places=6)
        self.assertIsNone(s_default.per_row())
        self.assertEqual(s_verbose.per_row(), (2, 2.0, 2))

        # Verify _chunk_bytes on CUDA uses total_memory - memory_reserved, never mem_get_info
        class NoopBackend(backend_base.Backend):
            name = "noop"
            display = "Noop"
            dtypes = (torch.bfloat16,)

            def attend(self, q, _k, _v, _m, _l):
                return q

        plan = veda_plans.TilePlan("test", (5, 4, 4), [tiling.TileShape(4, 4, 8)], [[0]])
        bundle = veda_bundle.PredictorBundle(
            path="fake.safetensors", num_layers=1, num_heads=1, head_dim=128,
            generated=selection.Budget(tiles=2), reference=selection.Budget.sparsity(0.0),
            plans=veda_plans.PlanTable([plan]),
            proj_q=[torch.zeros(1, 384, 128)], proj_k=[torch.zeros(1, 384, 128)], metadata={},
        )
        eng = veda_engine.VedaEngine(bundle, selection.Budget(tiles=2), selection.Budget.sparsity(0.0), NoopBackend(), torch.device("cuda", 0))
        fake_props = types.SimpleNamespace(total_memory=16 * 2**30)
        with (
            patch.object(torch.cuda, "mem_get_info", side_effect=AssertionError("mem_get_info must not be called")),
            patch.object(torch.cuda, "get_device_properties", return_value=fake_props) as mock_props,
            patch.object(torch.cuda, "memory_reserved", return_value=12 * 2**30),
        ):
            cb1 = eng._chunk_bytes()
            cb2 = eng._chunk_bytes()
        # 4 GiB free // 8 = 512 MiB; device properties cached after first call
        self.assertEqual(cb1, 512 * 2**20)
        self.assertEqual(cb2, 512 * 2**20)
        self.assertEqual(eng.chunking["free_bytes"], 4 * 2**30)
        mock_props.assert_called_once()


if __name__ == "__main__":
    unittest.main()
