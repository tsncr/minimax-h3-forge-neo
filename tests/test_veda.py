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
        fake_ck = types.ModuleType("comfy_kitchen")
        with patch.dict(sys.modules, {"comfy_kitchen": fake_ck}):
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


if __name__ == "__main__":
    unittest.main()
