"""Unit tests for chunked MLP/QKV/out_proj/FinalLayer, half.mlp chunking, and _reserve_video."""

import sys
import types
import unittest
from unittest.mock import patch

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "needs torch")
class MemoryChunkingTests(unittest.TestCase):
    def _load_dit(self):
        # Ensure native.kernels can import even without comfy_kitchen
        fake_ck = types.ModuleType("comfy_kitchen")
        with patch.dict(sys.modules, {"comfy_kitchen": fake_ck}):
            from forge_h3.native import dit, half

            return dit, half

    def test_chunked_linear_matches_direct(self):
        dit, _ = self._load_dit()
        torch.manual_seed(0)
        layer = nn.Linear(16, 24, bias=True)
        x = torch.randn(37, 16)
        direct = layer(x)
        chunked = dit.chunked_linear(layer, x, chunk=8)
        self.assertTrue(torch.allclose(direct, chunked, atol=1e-6))

    def test_mlp_forward_chunked_matches_unchunked(self):
        dit, _ = self._load_dit()
        torch.manual_seed(1)
        mlp = dit.MLP(hidden=16, ffn=24)
        x = torch.randn(35, 16)
        with patch.object(dit, "MLP_CHUNK", 100):
            expected = mlp(x)
        with patch.object(dit, "MLP_CHUNK", 8):
            actual = mlp(x)
        self.assertTrue(torch.allclose(expected, actual, atol=1e-6))

    def test_attention_project_qkv_and_out_chunked_match(self):
        dit, _ = self._load_dit()
        torch.manual_seed(2)
        attn = dit.Attention(hidden=32, heads=4, head_dim=8, eps=1e-5)
        x = torch.randn(29, 32)
        with patch.object(dit, "PROJ_CHUNK", 100):
            q1, k1, v1 = attn._project_qkv(x)
            out1 = attn(x)
        with patch.object(dit, "PROJ_CHUNK", 7):
            q2, k2, v2 = attn._project_qkv(x)
            out2 = attn(x)
        self.assertTrue(torch.allclose(q1, q2, atol=1e-6))
        self.assertTrue(torch.allclose(k1, k2, atol=1e-6))
        self.assertTrue(torch.allclose(v1, v2, atol=1e-6))
        self.assertTrue(torch.allclose(out1, out2, atol=1e-5))

    def test_final_layer_chunked_scalar_and_per_token_row(self):
        dit, _ = self._load_dit()
        torch.manual_seed(3)
        fl = dit.FinalLayer(hidden=16, t_dim=8, video_dim=12, audio_dim=6, eps=1e-5, pdd_steps=1)
        x = torch.randn(40, 16)
        t_emb = torch.randn(2, 8)
        video_seg_scalar = (5, 30, 0)
        audio_seg = (0, 5, 1)
        row_tensor = torch.randint(0, 2, (25,))
        video_seg_tensor = (5, 30, row_tensor)
        with patch.object(dit, "PROJ_CHUNK", 100):
            vs1, as1 = fl(x, t_emb, video_seg_scalar, audio_seg, 0.5, None, (12.0, 3.0))
            vt1, at1 = fl(x, t_emb, video_seg_tensor, audio_seg, 0.5, None, (12.0, 3.0))
        with patch.object(dit, "PROJ_CHUNK", 6):
            vs2, as2 = fl(x, t_emb, video_seg_scalar, audio_seg, 0.5, None, (12.0, 3.0))
            vt2, at2 = fl(x, t_emb, video_seg_tensor, audio_seg, 0.5, None, (12.0, 3.0))
        self.assertTrue(torch.allclose(vs1, vs2, atol=1e-5))
        self.assertTrue(torch.allclose(as1, as2, atol=1e-5))
        self.assertTrue(torch.allclose(vt1, vt2, atol=1e-5))
        self.assertTrue(torch.allclose(at1, at2, atol=1e-5))

    def test_final_layer_chunked_pdd_bank(self):
        dit, _ = self._load_dit()
        torch.manual_seed(4)
        fl = dit.FinalLayer(hidden=16, t_dim=8, video_dim=12, audio_dim=6, eps=1e-5, pdd_steps=2)
        x = torch.randn(30, 16)
        t_emb = torch.randn(2, 8)
        sigmas = torch.tensor([1.0, 0.5, 0.0])
        video_seg = (4, 29, torch.randint(0, 2, (25,)))
        audio_seg = (0, 4, 1)
        with patch.object(dit, "PROJ_CHUNK", 100):
            v1, a1 = fl(x, t_emb, video_seg, audio_seg, 1.0, sigmas, (12.0, 3.0))
        with patch.object(dit, "PROJ_CHUNK", 7):
            v2, a2 = fl(x, t_emb, video_seg, audio_seg, 1.0, sigmas, (12.0, 3.0))
        self.assertTrue(torch.allclose(v1, v2, atol=1e-5))
        self.assertTrue(torch.allclose(a1, a2, atol=1e-5))

    def test_half_mlp_chunking_matches_unchunked(self):
        dit, half = self._load_dit()
        torch.manual_seed(5)
        mlp = dit.MLP(hidden=16, ffn=24).to(torch.float16)
        x = torch.randn(25, 16)
        guard = half.Guard(wide=False)
        with torch.no_grad():
            with patch.object(half, "WIDE_ROWS", 100):
                expected = half.mlp(mlp, x, guard)
            with patch.object(half, "WIDE_ROWS", 6):
                actual = half.mlp(mlp, x, guard)
        self.assertTrue(torch.allclose(expected, actual, atol=1e-4))


class ReserveVideoTests(unittest.TestCase):
    def test_reserve_video_subtracts_baseline_and_does_not_double_count(self):
        from forge_h3 import integration

        fake_backend = types.ModuleType("backend")
        fake_mm = types.ModuleType("backend.memory_management")
        fake_mm.dtype_size = lambda _d: 2
        fake_mm.should_use_fp16 = lambda _d: True
        fake_mm.vae_device = lambda: "cpu"
        fake_args_mod = types.ModuleType("backend.args")
        fake_args_mod.args = types.SimpleNamespace(fp32_vae=False)
        fake_backend.memory_management = fake_mm
        fake_backend.args = fake_args_mod
        fake_quant = types.ModuleType("backend.quant_ops")
        fake_quant.ck = types.SimpleNamespace()
        fake_modules = types.ModuleType("modules")
        fake_modules.shared = types.SimpleNamespace(batch_cond_uncond=True)
        fake_modules.paths_internal = types.SimpleNamespace(models_path="/tmp")

        recorded = []

        class FakeUnet:
            def __init__(self, base_mem):
                self.model = types.SimpleNamespace(memory_required=lambda _shape: base_mem)

            def clone(self):
                return self

            def add_extra_preserved_memory_during_sampling(self, nbytes):
                recorded.append(nbytes)

        shapes = types.SimpleNamespace(
            video=(1, 24, 37, 40, 68),
            audio=(1, 32, 2, 207),
            video_size=24 * 37 * 40 * 68,
        )
        gen = types.SimpleNamespace(
            shapes=shapes, keyframes=[], refs=[], vision_spans=[], sparse=object(), veda=None
        )
        engine = types.SimpleNamespace(generation=gen, forge_objects=types.SimpleNamespace(unet=FakeUnet(1024)))
        p = types.SimpleNamespace(sd_model=engine)
        fake_engine_mod = types.ModuleType("forge_h3.native.engine")

        def _fake_video_mem(generation, *, attention_mode="default"):
            return 1024 + 5000 if attention_mode == "sparse" else 1024 + 9000

        fake_engine_mod.video_sampling_memory = _fake_video_mem
        with patch.dict(
            sys.modules,
            {
                "forge_h3.native.engine": fake_engine_mod,
                "backend": fake_backend,
                "backend.memory_management": fake_mm,
                "backend.args": fake_args_mod,
                "backend.quant_ops": fake_quant,
                "modules": fake_modules,
            },
        ):
            expected_sparse = _fake_video_mem(gen, attention_mode="sparse")
            integration._reserve_video(p)
            self.assertEqual(recorded, [expected_sparse - 1024])

            # When baseline exceeds target, reserve nothing extra (no double-count).
            recorded.clear()
            engine.forge_objects.unet = FakeUnet(expected_sparse + 10_000)
            integration._reserve_video(p)
            self.assertEqual(recorded, [])

    def test_reserve_video_early_returns_without_forge_objects(self):
        from forge_h3 import integration

        p = types.SimpleNamespace(sd_model=types.SimpleNamespace(generation=None))
        integration._reserve_video(p)


if __name__ == "__main__":
    unittest.main()
