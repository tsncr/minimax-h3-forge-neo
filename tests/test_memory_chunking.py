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

    def test_reserve_video_uses_cfg_aware_batch_and_4d_shape(self):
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

        seen_shapes = []
        recorded = []

        class FakeUnet:
            def __init__(self):
                def _mem(shape):
                    seen_shapes.append(list(shape))
                    return shape[0] * 100

                self.model = types.SimpleNamespace(memory_required=_mem)

            def clone(self):
                return self

            def add_extra_preserved_memory_during_sampling(self, nbytes):
                recorded.append(nbytes)

        shapes = types.SimpleNamespace(
            video=(1, 24, 37, 72, 104),
            audio=(1, 32, 2, 207),
            video_size=24 * 37 * 72 * 104,
        )
        packed = shapes.video_size + 32 * 2 * 207
        gen = types.SimpleNamespace(
            shapes=shapes, keyframes=[], refs=[], vision_spans=[], sparse=None, veda=object()
        )
        engine = types.SimpleNamespace(generation=gen, forge_objects=types.SimpleNamespace(unet=FakeUnet()))
        fake_engine_mod = types.ModuleType("forge_h3.native.engine")
        fake_engine_mod.video_sampling_memory = lambda _gen, *, attention_mode="default": 5000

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
            integration._reserve_video(types.SimpleNamespace(sd_model=engine, cfg_scale=1.0))
            self.assertEqual(seen_shapes, [[1, 1, 1, packed]])
            self.assertEqual(recorded, [4900])

            seen_shapes.clear()
            recorded.clear()
            integration._reserve_video(types.SimpleNamespace(sd_model=engine, cfg_scale=4.0))
            self.assertEqual(seen_shapes, [[2, 1, 1, packed]])
            self.assertEqual(recorded, [4800])

    @unittest.skipIf(torch is None, "needs torch")
    def test_memory_usage_factor_stays_below_video_sampling_memory(self):
        import forge_stubs

        stubs = forge_stubs.engine_modules()
        stubs.setdefault("comfy_kitchen", types.ModuleType("comfy_kitchen"))
        sys.modules.pop("forge_h3.native.model", None)
        sys.modules.pop("forge_h3.native.engine", None)
        with patch.dict(sys.modules, stubs):
            from forge_h3.native import engine, model

            self.assertEqual(model.MiniMaxH3.memory_usage_factor, 0.008)
            shapes = types.SimpleNamespace(
                video=(1, 24, 37, 72, 104),
                audio=(1, 32, 2, 207),
                video_size=24 * 37 * 72 * 104,
            )
            packed = shapes.video_size + 32 * 2 * 207
            gen = types.SimpleNamespace(shapes=shapes, keyframes=[], refs=[], vision_spans=[])
            for mode in ("veda", "sparse", "dense"):
                target = engine.video_sampling_memory(gen, attention_mode=mode)
                for batch in (1, 2):
                    baseline = batch * packed * 2 * 0.02 * model.MiniMaxH3.memory_usage_factor * 1024 * 1024
                    self.assertLess(baseline, target, f"{mode} batch={batch}")

            # 1920x1152 x 107f (32 lat, 72x120 spatial) with Veda targets ~5.3 GiB (~1 GiB headroom on 24 GB).
            shapes_2k = types.SimpleNamespace(
                video=(1, 24, 32, 72, 120),
                audio=(1, 32, 2, 178),
                video_size=24 * 32 * 72 * 120,
            )
            gen_2k = types.SimpleNamespace(shapes=shapes_2k, keyframes=[], refs=[], vision_spans=[])
            mem_2k_veda = engine.video_sampling_memory(gen_2k, attention_mode="veda")
            self.assertGreaterEqual(mem_2k_veda, int(5.0 * 1024**3))
            self.assertLess(mem_2k_veda, int(6.0 * 1024**3))

            # 2048x1152 x 73f (22 lat, 72x128 spatial) with Veda targets ~4.2 GiB so 15.3 GB DiT fits on 24 GB.
            shapes_2048 = types.SimpleNamespace(
                video=(1, 24, 22, 72, 128),
                audio=(1, 32, 2, 122),
                video_size=24 * 22 * 72 * 128,
            )
            gen_2048 = types.SimpleNamespace(shapes=shapes_2048, keyframes=[], refs=[], vision_spans=[])
            mem_2048_veda = engine.video_sampling_memory(gen_2048, attention_mode="veda")
            self.assertGreaterEqual(mem_2048_veda, int(4.0 * 1024**3))
            self.assertLess(mem_2048_veda, int(4.5 * 1024**3))
            shapes_960 = types.SimpleNamespace(video=(1, 24, 22, 36, 60))
            mem_960 = engine.video_decode_memory(shapes_960)
            mem_2k = engine.video_decode_memory(shapes_2k)
            self.assertGreater(mem_960, int(2.0 * 1024**3))
            self.assertGreater(mem_2k, mem_960)
            self.assertGreater(mem_2k, int(3.0 * 1024**3))


@unittest.skipIf(torch is None, "needs torch")
class AudioVaeOffloadTests(unittest.TestCase):
    def _load_audio_vae(self):
        fake_ck = types.ModuleType("comfy_kitchen")
        with patch.dict(sys.modules, {"comfy_kitchen": fake_ck}):
            from forge_h3.native import audio_vae

            return audio_vae

    def test_offloadable_conv_transpose_casts_when_mismatched(self):
        audio_vae = self._load_audio_vae()
        torch.manual_seed(0)
        conv = audio_vae.OffloadableConvTranspose1d(16, 8, kernel_size=4, stride=2, padding=1)
        reference = audio_vae.OffloadableConvTranspose1d(16, 8, kernel_size=4, stride=2, padding=1)
        reference.load_state_dict(conv.state_dict())
        reference.double()
        self.assertEqual((conv.weight_function, conv.bias_function), ([], []))
        x = torch.randn(2, 16, 12, dtype=torch.float64)
        for manual_cast in (False, True):
            conv.parameters_manual_cast = manual_cast
            with torch.inference_mode():
                torch.testing.assert_close(conv(x), reference(x))
        self.assertEqual(conv.weight.dtype, torch.float32)

    def test_bigvgan_ups_offloadable_and_state_dict_matches_header(self):
        import gzip
        import json
        from pathlib import Path

        audio_vae = self._load_audio_vae()
        with torch.device("meta"):
            model = audio_vae.MiniMaxH3AudioVAE()
        self.assertGreater(len(model.decoder.ups), 0)
        for stage in model.decoder.ups:
            for layer in stage:
                self.assertIsInstance(layer, audio_vae.OffloadableConvTranspose1d)
                self.assertEqual((layer.weight_function, layer.bias_function), ([], []))
                self.assertFalse(layer.parameters_manual_cast)

        headers_path = Path(__file__).with_name("fixtures") / "h3_headers.json.gz"
        with gzip.open(headers_path, "rt", encoding="utf-8") as f:
            header = json.load(f)["minimax_h3_audio_vae_fp32"]
        file_keys = {k for k in header if k != "__metadata__"}
        model_keys = set(model.state_dict().keys())
        self.assertEqual(sorted(model_keys - file_keys), [])
        self.assertEqual(sorted(file_keys - model_keys), [])


if __name__ == "__main__":
    unittest.main()
