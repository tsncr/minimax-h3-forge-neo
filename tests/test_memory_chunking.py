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

    def test_stage_cpu_weights_stages_once_and_restores_filebacked_identity(self):
        dit, _ = self._load_dit()
        torch.manual_seed(6)
        layer = nn.Linear(16, 24, bias=True)
        layer.weight_function = []
        layer.bias_function = []
        orig_weight = layer._parameters["weight"]
        orig_bias = layer._parameters["bias"]

        moved_targets = []
        fake_cuda = torch.device("cuda:0")

        class _TrackableParam(nn.Parameter):
            def __new__(cls, data):
                return nn.Parameter.__new__(cls, data, requires_grad=False)

            def to(self, *args, **kwargs):
                moved_targets.append(kwargs.get("device", args[0] if args else None))
                # Return a detached CPU tensor so test runs without a GPU.
                return self.data.clone()

        layer._parameters["weight"] = _TrackableParam(orig_weight.data.clone())
        orig_tracked = layer._parameters["weight"]

        with dit._stage_cpu_weights((layer,), fake_cuda):
            self.assertIsNot(layer._parameters["weight"], orig_tracked)
            self.assertEqual(moved_targets, [fake_cuda])
        # Exact original parameter object is restored (preserves filebacked mmap identity).
        self.assertIs(layer._parameters["weight"], orig_tracked)
        self.assertIs(layer._parameters["bias"], orig_bias)

        # Layers with non-empty weight_function are skipped.
        moved_targets.clear()
        layer.weight_function = [object()]
        with dit._stage_cpu_weights((layer,), fake_cuda):
            self.assertIs(layer._parameters["weight"], orig_tracked)
        self.assertEqual(moved_targets, [])

        # Exception inside body still restores original parameter.
        layer.weight_function = []
        with self.assertRaises(ValueError):
            with dit._stage_cpu_weights((layer,), fake_cuda):
                self.assertIsNot(layer._parameters["weight"], orig_tracked)
                raise ValueError("boom")
        self.assertIs(layer._parameters["weight"], orig_tracked)

    def test_dit_block_fused_norm_mod_matches_reference_and_oom_retry_safe(self):
        dit, half = self._load_dit()
        from forge_h3.native import oom_recovery

        torch.manual_seed(7)
        block = dit.DiTBlock(hidden=16, heads=2, head_dim=8, ffn=24, t_dim=8, eps=1e-5, qk_eps=1e-5)
        x = torch.randn(35, 16)
        t_emb = torch.randn(2, 8)
        # Mix scalar segments and per-token tensor segment.
        mod_segments = [(0, 10, 0), (10, 30, torch.randint(0, 6, (20,))), (30, 35, 2)]

        # Reference unchunked calculation (explicit full-sequence norm + _mod_scale_shift).
        with torch.no_grad():
            s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp = block.adaln_proj(t_emb)
            ref_x = x.clone()
            h1 = dit._mod_scale_shift(block.norm1(ref_x), s_msa, sc_msa, mod_segments)
            with patch.object(dit, "PROJ_CHUNK", 100), patch.object(dit, "MLP_CHUNK", 100):
                attn_ref = block.attn(h1, rope_freqs=None, transformer_options={})
                ref_x = dit._mod_gate(ref_x, g_msa, attn_ref, mod_segments)
                h2 = dit._mod_scale_shift(block.norm2(ref_x), s_mlp, sc_mlp, mod_segments)
                mlp_ref = block.mlp(h2)
                ref_x = dit._mod_gate(ref_x, g_mlp, mlp_ref, mod_segments)

        # Fused chunked forward: norm1 & norm2 run per chunk (5 chunks of <=8 rows for 35 tokens).
        norm1_rows = []
        norm2_rows = []
        orig_n1 = block.norm1.forward
        orig_n2 = block.norm2.forward
        with (
            torch.no_grad(),
            patch.object(dit, "PROJ_CHUNK", 8),
            patch.object(dit, "MLP_CHUNK", 8),
            patch.object(block.norm1, "forward", side_effect=lambda inp: (norm1_rows.append(inp.shape[0]), orig_n1(inp))[1]),
            patch.object(block.norm2, "forward", side_effect=lambda inp: (norm2_rows.append(inp.shape[0]), orig_n2(inp))[1]),
        ):
            fused_out = block(x.clone(), t_emb, mod_segments, None, {})
        self.assertEqual(norm1_rows, [8, 8, 8, 8, 3])
        self.assertEqual(norm2_rows, [8, 8, 8, 8, 3])
        self.assertTrue(torch.allclose(fused_out, ref_x, atol=1e-5))

        # OOM mid-chunk inside qkv_proj and mlp.fc1 must leave x intact and retry to identical output.
        oom_recovery.reset()
        qkv_calls = 0
        fc1_calls = 0
        orig_qkv = block.attn.qkv_proj.forward
        orig_fc1 = block.mlp.fc1.forward

        def flaky_qkv(inp):
            nonlocal qkv_calls
            qkv_calls += 1
            if qkv_calls == 3:
                raise RuntimeError("CUDA out of memory")
            return orig_qkv(inp)

        def flaky_fc1(inp):
            nonlocal fc1_calls
            fc1_calls += 1
            if fc1_calls == 2:
                raise RuntimeError("CUDA out of memory")
            return orig_fc1(inp)

        fake_backend = types.ModuleType("backend")
        fake_mm = types.ModuleType("backend.memory_management")
        fake_mm.current_loaded_models = []
        fake_backend.memory_management = fake_mm
        try:
            with (
                torch.no_grad(),
                patch.dict(sys.modules, {"backend": fake_backend, "backend.memory_management": fake_mm}),
                patch.object(dit, "PROJ_CHUNK", 8),
                patch.object(dit, "MLP_CHUNK", 8),
                patch.object(oom_recovery, "proj_chunk_size", return_value=8),
                patch.object(oom_recovery, "mlp_chunk_size", return_value=8),
                patch.object(block.attn.qkv_proj, "forward", side_effect=flaky_qkv),
                patch.object(block.mlp.fc1, "forward", side_effect=flaky_fc1),
            ):
                retried_out = block(x.clone(), t_emb, mod_segments, None, {"block_index": 1})
            self.assertTrue(torch.allclose(retried_out, ref_x, atol=1e-5))
            self.assertGreater(qkv_calls, 5)
            self.assertGreater(fc1_calls, 5)
        finally:
            oom_recovery.reset()

        # _forward_half (normal and wide) fused chunking matches unchunked half reference.
        half_block = dit.DiTBlock(hidden=16, heads=2, head_dim=8, ffn=24, t_dim=8, eps=1e-5, qk_eps=1e-5)
        for p in half_block.parameters():
            p.data = p.data.to(torch.float16)
        t_emb_h = t_emb.to(torch.float16)
        for wide in (False, True):
            guard_ref = half.Guard(wide=wide)
            guard_fused = half.Guard(wide=wide)
            with torch.no_grad():
                with patch.object(dit, "PROJ_CHUNK", 100), patch.object(dit, "MLP_CHUNK", 100):
                    out_ref = half_block(x.clone(), t_emb_h, mod_segments, None, {half.OPTION: guard_ref})
                with patch.object(dit, "PROJ_CHUNK", 8), patch.object(dit, "MLP_CHUNK", 8):
                    out_chunk = half_block(x.clone(), t_emb_h, mod_segments, None, {half.OPTION: guard_fused})
            self.assertTrue(torch.allclose(out_ref, out_chunk, atol=1e-4), f"wide={wide}")

    def test_rle_mod_segments_and_chunked_mod_gate(self):
        dit, _ = self._load_dit()
        fake_ck = types.ModuleType("comfy_kitchen")
        with patch.dict(sys.modules, {"comfy_kitchen": fake_ck}):
            from forge_h3.native.transformer import MiniMaxH3Model

        layout = types.SimpleNamespace(segments=[(0, 5, "text"), (5, 15, "audio"), (15, 55, "video")])
        seg_t = {"text": 0.5, "audio": 0.5, "video": 0.5}
        t_row = {0.5: 0, 0.9: 1}

        def rows_to_mod_index(rows_t, tag):
            return torch.where(rows_t > 0.7, 1 * 3 + tag, 0 * 3 + tag).long()

        # Continuation-style 2-run video mask and 2-run audio mask -> RLE into scalar segments.
        video_rows_2run = torch.cat([torch.full((12,), 0.9), torch.full((28,), 0.5)])
        audio_rows_2run = torch.cat([torch.full((4,), 0.9), torch.full((6,), 0.5)])
        segs = MiniMaxH3Model._mod_segments(layout, seg_t, t_row, None, video_rows_2run, audio_rows_2run, rows_to_mod_index)
        self.assertEqual(segs, [(0, 5, 1), (5, 9, 5), (9, 15, 2), (15, 27, 3), (27, 55, 0)])
        self.assertTrue(all(isinstance(r, int) for _, _, r in segs))

        # High-frequency >32 runs falls back to a single tensor segment.
        video_rows_many = torch.tensor([0.9 if i % 2 == 0 else 0.5 for i in range(40)])
        segs_many = MiniMaxH3Model._mod_segments(layout, seg_t, t_row, None, video_rows_many, None, rows_to_mod_index)
        self.assertEqual(len(segs_many), 3)
        self.assertTrue(torch.is_tensor(segs_many[2][2]))

        # Chunked _mod_gate matches unchunked _mod_gate bit-for-bit on tensor segments.
        torch.manual_seed(8)
        x = torch.randn(55, 16)
        other = torch.randn(55, 16)
        gate = torch.randn(6, 16)
        with patch.object(dit, "PROJ_CHUNK", 100):
            expected = dit._mod_gate(x.clone(), gate, other, segs_many)
        with patch.object(dit, "PROJ_CHUNK", 7):
            actual = dit._mod_gate(x.clone(), gate, other, segs_many)
        self.assertTrue(torch.equal(expected, actual))

    def test_final_layer_hoists_pdd_blend_heads_once_across_chunks(self):
        dit, _ = self._load_dit()
        torch.manual_seed(9)
        fl = dit.FinalLayer(hidden=16, t_dim=8, video_dim=12, audio_dim=6, eps=1e-5, pdd_steps=4)
        x = torch.randn(30, 16)
        t_emb = torch.randn(2, 8)
        sigmas = torch.tensor([1.0, 0.7, 0.4, 0.1, 0.0])
        grid = (1.0, 0.75, 0.5, 0.25, 0.0)
        video_seg = (4, 29, 0)
        audio_seg = (0, 4, 1)

        blend_calls = 0
        orig_blend = dit._blended_head_weights

        def counting_blend(*args, **kwargs):
            nonlocal blend_calls
            blend_calls += 1
            return orig_blend(*args, **kwargs)

        with patch.object(dit, "_blended_head_weights", side_effect=counting_blend):
            # Shifted uniform PDD (video + audio): 25 video tokens / chunk 7 = 4 chunks, but only 1 blend per head!
            with patch.object(dit, "PROJ_CHUNK", 7):
                v_chunk, a_chunk = fl(x, t_emb, video_seg, audio_seg, 1.0, sigmas, (12.0, 3.0))
            self.assertEqual(blend_calls, 2)
            with patch.object(dit, "PROJ_CHUNK", 100):
                v_ref, a_ref = fl(x, t_emb, video_seg, audio_seg, 1.0, sigmas, (12.0, 3.0))
            self.assertTrue(torch.allclose(v_chunk, v_ref, atol=1e-5))
            self.assertTrue(torch.allclose(a_chunk, a_ref, atol=1e-5))

            # Grid overlap & non-overlap: 1 blend across all chunks.
            fl_img = dit.FinalLayer(hidden=16, t_dim=8, video_dim=12, audio_dim=None, eps=1e-5, pdd_steps=4)
            for overlap in (False, True):
                blend_calls = 0
                with patch.object(dit, "PROJ_CHUNK", 7):
                    v_c = fl_img(x, t_emb, video_seg, None, 1.0, sigmas, (12.0, 3.0), grid=grid, overlap=overlap)
                self.assertEqual(blend_calls, 1)
                with patch.object(dit, "PROJ_CHUNK", 100):
                    v_r = fl_img(x, t_emb, video_seg, None, 1.0, sigmas, (12.0, 3.0), grid=grid, overlap=overlap)
                self.assertTrue(torch.allclose(v_c, v_r, atol=1e-5))

    def test_forward_once_sets_minimax_h3_sigma(self):
        import forge_stubs

        forge_stubs.install_comfy_kitchen_shim()
        from forge_h3.native.transformer import MiniMaxH3Model

        torch.manual_seed(10)
        model = MiniMaxH3Model(
            hidden_size=32,
            num_layers=1,
            token_refiner_num_layers=1,
            num_attention_heads=2,
            attention_head_dim=16,
            ffn_hidden_size=32,
            text_dim=16,
            time_embed_hidden_size=16,
            time_embed_dim=8,
            rope_inv_freq_len=2,
        )
        model.rope.inv_freq.fill_(0.01)
        video = torch.randn(1, 24, 1, 2, 2)
        audio = torch.randn(1, 32, 2, 4)
        ctx = torch.randn(1, 3, 16)
        opts = {}
        with torch.inference_mode():
            model._forward_once([video, audio], torch.tensor([625.0]), ctx, transformer_options=opts)
        self.assertIn("minimax_h3_sigma", opts)
        self.assertIsInstance(opts["minimax_h3_sigma"], float)
        self.assertAlmostEqual(opts["minimax_h3_sigma"], 0.625, places=5)

    def test_sparse_attention_stages_chunked_qkv_lora_once(self):
        from test_lora_memory import OnlineLoRAPatch, _Adapter, _QuantLinear

        dit, _ = self._load_dit()
        from forge_h3.native import lora, sparse

        torch.manual_seed(11)
        attn = dit.Attention(hidden=16, heads=2, head_dim=8, eps=1e-5)
        qkv = _QuantLinear(16, 48)
        qkv.weight_function = [OnlineLoRAPatch((0.5, _Adapter(torch.randn(48, 4), torch.randn(4, 16)), 1.0, None, None))]
        attn.qkv_proj = qkv
        x = torch.randn(25, 16)
        rope = torch.zeros(1, 25, 1, 2, 2, 2)
        sp = sparse.SparseAttention(min_tokens=0)

        move_calls = 0
        orig_move = lora._move_terms

        def counting_move(*args, **kwargs):
            nonlocal move_calls
            move_calls += 1
            return orig_move(*args, **kwargs)

        def fake_sol_attn(chunks, n, heads, freqs, qk_w, **_kw):
            qkv_cat = torch.cat(list(chunks()), dim=0)
            self.assertEqual(qkv_cat.shape, (25, 48))
            return torch.zeros(1, n, heads, 8), torch.zeros(heads, 8), torch.ones(heads, 8)

        with (
            patch.object(lora, "CACHE_BUDGET_BYTES", 0),
            patch.object(lora, "_move_terms", side_effect=counting_move),
            patch.object(sparse, "PRODUCER_CHUNK", 6),
            patch.object(sparse.ck, "sol_attn_chunked", side_effect=fake_sol_attn, create=True),
            lora.low_rank(attn),
        ):
            sp.attention(attn, x, rope, {"block_index": 0})
        # 5 producer chunks (ceil(25/6)), but streamed LoRA terms moved exactly ONCE.
        self.assertEqual(move_calls, 1)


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
            engine.forge_objects.unet = FakeUnet()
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
