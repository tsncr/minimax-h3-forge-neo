"""Unit tests for tools/bake_lora_int8.py and baked PDD video checkpoint support."""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import forge_stubs

try:
    import torch
    import torch.nn as nn
    from safetensors import safe_open
    from safetensors.torch import save_file
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parent.parent
TOOL_PATH = ROOT / "tools" / "bake_lora_int8.py"


def _load_baker():
    spec = importlib.util.spec_from_file_location("bake_lora_int8", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bake_lora_int8"] = mod
    spec.loader.exec_module(mod)
    return mod


def _quant_marker(config: dict) -> torch.Tensor:
    return torch.tensor(list(json.dumps(config).encode("utf-8")), dtype=torch.uint8)


def _make_convrot_layer(baker, weight: torch.Tensor, group_size: int):
    h = baker.regular_hadamard(group_size, weight.device)
    w_rot = baker.rotate_convrot(weight.float(), group_size, h)
    q, scale = baker.quantize_int8_symmetric(w_rot, (weight.shape[0], 1), torch.float32)
    marker = _quant_marker({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": group_size})
    return q, scale, marker


def _make_mini_h3_ckpt(baker, hidden: int = 256, heads: int = 2, head_dim: int = 128, group_size: int = 16):
    """Build a miniature pruned INT8 ConvRot MiniMax H3 video checkpoint state dict."""
    torch.manual_seed(7)
    qkv_rows = 3 * heads * head_dim
    ffn = 64
    w_qkv = torch.randn(qkv_rows, hidden) * 0.05
    w_out = torch.randn(hidden, heads * head_dim) * 0.05
    w_fc1 = torch.randn(2 * ffn, hidden) * 0.05
    w_fc2 = torch.randn(hidden, ffn) * 0.05

    q_qkv, s_qkv, m_qkv = _make_convrot_layer(baker, w_qkv, group_size)
    q_out, s_out, m_out = _make_convrot_layer(baker, w_out, group_size)
    q_fc1, s_fc1, m_fc1 = _make_convrot_layer(baker, w_fc1, group_size)
    q_fc2, s_fc2, m_fc2 = _make_convrot_layer(baker, w_fc2, group_size)

    sd = {
        "video_patch_proj.weight": torch.randn(hidden, 96, dtype=torch.float32) * 0.02,
        "video_patch_proj.bias": torch.zeros(hidden, dtype=torch.float32),
        "audio_patch_proj.weight": torch.randn(hidden, 32, dtype=torch.float32) * 0.02,
        "audio_patch_proj.bias": torch.zeros(hidden, dtype=torch.float32),
        "condition_proj.weight": torch.randn(hidden, 64, dtype=torch.bfloat16) * 0.02,
        "condition_proj.bias": torch.zeros(hidden, dtype=torch.bfloat16),
        "adaln_t_table": torch.randn(17, 8, dtype=torch.float32),
        "rope.inv_freq": torch.linspace(1.0, 0.01, 16, dtype=torch.float32),
        "blocks.0.attn.q_norm.weight": torch.ones(head_dim, dtype=torch.bfloat16),
        "blocks.0.attn.k_norm.weight": torch.ones(head_dim, dtype=torch.bfloat16),
        "blocks.0.attn.qkv_proj.weight": q_qkv,
        "blocks.0.attn.qkv_proj.weight_scale": s_qkv,
        "blocks.0.attn.qkv_proj.comfy_quant": m_qkv,
        "blocks.0.attn.out_proj.weight": q_out,
        "blocks.0.attn.out_proj.weight_scale": s_out,
        "blocks.0.attn.out_proj.comfy_quant": m_out,
        "blocks.0.mlp.fc1.weight": q_fc1,
        "blocks.0.mlp.fc1.weight_scale": s_fc1,
        "blocks.0.mlp.fc1.comfy_quant": m_fc1,
        "blocks.0.mlp.fc2.weight": q_fc2,
        "blocks.0.mlp.fc2.weight_scale": s_fc2,
        "blocks.0.mlp.fc2.comfy_quant": m_fc2,
        "blocks.0.adaln_proj.linear.weight": torch.randn(6 * hidden, 8, dtype=torch.float16) * 0.02,
        "blocks.0.adaln_proj.linear.bias": torch.zeros(6 * hidden, dtype=torch.float16),
        "blocks.0.norm1.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "blocks.0.norm2.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "token_refiner.blocks.0.attn.q_norm.weight": torch.ones(head_dim, dtype=torch.bfloat16),
        "token_refiner.blocks.0.attn.k_norm.weight": torch.ones(head_dim, dtype=torch.bfloat16),
        "token_refiner.blocks.0.attn.qkv_proj.weight": torch.randn(qkv_rows, hidden, dtype=torch.bfloat16) * 0.02,
        "token_refiner.blocks.0.attn.out_proj.weight": torch.randn(hidden, heads * head_dim, dtype=torch.bfloat16) * 0.02,
        "token_refiner.blocks.0.mlp.fc1.weight": torch.randn(2 * ffn, hidden, dtype=torch.bfloat16) * 0.02,
        "token_refiner.blocks.0.mlp.fc2.weight": torch.randn(hidden, ffn, dtype=torch.bfloat16) * 0.02,
        "token_refiner.blocks.0.norm1.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "token_refiner.blocks.0.norm2.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "final_layer.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "final_layer.adaln_proj.linear.weight": torch.randn(2 * hidden, 8, dtype=torch.float16) * 0.02,
        "final_layer.adaln_proj.linear.bias": torch.zeros(2 * hidden, dtype=torch.float16),
        "final_layer.video_out.weight": torch.randn(96, hidden, dtype=torch.float32) * 0.02,
        "final_layer.video_out.bias": torch.randn(96, dtype=torch.float32) * 0.02,
        "final_layer.audio_out.weight": torch.randn(32, hidden, dtype=torch.float32) * 0.02,
        "final_layer.audio_out.bias": torch.randn(32, dtype=torch.float32) * 0.02,
    }
    return sd


@unittest.skipIf(torch is None, "torch and safetensors are needed")
class BakeLoraInt8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baker = _load_baker()

    def test_convrot_linearity_and_metadata_preservation(self):
        from forge_h3.native.ph3 import dequantize_int8

        baker = self.baker
        torch.manual_seed(0)
        for group_size in (16, 256):
            with self.subTest(group_size=group_size), tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                base_w = torch.randn(64, 256, dtype=torch.float32)
                q, s, marker = _make_convrot_layer(baker, base_w, group_size)
                down = torch.randn(8, 256, dtype=torch.float32) * 0.1
                up = torch.randn(64, 8, dtype=torch.float32) * 0.1
                alpha = torch.tensor(16.0, dtype=torch.float32)
                delta = (up @ down) * (16.0 / 8.0)

                base_path = tmp_dir / "base.safetensors"
                lora_path = tmp_dir / "lora.safetensors"
                out_path = tmp_dir / "baked.safetensors"
                save_file(
                    {
                        "blocks.0.attn.out_proj.weight": q,
                        "blocks.0.attn.out_proj.weight_scale": s,
                        "blocks.0.attn.out_proj.comfy_quant": marker,
                        "video_patch_proj.weight": torch.zeros(16, 96),
                    },
                    str(base_path),
                    metadata={"pruned": "curve_rank8"},
                )
                save_file(
                    {
                        "diffusion_model.blocks.0.attn.out_proj.lora_down.weight": down,
                        "diffusion_model.blocks.0.attn.out_proj.lora_up.weight": up,
                        "diffusion_model.blocks.0.attn.out_proj.alpha": alpha,
                    },
                    str(lora_path),
                )

                summary = baker.bake_checkpoint(base_path, [lora_path], out_path, [1.0], device="cpu")
                self.assertEqual(summary.convrot_layers, 1)
                self.assertEqual(summary.plain_int8_layers, 0)
                self.assertEqual(summary.float_layers, 0)

                with safe_open(str(out_path), framework="pt", device="cpu") as f:
                    self.assertEqual(f.metadata(), {"pruned": "curve_rank8"})
                    self.assertTrue(torch.equal(f.get_tensor("blocks.0.attn.out_proj.comfy_quant"), marker))
                    q_baked = f.get_tensor("blocks.0.attn.out_proj.weight")
                    s_baked = f.get_tensor("blocks.0.attn.out_proj.weight_scale")

                # Verify exact equivalence in rotated space: (q * s) + rotate(delta) re-quantized.
                h = baker.regular_hadamard(group_size, q.device)
                direct_rot = q.float() * s.float() + baker.rotate_convrot(delta, group_size, h)
                direct_q, direct_s = baker.quantize_int8_symmetric(direct_rot, (64, 1), torch.float32)
                self.assertTrue(torch.equal(q_baked, direct_q))
                torch.testing.assert_close(s_baked, direct_s, rtol=0, atol=0)

                # Round-tripping through un-rotate -> add -> re-rotate can flip a single INT8 half-tie boundary.
                w_base_deq = dequantize_int8(q, s, group_size=group_size, dtype=torch.float32)
                ref_rot = baker.rotate_convrot(w_base_deq + delta, group_size, h)
                ref_q, ref_s = baker.quantize_int8_symmetric(ref_rot, (64, 1), torch.float32)
                self.assertLessEqual(int((q_baked.int() - ref_q.int()).abs().max().item()), 1)
                got_deq = dequantize_int8(q_baked, s_baked, group_size=group_size, dtype=torch.float32)
                ref_deq = dequantize_int8(ref_q, ref_s, group_size=group_size, dtype=torch.float32)
                torch.testing.assert_close(got_deq, ref_deq, rtol=0.05, atol=0.01)

                # Verify low error vs exact FP32 target and forward linear equivalence.
                expected = base_w + delta
                rel_err = float((got_deq - expected).norm() / expected.norm())
                self.assertLess(rel_err, 0.02)
                x = torch.randn(5, 256)
                y_err = float((nn.functional.linear(x, got_deq) - nn.functional.linear(x, expected)).norm()
                              / nn.functional.linear(x, expected).norm())
                self.assertLess(y_err, 0.02)

    def test_plain_int8_per_row_scalar_and_zero_row(self):
        baker = self.baker
        torch.manual_seed(1)
        w_row = torch.randn(16, 32)
        w_row[3].zero_()  # all-zero row must not produce NaN/Inf
        q_row, s_row = baker.quantize_int8_symmetric(w_row, (16, 1), torch.float32)
        w_sc = torch.randn(8, 32)
        q_sc, s_sc = baker.quantize_int8_symmetric(w_sc, (), torch.float32)
        marker = _quant_marker({"format": "int8_tensorwise", "convrot": False})

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            base_path = tmp_dir / "base.safetensors"
            lora_path = tmp_dir / "lora.safetensors"
            out_path = tmp_dir / "out.safetensors"
            save_file(
                {
                    "video_patch_proj.weight": torch.zeros(8, 96),
                    "blocks.0.attn.out_proj.weight": q_row,
                    "blocks.0.attn.out_proj.weight_scale": s_row,
                    "blocks.0.attn.out_proj.comfy_quant": marker,
                    "blocks.0.mlp.fc2.weight": q_sc,
                    "blocks.0.mlp.fc2.weight_scale": s_sc,
                    "blocks.0.mlp.fc2.comfy_quant": marker.clone(),
                },
                str(base_path),
            )
            save_file(
                {
                    "blocks.0.attn.out_proj.lora_down.weight": torch.randn(4, 32) * 0.05,
                    "blocks.0.attn.out_proj.lora_up.weight": torch.zeros(16, 4),
                    "blocks.0.mlp.fc2.lora_down.weight": torch.randn(4, 32) * 0.05,
                    "blocks.0.mlp.fc2.lora_up.weight": torch.randn(8, 4) * 0.05,
                },
                str(lora_path),
            )
            summary = baker.bake_checkpoint(base_path, [lora_path], out_path, [1.0], device="cpu")
            self.assertEqual(summary.plain_int8_layers, 2)
            with safe_open(str(out_path), framework="pt", device="cpu") as f:
                s_row_out = f.get_tensor("blocks.0.attn.out_proj.weight_scale")
                q_row_out = f.get_tensor("blocks.0.attn.out_proj.weight")
                s_sc_out = f.get_tensor("blocks.0.mlp.fc2.weight_scale")
                self.assertEqual(tuple(s_row_out.shape), (16, 1))
                self.assertEqual(tuple(s_sc_out.shape), ())
                self.assertTrue(torch.isfinite(s_row_out).all())
                self.assertTrue(torch.isfinite(s_sc_out).all())
                self.assertTrue((q_row_out[3] == 0).all())

    def test_diffusers_mapping_qkv_swap_halves_and_refiner(self):
        from forge_h3.native.ph3 import dequantize_int8

        baker = self.baker
        torch.manual_seed(2)
        group = 16
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sd = _make_mini_h3_ckpt(baker, hidden=64, heads=2, head_dim=32, group_size=group)
            base_qkv = dequantize_int8(
                sd["blocks.0.attn.qkv_proj.weight"],
                sd["blocks.0.attn.qkv_proj.weight_scale"],
                group,
                torch.float32,
            )
            base_out = dequantize_int8(
                sd["blocks.0.attn.out_proj.weight"],
                sd["blocks.0.attn.out_proj.weight_scale"],
                group,
                torch.float32,
            )
            base_fc1 = dequantize_int8(
                sd["blocks.0.mlp.fc1.weight"],
                sd["blocks.0.mlp.fc1.weight_scale"],
                group,
                torch.float32,
            )
            base_fc2 = dequantize_int8(
                sd["blocks.0.mlp.fc2.weight"],
                sd["blocks.0.mlp.fc2.weight_scale"],
                group,
                torch.float32,
            )
            base_ref_out = sd["token_refiner.blocks.0.attn.out_proj.weight"].float()

            q_d, q_u = torch.randn(4, 64) * 0.2, torch.randn(64, 4) * 0.2
            k_d, k_u = torch.randn(4, 64) * 0.2, torch.randn(64, 4) * 0.2
            v_d, v_u = torch.randn(4, 64) * 0.2, torch.randn(64, 4) * 0.2
            o_d, o_u = torch.randn(4, 64) * 0.2, torch.randn(64, 4) * 0.2
            fc1_d, fc1_u = torch.randn(4, 64) * 0.2, torch.randn(128, 4) * 0.2
            fc2_d, fc2_u = torch.randn(4, 64) * 0.2, torch.randn(64, 4) * 0.2
            ref_d, ref_u = torch.randn(4, 64) * 0.2, torch.randn(64, 4) * 0.2

            base_path = tmp_dir / "base.safetensors"
            lora_path = tmp_dir / "lora.safetensors"
            out_path = tmp_dir / "out.safetensors"
            save_file(sd, str(base_path))
            save_file(
                {
                    "transformer.transformer_blocks.0.attn.to_q.lora_A.weight": q_d,
                    "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": q_u,
                    "transformer.transformer_blocks.0.attn.to_k.lora_A.weight": k_d,
                    "transformer.transformer_blocks.0.attn.to_k.lora_B.weight": k_u,
                    "transformer.transformer_blocks.0.attn.to_v.lora_A.weight": v_d,
                    "transformer.transformer_blocks.0.attn.to_v.lora_B.weight": v_u,
                    "transformer.transformer_blocks.0.attn.to_out.0.lora_A.weight": o_d,
                    "transformer.transformer_blocks.0.attn.to_out.0.lora_B.weight": o_u,
                    "transformer.transformer_blocks.0.ff.net.0.proj.lora_A.weight": fc1_d,
                    "transformer.transformer_blocks.0.ff.net.0.proj.lora_B.weight": fc1_u,
                    "transformer.transformer_blocks.0.ff.net.2.lora_A.weight": fc2_d,
                    "transformer.transformer_blocks.0.ff.net.2.lora_B.weight": fc2_u,
                    "transformer.token_refiner.refiner_blocks.0.attn.to_out.0.lora_A.weight": ref_d,
                    "transformer.token_refiner.refiner_blocks.0.attn.to_out.0.lora_B.weight": ref_u,
                },
                str(lora_path),
            )

            summary = baker.bake_checkpoint(base_path, [lora_path], out_path, [1.0], device="cpu")
            self.assertEqual(summary.convrot_layers, 4)
            self.assertEqual(summary.float_layers, 1)

            with safe_open(str(out_path), framework="pt", device="cpu") as f:
                got_qkv = dequantize_int8(
                    f.get_tensor("blocks.0.attn.qkv_proj.weight"),
                    f.get_tensor("blocks.0.attn.qkv_proj.weight_scale"),
                    group,
                    torch.float32,
                )
                got_out = dequantize_int8(
                    f.get_tensor("blocks.0.attn.out_proj.weight"),
                    f.get_tensor("blocks.0.attn.out_proj.weight_scale"),
                    group,
                    torch.float32,
                )
                got_fc1 = dequantize_int8(
                    f.get_tensor("blocks.0.mlp.fc1.weight"),
                    f.get_tensor("blocks.0.mlp.fc1.weight_scale"),
                    group,
                    torch.float32,
                )
                got_fc2 = dequantize_int8(
                    f.get_tensor("blocks.0.mlp.fc2.weight"),
                    f.get_tensor("blocks.0.mlp.fc2.weight_scale"),
                    group,
                    torch.float32,
                )
                got_ref = f.get_tensor("token_refiner.blocks.0.attn.out_proj.weight")

            exp_qkv = base_qkv.clone()
            exp_qkv[0:64] += q_u @ q_d
            exp_qkv[64:128] += k_u @ k_d
            exp_qkv[128:192] += v_u @ v_d
            fc1_delta = fc1_u @ fc1_d
            exp_fc1 = base_fc1 + torch.cat((fc1_delta[64:], fc1_delta[:64]), dim=0)
            exp_out = base_out + (o_u @ o_d)
            exp_fc2 = base_fc2 + (fc2_u @ fc2_d)
            exp_ref = (base_ref_out + (ref_u @ ref_d)).to(torch.bfloat16)

            for name, got, exp in (
                ("qkv", got_qkv, exp_qkv),
                ("out", got_out, exp_out),
                ("fc1", got_fc1, exp_fc1),
                ("fc2", got_fc2, exp_fc2),
            ):
                self.assertLess(float((got - exp).norm() / exp.norm()), 0.02, name)
            torch.testing.assert_close(got_ref, exp_ref)

    def test_kijai_pdd_set_weight_variant_strength_1_and_half(self):
        baker = self.baker
        torch.manual_seed(3)
        hidden = 256
        sd = _make_mini_h3_ckpt(baker, hidden=hidden, heads=2, head_dim=128, group_size=16)
        v_set_w = torch.randn(32 * 96, hidden, dtype=torch.float32) * 0.03
        v_set_b = torch.randn(32 * 96, dtype=torch.float32) * 0.03
        a_set_w = torch.randn(32 * 32, hidden, dtype=torch.float32) * 0.03
        a_set_b = torch.randn(32 * 32, dtype=torch.float32) * 0.03
        adaln_diff_b = torch.randn(6 * hidden, dtype=torch.float32) * 0.01

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            base_path = tmp_dir / "base.safetensors"
            lora_path = tmp_dir / "acc_set.safetensors"
            out_full = tmp_dir / "baked_1.safetensors"
            out_half = tmp_dir / "baked_half.safetensors"
            save_file(sd, str(base_path))
            save_file(
                {
                    "diffusion_model.blocks.0.attn.out_proj.lora_down.weight": torch.randn(8, hidden) * 0.05,
                    "diffusion_model.blocks.0.attn.out_proj.lora_up.weight": torch.randn(hidden, 8) * 0.05,
                    "diffusion_model.blocks.0.adaln_proj.linear.diff_b": adaln_diff_b,
                    "diffusion_model.final_layer.video_out.set_weight": v_set_w,
                    "diffusion_model.final_layer.video_out.set_bias": v_set_b,
                    "diffusion_model.final_layer.audio_out.set_weight": a_set_w,
                    "diffusion_model.final_layer.audio_out.set_bias": a_set_b,
                },
                str(lora_path),
            )

            s1 = baker.bake_checkpoint(base_path, [lora_path], out_full, [1.0], device="cpu")
            self.assertEqual(s1.pdd_heads["final_layer.video_out"], 32)
            self.assertEqual(s1.pdd_heads["final_layer.audio_out"], 32)
            with safe_open(str(out_full), framework="pt", device="cpu") as f:
                torch.testing.assert_close(f.get_tensor("final_layer.video_out.weight"), v_set_w)
                torch.testing.assert_close(f.get_tensor("final_layer.video_out.bias"), v_set_b)
                torch.testing.assert_close(f.get_tensor("final_layer.audio_out.weight"), a_set_w)
                torch.testing.assert_close(f.get_tensor("final_layer.audio_out.bias"), a_set_b)
                exp_adaln_b = (sd["blocks.0.adaln_proj.linear.bias"].float() + adaln_diff_b).to(torch.float16)
                torch.testing.assert_close(f.get_tensor("blocks.0.adaln_proj.linear.bias"), exp_adaln_b)

            baker.bake_checkpoint(base_path, [lora_path], out_half, [0.5], device="cpu")
            with safe_open(str(out_half), framework="pt", device="cpu") as f:
                got_vw = f.get_tensor("final_layer.video_out.weight")
                v_base_pad = baker._zero_pad_to_shape(sd["final_layer.video_out.weight"], tuple(v_set_w.shape))
                torch.testing.assert_close(got_vw, v_base_pad + 0.5 * (v_set_w - v_base_pad))

    def test_kijai_pdd_reshape_weight_variant_and_bias_autopad(self):
        baker = self.baker
        torch.manual_seed(4)
        hidden = 256
        sd = _make_mini_h3_ckpt(baker, hidden=hidden, heads=2, head_dim=128, group_size=16)
        v_down = torch.randn(4, hidden, dtype=torch.float32) * 0.05
        v_up = torch.randn(32 * 96, 4, dtype=torch.float32) * 0.05
        v_alpha = torch.tensor(8.0, dtype=torch.float32)
        v_reshape = torch.tensor([32 * 96, hidden], dtype=torch.int64)
        v_diff_b = torch.randn(32 * 96, dtype=torch.float32) * 0.02

        a_down = torch.randn(4, hidden, dtype=torch.float32) * 0.05
        a_up = torch.randn(32 * 32, 4, dtype=torch.float32) * 0.05
        a_reshape = torch.tensor([32 * 32, hidden], dtype=torch.int64)
        # Intentionally omit audio bias patch to test auto-padding safeguard.

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            base_path = tmp_dir / "base.safetensors"
            lora_path = tmp_dir / "acc_reshape.safetensors"
            out_path = tmp_dir / "baked_reshape.safetensors"
            save_file(sd, str(base_path))
            save_file(
                {
                    "diffusion_model.final_layer.video_out.lora_down.weight": v_down,
                    "diffusion_model.final_layer.video_out.lora_up.weight": v_up,
                    "diffusion_model.final_layer.video_out.alpha": v_alpha,
                    "diffusion_model.final_layer.video_out.reshape_weight": v_reshape,
                    "diffusion_model.final_layer.video_out.diff_b": v_diff_b,
                    "diffusion_model.final_layer.audio_out.lora_down.weight": a_down,
                    "diffusion_model.final_layer.audio_out.lora_up.weight": a_up,
                    "diffusion_model.final_layer.audio_out.reshape_weight": a_reshape,
                },
                str(lora_path),
            )
            dry_summary = baker.bake_checkpoint(
                base_path, [lora_path], out_path, [1.0], device="cpu", dry_run=True
            )
            self.assertFalse(out_path.exists())
            self.assertEqual(
                dry_summary.pdd_heads,
                {"final_layer.video_out": 32, "final_layer.audio_out": 32},
            )
            baker.bake_checkpoint(base_path, [lora_path], out_path, [1.0], device="cpu")
            with safe_open(str(out_path), framework="pt", device="cpu") as f:
                got_vw = f.get_tensor("final_layer.video_out.weight")
                got_vb = f.get_tensor("final_layer.video_out.bias")
                got_ab = f.get_tensor("final_layer.audio_out.bias")
                exp_vw = baker._zero_pad_to_shape(sd["final_layer.video_out.weight"], (32 * 96, hidden)) + (
                    (v_up @ v_down) * (8.0 / 4.0)
                )
                exp_vb = baker._zero_pad_to_shape(sd["final_layer.video_out.bias"], (32 * 96,)) + v_diff_b
                exp_ab = baker._zero_pad_to_shape(sd["final_layer.audio_out.bias"], (32 * 32,))
                torch.testing.assert_close(got_vw, exp_vw, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(got_vb, exp_vb, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(got_ab, exp_ab)

    def test_kijai_pdd_bias_lora_reshape_weight(self):
        baker = self.baker
        torch.manual_seed(9)
        hidden = 256
        sd = _make_mini_h3_ckpt(baker, hidden=hidden, heads=2, head_dim=128, group_size=16)
        vw_down = torch.randn(4, hidden, dtype=torch.float32) * 0.05
        vw_up = torch.randn(32 * 96, 4, dtype=torch.float32) * 0.05
        vw_reshape = torch.tensor([32 * 96, hidden], dtype=torch.int64)
        vb_down = torch.randn(2, 1, dtype=torch.float32) * 0.05
        vb_up = torch.randn(32 * 96, 2, dtype=torch.float32) * 0.05
        vb_reshape = torch.tensor([32 * 96], dtype=torch.int64)

        aw_down = torch.randn(4, hidden, dtype=torch.float32) * 0.05
        aw_up = torch.randn(32 * 32, 4, dtype=torch.float32) * 0.05
        aw_reshape = torch.tensor([32 * 32, hidden], dtype=torch.int64)
        ab_down = torch.randn(2, 1, dtype=torch.float32) * 0.05
        ab_up = torch.randn(32 * 32, 2, dtype=torch.float32) * 0.05
        ab_reshape = torch.tensor([32 * 32], dtype=torch.int64)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            base_path = tmp_dir / "base.safetensors"
            lora_path = tmp_dir / "acc_bias_lora.safetensors"
            out_path = tmp_dir / "baked_bias_lora.safetensors"
            save_file(sd, str(base_path))
            save_file(
                {
                    "diffusion_model.final_layer.video_out.lora_down.weight": vw_down,
                    "diffusion_model.final_layer.video_out.lora_up.weight": vw_up,
                    "diffusion_model.final_layer.video_out.reshape_weight": vw_reshape,
                    "diffusion_model.final_layer.video_out.bias.lora_down.weight": vb_down,
                    "diffusion_model.final_layer.video_out.bias.lora_up.weight": vb_up,
                    "diffusion_model.final_layer.video_out.bias.reshape_weight": vb_reshape,
                    "diffusion_model.final_layer.audio_out.lora_down.weight": aw_down,
                    "diffusion_model.final_layer.audio_out.lora_up.weight": aw_up,
                    "diffusion_model.final_layer.audio_out.reshape_weight": aw_reshape,
                    "diffusion_model.final_layer.audio_out.bias.lora_down.weight": ab_down,
                    "diffusion_model.final_layer.audio_out.bias.lora_up.weight": ab_up,
                    "diffusion_model.final_layer.audio_out.bias.reshape_weight": ab_reshape,
                },
                str(lora_path),
            )
            dry_summary = baker.bake_checkpoint(
                base_path, [lora_path], out_path, [1.0], device="cpu", dry_run=True
            )
            self.assertFalse(out_path.exists())
            self.assertEqual(dry_summary.unmatched_keys, [])
            self.assertEqual(
                dry_summary.pdd_heads,
                {"final_layer.video_out": 32, "final_layer.audio_out": 32},
            )
            baker.bake_checkpoint(base_path, [lora_path], out_path, [1.0], device="cpu")
            with safe_open(str(out_path), framework="pt", device="cpu") as f:
                got_vb = f.get_tensor("final_layer.video_out.bias")
                got_ab = f.get_tensor("final_layer.audio_out.bias")
                exp_vb = baker._zero_pad_to_shape(sd["final_layer.video_out.bias"], (32 * 96,)) + (
                    (vb_up @ vb_down).reshape(-1)
                )
                exp_ab = baker._zero_pad_to_shape(sd["final_layer.audio_out.bias"], (32 * 32,)) + (
                    (ab_up @ ab_down).reshape(-1)
                )
                torch.testing.assert_close(got_vb, exp_vb, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(got_ab, exp_ab, rtol=1e-5, atol=1e-5)

    def test_baked_pdd_detection_model_and_engine_pdd_heads(self):
        from forge_h3.native import detect, dit
        from forge_h3.native.transformer import MiniMaxH3Model

        baker = self.baker
        sd = _make_mini_h3_ckpt(baker, hidden=256, heads=2, head_dim=128, group_size=16)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            base_path = tmp_dir / "base.safetensors"
            lora_path = tmp_dir / "acc.safetensors"
            out_path = tmp_dir / "baked_pdd.safetensors"
            save_file(sd, str(base_path))
            save_file(
                {
                    "diffusion_model.final_layer.video_out.set_weight": torch.randn(32 * 96, 256) * 0.02,
                    "diffusion_model.final_layer.video_out.set_bias": torch.zeros(32 * 96),
                    "diffusion_model.final_layer.audio_out.set_weight": torch.randn(32 * 32, 256) * 0.02,
                    "diffusion_model.final_layer.audio_out.set_bias": torch.zeros(32 * 32),
                },
                str(lora_path),
            )
            baker.bake_checkpoint(base_path, [lora_path], out_path, [1.0], device="cpu")

            with safe_open(str(out_path), framework="pt", device="cpu") as f:
                header = {k: {"shape": list(f.get_slice(k).get_shape())} for k in f.keys()}

            config = detect.detect(header)
            self.assertEqual(config["pdd_steps"], 32)
            self.assertEqual(config["latents_dim"], 24)
            self.assertEqual(config["audio_latents_dim"], 32)
            self.assertNotIn("pdd_sigmas", config)

            with torch.device("meta"):
                model = MiniMaxH3Model(**config)
            self.assertEqual(tuple(model.final_layer.video_out.weight.shape), (32 * 96, 256))
            self.assertEqual(tuple(model.final_layer.audio_out.weight.shape), (32 * 32, 256))
            self.assertEqual(tuple(model.audio_patch_proj.weight.shape), (256, 32))

        # Verify dit.bank_size handles ("set", (tensor,)) and ("diff", (tensor,)) patches.
        set_patch = (1.0, ("set", (torch.empty(32 * 96, 256, device="meta"),)))
        diff_patch = (1.0, ("diff", (torch.empty(32 * 96, 256, device="meta"),)))
        self.assertEqual(dit.bank_size([set_patch], 96), 32)
        self.assertEqual(dit.bank_size([diff_patch], 96), 32)

        # Verify MiniMaxH3Engine.pdd_heads on unbaked, baked video, H3-Image, and set-patch cases.
        with patch.dict(sys.modules, forge_stubs.engine_modules()):
            sys.modules.pop("forge_h3.native.engine", None)
            engine_mod = importlib.import_module("forge_h3.native.engine")
            engine_cls = engine_mod.MiniMaxH3Engine

        def _fake_engine(rows, pdd_sigmas=None, patches=None):
            video_out = types.SimpleNamespace(weight=torch.empty(rows, 256, device="meta"))
            final_layer = types.SimpleNamespace(video_dim=96, video_out=video_out)
            dm = types.SimpleNamespace(final_layer=final_layer, pdd_sigmas=pdd_sigmas)
            unet = types.SimpleNamespace(
                model=types.SimpleNamespace(diffusion_model=dm),
                patches=patches or {},
                weight_wrapper_patches={},
            )
            return types.SimpleNamespace(forge_objects=types.SimpleNamespace(unet=unet))

        self.assertEqual(engine_cls.pdd_heads(_fake_engine(96)), 1)
        self.assertEqual(engine_cls.pdd_heads(_fake_engine(32 * 96, pdd_sigmas=None)), 32)
        self.assertEqual(
            engine_cls.pdd_heads(_fake_engine(6 * 96, pdd_sigmas=(1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.0))),
            1,
        )
        self.assertEqual(
            engine_cls.pdd_heads(
                _fake_engine(96, patches={"diffusion_model.final_layer.video_out.weight": [set_patch]})
            ),
            32,
        )

    def test_validation_safety_dry_run_and_multi_lora_stack(self):
        from forge_h3.native.ph3 import dequantize_int8

        baker = self.baker
        torch.manual_seed(5)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sd = _make_mini_h3_ckpt(baker, hidden=256, heads=2, head_dim=128, group_size=16)
            base_path = tmp_dir / "base.safetensors"
            save_file(sd, str(base_path))

            # Refuse overwriting base checkpoint.
            dummy_lora = tmp_dir / "dummy.safetensors"
            save_file({}, str(dummy_lora))
            with self.assertRaisesRegex(ValueError, "overwrite --base"):
                baker.bake_checkpoint(base_path, [dummy_lora], base_path, [1.0], device="cpu")

            # Unsupported quant format raises ValueError.
            w4_path = tmp_dir / "w4a8.safetensors"
            sd_w4 = dict(sd)
            sd_w4["blocks.0.attn.out_proj.comfy_quant"] = _quant_marker({"format": "w4a8"})
            save_file(sd_w4, str(w4_path))
            out_lora = tmp_dir / "out_lora.safetensors"
            save_file(
                {
                    "blocks.0.attn.out_proj.lora_down.weight": torch.randn(4, 256) * 0.05,
                    "blocks.0.attn.out_proj.lora_up.weight": torch.randn(256, 4) * 0.05,
                },
                str(out_lora),
            )
            with self.assertRaisesRegex(ValueError, "w4a8"):
                baker.bake_checkpoint(w4_path, [out_lora], tmp_dir / "nope.safetensors", [1.0], device="cpu")

            # Pruned vs full adaLN mismatch emits helpful hint.
            full_adaln = tmp_dir / "full_adaln.safetensors"
            save_file(
                {
                    "blocks.0.adaln_proj.linear.lora_down.weight": torch.randn(4, 2688) * 0.01,
                    "blocks.0.adaln_proj.linear.lora_up.weight": torch.randn(6 * 256, 4) * 0.01,
                },
                str(full_adaln),
            )
            with self.assertRaisesRegex(ValueError, "_pruned_comfy"):
                baker.bake_checkpoint(base_path, [full_adaln], tmp_dir / "nope.safetensors", [1.0], device="cpu")

            # Unmatched keys fail by default, succeed with allow_unmatched=True.
            unmatched_lora = tmp_dir / "unmatched.safetensors"
            save_file(
                {
                    "blocks.0.attn.out_proj.lora_down.weight": torch.randn(4, 256) * 0.05,
                    "blocks.0.attn.out_proj.lora_up.weight": torch.randn(256, 4) * 0.05,
                    "nonexistent.layer.lora_down.weight": torch.randn(2, 4),
                    "nonexistent.layer.lora_up.weight": torch.randn(4, 2),
                },
                str(unmatched_lora),
            )
            with self.assertRaisesRegex(ValueError, "unmatched"):
                baker.bake_checkpoint(base_path, [unmatched_lora], tmp_dir / "nope.safetensors", [1.0], device="cpu")
            dry_out = tmp_dir / "should_not_exist.safetensors"
            dry_summary = baker.bake_checkpoint(
                base_path,
                [unmatched_lora],
                dry_out,
                [1.0],
                device="cpu",
                allow_unmatched=True,
                dry_run=True,
            )
            self.assertFalse(dry_out.exists())
            self.assertEqual(dry_summary.convrot_layers, 1)
            self.assertEqual(len(dry_summary.unmatched_keys), 2)

            # Multi-LoRA stack accumulates in FP32 with a single re-quant.
            d1, u1 = torch.randn(4, 256) * 0.1, torch.randn(256, 4) * 0.1
            d2, u2 = torch.randn(4, 256) * 0.1, torch.randn(256, 4) * 0.1
            l1, l2 = tmp_dir / "l1.safetensors", tmp_dir / "l2.safetensors"
            save_file({"blocks.0.attn.out_proj.lora_down.weight": d1, "blocks.0.attn.out_proj.lora_up.weight": u1}, str(l1))
            save_file({"blocks.0.attn.out_proj.lora_down.weight": d2, "blocks.0.attn.out_proj.lora_up.weight": u2}, str(l2))
            stacked_out = tmp_dir / "stacked.safetensors"
            summary = baker.bake_checkpoint(base_path, [l1, l2], stacked_out, [0.7, 0.4], device="cpu")
            self.assertEqual(summary.convrot_layers, 1)
            base_out = dequantize_int8(
                sd["blocks.0.attn.out_proj.weight"],
                sd["blocks.0.attn.out_proj.weight_scale"],
                16,
                torch.float32,
            )
            expected = base_out + 0.7 * (u1 @ d1) + 0.4 * (u2 @ d2)
            with safe_open(str(stacked_out), framework="pt", device="cpu") as f:
                got = dequantize_int8(
                    f.get_tensor("blocks.0.attn.out_proj.weight"),
                    f.get_tensor("blocks.0.attn.out_proj.weight_scale"),
                    16,
                    torch.float32,
                )
            self.assertLess(float((got - expected).norm() / expected.norm()), 0.02)


if __name__ == "__main__":
    unittest.main()
