"""CPU tests for on-the-fly LoRA VRAM budgeting, streaming, cache flushing, and shared `down` deduplication."""

from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import patch

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None


class _Adapter:
    name = "lora"

    def __init__(self, up, down, alpha=None):
        self.weights = (up, down, alpha, None, None, None)


class OnlineLoRAPatch:
    def __init__(self, *entries):
        self.patch = list(entries)

    def __call__(self, weight):
        for strength, adapter, strength_model, offset, transform in self.patch:
            up, down, alpha = adapter.weights[:3]
            scale = strength * (alpha / down.shape[0] if alpha is not None else 1.0)
            update = up @ down
            if transform is not None:
                update = transform(update)
            if offset is None:
                weight = weight * strength_model + scale * update
            else:
                _, start, size = offset
                weight = weight.clone()
                weight[start:start + size] = weight[start:start + size] * strength_model + scale * update
        return weight


if torch is not None:
    class _QuantLinear(nn.Linear):
        layout_type = "TensorCoreINT8Layout"

        def __init__(self, n_in: int, n_out: int):
            super().__init__(n_in, n_out, bias=False)
            self.weight_function = []
            self.bias_function = []

        def forward(self, x):
            if not self.weight_function:
                return F.linear(x, self.weight)
            w = self.weight
            for fn in self.weight_function:
                w = fn(w)
            return F.linear(x, w)


@unittest.skipIf(torch is None, "needs torch")
class LoraMemoryTests(unittest.TestCase):
    def _load(self):
        fake_ck = types.ModuleType("comfy_kitchen")
        with patch.dict(sys.modules, {"comfy_kitchen": fake_ck}):
            from forge_h3.native import lora

            return lora

    def test_shared_down_is_moved_and_projected_once(self):
        lora = self._load()
        torch.manual_seed(0)
        layer = _QuantLinear(32, 64)
        down = torch.randn(8, 32)
        up_gate = torch.randn(32, 8)
        up_up = torch.randn(32, 8)
        # Matches detail.convert_lora's #gate/#up split sharing the exact same down tensor.
        layer.weight_function = [
            OnlineLoRAPatch(
                (1.0, _Adapter(up_gate, down), 1.0, (0, 0, 32), None),
                (1.0, _Adapter(up_up, down), 1.0, (0, 32, 32), None),
            )
        ]
        x = torch.randn(6, 32)
        merged = layer(x)

        moved = lora._move_terms(
            [(down, up_gate, 1.0, 0), (down, up_up, 1.0, 32)],
            device=x.device,
            dtype=torch.float64,
        )
        self.assertIs(moved[0][0], moved[1][0])

        down_calls = 0
        orig_linear = F.linear

        def counting_linear(inp, weight, bias=None):
            nonlocal down_calls
            if weight.shape == down.shape and torch.equal(weight, down):
                down_calls += 1
            return orig_linear(inp, weight, bias)

        with patch.object(lora.F, "linear", side_effect=counting_linear):
            with lora.low_rank(nn.Sequential(layer)):
                out = layer(x)
        self.assertEqual(down_calls, 1)
        self.assertTrue(torch.allclose(out, merged, atol=1e-4))

    def test_low_rank_caches_small_streams_large_and_flushes_on_clear(self):
        lora = self._load()
        torch.manual_seed(1)
        layer = _QuantLinear(16, 32)
        down = torch.randn(4, 16)
        up = torch.randn(32, 4)
        layer.weight_function = [OnlineLoRAPatch((1.0, _Adapter(up, down), 1.0, None, None))]
        x = torch.randn(5, 16)
        merged = layer(x)
        model = nn.Sequential(layer)

        # Small LoRA within budget stays cached.
        with lora.low_rank(model):
            out_cached = layer(x)
        hook = layer.forward
        self.assertTrue(hook.cache_on_device)
        self.assertEqual(len(hook._cache), 1)
        self.assertTrue(torch.allclose(out_cached, merged, atol=1e-4))

        # Budget smaller than unique LoRA bytes disables caching and clears existing cache.
        with patch.object(lora, "CACHE_BUDGET_BYTES", 16):
            with lora.low_rank(model):
                out_stream = layer(x)
        self.assertFalse(hook.cache_on_device)
        self.assertEqual(hook._cache, {})
        self.assertTrue(torch.allclose(out_stream, merged, atol=1e-4))

        # Re-populate cache, then remove LoRA and verify stale cache is flushed.
        with lora.low_rank(model):
            layer(x)
        self.assertEqual(len(hook._cache), 1)
        layer.weight_function = []
        with lora.low_rank(model):
            pass
        self.assertEqual(hook._cache, {})

    def test_reserve_bytes_accounts_for_cached_and_streamed_loras(self):
        lora = self._load()
        root = nn.Module()
        root.fc1 = _QuantLinear(16, 64)
        root.fc2 = _QuantLinear(16, 32)
        # Dummy non-tensor entries preserve exact piece-only reserve behavior.
        dummy_unet = types.SimpleNamespace(
            model=types.SimpleNamespace(diffusion_model=root),
            patches={"diffusion_model.fc2.weight": [1]},
            weight_wrapper_patches={"diffusion_model.fc1.weight": [1]},
        )
        self.assertEqual(lora.reserve_bytes(dummy_unet), 2 * lora.piece_bytes(64))

        down_shared = torch.randn(4, 16)
        up_gate = torch.randn(32, 4)
        up_up = torch.randn(32, 4)
        down_2 = torch.randn(4, 16)
        up_2 = torch.randn(32, 4)
        p1 = OnlineLoRAPatch(
            (1.0, _Adapter(up_gate, down_shared), 1.0, (0, 0, 32), None),
            (1.0, _Adapter(up_up, down_shared), 1.0, (0, 32, 32), None),
        )
        p2 = OnlineLoRAPatch((1.0, _Adapter(up_2, down_2), 1.0, None, None))
        unet = types.SimpleNamespace(
            model=types.SimpleNamespace(diffusion_model=root),
            patches={"diffusion_model.fc2.weight": [p2]},
            weight_wrapper_patches={"diffusion_model.fc1.weight": [p1]},
        )
        fc1_bytes = (down_shared.numel() + up_gate.numel() + up_up.numel()) * 2
        fc2_bytes = (down_2.numel() + up_2.numel()) * 2
        total_bytes = fc1_bytes + fc2_bytes

        self.assertEqual(lora.reserve_bytes(unet), 2 * lora.piece_bytes(64) + total_bytes)
        with patch.object(lora, "CACHE_BUDGET_BYTES", total_bytes - 1):
            self.assertEqual(lora.reserve_bytes(unet), 2 * lora.piece_bytes(64) + max(fc1_bytes, fc2_bytes))

    def test_cache_budget_bytes_adapts_to_vram_and_switches_streaming(self):
        lora = self._load()
        mib = 1024 ** 2
        gib = 1024 ** 3
        with patch.object(lora, "_detect_total_vram_bytes", return_value=None):
            self.assertEqual(lora.cache_budget_bytes(), 1 * gib)
        self.assertEqual(lora.cache_budget_bytes(8 * gib), 256 * mib)
        self.assertEqual(lora.cache_budget_bytes(12 * gib), 256 * mib)
        self.assertEqual(lora.cache_budget_bytes(16 * gib), 512 * mib)
        self.assertEqual(lora.cache_budget_bytes(24 * gib), 1 * gib)
        self.assertEqual(lora.cache_budget_bytes(32 * gib), 5 * gib)
        self.assertEqual(lora.cache_budget_bytes(48 * gib), 13 * gib)
        self.assertEqual(lora.cache_budget_bytes(96 * gib), 16 * gib)

        # Verify dynamic VRAM detection drives both reserve_bytes and low_rank caching vs streaming.
        root = nn.Module()
        root.fc1 = _QuantLinear(16, 32)
        down = torch.randn(4, 16)
        up = torch.randn(32, 4)
        p1 = OnlineLoRAPatch((1.0, _Adapter(up, down), 1.0, None, None))
        root.fc1.weight_function = [p1]
        layer_bytes = (down.numel() + up.numel()) * 2
        unet = types.SimpleNamespace(
            model=types.SimpleNamespace(diffusion_model=root),
            patches={},
            weight_wrapper_patches={"diffusion_model.fc1.weight": [p1]},
        )
        x = torch.randn(4, 16)
        model = nn.Sequential(root.fc1)
        # Under default budget (small LoRA), caches normally; with huge fake tensor bytes via helper patch, streams.
        with patch.object(lora, "_detect_total_vram_bytes", return_value=12 * gib):
            self.assertEqual(lora.reserve_bytes(unet), 2 * lora.piece_bytes(32) + layer_bytes)
            with patch.object(lora, "cache_budget_bytes", return_value=layer_bytes - 1):
                with lora.low_rank(model):
                    root.fc1(x)
                self.assertFalse(root.fc1.forward.cache_on_device)
                self.assertEqual(root.fc1.forward._cache, {})
                self.assertEqual(lora.reserve_bytes(unet), 2 * lora.piece_bytes(32) + layer_bytes)
            with patch.object(lora, "cache_budget_bytes", return_value=layer_bytes):
                with lora.low_rank(model):
                    root.fc1(x)
                self.assertTrue(root.fc1.forward.cache_on_device)
                self.assertEqual(len(root.fc1.forward._cache), 1)


if __name__ == "__main__":
    unittest.main()
