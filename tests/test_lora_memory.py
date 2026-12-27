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

    def test_greedy_partial_caching_and_stats(self):
        lora = self._load()
        torch.manual_seed(2)
        layers = [_QuantLinear(16, 16) for _ in range(4)]
        layer_bytes = (4 * 16 + 16 * 4) * 2
        for layer in layers:
            down = torch.randn(4, 16)
            up = torch.randn(16, 4)
            layer.weight_function = [OnlineLoRAPatch((1.0, _Adapter(up, down), 1.0, None, None))]
        x = torch.randn(3, 16)
        model = nn.Sequential(*layers)
        merged = model(x)

        # Budget fits 2.5 layers -> first 2 cached, last 2 streamed.
        budget = int(layer_bytes * 2.5)
        with patch.object(lora, "CACHE_BUDGET_BYTES", budget):
            with lora.low_rank(model):
                out = model(x)
        self.assertTrue(torch.allclose(out, merged, atol=1e-4))
        self.assertTrue(layers[0].forward.cache_on_device)
        self.assertTrue(layers[1].forward.cache_on_device)
        self.assertFalse(layers[2].forward.cache_on_device)
        self.assertFalse(layers[3].forward.cache_on_device)
        self.assertEqual(len(layers[0].forward._cache), 1)
        self.assertEqual(len(layers[1].forward._cache), 1)
        self.assertEqual(layers[2].forward._cache, {})
        self.assertEqual(layers[3].forward._cache, {})
        stats = lora.last_stats()
        self.assertEqual(stats["layers"], 4)
        self.assertEqual(stats["cached_layers"], 2)
        self.assertEqual(stats["streamed_layers"], 2)
        self.assertEqual(stats["cached_bytes"], 2 * layer_bytes)
        self.assertFalse(stats["cached"])

    def test_live_free_vram_scales_budget_and_evicts_under_pressure(self):
        lora = self._load()
        torch.manual_seed(3)
        layers = [_QuantLinear(16, 16) for _ in range(3)]
        for layer in layers:
            down = torch.randn(4, 16)
            up = torch.randn(16, 4)
            layer.weight_function = [OnlineLoRAPatch((1.0, _Adapter(up, down), 1.0, None, None))]
        x = torch.randn(2, 16)
        model = nn.Sequential(*layers)
        layer_bytes = (4 * 16 + 16 * 4) * 2
        cuda_dev = torch.device("cuda:0")

        # Simulate resident CUDA weights while keeping tensors on CPU for execution.
        fake_weight = types.SimpleNamespace(device=cuda_dev)
        with patch.object(lora, "_free_vram_bytes", return_value=lora.FREE_VRAM_FLOOR_BYTES + 4 * layer_bytes):
            with patch.object(lora, "cache_budget_bytes", return_value=1):
                with patch.object(lora, "_DEFAULT_CACHE_BUDGET_BYTES", lora.CACHE_BUDGET_BYTES):
                    with patch.object(lora, "_detect_total_vram_bytes", return_value=24 * 1024**3):
                        orig_getattr = getattr
                        # Run low_rank with dev resolved to cuda:0 via a patched weight check.
                        for layer in layers:
                            layer._orig_w = layer.weight
                        with patch.object(lora, "getattr", side_effect=lambda obj, name, *d: fake_weight if (name == "weight" and obj in layers) else orig_getattr(obj, name, *d), create=True):
                            with lora.low_rank(model):
                                stats_ok = lora.last_stats()
                        self.assertEqual(stats_ok["cached_layers"], 3)
                        self.assertGreater(stats_ok["budget_bytes"], 1)

        # Now populate real CPU caches and drop live free VRAM below floor -> auto-evicts all.
        with lora.low_rank(model):
            model(x)
        self.assertEqual(sum(len(layer.forward._cache) for layer in layers), 3)
        with patch.object(lora, "_free_vram_bytes", return_value=lora.FREE_VRAM_FLOOR_BYTES // 2):
            orig_getattr = getattr
            with patch.object(lora, "getattr", side_effect=lambda obj, name, *d: fake_weight if (name == "weight" and obj in layers) else orig_getattr(obj, name, *d), create=True):
                with lora.low_rank(model):
                    stats_low = lora.last_stats()
        self.assertEqual(stats_low["cached_layers"], 0)
        self.assertEqual(stats_low["streamed_layers"], 3)
        self.assertEqual(sum(len(layer.forward._cache) for layer in layers), 0)

    def test_mid_pass_floor_guard_refuses_pin(self):
        lora = self._load()
        torch.manual_seed(4)
        layer = _QuantLinear(16, 32)
        layer.weight_function = [OnlineLoRAPatch((1.0, _Adapter(torch.randn(32, 4), torch.randn(4, 16)), 1.0, None, None))]
        x = torch.randn(2, 16)
        model = nn.Sequential(layer)
        with lora.low_rank(model):
            self.assertTrue(layer.forward.cache_on_device)
            with patch.object(lora, "_free_vram_bytes", return_value=lora.FREE_VRAM_FLOOR_BYTES - 1):
                layer(x)
        self.assertFalse(layer.forward.cache_on_device)
        self.assertEqual(layer.forward._cache, {})
        self.assertEqual(layer.forward.cached_bytes, 0)

    def test_mid_step_oom_evicts_caches_and_retries_once(self):
        lora = self._load()
        torch.manual_seed(5)
        l0 = _QuantLinear(16, 32)
        l1 = _QuantLinear(32, 16)
        l0.weight_function = [OnlineLoRAPatch((1.0, _Adapter(torch.randn(32, 4), torch.randn(4, 16)), 1.0, None, None))]
        l1.weight_function = [OnlineLoRAPatch((1.0, _Adapter(torch.randn(16, 4), torch.randn(4, 32)), 1.0, None, None))]
        x = torch.randn(2, 16)
        model = nn.Sequential(l0, l1)
        merged = model(x)

        before_evictions = lora._EVICTION_COUNT
        with lora.low_rank(model):
            # Populate layer 0 cache first, then inject a one-shot OOM on layer 1.
            h0 = l0(x)
            self.assertEqual(len(l0.forward._cache), 1)
            orig_apply = l1.forward._apply_terms
            calls = {"n": 0}

            def flaky_apply(out, inp, terms):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("CUDA out of memory. Tried to allocate 256.00 MiB")
                return orig_apply(out, inp, terms)

            with patch.object(l1.forward, "_apply_terms", side_effect=flaky_apply):
                out = l1(h0)
        self.assertEqual(calls["n"], 2)
        self.assertEqual(l0.forward._cache, {})
        self.assertFalse(l1.forward.cache_on_device)
        self.assertEqual(lora._EVICTION_COUNT, before_evictions + 1)
        self.assertTrue(torch.allclose(out, merged, atol=1e-4))

    def test_end_sampling_evicts_all_cached_loras(self):
        from pathlib import Path

        import forge_stubs

        lora = self._load()
        stubs = forge_stubs.engine_modules()
        backend_mod = stubs["backend"]
        for name in ("loader", "memory_management"):
            mod = types.ModuleType(f"backend.{name}")
            setattr(backend_mod, name, mod)
            stubs.setdefault(f"backend.{name}", mod)
        stubs.setdefault("backend.nn", types.ModuleType("backend.nn"))
        stubs.setdefault("backend.nn.krea", types.ModuleType("backend.nn.krea"))
        stubs["backend.nn"].krea = stubs["backend.nn.krea"]
        stubs.setdefault("backend.nn.llm", types.ModuleType("backend.nn.llm"))
        stubs.setdefault("backend.nn.llm.llama", types.ModuleType("backend.nn.llm.llama"))
        stubs["backend.nn.llm"].llama = stubs["backend.nn.llm.llama"]
        ops_mod = stubs.setdefault("backend.operations", types.ModuleType("backend.operations"))
        ops_mod.using_forge_operations = lambda *a, **k: None
        stubs.setdefault("backend.sampling", types.ModuleType("backend.sampling"))
        stubs.setdefault("backend.sampling.condition", types.ModuleType("backend.sampling.condition"))
        stubs["backend.sampling"].condition = stubs["backend.sampling.condition"]
        sd_mod = stubs.setdefault("backend.state_dict", types.ModuleType("backend.state_dict"))
        sd_mod.load_state_dict = lambda *a, **k: {}
        hf_mod = stubs.setdefault("huggingface_guess", types.ModuleType("huggingface_guess"))
        hf_mod.detection = types.SimpleNamespace()
        hf_mod.model_list = types.SimpleNamespace()
        tr_mod = stubs.setdefault("transformers", types.ModuleType("transformers"))
        tr_mu = stubs.setdefault("transformers.modeling_utils", types.ModuleType("transformers.modeling_utils"))
        tr_mu.no_init_weights = lambda: None
        tr_mod.modeling_utils = tr_mu

        native_dir = Path(__file__).resolve().parent.parent / "forge_h3" / "native"
        native_pkg = types.ModuleType("forge_h3.native")
        native_pkg.__path__ = [str(native_dir)]
        native_pkg.__package__ = "forge_h3.native"
        native_pkg.lora = lora
        stubs["forge_h3.native"] = native_pkg
        stubs["forge_h3.native.lora"] = lora

        plain_siblings = (
            "filebacked", "gguf_vision", "h3_image", "model", "oom_diag", "ph3",
            "platos_key", "quanto", "release", "sol_vae", "steppe", "taeh3",
        )
        for name in plain_siblings:
            mod = types.ModuleType(f"forge_h3.native.{name}")
            setattr(native_pkg, name, mod)
            stubs[f"forge_h3.native.{name}"] = mod

        named_siblings = {
            "progress": {"stop": lambda: None, "reset_live_preview_step": lambda: None, "start": lambda: None},
            "engine": {"MiniMaxH3Engine": object},
            "islands": {"floating_dtype": None, "fp32_islands": None, "restore_fp32": None},
            "text_encoder": {"PH3ImageQwen3VL": object, "Qwen3VL32B": object},
            "transformer": {"MiniMaxH3Model": object},
            "vae": {"AutoencoderMiniMaxH3": object},
        }
        for name, attrs in named_siblings.items():
            mod = forge_stubs.module(f"forge_h3.native.{name}", **attrs)
            setattr(native_pkg, name, mod)
            stubs[f"forge_h3.native.{name}"] = mod

        saved_patches = sys.modules.pop("forge_h3.native.patches", None)
        try:
            with patch.dict(sys.modules, stubs):
                from forge_h3.native import patches

                torch.manual_seed(6)
                layer = _QuantLinear(16, 32)
                layer.weight_function = [OnlineLoRAPatch((1.0, _Adapter(torch.randn(32, 4), torch.randn(4, 16)), 1.0, None, None))]
                x = torch.randn(2, 16)
                model = nn.Sequential(layer)
                with lora.low_rank(model):
                    layer(x)
                self.assertEqual(len(layer.forward._cache), 1)
                self.assertGreater(layer.forward.cached_bytes, 0)

                with patch.object(patches.progress, "stop"):
                    patches.end_sampling()
                self.assertEqual(layer.forward._cache, {})
                self.assertEqual(layer.forward.cached_bytes, 0)
        finally:
            sys.modules.pop("forge_h3.native.patches", None)
            if saved_patches is not None:
                sys.modules["forge_h3.native.patches"] = saved_patches

    def test_stream_prefetcher_overlap_dedup_low_vram_and_clear(self):
        lora = self._load()
        events_log: list[str] = []

        class _FakeStream:
            def __init__(self, device=None):
                self.device = device

            def wait_event(self, ev):
                events_log.append(f"wait:{ev.idx}")

        class _FakeEvent:
            _next_idx = 0

            def __init__(self):
                self.idx = _FakeEvent._next_idx
                _FakeEvent._next_idx += 1

            def record(self, _stream):
                events_log.append(f"record:{self.idx}")

            def synchronize(self):
                events_log.append(f"sync:{self.idx}")

        class _FakeStreamCtx:
            def __init__(self, _stream):
                pass

            def __enter__(self):
                events_log.append("enter_stream")
                return self

            def __exit__(self, *_exc):
                events_log.append("exit_stream")
                return False

        cur_stream = _FakeStream()
        fake_cuda = types.SimpleNamespace(
            is_available=lambda: True,
            Stream=_FakeStream,
            Event=_FakeEvent,
            stream=lambda s: _FakeStreamCtx(s),
            current_stream=lambda _dev: cur_stream,
        )

        # Build two hooks; hook1 shares one `down` tensor across two terms.
        l0 = _QuantLinear(8, 16)
        l1 = _QuantLinear(8, 16)
        h0 = lora.LowRankForward(l0)
        h1 = lora.LowRankForward(l1)
        h0.active = h1.active = True
        h0.cache_on_device = h1.cache_on_device = False
        shared_down = torch.randn(4, 8)
        up_a = torch.randn(8, 4)
        up_b = torch.randn(8, 4)
        h0.set_terms("k0", [(torch.randn(4, 8), torch.randn(16, 4), 1.0, None)])
        h1.set_terms("k1", [(shared_down, up_a, 1.0, 0), (shared_down, up_b, 1.0, 8)])

        staged_ids: list[int] = []
        orig_empty = torch.empty

        def cpu_empty(*args, **kwargs):
            # Disable real pin_memory on CPU-only test runners.
            kwargs.pop("pin_memory", None)
            return orig_empty(*args, **kwargs)

        with patch.object(torch, "cuda", fake_cuda), patch.object(torch, "empty", side_effect=cpu_empty):
            pf = lora._StreamPrefetcher([h0, h1], torch.device("cpu"))
            orig_stage = pf._pool.stage

            def counting_stage(slot_idx, tensor, dtype):
                staged_ids.append(id(tensor))
                return orig_stage(slot_idx, tensor, dtype)

            pf._pool.stage = counting_stage
            with patch.object(lora, "_free_vram_bytes", return_value=10 * 1024**3):
                pf.prefetch_next(h0, torch.device("cpu"), torch.float32)
            # Shared `down` is staged exactly once (plus up_a and up_b = 3 tensors total).
            self.assertEqual(len(staged_ids), 3)
            self.assertIn("record:0", events_log)
            moved = pf.take(h1, torch.device("cpu"), torch.float32)
            self.assertIs(moved[0][0], moved[1][0])
            self.assertIn("wait:0", events_log)

            # Low VRAM skips prefetch so take() falls back cleanly to synchronous _move_terms.
            events_log.clear()
            with patch.object(lora, "_free_vram_bytes", return_value=1024):
                pf.prefetch_next(h0, torch.device("cpu"), torch.float32)
            self.assertNotIn("enter_stream", events_log)
            fallback = pf.take(h1, torch.device("cpu"), torch.float32)
            self.assertIs(fallback[0][0], fallback[1][0])

            # clear() synchronizes recorded events and drops staging buffers.
            events_log.clear()
            pf.clear()
            self.assertIn("sync:0", events_log)
            self.assertEqual(pf._pending, {})
            self.assertEqual(pf._hooks, [])

    def test_live_budget_subtracts_sampling_activation_reserve(self):
        lora = self._load()
        torch.manual_seed(9)
        layers = [_QuantLinear(16, 16) for _ in range(4)]
        for layer in layers:
            layer.weight_function = [OnlineLoRAPatch((1.0, _Adapter(torch.randn(16, 4), torch.randn(4, 16)), 1.0, None, None))]
        model = nn.Sequential(*layers)
        model.generation = types.SimpleNamespace(
            shapes=types.SimpleNamespace(video=(1, 24, 22, 72, 128)),
            veda=object(),
            sparse=None,
        )
        cuda_dev = torch.device("cuda:0")
        fake_weight = types.SimpleNamespace(device=cuda_dev)
        # Reproduce the 2048x1152x73f Veda reserve (~4.17 GiB) with ~7.5 GiB free at step start.
        activation_reserve = int(4.17 * 1024**3)
        avail = int(7.5 * 1024**3)
        layer_bytes = (4 * 16 + 16 * 4) * 2
        seen_modes = []

        def fake_video_mem(_gen, *, attention_mode="default"):
            seen_modes.append(attention_mode)
            return activation_reserve

        fake_engine = types.SimpleNamespace(
            video_sampling_memory=fake_video_mem,
            still_sampling_memory=lambda _gen: 0,
        )
        orig_getattr = getattr
        with (
            patch.dict(sys.modules, {"forge_h3.native.engine": fake_engine}),
            patch.object(lora, "_free_vram_bytes", return_value=avail),
            patch.object(
                lora,
                "getattr",
                side_effect=lambda obj, name, *d: fake_weight if (name == "weight" and obj in layers) else orig_getattr(obj, name, *d),
                create=True,
            ),
        ):
            # Force only 2 layers to fit once activation_reserve + pad is subtracted (and check exact budget math).
            pad = lora.ACTIVATION_SAFETY_PAD_BYTES
            expected_budget = avail - (activation_reserve + pad)
            with patch.object(lora, "_terms_weight_bytes", side_effect=lambda terms, seen=None, element_size=2: expected_budget // 2 if seen is not None else layer_bytes):
                with lora.low_rank(model):
                    stats = lora.last_stats()
                    expected_mid_floor = max(lora.FREE_VRAM_FLOOR_BYTES, activation_reserve - pad)
                    self.assertTrue(all(layer.forward.min_free_bytes == expected_mid_floor for layer in layers))
                    self.assertEqual([layer.forward.cache_on_device for layer in layers], [True, True, False, False])

        self.assertEqual(seen_modes, ["veda"])
        self.assertEqual(stats["budget_bytes"], expected_budget)
        self.assertEqual(stats["activation_reserve_bytes"], activation_reserve)
        self.assertEqual(stats["cached_layers"], 2)
        self.assertEqual(stats["streamed_layers"], 2)
        self.assertTrue(all(layer.forward.min_free_bytes == lora.FREE_VRAM_FLOOR_BYTES for layer in layers))

        # Verify oom_diag prints partial X/Y (Z MB) instead of "streaming".
        from forge_h3.native import oom_diag

        report = oom_diag.collect_report(
            RuntimeError("CUDA out of memory"),
            lora_stats=stats,
            phase_name="dit_blocks",
            cuda_stats=None,
            sys_ram=None,
            loaded_models=[],
            progress_text="",
            live_preview="",
            engine=None,
        )
        self.assertIn("partial 2/4", report)


if __name__ == "__main__":
    unittest.main()
