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

    def test_pinned_pool_persistent_two_slot_flat_and_stream_reused_across_steps(self):
        lora = self._load()
        lora.evict_all_caches()

        class _FakeStream:
            def __init__(self, device=None):
                self.device = device

            def wait_event(self, _ev):
                pass

        class _FakeEvent:
            def __init__(self):
                self.records = 0
                self.syncs = 0

            def record(self, _stream):
                self.records += 1

            def synchronize(self):
                self.syncs += 1

        class _FakeStreamCtx:
            def __init__(self, _stream):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

        cur_stream = _FakeStream()
        fake_cuda = types.SimpleNamespace(
            is_available=lambda: True,
            Stream=_FakeStream,
            Event=_FakeEvent,
            stream=lambda s: _FakeStreamCtx(s),
            current_stream=lambda _dev: cur_stream,
        )

        # Create 6 distinct layers (different tensor IDs) so a dict-per-tensor pool would have leaked 6x.
        hooks = []
        for _ in range(6):
            layer = _QuantLinear(16, 32)
            hook = lora.LowRankForward(layer)
            hook.active = True
            hook.cache_on_device = False
            hook.set_terms("k", [(torch.randn(4, 16), torch.randn(32, 4), 1.0, None)])
            hooks.append(hook)

        alloc_calls = []
        orig_empty = torch.empty

        def tracking_empty(*args, **kwargs):
            if kwargs.pop("pin_memory", False):
                alloc_calls.append(args[0])
            return orig_empty(*args, **kwargs)

        try:
            with patch.object(torch, "cuda", fake_cuda), patch.object(torch, "empty", side_effect=tracking_empty):
                with patch.object(lora, "_free_vram_bytes", return_value=10 * 1024**3):
                    pf1 = lora._StreamPrefetcher(hooks, torch.device("cpu"))
                    for i in range(len(hooks) - 1):
                        pf1.prefetch_next(hooks[i], torch.device("cpu"), torch.float32)
                        moved = pf1.take(hooks[i + 1], torch.device("cpu"), torch.float32)
                        self.assertTrue(torch.equal(moved[0][0], hooks[i + 1].terms[0][0]))
                        self.assertTrue(torch.equal(moved[0][1], hooks[i + 1].terms[0][1]))
                    # Only 2 flat pinned buffers were allocated for all 5 prefetched layers.
                    self.assertEqual(len(alloc_calls), 2)
                    pinned_after_step1 = lora._PINNED_POOL.total_pinned_bytes()
                    single_layer_aligned = lora._StreamPrefetcher._staged_bytes_for_terms(hooks[0].terms, torch.float32)
                    self.assertEqual(pinned_after_step1, 2 * single_layer_aligned)

                    # End of step 1: clear() keeps pinned pool and CUDA stream/events alive.
                    pf1.clear()
                    self.assertEqual(lora._PINNED_POOL.total_pinned_bytes(), pinned_after_step1)

                    # Step 2: reuses the exact same stream, events, and pinned buffers with ZERO new allocations.
                    pf2 = lora._StreamPrefetcher(hooks, torch.device("cpu"))
                    self.assertIs(pf2._stream, pf1._stream)
                    self.assertIs(pf2._slot_events, pf1._slot_events)
                    self.assertIs(pf2._pool, pf1._pool)
                    for i in range(len(hooks) - 1):
                        pf2.prefetch_next(hooks[i], torch.device("cpu"), torch.float32)
                        pf2.take(hooks[i + 1], torch.device("cpu"), torch.float32)
                    self.assertEqual(len(alloc_calls), 2)

                    # evict_all_caches() releases pinned buffers and persistent stream/events.
                    lora.evict_all_caches()
                    self.assertEqual(lora._PINNED_POOL.total_pinned_bytes(), 0)
                    self.assertEqual(len(lora._STREAM_RESOURCES), 0)
        finally:
            lora.evict_all_caches()

    def test_prefetch_overlaps_after_original_and_primes_first_streamed_hook(self):
        lora = self._load()
        order: list[str] = []

        class _OrderLinear(_QuantLinear):
            def forward(self, x):
                order.append("original")
                return super().forward(x)

        layer = _OrderLinear(8, 16)
        hook = lora.LowRankForward(layer)
        hook.active = True
        hook.cache_on_device = False
        hook.set_terms("k", [(torch.randn(4, 8), torch.randn(16, 4), 1.0, None)])

        class _FakePrefetcher:
            def take(self, h, dev, dtype):
                order.append("take")
                return lora._move_terms(h.terms, dev, dtype)

            def prefetch_next(self, h, dev, dtype):
                order.append("prefetch_next")

        orig_apply = hook._apply_terms

        def track_apply(out, x, terms):
            order.append("apply_terms")
            return orig_apply(out, x, terms)

        hook.prefetcher = _FakePrefetcher()
        with patch.object(hook, "_apply_terms", side_effect=track_apply):
            hook(torch.randn(4, 8))
        self.assertEqual(order, ["original", "take", "prefetch_next", "apply_terms"])

        # Verify low_rank() primes streamed_hooks[0] when CUDA prefetching is active.
        primed: list = []
        l0 = _QuantLinear(8, 16)
        l1 = _QuantLinear(16, 8)
        l0.weight_function = [OnlineLoRAPatch((1.0, _Adapter(torch.randn(16, 4), torch.randn(4, 8)), 1.0, None, None))]
        l1.weight_function = [OnlineLoRAPatch((1.0, _Adapter(torch.randn(8, 4), torch.randn(4, 16)), 1.0, None, None))]
        model = nn.Sequential(l0, l1)
        model.dtype = torch.bfloat16
        cuda_dev = torch.device("cuda:0")
        fake_weight = types.SimpleNamespace(device=cuda_dev)
        orig_getattr = getattr

        class _CapturePrefetcher:
            def __init__(self, hooks, dev, vram_est=None):
                self.hooks = list(hooks)

            def prefetch_hook(self, target, dev, dtype):
                primed.append((target, dev, dtype))

            def clear(self):
                pass

        with (
            patch.object(lora, "CACHE_BUDGET_BYTES", 0),
            patch.object(lora, "_free_vram_bytes", return_value=0),
            patch.object(lora.torch.cuda, "is_available", return_value=True),
            patch.object(lora, "_StreamPrefetcher", _CapturePrefetcher),
            patch.object(
                lora,
                "getattr",
                side_effect=lambda obj, name, *d: fake_weight if (name == "weight" and obj in (l0, l1)) else orig_getattr(obj, name, *d),
                create=True,
            ),
        ):
            with lora.low_rank(model):
                pass
        self.assertEqual(len(primed), 1)
        self.assertIs(primed[0][0], l0.forward)
        self.assertEqual(primed[0][1], cuda_dev)
        self.assertEqual(primed[0][2], torch.bfloat16)

    def test_vram_estimate_skips_driver_queries_until_approaching_floor(self):
        lora = self._load()
        dev = torch.device("cuda:0")
        alloc_val = [1000 * 1024**2]
        driver_calls = []

        def fake_free(_dev):
            driver_calls.append(True)
            return 600 * 1024**2

        with (
            patch.object(lora.torch.cuda, "memory_allocated", side_effect=lambda _d: alloc_val[0]),
            patch.object(lora, "_free_vram_bytes", side_effect=fake_free),
        ):
            est = lora._VramEstimate(dev, initial_free=4096 * 1024**2)
            # Plenty of headroom -> uses delta only, zero driver queries.
            alloc_val[0] += 512 * 1024**2
            free1 = est.free_bytes(floor_bytes=1024 * 1024**2)
            self.assertEqual(free1, (4096 - 512) * 1024**2)
            self.assertEqual(len(driver_calls), 0)

            # Allocated grows near floor + margin -> triggers one driver re-query and re-anchors.
            alloc_val[0] += 2600 * 1024**2
            free2 = est.free_bytes(floor_bytes=1024 * 1024**2)
            self.assertEqual(free2, 600 * 1024**2)
            self.assertEqual(len(driver_calls), 1)

    def test_plain_loras_keyed_on_tensor_identity_preserves_cache_across_cloned_wrappers(self):
        lora = self._load()
        torch.manual_seed(11)
        layer = _QuantLinear(16, 32)
        up = torch.randn(32, 4)
        down = torch.randn(4, 16)
        x = torch.randn(5, 16)
        model = nn.Sequential(layer)

        # Wrapper 1 populates GPU/device cache.
        layer.weight_function = [OnlineLoRAPatch((0.8, _Adapter(up, down, alpha=8.0), 1.0, None, None))]
        with lora.low_rank(model):
            out1 = layer(x)
        cached_terms_1 = layer.forward._cache[(x.device, x.dtype)]

        # Cloned wrapper (brand new OnlineLoRAPatch + _Adapter objects) with identical tensors preserves cache.
        layer.weight_function = [OnlineLoRAPatch((0.8, _Adapter(up, down, alpha=8.0), 1.0, None, None))]
        with lora.low_rank(model):
            out2 = layer(x)
        self.assertIs(layer.forward._cache[(x.device, x.dtype)], cached_terms_1)
        self.assertTrue(torch.equal(out1, out2))

        # SwapHalves wrapper also keeps a stable key across cloned wrappers.
        layer.weight_function = [OnlineLoRAPatch((0.8, _Adapter(up, down, alpha=8.0), 1.0, None, lora.SWAP_HALVES))]
        with lora.low_rank(model):
            out_swap1 = layer(x)
        cached_swap = layer.forward._cache[(x.device, x.dtype)]
        layer.weight_function = [OnlineLoRAPatch((0.8, _Adapter(up, down, alpha=8.0), 1.0, None, lora.SWAP_HALVES))]
        with lora.low_rank(model):
            out_swap2 = layer(x)
        self.assertIs(layer.forward._cache[(x.device, x.dtype)], cached_swap)
        self.assertTrue(torch.equal(out_swap1, out_swap2))

        # Changing strength invalidates the key and updates output.
        layer.weight_function = [OnlineLoRAPatch((1.5, _Adapter(up, down, alpha=8.0), 1.0, None, lora.SWAP_HALVES))]
        with lora.low_rank(model):
            out_swap3 = layer(x)
        self.assertIsNot(layer.forward._cache[(x.device, x.dtype)], cached_swap)
        self.assertFalse(torch.allclose(out_swap2, out_swap3))

    def test_add_update_fused_addmm_numerical_parity_and_fallback(self):
        lora = self._load()
        torch.manual_seed(12)
        for dtype, atol in ((torch.float32, 1e-5), (torch.bfloat16, 5e-2), (torch.float16, 5e-3)):
            low = torch.randn(19, 4, dtype=dtype)
            up = torch.randn(6, 4, dtype=dtype)
            for row in (None, 3):
                base = torch.randn(19, 12, dtype=dtype) if row is not None else torch.randn(19, 6, dtype=dtype)
                got = lora._add_update(base.clone(), low, up, 0.7, row)
                expected = base.clone()
                target = expected if row is None else expected[:, row:row + 6]
                target += (0.7 * (low.float() @ up.float().t())).to(dtype)
                self.assertTrue(torch.allclose(got, expected, atol=atol, rtol=1e-2), f"{dtype} row={row}")
                if row is not None:
                    self.assertTrue(torch.equal(got[:, :3], base[:, :3]))
                    self.assertTrue(torch.equal(got[:, 9:], base[:, 9:]))

        # Fallback path: 3D tensor or mismatched dtype still matches reference.
        low3 = torch.randn(2, 7, 4)
        up = torch.randn(6, 4)
        base3 = torch.randn(2, 7, 6)
        got3 = lora._add_update(base3.clone(), low3, up, 0.5, None)
        self.assertTrue(torch.allclose(got3, base3 + 0.5 * (low3 @ up.t()), atol=1e-5))

        low_f16 = torch.randn(7, 4, dtype=torch.float16)
        up_f16 = torch.randn(6, 4, dtype=torch.float16)
        base_f32 = torch.randn(7, 6, dtype=torch.float32)
        got_mix = lora._add_update(base_f32.clone(), low_f16, up_f16, 0.5, None)
        expected_mix = base_f32 + (F.linear(low_f16, up_f16) * 0.5).to(torch.float32)
        self.assertTrue(torch.allclose(got_mix, expected_mix, atol=1e-5))

    def test_reserve_bytes_caps_workspace_for_wide_layers(self):
        lora = self._load()
        self.assertEqual(lora.ROWS, 4096)
        # Wide H3 mlp.fc1 (28672) caps to 16 MiB per piece (32 MiB total) instead of ~940 MiB.
        self.assertEqual(lora.piece_bytes(28672), 16 * 1024 * 1024)
        root = nn.Module()
        root.fc1 = _QuantLinear(5376, 28672)
        unet = types.SimpleNamespace(
            model=types.SimpleNamespace(diffusion_model=root),
            patches={},
            weight_wrapper_patches={"diffusion_model.fc1.weight": [1]},
        )
        self.assertEqual(lora.reserve_bytes(unet), 32 * 1024 * 1024)

    def test_stage_chunked_transfers_once_and_prefetches_on_exit(self):
        lora = self._load()
        torch.manual_seed(13)
        layer = _QuantLinear(16, 24)
        down = torch.randn(4, 16)
        up = torch.randn(24, 4)
        layer.weight_function = [OnlineLoRAPatch((0.6, _Adapter(up, down), 1.0, None, None))]
        x = torch.randn(35, 16)
        expected = layer(x)

        take_calls = 0
        prefetch_calls = 0

        class _CountingPrefetcher:
            def take(self, hook, dev, dtype):
                nonlocal take_calls
                take_calls += 1
                return lora._move_terms(hook.terms, dev, dtype)

            def prefetch_next(self, hook, dev, dtype):
                nonlocal prefetch_calls
                prefetch_calls += 1

            def clear(self):
                pass

        move_calls = 0
        orig_move = lora._move_terms

        def counting_move(*args, **kwargs):
            nonlocal move_calls
            move_calls += 1
            return orig_move(*args, **kwargs)

        with patch.object(lora, "CACHE_BUDGET_BYTES", 0), patch.object(lora, "_move_terms", side_effect=counting_move):
            with lora.low_rank(nn.Sequential(layer)):
                layer.forward.prefetcher = _CountingPrefetcher()
                parts = []
                with lora.stage_chunked((layer,), x.device, x.dtype):
                    for start in range(0, x.shape[0], 8):
                        parts.append(layer(x[start:start + 8]))
                self.assertIsNone(layer.forward._staged_terms)
        actual = torch.cat(parts, dim=0)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-4))
        # 5 chunks ran, but take()/_move_terms() and prefetch_next() each executed exactly ONCE.
        self.assertEqual(take_calls, 1)
        self.assertEqual(move_calls, 1)
        self.assertEqual(prefetch_calls, 1)

    def test_live_budget_respects_forge_extra_reserved_memory(self):
        lora = self._load()
        torch.manual_seed(17)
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
        activation_reserve = int(4.0 * 1024**3)
        forge_extra = 700 * 1024 * 1024  # Windows 24 GB Forge Neo extra_reserved_memory()
        avail = int(8.0 * 1024**3)
        expected_pad = forge_extra + 128 * 1024 * 1024
        expected_budget = avail - (activation_reserve + expected_pad)
        expected_mid_floor = max(lora.FREE_VRAM_FLOOR_BYTES, activation_reserve - lora.ACTIVATION_SAFETY_PAD_BYTES)

        fake_engine = types.SimpleNamespace(
            video_sampling_memory=lambda _gen, *, attention_mode="default": activation_reserve,
            still_sampling_memory=lambda _gen: 0,
        )
        orig_getattr = getattr
        with (
            patch.dict(sys.modules, {"forge_h3.native.engine": fake_engine}),
            patch.object(lora, "_free_vram_bytes", return_value=avail),
            patch.object(lora, "_forge_extra_reserved_bytes", return_value=forge_extra),
            patch.object(
                lora,
                "getattr",
                side_effect=lambda obj, name, *d: fake_weight if (name == "weight" and obj in layers) else orig_getattr(obj, name, *d),
                create=True,
            ),
            patch.object(
                lora,
                "_terms_weight_bytes",
                side_effect=lambda terms, seen=None, element_size=2: expected_budget // 2 if seen is not None else 128,
            ),
        ):
            with lora.low_rank(model):
                stats = lora.last_stats()
                self.assertTrue(all(layer.forward.min_free_bytes == expected_mid_floor for layer in layers))
                self.assertEqual([layer.forward.cache_on_device for layer in layers], [True, True, False, False])

        self.assertEqual(stats["budget_bytes"], expected_budget)
        self.assertEqual(stats["activation_reserve_bytes"], activation_reserve)


if __name__ == "__main__":
    unittest.main()
