"""Unit tests for opt-in 1-block-ahead async block prefetch (native/block_prefetch.py)."""

from __future__ import annotations

import dataclasses
import types
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn

from forge_h3 import integration, panel_args, sampling_setup
from forge_h3.native import block_prefetch, lora, oom_recovery, release
from forge_h3.native.streams import Generation, stream_shapes


class _FakeEvent:
    _next_id = 0

    def __init__(self, log: list[str] | None = None):
        _FakeEvent._next_id += 1
        self.eid = _FakeEvent._next_id
        self.log = log
        self.recorded_on: str | None = None

    def record(self, stream):
        self.recorded_on = stream.name
        if self.log is not None:
            self.log.append(f"event_record:{self.eid}:{stream.name}")

    def synchronize(self):
        if self.log is not None:
            self.log.append(f"event_sync:{self.eid}:{self.recorded_on}")


class _FakeStream:
    def __init__(self, name: str, log: list[str]):
        self.name = name
        self.log = log

    def __enter__(self):
        self.log.append(f"enter:{self.name}")
        return self

    def __exit__(self, *exc):
        self.log.append(f"exit:{self.name}")
        return False

    def wait_event(self, event):
        self.log.append(f"wait:{self.name}:ev{event.eid}({event.recorded_on})")


@dataclasses.dataclass
class _FakeQParams:
    scale: torch.Tensor
    zero: int = 0


class _FakeQuantizedTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, qdata: torch.Tensor, layout_cls, params: _FakeQParams):
        inst = torch.Tensor._make_subclass(cls, qdata, require_grad=False)
        inst._qdata = qdata
        inst._layout_cls = layout_cls
        inst._params = params
        return inst

    def pin_memory(self, device=None):
        # Simulate comfy-kitchen QuantizedTensor raising on direct pin_memory so fallback rebuild path is tested.
        raise NotImplementedError("QuantizedTensor.pin_memory unavailable")


class _FakeGGUFParam(torch.Tensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor):
        inst = torch.Tensor._make_subclass(cls, data, require_grad=False)
        inst.gguf_cls = "Q4_K"
        return inst


class _RecordSpyTensor:
    pass


class _TinyBlock(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.lin = nn.Linear(dim, dim, bias=True)
        self.register_buffer("scale_buf", torch.ones(dim))

    def forward(self, x):
        return self.lin(x) * self.scale_buf


class BlockPrefetchTests(unittest.TestCase):
    def setUp(self):
        block_prefetch.clear_pinned_cache()
        _FakeEvent._next_id = 0

    def tearDown(self):
        block_prefetch.clear_pinned_cache()

    def test_panel_async_prefetch_abi_and_default(self):
        import gradio as gr

        from forge_h3 import ui

        self.assertEqual(panel_args.PANEL_ASYNC_PREFETCH, 67)
        self.assertFalse(panel_args.panel_async_prefetch([None] * 67))
        self.assertFalse(panel_args.panel_async_prefetch([None] * 67 + [False]))
        self.assertTrue(panel_args.panel_async_prefetch([None] * 67 + [True]))
        with gr.Blocks():
            panel = ui.Panel(False)
        self.assertTrue(panel.async_prefetch.value)
        self.assertIn("h3-bar-check", getattr(panel.async_prefetch, "elem_classes", ()) or ())
        self.assertTrue(getattr(panel.async_prefetch, "do_not_save_to_config", False))
        self.assertIs(panel.inputs[panel_args.PANEL_ASYNC_PREFETCH], panel.async_prefetch)

    def test_fast_path_noop_when_disabled_or_all_resident(self):
        blocks = [_TinyBlock() for _ in range(3)]
        order: list[int] = []
        stream_calls = 0

        def _sf(_dev):
            nonlocal stream_calls
            stream_calls += 1
            return _FakeStream("compute", []), _FakeStream("copy", [])

        # Disabled -> zero stream creation
        block_prefetch.run_blocks(
            blocks,
            lambda i, _b: order.append(i),
            device=torch.device("cpu"),
            lora_dtype=torch.float16,
            enabled=False,
            stream_factory=_sf,
        )
        self.assertEqual(order, [0, 1, 2])
        self.assertEqual(stream_calls, 0)

        # Enabled, all blocks already on target device (CPU == CPU) -> zero stream creation
        order.clear()
        block_prefetch.run_blocks(
            blocks,
            lambda i, _b: order.append(i),
            device=torch.device("cpu"),
            lora_dtype=torch.float16,
            enabled=True,
            stream_factory=_sf,
        )
        self.assertEqual(order, [0, 1, 2])
        self.assertEqual(stream_calls, 0)

    def test_double_buffered_pipeline_ordering_and_restore(self):
        log: list[str] = []
        compute_stream = _FakeStream("compute", log)
        copy_stream = _FakeStream("copy", log)
        blocks = [_TinyBlock(4) for _ in range(4)]
        orig_weights = [b.lin.weight for b in blocks]
        orig_bufs = [b.scale_buf for b in blocks]
        moved_records: list[tuple[str, str]] = []
        run_order: list[int] = []

        # Treat meta as the simulated "GPU" target device; block 0 is resident, blocks 1..3 are offloaded on CPU.
        blocks[0].lin._parameters["weight"] = nn.Parameter(torch.zeros(4, 4, device="meta"), requires_grad=False)
        blocks[0].lin._parameters["bias"] = nn.Parameter(torch.zeros(4, device="meta"), requires_grad=False)
        blocks[0]._buffers["scale_buf"] = torch.ones(4, device="meta")

        def _fake_move(src: torch.Tensor, _dev: torch.device, dtype=None):
            log.append(f"copy:{tuple(src.shape)}")
            t = src.clone() if dtype is None else src.to(dtype=dtype).clone()
            orig_record = getattr(t, "record_stream", None)
            del orig_record
            # Track record_stream calls directly
            t_dict = {"called_with": None}

            def _rec(s):
                t_dict["called_with"] = s.name
                moved_records.append((str(tuple(t.shape)), s.name))

            t.record_stream = _rec  # type: ignore[attr-defined]
            return t

        def _fake_pin(t: torch.Tensor):
            raw = t.data if type(t) is nn.Parameter else t
            return raw.clone(), True

        def _run_block(i: int, b: _TinyBlock):
            log.append(f"run:{i}")
            run_order.append(i)
            # Inside offloaded block execution, parameters must have been swapped to copied tensors.
            if i >= 1:
                self.assertIsNot(b.lin.weight, orig_weights[i])
                self.assertIsNot(b.scale_buf, orig_bufs[i])

        block_prefetch.run_blocks(
            blocks,
            _run_block,
            device=torch.device("meta"),
            lora_dtype=torch.float32,
            enabled=True,
            stream_factory=lambda _d: (compute_stream, copy_stream),
            event_factory=lambda: _FakeEvent(log),
            pin_fn=_fake_pin,
            move_fn=_fake_move,
        )

        self.assertEqual(run_order, [0, 1, 2, 3])
        # Exact original CPU parameter/buffer identity restored after step
        for i in range(1, 4):
            self.assertIs(blocks[i].lin.weight, orig_weights[i])
            self.assertIs(blocks[i].scale_buf, orig_bufs[i])

        # Resident block 0 prefetches offloaded block 1 BEFORE run:0
        first_copy = next(idx for idx, e in enumerate(log) if e.startswith("copy:"))
        run0_idx = log.index("run:0")
        self.assertLess(first_copy, run0_idx)

        # Offloaded block 1 waits on copy ready event, then triggers copy for block 2 BEFORE run:1
        run1_idx = log.index("run:1")
        wait_compute_idx = next(idx for idx, e in enumerate(log) if e.startswith("wait:compute:"))
        self.assertLess(wait_compute_idx, run1_idx)

        # Copy stream waits on compute's done event before reusing/allocating for block 3+
        copy_waits = [e for e in log if e.startswith("wait:copy:")]
        self.assertGreaterEqual(len(copy_waits), 1)
        self.assertTrue(all("(compute)" in w for w in copy_waits))

        # Every moved tensor had record_stream called with compute stream
        self.assertGreater(len(moved_records), 0)
        self.assertTrue(all(name == "compute" for _shape, name in moved_records))

    def test_quantized_tensor_rebuild_and_gguf_skipped(self):
        # QuantizedTensor staging copies _qdata + _params into slot buffers without mutating original mmap-like tensor
        qraw = torch.randint(0, 127, (4, 4), dtype=torch.int8)
        orig_ptr = qraw.untyped_storage().data_ptr()
        params = _FakeQParams(scale=torch.ones(4, dtype=torch.float32), zero=3)
        qt = _FakeQuantizedTensor(qraw, "fake_layout", params)

        self.assertTrue(block_prefetch._is_offloaded_tensor(qt, torch.device("meta")))
        self.assertEqual(block_prefetch._tensor_nbytes(qt), 16)

        slot = block_prefetch._STAGING_SLOTS[0]
        with patch.object(
            block_prefetch,
            "_available_ram_bytes",
            return_value=block_prefetch.PREFETCH_MIN_FREE_RAM_BYTES + 1024 * 1024,
        ):
            rebuilt, ok = block_prefetch._stage_cpu_tensor_in_slot(
                slot,
                qt,
                allow_pin=True,
                alloc_fn=lambda shape, dtype: torch.empty(shape, dtype=dtype),
            )
        self.assertTrue(ok)
        self.assertIsInstance(rebuilt, _FakeQuantizedTensor)
        self.assertEqual(rebuilt.shape, qt.shape)
        self.assertTrue(torch.equal(rebuilt._qdata, qraw))
        self.assertTrue(torch.equal(rebuilt._params.scale, params.scale))
        self.assertEqual(qraw.untyped_storage().data_ptr(), orig_ptr)
        self.assertNotEqual(rebuilt._qdata.untyped_storage().data_ptr(), orig_ptr)

        # ParameterGGUF is skipped cleanly
        gguf_t = _FakeGGUFParam(torch.zeros(4, 4))
        self.assertFalse(block_prefetch._is_offloaded_tensor(gguf_t, torch.device("meta")))

    def test_lora_terms_staged_and_cleared(self):
        block = _TinyBlock(4)
        hook = lora.LowRankForward(block.lin)
        down = torch.ones(2, 4, dtype=torch.float32)
        up = torch.ones(4, 2, dtype=torch.float32)
        hook.set_terms(("k",), [(down, up, 0.5, None)])
        hook.active = True
        hook.cache_on_device = False
        block.lin.forward = hook

        log: list[str] = []
        seen_staged = []

        def _run_block(_i, _b):
            seen_staged.append((hook._staged_key, hook._staged_terms))

        def _fake_move(src, _dev, dtype=None):
            return src.to(dtype=dtype).clone() if dtype is not None else src.clone()

        block_prefetch.run_blocks(
            [block],
            _run_block,
            device=torch.device("meta"),
            lora_dtype=torch.float16,
            enabled=True,
            stream_factory=lambda _d: (_FakeStream("compute", log), _FakeStream("copy", log)),
            event_factory=lambda: _FakeEvent(log),
            pin_fn=lambda t: (t.clone(), True),
            move_fn=_fake_move,
        )
        self.assertEqual(len(seen_staged), 1)
        self.assertEqual(seen_staged[0][0], (torch.device("meta"), torch.float16))
        self.assertEqual(seen_staged[0][1][0][0].dtype, torch.float16)
        self.assertIsNone(hook._staged_terms)
        self.assertIsNone(hook._staged_key)

    def test_resident_cached_lora_block_not_counted_offloaded(self):
        import io
        from contextlib import redirect_stdout

        resident_block = _TinyBlock(4)
        resident_block.lin._parameters["weight"] = nn.Parameter(torch.zeros(4, 4, device="meta"), requires_grad=False)
        resident_block.lin._parameters["bias"] = nn.Parameter(torch.zeros(4, device="meta"), requires_grad=False)
        resident_block._buffers["scale_buf"] = torch.ones(4, device="meta")
        res_hook = lora.LowRankForward(resident_block.lin)
        res_hook.set_terms(("k0",), [(torch.ones(2, 4), torch.ones(4, 2), 1.0, None)])
        res_hook.active = True
        res_hook.cache_on_device = True  # Step 1: not yet in _cache, but resident in VRAM
        resident_block.lin.forward = res_hook

        offloaded_block = _TinyBlock(4)
        off_hook = lora.LowRankForward(offloaded_block.lin)
        off_hook.set_terms(("k1",), [(torch.ones(2, 4), torch.ones(4, 2), 1.0, None)])
        off_hook.active = True
        off_hook.cache_on_device = False
        offloaded_block.lin.forward = off_hook

        log: list[str] = []
        buf = io.StringIO()
        with redirect_stdout(buf):
            block_prefetch.run_blocks(
                [resident_block, offloaded_block],
                lambda _i, _b: None,
                device=torch.device("meta"),
                lora_dtype=torch.float32,
                enabled=True,
                stream_factory=lambda _d: (_FakeStream("compute", log), _FakeStream("copy", log)),
                event_factory=lambda: _FakeEvent(log),
                pin_fn=lambda t: (t.clone(), True),
                move_fn=lambda s, _d, dtype=None: s.clone(),
            )
        out = buf.getvalue()
        self.assertIn("streaming 1/2 offloaded DiT blocks", out)
        self.assertNotIn("pinned RAM", out)

    def test_exception_mid_block_restores_params_and_lora(self):
        block = _TinyBlock(4)
        orig_w = block.lin.weight
        hook = lora.LowRankForward(block.lin)
        hook.set_terms(("k",), [(torch.ones(2, 4), torch.ones(4, 2), 1.0, None)])
        hook.active = True
        hook.cache_on_device = False
        block.lin.forward = hook

        log: list[str] = []

        def _boom(_i, _b):
            raise RuntimeError("interrupted")

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            block_prefetch.run_blocks(
                [block],
                _boom,
                device=torch.device("meta"),
                lora_dtype=torch.float32,
                enabled=True,
                stream_factory=lambda _d: (_FakeStream("compute", log), _FakeStream("copy", log)),
                event_factory=lambda: _FakeEvent(log),
                pin_fn=lambda t: (t.clone(), True),
                move_fn=lambda s, _d, dtype=None: s.clone(),
            )

        self.assertIs(block.lin.weight, orig_w)
        self.assertIsNone(hook._staged_terms)
        self.assertIsNone(hook._staged_key)

    def test_oom_during_prefetch_aborts_gracefully(self):
        blocks = [_TinyBlock(4) for _ in range(3)]
        orig_weights = [b.lin.weight for b in blocks]
        ran: list[int] = []
        log: list[str] = []
        move_calls = 0

        def _oom_move(src, _dev, dtype=None):
            nonlocal move_calls
            move_calls += 1
            if move_calls >= 1:
                raise RuntimeError("CUDA out of memory")
            return src.clone()

        block_prefetch.run_blocks(
            blocks,
            lambda i, _b: ran.append(i),
            device=torch.device("meta"),
            lora_dtype=torch.float32,
            enabled=True,
            stream_factory=lambda _d: (_FakeStream("compute", log), _FakeStream("copy", log)),
            event_factory=lambda: _FakeEvent(log),
            pin_fn=lambda t: (t.clone(), True),
            move_fn=_oom_move,
        )
        # All blocks still executed synchronously and original weights untouched
        self.assertEqual(ran, [0, 1, 2])
        self.assertEqual(move_calls, 1)
        for i in range(3):
            self.assertIs(blocks[i].lin.weight, orig_weights[i])

    def test_ram_safety_floor_and_cleanup_hooks(self):
        self.assertEqual(block_prefetch.PREFETCH_STAGING_SLOTS, 2)
        self.assertEqual(block_prefetch.PREFETCH_MAX_PINNED_BYTES, 2 * 1024**3)
        t = torch.zeros(16, 16, dtype=torch.float32)
        pin_calls = 0

        def _pinner(src):
            nonlocal pin_calls
            pin_calls += 1
            return src.clone(), True

        slot = block_prefetch._STAGING_SLOTS[0]
        with patch.object(block_prefetch, "_available_ram_bytes", return_value=block_prefetch.PREFETCH_MIN_FREE_RAM_BYTES):
            _res, ok = block_prefetch._stage_cpu_tensor_in_slot(slot, t, allow_pin=True, pin_fn=_pinner)
            self.assertFalse(ok)
            self.assertEqual(pin_calls, 0)

        with patch.object(
            block_prefetch,
            "_available_ram_bytes",
            return_value=block_prefetch.PREFETCH_MIN_FREE_RAM_BYTES + 1024 * 1024,
        ):
            _res, ok = block_prefetch._stage_cpu_tensor_in_slot(slot, t, allow_pin=True, pin_fn=_pinner)
            self.assertTrue(ok)
            self.assertEqual(pin_calls, 1)
            self.assertGreater(block_prefetch._PINNED_BYTES, 0)

        # oom_recovery.unload_all_models clears staging pool
        oom_recovery.unload_all_models(mm=types.SimpleNamespace(unload_all_models=lambda: None))
        self.assertEqual(block_prefetch._PINNED_BYTES, 0)
        self.assertTrue(all(len(s.buffers) == 0 for s in block_prefetch._STAGING_SLOTS))

        # Re-populate and verify release.release_replaced clears staging pool
        slot.used.clear()
        with patch.object(
            block_prefetch,
            "_available_ram_bytes",
            return_value=block_prefetch.PREFETCH_MIN_FREE_RAM_BYTES + 1024 * 1024,
        ):
            _res, ok = block_prefetch._stage_cpu_tensor_in_slot(slot, t, allow_pin=True, pin_fn=_pinner)
            self.assertTrue(ok)
        self.assertGreater(block_prefetch._PINNED_BYTES, 0)

        dummy_mod = _TinyBlock(4)
        fake_loaded = types.SimpleNamespace(model=types.SimpleNamespace(model=dummy_mod))
        released = release.release_replaced([fake_loaded], object(), (_TinyBlock,))
        self.assertEqual(released, 1)
        self.assertEqual(block_prefetch._PINNED_BYTES, 0)

    def test_two_slot_reuse_bounded_ram_and_distinct_same_shape_tensors(self):
        class _TwoNormBlock(nn.Module):
            def __init__(self, fill_a: float, fill_b: float):
                super().__init__()
                self.lin_a = nn.Linear(4, 4, bias=False)
                self.lin_b = nn.Linear(4, 4, bias=False)
                with torch.no_grad():
                    self.lin_a.weight.fill_(fill_a)
                    self.lin_b.weight.fill_(fill_b)

        blocks = [_TwoNormBlock(float(i + 1), float(100 + i)) for i in range(6)]
        per_block_bytes = 2 * 4 * 4 * 4  # two 4x4 float32 weights
        alloc_calls = 0
        log: list[str] = []
        seen_vals: list[tuple[float, float]] = []

        def _alloc(shape, dtype):
            nonlocal alloc_calls
            alloc_calls += 1
            return torch.empty(shape, dtype=dtype)

        def _run_block(i: int, b: _TwoNormBlock):
            seen_vals.append((float(b.lin_a.weight[0, 0].item()), float(b.lin_b.weight[0, 0].item())))

        with patch.object(
            block_prefetch,
            "_available_ram_bytes",
            return_value=block_prefetch.PREFETCH_MIN_FREE_RAM_BYTES + 16 * 1024 * 1024,
        ):
            block_prefetch.run_blocks(
                blocks,
                _run_block,
                device=torch.device("meta"),
                lora_dtype=torch.float32,
                enabled=True,
                stream_factory=lambda _d: (_FakeStream("compute", log), _FakeStream("copy", log)),
                event_factory=lambda: _FakeEvent(log),
                alloc_fn=_alloc,
                move_fn=lambda src, _d, dtype=None: src.clone(),
            )

        # Only 2 slots worth of buffers allocated across 6 identical offloaded blocks.
        self.assertEqual(alloc_calls, 4)  # 2 slots x 2 same-shape tensors
        self.assertEqual(block_prefetch._PINNED_BYTES, 2 * per_block_bytes)
        # Slot copy_done_event synchronized before reusing slots 0 and 1 for blocks 2..5.
        copy_syncs = [e for e in log if e.startswith("event_sync:") and e.endswith(":copy")]
        self.assertEqual(len(copy_syncs), 4)
        # Every block got its own exact distinct values (no cross-block or same-shape overwrite).
        self.assertEqual(seen_vals, [(float(i + 1), float(100 + i)) for i in range(6)])

    def test_clear_pinned_cache_syncs_pending_slot_events(self):
        log: list[str] = []
        ev = _FakeEvent(log)
        ev.record(_FakeStream("copy", log))
        slot = block_prefetch._STAGING_SLOTS[0]
        slot.copy_done_event = ev
        slot.buffers[((4,), torch.float32)] = [torch.empty(4)]
        block_prefetch._PINNED_BYTES = 16

        freed = block_prefetch.clear_pinned_cache()
        self.assertEqual(freed, 16)
        self.assertEqual(block_prefetch._PINNED_BYTES, 0)
        self.assertIsNone(slot.copy_done_event)
        self.assertEqual(len(slot.buffers), 0)
        self.assertTrue(any(e.startswith("event_sync:") and e.endswith(":copy") for e in log))

    def test_end_and_reset_sampling_clear_staging_pool(self):
        import importlib
        import sys

        from test_forge_contracts import _patches_modules

        import forge_h3.native as native_pkg

        had_attr = hasattr(native_pkg, "patches")
        prev_attr = getattr(native_pkg, "patches", None)
        try:
            with patch.dict(sys.modules, _patches_modules()):
                sys.modules.pop("forge_h3.native.patches", None)
                patches_mod = importlib.import_module("forge_h3.native.patches")

                slot = block_prefetch._STAGING_SLOTS[0]
                t = torch.ones(8, 8, dtype=torch.float32)
                with patch.object(
                    block_prefetch,
                    "_available_ram_bytes",
                    return_value=block_prefetch.PREFETCH_MIN_FREE_RAM_BYTES + 1024 * 1024,
                ):
                    _, ok = block_prefetch._stage_cpu_tensor_in_slot(
                        slot, t, allow_pin=True, alloc_fn=lambda shape, dtype: torch.empty(shape, dtype=dtype)
                    )
                    self.assertTrue(ok)
                self.assertGreater(block_prefetch._PINNED_BYTES, 0)
                with patch.object(patches_mod.progress, "start"), \
                     patch.object(patches_mod.progress, "stop"), \
                     patch.object(patches_mod.progress, "reset_live_preview_step"):
                    patches_mod.begin_sampling()
                    patches_mod.end_sampling(evict_lora=False)
                    self.assertEqual(block_prefetch._PINNED_BYTES, 0)
                    self.assertTrue(all(len(s.buffers) == 0 for s in block_prefetch._STAGING_SLOTS))

                    with patch.object(
                        block_prefetch,
                        "_available_ram_bytes",
                        return_value=block_prefetch.PREFETCH_MIN_FREE_RAM_BYTES + 1024 * 1024,
                    ):
                        _, ok = block_prefetch._stage_cpu_tensor_in_slot(
                            slot, t, allow_pin=True, alloc_fn=lambda shape, dtype: torch.empty(shape, dtype=dtype)
                        )
                        self.assertTrue(ok)
                    self.assertGreater(block_prefetch._PINNED_BYTES, 0)
                    patches_mod.reset_sampling(evict_lora=False)
                    self.assertEqual(block_prefetch._PINNED_BYTES, 0)
        finally:
            if had_attr:
                native_pkg.patches = prev_attr
            elif hasattr(native_pkg, "patches"):
                delattr(native_pkg, "patches")

    def test_reserve_bytes_and_reserve_video_headroom(self):
        blocks = nn.ModuleList([_TinyBlock(16), _TinyBlock(16)])
        expected_one = block_prefetch._block_param_bytes(blocks[0])
        self.assertGreater(expected_one, 0)

        class _FakeUnet:
            def __init__(self):
                self.model = types.SimpleNamespace(
                    diffusion_model=types.SimpleNamespace(blocks=blocks),
                    memory_required=lambda _shape: 0,
                )
                self.extra = 0

            def clone(self):
                copy = _FakeUnet()
                copy.model = self.model
                copy.extra = self.extra
                return copy

            def add_extra_preserved_memory_during_sampling(self, amount):
                self.extra += int(amount)

        unet = _FakeUnet()
        self.assertEqual(block_prefetch.reserve_bytes(unet), 2 * expected_one)

        shapes = stream_shapes(22, 64, 64)
        gen_off = Generation(shapes=shapes, seed=1, audio_scale=4.0, async_prefetch=False)
        gen_on = Generation(shapes=shapes, seed=1, audio_scale=4.0, async_prefetch=True)

        p_off = types.SimpleNamespace(
            cfg_scale=1.0,
            sd_model=types.SimpleNamespace(generation=gen_off, forge_objects=types.SimpleNamespace(unet=_FakeUnet())),
        )
        p_on = types.SimpleNamespace(
            cfg_scale=1.0,
            sd_model=types.SimpleNamespace(generation=gen_on, forge_objects=types.SimpleNamespace(unet=_FakeUnet())),
        )
        fake_engine_mod = types.SimpleNamespace(video_sampling_memory=lambda _g, attention_mode="dense": 1000)
        with patch.dict("sys.modules", {"forge_h3.native.engine": fake_engine_mod}), \
             patch.object(oom_recovery, "extra_video_reserve_bytes", return_value=0):
            sampling_setup._reserve_video(p_off)
            sampling_setup._reserve_video(p_on)
        self.assertEqual(p_on.sd_model.forge_objects.unet.extra - p_off.sd_model.forge_objects.unet.extra, 2 * expected_one)

    def test_integration_before_sampling_toggles_engine_and_clears_cache(self):
        # Populate staging pool first
        t = torch.zeros(16, 16, dtype=torch.float32)
        slot = block_prefetch._STAGING_SLOTS[0]
        with patch.object(
            block_prefetch,
            "_available_ram_bytes",
            return_value=block_prefetch.PREFETCH_MIN_FREE_RAM_BYTES + 1024 * 1024,
        ):
            _res, ok = block_prefetch._stage_cpu_tensor_in_slot(
                slot, t, allow_pin=True, pin_fn=lambda s: (s.clone(), True)
            )
            self.assertTrue(ok)
        self.assertGreater(block_prefetch._PINNED_BYTES, 0)

        engine = types.SimpleNamespace(async_prefetch=True)
        captured_calls = []
        engine.set_async_prefetch = lambda v: (captured_calls.append(bool(v)), setattr(engine, "async_prefetch", bool(v)))

        p = types.SimpleNamespace()
        state = integration.ensure_run_state(p)
        state.async_prefetch = False
        # Mimic before_sampling's prefetch toggle block
        prefetch_enabled = bool(state.async_prefetch)
        engine.set_async_prefetch(prefetch_enabled)
        if not prefetch_enabled:
            block_prefetch.clear_pinned_cache()
        self.assertEqual(captured_calls, [False])
        self.assertFalse(engine.async_prefetch)
        self.assertEqual(block_prefetch._PINNED_BYTES, 0)


if __name__ == "__main__":
    unittest.main()
