"""Unit tests for Wave 1 lifecycle, RAM, VRAM reserve, and live-preview optimizations."""

from __future__ import annotations

import contextlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))


@contextlib.contextmanager
def _import_patches(*, real_filebacked=None, fake_lora=None):
    """Import forge_h3.native.patches under minimal Forge stubs and restore sys.modules on exit."""
    import forge_stubs

    stubs = forge_stubs.engine_modules()
    stubs.setdefault("comfy_kitchen", types.ModuleType("comfy_kitchen"))
    for mod_name in (
        "backend.loader", "backend.nn", "backend.nn.krea", "backend.nn.llm", "backend.nn.llm.llama",
        "backend.operations", "backend.sampling", "backend.sampling.condition", "backend.state_dict",
        "huggingface_guess", "huggingface_guess.detection", "huggingface_guess.model_list",
        "transformers", "transformers.modeling_utils",
    ):
        stubs.setdefault(mod_name, types.ModuleType(mod_name))

    class _NoopCtx:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    stubs["backend.operations"].using_forge_operations = lambda **_k: _NoopCtx()
    stubs["transformers.modeling_utils"].no_init_weights = lambda: _NoopCtx()
    stubs["backend.state_dict"].load_state_dict = lambda pair, sd, **_k: pair.load_state_dict(sd, strict=False, assign=True)
    stubs["backend.memory_management"].cpu = torch.device("cpu")
    stubs["backend.loader"].HF = "/tmp"
    stubs["backend"].loader = stubs["backend.loader"]
    stubs["backend"].operations = stubs["backend.operations"]
    stubs["backend"].state_dict = stubs["backend.state_dict"]
    stubs["backend.nn"].krea = stubs["backend.nn.krea"]
    stubs["backend.nn"].llm = stubs["backend.nn.llm"]
    stubs["backend.nn.llm"].llama = stubs["backend.nn.llm.llama"]
    stubs["backend.sampling"].condition = stubs["backend.sampling.condition"]
    stubs["huggingface_guess"].detection = stubs["huggingface_guess.detection"]
    stubs["huggingface_guess"].model_list = stubs["huggingface_guess.model_list"]
    stubs["transformers"].modeling_utils = stubs["transformers.modeling_utils"]

    native_dir = ROOT / "forge_h3" / "native"
    native_pkg = types.ModuleType("forge_h3.native")
    native_pkg.__path__ = [str(native_dir)]
    native_pkg.__package__ = "forge_h3.native"
    stubs["forge_h3.native"] = native_pkg

    for name in ("gguf_vision", "h3_image", "model", "oom_diag", "ph3", "platos_key", "quanto", "release", "sol_vae", "steppe", "taeh3"):
        mod = types.ModuleType(f"forge_h3.native.{name}")
        setattr(native_pkg, name, mod)
        stubs[f"forge_h3.native.{name}"] = mod

    fb_mod = real_filebacked if real_filebacked is not None else types.ModuleType("forge_h3.native.filebacked")
    native_pkg.filebacked = fb_mod
    stubs["forge_h3.native.filebacked"] = fb_mod

    if fake_lora is not None:
        native_pkg.lora = fake_lora
        stubs["forge_h3.native.lora"] = fake_lora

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

            yield patches
    finally:
        sys.modules.pop("forge_h3.native.patches", None)
        if saved_patches is not None:
            sys.modules["forge_h3.native.patches"] = saved_patches


class _FakeParameterGGUF(nn.Parameter):
    """Minimal stand-in for Forge Neo's ParameterGGUF whose `.to()` always allocates a fresh wrapper copy."""

    to_calls = 0

    def __new__(cls, data: torch.Tensor, gguf_cls: str = "Q4_K", *, baked: bool = False):
        param = super().__new__(cls, data, requires_grad=False)
        param.gguf_cls = gguf_cls
        param.baked = baked
        return param

    def to(self, *args, **kwargs):
        type(self).to_calls += 1
        # Simulate copy into fresh anonymous RAM even on CPU->CPU moves.
        new_data = torch.Tensor.to(self.data, *args, **kwargs).clone()
        return _FakeParameterGGUF(new_data, self.gguf_cls, baked=self.baked)


@unittest.skipIf(torch is None, "needs torch")
class FileBackedGGUFAndVaeTests(unittest.TestCase):
    def test_filebacked_preserves_parameter_gguf_and_blocks_recopy(self):
        from forge_h3.native.filebacked import file_storages, keep_file_backed

        raw = torch.randint(0, 255, (64,), dtype=torch.uint8)
        orig_ptr = raw.untyped_storage().data_ptr()
        param = _FakeParameterGGUF(raw, gguf_cls="Q4_K")

        mod = nn.Module()
        mod.register_parameter("weight", param)
        state_dict = {"weight": param}
        storages = file_storages(state_dict)

        backed, total = keep_file_backed(mod, storages)
        self.assertEqual(backed, total)
        self.assertEqual(backed, 64)

        # Simulate Forge moving the GGUF weight to VRAM (replaced with a meta ParameterGGUF).
        mod._parameters["weight"] = _FakeParameterGGUF(torch.empty(64, dtype=torch.uint8, device="meta"), "Q4_K")

        _FakeParameterGGUF.to_calls = 0
        # Move back to CPU with a fn that would copy into anonymous RAM if original_apply ran on it.
        mod._apply(lambda t: t.to("cpu", copy=True) if not t.is_meta else torch.empty(t.shape, dtype=t.dtype))

        restored = mod._parameters["weight"]
        self.assertIs(restored, param)
        self.assertIsInstance(restored, _FakeParameterGGUF)
        self.assertEqual(restored.gguf_cls, "Q4_K")
        self.assertEqual(restored.untyped_storage().data_ptr(), orig_ptr)
        # original_apply must NOT have invoked ParameterGGUF.to() on the restored CPU parameter.
        self.assertEqual(_FakeParameterGGUF.to_calls, 0)

        # A second CPU move on an already-CPU file-backed GGUF parameter also avoids re-copying.
        mod._apply(lambda t: t.to("cpu", copy=True))
        self.assertIs(mod._parameters["weight"], param)
        self.assertEqual(mod._parameters["weight"].untyped_storage().data_ptr(), orig_ptr)
        self.assertEqual(_FakeParameterGGUF.to_calls, 0)

    def test_filebacked_custom_apply_preserves_parameter_subclass_wrapper(self):
        from forge_h3.native.filebacked import file_storages, keep_file_backed

        raw = torch.randn(4, 8)
        orig_ptr = raw.untyped_storage().data_ptr()
        param = _FakeParameterGGUF(raw, gguf_cls="Q8_0")
        mod = nn.Module()
        mod.register_parameter("weight", param)

        fn_calls = []

        def custom_apply(fn, recurse=True):
            fn_calls.append(mod._parameters["weight"].device.type)
            mod._parameters["weight"] = nn.Parameter(fn(mod._parameters["weight"].data), requires_grad=False)
            return mod

        mod._apply = custom_apply
        backed, total = keep_file_backed(mod, file_storages({"weight": param}))
        self.assertEqual(backed, total)

        # Simulate VRAM parameter replaced by custom hook.
        mod._parameters["weight"] = _FakeParameterGGUF(torch.empty(4, 8, device="meta"), "Q8_0")
        _FakeParameterGGUF.to_calls = 0
        mod._apply(lambda t: t.to("cpu", copy=True) if not t.is_meta else torch.empty(t.shape, dtype=t.dtype))

        self.assertIs(mod._parameters["weight"], param)
        self.assertEqual(mod._parameters["weight"].untyped_storage().data_ptr(), orig_ptr)
        self.assertEqual(_FakeParameterGGUF.to_calls, 0)

    def test_filebacked_allows_cpu_only_apply_ops_like_share_memory(self):
        from forge_h3.native.filebacked import file_storages, keep_file_backed

        linear = nn.Linear(4, 4, bias=False)
        storages = file_storages(linear.state_dict())
        backed, total = keep_file_backed(linear, storages)
        self.assertEqual(backed, total)

        # share_memory() raises RuntimeError on meta probe tensors; must not crash on a file-backed CPU model.
        linear.share_memory()

        # Any other CPU-only _apply op that raises RuntimeError on meta (like pin_memory()) must also run cleanly.
        seen_devices = []

        def cpu_only_op(t: torch.Tensor) -> torch.Tensor:
            if t.device.type != "cpu":
                raise RuntimeError("only available on CPU")
            seen_devices.append(t.device.type)
            return t

        linear._apply(cpu_only_op)
        self.assertEqual(seen_devices, ["cpu"])

    def test_patches_load_vae_and_image_vae_wire_filebacked(self):
        from forge_h3.native import filebacked

        with _import_patches(real_filebacked=filebacked) as patches:
            class _TinyPair(nn.Module):
                def __init__(self, video_layers=0, num_layers=0, video=None):
                    super().__init__()
                    self.video = video if video is not None else nn.Linear(4, 4, bias=False)
                    self.audio = nn.Linear(4, 4, bias=False)

            w_v = torch.randn(4, 4)
            w_a = torch.randn(4, 4)
            sd = {"video.weight": w_v, "audio.weight": w_a}
            recorded_fb = []

            with (
                patch.object(patches.h3_image, "is_vae", lambda *_a, **_k: False, create=True),
                patch.object(patches.ph3, "is_vae", lambda *_a, **_k: False, create=True),
                patch.object(patches.vae, "video_layers", lambda *_a, **_k: 12, create=True),
                patch.object(patches.vae, "is_sol_vae", lambda *_a, **_k: False, create=True),
                patch.object(patches.vae, "is_quantized", lambda *_a, **_k: False, create=True),
                patch.object(patches.vae, "AutoencoderMiniMaxH3", _TinyPair, create=True),
                patch.object(patches.vae, "MiniMaxH3VideoVAE", _TinyPair, create=True),
                patch.object(patches, "_file_backed", side_effect=lambda name, mod, st: recorded_fb.append((name, mod, st))),
            ):
                pair = patches._load_vae(sd)

            self.assertEqual(len(recorded_fb), 1)
            self.assertEqual(recorded_fb[0][0], "MiniMax H3 VAE")
            self.assertIs(recorded_fb[0][1], pair)
            self.assertIn(w_v.untyped_storage().data_ptr(), recorded_fb[0][2])
            self.assertIn(w_a.untyped_storage().data_ptr(), recorded_fb[0][2])

            # Image VAE path also wires filebacked.
            recorded_fb.clear()
            img_sd = {"video.weight": w_v}
            with (
                patch.object(patches.vae, "video_layers", lambda *_a, **_k: 12, create=True),
                patch.object(patches.vae, "is_quantized", lambda *_a, **_k: False, create=True),
                patch.object(patches, "_file_backed", side_effect=lambda name, mod, st: recorded_fb.append((name, mod, st))),
            ):
                img_pair = patches._load_image_vae(img_sd, "P-H3-Image", _TinyPair, _TinyPair)

            self.assertEqual(len(recorded_fb), 1)
            self.assertEqual(recorded_fb[0][0], "P-H3-Image VAE")
            self.assertIs(recorded_fb[0][1], img_pair)
            self.assertIn(w_v.untyped_storage().data_ptr(), recorded_fb[0][2])

    def test_filebacked_gguf_offload_clears_parent_gguf_baked_and_rebakes_on_reload(self):
        from forge_h3.native.filebacked import (
            file_storages,
            keep_file_backed,
            register_gguf_owner,
        )

        raw = torch.randint(0, 255, (64,), dtype=torch.uint8)
        orig_ptr = raw.untyped_storage().data_ptr()
        orig_param = _FakeParameterGGUF(raw, gguf_cls="Q4_K", baked=False)

        text_encoder = nn.Module()
        text_encoder.register_parameter("weight", orig_param)
        parent = nn.Module()
        parent.qwen3vl_32b = text_encoder

        backed, total = keep_file_backed(text_encoder, file_storages({"weight": orig_param}))
        self.assertEqual(backed, total)
        register_gguf_owner(text_encoder, parent)
        # Registering twice should be a no-op without duplicating refs.
        register_gguf_owner(text_encoder, parent)

        bake_calls = 0

        def fake_bake_gguf_model(target):
            nonlocal bake_calls
            if getattr(target, "gguf_baked", False):
                return target
            bake_calls += 1
            for p in target.parameters():
                if getattr(p, "gguf_cls", None) is not None:
                    p.baked = True
            target.gguf_baked = True
            return target

        # Run 1: Forge copies unbaked weight off-CPU and bakes the copy while orig_param stays unbaked on CPU.
        gpu_copy_1 = _FakeParameterGGUF(torch.empty(64, dtype=torch.uint8, device="meta"), "Q4_K", baked=False)
        text_encoder._parameters["weight"] = gpu_copy_1
        fake_bake_gguf_model(parent)
        self.assertEqual(bake_calls, 1)
        self.assertTrue(gpu_copy_1.baked)
        self.assertTrue(parent.gguf_baked)
        self.assertFalse(orig_param.baked)

        # Offload: filebacked restores unbaked orig_param and clears parent.gguf_baked.
        text_encoder._apply(lambda t: t.to("cpu", copy=True) if not t.is_meta else torch.empty(t.shape, dtype=t.dtype))
        self.assertIs(text_encoder._parameters["weight"], orig_param)
        self.assertEqual(text_encoder._parameters["weight"].untyped_storage().data_ptr(), orig_ptr)
        self.assertFalse(orig_param.baked)
        self.assertFalse(parent.gguf_baked)

        # Run 2: Forge moves orig_param off-CPU again and bake_gguf_model must re-bake instead of short-circuiting.
        gpu_copy_2 = _FakeParameterGGUF(torch.empty(64, dtype=torch.uint8, device="meta"), "Q4_K", baked=False)
        text_encoder._parameters["weight"] = gpu_copy_2
        fake_bake_gguf_model(parent)
        self.assertEqual(bake_calls, 2)
        self.assertTrue(gpu_copy_2.baked)
        self.assertTrue(parent.gguf_baked)
        self.assertFalse(orig_param.baked)

    def test_hook_gguf_bake_rebakes_when_unbaked_param_present_and_noop_when_all_baked(self):
        from forge_h3.native import filebacked

        with _import_patches(real_filebacked=filebacked) as patches:
            bake_calls = 0

            def fake_bake_gguf_model(target):
                nonlocal bake_calls
                if getattr(target, "gguf_baked", False):
                    return target
                bake_calls += 1
                for p in target.parameters():
                    if getattr(p, "gguf_cls", None) is not None:
                        p.baked = True
                target.gguf_baked = True
                return target

            patches.memory_management.bake_gguf_model = fake_bake_gguf_model
            patches._hook_gguf_bake()
            hooked_fn = patches.memory_management.bake_gguf_model
            # Idempotent when called more than once.
            patches._hook_gguf_bake()
            self.assertIs(patches.memory_management.bake_gguf_model, hooked_fn)

            parent = nn.Module()
            p1 = _FakeParameterGGUF(torch.randint(0, 255, (32,), dtype=torch.uint8), "Q4_K", baked=True)
            p2 = _FakeParameterGGUF(torch.randint(0, 255, (32,), dtype=torch.uint8), "Q6_K", baked=True)
            parent.register_parameter("w1", p1)
            parent.register_parameter("w2", p2)
            parent.register_parameter("plain", nn.Parameter(torch.randn(4, 4), requires_grad=False))
            parent.gguf_baked = True

            # All GGUF params are already baked: hook must be a no-op and not re-run baking.
            patches.memory_management.bake_gguf_model(parent)
            self.assertEqual(bake_calls, 0)
            self.assertTrue(parent.gguf_baked)

            # One param is unbaked while parent.gguf_baked stayed True (e.g. without register_gguf_owner).
            p2_unbaked = _FakeParameterGGUF(torch.randint(0, 255, (32,), dtype=torch.uint8), "Q6_K", baked=False)
            parent._parameters["w2"] = p2_unbaked
            patches.memory_management.bake_gguf_model(parent)
            self.assertEqual(bake_calls, 1)
            self.assertTrue(p1.baked)
            self.assertTrue(p2_unbaked.baked)
            self.assertTrue(parent.gguf_baked)

    def test_filebacked_restores_parameter_gguf_with_logical_real_shape_after_bake(self):
        from forge_h3.native.filebacked import file_storages, keep_file_backed

        class _RealShapeGGUF(nn.Parameter):
            def __new__(cls, data: torch.Tensor, real_shape: tuple[int, ...], gguf_cls: str = "Q4_K", baked: bool = False):
                param = super().__new__(cls, data, requires_grad=False)
                param.real_shape = torch.Size(real_shape)
                param.gguf_cls = gguf_cls
                param.baked = baked
                return param

            @property
            def shape(self):
                return self.real_shape

            def copy_with_data(self, data):
                return _RealShapeGGUF(data, self.real_shape, self.gguf_cls, self.baked)

            def to(self, *args, **kwargs):
                return self.copy_with_data(torch.Tensor.to(self.data, *args, **kwargs).clone())

        # Packed Q4_K bytes have a completely different tensor.data.shape than logical real_shape (64, 256).
        raw = torch.randint(0, 255, (64, 144), dtype=torch.uint8)
        orig_ptr = raw.untyped_storage().data_ptr()
        original = _RealShapeGGUF(raw, real_shape=(64, 256), gguf_cls="Q4_K", baked=False)
        mod = nn.Module()
        mod.register_parameter("weight", original)

        def gguf_apply(fn, recurse=True):
            mod._parameters["weight"] = fn(mod._parameters["weight"])
            return mod

        mod._apply = gguf_apply
        backed, total = keep_file_backed(mod, file_storages({"weight": original}))
        self.assertEqual((backed, total), (64 * 144, 64 * 144))

        # Simulate Forge GPU move + Q4_K.bake_inner expanding data from 144 -> 160 bytes/block.
        baked_meta = _RealShapeGGUF(
            torch.empty((64, 160), dtype=torch.uint8, device="meta"),
            real_shape=(64, 256),
            gguf_cls="Q4_K",
            baked=True,
        )
        mod._parameters["weight"] = baked_meta
        mod._apply(lambda t: t.to("cpu", copy=True) if not t.is_meta else torch.empty(t.data.shape, dtype=t.dtype))

        restored = mod._parameters["weight"]
        self.assertIs(restored, original)
        self.assertEqual(restored.data_ptr(), orig_ptr)
        self.assertFalse(restored.baked)
        self.assertEqual(tuple(restored.shape), (64, 256))
        self.assertEqual(tuple(restored.data.shape), (64, 144))

    def test_patches_load_vae_uses_meta_device_and_keeps_fp16_file_dtype(self):
        from forge_h3.native import filebacked

        with _import_patches(real_filebacked=filebacked) as patches:
            recorded_ops = []

            @contextlib.contextmanager
            def _capture_ops(**kwargs):
                recorded_ops.append(kwargs)
                yield

            class _MetaVideo(nn.Module):
                def __init__(self, num_layers=12):
                    super().__init__()
                    dt = recorded_ops[-1]["dtype"]
                    dev = recorded_ops[-1]["device"]
                    self.weight = nn.Parameter(torch.empty(4, 4, dtype=dt, device=dev), requires_grad=False)

            class _MetaPair(nn.Module):
                def __init__(self, video_layers=0, video=None):
                    super().__init__()
                    self.video = video if video is not None else _MetaVideo(video_layers)
                    dt = recorded_ops[-1]["dtype"]
                    dev = recorded_ops[-1]["device"]
                    self.audio = nn.Linear(4, 4, bias=False, dtype=dt, device=dev)

            w_v = torch.randn(4, 4, dtype=torch.float16)
            w_a = torch.randn(4, 4, dtype=torch.float32)
            sd = {"video.weight": w_v, "audio.weight": w_a}
            patches.floating_dtype = lambda d: next(iter(d.values())).dtype if d else None
            eng_stub = types.ModuleType("forge_h3.native.engine")
            eng_stub._video_vae_dtype = lambda: torch.float16

            def _sim_load_sd(model, state, **_k):
                is_meta = any(p.is_meta for p in model.parameters())
                self.assertTrue(is_meta, "VAE must be built on meta so Forge uses assign=True")
                model.load_state_dict(state, strict=False, assign=is_meta)

            with (
                patch.dict(sys.modules, {"forge_h3.native.engine": eng_stub}),
                patch.object(patches, "using_forge_operations", _capture_ops),
                patch.object(patches, "load_state_dict", _sim_load_sd),
                patch.object(patches.h3_image, "is_vae", lambda *_a, **_k: False, create=True),
                patch.object(patches.ph3, "is_vae", lambda *_a, **_k: False, create=True),
                patch.object(patches.vae, "video_layers", lambda *_a, **_k: 12, create=True),
                patch.object(patches.vae, "is_sol_vae", lambda *_a, **_k: False, create=True),
                patch.object(patches.vae, "is_quantized", lambda *_a, **_k: False, create=True),
                patch.object(patches.vae, "AutoencoderMiniMaxH3", _MetaPair, create=True),
                patch.object(patches.vae, "MiniMaxH3VideoVAE", _MetaVideo, create=True),
            ):
                pair = patches._load_vae(sd)

            self.assertEqual(pair.video.weight.dtype, torch.float16)
            self.assertEqual(pair.video.weight.data_ptr(), w_v.data_ptr())
            self.assertEqual(pair.audio.weight.dtype, torch.float32)
            self.assertEqual(pair.audio.weight.data_ptr(), w_a.data_ptr())
            self.assertEqual(recorded_ops[0]["device"].type, "meta")
            self.assertEqual(recorded_ops[0]["dtype"], torch.float16)
            self.assertEqual(recorded_ops[1]["device"].type, "meta")
            self.assertEqual(recorded_ops[1]["dtype"], torch.float32)

            # --fp32-vae still loads video weights in float32.
            recorded_ops.clear()
            eng_stub._video_vae_dtype = lambda: torch.float32
            with (
                patch.dict(sys.modules, {"forge_h3.native.engine": eng_stub}),
                patch.object(patches, "using_forge_operations", _capture_ops),
                patch.object(patches, "load_state_dict", lambda m, s, **_k: m.load_state_dict(
                    {k: v.to(torch.float32) if k.startswith("video.") else v for k, v in s.items()},
                    strict=False, assign=True,
                )),
                patch.object(patches.h3_image, "is_vae", lambda *_a, **_k: False, create=True),
                patch.object(patches.ph3, "is_vae", lambda *_a, **_k: False, create=True),
                patch.object(patches.vae, "video_layers", lambda *_a, **_k: 12, create=True),
                patch.object(patches.vae, "is_sol_vae", lambda *_a, **_k: False, create=True),
                patch.object(patches.vae, "is_quantized", lambda *_a, **_k: False, create=True),
                patch.object(patches.vae, "AutoencoderMiniMaxH3", _MetaPair, create=True),
                patch.object(patches.vae, "MiniMaxH3VideoVAE", _MetaVideo, create=True),
            ):
                pair_fp32 = patches._load_vae(sd)

            self.assertEqual(pair_fp32.video.weight.dtype, torch.float32)
            self.assertEqual(recorded_ops[0]["dtype"], torch.float32)


@unittest.skipIf(torch is None, "needs torch")
class ReserveAndLifecycleTests(unittest.TestCase):
    def setUp(self):
        from forge_h3.native import oom_recovery

        self.rec = oom_recovery
        self.rec.reset()

    def tearDown(self):
        self.rec.reset()

    def test_gguf_prompt_reserve_is_3_gib(self):
        import forge_stubs

        stubs = forge_stubs.engine_modules()
        with patch.dict(sys.modules, stubs):
            from forge_h3.native.text_engine import GGUF_PROMPT_RESERVE

            self.assertEqual(GGUF_PROMPT_RESERVE, 3 * 1024**3)

    def test_reserve_video_is_idempotent_across_retries_and_windows(self):
        from forge_h3 import integration

        class _CloneUnet:
            def __init__(self, preserved=0, base=2 * 2**30):
                self.extra_preserved_memory_during_sampling = preserved
                self.model = types.SimpleNamespace(memory_required=lambda _s: base)
                self._base = base

            def clone(self):
                return _CloneUnet(self.extra_preserved_memory_during_sampling, self._base)

            def add_extra_preserved_memory_during_sampling(self, amount):
                self.extra_preserved_memory_during_sampling += amount

        gen = types.SimpleNamespace(
            shapes=types.SimpleNamespace(video=(1, 24, 12, 32, 32), video_size=24 * 12 * 32 * 32, audio=(1, 32, 2, 65)),
            keyframes=(),
            refs=(),
            vision_spans=(),
            veda=None,
            sparse=None,
        )
        unet = _CloneUnet()
        p = types.SimpleNamespace(
            cfg_scale=1.0,
            sd_model=types.SimpleNamespace(generation=gen, forge_objects=types.SimpleNamespace(unet=unet)),
        )
        fake_engine = types.SimpleNamespace(video_sampling_memory=lambda *_a, **_k: 5 * 2**30)
        fake_shared = types.SimpleNamespace(batch_cond_uncond=True)
        fake_modules = types.SimpleNamespace(shared=fake_shared)
        with patch.dict(
            sys.modules,
            {
                "modules": fake_modules,
                "modules.shared": fake_shared,
                "forge_h3.native.engine": fake_engine,
            },
        ):
            # Call 1: reserves 5 - 2 = 3 GiB.
            integration._reserve_video(p)
            self.assertEqual(p.sd_model.forge_objects.unet.extra_preserved_memory_during_sampling, 3 * 2**30)
            self.assertEqual(p.sd_model.forge_objects.unet._h3_video_reserve, 3 * 2**30)

            # Call 2 (identical window / no escalation): idempotent -> still 3 GiB, never 6 GiB!
            integration._reserve_video(p)
            self.assertEqual(p.sd_model.forge_objects.unet.extra_preserved_memory_during_sampling, 3 * 2**30)

            # Retry 1 (+1.5 GiB OOM bump): adds ONLY the 1.5 GiB delta -> 4.5 GiB total (not 7.5 GiB!).
            self.rec._state.extra_video_reserve_bytes = 1536 * 2**20
            integration._reserve_video(p)
            self.assertEqual(
                p.sd_model.forge_objects.unet.extra_preserved_memory_during_sampling,
                3 * 2**30 + 1536 * 2**20,
            )

            # Retry 2 (+3.0 GiB OOM bump): adds ONLY the additional 1.5 GiB delta -> 6.0 GiB total.
            self.rec._state.extra_video_reserve_bytes = 3 * 2**30
            integration._reserve_video(p)
            self.assertEqual(p.sd_model.forge_objects.unet.extra_preserved_memory_during_sampling, 6 * 2**30)

            # Window 3 with same 3.0 GiB OOM bump: still 6.0 GiB.
            integration._reserve_video(p)
            self.assertEqual(p.sd_model.forge_objects.unet.extra_preserved_memory_during_sampling, 6 * 2**30)

    def test_postprocess_clears_detail_lora_cache_even_on_early_return(self):
        from forge_h3 import detail, integration

        detail._lora_patches_cache[("fake.safetensors", 1, 2)] = {"k": "v"}
        fake_shared = types.SimpleNamespace(state=types.SimpleNamespace(interrupted=False, skipped=False))
        fake_modules = types.SimpleNamespace(shared=fake_shared)
        fake_patches = types.SimpleNamespace(end_sampling=MagicMock())

        engine = types.SimpleNamespace(
            generation=types.SimpleNamespace(frames=None),
            release_generation=MagicMock(),
            stage2_hook=object(),
        )
        p = types.SimpleNamespace(
            h3_request=types.SimpleNamespace(output="Video"),
            sd_model=engine,
        )
        processed = types.SimpleNamespace(comments="")

        with patch.dict(
            sys.modules,
            {"modules": fake_modules, "modules.shared": fake_shared, "forge_h3.native.patches": fake_patches},
        ):
            integration.postprocess(p, processed)

        self.assertEqual(detail._lora_patches_cache, {})
        engine.release_generation.assert_called_once()
        self.assertIsNone(engine.stage2_hook)

    def test_write_video_frees_generation_frames_before_export(self):
        from forge_h3 import integration

        fake_shared = types.SimpleNamespace(
            opts=types.SimpleNamespace(h3_ffmpeg_path="ffmpeg"),
            state=types.SimpleNamespace(interrupted=False),
        )
        fake_modules = types.SimpleNamespace(shared=fake_shared)
        gen = types.SimpleNamespace(
            frames=torch.zeros((4, 3, 16, 16), dtype=torch.float32),
            waveform=None,
            seed=7,
            video_latent=None,
            audio_latent=None,
        )
        req = types.SimpleNamespace(include_audio=False, frames=4, first_frame=False, last_frame=False)
        p = types.SimpleNamespace(prompt="test", sd_model=types.SimpleNamespace())
        processed = types.SimpleNamespace(infotexts=["info"], info="info", comments="")
        seen_frames_is_none = []

        def fake_export(frames_u8, _audio, target, **_kw):
            # By the time export_video (or any multi-window loop) runs, generation.frames must already be None!
            seen_frames_is_none.append(gen.frames is None)
            self.assertEqual(frames_u8.dtype, np.uint8)
            return str(target)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, {"modules": fake_modules, "modules.shared": fake_shared}),
            patch.object(integration, "video_target", return_value=Path(tmp) / "out.mp4"),
            patch.object(integration, "embed_mp4_metadata", return_value=False),
            patch.object(integration, "use_relative_paths", return_value=False),
            patch.object(integration, "allowed_video_roots", return_value=(Path(tmp),)),
            patch.object(integration, "export_video", side_effect=fake_export),
            patch.object(integration, "_write_video_sidecar", return_value=Path(tmp) / "out.json"),
        ):
            integration._write_video(p, processed, req, gen)

        self.assertEqual(seen_frames_is_none, [True])
        self.assertIsNone(gen.frames)

    def test_end_sampling_evict_lora_flag(self):
        evict_calls = []
        fake_lora = types.SimpleNamespace(evict_all_caches=lambda clear_cuda=True: evict_calls.append(clear_cuda))

        with _import_patches(fake_lora=fake_lora) as patches:
            patches.end_sampling(evict_lora=False)
            self.assertEqual(evict_calls, [])
            patches.end_sampling()
            self.assertEqual(evict_calls, [True])


@unittest.skipIf(torch is None, "needs torch")
class EngineDecodeTests(unittest.TestCase):
    def _load_engine(self):
        import forge_stubs

        stubs = forge_stubs.engine_modules()
        stubs.setdefault("comfy_kitchen", types.ModuleType("comfy_kitchen"))
        with patch.dict(sys.modules, stubs):
            from forge_h3.native import engine as eng_mod
            from forge_h3.native.streams import Generation, StreamShapes

            return eng_mod, Generation, StreamShapes

    def test_skip_audio_decode_and_audio_decode_memory(self):
        eng_mod, Generation, StreamShapes = self._load_engine()

        shapes = StreamShapes(video=(1, 24, 7, 4, 4), audio=(1, 32, 2, 10))
        x = torch.zeros((1, 1, 1, shapes.video_size + 32 * 2 * 10), dtype=torch.float32)

        audio_decode_calls = []
        load_reqs = []

        fake_vae = types.SimpleNamespace(
            device=torch.device("cpu"),
            vae_dtype=torch.float32,
            patcher=object(),
            first_stage_model=types.SimpleNamespace(
                decode=lambda _z: torch.zeros((1, 3, 22, 4, 4), dtype=torch.float32)
            ),
        )
        fake_audio_vae = types.SimpleNamespace(
            device=torch.device("cpu"),
            patcher=object(),
            first_stage_model=types.SimpleNamespace(
                decode=lambda a: (audio_decode_calls.append(a.shape), torch.zeros((1, 2, 100)))[1]
            ),
        )
        fake_mm = types.SimpleNamespace(
            load_model_gpu=lambda p: load_reqs.append((p, 0)),
            load_models_gpu=lambda ps, memory_required=0: load_reqs.append((ps[0], memory_required)),
        )

        # 1. Normal decode passes AUDIO_DECODE_MEMORY (320 MiB > 0) into run_vae_decode.
        gen = Generation(shapes=shapes, seed=1, audio_scale=1.0)
        obj = types.SimpleNamespace(
            stage2_hook=None,
            generation=gen,
            capture_latents=True,
            steppe=None,
            audio_vae=fake_audio_vae,
            forge_objects=types.SimpleNamespace(vae=fake_vae),
        )
        with patch.object(eng_mod, "memory_management", fake_mm):
            eng_mod.MiniMaxH3Engine.decode_first_stage(obj, x)

        self.assertEqual(len(audio_decode_calls), 1)
        self.assertIsNotNone(gen.waveform)
        audio_loads = [mem for patcher, mem in load_reqs if patcher is fake_audio_vae.patcher]
        self.assertEqual(audio_loads, [eng_mod.AUDIO_DECODE_MEMORY])
        self.assertEqual(eng_mod.AUDIO_DECODE_MEMORY, 320 * 1024 * 1024)

        # 2. skip_audio_decode=True skips Audio VAE decode completely while still capturing audio_latent.
        audio_decode_calls.clear()
        load_reqs.clear()
        gen_skip = Generation(shapes=shapes, seed=1, audio_scale=1.0)
        gen_skip.skip_audio_decode = True
        obj.generation = gen_skip
        with patch.object(eng_mod, "memory_management", fake_mm):
            eng_mod.MiniMaxH3Engine.decode_first_stage(obj, x)

        self.assertEqual(audio_decode_calls, [])
        self.assertIsNone(gen_skip.waveform)
        self.assertIsNotNone(gen_skip.audio_latent)
        self.assertEqual([p for p, _ in load_reqs if p is fake_audio_vae.patcher], [])

    def test_keep_frame_indices_passthrough_and_mock_vae_safety(self):
        from forge_h3 import temporal_desmear as td

        eng_mod, Generation, StreamShapes = self._load_engine()
        holds = td.build_block_holds(39, [1, 2, 1])
        dilated_f = sum(holds)
        dilated_t = (dilated_f - 5) // 17 * 5 + 2
        expected_starts = td.hold_map_frame_indices(holds)
        shapes = StreamShapes(video=(1, 24, dilated_t, 4, 4), audio=(1, 32, 2, 0))
        x = torch.zeros((1, 1, 1, shapes.video_size), dtype=torch.float32)
        full_video = (
            torch.arange(dilated_f, dtype=torch.float32)
            .view(1, 1, dilated_f, 1, 1)
            .expand(1, 3, dilated_f, 4, 4)
            .div(float(dilated_f))
        )

        # 1. VAE supporting keep_frame_indices receives starts directly and skips post-slice.
        received_keep = []

        def decode_with_keep(_z, *, keep_frame_indices=None):
            received_keep.append(list(keep_frame_indices) if keep_frame_indices is not None else None)
            if keep_frame_indices is not None:
                return full_video[:, :, keep_frame_indices]
            return full_video

        gen_k = Generation(shapes=shapes, seed=1, audio_scale=1.0, hold_map=holds)
        fake_vae_k = types.SimpleNamespace(
            device=torch.device("cpu"),
            vae_dtype=torch.float32,
            patcher=object(),
            first_stage_model=types.SimpleNamespace(decode=decode_with_keep),
        )
        fake_mm = types.SimpleNamespace(load_model_gpu=lambda _p: None, load_models_gpu=lambda _p, **_k: None)
        obj_k = types.SimpleNamespace(
            stage2_hook=None,
            generation=gen_k,
            capture_latents=False,
            steppe=None,
            audio_vae=None,
            forge_objects=types.SimpleNamespace(vae=fake_vae_k),
        )
        with patch.object(eng_mod, "memory_management", fake_mm):
            eng_mod.MiniMaxH3Engine.decode_first_stage(obj_k, x)

        self.assertEqual(received_keep, [expected_starts])
        self.assertEqual(tuple(gen_k.frames.shape), (39, 3, 4, 4))

        # 2. Legacy lambda VAE (and MagicMock with *args/**kwargs) does NOT receive keep_frame_indices; post-slice runs.
        for legacy_decode in (lambda _z: full_video, MagicMock(return_value=full_video)):
            gen_legacy = Generation(shapes=shapes, seed=1, audio_scale=1.0, hold_map=holds)
            fake_vae_l = types.SimpleNamespace(
                device=torch.device("cpu"),
                vae_dtype=torch.float32,
                patcher=object(),
                first_stage_model=types.SimpleNamespace(decode=legacy_decode),
            )
            obj_l = types.SimpleNamespace(
                stage2_hook=None,
                generation=gen_legacy,
                capture_latents=False,
                steppe=None,
                audio_vae=None,
                forge_objects=types.SimpleNamespace(vae=fake_vae_l),
            )
            with patch.object(eng_mod, "memory_management", fake_mm):
                eng_mod.MiniMaxH3Engine.decode_first_stage(obj_l, x)
            self.assertEqual(tuple(gen_legacy.frames.shape), (39, 3, 4, 4))
            torch.testing.assert_close(gen_legacy.frames, gen_k.frames)


@unittest.skipIf(torch is None, "needs torch")
class TAEH3PerfAndOffloadTests(unittest.TestCase):
    def setUp(self):
        import forge_stubs

        forge_stubs.install_comfy_kitchen_shim()
        from forge_h3.native import oom_recovery, taeh3

        self.taeh3 = taeh3
        self.rec = oom_recovery
        self.rec.reset()
        torch.manual_seed(0)
        self.decoder = taeh3.video_decoder().eval().requires_grad_(False)
        for p in self.decoder.parameters():
            torch.nn.init.normal_(p, std=0.05)

    def tearDown(self):
        self.taeh3._cached_decoders.clear()
        self.rec.reset()

    def test_streaming_gap_skipping_matches_decode_video_and_skips_dead_tokens(self):
        from forge_h3.native.streams import stream_shapes

        # 226 frames = 67 latent tokens; 2x2 storyboard targets are ~22 tokens apart (> 10-token warmup).
        frames = 226
        dec64 = self.decoder.double()
        latent = torch.randn(stream_shapes(frames, 64, 32).video, dtype=torch.float64)
        targets = self.taeh3.storyboard_frame_indices(frames, 4)

        processed_tokens = []
        orig_first = dec64[0].forward

        def count_tokens(x):
            processed_tokens.append(1)
            return orig_first(x)

        with torch.no_grad():
            full = self.taeh3.decode_video(dec64, latent)
            with patch.object(dec64[0], "forward", side_effect=count_tokens):
                streamed = self.taeh3._decode_frames_streaming(dec64, latent, targets, start_token=0)

        # Must skip dead middle tokens: 1 + 11 + 11 + 11 = 34 tokens processed instead of 67!
        self.assertLess(len(processed_tokens), latent.shape[2] - 20)
        self.assertEqual(len(streamed), 4)
        for idx, frame in zip(targets, streamed):
            self.assertLess(float((full[:, idx] - frame).abs().max()), 1e-11)

    def test_preview_vram_guard_downgrades_storyboard_and_skips_when_starved(self):
        from forge_h3.native.streams import stream_shapes

        shapes = stream_shapes(22, 64, 32)
        packed = shapes.pack(torch.randn(shapes.video), torch.randn(shapes.audio))
        preview = self.taeh3.PreviewDecoder(lambda: shapes, temporal=True, grid_of=lambda: self.taeh3.PREVIEW_GRID_2X2)
        preview.decoder.load_state_dict(self.decoder.state_dict())
        preview.eval()
        # Simulate a CUDA-bound decoder (by patching _free_cuda_vram and pretending active device is cuda).
        preview._preferred_device = torch.device("cuda", 0)

        # 1. Below 512 MiB (e.g. 300 MiB) while resident on CUDA -> downgrades 2x2 to single middle frame.
        fake_cuda_dev = types.SimpleNamespace(type="cuda")
        fake_weight = types.SimpleNamespace(device=fake_cuda_dev)
        with (
            patch.object(self.taeh3, "_free_cuda_vram", return_value=300 * 1024 * 1024),
            patch.object(preview, "_guard_cuda_vram", wraps=preview._guard_cuda_vram),
        ):
            # When weight is on CPU and preferred is CUDA, <512 MiB skips without moving onto starved GPU.
            out_offloaded = preview(packed)
            self.assertEqual(tuple(out_offloaded.shape), (1, 3, 16, 16))

        # Test direct downgrade branch when weight appears on CUDA (mock weight device in _guard_cuda_vram).
        orig_weight = preview.decoder[1].weight
        with patch.object(self.taeh3, "_free_cuda_vram", return_value=300 * 1024 * 1024):
            with patch.object(preview.decoder[1], "_parameters", {"weight": fake_weight}):
                rows, cols, skipped = preview._guard_cuda_vram(2, 2, shapes)
        self.assertEqual((rows, cols), (1, 1))
        self.assertIsNone(skipped)
        self.assertIs(preview.decoder[1].weight, orig_weight)

        # 2. Below 192 MiB -> offloads to CPU and returns safe placeholder (or last preview if cached).
        with patch.object(self.taeh3, "_free_cuda_vram", return_value=64 * 1024 * 1024):
            out_starved = preview(packed)
        self.assertEqual(tuple(out_starved.shape), (1, 3, 16, 16))
        self.assertTrue(float(out_starved.min()) >= 0.0 and float(out_starved.max()) <= 1.0)

    def test_offload_cached_to_cpu_called_by_oom_recovery_unload_all_models(self):
        preview = self.taeh3.PreviewDecoder(lambda: None, temporal=False)
        self.taeh3.register_cached(preview)

        # Move parameters to meta (stand-in for CUDA) so offload_cached_to_cpu detects non-CPU device.
        moved_calls = []

        def fake_to(*args, **kwargs):
            moved_calls.append((args, kwargs))
            return preview

        preview.to("meta")
        fake_mm = types.SimpleNamespace(unload_all_models=lambda: None)
        with patch.object(preview, "to", side_effect=fake_to):
            self.rec.unload_all_models(mm=fake_mm)

        self.assertEqual(len(moved_calls), 1)
        self.assertEqual(moved_calls[0][1].get("device"), "cpu")


if __name__ == "__main__":
    unittest.main()
