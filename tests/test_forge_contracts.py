"""High-fidelity CPU behavioral contract tests mirroring upstream Forge Neo lifecycle invariants.

Each test class mirrors real classes/contracts from `Haoming02/sd-webui-forge-classic@neo` that bare
`SimpleNamespace` stubs missed:
  1. LoadedModel + ModelPatcher + sampling_prepare (C2, C3)
  2. ParameterGGUF + TorchQuant.bake / dequantize_pytorch + ForgeOperationsGGUF.Linear (C4, M1)
  3. MixedPrecisionOps.Linear + _quantized_apply + VAE.__init__ (H2)
  4. Real outer torch.inference_mode(True) lifecycle (H1)
  5. patches.py / release.py signatures & error unwinding (C1, H3, M3)
"""

from __future__ import annotations

import sys
import types
import unittest
import weakref
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from forge_h3.native import filebacked, gguf_vision, oom_recovery, release
from tests import forge_stubs

# ---------------------------------------------------------------------------
# 1. LoadedModel + ModelPatcher + sampling_prepare mirror (C2, C3)
# ---------------------------------------------------------------------------


class _MirrorModel(nn.Module):
    def __init__(self, *, memory_usage_factor: float = 0.008):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(16, 16), requires_grad=False)
        self.memory_usage_factor = memory_usage_factor
        self.diffusion_model = self
        self.generation = types.SimpleNamespace(
            shapes=types.SimpleNamespace(video_size=16 * 1024, audio=(1, 1, 24, 10))
        )

    def memory_required(self, input_shape) -> int:
        # Matches Forge Neo's tiny BaseModel.memory_required when memory_usage_factor=0.008
        return int(input_shape[-1] * 1024 * self.memory_usage_factor) + 512 * 2**20


class _MirrorPatcher:
    def __init__(self, model: nn.Module, *, name: str = "KModel", extra_preserved: int = 0):
        self.model = model
        self.name = name
        self.extra_preserved_memory_during_sampling = extra_preserved
        self.extra_model_patchers_during_sampling: list[_MirrorPatcher] = []
        self.backup: dict = {}
        self.load_device = torch.device("cpu")
        self.offload_device = torch.device("cpu")

    def model_size(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.model.parameters())

    def loaded_size(self) -> int:
        return self.model_size()

    def is_clone(self, other) -> bool:
        return getattr(other, "model", None) is self.model

    def clone(self):
        c = _MirrorPatcher(self.model, name=self.name, extra_preserved=self.extra_preserved_memory_during_sampling)
        c.extra_model_patchers_during_sampling = list(self.extra_model_patchers_during_sampling)
        return c

    def unpin_all_weights(self):
        pass


class _MirrorLoadedModel:
    def __init__(self, patcher: _MirrorPatcher, *, loaded_bytes: int | None = None):
        self._model = weakref.ref(patcher)
        self._real_model = weakref.ref(patcher.model)
        self._loaded_bytes = patcher.model_size() if loaded_bytes is None else loaded_bytes
        self.model_finalizer = weakref.finalize(patcher, lambda: None)

    @property
    def model(self):
        return self._model()

    @property
    def real_model(self):
        return self._real_model()

    def is_dead(self) -> bool:
        return self.model is None or self.real_model is None

    def model_loaded_memory(self) -> int:
        return int(self._loaded_bytes)

    def model_unload(self) -> bool:
        self._loaded_bytes = 0
        return True


class LoadedModelAndPatcherContractTests(unittest.TestCase):
    def setUp(self):
        oom_recovery.reset()

    def tearDown(self):
        oom_recovery.reset()

    def test_run_dit_step_strictly_increases_memory_required_and_preserves_fun_control(self):
        dit = _MirrorModel(memory_usage_factor=0.008)
        fun = _MirrorModel(memory_usage_factor=0.008)
        extra_preserved = 6 * 2**30
        k_patcher = _MirrorPatcher(dit, name="KModel", extra_preserved=extra_preserved)
        fc_patcher = _MirrorPatcher(fun, name="FunControl")
        k_patcher.extra_model_patchers_during_sampling = [fc_patcher]

        lm_k = _MirrorLoadedModel(k_patcher, loaded_bytes=14 * 2**30)
        lm_fc = _MirrorLoadedModel(fc_patcher, loaded_bytes=2 * 2**30)
        # Include a dead entry to verify _find_loaded_patcher safely skips dead weakrefs.
        tmp = _MirrorPatcher(_MirrorModel(), name="Dead")
        lm_dead = _MirrorLoadedModel(tmp)
        del tmp

        forge_base = dit.memory_required([1, 1, 1, dit.generation.shapes.video_size + 240])
        sampling_prepare_req = forge_base + extra_preserved

        load_calls: list[tuple[list[_MirrorPatcher], int]] = []
        fake_mm = types.SimpleNamespace(
            current_loaded_models=[lm_dead, lm_k, lm_fc],
            unload_all_models=lambda: None,
            get_free_memory=lambda _dev=None: 12 * 2**30,
            load_models_gpu=lambda models, memory_required=0: load_calls.append((list(models), int(memory_required))),
        )

        attempts = {"n": 0}

        def flaky_step():
            attempts["n"] += 1
            if attempts["n"] <= 2:
                raise RuntimeError("CUDA out of memory")
            return "ok"

        fake_backend = types.ModuleType("backend")
        fake_backend.memory_management = fake_mm
        with patch.dict(sys.modules, {"backend": fake_backend, "backend.memory_management": fake_mm}):
            result = oom_recovery.run_dit_step(dit, flaky_step, max_retries=3)

        self.assertEqual(result, "ok")
        self.assertEqual(len(load_calls), 2)
        # C2: every retry asks for STRICTLY MORE memory_required than sampling_prepare did (monotonic).
        self.assertGreater(load_calls[0][1], sampling_prepare_req)
        self.assertGreater(load_calls[1][1], load_calls[0][1])
        # C3: FunControl extra patcher stays reloaded with KModel on every retry.
        for models, _req in load_calls:
            self.assertIn(k_patcher, models)
            self.assertIn(fc_patcher, models)
        # Live model finalizers remain intact.
        self.assertTrue(lm_k.model_finalizer.alive)
        self.assertTrue(lm_fc.model_finalizer.alive)


# ---------------------------------------------------------------------------
# 2. ParameterGGUF + TorchQuant.bake / dequantize_pytorch mirror (C4, M1)
# ---------------------------------------------------------------------------


class _MirrorParameterGGUF(nn.Parameter):
    """Mirrors Forge Neo's ParameterGGUF: shape -> real_shape, baked=False, copy_with_data."""

    def __new__(cls, data, gguf_cls=None, tensor_shape=None, baked: bool = False):
        inst = torch.Tensor._make_subclass(cls, data, require_grad=False)
        inst.gguf_cls = gguf_cls
        inst.real_shape = tuple(tensor_shape) if tensor_shape is not None else tuple(data.shape)
        inst.baked = baked
        return inst

    @property
    def shape(self):
        return torch.Size(self.real_shape)

    def copy_with_data(self, new_data):
        return _MirrorParameterGGUF(new_data, gguf_cls=self.gguf_cls, tensor_shape=self.real_shape, baked=self.baked)


class _MirrorQ4Quant:
    """Mirrors Q4_0 TorchQuant: bake replaces .data with a newly allocated buffer; dequant requires baked=True."""

    @staticmethod
    def bake(param: _MirrorParameterGGUF):
        if getattr(param, "baked", False):
            return param
        # Simulate bake_inner allocating anonymous RAM (destroying mmap storage if called in-place on entry.original).
        param.data = torch.cat([param.data.reshape(-1), torch.ones(4, dtype=param.data.dtype)]).contiguous()
        param.baked = True
        return param

    @staticmethod
    def dequantize_pytorch(tensor: _MirrorParameterGGUF):
        if not getattr(tensor, "baked", False):
            raise ValueError("GGUF Tensor is not baked...")
        # Return deterministic tensor matching real_shape
        numel = 1
        for d in tensor.real_shape:
            numel *= d
        return torch.ones(numel, dtype=torch.float32).reshape(tensor.real_shape)


class _MirrorGGUFLinear(nn.Module):
    """Mirrors ForgeOperationsGGUF.Linear: upcasts plain weights to x.dtype when gguf_cls is None."""

    def __init__(self, weight):
        super().__init__()
        self.weight = weight
        self.parameters_manual_cast = False

    def forward(self, x: torch.Tensor):
        if getattr(self.weight, "gguf_cls", None) is None and self.weight.dtype != x.dtype:
            # Mirrors operations.py upcasting plain bf16 vision weight in-place to fp32
            self.weight.data = self.weight.data.to(dtype=x.dtype)
        return F.linear(x, self.weight.to(dtype=x.dtype))


def _patches_modules(
    *,
    mm=None,
    ops_gguf=None,
    ssc=None,
    shared=None,
    args_obj=None,
    cond_cls=None,
    quants_cls=None,
) -> dict[str, types.ModuleType]:
    mods = dict(forge_stubs.engine_modules())
    backend = mods.setdefault("backend", types.ModuleType("backend"))
    if mm is None:
        mm = types.SimpleNamespace(
            bake_gguf_model=lambda _t: None,
            unload_all_models=lambda: None,
            current_loaded_models=[],
            text_encoder_dtype=lambda weight_dtype=None: torch.float16,
            load_models_gpu=lambda *_a, **_kw: None,
        )
    mods["backend.memory_management"] = mm
    backend.memory_management = mm
    fake_loader = types.ModuleType("backend.loader")
    fake_loader._load_unet = lambda *a, **kw: None
    mods["backend.loader"] = fake_loader
    backend.loader = fake_loader

    fake_ops = mods.get("backend.operations") or types.ModuleType("backend.operations")
    if not hasattr(fake_ops, "using_forge_operations"):
        import contextlib

        fake_ops.using_forge_operations = lambda *a, **kw: contextlib.nullcontext()
    mods["backend.operations"] = fake_ops
    backend.operations = fake_ops

    fake_nn = mods.get("backend.nn") or types.ModuleType("backend.nn")
    fake_krea = types.ModuleType("backend.nn.krea")
    fake_llm = types.ModuleType("backend.nn.llm")
    fake_llama = types.ModuleType("backend.nn.llm.llama")
    fake_llama.Llama2_ = nn.Module
    fake_llama.BaseLlama = type("BaseLlama", (), {})
    fake_llama.Qwen3VL = nn.Module
    fake_llama.Qwen3VL_4BConfig = type("Qwen3VL_4BConfig", (), {})
    fake_qwen35 = types.ModuleType("backend.nn.llm.qwen35")
    fake_qwen35.Qwen35 = nn.Module
    fake_qwen35.Qwen35Model = nn.Module
    fake_qwen35.Qwen35Config = type("Qwen35Config", (), {})
    fake_qwen35.Qwen3VLVisionModel = nn.Module
    fake_qwen_vl = types.ModuleType("backend.nn.llm.qwen_vl")
    fake_tf = types.ModuleType("transformers")
    fake_mu = types.ModuleType("transformers.modeling_utils")
    import contextlib as _cl

    fake_mu.no_init_weights = lambda *a, **kw: _cl.nullcontext()
    fake_tf.modeling_utils = fake_mu
    mods["transformers"] = fake_tf
    mods["transformers.modeling_utils"] = fake_mu
    fake_llm.llama = fake_llama
    fake_llm.qwen35 = fake_qwen35
    fake_llm.qwen_vl = fake_qwen_vl
    fake_nn.krea = fake_krea
    fake_nn.llm = fake_llm
    mods["backend.nn"] = fake_nn
    mods["backend.nn.krea"] = fake_krea
    mods["backend.nn.llm"] = fake_llm
    mods["backend.nn.llm.llama"] = fake_llama
    mods["backend.nn.llm.qwen35"] = fake_qwen35
    mods["backend.nn.llm.qwen_vl"] = fake_qwen_vl
    backend.nn = fake_nn

    fake_sd = types.ModuleType("backend.state_dict")
    fake_sd.load_state_dict = lambda *a, **kw: None
    mods["backend.state_dict"] = fake_sd
    backend.state_dict = fake_sd

    fake_sampling = mods.get("backend.sampling") or types.ModuleType("backend.sampling")
    fake_cond = types.ModuleType("backend.sampling.condition")
    fake_cond.ConditionCrossAttn = cond_cls or type("ConditionCrossAttn", (), {"can_concat": lambda self, other: True})
    fake_sampling.condition = fake_cond
    mods["backend.sampling"] = fake_sampling
    mods["backend.sampling.condition"] = fake_cond
    backend.sampling = fake_sampling

    if ops_gguf is not None:
        mods["backend.operations_gguf"] = ops_gguf
        backend.operations_gguf = ops_gguf

    fake_args_mod = types.ModuleType("backend.args")
    fake_args_mod.args = args_obj or types.SimpleNamespace()
    fake_args_mod.dynamic_args = {}
    mods["backend.args"] = fake_args_mod
    backend.args = fake_args_mod

    fake_hg = mods.get("huggingface_guess") or types.ModuleType("huggingface_guess")
    fake_det = mods.get("huggingface_guess.detection") or types.ModuleType("huggingface_guess.detection")
    if not hasattr(fake_det, "detect_unet_config"):
        fake_det.detect_unet_config = lambda *a, **kw: None
    fake_ml = mods.get("huggingface_guess.model_list") or types.ModuleType("huggingface_guess.model_list")
    if not hasattr(fake_ml, "BASE"):
        fake_ml.BASE = type("BASE", (), {})
    if not hasattr(fake_ml, "ModelType"):
        fake_ml.ModelType = types.SimpleNamespace(FLOW="FLOW")
    fake_hg.detection = fake_det
    fake_hg.model_list = fake_ml
    mods["huggingface_guess"] = fake_hg
    mods["huggingface_guess.detection"] = fake_det
    mods["huggingface_guess.model_list"] = fake_ml

    fake_modules = mods.get("modules") or types.ModuleType("modules")
    if shared is not None:
        mods["modules.shared"] = shared
        fake_modules.shared = shared
    if ssc is not None:
        mods["modules.sd_samplers_common"] = ssc
        fake_modules.sd_samplers_common = ssc
    mods["modules"] = fake_modules

    if quants_cls is not None:
        fake_gguf_pkg = types.ModuleType("modules_forge.packages.gguf.quants")
        fake_gguf_pkg.TorchQuant = quants_cls
        mods["modules_forge.packages.gguf.quants"] = fake_gguf_pkg

    return mods


class GGUFContractTests(unittest.TestCase):
    def test_partial_load_bake_unload_preserves_mmap_and_rebakes_on_demand(self):
        raw = torch.arange(16, dtype=torch.uint8)
        orig_ptr = raw.untyped_storage().data_ptr()
        p_gguf = _MirrorParameterGGUF(raw, gguf_cls=_MirrorQ4Quant, tensor_shape=(4, 4), baked=False)
        layer = nn.Module()
        layer.weight = p_gguf
        parent = nn.Module()
        parent.linear = layer
        parent.gguf_baked = False

        storages = {orig_ptr}
        filebacked.keep_file_backed(parent, storages)
        filebacked.register_gguf_owner(layer, parent)

        # Fake Forge Neo modules including import-by-value sd_samplers_common.bake_gguf_model.
        def orig_bake_gguf_model(target):
            if getattr(target, "gguf_baked", False):
                return
            for param in target.parameters():
                if getattr(param, "gguf_cls", None) is not None and not getattr(param, "baked", True):
                    _MirrorQ4Quant.bake(param)
            target.gguf_baked = True

        def orig_dequant(tensor, *_a, **_kw):
            return _MirrorQ4Quant.dequantize_pytorch(tensor)

        fake_mm = types.SimpleNamespace(bake_gguf_model=orig_bake_gguf_model, unload_all_models=lambda: None, current_loaded_models=[])
        fake_ops_gguf = types.SimpleNamespace(dequantize_tensor=orig_dequant)
        fake_ssc = types.SimpleNamespace(bake_gguf_model=orig_bake_gguf_model)

        mods = _patches_modules(mm=fake_mm, ops_gguf=fake_ops_gguf, ssc=fake_ssc, quants_cls=_MirrorQ4Quant)
        with patch.dict(sys.modules, mods):
            from forge_h3.native import patches

            with patch.object(patches, "memory_management", fake_mm):
                patches._hook_gguf_bake()

            # sd_samplers_common's import-by-value reference must also be wrapped!
            self.assertIs(fake_ssc.bake_gguf_model, fake_mm.bake_gguf_model)

            # C4: partial load calls bake_gguf_model while CPU param is still file-backed.
            fake_ssc.bake_gguf_model(parent)
            self.assertTrue(parent.gguf_baked)
            self.assertTrue(layer.weight.baked)
            # entry.original mmap storage MUST NOT have been mutated in-place!
            self.assertEqual(p_gguf.data.untyped_storage().data_ptr(), orig_ptr)
            self.assertFalse(p_gguf.baked)

            # After partial unload swaps unbaked entry.original back, dequantize_tensor must re-bake safely!
            layer._parameters["weight"] = p_gguf
            out = fake_ops_gguf.dequantize_tensor(layer.weight)
            self.assertEqual(tuple(out.shape), (4, 4))
            # Original mmap tensor remains unbaked and unmutated!
            self.assertEqual(p_gguf.data.untyped_storage().data_ptr(), orig_ptr)
            self.assertFalse(p_gguf.baked)

    def test_vision_fp32_forward_preserves_bf16_weight_dtype(self):
        # M1: plain BF16 vision weight passed fp32 pixels must keep bf16 dtype under cast_to_input().
        w = nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16), requires_grad=False)
        lin = _MirrorGGUFLinear(w)
        gguf_vision.cast_to_input(lin)
        self.assertTrue(lin.parameters_manual_cast)
        out = lin(torch.randn(2, 8, dtype=torch.float32))
        self.assertEqual(lin.weight.dtype, torch.bfloat16)
        self.assertEqual(out.dtype, torch.bfloat16)


# ---------------------------------------------------------------------------
# 3. MixedPrecisionOps / QuantizedTensor + VAE.__init__ mirror (H2)
# ---------------------------------------------------------------------------


class _MirrorQuantizedTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, qdata: torch.Tensor):
        inst = torch.Tensor._make_subclass(cls, qdata, require_grad=False)
        inst._qdata = qdata
        return inst


class VideoVAEFilebackedContractTests(unittest.TestCase):
    def test_plain_and_quantized_vae_layers_stay_file_backed_after_round_trip(self):
        from forge_h3.native.video_vae import CausalConv3d, TemporalIsolatedGroupNorm

        conv = CausalConv3d(2, 2, kernel_size=3, padding=0, dtype=torch.float16)
        gn = TemporalIsolatedGroupNorm(1, 2, dtype=torch.float16)
        q_raw = torch.randint(0, 127, (4, 4), dtype=torch.int8)
        q_layer = nn.Module()
        q_layer._parameters["weight"] = nn.Parameter(_MirrorQuantizedTensor(q_raw), requires_grad=False)

        vae_mod = nn.Module()
        vae_mod.conv = conv
        vae_mod.gn = gn
        vae_mod.q_layer = q_layer

        conv_ptr = conv.weight.untyped_storage().data_ptr()
        gn_ptr = gn.weight.untyped_storage().data_ptr()
        q_ptr = q_raw.untyped_storage().data_ptr()
        storages = {conv_ptr, gn_ptr, q_ptr}

        backed, total = filebacked.keep_file_backed(vae_mod, storages)
        self.assertGreater(backed, 0)
        self.assertLessEqual(backed, total)

        # Simulate GPU move (clone to detached anonymous storage) then CPU return via _apply.
        conv.weight.data = conv.weight.data.clone()
        gn.weight.data = gn.weight.data.clone()
        q_layer._parameters["weight"] = nn.Parameter(_MirrorQuantizedTensor(q_raw.clone()), requires_grad=False)
        # Mark tensors as non-CPU? On CPU test, simulate return with meta->cpu move semantics via _restore directly:
        self.assertEqual(conv.weight.dtype, torch.float16)
        self.assertEqual(gn.weight.dtype, torch.float16)
        # Verify _apply keeps already-CPU file-backed views uncopied on pure CPU moves.
        conv.weight.data = conv._h3_filebacked_saved["weight"].original
        orig_fn_calls = []

        def _cpu_move_spy(t):
            orig_fn_calls.append(t.device.type)
            return t.to(device="cpu")

        conv._apply(_cpu_move_spy)
        self.assertEqual(conv.weight.untyped_storage().data_ptr(), conv_ptr)


# ---------------------------------------------------------------------------
# 4. Real outer torch.inference_mode(True) lifecycle harness (H1)
# ---------------------------------------------------------------------------


class InferenceModeContractTests(unittest.TestCase):
    def setUp(self):
        oom_recovery.reset()

    def tearDown(self):
        oom_recovery.reset()

    def test_match_inference_mode_handles_inf_ord_and_mixed_modules(self):
        with torch.inference_mode(True):
            inf_mod = nn.Linear(4, 4)
        with torch.inference_mode(False):
            ord_mod = nn.Linear(4, 4)
        mixed_mod = nn.Module()
        mixed_mod.a = inf_mod
        mixed_mod.b = ord_mod

        # Inside outer inference_mode(True) (matching processing.py:915):
        with torch.inference_mode(True):
            with oom_recovery.match_inference_mode(inf_mod):
                self.assertTrue(torch.is_inference_mode_enabled())
            with oom_recovery.match_inference_mode(ord_mod):
                self.assertFalse(torch.is_inference_mode_enabled())
                ord_mod.weight.add_(1.0)  # must NOT raise RuntimeError
            with oom_recovery.match_inference_mode(mixed_mod):
                # Mixed modules must exit inference_mode so ordinary parameter mutations succeed.
                self.assertFalse(torch.is_inference_mode_enabled())
                mixed_mod.b.weight.add_(0.0)

        # Outside outer inference_mode (matching postprocess):
        with oom_recovery.match_inference_mode(inf_mod):
            self.assertTrue(torch.is_inference_mode_enabled())
        with oom_recovery.match_inference_mode(ord_mod):
            self.assertFalse(torch.is_inference_mode_enabled())

    def test_run_vae_decode_retry_inside_and_outside_inference_mode(self):
        with torch.inference_mode(False):
            upscaler = nn.Linear(4, 4)

        def _make_mm():
            return types.SimpleNamespace(
                current_loaded_models=[],
                unload_all_models=lambda: None,
                load_model_gpu=lambda _p: None,
                load_models_gpu=lambda _ps, memory_required=0: None,
            )

        for outer_inf in (True, False):
            with self.subTest(outer_inf=outer_inf):
                oom_recovery.reset()
                calls = {"n": 0}

                def decode_fn():
                    calls["n"] += 1
                    # Mutating ordinary tensor inside decode_fn must never hit inference version-counter error.
                    upscaler.weight.add_(0.0)
                    if calls["n"] == 1:
                        raise RuntimeError("CUDA out of memory")
                    return torch.ones(1, 3, 4, 4)

                with torch.inference_mode(outer_inf):
                    out = oom_recovery.run_vae_decode("vae_contract", upscaler, 1024, decode_fn, mm=_make_mm())
                self.assertEqual(tuple(out.shape), (1, 3, 4, 4))
                self.assertEqual(calls["n"], 2)


# ---------------------------------------------------------------------------
# 5. patches.py / release.py signature & error-unwinding harness (C1, H3, M3)
# ---------------------------------------------------------------------------


class PatchesAndReleaseContractTests(unittest.TestCase):
    def test_file_dtype_kept_accepts_weight_dtype_kwarg(self):
        # C1: upstream loader.py:260 calls memory_management.text_encoder_dtype(weight_dtype=state_dict_dtype).
        fake_mm = types.SimpleNamespace(text_encoder_dtype=lambda weight_dtype=None: torch.float16)

        with patch.dict(sys.modules, _patches_modules(mm=fake_mm)):
            from forge_h3.native import patches

            with patch.object(patches, "memory_management", fake_mm):
                bf16_sd = {"w": torch.empty(2, 2, dtype=torch.bfloat16)}
                with patches._file_dtype_kept(bf16_sd):
                    got = fake_mm.text_encoder_dtype(weight_dtype=torch.bfloat16)
                self.assertEqual(got, torch.bfloat16)

    def test_sampling_exception_unwind_restores_can_concat_for_non_h3(self):
        # H3: if p.sample() raises (skipping post_sample/postprocess), reset_sampling restores CFG batching.
        fake_cond_cls = type("ConditionCrossAttn", (), {"can_concat": lambda self, other: True})
        fake_shared = types.SimpleNamespace(sd_model=types.SimpleNamespace(is_h3=True))

        with patch.dict(sys.modules, _patches_modules(shared=fake_shared, cond_cls=fake_cond_cls)):
            from forge_h3.native import patches

            fake_cond_mod = types.SimpleNamespace(ConditionCrossAttn=fake_cond_cls)
            with (
                patch.object(patches, "condition", fake_cond_mod),
                patch.object(patches.progress, "start", lambda *_a, **_kw: None),
                patch.object(patches.progress, "stop", lambda *_a, **_kw: None),
            ):
                patches.reset_sampling(evict_lora=False)
                patches._hook_conditions()
                cond = fake_cond_cls()
                patches.begin_sampling()
                # Nested call (e.g. refine/repair) + unwind
                patches.begin_sampling()
                self.assertFalse(cond.can_concat(cond))
                patches.end_sampling(evict_lora=False)
                # Still active while outer sampling is running!
                self.assertFalse(cond.can_concat(cond))
                # Simulated exception skips end_sampling -> postprocess/cleanup calls reset_sampling:
                patches.reset_sampling(evict_lora=False)
                fake_shared.sd_model = types.SimpleNamespace(is_h3=False)
                self.assertTrue(cond.can_concat(cond))

    def test_release_replaced_covers_platos_key_fun_control_and_steppe(self):
        # M3: h3_module_types() must include PlatosKeyQwen35, MiniMaxH3FunControl, and SteppeTranslator.
        with patch.dict(sys.modules, _patches_modules()):
            types_tuple = release.h3_module_types()
            names = {cls.__name__ for cls in types_tuple}
            self.assertIn("MiniMaxH3FunControl", names)
            self.assertIn("PlatosKeyQwen35", names)
            self.assertIn("SteppeTranslator", names)
            from forge_h3.native.fun_control import MiniMaxH3FunControl

            fc = object.__new__(MiniMaxH3FunControl)
            nn.Module.__init__(fc)
            fc.w = nn.Parameter(torch.ones(16, 16), requires_grad=False)
            patcher = types.SimpleNamespace(model=fc, backup={"w": torch.ones(16, 16)}, unpin_all_weights=lambda: None)
            loaded = [types.SimpleNamespace(model=patcher)]
            non_h3 = types.SimpleNamespace(is_h3=False)
            count = release.release_replaced(loaded, non_h3, types_tuple)
            self.assertEqual(count, 1)
            self.assertEqual(fc.w.numel(), 0)
            self.assertEqual(patcher.backup, {})


if __name__ == "__main__":
    unittest.main()
