"""Targeted regression tests for Phase 1 Forge boundary, OOM, GGUF, and orchestration fixes."""

from __future__ import annotations

import contextlib
import sys
import types
import unittest
from unittest.mock import patch

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

from forge_h3.run_state import (
    ContinuationRunState,
    H3RunState,
    MediaRunState,
    SpotRepairRunState,
    VideoHiresRunState,
)


@unittest.skipIf(torch is None, "needs torch")
class Phase1BoundaryFixesTests(unittest.TestCase):
    def setUp(self):
        from forge_h3.native import oom_recovery

        oom_recovery.reset()

    def tearDown(self):
        from forge_h3.native import oom_recovery

        oom_recovery.reset()

    def test_c1_file_dtype_kept_accepts_weight_dtype_kwarg(self):
        from test_lifecycle_perf import _import_patches

        with _import_patches() as patches:
            fake_args = types.SimpleNamespace()
            with (
                patch.dict(sys.modules, {"backend.args": types.SimpleNamespace(args=fake_args)}),
                patch.object(patches, "floating_dtype", return_value=torch.bfloat16),
                patch.object(patches.memory_management, "text_encoder_dtype", lambda **_k: torch.float16, create=True),
            ):
                sd = {"w": torch.zeros(2, dtype=torch.bfloat16)}
                with patches._file_dtype_kept(sd):
                    got = patches.memory_management.text_encoder_dtype(weight_dtype=torch.bfloat16)
                self.assertEqual(got, torch.bfloat16)

    def test_c2_c3_run_dit_step_propagates_load_oom_and_reloads_extra_patchers(self):
        from forge_h3.native import oom_recovery

        gib = 2**30
        dit = types.SimpleNamespace(
            generation=types.SimpleNamespace(
                shapes=types.SimpleNamespace(video_size=24 * 12 * 32 * 32, audio=(1, 32, 2, 65))
            )
        )
        extra_control = types.SimpleNamespace(name="FunControl")
        unet_patcher = types.SimpleNamespace(
            model=types.SimpleNamespace(diffusion_model=dit, memory_required=lambda _s: 2 * gib),
            extra_preserved_memory_during_sampling=3 * gib,
            extra_model_patchers_during_sampling=[extra_control],
        )

        class _LM:
            def __init__(self, model):
                self.model = model

            def is_dead(self):
                return False

            def model_loaded_memory(self):
                return 12 * gib

            def model_unload(self):
                pass

        load_calls = []

        def fake_load(models, memory_required=0):
            load_calls.append((list(models), memory_required))
            if len(load_calls) == 1:
                raise RuntimeError("CUDA out of memory while loading")

        fake_mm = types.SimpleNamespace(
            current_loaded_models=[_LM(unet_patcher)],
            unload_all_models=lambda: None,
            load_models_gpu=fake_load,
        )
        fake_backend = types.ModuleType("backend")
        fake_backend.memory_management = fake_mm
        fn_calls = []

        def step_fn():
            fn_calls.append(True)
            if len(fn_calls) == 1:
                raise RuntimeError("CUDA out of memory in step")
            return "ok"

        with (
            patch.dict(sys.modules, {"backend": fake_backend, "backend.memory_management": fake_mm}),
            patch.object(oom_recovery, "_total_vram_bytes", return_value=24 * gib),
        ):
            out = oom_recovery.run_dit_step(dit, step_fn)

        self.assertEqual(out, "ok")
        # Attempt 1 load OOMed -> must NOT invoke step_fn on detached CPU model!
        self.assertEqual(len(fn_calls), 2)
        self.assertEqual(len(load_calls), 2)
        self.assertEqual(load_calls[0][0], [unet_patcher, extra_control])
        self.assertEqual(load_calls[1][0], [unet_patcher, extra_control])
        # Strictly monotonic memory_required including extra_preserved (2 + 3 = 5 GiB base).
        self.assertGreater(load_calls[0][1], 5 * gib)
        self.assertGreater(load_calls[1][1], load_calls[0][1])

    def test_c4_detach_cpu_gguf_before_bake_protects_original_mmap(self):
        from forge_h3.native import filebacked

        class _FakeGGUF(nn.Parameter):
            def __new__(cls, data, gguf_cls=object(), tensor_shape=None):
                obj = nn.Parameter.__new__(cls, data, requires_grad=False)
                obj.gguf_cls = gguf_cls
                obj.real_shape = tensor_shape or tuple(data.shape)
                obj.baked = False
                return obj

            def copy_with_data(self, data):
                return _FakeGGUF(data, gguf_cls=self.gguf_cls, tensor_shape=self.real_shape)

        raw = torch.arange(8, dtype=torch.uint8)
        orig_ptr = raw.untyped_storage().data_ptr()
        param = _FakeGGUF(raw)
        mod = nn.Module()
        mod.register_parameter("weight", param)
        filebacked.keep_file_backed(mod, {orig_ptr})

        detached = filebacked.detach_cpu_gguf_before_bake(mod)
        self.assertEqual(detached, 1)
        self.assertIsNot(mod.weight, param)
        self.assertEqual(param.data.untyped_storage().data_ptr(), orig_ptr)
        self.assertNotEqual(mod.weight.data.untyped_storage().data_ptr(), orig_ptr)
        self.assertFalse(mod.weight.baked)

        # Double keep_file_backed must not stack _apply wrappers.
        first_apply = mod._apply
        filebacked.keep_file_backed(mod, {orig_ptr})
        self.assertIs(mod._apply, first_apply)

    def test_h1_match_inference_mode_mixed_module_exits_inference_mode(self):
        from forge_h3.native import oom_recovery

        with torch.inference_mode(True):
            inf_p = nn.Parameter(torch.zeros(1), requires_grad=False)
        with torch.inference_mode(False):
            ord_p = nn.Parameter(torch.zeros(1), requires_grad=False)
        mod = nn.Module()
        mod.register_parameter("a", inf_p)
        mod.register_parameter("b", ord_p)

        with torch.inference_mode(True):
            with oom_recovery.match_inference_mode(mod):
                self.assertFalse(torch.is_inference_mode_enabled())

    def test_h3_sampling_depth_is_reentrant_and_reset_clears(self):
        import types

        from test_lifecycle_perf import _import_patches

        from forge_h3.native import progress as real_progress

        real_reset = real_progress.reset_live_preview_step
        with _import_patches() as patches:
            patches.reset_sampling(evict_lora=False)
            with (
                patch.object(patches.progress, "start") as start_mock,
                patch.object(patches.progress, "stop") as stop_mock,
                patch.object(patches.progress, "reset_live_preview_step") as reset_preview_mock,
            ):
                patches.begin_sampling()
                patches.begin_sampling()
                self.assertEqual(patches._sampling_depth, 2)
                self.assertEqual(start_mock.call_count, 1)
                self.assertEqual(reset_preview_mock.call_count, 2)
                patches.end_sampling(evict_lora=False)
                self.assertEqual(patches._sampling_depth, 1)
                self.assertEqual(stop_mock.call_count, 0)
                patches.end_sampling(evict_lora=False)
                self.assertEqual(patches._sampling_depth, 0)
                self.assertEqual(stop_mock.call_count, 1)

                patches.begin_sampling()
                patches.begin_sampling()
                patches.reset_sampling(evict_lora=False)
                self.assertEqual(patches._sampling_depth, 0)

            # Simulate a leaked _sampling_depth from an aborted run: reset_sampling before the next run restores
            # both progress.start() and progress.reset_live_preview_step() so Step 1 previews immediately.
            patches._sampling_depth = 1
            fake_state = types.SimpleNamespace(current_image_sampling_step=0)

            with (
                patch.object(patches.progress, "start") as start_mock,
                patch.object(
                    patches.progress,
                    "reset_live_preview_step",
                    side_effect=lambda: real_reset(fake_state),
                ) as reset_preview_mock,
            ):
                patches.reset_sampling(evict_lora=False)
                self.assertEqual(patches._sampling_depth, 0)
                patches.begin_sampling()
                self.assertEqual(patches._sampling_depth, 1)
                self.assertEqual(start_mock.call_count, 1)
                self.assertEqual(reset_preview_mock.call_count, 1)
                self.assertEqual(fake_state.current_image_sampling_step, -1)
                patches.reset_sampling(evict_lora=False)

    def test_m1_gguf_vision_hook_casts_input_without_mutating_weight_dtype(self):
        from forge_h3.native import gguf_vision

        layer = nn.Linear(4, 4, bias=False).to(dtype=torch.bfloat16)
        gguf_vision.cast_to_input(layer)
        x = torch.randn(2, 4, dtype=torch.float32)
        out = layer(x)
        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        self.assertEqual(out.dtype, torch.bfloat16)

    def test_m4_oom_diag_collect_report_uses_last_failed_phase_after_unwind(self):
        from forge_h3.native import oom_diag

        with self.assertRaises(RuntimeError):
            with oom_diag.phase("stage2_refine"):
                with oom_diag.phase("dit_blocks"):
                    raise RuntimeError("boom")
        self.assertEqual(oom_diag.current_phase(), "")
        self.assertEqual(oom_diag.last_failed_phase(), "stage2_refine > dit_blocks")
        report = oom_diag.collect_report(
            RuntimeError("CUDA out of memory"),
            engine=None,
            cuda_stats={"name": "GPU", "torch": "2", "cuda": "12", "free": 0, "total": 1,
                        "allocated": 0, "reserved": 0, "frag": 0, "peak": 0, "retries": 0, "ooms": 1},
            sys_ram=(0, 1),
            loaded_models=[],
            live_preview="",
            lora_stats=None,
        )
        self.assertIn("stage2_refine > dit_blocks", report)

        # Next clean phase clears last_failed_phase.
        with oom_diag.phase("ok_phase"):
            pass
        self.assertEqual(oom_diag.last_failed_phase(), "")

    def test_veda_reset_clears_cached_sigmas(self):
        from forge_h3.native.veda import bridge

        runner = bridge.VedaRunner(
            bundle=types.SimpleNamespace(num_layers=1),
            settings=types.SimpleNamespace(verbose=False, dense_steps=frozenset(), dense_layers=frozenset()),
        )
        runner._cached_sigmas_key = (123, (4,), 4, 1.0, 0.0)
        runner._cached_sigmas_list = [1.0, 0.5, 0.2, 0.0]
        runner.reset()
        self.assertIsNone(runner._cached_sigmas_key)
        self.assertIsNone(runner._cached_sigmas_list)


@unittest.skipIf(torch is None, "needs torch")
class Phase1OrchestrationFixesTests(unittest.TestCase):
    def test_bug7_add_control_preserves_low_rank_reserve(self):
        from forge_h3 import integration

        class _Unet:
            def __init__(self, video=0, lr=0):
                self._h3_video_reserve = video
                self._h3_low_rank_reserve = lr
                self.extra_preserved = 0
                self.extras = []
                self.model = types.SimpleNamespace(diffusion_model=types.SimpleNamespace(hidden_size=64))

            def clone(self):
                return _Unet(0, 0)

            def add_extra_model_patcher_during_sampling(self, patcher):
                self.extras.append(patcher)

            def add_extra_preserved_memory_during_sampling(self, amount):
                self.extra_preserved += amount

        orig = _Unet(video=100, lr=200)
        gen = types.SimpleNamespace(
            controls=[object()],
            shapes=types.SimpleNamespace(video_size=24 * 4 * 8 * 8, audio=(1, 32, 2, 10)),
        )
        engine = types.SimpleNamespace(
            generation=gen,
            forge_objects=types.SimpleNamespace(unet=orig),
            control_model=(None, object()),
        )
        p = types.SimpleNamespace(sd_model=engine)
        integration._add_control(p)
        self.assertEqual(engine.forge_objects.unet._h3_video_reserve, 100)
        self.assertEqual(engine.forge_objects.unet._h3_low_rank_reserve, 200)

    def test_bug7_release_heavy_h3_attrs_invokes_spot_repair_restore(self):
        from forge_h3 import integration

        restored = []
        p = types.SimpleNamespace(h3_state=H3RunState(media=MediaRunState(guide=object(), controls=[object()], reference_videos=[object()]), continuation=ContinuationRunState(source=object()), video_hires=VideoHiresRunState(decoupled=True), spot_repair=SpotRepairRunState(sampler_restore=lambda: restored.append(True))))
        integration._release_heavy_h3_attrs(p)
        self.assertEqual(restored, [True])
        self.assertIsNone(p.h3_state.spot_repair.sampler_restore)
        self.assertIsNone(p.h3_state.continuation.source)
        self.assertIsNone(p.h3_state.media.guide)
        self.assertEqual(p.h3_state.media.controls, [])
        self.assertEqual(p.h3_state.media.reference_videos, [])
        self.assertFalse(p.h3_state.video_hires.decoupled)

    def test_bug1_better_sound_uses_engine_flag_only(self):
        from forge_h3 import integration, video_hires

        vh = video_hires.VideoHiresSettings(scale=video_hires.SCALE_FROM_LATENT, steps=2, strength=0.55)
        fake_vae = types.SimpleNamespace(first_stage_model=types.SimpleNamespace(decode=lambda _z: None))
        engine = types.SimpleNamespace(better_sound=False, forge_objects=types.SimpleNamespace(vae=fake_vae))
        req = types.SimpleNamespace(output="Video")
        p = types.SimpleNamespace(h3_state=H3RunState(better_sound_requested=True, video_hires=VideoHiresRunState(settings=vh, windows=[object(), object()], source=types.SimpleNamespace(video_latent=torch.zeros(1, 24, 12, 4, 4))), spot_repair=SpotRepairRunState(job=None)))
        self.assertTrue(integration._is_from_latent_decoupled_eligible(p, req, engine))

    def test_spot_repair_stays_armed_after_postprocess_success(self):
        from forge_h3 import integration, spot_repair

        for mode in ("repair", "audio_repair"):
            with self.subTest(mode=mode):
                spec = spot_repair.SpotRepairSpec(mode=mode, in_frame=0, out_frame=5)
                job = spot_repair.ArmedSpotRepairJob(
                    tab="txt2img", source_path="clip.h3cont.safetensors", spec=spec,
                    basename="clip", width=256, height=256, frames=22, area_pct=10.0,
                )
                spot_repair.arm_job("txt2img", job)
                try:
                    gen = types.SimpleNamespace(
                        frames=torch.zeros(1, 3, 22, 256, 256),
                        skip_video_decode=False,
                        veda=None,
                    )
                    engine = types.SimpleNamespace(generation=gen, release_generation=lambda: None)
                    p = types.SimpleNamespace(sd_model=engine, h3_state=H3RunState(request=types.SimpleNamespace(output="Video"), video_hires=VideoHiresRunState(decoupled=False), spot_repair=SpotRepairRunState(job=job)))
                    processed = types.SimpleNamespace(comments="")
                    fake_shared = types.SimpleNamespace(state=types.SimpleNamespace(interrupted=False, skipped=False))
                    fake_patches = types.SimpleNamespace(reset_sampling=lambda **_k: None, end_sampling=lambda **_k: None)
                    fake_modules = types.SimpleNamespace(shared=fake_shared)
                    with (
                        patch.dict(
                            sys.modules,
                            {
                                "modules": fake_modules,
                                "modules.shared": fake_shared,
                                "forge_h3.native.patches": fake_patches,
                            },
                        ),
                        patch.object(integration, "_is_img2img", return_value=False),
                        patch.object(integration, "_write_video", return_value=None),
                        contextlib.nullcontext(),
                    ):
                        integration.postprocess(p, processed)
                    self.assertIs(spot_repair.get_armed_job("txt2img"), job)
                    spot_repair.clear_armed_job("txt2img")
                    self.assertIsNone(spot_repair.get_armed_job("txt2img"))
                finally:
                    spot_repair.clear_armed_job("txt2img")
