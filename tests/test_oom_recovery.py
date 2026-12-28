"""CPU unit tests for the multi-level OOM auto-recovery ladder (forge_h3.native.oom_recovery)."""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None

from forge_h3.run_state import H3RunState

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))


def _cuda_oom(msg: str = "CUDA out of memory. Tried to allocate 512.00 MiB"):
    oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None) if torch is not None else None
    if oom_cls is not None:
        return oom_cls(msg)
    return RuntimeError(msg)


def _fake_backend_mm(loaded_models=None, unload_all_cb=None, load_models_cb=None, load_single_cb=None):
    backend = types.ModuleType("backend")
    mm = types.ModuleType("backend.memory_management")
    mm.current_loaded_models = list(loaded_models or [])
    mm.unload_all_models = unload_all_cb or (lambda: mm.current_loaded_models.clear())
    mm.load_models_gpu = load_models_cb or (lambda *_a, **_k: None)
    mm.load_model_gpu = load_single_cb or (lambda *_a, **_k: None)
    backend.memory_management = mm
    return {"backend": backend, "backend.memory_management": mm}, mm


class OomRecoveryUnitTests(unittest.TestCase):
    def setUp(self):
        from forge_h3.native import oom_recovery

        self.rec = oom_recovery
        self.rec.reset()

    def tearDown(self):
        self.rec.reset()

    def test_is_oom_error_and_reset(self):
        self.assertTrue(self.rec.is_oom_error(_cuda_oom()))
        self.assertTrue(self.rec.is_oom_error(RuntimeError("HIP out of memory")))
        self.assertFalse(self.rec.is_oom_error(RuntimeError("shape mismatch")))
        self.assertFalse(self.rec.is_oom_error(ValueError("out of memory")))

        self.rec._state.proj_chunk = 512
        self.rec._state.mlp_chunk = 1024
        self.rec._state.vae_max_tile_batch = 1
        self.rec._state.extra_video_reserve_bytes = 3 * 2**30
        self.rec._state.extra_vae_reserve_bytes = 2 * 2**30
        self.rec._state.disable_lora_cache = True
        self.rec._state.recoveries = 7

        self.rec.reset()
        snap = self.rec.snapshot()
        self.assertEqual(snap["proj_chunk"], self.rec.DEFAULT_PROJ_CHUNK)
        self.assertEqual(snap["mlp_chunk"], self.rec.DEFAULT_MLP_CHUNK)
        self.assertEqual(snap["vae_max_tile_batch"], self.rec.DEFAULT_VAE_MAX_TILE_BATCH)
        self.assertEqual(snap["extra_video_reserve_bytes"], 0)
        self.assertEqual(snap["extra_vae_reserve_bytes"], 0)
        self.assertFalse(snap["disable_lora_cache"])
        self.assertEqual(snap["recoveries"], 0)


@unittest.skipIf(torch is None, "needs torch")
class Layer2DiTStepTests(unittest.TestCase):
    def setUp(self):
        import forge_stubs

        forge_stubs.install_comfy_kitchen_shim()
        from forge_h3.native import lora, oom_recovery, transformer

        self.lora = lora
        self.rec = oom_recovery
        self.transformer = transformer
        self.rec.reset()

    def tearDown(self):
        self.rec.reset()

    def test_dit_step_oom_restores_lora_reloads_patcher_and_streams(self):
        from test_lora_memory import OnlineLoRAPatch, _Adapter, _QuantLinear

        torch.manual_seed(2)
        layer = _QuantLinear(16, 16)
        orig_patch = OnlineLoRAPatch((1.0, _Adapter(torch.randn(16, 4), torch.randn(4, 16)), 1.0, None, None))
        layer.weight_function = [orig_patch]

        dit = self.transformer.MiniMaxH3Model.__new__(self.transformer.MiniMaxH3Model)
        nn.Module.__init__(dit)
        dit.layer = layer

        shapes = types.SimpleNamespace(
            unpack=lambda t: (t, torch.zeros(1, 0)),
            pack=lambda v, _a: v,
        )
        dit.generation = types.SimpleNamespace(
            shapes=shapes,
            refs=[],
            vision_spans=[],
            keyframes=[],
            seed=42,
            audio_scale=1.0,
            blank=None,
            controls=[],
            sparse=None,
            veda=types.SimpleNamespace(_step_counter=2),
            pinned_audio=None,
            pinned_video=None,
            video_denoise_mask=None,
        )
        dit.condition_payload = lambda *_a, **_k: {}

        unet_patcher = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=dit))

        class _LM:
            def __init__(self, model):
                self.model = model

            def model_loaded_memory(self):
                return 14 * 2**30

            def model_unload(self):
                pass

        load_calls = []
        unloaded_all = []
        stubs, mm = _fake_backend_mm(
            loaded_models=[_LM(unet_patcher)],
            unload_all_cb=lambda: unloaded_all.append(True) or mm.current_loaded_models.clear(),
            load_models_cb=lambda models, memory_required=0: load_calls.append((models, memory_required)),
        )

        step_calls = 0
        saw_weight_fn_restored_on_reload = []
        orig_load = mm.load_models_gpu

        def track_load(models, memory_required=0):
            saw_weight_fn_restored_on_reload.append(list(layer.weight_function))
            return orig_load(models, memory_required=memory_required)

        mm.load_models_gpu = track_load

        def fake_streams(pair, _t, _c, _opts, **_kw):
            nonlocal step_calls
            step_calls += 1
            dit.generation.veda._step_counter += 1
            if step_calls == 1:
                raise _cuda_oom()
            # On retry, LoRA cache must be disabled and Veda step counter reset.
            self.assertEqual(dit.generation.veda._step_counter, 3)
            self.assertTrue(self.rec.lora_cache_disabled())
            out = layer(pair[0])
            return out, pair[1]

        x = torch.randn(1, 16)
        t = torch.tensor([500.0])
        ctx = torch.randn(1, 1, 16)
        with (
            patch.dict(sys.modules, stubs),
            patch.object(dit, "forward_streams", side_effect=fake_streams),
            patch.object(self.rec, "_total_vram_bytes", return_value=24 * 2**30),
        ):
            out = dit.forward(x, t, ctx)

        self.assertEqual(step_calls, 2)
        self.assertEqual(len(unloaded_all), 1)
        self.assertEqual(len(load_calls), 1)
        self.assertEqual(load_calls[0][0], [unet_patcher])
        self.assertGreaterEqual(load_calls[0][1], 1536 * 2**20)
        self.assertEqual(saw_weight_fn_restored_on_reload, [[orig_patch]])
        self.assertEqual(layer.weight_function, [orig_patch])
        self.assertEqual(self.rec.extra_video_reserve_bytes(), 1536 * 2**20)
        self.assertEqual(out.shape, x.shape)
        # Verify lora.low_rank respects lora_cache_disabled() directly.
        self.assertTrue(self.rec.lora_cache_disabled())
        with self.lora.low_rank(dit):
            self.assertEqual(self.lora.last_stats().get("budget_bytes"), 0)
            self.assertFalse(self.lora.last_stats().get("cached"))

    def test_dit_step_sheds_gently_without_double_counting_reserves(self):
        # Reproduce 24 GiB RTX 3090: prev_loaded=15.0 GiB, forge_base=2.6 GiB, extra_preserved=2.2 GiB.
        gib = 2**30
        forge_base = int(2.6 * gib)
        extra_preserved = int(2.2 * gib)
        prev_loaded = 15 * gib
        total_vram = 24 * gib

        dit = types.SimpleNamespace(
            generation=types.SimpleNamespace(
                shapes=types.SimpleNamespace(video_size=24 * 22 * 72 * 128, audio=(1, 32, 2, 120))
            )
        )
        unet_patcher = types.SimpleNamespace(
            model=types.SimpleNamespace(diffusion_model=dit, memory_required=lambda _shape: forge_base),
            extra_preserved_memory_during_sampling=extra_preserved,
        )

        class _LM:
            def __init__(self, model):
                self.model = model

            def model_loaded_memory(self):
                return prev_loaded

            def model_unload(self):
                pass

        load_reqs: list[int] = []
        stubs, mm = _fake_backend_mm(
            loaded_models=[_LM(unet_patcher)],
            unload_all_cb=lambda: None,
            load_models_cb=lambda _models, memory_required=0: load_reqs.append(memory_required),
        )
        mm.current_loaded_models = [_LM(unet_patcher)]

        def always_oom():
            raise _cuda_oom()

        with (
            patch.dict(sys.modules, stubs),
            patch.object(self.rec, "_total_vram_bytes", return_value=total_vram),
            self.assertRaises(RuntimeError),
        ):
            self.rec.run_dit_step(dit, always_oom)

        initial_req = forge_base + extra_preserved
        self.assertEqual(
            load_reqs,
            [
                initial_req + 1536 * 2**20,
                initial_req + 1536 * 2**20 + 3 * gib,
                initial_req + 1536 * 2**20 + 3 * gib + 6 * gib,
                max(initial_req + 1536 * 2**20 + 3 * gib + 6 * gib + 6 * gib, total_vram),
            ],
        )
        self.assertEqual(self.rec.extra_video_reserve_bytes(), 6 * gib)

    def test_extra_video_reserve_flows_into_integration_reserve_video(self):
        from forge_h3 import integration

        self.rec._state.extra_video_reserve_bytes = 3 * 2**30
        added = []

        class _Unet:
            def __init__(self):
                self.model = types.SimpleNamespace(memory_required=lambda _s: 2 * 2**30)

            def clone(self):
                return self

            def add_extra_preserved_memory_during_sampling(self, amount):
                added.append(amount)

        gen = types.SimpleNamespace(
            shapes=types.SimpleNamespace(video=(1, 24, 12, 32, 32), video_size=24 * 12 * 32 * 32, audio=(1, 32, 2, 65)),
            keyframes=(),
            refs=(),
            vision_spans=(),
            veda=None,
            sparse=None,
        )
        p = types.SimpleNamespace(
            cfg_scale=1.0,
            sd_model=types.SimpleNamespace(generation=gen, forge_objects=types.SimpleNamespace(unet=_Unet())),
        )
        fake_engine = types.SimpleNamespace(video_sampling_memory=lambda *_a, **_k: 6 * 2**30)
        with patch.dict(sys.modules, {"forge_h3.native.engine": fake_engine}):
            integration._reserve_video(p)
            self.assertEqual(len(added), 1)

            added_base = []
            self.rec.reset()
            p.sd_model.forge_objects.unet = _Unet()
            p.sd_model.forge_objects.unet.add_extra_preserved_memory_during_sampling = added_base.append
            integration._reserve_video(p)
        self.assertEqual(added[0] - added_base[0], 3 * 2**30)

    def test_reserve_video_idempotent_across_window_retries(self):
        from forge_h3 import integration

        class _CloneUnet:
            def __init__(self, preserved=0):
                self.extra_preserved_memory_during_sampling = preserved
                self.model = types.SimpleNamespace(memory_required=lambda _s: 2 * 2**30)

            def clone(self):
                return _CloneUnet(self.extra_preserved_memory_during_sampling)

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
        p = types.SimpleNamespace(
            cfg_scale=1.0,
            sd_model=types.SimpleNamespace(generation=gen, forge_objects=types.SimpleNamespace(unet=_CloneUnet())),
        )
        fake_engine = types.SimpleNamespace(video_sampling_memory=lambda *_a, **_k: 5 * 2**30)
        fake_shared = types.SimpleNamespace(batch_cond_uncond=True)
        fake_modules = types.SimpleNamespace(shared=fake_shared)
        attempts = 0
        stubs, _mm = _fake_backend_mm([])

        def flaky_window():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise _cuda_oom("window retry OOM")
            return "ok"

        with patch.dict(
            sys.modules,
            {
                **stubs,
                "modules": fake_modules,
                "modules.shared": fake_shared,
                "forge_h3.native.engine": fake_engine,
            },
        ):
            integration._reserve_video(p)
            self.assertEqual(p.sd_model.forge_objects.unet.extra_preserved_memory_during_sampling, 3 * 2**30)
            result = self.rec.run_window_stage(
                "window_test",
                flaky_window,
                on_retry=lambda _a: integration._reserve_video(p),
            )
            self.assertEqual(result, "ok")
            # Initial 3 GiB + 1.5 GiB bump = 4.5 GiB (NOT 3 + 4.5 = 7.5 GiB!).
            self.assertEqual(
                p.sd_model.forge_objects.unet.extra_preserved_memory_during_sampling,
                3 * 2**30 + 1536 * 2**20,
            )

    def test_unload_all_models_offloads_taeh3(self):
        from forge_h3.native import taeh3

        offloaded = []
        fake_mm = types.SimpleNamespace(unload_all_models=lambda: None)
        with patch.object(taeh3, "offload_cached_to_cpu", side_effect=lambda: offloaded.append(True) or 1):
            self.rec.unload_all_models(mm=fake_mm)
        self.assertEqual(offloaded, [True])


@unittest.skipIf(torch is None, "needs torch")
class Layer3VaeAndUpscalerTests(unittest.TestCase):
    def setUp(self):
        import forge_stubs

        forge_stubs.install_comfy_kitchen_shim()
        from forge_h3.native import oom_recovery, video_vae

        self.rec = oom_recovery
        self.video_vae = video_vae
        self.rec.reset()

    def tearDown(self):
        self.rec.reset()

    def test_video_vae_decode_unloads_caps_tile_batch_and_recovers(self):
        vae_patcher = object()
        unloaded_all = []
        load_calls = []
        stubs, _mm = _fake_backend_mm(
            unload_all_cb=lambda: unloaded_all.append(True),
            load_models_cb=lambda models, memory_required=0: load_calls.append((models, memory_required)),
        )

        # Build a lightweight VideoVAE instance to test _decode_tile_row batch capping too.
        vae_mod = self.video_vae.MiniMaxH3VideoVAE.__new__(self.video_vae.MiniMaxH3VideoVAE)
        nn.Module.__init__(vae_mod)
        vae_mod.vae_ratio = 16
        seen_batches = []

        def fake_decode_pixels(group):
            seen_batches.append(group.shape[0])
            return torch.zeros(group.shape[0], 3, 4, 16, 16)

        vae_mod._decode_pixels = fake_decode_pixels
        z_row = torch.zeros(1, 24, 2, 16, 64)

        attempts = 0

        def decode_fn():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise _cuda_oom()
            list(vae_mod._decode_tile_row(z_row, [0, 256, 512, 768], [256, 256, 256, 256]))
            return torch.ones(1, 3, 4, 16, 16)

        with (
            patch.dict(sys.modules, stubs),
            patch.object(self.video_vae.kernels, "free_memory", return_value=16 * 2**30),
        ):
            out = self.rec.run_vae_decode(
                "video_vae_decode",
                vae_patcher,
                1024,
                decode_fn,
                allow_tile_cap=True,
            )

        self.assertEqual(out.shape, (1, 3, 4, 16, 16))
        self.assertEqual(attempts, 2)
        self.assertEqual(len(unloaded_all), 1)
        self.assertEqual(load_calls[0], ([vae_patcher], 1024))
        self.assertEqual(load_calls[1], ([vae_patcher], 1024 + 2 * 2**30))
        self.assertEqual(self.rec.vae_max_tile_batch(), 1)
        self.assertEqual(seen_batches, [1, 1, 1, 1])

    def test_detail_upscale_latent_retries_with_inference_mode_false(self):
        from forge_h3 import detail
        from forge_h3.native import latent_upscaler

        ordinary_w = torch.zeros(1, dtype=torch.bfloat16)
        model = types.SimpleNamespace(
            conv_in=types.SimpleNamespace(weight=ordinary_w),
            parameters=lambda: iter([ordinary_w]),
        )
        patcher = types.SimpleNamespace(model=model)
        unloaded_all = []
        load_inference_flags = []
        load_calls = []

        def track_load(models, memory_required=0):
            load_inference_flags.append(torch.is_inference_mode_enabled())
            load_calls.append((models, memory_required))

        stubs, _mm = _fake_backend_mm(
            unload_all_cb=lambda: unloaded_all.append(True),
            load_models_cb=track_load,
        )
        upscale_calls = 0

        def flaky_upscale(_model, x, h, w):
            nonlocal upscale_calls
            upscale_calls += 1
            if upscale_calls == 1:
                raise _cuda_oom()
            return torch.zeros(x.shape[0], x.shape[1], x.shape[2], h, w)

        with (
            patch.dict(sys.modules, stubs),
            patch.object(detail, "_upscaler_model", return_value=patcher),
            patch.object(latent_upscaler, "working_memory", return_value=512 * 2**20),
            patch.object(latent_upscaler, "upscale", side_effect=flaky_upscale),
            torch.inference_mode(),
        ):
            out = detail.upscale_latent(torch.zeros(1, 24, 2, 4, 4), 8, 8, "fake.safetensors")

        self.assertEqual(out.shape, (1, 24, 2, 8, 8))
        self.assertEqual(upscale_calls, 2)
        self.assertEqual(len(unloaded_all), 1)
        self.assertEqual(load_inference_flags, [False, False])
        self.assertEqual(load_calls[0][1], 512 * 2**20)
        self.assertEqual(load_calls[1][1], 512 * 2**20 + 2 * 2**30)


@unittest.skipIf(torch is None, "needs torch")
class Layer4MultiWindowTests(unittest.TestCase):
    def setUp(self):
        from forge_h3.native import oom_recovery

        self.rec = oom_recovery
        self.rec.reset()

    def tearDown(self):
        self.rec.reset()

    def test_run_from_latent_windows_retries_only_failing_window(self):
        from forge_h3 import extend, video_hires

        chunk_wins = [
            video_hires.LatentUpscaleWindow(start_lat=0, end_lat=12, frames=39, overlap_frames=0),
            video_hires.LatentUpscaleWindow(start_lat=5, end_lat=17, frames=39, overlap_frames=22),
            video_hires.LatentUpscaleWindow(start_lat=10, end_lat=22, frames=39, overlap_frames=22),
        ]
        prompts = ["scene A", "scene B", "scene C"]

        class _Engine:
            def __init__(self):
                self.first_frame = None
                self.last_frame = None
                self.guide = None
                self.guide_latents = None
                self.capture_latents = False
                self.video_shift = 12.0
                self.audio_shift = 3.0
                self.forge_objects = types.SimpleNamespace(
                    unet=object(),
                    vae=types.SimpleNamespace(
                        device=torch.device("cpu"),
                        vae_dtype=torch.float32,
                        first_stage_model=types.SimpleNamespace(
                            decode=lambda z: torch.zeros(1, 3, extend.pixel_frames(int(z.shape[2])), int(z.shape[3]) * 16, int(z.shape[4]) * 16)
                        ),
                    ),
                )
                self.generation = types.SimpleNamespace(
                    seed=1,
                    shapes=types.SimpleNamespace(
                        video=(1, 24, 12, 16, 16),
                        video_size=24 * 12 * 16 * 16,
                        audio=(1, 32, 2, 65),
                        pack=lambda _v, _a: torch.zeros(1, 1, 1, 1),
                        unpack=lambda _x: (torch.zeros(1, 24, 12, 16, 16), torch.zeros(1, 32, 2, 65)),
                    ),
                    video_latent=torch.zeros(1, 24, 12, 16, 16),
                    audio_latent=torch.zeros(1, 32, 2, 65),
                    frames=torch.zeros(39, 3, 256, 256),
                    waveform=torch.zeros(2, round(39 / 24 * 32000)),
                    pinned_audio=None,
                    audio_scale=1.0,
                    veda=None,
                )

            def set_guide(self, g):
                self.guide = g

            def set_guide_latents(self, gl):
                self.guide_latents = gl

            def set_capture_latents(self, flag):
                self.capture_latents = flag

            def set_flow_shifts(self, v, a):
                self.video_shift, self.audio_shift = v, a

            def prepare(self, _f, _w, _h, seed):
                self.generation.seed = seed
                return (1, 1, 1, 1)

            def decode_first_stage(self, _x):
                self.generation.video_latent = torch.zeros(1, 24, 12, 16, 16)
                self.generation.audio_latent = torch.zeros(1, 32, 2, 65)
                self.generation.frames = torch.zeros(39, 3, 256, 256)
                self.generation.waveform = torch.zeros(2, round(39 / 24 * 32000))

        seed_attempts: list[int] = []
        reserve_seen_by_seed: list[tuple[int, int]] = []

        class _FlakySampler:
            def sample_img2img(self, p_s2, x, *_a, **_k):
                seed = p_s2.seeds[0]
                seed_attempts.append(seed)
                # Window 2 (seed=2) OOMs once on first try, succeeds on retry.
                if seed == 2 and seed_attempts.count(2) == 1:
                    raise _cuda_oom("window 2 OOM")
                return x

        class _RNG:
            def __init__(self, shape, *_a, **_k):
                self.shape = shape

            def next(self):
                return torch.zeros(self.shape)

        fake_shared = types.SimpleNamespace(state=types.SimpleNamespace(interrupted=False, skipped=False))
        fake_rng = types.SimpleNamespace(ImageRNG=_RNG)
        fake_sd_samplers = types.SimpleNamespace(create_sampler=lambda _n, _e: _FlakySampler())
        fake_modules = types.SimpleNamespace(shared=fake_shared, rng=fake_rng, sd_samplers=fake_sd_samplers)
        fake_patches = types.SimpleNamespace(begin_sampling=lambda: None, end_sampling=lambda: None)
        stubs, _mm = _fake_backend_mm([])
        stubs.update({
            "modules": fake_modules,
            "modules.shared": fake_shared,
            "modules.rng": fake_rng,
            "modules.sd_samplers": fake_sd_samplers,
            "forge_h3.native.patches": fake_patches,
        })

        src_state = extend.ContinuationState(
            path=Path("full.h3full.safetensors"),
            video_latent=torch.zeros(1, 24, 22, 8, 8),
            audio_latent=torch.zeros(1, 32, 2, 120),
            frames=extend.pixel_frames(22),
            width=128,
            height=128,
            seed=1,
            is_full=True,
        )
        req = types.SimpleNamespace(width=256, height=256, frames=39, include_audio=True)
        settings = video_hires.VideoHiresSettings(
            scale=video_hires.SCALE_FROM_LATENT, source_latent="full.h3full.safetensors", steps=2, strength=0.55
        )
        p = types.SimpleNamespace(cfg_scale=1.0, prompt=prompts[0], negative_prompt="", h3_state=H3RunState(captured_sample_call={
                "kind": "sample",
                "args": (None, torch.zeros(1, 1, 1, 1), "cond", "uc"),
                "kwargs": {},
            }))

        def record_reserve(p_s2):
            seed = p_s2.seeds[0] if hasattr(p_s2, "seeds") else -1
            reserve_seen_by_seed.append((seed, self.rec.extra_video_reserve_bytes()))

        with (
            patch.dict(sys.modules, stubs),
            patch.object(
                video_hires.detail,
                "upscale_latent",
                side_effect=lambda lat, h, w, _p: torch.full((lat.shape[0], lat.shape[1], lat.shape[2], h, w), 1.0),
            ),
            patch("forge_h3.continuation_runner.encode_window_conditioning", return_value="cond"),
            tempfile.TemporaryDirectory() as tmp,
        ):
            res = video_hires.run_from_latent_windows(
                p,
                req,
                settings,
                _Engine(),
                source_state=src_state,
                windows=chunk_wins,
                prompts=prompts,
                first_frames=np.zeros((39, 256, 256, 3), dtype=np.uint8),
                first_audio=np.zeros((2, round(39 / 24 * 32000)), dtype=np.float32),
                first_video_latent=torch.zeros(1, 24, 12, 16, 16),
                first_audio_latent=torch.zeros(1, 32, 2, 65),
                upscaler_path="u.safetensors",
                regen_lora=None,
                crossfade_frames=6,
                checkpoint_path=Path(tmp) / f"out{extend.SUFFIX}",
                full_checkpoint_path=Path(tmp) / f"out{extend.FULL_SUFFIX}",
                save_latent=False,
                save_full_latent=False,
                setup_attention_fn=lambda _p: None,
                reserve_video_fn=record_reserve,
            )

        # Window 1 already completed before loop; Window 2 ran twice (seed 2); Window 3 ran once (seed 3).
        self.assertEqual(res[7], 3)  # completed
        self.assertFalse(res[9])  # was_interrupted
        self.assertEqual(seed_attempts, [2, 2, 3])
        # Window 3 automatically receives the ratcheted +1.5 GiB reserve from Window 2's retry.
        self.assertEqual(self.rec.extra_video_reserve_bytes(), 1536 * 2**20)
        self.assertEqual(reserve_seen_by_seed[0][1], 0)
        self.assertEqual(reserve_seen_by_seed[-1][1], 1536 * 2**20)


class OOMTracebackReleaseTests(unittest.TestCase):
    def setUp(self):
        from forge_h3.native import oom_recovery

        self.rec = oom_recovery
        self.rec.reset()

    def tearDown(self):
        self.rec.reset()

    def test_run_dit_step_releases_dead_frame_locals_before_retry_and_preserves_final_tb(self):
        import gc
        import weakref

        class _LiveLocal:
            pass

        stubs, _mm = _fake_backend_mm(unload_all_cb=lambda: None, load_models_cb=lambda *_a, **_k: None)
        refs: list[weakref.ReferenceType[_LiveLocal]] = []
        attempts = 0
        alive_on_retry: list[bool] = []

        def flaky():
            nonlocal attempts
            attempts += 1
            if attempts > 1:
                gc.collect()
                alive_on_retry.append(refs[-1]() is not None)
            if attempts == 1:
                local_buf = _LiveLocal()
                refs.append(weakref.ref(local_buf))
                raise _cuda_oom("attempt 1 OOM")
            return "recovered"

        with patch.dict(sys.modules, stubs):
            res = self.rec.run_dit_step(object(), flaky, max_retries=2)
        self.assertEqual(res, "recovered")
        self.assertEqual(alive_on_retry, [False])

        # When retries exhaust, the final exception's traceback is preserved for diagnostics.
        def always_oom():
            raise _cuda_oom("exhausted OOM")

        final_frames: list[str] = []
        with patch.dict(sys.modules, stubs):
            try:
                self.rec.run_dit_step(object(), always_oom, max_retries=1)
                self.fail("Expected exhausted OOM to raise")
            except RuntimeError as exc:
                tb = exc.__traceback__
                while tb is not None:
                    final_frames.append(tb.tb_frame.f_code.co_name)
                    tb = tb.tb_next
        self.assertIn("always_oom", final_frames)

    def test_run_vae_decode_and_window_stage_release_dead_frame_locals_before_retry(self):
        import gc
        import weakref

        class _LiveLocal:
            pass

        fake_mm = types.SimpleNamespace(
            unload_all_models=lambda: None,
            load_models_gpu=lambda *_a, **_k: None,
            load_model_gpu=lambda *_a, **_k: None,
        )
        stubs, _mm = _fake_backend_mm(unload_all_cb=lambda: None, load_models_cb=lambda *_a, **_k: None)

        # run_vae_decode
        vae_refs: list[weakref.ReferenceType[_LiveLocal]] = []
        vae_attempts = 0
        vae_alive: list[bool] = []

        def flaky_vae():
            nonlocal vae_attempts
            vae_attempts += 1
            if vae_attempts > 1:
                gc.collect()
                vae_alive.append(vae_refs[-1]() is not None)
            if vae_attempts == 1:
                local_buf = _LiveLocal()
                vae_refs.append(weakref.ref(local_buf))
                raise _cuda_oom("vae OOM")
            return "vae_ok"

        self.assertEqual(self.rec.run_vae_decode("vae_tb", None, 0, flaky_vae, mm=fake_mm), "vae_ok")
        self.assertEqual(vae_alive, [False])

        # run_window_stage
        win_refs: list[weakref.ReferenceType[_LiveLocal]] = []
        win_attempts = 0
        win_alive: list[bool] = []

        def flaky_win():
            nonlocal win_attempts
            win_attempts += 1
            if win_attempts > 1:
                gc.collect()
                win_alive.append(win_refs[-1]() is not None)
            if win_attempts == 1:
                local_buf = _LiveLocal()
                win_refs.append(weakref.ref(local_buf))
                raise _cuda_oom("win OOM")
            return "win_ok"

        with patch.dict(sys.modules, stubs):
            self.assertEqual(self.rec.run_window_stage("win_tb", flaky_win), "win_ok")
        self.assertEqual(win_alive, [False])


if __name__ == "__main__":
    unittest.main()
