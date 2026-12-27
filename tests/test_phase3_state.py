"""Focused unit tests for Phase 3 primitives: H3RunState, engine invariants, and sampler_hooks."""

from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import patch

from forge_h3 import sampler_hooks
from forge_h3.run_state import (
    ContinuationRunState,
    DecoupledHiresCache,
    DesmearRunState,
    DetailRunState,
    H3RunState,
    MediaRunState,
    SpotRepairRunState,
    VideoHiresRunState,
    ensure_run_state,
    get_run_state,
)
from tests import forge_stubs


class RunStateTests(unittest.TestCase):
    def test_get_and_ensure_run_state(self):
        p = types.SimpleNamespace()
        self.assertIsNone(get_run_state(p))
        state = ensure_run_state(p)
        self.assertIsInstance(state, H3RunState)
        self.assertIs(ensure_run_state(p), state)
        self.assertIs(get_run_state(p), state)
        self.assertEqual(state.experimental, "")

    def test_restore_samplers_restores_map_without_invoking_sample(self):
        calls = []

        def orig_sample(*_a, **_kw):
            calls.append("orig_sample")

        def orig_i2i(*_a, **_kw):
            calls.append("orig_i2i")

        sampler = types.SimpleNamespace(sample=lambda: None, sample_img2img=lambda: None)
        state = H3RunState(
            captured_sample_call={
                "sampler": sampler,
                "restore": orig_sample,
                "restore_map": {"sample": orig_sample, "sample_img2img": orig_i2i},
            }
        )
        state.restore_samplers()
        self.assertEqual(calls, [])
        self.assertIs(sampler.sample, orig_sample)
        self.assertIs(sampler.sample_img2img, orig_i2i)
        self.assertNotIn("restore", state.captured_sample_call)
        self.assertNotIn("restore_map", state.captured_sample_call)

    def test_restore_samplers_fallback_single_restore_without_invoking(self):
        calls = []

        def orig_sample(*_a, **_kw):
            calls.append("orig_sample")

        sampler = types.SimpleNamespace(sample=lambda: None)
        state = H3RunState(captured_sample_call={"sampler": sampler, "restore": orig_sample})
        state.restore_samplers()
        self.assertEqual(calls, [])
        self.assertIs(sampler.sample, orig_sample)

    def test_restore_samplers_runs_registered_and_spot_repair_in_lifo_order(self):
        order = []
        state = H3RunState()
        fn1 = lambda: order.append("fn1")  # noqa: E731
        fn2 = lambda: order.append("fn2")  # noqa: E731
        fn_sr = lambda: order.append("sr")  # noqa: E731
        state.register_sampler_restore(fn1)
        state.register_sampler_restore(fn1)  # dedup
        state.register_sampler_restore(fn2)
        state.spot_repair.sampler_restore = fn_sr
        state.restore_samplers()
        self.assertEqual(order, ["sr", "fn2", "fn1"])
        self.assertIsNone(state.spot_repair.sampler_restore)
        self.assertEqual(state.sampler_restore_fns, [])

    def test_release_heavy_payloads_keep_still_snapback(self):
        ref = object()
        state = H3RunState(
            media=MediaRunState(
                first_frame=object(),
                last_frame=object(),
                references=[ref],
                reference_images=[object()],
                reference_audios=[object()],
                reference_videos=[object()],
                guide=object(),
                controls=[object()],
                soundtrack=object(),
            ),
            continuation=ContinuationRunState(
                source=object(),
                end_source=object(),
                tail=object(),
                end_head=object(),
                deferred_first=object(),
                deferred_last=object(),
                full_result=object(),
            ),
            video_hires=VideoHiresRunState(
                source=object(),
                saved_full_res={"k": 1},
                windows=[object()],
                prompts=["p"],
                decoupled=True,
                cache=DecoupledHiresCache(
                    upscaled_source=object(),
                    regen_unet=object(),
                    cond_cache={"a": 1},
                    uc_cache={"b": 2},
                    desmear_holds=[1],
                    desmear_only_latent=object(),
                    desmear_orig_audio=object(),
                    desmear_stretched_audio=object(),
                ),
            ),
            desmear=DesmearRunState(settings=object(), model_path="m.safetensors"),
            spot_repair=SpotRepairRunState(job=object(), saved_checkpoint="x", bridge_bg_pinned=True),
            detail=DetailRunState(draft_latent=object()),
            captured_sample_call={"fn": None},
            reserve_low_rank_fn=lambda _p: None,
        )
        state.release_heavy_payloads(keep_still_snapback=True)
        self.assertEqual(state.media.references, [ref])
        self.assertIsNone(state.media.first_frame)
        self.assertIsNone(state.media.guide)
        self.assertEqual(state.media.controls, [])
        self.assertIsNone(state.continuation.source)
        self.assertFalse(state.video_hires.decoupled)
        self.assertIsNone(state.video_hires.cache.upscaled_source)
        self.assertIsNone(state.video_hires.cache.regen_unet)
        self.assertIsNone(state.desmear.settings)
        self.assertIsNone(state.spot_repair.job)
        self.assertFalse(state.spot_repair.bridge_bg_pinned)
        self.assertIsNone(state.detail.draft_latent)
        self.assertIsNone(state.captured_sample_call)
        self.assertIsNone(state.reserve_low_rank_fn)

        state.release_heavy_payloads(keep_still_snapback=False)
        self.assertEqual(state.media.references, [])


class SamplerHooksTests(unittest.TestCase):
    def test_wrap_sampler_restores_on_exception_via_run_state(self):
        orig = lambda *a, **kw: "orig"  # noqa: E731
        sampler = types.SimpleNamespace(sample=orig)
        p = types.SimpleNamespace(sampler=sampler)

        def handler(_orig, _restore, *_a, **_kw):
            raise RuntimeError("boom")

        sampler_hooks.wrap_sampler(p, handler, attr="sample")
        self.assertIsNot(sampler.sample, orig)
        with self.assertRaises(RuntimeError):
            sampler.sample()
        # Still wrapped until restore_samplers() runs on cleanup
        ensure_run_state(p).restore_samplers()
        self.assertIs(sampler.sample, orig)

    def test_wrap_samplers_restores_both_atomically(self):
        orig_s = lambda: "s"  # noqa: E731
        orig_i = lambda: "i"  # noqa: E731
        sampler = types.SimpleNamespace(sample=orig_s, sample_img2img=orig_i)
        p = types.SimpleNamespace(sampler=sampler)

        def handler(name, orig_fn, restore_all, *a, **kw):
            restore_all()
            return (name, orig_fn(*a, **kw))

        restore_all, originals = sampler_hooks.wrap_samplers(p, handler, attrs=("sample", "sample_img2img"))
        self.assertEqual(set(originals), {"sample", "sample_img2img"})
        self.assertEqual(sampler.sample_img2img(), ("sample_img2img", "i"))
        self.assertIs(sampler.sample, orig_s)
        self.assertIs(sampler.sample_img2img, orig_i)
        restore_all()  # idempotent


class EngineInvariantTests(unittest.TestCase):
    def _new_engine(self):
        with patch.dict(sys.modules, forge_stubs.engine_modules()):
            from forge_h3.native.engine import MiniMaxH3Engine

            return object.__new__(MiniMaxH3Engine)

    def test_set_generation_syncs_engine_and_diffusion_model(self):
        dm = types.SimpleNamespace(generation=None)
        unet = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=dm))
        eng = self._new_engine()
        eng.forge_objects = types.SimpleNamespace(unet=unet)
        eng.generation = None

        gen = object()
        eng.set_generation(gen)
        self.assertIs(eng.generation, gen)
        self.assertIs(dm.generation, gen)

        eng.set_generation(None)
        self.assertIsNone(eng.generation)
        self.assertIsNone(dm.generation)

    def test_scoped_conditioning_restores_on_exception(self):
        eng = self._new_engine()
        eng.first_frame = "f0"
        eng.last_frame = "l0"
        eng.guide = "g0"
        eng.guide_latents = "gl0"
        eng.controls = ["c0"]

        with self.assertRaises(ValueError):
            with eng.scoped_conditioning(first_frame=None, last_frame="l1", guide=None, controls=[]):
                self.assertIsNone(eng.first_frame)
                self.assertEqual(eng.last_frame, "l1")
                self.assertIsNone(eng.guide)
                self.assertEqual(eng.guide_latents, "gl0")
                self.assertEqual(eng.controls, [])
                raise ValueError("fail inside scope")

        self.assertEqual(eng.first_frame, "f0")
        self.assertEqual(eng.last_frame, "l0")
        self.assertEqual(eng.guide, "g0")
        self.assertEqual(eng.guide_latents, "gl0")
        self.assertEqual(eng.controls, ["c0"])


if __name__ == "__main__":
    unittest.main()
