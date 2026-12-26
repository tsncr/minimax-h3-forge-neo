"""CPU tests for CUDA queue pacing and mid-step interruption in native/progress.py."""

from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


class _FakeInterruptedException(BaseException):
    pass


class _FakeEvent:
    def __init__(self, idx: int, sync_log: list[int], on_sync=None):
        self.idx = idx
        self._sync_log = sync_log
        self._on_sync = on_sync

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        self._sync_log.append(self.idx)
        if self._on_sync is not None:
            self._on_sync(self.idx)


class MidStepInterruptTests(unittest.TestCase):
    def setUp(self):
        from forge_h3.native import progress

        self.progress = progress

    def _fake_forge_modules(self, state):
        modules_pkg = types.ModuleType("modules")
        shared_mod = types.ModuleType("modules.shared")
        shared_mod.state = state
        samplers_mod = types.ModuleType("modules.sd_samplers_common")
        samplers_mod.InterruptedException = _FakeInterruptedException
        return {
            "modules": modules_pkg,
            "modules.shared": shared_mod,
            "modules.sd_samplers_common": samplers_mod,
        }

    def test_pace_double_buffers_events_and_handles_missing_synchronize(self):
        sync_log: list[int] = []
        created: list[int] = []

        def make_event(_device):
            idx = len(created)
            created.append(idx)
            return _FakeEvent(idx, sync_log)

        tracker = self.progress.Tracker(event=make_event)
        tracker.begin(1.0, None, 6, "cuda:0")
        for i in range(6):
            tracker.pace(max_in_flight=2)
            tracker.block()
            if i < 2:
                self.assertEqual(sync_log, [])
            else:
                self.assertEqual(sync_log, list(range(i - 1)))

        # Events without synchronize() (e.g., test_progress.py mocks) and CPU None events do not fail.
        for factory in (lambda _d: types.SimpleNamespace(query=lambda: True), lambda _d: None):
            t = self.progress.Tracker(event=factory)
            t.begin(1.0, None, 5, "cpu")
            for _ in range(5):
                t.pace(max_in_flight=2)
                t.block()

    @unittest.skipIf(torch is None, "needs torch")
    def test_is_interrupted_and_raise_if_interrupted_guard_step0_latent(self):
        state = types.SimpleNamespace(interrupted=False, skipped=False, current_latent=None)
        fallback = torch.randn(1, 1, 1, 8, requires_grad=True)
        with patch.dict(sys.modules, self._fake_forge_modules(state)):
            self.assertFalse(self.progress.is_interrupted())
            self.progress.raise_if_interrupted(fallback)
            self.assertIsNone(state.current_latent)

            # interrupted=True populates step-0 current_latent (detached) and raises exact Forge exception.
            state.interrupted = True
            with self.assertRaises(_FakeInterruptedException):
                self.progress.raise_if_interrupted(fallback)
            self.assertIsNotNone(state.current_latent)
            self.assertFalse(state.current_latent.requires_grad)
            self.assertTrue(torch.equal(state.current_latent, fallback.detach()))

            # skipped=True also interrupts, without overwriting an already-populated current_latent.
            existing = torch.zeros(1, 1, 1, 8)
            state.interrupted = False
            state.skipped = True
            state.current_latent = existing
            with self.assertRaises(_FakeInterruptedException):
                self.progress.raise_if_interrupted(fallback)
            self.assertIs(state.current_latent, existing)

    @unittest.skipIf(torch is None, "needs torch")
    def test_simulated_50_block_loop_stops_after_interrupt(self):
        state = types.SimpleNamespace(interrupted=False, skipped=False, current_latent=None)
        fallback = torch.ones(1, 1, 1, 4)
        executed: list[int] = []
        sync_log: list[int] = []

        def on_sync(event_idx: int):
            # Trigger interrupt while block 4's pace() is waiting on block 2's event (event_idx == 2).
            if event_idx == 2:
                state.interrupted = True

        def make_event(_device):
            return _FakeEvent(len(executed) - 1, sync_log, on_sync=on_sync)

        tracker = self.progress.Tracker(event=make_event)
        tracker.begin(1.0, None, 50, "cuda:0")
        with patch.dict(sys.modules, self._fake_forge_modules(state)):
            with self.assertRaises(_FakeInterruptedException):
                for i in range(50):
                    tracker.pace()
                    self.progress.raise_if_interrupted(fallback)
                    executed.append(i)
                    tracker.block()

        # Blocks 0..3 ran (wait on event 2 happens before block 4 runs), then stopped immediately before block 4.
        self.assertEqual(executed, [0, 1, 2, 3])
        self.assertEqual(sync_log, [0, 1, 2])
        self.assertTrue(torch.equal(state.current_latent, fallback))


if __name__ == "__main__":
    unittest.main()
