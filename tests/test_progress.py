"""Progress inside a sampling step: what the tracker counts, and the text in Forge's progress bar."""

import time
import types
import unittest
from unittest.mock import patch

try:
    import comfy_kitchen  # noqa: F401
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "needs torch and comfy-kitchen")
class ProgressTests(unittest.TestCase):
    def setUp(self):
        from forge_h3.native import progress
        self.progress = progress
        self.addCleanup(progress.stop)
        self.cpu = torch.device("cpu")

    def test_the_step_follows_the_schedule_and_blocks_count_once_the_gpu_reached_them(self):
        reached = []
        tracker = self.progress.Tracker(event=lambda device: types.SimpleNamespace(query=lambda n=len(events): n in reached))
        events = []
        sigmas = torch.tensor([1.0, 0.9, 0.6, 0.0])
        self.assertEqual(tracker.text(), "")
        tracker.begin(0.9001, sigmas, 50, self.cpu)
        for _ in range(3):
            tracker.block()
            events.append(None)
        self.assertEqual(tracker.text(), "Step 2/3, block 0/50")
        # the events finish in order; one past an unfinished one does not count yet
        reached += [0, 2]
        self.assertEqual(tracker.text(), "Step 2/3, block 1/50")
        reached.append(1)
        self.assertEqual(tracker.text(), "Step 2/3, block 3/50")
        # the next model call starts over, and a sampler without a schedule shows the blocks alone
        tracker.begin(0.6, sigmas, 50, self.cpu)
        self.assertEqual(tracker.text(), "Step 3/3, block 0/50")
        tracker.begin(0.6, None, 50, self.cpu)
        self.assertEqual(tracker.text(), "Block 0/50")

    def wait_for(self, condition):
        deadline = time.time() + 5
        while not condition() and time.time() < deadline:
            time.sleep(0.01)
        self.assertTrue(condition())

    def test_the_text_comes_and_goes_with_the_sampling(self):
        state = types.SimpleNamespace(job="task", textinfo=None, sampling_step=0, job_no=0)
        tracker = self.progress.start(state, interval=0.01)
        self.assertIs(self.progress.current(), tracker)
        tracker.begin(1.0, torch.tensor([1.0, 0.5, 0.0]), 50, self.cpu)
        tracker.block()
        self.wait_for(lambda: state.textinfo == "Step 1/2, block 1/50")
        # Forge writes its percentage after the text from the second step on
        state.sampling_step = 1
        self.wait_for(lambda: state.textinfo == "Step 1/2, block 1/50 |")
        self.progress.stop()
        self.assertIsNone(state.textinfo)
        self.assertIsNone(self.progress.current())

    def test_another_text_stays_and_a_failed_job_ends_the_thread(self):
        state = types.SimpleNamespace(job="task", textinfo="Downloading", sampling_step=0, job_no=0)
        tracker = self.progress.start(state, interval=0.01)
        tracker.begin(1.0, None, 50, self.cpu)
        time.sleep(0.1)
        self.assertEqual(state.textinfo, "Downloading")
        thread = self.progress._thread
        state.job = ""  # Forge's state.end(), with no call to stop()
        self.wait_for(lambda: not thread.is_alive())
        self.assertIsNone(self.progress.current())

    def test_the_dit_reports_every_block(self):
        from test_native import tiny_dit

        from forge_h3.native.streams import Generation, stream_shapes
        dit = tiny_dit(17)
        shapes = stream_shapes(5, 64, 64)
        dit.generation = Generation(shapes=shapes, seed=1, audio_scale=1.0)
        tracker = self.progress.Tracker()
        size = shapes.video_size + int(torch.tensor(shapes.audio[1:]).prod())
        x, context = torch.randn(1, 1, 1, size), torch.randn(1, 7, 48)
        options = {"sampling_sigmas": torch.tensor([1.0, 0.9, 0.0])}
        with torch.no_grad(), patch.object(self.progress, "_tracker", tracker):
            out = dit(x, torch.tensor([900.0]), context, dict(options))
        blocks = len(dit.blocks)
        self.assertEqual(tracker.text(), f"Step 2/2, block {blocks}/{blocks}")
        # watching does not change the result
        with torch.no_grad():
            self.assertTrue(torch.equal(out, dit(x, torch.tensor([900.0]), context, dict(options))))

    def test_configure_advance_and_phase_progress(self):
        totals = []
        tq = types.SimpleNamespace(updateTotal=lambda n: totals.append(n))
        state = types.SimpleNamespace(
            job="task",
            job_count=-1,
            job_no=0,
            sampling_step=5,
            sampling_steps=10,
            current_image_sampling_step=4,
            textinfo=None,
        )
        self.addCleanup(self.progress.set_stage, None, state=state)

        self.progress.configure_jobs(28, total_steps=54, state=state, total_tqdm=tq)
        self.assertEqual(state.job_count, 28)
        self.assertEqual(totals, [54])

        self.progress.advance_job(2, sampling_steps=3, state=state)
        self.assertEqual(state.job_no, 2)
        self.assertEqual(state.sampling_step, 0)
        self.assertEqual(state.sampling_steps, 3)
        self.assertEqual(state.current_image_sampling_step, -1)

        self.progress.advance_job(state=state)
        self.assertEqual(state.job_no, 3)

        self.progress.update_phase_progress(120, 400, label="VAE decode 120/400f", state=state)
        self.assertEqual(state.sampling_step, 120)
        self.assertEqual(state.sampling_steps, 400)
        self.assertEqual(state.textinfo, "VAE decode 120/400f |")

        # Clamp out-of-range values
        self.progress.update_phase_progress(999, 400, state=state)
        self.assertEqual(state.sampling_step, 400)

        self.progress.set_stage(None, state=state)
        self.assertIsNone(state.textinfo)

    def test_stage_prefix_combines_with_watch_and_preserves_external_text(self):
        state = types.SimpleNamespace(job="task", textinfo=None, sampling_step=0, job_no=2)
        self.addCleanup(self.progress.set_stage, None, state=state)

        with self.progress.stage("Window 3/10", state=state):
            self.assertEqual(state.textinfo, "Window 3/10 |")
            tracker = self.progress.start(state, interval=0.01)
            tracker.begin(1.0, torch.tensor([1.0, 0.5, 0.0]), 50, self.cpu)
            tracker.block()
            self.wait_for(lambda: state.textinfo == "Window 3/10 · Step 1/2, block 1/50 |")
            self.progress.stop()
            # Stopping watcher restores the active stage prefix
            self.assertEqual(state.textinfo, "Window 3/10 |")
        # Exiting stage clears textinfo
        self.assertIsNone(state.textinfo)

        # External textinfo stays untouched even while stage + watcher run
        state.textinfo = "Downloading"
        with self.progress.stage("Window 4/10", state=state):
            tracker = self.progress.start(state, interval=0.01)
            tracker.begin(1.0, None, 50, self.cpu)
            time.sleep(0.08)
            self.assertEqual(state.textinfo, "Downloading")
            self.progress.stop()


if __name__ == "__main__":
    unittest.main()
