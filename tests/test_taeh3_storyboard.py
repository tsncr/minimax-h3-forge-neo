"""CPU tests for multi-frame storyboard live preview in native/taeh3.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

try:
    from safetensors.torch import save_file
except ImportError:
    save_file = None


@unittest.skipIf(torch is None, "needs torch")
class TAEH3StoryboardTests(unittest.TestCase):
    def setUp(self):
        from forge_h3.native import taeh3

        self.taeh3 = taeh3
        torch.manual_seed(0)
        self.decoder = taeh3.video_decoder().eval().requires_grad_(False)
        for p in self.decoder.parameters():
            torch.nn.init.normal_(p, std=0.05)

    def test_parse_preview_grid(self):
        t = self.taeh3
        self.assertEqual(t.parse_preview_grid(t.PREVIEW_GRID_2X2), (2, 2))
        self.assertEqual(t.parse_preview_grid("2x2"), (2, 2))
        self.assertEqual(t.parse_preview_grid("  2X2  "), (2, 2))
        self.assertEqual(t.parse_preview_grid(t.PREVIEW_GRID_2X3), (2, 3))
        self.assertEqual(t.parse_preview_grid("2x3"), (2, 3))
        self.assertEqual(t.parse_preview_grid(t.PREVIEW_GRID_SINGLE), (1, 1))
        self.assertEqual(t.parse_preview_grid("1x1"), (1, 1))
        self.assertEqual(t.parse_preview_grid("single"), (1, 1))
        self.assertEqual(t.parse_preview_grid(None), (1, 1))
        self.assertEqual(t.parse_preview_grid("unknown"), (1, 1))

    def test_storyboard_frame_indices(self):
        idx = self.taeh3.storyboard_frame_indices
        self.assertEqual(idx(22, 4), [0, 7, 14, 21])
        self.assertEqual(idx(73, 4), [0, 24, 48, 72])
        self.assertEqual(idx(73, 6), [0, 14, 29, 43, 58, 72])
        self.assertEqual(idx(124, 6), [0, 25, 49, 74, 98, 123])
        self.assertEqual(idx(5, 4), [0, 1, 3, 4])
        self.assertEqual(idx(73, 1), [36])
        self.assertEqual(idx(1, 4), [0, 0, 0, 0])

    def test_decode_storyboard_matches_decode_video_per_cell(self):
        from forge_h3.native.streams import stream_shapes

        t = self.taeh3
        gap = t.STORYBOARD_GAP
        for frames in (22, 73, 124):
            latent = torch.randn(stream_shapes(frames, 64, 32).video)
            with torch.inference_mode():
                full = t.decode_video(self.decoder, latent)
            self.assertEqual(full.shape[1], frames)
            for rows, cols in ((2, 2), (2, 3)):
                with torch.inference_mode():
                    sheet = t.decode_storyboard(self.decoder, latent, rows, cols)
                expected_h = rows * 32 + (rows - 1) * gap
                expected_w = cols * 64 + (cols - 1) * gap
                self.assertEqual(tuple(sheet.shape), (1, 3, expected_h, expected_w))
                targets = t.storyboard_frame_indices(frames, rows * cols)
                for cell_idx, target_idx in enumerate(targets):
                    r, c = divmod(cell_idx, cols)
                    y0 = r * (32 + gap)
                    x0 = c * (64 + gap)
                    cell = sheet[:, :, y0:y0 + 32, x0:x0 + 64]
                    self.assertLess(
                        float((full[:, target_idx] - cell).abs().max()),
                        2e-3,
                        f"frames={frames} grid={rows}x{cols} cell={cell_idx} target={target_idx}",
                    )
                # Verify 2 px divider background.
                h_gap = sheet[:, :, 32:32 + gap, :]
                v_gap = sheet[:, :, :, 64:64 + gap]
                self.assertTrue(torch.allclose(h_gap, torch.full_like(h_gap, t.STORYBOARD_BG)))
                self.assertTrue(torch.allclose(v_gap, torch.full_like(v_gap, t.STORYBOARD_BG)))

        # Verify mathematically exact equivalence in float64 (eliminates fp32 batch=1 vs batch=T conv rounding).
        dec64 = self.decoder.double()
        lat64 = torch.randn(stream_shapes(22, 64, 32).video, dtype=torch.float64)
        with torch.no_grad():
            full64 = t.decode_video(dec64, lat64)
            sheet64 = t.decode_storyboard(dec64, lat64, 2, 3)
        for cell_idx, target_idx in enumerate(t.storyboard_frame_indices(22, 6)):
            r, c = divmod(cell_idx, 3)
            y0, x0 = r * (32 + gap), c * (64 + gap)
            cell64 = sheet64[:, :, y0:y0 + 32, x0:x0 + 64]
            self.assertLess(float((full64[:, target_idx] - cell64).abs().max()), 1e-10)

    def test_storyboard_caps_longest_edge_and_preserves_aspect(self):
        t = self.taeh3
        frame_h, frame_w = 1152, 1920
        target_ratio = frame_w / frame_h
        for rows, cols in ((2, 2), (2, 3)):
            tile_h, tile_w = t._storyboard_tile_size(frame_h, frame_w, rows, cols)
            self.assertEqual(tile_h % 2, 0)
            self.assertEqual(tile_w % 2, 0)
            out_h = rows * tile_h + (rows - 1) * t.STORYBOARD_GAP
            out_w = cols * tile_w + (cols - 1) * t.STORYBOARD_GAP
            self.assertLessEqual(max(out_h, out_w), t.MAX_STORYBOARD_EDGE)
            ratio = tile_w / tile_h
            self.assertLess(abs(ratio - target_ratio) / target_ratio, 0.01)

            frames = [torch.rand(1, 3, frame_h, frame_w, dtype=torch.float16) for _ in range(rows * cols)]
            sheet = t.tile_storyboard(frames, rows, cols)
            self.assertEqual(tuple(sheet.shape), (1, 3, out_h, out_w))
            self.assertEqual(sheet.dtype, torch.float16)

    @unittest.skipIf(save_file is None, "needs safetensors")
    def test_preview_decoder_grid_modes_live_switch_and_stills(self):
        from forge_h3.native.streams import stream_shapes

        t = self.taeh3
        gap = t.STORYBOARD_GAP
        video_shapes = stream_shapes(22, 64, 32)
        still_shapes = stream_shapes(1, 64, 32)
        packed_video = video_shapes.pack(torch.randn(video_shapes.video), torch.randn(video_shapes.audio)).half()
        packed_still = still_shapes.pack(torch.randn(still_shapes.video), torch.randn(still_shapes.audio)).half()

        current_shapes = video_shapes
        current_grid = t.PREVIEW_GRID_2X2

        with tempfile.TemporaryDirectory() as tmp:
            video_file = Path(tmp, "taeh3.safetensors")
            frame_file = Path(tmp, "kijai.safetensors")
            state = {f"decoder.{k}": v.half() for k, v in self.decoder.state_dict().items()}
            save_file({**state, "encoder.0.weight": torch.zeros(1)}, video_file)
            save_file(t.decoder().state_dict(), frame_file)

            # Backward compatibility: grid_of=None keeps single middle frame.
            compat = t.load(str(video_file), lambda: current_shapes)
            self.assertEqual(tuple(compat(packed_video).shape), (1, 3, 32, 64))

            for path, expected_temporal in ((video_file, True), (frame_file, False)):
                preview = t.load(str(path), lambda: current_shapes, grid_of=lambda: current_grid)
                self.assertEqual(preview.temporal, expected_temporal)

                # 2x2 storyboard on multi-frame video.
                current_shapes = video_shapes
                current_grid = t.PREVIEW_GRID_2X2
                img_2x2 = preview(packed_video)
                self.assertEqual(tuple(img_2x2.shape), (1, 3, 2 * 32 + gap, 2 * 64 + gap))
                self.assertTrue(float(img_2x2.min()) >= 0.0 and float(img_2x2.max()) <= 1.0)

                # Live switch to single middle frame without reload.
                current_grid = t.PREVIEW_GRID_SINGLE
                img_single = preview(packed_video)
                self.assertEqual(tuple(img_single.shape), (1, 3, 32, 64))

                # Live switch to 2x3 storyboard without reload.
                current_grid = t.PREVIEW_GRID_2X3
                img_2x3 = preview(packed_video)
                self.assertEqual(tuple(img_2x3.shape), (1, 3, 2 * 32 + gap, 3 * 64 + 2 * gap))

                # 1-frame still always renders as a single frame even when 2x2 is selected.
                current_shapes = still_shapes
                current_grid = t.PREVIEW_GRID_2X2
                img_still = preview(packed_still)
                self.assertEqual(tuple(img_still.shape), (1, 3, 32, 64))

                # Forge's taesd_decode mutates the returned tensor in-place outside inference_mode.
                img_mut = img_2x2.mul_(2).sub_(1)
                self.assertTrue(float(img_mut.min()) >= -1.0 and float(img_mut.max()) <= 1.0)

    def test_streaming_decode_middle_matches_decode_video(self):
        from forge_h3.native.streams import stream_shapes

        t = self.taeh3
        for frames in (22, 73, 124):
            latent = torch.randn(stream_shapes(frames, 64, 32).video)
            with torch.no_grad():
                full = t.decode_video(self.decoder, latent)
                middle = t.decode_middle(self.decoder, latent)
            self.assertLess(
                float((full[:, frames // 2] - middle).abs().max()),
                1e-3,
                f"frames={frames}",
            )

        # Single-frame still repeats into a chunk and decodes cleanly.
        still = torch.randn(stream_shapes(1, 64, 32).video)
        with torch.no_grad():
            still_out = t.decode_middle(self.decoder, still)
        self.assertEqual(tuple(still_out.shape), (1, 3, 32, 64))

        dec64 = self.decoder.double()
        lat64 = torch.randn(stream_shapes(22, 64, 32).video, dtype=torch.float64)
        with torch.no_grad():
            full64 = t.decode_video(dec64, lat64)
            mid64 = t.decode_middle(dec64, lat64)
        self.assertLess(float((full64[:, 11] - mid64).abs().max()), 1e-10)

    @unittest.skipIf(save_file is None, "needs safetensors")
    def test_load_dtype_policy_cpu_fp32_and_cuda_half(self):
        t = self.taeh3
        self.assertIsNone(t._select_load_dtype(torch.device("cpu"), torch.float16))
        self.assertIsNone(t._select_load_dtype(torch.device("cpu"), torch.bfloat16))
        self.assertEqual(t._select_load_dtype(torch.device("cuda", 0), torch.float16), torch.float16)
        self.assertEqual(t._select_load_dtype(torch.device("cuda", 0), torch.bfloat16), torch.bfloat16)
        self.assertIsNone(t._select_load_dtype(torch.device("cuda", 0), torch.float32))

        with tempfile.TemporaryDirectory() as tmp:
            fp16_file = Path(tmp, "taeh3.safetensors")
            state = {f"decoder.{k}": v.half() for k, v in self.decoder.state_dict().items()}
            save_file(state, fp16_file)
            loaded = t.load(str(fp16_file), lambda: None, device="cpu")
            self.assertEqual(loaded.decoder[1].weight.dtype, torch.float32)

    def test_reset_live_preview_step_enables_step_one_and_subsequent_windows(self):
        import types

        from forge_h3.native import progress

        # Simulate Forge initializing current_image_sampling_step = 0 (or stuck at 7 from a previous 8-step window).
        for initial in (0, 7):
            state = types.SimpleNamespace(current_image_sampling_step=initial)
            progress.reset_live_preview_step(state)
            self.assertEqual(state.current_image_sampling_step, -1)
            # Forge checks: sampling_step - current_image_sampling_step >= interval
            # k-diffusion step 1 passes i=0, step 2 passes i=1.
            self.assertGreaterEqual(0 - state.current_image_sampling_step, 1)
            self.assertLess(0 - state.current_image_sampling_step, 2)
            self.assertGreaterEqual(1 - state.current_image_sampling_step, 2)


if __name__ == "__main__":
    unittest.main()
