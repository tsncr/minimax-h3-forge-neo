"""Unit and Gradio wiring tests for the H3 latent window_specs editor."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from forge_h3 import (
    extend,
    latent_editor,
    recent_latents,
    video_hires,
    video_hires_plan,
)
from forge_h3.contracts import FPS, H3Error


def _make_dummy_checkpoint(
    path: Path,
    *,
    frames: int,
    width: int = 64,
    height: int = 64,
    seed: int = 42,
    window_specs: list[dict] | None = None,
    previous_video: str = "",
    is_full: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    lat_t = extend.latent_frames(frames)
    aud_t = max(1, round(frames / FPS * extend.AUDIO_LATENTS_PER_SECOND))
    vid = torch.arange(lat_t, dtype=torch.float32).view(1, 1, lat_t, 1, 1).expand(
        1, 24, lat_t, height // extend.SPATIAL, width // extend.SPATIAL
    ).contiguous()
    aud = torch.arange(aud_t, dtype=torch.float32).view(1, 1, 1, aud_t).expand(1, 32, 2, aud_t).contiguous()
    extend.save_checkpoint(
        path,
        vid,
        aud,
        frames=frames,
        width=width,
        height=height,
        seed=seed,
        previous_video=previous_video,
        is_full=is_full,
        window_specs=window_specs,
    )
    return vid, aud


class LatentEditorTests(unittest.TestCase):
    def test_load_editable_specs_multi_single_and_legacy_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 124f => 37 latent frames
            multi_specs = [
                extend.window_spec_entry(0, 17, overlap_frames=0, prompt="first shot", seed=11),
                extend.window_spec_entry(10, 37, overlap_frames=22, prompt="second shot", seed=22),
            ]
            multi_path = root / "multi.h3full.safetensors"
            _make_dummy_checkpoint(multi_path, frames=124, seed=11, window_specs=multi_specs)
            summary, loaded = latent_editor.load_editable_window_specs(multi_path)
            self.assertEqual(summary.frames, 124)
            self.assertEqual(loaded, multi_specs)

            # Single-window checkpoint
            single_spec = [extend.window_spec_entry(0, 17, overlap_frames=0, prompt="solo", seed=9)]
            single_path = root / "single.h3cont.safetensors"
            _make_dummy_checkpoint(single_path, frames=56, seed=9, window_specs=single_spec, is_full=False)
            _s2, loaded_single = latent_editor.load_editable_window_specs(single_path)
            self.assertEqual(loaded_single, single_spec)

            # Legacy checkpoint with no window_specs falls back to single full span
            legacy_path = root / "legacy.h3cont.safetensors"
            _make_dummy_checkpoint(legacy_path, frames=73, seed=77, window_specs=None, is_full=False)
            _s3, loaded_legacy = latent_editor.load_editable_window_specs(legacy_path)
            self.assertEqual(len(loaded_legacy), 1)
            self.assertEqual(loaded_legacy[0]["start_lat"], 0)
            self.assertEqual(loaded_legacy[0]["end_lat"], extend.latent_frames(73))
            self.assertEqual(loaded_legacy[0]["prompt"], "")
            self.assertEqual(loaded_legacy[0]["seed"], 77)

            # Invalid stored window_specs falls back cleanly instead of crashing
            bad_path = root / "bad.h3full.safetensors"
            bad_specs = [
                extend.window_spec_entry(0, 10, overlap_frames=0, prompt="bad phase", seed=1),
                extend.window_spec_entry(10, 22, overlap_frames=0, prompt="gap", seed=2),
            ]
            _make_dummy_checkpoint(bad_path, frames=73, seed=55, window_specs=bad_specs)
            _s4, loaded_bad = latent_editor.load_editable_window_specs(bad_path)
            self.assertEqual(len(loaded_bad), 1)
            self.assertEqual(loaded_bad[0]["end_lat"], 22)
            self.assertEqual(loaded_bad[0]["seed"], 55)

    def test_window_frame_bounds_and_validation_errors(self):
        # 0..17 latents => 0..56f; 10..37 latents => 34..124f (22f overlap = 7 latents)
        w1 = extend.window_spec_entry(0, 17, overlap_frames=0, prompt="a", seed=1)
        w2 = extend.window_spec_entry(10, 37, overlap_frames=22, prompt="b", seed=2)
        self.assertEqual(latent_editor.window_frame_bounds(w1), (0, 56))
        self.assertEqual(latent_editor.window_frame_bounds(w2), (34, 124))
        self.assertEqual(latent_editor.validate_window_specs([w1, w2], 37), [w1, w2])

        # Non-5k+2 total
        with self.assertRaises(H3Error):
            latent_editor.validate_window_specs([w1], 18)
        # Empty list
        with self.assertRaises(H3Error):
            latent_editor.validate_window_specs([], 17)
        # Doesn't start at 0
        with self.assertRaises(H3Error):
            latent_editor.validate_window_specs([w2], 37)
        # Doesn't end at total
        with self.assertRaises(H3Error):
            latent_editor.validate_window_specs([w1], 37)
        # Gap (overlap 0)
        gap_w2 = extend.window_spec_entry(20, 37, overlap_frames=0, prompt="b", seed=2)
        with self.assertRaises(H3Error):
            latent_editor.validate_window_specs([w1, gap_w2], 37)
        # Misaligned phase
        bad_phase = extend.window_spec_entry(0, 16, overlap_frames=0, prompt="bad", seed=1)
        with self.assertRaises(H3Error):
            latent_editor.validate_window_specs([bad_phase], 17)
        # Invalid overlap (ov == prev_len == 17)
        bad_ov_w2 = extend.window_spec_entry(0, 37, overlap_frames=56, prompt="b", seed=2)
        with self.assertRaises(H3Error):
            latent_editor.validate_window_specs([w1, bad_ov_w2], 37)
        # Invalid overlap phase (start_lat not multiple of 5)
        bad_ov_phase = extend.window_spec_entry(12, 37, overlap_frames=17, prompt="b", seed=2)
        with self.assertRaises(H3Error):
            latent_editor.validate_window_specs([w1, bad_ov_phase], 37)
        # Invalid seed
        bad_seed_w1 = {**w1, "seed": "not-a-number"}
        with self.assertRaises(H3Error):
            latent_editor.validate_window_specs([bad_seed_w1], 17)

    def test_update_and_apply_prompt_to_all(self):
        specs = [
            extend.window_spec_entry(0, 17, overlap_frames=0, prompt="p1", seed=1),
            extend.window_spec_entry(10, 37, overlap_frames=22, prompt="p2", seed=2),
        ]
        updated = latent_editor.update_window_spec(specs, 1, prompt="edited p2", seed="99")
        self.assertEqual(specs[1]["prompt"], "p2")  # immutable copy
        self.assertEqual(updated[1]["prompt"], "edited p2")
        self.assertEqual(updated[1]["seed"], 99)

        applied = latent_editor.apply_prompt_to_all(updated, "shared prompt")
        self.assertEqual([item["prompt"] for item in applied], ["shared prompt", "shared prompt"])
        self.assertEqual([item["seed"] for item in applied], [1, 99])

        with self.assertRaises(H3Error):
            latent_editor.update_window_spec(specs, 5, prompt="oops")

    def test_split_window_single_and_middle_of_three_passes_hires_planner(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Single 124f (37 latent) clip split at frame 51 (lat 15) with 22f overlap (7 lat)
            single = [extend.window_spec_entry(0, 37, overlap_frames=0, prompt="base", seed=10)]
            cuts = latent_editor.valid_split_frames(single, 0, overlap_frames=22)
            self.assertEqual(cuts, [17, 34, 51, 68, 85])

            split2 = latent_editor.split_window_spec(single, 0, 51, overlap_frames=22)
            self.assertEqual(len(split2), 2)
            self.assertTrue(video_hires_plan._valid_stored_specs(split2, 37))
            split2 = latent_editor.update_window_spec(split2, 0, prompt="shot A", seed=10)
            split2 = latent_editor.update_window_spec(split2, 1, prompt="shot B", seed=20)

            ckpt = root / "split.h3full.safetensors"
            _make_dummy_checkpoint(ckpt, frames=124, width=64, height=64, seed=10, window_specs=split2)
            state = extend.load_checkpoint(ckpt)
            planned = video_hires_plan.plan_latent_upscale_windows(state, 128, 128, token_budget=200000)
            self.assertEqual([w.prompt for w in planned], ["shot A", "shot B"])

            # Now split a 3-window clip in the middle window (175f => 52 latents)
            three = [
                extend.window_spec_entry(0, 17, overlap_frames=0, prompt="w1", seed=1),
                extend.window_spec_entry(10, 42, overlap_frames=22, prompt="w2", seed=2),
                extend.window_spec_entry(35, 52, overlap_frames=22, prompt="w3", seed=3),
            ]
            self.assertTrue(video_hires_plan._valid_stored_specs(three, 52))
            mid_cuts = latent_editor.valid_split_frames(three, 1, overlap_frames=22)
            # prev_end=17, ov_lat=7 -> c > 10 -> min c=15 (51f); next_start=35 -> c < 35 -> max c=30 (102f)
            # and b-ov_lat-5 = 42-7-5 = 30
            self.assertEqual(mid_cuts, [51, 68, 85, 102])
            four = latent_editor.split_window_spec(three, 1, 68, overlap_frames=22)
            self.assertEqual(len(four), 4)
            self.assertTrue(video_hires_plan._valid_stored_specs(four, 52))
            four = latent_editor.update_window_spec(four, 2, prompt="w2b", seed=22)

            ckpt3 = root / "four.h3full.safetensors"
            _make_dummy_checkpoint(ckpt3, frames=175, width=64, height=64, seed=1, window_specs=four)
            planned4 = video_hires_plan.plan_latent_upscale_windows(
                extend.load_checkpoint(ckpt3), 128, 128, token_budget=200000
            )
            self.assertEqual([w.prompt for w in planned4], ["w1", "w2", "w2b", "w3"])

            with self.assertRaises(H3Error):
                latent_editor.split_window_spec(three, 1, 17, overlap_frames=22)

    def test_merge_window_with_next_preserves_neighbors_and_passes_hires_planner(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            four = [
                extend.window_spec_entry(0, 17, overlap_frames=0, prompt="w1", seed=1),
                extend.window_spec_entry(10, 27, overlap_frames=22, prompt="w2a", seed=2),
                extend.window_spec_entry(20, 42, overlap_frames=22, prompt="w2b", seed=22),
                extend.window_spec_entry(35, 52, overlap_frames=22, prompt="w3", seed=3),
            ]
            merged = latent_editor.merge_window_with_next(four, 1)
            self.assertEqual(len(merged), 3)
            self.assertEqual(merged[0], four[0])
            self.assertEqual(merged[1]["start_lat"], 10)
            self.assertEqual(merged[1]["end_lat"], 42)
            self.assertEqual(merged[1]["overlap_frames"], 22)
            self.assertEqual(merged[1]["prompt"], "w2a")
            self.assertEqual(merged[1]["seed"], 2)
            self.assertEqual(merged[2], four[3])
            self.assertTrue(video_hires_plan._valid_stored_specs(merged, 52))

            ckpt = root / "merged.h3full.safetensors"
            _make_dummy_checkpoint(ckpt, frames=175, width=64, height=64, seed=1, window_specs=merged)
            planned = video_hires_plan.plan_latent_upscale_windows(
                extend.load_checkpoint(ckpt), 128, 128, token_budget=200000
            )
            self.assertEqual([w.prompt for w in planned], ["w1", "w2a", "w3"])

            with self.assertRaises(H3Error):
                latent_editor.merge_window_with_next(merged, 2)

    def test_save_in_place_overwrites_atomically_and_preserves_tensors_and_prev_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mp4 = root / "clip.mp4"
            mp4.write_bytes(b"fake-mp4")
            ckpt = root / "clip.h3full.safetensors"
            specs = [
                extend.window_spec_entry(0, 17, overlap_frames=0, prompt="old 1", seed=10),
                extend.window_spec_entry(10, 37, overlap_frames=22, prompt="old 2", seed=20),
            ]
            orig_v, orig_a = _make_dummy_checkpoint(
                ckpt, frames=124, seed=10, window_specs=specs, previous_video="clip.mp4"
            )
            edited = latent_editor.update_window_spec(specs, 0, prompt="new 1", seed=101)
            edited = latent_editor.update_window_spec(edited, 1, prompt="new 2", seed=202)

            saved_path, overwrote = latent_editor.save_edited_checkpoint(
                ckpt, edited, in_place=True, allowed_roots=(root,)
            )
            self.assertTrue(overwrote)
            self.assertEqual(Path(saved_path).resolve(), ckpt.resolve())

            reloaded = extend.load_checkpoint(saved_path)
            self.assertTrue(torch.equal(reloaded.video_latent, orig_v))
            self.assertTrue(torch.equal(reloaded.audio_latent, orig_a))
            self.assertEqual(reloaded.previous_video, "clip.mp4")
            self.assertEqual(reloaded.seed, 101)
            self.assertEqual(list(reloaded.window_specs), edited)

    def test_save_in_place_falls_back_to_copy_for_gradio_temp_or_outside_roots(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            allowed = base / "outputs"
            allowed.mkdir()
            outside = base / "outside"
            outside.mkdir()
            gradio_dir = base / "temp" / "gradio" / "abcdef123456"
            gradio_dir.mkdir(parents=True)

            orig_specs = [extend.window_spec_entry(0, 17, overlap_frames=0, prompt="orig", seed=7)]
            edited_specs = [extend.window_spec_entry(0, 17, overlap_frames=0, prompt="changed", seed=77)]

            for src_dir in (outside, gradio_dir):
                src = src_dir / "source.h3cont.safetensors"
                _make_dummy_checkpoint(src, frames=56, seed=7, window_specs=orig_specs, is_full=False)
                saved_path, overwrote = latent_editor.save_edited_checkpoint(
                    src, edited_specs, in_place=True, allowed_roots=(allowed,)
                )
                self.assertFalse(overwrote)
                saved = Path(saved_path).resolve()
                self.assertNotEqual(saved, src.resolve())
                self.assertTrue(saved.is_relative_to(allowed.resolve()))
                self.assertIn("_edited", saved.name)
                # Source remains untouched; copy has edited prompt
                self.assertEqual(extend.inspect_checkpoint(src).window_specs[0]["prompt"], "orig")
                self.assertEqual(extend.inspect_checkpoint(saved).window_specs[0]["prompt"], "changed")

    def test_save_copy_preserves_portable_previous_video_and_records_recent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mp4 = root / "scene.mp4"
            mp4.write_bytes(b"fake-mp4")
            ckpt = root / "scene.h3full.safetensors"
            specs = [extend.window_spec_entry(0, 17, overlap_frames=0, prompt="orig", seed=3)]
            _make_dummy_checkpoint(ckpt, frames=56, seed=3, window_specs=specs, previous_video="scene.mp4")

            edited = latent_editor.update_window_spec(specs, 0, prompt="copied", seed=33)
            with patch.object(recent_latents, "_RECENT", []):
                saved_path, overwrote = latent_editor.save_edited_checkpoint(
                    ckpt, edited, in_place=False, allowed_roots=(root,), relative_paths=True
                )
                self.assertFalse(overwrote)
                self.assertEqual(recent_latents.latest_saved(prefer_full=True), str(Path(saved_path).resolve()))

            # No duplicate MP4 created
            mp4s = list(root.glob("*.mp4"))
            self.assertEqual(mp4s, [mp4])

            # Portable previous_video still resolves cleanly to the original MP4
            reloaded = extend.load_checkpoint(saved_path)
            self.assertEqual(reloaded.previous_video, "scene.mp4")
            resolved_mp4, note = extend.resolve_previous_video(reloaded, allowed_roots=(root,))
            self.assertEqual(resolved_mp4, mp4.resolve())
            self.assertEqual(note, "")

    def test_formatters_are_privacy_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "secret_dir_check.h3full.safetensors"
            specs = [
                extend.window_spec_entry(0, 17, overlap_frames=0, prompt="hello | world\nline two", seed=5),
                extend.window_spec_entry(10, 37, overlap_frames=22, prompt="", seed=6),
            ]
            _make_dummy_checkpoint(ckpt, frames=124, seed=5, window_specs=specs)
            summary, loaded = latent_editor.load_editable_window_specs(ckpt)

            choices = latent_editor.format_window_choices(loaded, dirty_indices={1})
            self.assertEqual([val for _lbl, val in choices], ["0", "1"])
            self.assertIn("22f ov", choices[1][0])
            self.assertIn("✏️", choices[1][0])
            self.assertIn("(empty)", choices[1][0])

            dirty = latent_editor.dirty_window_indices(
                loaded,
                [loaded[0], {**loaded[1], "prompt": "changed"}],
            )
            self.assertEqual(dirty, {1})
            self.assertEqual(latent_editor.dirty_window_indices(loaded, [loaded[0]]), {0, 1})

            table = latent_editor.format_window_table_md(
                summary, loaded, dirty=True, selected_idx=0, dirty_indices={1}
            )
            self.assertIn("secret_dir_check.h3full.safetensors", table)
            self.assertNotIn(str(root), table)
            self.assertIn("unsaved edits", table)
            self.assertIn("**▶ W1**", table)
            self.assertIn("W2 ✏️", table)
            self.assertIn("\\|", table)


@unittest.skipUnless(importlib.util.find_spec("gradio"), "Gradio is optional for CPU tests")
class LatentEditorGradioTests(unittest.TestCase):
    def test_gradio_panel_wires_latent_editor_and_end_to_end_flow(self):
        import gradio as gr

        from forge_h3 import ui, ui_quick_route

        ui.reset()
        self.addCleanup(ui.reset)
        with gr.Blocks():
            native = [
                gr.Slider(1, 8, value=1, elem_id="txt2img_batch_size"),
                gr.Slider(1, 128, value=1, elem_id="txt2img_batch_count"),
                gr.Dropdown(["Euler"], value="Euler", elem_id="txt2img_sampling"),
                gr.Dropdown(["Simple"], value="Simple", elem_id="txt2img_scheduler"),
                gr.Slider(1, 24, value=1, elem_id="txt2img_cfg_scale"),
            ]
            for component in native:
                ui.capture(component)
            panel = ui.Panel(False)
            ui.capture(gr.Dropdown(["sd"], value="sd", elem_id="forge_ui_preset"))
            ui.capture(gr.Dropdown(["H3"], value="H3", elem_id="setting_sd_model_checkpoint"))
            ui.capture(gr.Dropdown([], multiselect=True, elem_id="setting_sd_modules"))

        self.assertEqual(len(panel.inputs), 68)
        for ctrl in (
            panel.edit_prev_btn,
            panel.edit_window_select,
            panel.edit_next_btn,
            panel.edit_play_window_btn,
            panel.edit_prompt,
            panel.edit_seed,
            panel.edit_apply_all_btn,
            panel.edit_merge_next_btn,
            panel.edit_reset_btn,
            panel.edit_start_frame,
            panel.edit_end_frame,
            panel.edit_video_preview,
            panel.edit_split_overlap,
            panel.edit_split_frame,
            panel.edit_split_btn,
            panel.edit_save_inplace_btn,
            panel.edit_save_copy_btn,
            panel.edit_save_from_latent_btn,
        ):
            self.assertTrue(getattr(ctrl, "do_not_save_to_config", False), ctrl.elem_id)

        handlers = panel._latent_editor_handlers
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "clip.h3full.safetensors"
            specs = [
                extend.window_spec_entry(0, 17, overlap_frames=0, prompt="orig W1", seed=10),
                extend.window_spec_entry(10, 37, overlap_frames=22, prompt="orig W2", seed=20),
            ]
            _make_dummy_checkpoint(ckpt, frames=124, seed=10, window_specs=specs)

            # Verify → Edit quick-route helper routes cleanly to trim_source target
            routed_path, routed_status = ui_quick_route.route_selected(str(ckpt), "edit", [root])
            self.assertEqual(Path(routed_path).resolve(), ckpt.resolve())
            self.assertIn("Window Editor", routed_status["value"])

            with patch.object(
                panel, "_latent_editor_handlers", handlers
            ), patch("forge_h3.video_save.allowed_video_roots", return_value=[root]):
                # Load
                res = handlers["source_change"](str(ckpt), extend.DEFAULT_OVERLAP_LABEL)
                cur_specs, cur_idx = res[0], res[1]
                self.assertEqual(len(cur_specs), 2)
                self.assertEqual(cur_idx, 0)
                self.assertIn("**▶ W1**", res[2])
                self.assertEqual(res[3]["interactive"], False)  # prev disabled on W1
                self.assertEqual(res[5]["interactive"], True)  # next enabled on W1
                self.assertEqual(res[7]["value"], "orig W1")

                # Edit W1 & click Next ▶ to switch to W2 (flushes W1 edit & marks W1 dirty)
                res = handlers["next_window"](
                    str(ckpt), cur_specs, cur_idx, "edited W1", 111, extend.DEFAULT_OVERLAP_LABEL
                )
                cur_specs, cur_idx = res[0], res[1]
                self.assertEqual(cur_idx, 1)
                self.assertEqual(cur_specs[0]["prompt"], "edited W1")
                self.assertEqual(cur_specs[0]["seed"], 111)
                self.assertEqual(res[3]["interactive"], True)  # prev enabled on W2
                self.assertEqual(res[5]["interactive"], False)  # next disabled on W2
                self.assertEqual(res[7]["value"], "orig W2")
                self.assertIn("unsaved edits", res[2])
                self.assertIn("W1 ✏️", res[2])
                self.assertIn("**▶ W2**", res[2])
                self.assertEqual(res[14]["visible"], False)  # stale video preview cleared

                # Prev ◀ returns to W1 preserving W2 edit
                res = handlers["prev_window"](
                    str(ckpt), cur_specs, cur_idx, "edited W2", 222, extend.DEFAULT_OVERLAP_LABEL
                )
                cur_specs, cur_idx = res[0], res[1]
                self.assertEqual(cur_idx, 0)
                self.assertEqual(cur_specs[1]["prompt"], "edited W2")

                # Switch back to W2 via dropdown
                res = handlers["window_change"](
                    str(ckpt), cur_specs, cur_idx, "1", "edited W1", 111, extend.DEFAULT_OVERLAP_LABEL
                )
                cur_specs, cur_idx = res[0], res[1]
                self.assertEqual(cur_idx, 1)

                # Split W2 (10..37 lat => 34..124f; cut at 68f => 20 lat)
                res = handlers["split"](
                    str(ckpt), cur_specs, cur_idx, "edited W2", 222, extend.DEFAULT_OVERLAP_LABEL, "68"
                )
                cur_specs, cur_idx = res[0], res[1]
                self.assertEqual(len(cur_specs), 3)
                self.assertEqual(cur_specs[1]["prompt"], "edited W2")

                # Merge W2a + W2b back together
                res = handlers["merge_next"](
                    str(ckpt), cur_specs, cur_idx, "edited W2 merged", 222, extend.DEFAULT_OVERLAP_LABEL
                )
                cur_specs, cur_idx = res[0], res[1]
                self.assertEqual(len(cur_specs), 2)
                self.assertEqual(cur_specs[1]["prompt"], "edited W2 merged")

                # Play window outputs inline preview update cleanly
                with patch.object(
                    extend, "render_trim_preview_video", return_value=(str(root / "clip.mp4"), "mp4")
                ):
                    vid_upd, play_status = handlers["play_window"](str(ckpt), cur_specs, cur_idx)
                    self.assertTrue(vid_upd["visible"])
                    self.assertIn("Window W2", play_status["value"])

                # Save copy & load into From-latent
                res_save = handlers["save_from_latent"](
                    str(ckpt), cur_specs, cur_idx, "edited W2 merged", 222, extend.DEFAULT_OVERLAP_LABEL
                )
                self.assertNotIn("✏️", res_save[2])
                hires_scale_upd, saved_copy_path = res_save[-2], res_save[-1]
                self.assertEqual(hires_scale_upd["value"], video_hires.SCALE_FROM_LATENT)
                self.assertTrue(Path(saved_copy_path).is_file())
                reloaded = extend.inspect_checkpoint(saved_copy_path)
                self.assertEqual([w["prompt"] for w in reloaded.window_specs], ["edited W1", "edited W2 merged"])
                self.assertEqual([w["seed"] for w in reloaded.window_specs], [111, 222])


if __name__ == "__main__":
    unittest.main()
