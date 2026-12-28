"""Gradio UI mixin for editing per-window prompts, seeds, splits, and merges in H3 latent checkpoints."""

from __future__ import annotations

from pathlib import Path

import gradio as gr

from . import clip_naming, extend, latent_editor, video_hires
from .contracts import H3Error

_EMPTY_SUMMARY_MD = "Load a `.h3cont` or `.h3full` latent above (or click **`→ Edit`** in the top bar) to inspect and edit its per-window prompts."


class LatentEditorFields:
    """Builds and binds the collapsible window_specs editor inside the Trim / Salvage / Splice / Edit accordion."""

    def latent_editor_accordion_fields(self, start_hidden):
        """Build the latent window/prompt editor sub-accordion (strictly outside `Panel.inputs`)."""
        with gr.Accordion(
            "Edit window prompts & splits (window_specs)",
            open=False,
            elem_id=f"{self.tab}_h3_latent_editor_acc",
        ) as self.latent_editor_accordion:
            gr.Markdown(
                "Inspect, preview, edit per-window prompts/seeds, or split & merge windows on H3's "
                "`17k + 5` (`5k + 2` latent) grid without touching the video or audio latent tensors."
            )
            self.edit_specs_state = gr.State([])
            self.edit_selected_idx_state = gr.State(0)
            self.edit_summary_md = gr.Markdown(
                _EMPTY_SUMMARY_MD,
                elem_id=f"{self.tab}_h3_edit_summary",
                elem_classes=["h3-ed-summary"],
            )
            with gr.Row(equal_height=False, elem_classes=["h3-ed-nav-row"]):
                self.edit_prev_btn = gr.Button(
                    "◀ Prev",
                    variant="secondary",
                    size="sm",
                    scale=0,
                    min_width=76,
                    interactive=False,
                    elem_id=f"{self.tab}_h3_edit_prev",
                )
                self.edit_window_select = gr.Dropdown(
                    choices=[],
                    value=None,
                    allow_custom_value=False,
                    label="Window to edit",
                    interactive=False,
                    scale=4,
                    elem_id=f"{self.tab}_h3_edit_window_select",
                )
                self.edit_next_btn = gr.Button(
                    "Next ▶",
                    variant="secondary",
                    size="sm",
                    scale=0,
                    min_width=76,
                    interactive=False,
                    elem_id=f"{self.tab}_h3_edit_next",
                )
                self.edit_play_window_btn = gr.Button(
                    "▶ Play window",
                    variant="secondary",
                    size="sm",
                    scale=0,
                    min_width=116,
                    interactive=False,
                    elem_id=f"{self.tab}_h3_edit_play_window",
                )
            with gr.Row(equal_height=False, elem_classes=["h3-ed-workspace"]):
                with gr.Column(scale=3, min_width=320):
                    self.edit_prompt = gr.Textbox(
                        lines=4,
                        label="Window prompt",
                        interactive=False,
                        placeholder="Load a latent above to edit its per-window prompt...",
                        elem_id=f"{self.tab}_h3_edit_prompt",
                    )
                    with gr.Row(equal_height=False, elem_classes=["h3-ed-meta-row"]):
                        self.edit_seed = gr.Number(
                            value=0,
                            precision=0,
                            label="Window seed",
                            interactive=False,
                            scale=1,
                            min_width=110,
                            elem_id=f"{self.tab}_h3_edit_seed",
                        )
                        self.edit_apply_all_btn = gr.Button(
                            "Apply prompt to all",
                            variant="secondary",
                            size="sm",
                            scale=0,
                            min_width=140,
                            interactive=False,
                            elem_id=f"{self.tab}_h3_edit_apply_all",
                        )
                        self.edit_reset_btn = gr.Button(
                            "Reset edits",
                            variant="secondary",
                            size="sm",
                            scale=0,
                            min_width=100,
                            interactive=False,
                            elem_id=f"{self.tab}_h3_edit_reset",
                        )
                with gr.Column(scale=2, min_width=260, elem_classes=["h3-ed-preview-col"]):
                    with gr.Row(equal_height=True, elem_classes=["h3-ed-thumbs"]):
                        self.edit_start_frame = gr.Image(
                            type="pil",
                            interactive=False,
                            show_download_button=False,
                            show_share_button=False,
                            label="Window start frame",
                            height=104,
                            visible=False,
                            elem_id=f"{self.tab}_h3_edit_start_frame",
                        )
                        start_hidden(self.edit_start_frame)
                        self.edit_end_frame = gr.Image(
                            type="pil",
                            interactive=False,
                            show_download_button=False,
                            show_share_button=False,
                            label="Window end frame",
                            height=104,
                            visible=False,
                            elem_id=f"{self.tab}_h3_edit_end_frame",
                        )
                        start_hidden(self.edit_end_frame)
                    self.edit_video_preview = gr.Video(
                        interactive=False,
                        autoplay=True,
                        show_download_button=False,
                        show_share_button=False,
                        label="Window video preview",
                        height=172,
                        visible=False,
                        elem_id=f"{self.tab}_h3_edit_video_preview",
                    )
                    start_hidden(self.edit_video_preview)
            with gr.Accordion(
                "Split / Merge windows (advanced)",
                open=False,
                elem_id=f"{self.tab}_h3_edit_split_acc",
            ):
                with gr.Row(equal_height=False, elem_classes=["h3-ed-split-row"]):
                    self.edit_split_overlap = gr.Dropdown(
                        choices=list(extend.OVERLAP_LABELS),
                        value=extend.DEFAULT_OVERLAP_LABEL,
                        label="Split overlap",
                        interactive=False,
                        scale=2,
                        elem_id=f"{self.tab}_h3_edit_split_overlap",
                    )
                    self.edit_split_frame = gr.Dropdown(
                        choices=[],
                        value=None,
                        allow_custom_value=False,
                        label="Split cut frame",
                        interactive=False,
                        scale=2,
                        elem_id=f"{self.tab}_h3_edit_split_frame",
                    )
                    self.edit_split_btn = gr.Button(
                        "Split window",
                        variant="secondary",
                        size="sm",
                        scale=0,
                        min_width=110,
                        interactive=False,
                        elem_id=f"{self.tab}_h3_edit_split_btn",
                    )
                    self.edit_merge_next_btn = gr.Button(
                        "Merge with next window",
                        variant="secondary",
                        size="sm",
                        scale=0,
                        min_width=160,
                        interactive=False,
                        elem_id=f"{self.tab}_h3_edit_merge_next",
                    )
            with gr.Row(equal_height=False, elem_classes=["h3-ed-save-row"]):
                self.edit_save_inplace_btn = gr.Button(
                    "Save changes (overwrite)",
                    variant="primary",
                    interactive=False,
                    elem_id=f"{self.tab}_h3_edit_save_inplace",
                )
                self.edit_save_copy_btn = gr.Button(
                    "Save as edited copy",
                    variant="secondary",
                    interactive=False,
                    elem_id=f"{self.tab}_h3_edit_save_copy",
                )
                self.edit_save_from_latent_btn = gr.Button(
                    "Save copy & Load into From-latent",
                    variant="secondary",
                    interactive=False,
                    elem_id=f"{self.tab}_h3_edit_save_from_latent",
                )
            self.edit_status = gr.Markdown(
                "",
                visible=False,
                elem_id=f"{self.tab}_h3_edit_status",
            )
            start_hidden(self.edit_status)

            for _ctrl in (
                self.edit_prev_btn,
                self.edit_window_select,
                self.edit_next_btn,
                self.edit_play_window_btn,
                self.edit_prompt,
                self.edit_seed,
                self.edit_apply_all_btn,
                self.edit_merge_next_btn,
                self.edit_reset_btn,
                self.edit_start_frame,
                self.edit_end_frame,
                self.edit_video_preview,
                self.edit_split_overlap,
                self.edit_split_frame,
                self.edit_split_btn,
                self.edit_save_inplace_btn,
                self.edit_save_copy_btn,
                self.edit_save_from_latent_btn,
            ):
                _ctrl.do_not_save_to_config = True

    def bind_latent_editor(self, latent_preview_env_fn):
        """Wire callbacks for inspecting, editing, splitting, merging, and saving checkpoint window_specs."""
        editor_outputs = [
            self.edit_specs_state,
            self.edit_selected_idx_state,
            self.edit_summary_md,
            self.edit_prev_btn,
            self.edit_window_select,
            self.edit_next_btn,
            self.edit_play_window_btn,
            self.edit_prompt,
            self.edit_seed,
            self.edit_apply_all_btn,
            self.edit_merge_next_btn,
            self.edit_reset_btn,
            self.edit_start_frame,
            self.edit_end_frame,
            self.edit_video_preview,
            self.edit_split_overlap,
            self.edit_split_frame,
            self.edit_split_btn,
            self.edit_save_inplace_btn,
            self.edit_save_copy_btn,
            self.edit_save_from_latent_btn,
            self.edit_status,
        ]

        def _parse_int_idx(val, default: int = 0) -> int:
            try:
                return int(val)
            except (TypeError, ValueError):
                return default

        def _parse_overlap(val) -> int:
            try:
                return extend.parse_overlap_frames(val)
            except H3Error:
                return extend.DEFAULT_OVERLAP_FRAMES

        def _flush_current(specs, cur_idx, prompt_val, seed_val) -> list[dict]:
            if not specs:
                return []
            idx = _parse_int_idx(cur_idx, 0)
            if not (0 <= idx < len(specs)):
                return [dict(item) for item in specs]
            return latent_editor.update_window_spec(specs, idx, prompt=str(prompt_val or ""), seed=seed_val)

        def _dirty_indices(file_obj, specs: list[dict]) -> set[int]:
            try:
                _disk_summary, disk_specs = latent_editor.load_editable_window_specs(file_obj)
            except (H3Error, TypeError, ValueError, OSError):
                return set(range(len(specs)))
            return latent_editor.dirty_window_indices(specs, disk_specs)

        def _extract_thumbs(file_obj, sf: int, ef: int):
            try:
                roots, ffmpeg, taesd_folder = latent_preview_env_fn()
                start_img = extend.extract_latent_preview_frame(
                    file_obj,
                    frame_index=max(0, int(sf)),
                    allowed_roots=roots,
                    ffmpeg=ffmpeg,
                    taesd_folder=taesd_folder,
                )
                end_img = extend.extract_latent_preview_frame(
                    file_obj,
                    frame_index=max(0, max(int(sf), int(ef) - 1)),
                    allowed_roots=roots,
                    ffmpeg=ffmpeg,
                    taesd_folder=taesd_folder,
                )
                return start_img, end_img
            except Exception:
                return None, None

        def _empty_state(status_msg: str = ""):
            return (
                [],
                0,
                _EMPTY_SUMMARY_MD,
                gr.update(interactive=False),
                gr.update(choices=[], value=None, interactive=False),
                gr.update(interactive=False),
                gr.update(interactive=False),
                gr.update(value="", interactive=False),
                gr.update(value=0, interactive=False),
                gr.update(interactive=False),
                gr.update(interactive=False),
                gr.update(interactive=False),
                gr.update(value=None, visible=False),
                gr.update(value=None, visible=False),
                gr.update(value=None, visible=False),
                gr.update(interactive=False),
                gr.update(choices=[], value=None, interactive=False),
                gr.update(interactive=False),
                gr.update(interactive=False),
                gr.update(interactive=False),
                gr.update(interactive=False),
                gr.update(value=status_msg, visible=bool(status_msg)),
            )

        def _render_editor_state(
            file_obj,
            specs: list[dict],
            selected_idx: int,
            split_overlap_val,
            *,
            dirty_indices: set[int] | None = None,
            status_msg: str = "",
            summary: extend.CheckpointSummary | None = None,
            reset_video: bool = False,
            refresh_thumbs: bool = True,
        ):
            if not specs or not extend.extract_file_path(file_obj):
                return _empty_state(status_msg)
            if summary is None:
                summary = extend.inspect_checkpoint(file_obj)
            idx = max(0, min(int(selected_idx), len(specs) - 1))
            cur = specs[idx]
            sf, ef = latent_editor.window_frame_bounds(cur)
            dirty_set = dirty_indices if dirty_indices is not None else set()
            is_dirty = bool(dirty_set)
            choices = latent_editor.format_window_choices(specs, dirty_indices=dirty_set)
            ov_frames = _parse_overlap(split_overlap_val)
            cut_frames = latent_editor.valid_split_frames(specs, idx, ov_frames)
            cut_choices = latent_editor.format_split_frame_choices(cut_frames)
            cut_value = cut_choices[len(cut_choices) // 2][1] if cut_choices else None
            can_split = bool(cut_choices)
            can_merge = idx < len(specs) - 1
            can_prev = idx > 0
            can_next = idx < len(specs) - 1
            summary_md = latent_editor.format_window_table_md(
                summary,
                specs,
                dirty=is_dirty,
                selected_idx=idx,
                dirty_indices=dirty_set,
            )
            if refresh_thumbs:
                start_img, end_img = _extract_thumbs(file_obj, sf, ef)
                start_upd = gr.update(
                    value=start_img,
                    visible=start_img is not None,
                    label=f"Window start frame ({sf}f)",
                )
                end_upd = gr.update(
                    value=end_img,
                    visible=end_img is not None,
                    label=f"Window end frame ({max(sf, ef - 1)}f)",
                )
            else:
                start_upd = gr.update()
                end_upd = gr.update()
            video_upd = gr.update(value=None, visible=False) if reset_video else gr.update()
            return (
                specs,
                idx,
                summary_md,
                gr.update(interactive=can_prev),
                gr.update(choices=choices, value=str(idx), interactive=True),
                gr.update(interactive=can_next),
                gr.update(interactive=True),
                gr.update(value=str(cur.get("prompt") or ""), interactive=True),
                gr.update(value=int(cur.get("seed", 0) or 0), interactive=True),
                gr.update(interactive=True),
                gr.update(interactive=can_merge),
                gr.update(interactive=True),
                start_upd,
                end_upd,
                video_upd,
                gr.update(interactive=True),
                gr.update(choices=cut_choices, value=cut_value, interactive=can_split),
                gr.update(interactive=can_split),
                gr.update(interactive=True),
                gr.update(interactive=True),
                gr.update(interactive=True),
                gr.update(value=status_msg, visible=bool(status_msg)),
            )

        def on_edit_source_change(file_obj, split_overlap_val):
            if not extend.extract_file_path(file_obj):
                return _empty_state()
            try:
                summary, specs = latent_editor.load_editable_window_specs(file_obj)
                return _render_editor_state(
                    file_obj,
                    specs,
                    0,
                    split_overlap_val,
                    dirty_indices=set(),
                    summary=summary,
                    reset_video=True,
                )
            except (H3Error, TypeError, ValueError, OSError) as exc:
                return _empty_state(f"⚠️ {exc}")

        def _switch_window(file_obj, specs, prev_idx, new_idx, prompt_val, seed_val, split_overlap_val):
            if not specs or not extend.extract_file_path(file_obj):
                return _empty_state()
            try:
                flushed = _flush_current(specs, prev_idx, prompt_val, seed_val)
                target = max(0, min(int(new_idx), len(flushed) - 1))
                dirty_set = _dirty_indices(file_obj, flushed)
                return _render_editor_state(
                    file_obj,
                    flushed,
                    target,
                    split_overlap_val,
                    dirty_indices=dirty_set,
                    reset_video=True,
                )
            except (H3Error, TypeError, ValueError, OSError) as exc:
                return (*([gr.update()] * (len(editor_outputs) - 1)), gr.update(value=f"⚠️ {exc}", visible=True))

        def on_edit_window_change(file_obj, specs, prev_idx, new_idx_val, prompt_val, seed_val, split_overlap_val):
            return _switch_window(
                file_obj, specs, prev_idx, _parse_int_idx(new_idx_val, 0), prompt_val, seed_val, split_overlap_val
            )

        def on_edit_prev_window(file_obj, specs, cur_idx, prompt_val, seed_val, split_overlap_val):
            idx = _parse_int_idx(cur_idx, 0)
            return _switch_window(file_obj, specs, idx, max(0, idx - 1), prompt_val, seed_val, split_overlap_val)

        def on_edit_next_window(file_obj, specs, cur_idx, prompt_val, seed_val, split_overlap_val):
            idx = _parse_int_idx(cur_idx, 0)
            return _switch_window(file_obj, specs, idx, idx + 1, prompt_val, seed_val, split_overlap_val)

        def on_edit_split_overlap_change(specs, cur_idx, split_overlap_val):
            if not specs:
                return gr.update(choices=[], value=None, interactive=False), gr.update(interactive=False)
            try:
                idx = max(0, min(_parse_int_idx(cur_idx, 0), len(specs) - 1))
                ov_frames = _parse_overlap(split_overlap_val)
                cut_frames = latent_editor.valid_split_frames(specs, idx, ov_frames)
                cut_choices = latent_editor.format_split_frame_choices(cut_frames)
                cut_value = cut_choices[len(cut_choices) // 2][1] if cut_choices else None
                return (
                    gr.update(choices=cut_choices, value=cut_value, interactive=bool(cut_choices)),
                    gr.update(interactive=bool(cut_choices)),
                )
            except (H3Error, TypeError, ValueError):
                return gr.update(choices=[], value=None, interactive=False), gr.update(interactive=False)

        def on_edit_play_window(file_obj, specs, cur_idx):
            if not specs or not extend.extract_file_path(file_obj):
                return (
                    gr.update(value=None, visible=False),
                    gr.update(value="⚠️ Load a `.h3cont` or `.h3full` latent first.", visible=True),
                )
            try:
                idx = max(0, min(_parse_int_idx(cur_idx, 0), len(specs) - 1))
                sf, ef = latent_editor.window_frame_bounds(specs[idx])
                roots, ffmpeg, taesd_folder = latent_preview_env_fn()
                preview_path, source_kind = extend.render_trim_preview_video(
                    file_obj,
                    sf,
                    ef,
                    allowed_roots=roots,
                    ffmpeg=ffmpeg,
                    taesd_folder=taesd_folder,
                )
                label = f"Window W{idx + 1} ({sf}–{ef}f · {sf / extend.FPS:.2f}–{ef / extend.FPS:.2f}s)"
                msg = f"▶ **Window W{idx + 1}**: frames **{sf}–{ef}** ({sf / extend.FPS:.2f}–{ef / extend.FPS:.2f} s)"
                if source_kind == "taeh3":
                    msg += " *(TAEH3 silent preview)*"
                return gr.update(value=preview_path, visible=True, label=label), gr.update(value=msg, visible=True)
            except (H3Error, TypeError, ValueError, OSError) as exc:
                return gr.update(value=None, visible=False), gr.update(value=f"⚠️ {exc}", visible=True)

        def on_edit_apply_all(file_obj, specs, cur_idx, prompt_val, seed_val, split_overlap_val):
            if not specs or not extend.extract_file_path(file_obj):
                return _empty_state("⚠️ Load a `.h3cont` or `.h3full` latent first.")
            try:
                flushed = _flush_current(specs, cur_idx, prompt_val, seed_val)
                updated = latent_editor.apply_prompt_to_all(flushed, str(prompt_val or ""))
                idx = max(0, min(_parse_int_idx(cur_idx, 0), len(updated) - 1))
                msg = f"✅ Applied W{idx + 1}'s prompt to all {len(updated)} window(s) (unsaved)."
                return _render_editor_state(
                    file_obj,
                    updated,
                    idx,
                    split_overlap_val,
                    dirty_indices=_dirty_indices(file_obj, updated),
                    status_msg=msg,
                    refresh_thumbs=False,
                )
            except (H3Error, TypeError, ValueError, OSError) as exc:
                return (*([gr.update()] * (len(editor_outputs) - 1)), gr.update(value=f"⚠️ {exc}", visible=True))

        def on_edit_split(file_obj, specs, cur_idx, prompt_val, seed_val, split_overlap_val, split_frame_val):
            if not specs or not extend.extract_file_path(file_obj):
                return _empty_state("⚠️ Load a `.h3cont` or `.h3full` latent first.")
            try:
                flushed = _flush_current(specs, cur_idx, prompt_val, seed_val)
                idx = max(0, min(_parse_int_idx(cur_idx, 0), len(flushed) - 1))
                if split_frame_val in (None, ""):
                    raise H3Error("Select a valid split cut frame first.")
                ov_frames = _parse_overlap(split_overlap_val)
                cut_frame = int(split_frame_val)
                updated = latent_editor.split_window_spec(flushed, idx, cut_frame, ov_frames)
                msg = (
                    f"✅ Split W{idx + 1} at frame **{cut_frame}** ({ov_frames}f overlap) "
                    f"→ now {len(updated)} windows (unsaved)."
                )
                return _render_editor_state(
                    file_obj,
                    updated,
                    idx,
                    split_overlap_val,
                    dirty_indices=_dirty_indices(file_obj, updated),
                    status_msg=msg,
                    reset_video=True,
                )
            except (H3Error, TypeError, ValueError, OSError) as exc:
                return (*([gr.update()] * (len(editor_outputs) - 1)), gr.update(value=f"⚠️ {exc}", visible=True))

        def on_edit_merge_next(file_obj, specs, cur_idx, prompt_val, seed_val, split_overlap_val):
            if not specs or not extend.extract_file_path(file_obj):
                return _empty_state("⚠️ Load a `.h3cont` or `.h3full` latent first.")
            try:
                flushed = _flush_current(specs, cur_idx, prompt_val, seed_val)
                idx = max(0, min(_parse_int_idx(cur_idx, 0), len(flushed) - 1))
                updated = latent_editor.merge_window_with_next(flushed, idx)
                msg = (
                    f"✅ Merged W{idx + 1} + W{idx + 2} (kept W{idx + 1}'s prompt & seed) "
                    f"→ now {len(updated)} window(s) (unsaved)."
                )
                return _render_editor_state(
                    file_obj,
                    updated,
                    idx,
                    split_overlap_val,
                    dirty_indices=_dirty_indices(file_obj, updated),
                    status_msg=msg,
                    reset_video=True,
                )
            except (H3Error, TypeError, ValueError, OSError) as exc:
                return (*([gr.update()] * (len(editor_outputs) - 1)), gr.update(value=f"⚠️ {exc}", visible=True))

        def on_edit_reset(file_obj, split_overlap_val):
            if not extend.extract_file_path(file_obj):
                return _empty_state()
            try:
                summary, specs = latent_editor.load_editable_window_specs(file_obj)
                return _render_editor_state(
                    file_obj,
                    specs,
                    0,
                    split_overlap_val,
                    dirty_indices=set(),
                    status_msg="ℹ️ Reloaded window prompts from disk.",
                    summary=summary,
                    reset_video=True,
                )
            except (H3Error, TypeError, ValueError, OSError) as exc:
                return _empty_state(f"⚠️ {exc}")

        def _do_save(file_obj, specs, cur_idx, prompt_val, seed_val, *, in_place: bool):
            flushed = _flush_current(specs, cur_idx, prompt_val, seed_val)
            roots, _ffmpeg, _taesd = latent_preview_env_fn()
            active_clip_name = clip_naming.get_clip_name(self.tab) or None
            saved_path, overwrote = latent_editor.save_edited_checkpoint(
                file_obj,
                flushed,
                in_place=in_place,
                allowed_roots=roots,
                clip_name=active_clip_name,
            )
            return flushed, saved_path, overwrote

        def on_edit_save_inplace(file_obj, specs, cur_idx, prompt_val, seed_val, split_overlap_val):
            if not specs or not extend.extract_file_path(file_obj):
                return _empty_state("⚠️ Load a `.h3cont` or `.h3full` latent first.")
            try:
                flushed, saved_path, overwrote = _do_save(
                    file_obj, specs, cur_idx, prompt_val, seed_val, in_place=True
                )
                saved_name = Path(saved_path).name
                idx = max(0, min(_parse_int_idx(cur_idx, 0), len(flushed) - 1))
                if overwrote:
                    msg = f"✅ Saved {len(flushed)} window(s) in-place to `{saved_name}`."
                else:
                    msg = (
                        f"✅ Source is an uploaded temp file or outside output roots — saved edited copy "
                        f"`{saved_name}` instead (original untouched)."
                    )
                return _render_editor_state(
                    file_obj,
                    flushed,
                    idx,
                    split_overlap_val,
                    dirty_indices=set(),
                    status_msg=msg,
                    refresh_thumbs=False,
                )
            except (H3Error, TypeError, ValueError, OSError) as exc:
                return (*([gr.update()] * (len(editor_outputs) - 1)), gr.update(value=f"⚠️ {exc}", visible=True))

        def on_edit_save_copy(file_obj, specs, cur_idx, prompt_val, seed_val, split_overlap_val):
            if not specs or not extend.extract_file_path(file_obj):
                return _empty_state("⚠️ Load a `.h3cont` or `.h3full` latent first.")
            try:
                flushed, saved_path, _overwrote = _do_save(
                    file_obj, specs, cur_idx, prompt_val, seed_val, in_place=False
                )
                saved_name = Path(saved_path).name
                idx = max(0, min(_parse_int_idx(cur_idx, 0), len(flushed) - 1))
                msg = f"✅ Saved edited copy `{saved_name}` ({len(flushed)} window(s))."
                return _render_editor_state(
                    file_obj,
                    flushed,
                    idx,
                    split_overlap_val,
                    dirty_indices=set(),
                    status_msg=msg,
                    refresh_thumbs=False,
                )
            except (H3Error, TypeError, ValueError, OSError) as exc:
                return (*([gr.update()] * (len(editor_outputs) - 1)), gr.update(value=f"⚠️ {exc}", visible=True))

        def on_edit_save_from_latent(file_obj, specs, cur_idx, prompt_val, seed_val, split_overlap_val):
            if not specs or not extend.extract_file_path(file_obj):
                return (
                    *_empty_state("⚠️ Load a `.h3cont` or `.h3full` latent first."),
                    gr.update(),
                    gr.update(),
                )
            try:
                flushed, saved_path, _overwrote = _do_save(
                    file_obj, specs, cur_idx, prompt_val, seed_val, in_place=False
                )
                saved_name = Path(saved_path).name
                idx = max(0, min(_parse_int_idx(cur_idx, 0), len(flushed) - 1))
                msg = f"✅ Saved `{saved_name}` ({len(flushed)} window(s)) — loaded into From-latent."
                return (
                    *_render_editor_state(
                        file_obj,
                        flushed,
                        idx,
                        split_overlap_val,
                        dirty_indices=set(),
                        status_msg=msg,
                        refresh_thumbs=False,
                    ),
                    gr.update(value=video_hires.SCALE_FROM_LATENT),
                    saved_path,
                )
            except (H3Error, TypeError, ValueError, OSError) as exc:
                return (
                    *([gr.update()] * (len(editor_outputs) - 1)),
                    gr.update(value=f"⚠️ {exc}", visible=True),
                    gr.update(),
                    gr.update(),
                )

        edit_action_inputs = [
            self.trim_source,
            self.edit_specs_state,
            self.edit_selected_idx_state,
            self.edit_prompt,
            self.edit_seed,
            self.edit_split_overlap,
        ]

        self.trim_source.change(
            on_edit_source_change,
            inputs=[self.trim_source, self.edit_split_overlap],
            outputs=editor_outputs,
            queue=False,
            show_progress=False,
        )
        self.edit_window_select.change(
            on_edit_window_change,
            inputs=[
                self.trim_source,
                self.edit_specs_state,
                self.edit_selected_idx_state,
                self.edit_window_select,
                self.edit_prompt,
                self.edit_seed,
                self.edit_split_overlap,
            ],
            outputs=editor_outputs,
            queue=False,
            show_progress=False,
        )
        self.edit_prev_btn.click(
            on_edit_prev_window,
            inputs=edit_action_inputs,
            outputs=editor_outputs,
            queue=False,
        )
        self.edit_next_btn.click(
            on_edit_next_window,
            inputs=edit_action_inputs,
            outputs=editor_outputs,
            queue=False,
        )
        self.edit_split_overlap.change(
            on_edit_split_overlap_change,
            inputs=[self.edit_specs_state, self.edit_selected_idx_state, self.edit_split_overlap],
            outputs=[self.edit_split_frame, self.edit_split_btn],
            queue=False,
            show_progress=False,
        )
        self.edit_play_window_btn.click(
            on_edit_play_window,
            inputs=[self.trim_source, self.edit_specs_state, self.edit_selected_idx_state],
            outputs=[self.edit_video_preview, self.edit_status],
            queue=False,
        )
        self.edit_apply_all_btn.click(
            on_edit_apply_all,
            inputs=edit_action_inputs,
            outputs=editor_outputs,
            queue=False,
        )
        self.edit_split_btn.click(
            on_edit_split,
            inputs=[*edit_action_inputs, self.edit_split_frame],
            outputs=editor_outputs,
            queue=False,
        )
        self.edit_merge_next_btn.click(
            on_edit_merge_next,
            inputs=edit_action_inputs,
            outputs=editor_outputs,
            queue=False,
        )
        self.edit_reset_btn.click(
            on_edit_reset,
            inputs=[self.trim_source, self.edit_split_overlap],
            outputs=editor_outputs,
            queue=False,
        )
        self.edit_save_inplace_btn.click(
            on_edit_save_inplace,
            inputs=edit_action_inputs,
            outputs=editor_outputs,
            queue=False,
        )
        self.edit_save_copy_btn.click(
            on_edit_save_copy,
            inputs=edit_action_inputs,
            outputs=editor_outputs,
            queue=False,
        )
        self.edit_save_from_latent_btn.click(
            on_edit_save_from_latent,
            inputs=edit_action_inputs,
            outputs=[*editor_outputs, self.hires_scale, self.hires_source_latent],
            queue=False,
        )

        self._latent_editor_handlers = {
            "source_change": on_edit_source_change,
            "window_change": on_edit_window_change,
            "prev_window": on_edit_prev_window,
            "next_window": on_edit_next_window,
            "split_overlap_change": on_edit_split_overlap_change,
            "play_window": on_edit_play_window,
            "apply_all": on_edit_apply_all,
            "split": on_edit_split,
            "merge_next": on_edit_merge_next,
            "reset": on_edit_reset,
            "save_inplace": on_edit_save_inplace,
            "save_copy": on_edit_save_copy,
            "save_from_latent": on_edit_save_from_latent,
        }
