"""The panel's unified Start/End stitching bar, finer continuation accordion, and bar wiring mixin."""

import gradio as gr

from . import extend, keyframes
from .contracts import GENERATED_SOUNDTRACK, STILL_VARIANTS, H3Error


class ContinuationFields:
    """Builds and binds the H3 prompt stitching bar and continuation accordion for a Panel with `self.tab`."""

    def continuation_prompt_bar(self, is_img2img: bool, start_hidden):
        """Unified H3 Start / End stitching bar (relocated directly below the main prompt by h3_window_bar.js)."""
        with gr.Column(visible=False, elem_id=f"{self.tab}_h3_prompt_bar",
                       elem_classes=["h3-prompt-bar"]) as self.prompt_bar:
            start_hidden(self.prompt_bar)
            with gr.Row(elem_id=f"{self.tab}_h3_bar_top", elem_classes=["h3-bar-row"]):
                self.start_mode = gr.Radio(
                    list(extend.ANCHOR_CHOICES),
                    value=extend.ANCHOR_FRAME if is_img2img else extend.ANCHOR_NONE,
                    label="Start anchor",
                    elem_id=f"{self.tab}_h3_start_mode",
                    elem_classes=["h3-seg"],
                )
                self.end_mode = gr.Radio(
                    list(extend.ANCHOR_CHOICES),
                    value=extend.ANCHOR_NONE,
                    label="End anchor",
                    elem_id=f"{self.tab}_h3_end_mode",
                    elem_classes=["h3-seg"],
                )
                self.cont_save = gr.Checkbox(
                    value=True,
                    label="Save continuation latent",
                    elem_id=f"{self.tab}_h3_cont_save",
                    elem_classes=["h3-bar-check"],
                )
                # Prevent Forge's ui-config.json from restoring the old False default across restarts.
                self.cont_save.do_not_save_to_config = True
                self.cont_stitch = gr.Checkbox(
                    value=True,
                    label="Stitch with previous MP4",
                    visible=False,
                    elem_id=f"{self.tab}_h3_cont_stitch",
                    elem_classes=["h3-bar-check"],
                )
                start_hidden(self.cont_stitch)
            self.accel_prompt_bar_row(start_hidden)
            with gr.Row(visible=False, elem_id=f"{self.tab}_h3_bar_slots",
                        elem_classes=["h3-slots-row"]) as self.bar_slots:
                start_hidden(self.bar_slots)
                with gr.Column(visible=False, scale=1, min_width=180, elem_id=f"{self.tab}_h3_start_slot",
                               elem_classes=["h3-slot"]) as self.start_slot:
                    start_hidden(self.start_slot)
                    self.start_frame = gr.Image(
                        type="pil", sources=["upload", "clipboard"], label="Start frame", height=130,
                        visible=False, elem_id=f"{self.tab}_h3_start_frame",
                    )
                    start_hidden(self.start_frame)
                    self.start_frame_scale = gr.Radio(
                        list(keyframes.FRAME_SCALE_CHOICES),
                        value=keyframes.FRAME_SCALE_CROP,
                        label="Start frame scale",
                        visible=False,
                        elem_id=f"{self.tab}_h3_start_frame_scale",
                        elem_classes=["h3-seg"],
                    )
                    start_hidden(self.start_frame_scale)
                    self.start_img2img_note = gr.Markdown(
                        "Uses the **img2img input image** & **Resize mode** above as Start frame.",
                        visible=False, elem_id=f"{self.tab}_h3_start_i2i_note",
                    )
                    start_hidden(self.start_img2img_note)
                    self.cont_from = gr.File(
                        file_types=[".safetensors"],
                        label="Start latent (.h3cont / .h3full.safetensors)",
                        visible=False, elem_id=f"{self.tab}_h3_cont_from",
                    )
                    start_hidden(self.cont_from)
                    self.start_latent_preview = gr.Image(
                        type="pil",
                        interactive=False,
                        label="Start latent — last frame",
                        height=130,
                        visible=False,
                        elem_id=f"{self.tab}_h3_start_latent_preview",
                    )
                    start_hidden(self.start_latent_preview)
                with gr.Column(visible=False, scale=1, min_width=180, elem_id=f"{self.tab}_h3_end_slot",
                               elem_classes=["h3-slot"]) as self.end_slot:
                    start_hidden(self.end_slot)
                    self.last_frame = gr.Image(
                        type="pil", sources=["upload", "clipboard"], label="Last frame", height=130,
                        visible=False, elem_id=f"{self.tab}_h3_last_frame",
                    )
                    start_hidden(self.last_frame)
                    self.end_frame_scale = gr.Radio(
                        list(keyframes.FRAME_SCALE_CHOICES),
                        value=keyframes.FRAME_SCALE_CROP,
                        label="End frame scale",
                        visible=False,
                        elem_id=f"{self.tab}_h3_end_frame_scale",
                        elem_classes=["h3-seg"],
                    )
                    start_hidden(self.end_frame_scale)
                    self.cont_to = gr.File(
                        file_types=[".safetensors"],
                        label="End latent (.h3cont / .h3full.safetensors)",
                        visible=False, elem_id=f"{self.tab}_h3_cont_to",
                    )
                    start_hidden(self.cont_to)
                    self.end_latent_preview = gr.Image(
                        type="pil",
                        interactive=False,
                        label="End latent — first frame",
                        height=130,
                        visible=False,
                        elem_id=f"{self.tab}_h3_end_latent_preview",
                    )
                    start_hidden(self.end_latent_preview)
            self.cont_status = gr.Markdown(
                "", visible=False, elem_id=f"{self.tab}_h3_cont_status", elem_classes=["h3-bar-status"]
            )
            start_hidden(self.cont_status)

    def continuation_accordion_fields(self, start_hidden):
        """Finer continuation controls (Start/End anchors, Save latent, and Stitch live in prompt_bar above)."""
        with gr.Accordion("Continuation — finer options", open=False, visible=False,
                          elem_id=f"{self.tab}_h3_continuation") as self.continuation_accordion:
            start_hidden(self.continuation_accordion)
            gr.Markdown("Start/End frames or latents, **Save continuation latent**, and **Stitch with previous MP4** "
                        "live in the H3 bar under the prompt. Tune multi-window chaining and seam blending below.")
            self.cont_save_full = gr.Checkbox(
                value=True,
                label="Save full stitched latent (.h3full.safetensors)",
                info="For multi-window or stitched continuations, also saves the entire combined clip latent "
                     "(with per-window prompts) so you can upscale + refine the full clip in a separate step.",
                elem_id=f"{self.tab}_h3_cont_save_full",
            )
            with gr.Row():
                self.cont_windows = gr.Slider(minimum=1, maximum=extend.MAX_WINDOWS, step=1, value=1,
                                              label="Windows", elem_id=f"{self.tab}_h3_cont_windows")
                self.cont_overlap = gr.Dropdown(choices=list(extend.OVERLAP_LABELS),
                                                value=extend.DEFAULT_OVERLAP_LABEL,
                                                label="Overlap", elem_id=f"{self.tab}_h3_cont_overlap")
                self.cont_crossfade = gr.Slider(minimum=0, maximum=extend.DEFAULT_OVERLAP_FRAMES, step=1,
                                                value=extend.DEFAULT_CROSSFADE_FRAMES,
                                                label="Crossfade", elem_id=f"{self.tab}_h3_cont_crossfade")
            self.cont_plan = gr.Markdown("", elem_id=f"{self.tab}_h3_cont_plan")
            self.cont_prompts = gr.Textbox(
                lines=3,
                visible=False,
                label="Next window prompts (optional)",
                placeholder="Optional — you can also put --- lines directly in the main prompt above.\n"
                            "Window 1 uses the main prompt; separate windows 2, 3, ... with a line containing ---",
                elem_id=f"{self.tab}_h3_cont_prompts",
            )
            start_hidden(self.cont_prompts)
            with gr.Accordion("Trim / Salvage latent (keep first half)", open=False,
                              elem_id=f"{self.tab}_h3_trim_acc"):
                gr.Markdown(
                    "Slice off a bad back half of a `.h3cont` or `.h3full` latent on H3's causal `17k + 5` frame grid. "
                    "Companion MP4 is trimmed to match when present so stitching stays aligned."
                )
                self.trim_source = gr.File(
                    file_types=[".safetensors"],
                    label="Latent to trim (.h3cont / .h3full.safetensors)",
                    elem_id=f"{self.tab}_h3_trim_source",
                )
                self.trim_frames = gr.Slider(
                    minimum=extend.MIN_TRIM_FRAMES,
                    maximum=124,
                    step=17,
                    value=56,
                    label="Keep first N frames (H3 17k+5 grid)",
                    interactive=False,
                    elem_id=f"{self.tab}_h3_trim_frames",
                )
                # Prevent Forge's ui-config.json from caching a stale slider range/value across sessions.
                self.trim_frames.do_not_save_to_config = True
                self.trim_preview = gr.Image(
                    type="pil",
                    interactive=False,
                    label="Cutoff frame (last kept frame)",
                    height=180,
                    visible=False,
                    elem_id=f"{self.tab}_h3_trim_preview",
                )
                start_hidden(self.trim_preview)
                with gr.Row():
                    self.trim_save_btn = gr.Button(
                        "Trim & Save", variant="secondary", elem_id=f"{self.tab}_h3_trim_save"
                    )
                    self.trim_load_btn = gr.Button(
                        "Trim & Load as Start anchor", variant="primary", elem_id=f"{self.tab}_h3_trim_load"
                    )
                self.trim_status = gr.Markdown("", visible=False, elem_id=f"{self.tab}_h3_trim_status")
                start_hidden(self.trim_status)

    @property
    def continuation_inputs(self):
        """Continuation (PANEL_CONTINUATION) and Start/End anchor (PANEL_ANCHORS) script inputs in exact slice order."""
        return [
            self.cont_save, self.cont_from, self.cont_windows, self.cont_overlap, self.cont_crossfade,
            self.cont_stitch, self.cont_prompts, self.cont_direction, self.cont_to,
            self.start_mode, self.start_frame, self.end_mode,
            self.start_frame_scale, self.end_frame_scale,
        ]

    def bind_continuation(self, native_frames, components, preset_allows_fn):
        """Create and bind callbacks for the H3 prompt bar and continuation controls."""
        width_comp = components.get(f"{self.tab}_width")
        height_comp = components.get(f"{self.tab}_height")

        def update_preset_bar(preset_value, saved, output):
            saved = saved or {}
            active = bool(saved.get("active"))
            still_only = saved.get("variant") in STILL_VARIANTS
            video_active = active and output == "Video" and not still_only
            return gr.update(visible=video_active and preset_allows_fn(preset_value))

        def update_cont_overlap(overlap, crossfade):
            try:
                max_fade = extend.parse_overlap_frames(overlap)
            except H3Error:
                return gr.update()
            try:
                cur = extend.DEFAULT_CROSSFADE_FRAMES if crossfade in (None, "") else int(crossfade)
            except (TypeError, ValueError):
                cur = extend.DEFAULT_CROSSFADE_FRAMES
            return gr.update(maximum=max_fade, value=min(max(0, cur), max_fade))

        def update_cont_prompts_visibility(windows):
            try:
                show = int(windows or 1) > 1
            except (TypeError, ValueError):
                show = False
            return gr.update(visible=show)

        def update_bar_state(saved, start_mode, end_mode, start_frame_present, end_frame_present,
                             start_obj, end_obj, save_latent, stitch_previous, windows, overlap, crossfade,
                             frames, include_audio, guide_video, guide_audio, soundtrack, width, height):
            saved = saved or {}
            mode = saved.get("mode", "fl2va")
            try:
                s_mode = extend.parse_anchor_mode(start_mode)
            except H3Error:
                s_mode = extend.ANCHOR_NONE
            try:
                e_mode = extend.parse_anchor_mode(end_mode)
            except H3Error:
                e_mode = extend.ANCHOR_NONE
            show_start_frame = (not self.is_img2img) and s_mode == extend.ANCHOR_FRAME
            show_start_i2i_note = self.is_img2img and s_mode == extend.ANCHOR_FRAME and mode == "fl2va"
            show_start_latent = s_mode == extend.ANCHOR_LATENT
            show_end_frame = e_mode == extend.ANCHOR_FRAME
            show_end_latent = e_mode == extend.ANCHOR_LATENT
            show_start_slot = show_start_frame or show_start_i2i_note or show_start_latent
            show_end_slot = show_end_frame or show_end_latent
            show_slots = show_start_slot or show_end_slot
            has_latent = show_start_latent or show_end_latent
            has_soundtrack = bool(include_audio and soundtrack not in (None, "", GENERATED_SOUNDTRACK))
            direction, status_md, plan_md = extend.evaluate_anchors(
                start_mode=s_mode,
                end_mode=e_mode,
                start_frame_present=bool(start_frame_present),
                end_frame_present=bool(end_frame_present),
                start_latent_path=start_obj,
                end_latent_path=end_obj,
                frames=frames,
                width=width,
                height=height,
                include_audio=bool(include_audio),
                save_latent=bool(save_latent),
                stitch_previous=stitch_previous is not False,
                windows=windows,
                overlap=overlap,
                crossfade=crossfade,
                mode=mode,
                is_img2img=self.is_img2img,
                has_guide=bool(guide_video or guide_audio),
                has_soundtrack=has_soundtrack,
            )
            return [
                gr.update(visible=show_slots),
                gr.update(visible=show_start_slot),
                gr.update(visible=show_start_frame),
                gr.update(visible=show_start_i2i_note),
                gr.update(visible=show_start_latent),
                gr.update(visible=show_end_slot),
                gr.update(visible=show_end_frame),
                gr.update(visible=show_end_latent),
                gr.update(visible=has_latent),
                direction,
                gr.update(value=status_md, visible=bool(status_md)),
                plan_md,
                gr.update(visible=show_start_frame),
                gr.update(visible=show_end_frame),
            ]

        bar_inputs = [
            self.saved, self.start_mode, self.end_mode, self.start_frame_meta, self.end_frame_meta,
            self.cont_from, self.cont_to, self.cont_save, self.cont_stitch, self.cont_windows,
            self.cont_overlap, self.cont_crossfade, native_frames, self.audio, self.guide_video, self.guide_audio,
            self.soundtrack,
            width_comp if width_comp is not None else gr.State(0),
            height_comp if height_comp is not None else gr.State(0),
        ]
        bar_outputs = [
            self.bar_slots, self.start_slot, self.start_frame, self.start_img2img_note, self.cont_from,
            self.end_slot, self.last_frame, self.cont_to, self.cont_stitch, self.cont_direction,
            self.cont_status, self.cont_plan, self.start_frame_scale, self.end_frame_scale,
        ]
        bar_kw = dict(fn=update_bar_state, inputs=bar_inputs, outputs=bar_outputs, queue=False, show_progress=False)

        self.start_frame.change(
            lambda flag, _img: bool(flag), inputs=[self.start_frame_meta, self.start_frame],
            outputs=[self.start_frame_meta], js="(meta, img) => [img != null, null]",
            queue=False, show_progress=False,
        ).then(**bar_kw)
        self.last_frame.change(
            lambda flag, _img: bool(flag), inputs=[self.end_frame_meta, self.last_frame],
            outputs=[self.end_frame_meta], js="(meta, img) => [img != null, null]",
            queue=False, show_progress=False,
        ).then(**bar_kw)
        self.cont_overlap.change(
            update_cont_overlap, inputs=[self.cont_overlap, self.cont_crossfade],
            outputs=[self.cont_crossfade], queue=False, show_progress=False,
        )
        self.cont_windows.change(
            update_cont_prompts_visibility, inputs=[self.cont_windows],
            outputs=[self.cont_prompts], queue=False, show_progress=False,
        )
        def _latent_preview_env():
            roots = ()
            ffmpeg = ""
            taesd_folder = ""
            try:
                from pathlib import Path

                from modules import paths_internal, shared

                from . import video_save

                opts = getattr(shared, "opts", None)
                roots = tuple(video_save.allowed_video_roots(opts))
                ffmpeg = str(getattr(opts, "h3_ffmpeg_path", "") or "")
                models_path = getattr(paths_internal, "models_path", "")
                if models_path:
                    taesd_folder = str(Path(models_path) / "VAE-taesd")
            except Exception:
                pass
            return roots, ffmpeg, taesd_folder

        def _preview_for(mode_val, file_obj, which: str):
            try:
                mode = extend.parse_anchor_mode(mode_val)
            except H3Error:
                mode = extend.ANCHOR_NONE
            if mode != extend.ANCHOR_LATENT:
                return gr.update(visible=False)
            if not extend.extract_file_path(file_obj):
                return gr.update(value=None, visible=False)
            roots, ffmpeg, taesd_folder = _latent_preview_env()
            img = extend.extract_latent_preview_frame(
                file_obj,
                which=which,
                allowed_roots=roots,
                ffmpeg=ffmpeg,
                taesd_folder=taesd_folder,
            )
            return gr.update(value=img, visible=img is not None)

        def update_start_latent_preview(mode_val, file_obj):
            return _preview_for(mode_val, file_obj, "last")

        def update_end_latent_preview(mode_val, file_obj):
            return _preview_for(mode_val, file_obj, "first")

        for comp in (self.cont_from, self.start_mode):
            comp.change(
                update_start_latent_preview,
                inputs=[self.start_mode, self.cont_from],
                outputs=[self.start_latent_preview],
                queue=False,
                show_progress=False,
            )
        for comp in (self.cont_to, self.end_mode):
            comp.change(
                update_end_latent_preview,
                inputs=[self.end_mode, self.cont_to],
                outputs=[self.end_latent_preview],
                queue=False,
                show_progress=False,
            )

        def _trim_preview(file_obj, keep_frames: int):
            roots, ffmpeg, taesd_folder = _latent_preview_env()
            return extend.extract_latent_preview_frame(
                file_obj,
                frame_index=max(0, int(keep_frames) - 1),
                allowed_roots=roots,
                ffmpeg=ffmpeg,
                taesd_folder=taesd_folder,
            )

        def on_trim_source_change(file_obj):
            if not extend.extract_file_path(file_obj):
                return (
                    gr.update(interactive=False),
                    gr.update(value=None, visible=False),
                    gr.update(value="", visible=False),
                )
            try:
                summary = extend.inspect_checkpoint(file_obj)
            except H3Error as exc:
                return (
                    gr.update(interactive=False),
                    gr.update(value=None, visible=False),
                    gr.update(value=f"⚠️ {exc}", visible=True),
                )
            valid = extend.valid_trim_frame_counts(summary.frames)
            if not valid:
                return (
                    gr.update(interactive=False),
                    gr.update(value=None, visible=False),
                    gr.update(
                        value=f"Already minimum length ({summary.frames}f) — nothing to trim.",
                        visible=True,
                    ),
                )
            default_keep = valid[len(valid) // 2]
            img = _trim_preview(file_obj, default_keep)
            msg = (
                f"Source: {summary.width}×{summary.height}, {summary.frames}f "
                f"({summary.frames / 24.0:.2f} s) → keeping first **{default_keep}f** "
                f"({default_keep / 24.0:.2f} s)"
            )
            return (
                gr.update(minimum=valid[0], maximum=valid[-1], step=17, value=default_keep, interactive=True),
                gr.update(value=img, visible=img is not None),
                gr.update(value=msg, visible=True),
            )

        def on_trim_frames_change(file_obj, keep_frames):
            if not extend.extract_file_path(file_obj):
                return gr.update(value=None, visible=False), gr.update(value="", visible=False)
            try:
                summary = extend.inspect_checkpoint(file_obj)
                keep = int(keep_frames)
            except (H3Error, TypeError, ValueError):
                return gr.update(), gr.update()
            img = _trim_preview(file_obj, keep)
            msg = (
                f"Source: {summary.width}×{summary.height}, {summary.frames}f "
                f"({summary.frames / 24.0:.2f} s) → keeping first **{keep}f** "
                f"({keep / 24.0:.2f} s)"
            )
            return gr.update(value=img, visible=img is not None), gr.update(value=msg, visible=True)

        def _do_trim(file_obj, keep_frames):
            from pathlib import Path

            roots, ffmpeg, _taesd = _latent_preview_env()
            saved_ckpt, saved_mp4 = extend.trim_checkpoint(
                file_obj, int(keep_frames), allowed_roots=roots, ffmpeg=ffmpeg
            )
            parts = [f"`{Path(saved_ckpt).name}`"]
            if saved_mp4:
                parts.append(f"`{Path(saved_mp4).name}`")
            return saved_ckpt, f"Saved {', '.join(parts)}"

        def on_trim_save(file_obj, keep_frames):
            try:
                _saved_ckpt, msg = _do_trim(file_obj, keep_frames)
                return gr.update(value=f"✅ {msg}", visible=True)
            except (H3Error, TypeError, ValueError) as exc:
                return gr.update(value=f"⚠️ {exc}", visible=True)

        def on_trim_load(file_obj, keep_frames):
            try:
                saved_ckpt, msg = _do_trim(file_obj, keep_frames)
                return (
                    gr.update(value=f"✅ {msg} — loaded into Start anchor.", visible=True),
                    gr.update(value=extend.ANCHOR_LATENT),
                    saved_ckpt,
                )
            except (H3Error, TypeError, ValueError) as exc:
                return (
                    gr.update(value=f"⚠️ {exc}", visible=True),
                    gr.update(),
                    gr.update(),
                )

        self.trim_source.change(
            on_trim_source_change,
            inputs=[self.trim_source],
            outputs=[self.trim_frames, self.trim_preview, self.trim_status],
            queue=False,
            show_progress=False,
        )
        self.trim_frames.change(
            on_trim_frames_change,
            inputs=[self.trim_source, self.trim_frames],
            outputs=[self.trim_preview, self.trim_status],
            queue=False,
            show_progress=False,
        )
        self.trim_save_btn.click(
            on_trim_save,
            inputs=[self.trim_source, self.trim_frames],
            outputs=[self.trim_status],
            queue=False,
        )
        self.trim_load_btn.click(
            on_trim_load,
            inputs=[self.trim_source, self.trim_frames],
            outputs=[self.trim_status, self.start_mode, self.cont_from],
            queue=False,
        )

        watched_bar = [
            self.start_mode, self.end_mode, self.cont_from, self.cont_to, self.cont_save, self.cont_stitch,
            self.cont_windows, self.cont_overlap, self.cont_crossfade, native_frames, self.audio,
            self.guide_video, self.guide_audio, self.soundtrack,
        ]
        for comp in (width_comp, height_comp):
            if comp is not None:
                watched_bar.append(comp)
        for component in watched_bar:
            component.change(**bar_kw)

        return bar_kw, update_preset_bar, update_cont_overlap, update_cont_prompts_visibility
