"""The panel's unified Start/End stitching bar, finer continuation accordion, and bar wiring mixin."""

from pathlib import Path

import gradio as gr

from . import clip_naming, extend, keyframes
from .contracts import GENERATED_SOUNDTRACK, STILL_VARIANTS, H3Error
from .ui_latent_editor import LatentEditorFields

TRIM_MODE_FIRST = "Keep first half"
TRIM_MODE_SECOND = "Keep second half (front-trim)"
TRIM_MODE_EXCISE = "Excise middle (Bridge splice)"
TRIM_MODE_MIDDLE = "Keep middle (extract slice)"
TRIM_MODES = (TRIM_MODE_FIRST, TRIM_MODE_SECOND, TRIM_MODE_EXCISE, TRIM_MODE_MIDDLE)


class ContinuationFields(LatentEditorFields):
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
                    list(extend.END_ANCHOR_CHOICES),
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
            with gr.Row(equal_height=False, elem_id=f"{self.tab}_h3_cont_tuning_row"):
                self.cont_windows = gr.Slider(minimum=1, maximum=extend.MAX_WINDOWS, step=1, value=1,
                                              scale=1, min_width=130,
                                              label="Windows", elem_id=f"{self.tab}_h3_cont_windows")
                self.cont_overlap = gr.Dropdown(choices=list(extend.OVERLAP_LABELS),
                                                value=extend.DEFAULT_OVERLAP_LABEL,
                                                scale=1, min_width=160,
                                                label="Overlap", elem_id=f"{self.tab}_h3_cont_overlap")
                self.cont_crossfade = gr.Slider(minimum=0, maximum=extend.DEFAULT_OVERLAP_FRAMES, step=1,
                                                value=extend.DEFAULT_CROSSFADE_FRAMES,
                                                scale=1, min_width=130,
                                                label="Crossfade", elem_id=f"{self.tab}_h3_cont_crossfade")
            with gr.Row(equal_height=False, elem_id=f"{self.tab}_h3_cont_extras_row"):
                self.cont_auto_trim_frozen = gr.Checkbox(
                    value=False,
                    label="Auto-trim frozen tail",
                    info="Detect and trim stalled/frozen tail frames on the H3 17k+5 grid before slicing the overlap.",
                    elem_id=f"{self.tab}_h3_cont_auto_trim_frozen",
                )
                self.cont_match_luma = gr.Checkbox(
                    value=False,
                    label="Match brightness across seams",
                    info="Progressive YCbCr + 4x4 local flash/color correction decaying over 12 frames across both single-window and multi-window stitched continuation seams.",
                    elem_id=f"{self.tab}_h3_cont_match_luma",
                )
                self.cont_pin_end_overlap = gr.Checkbox(
                    value=False,
                    label="Pin end overlap in-place (Backward / Bridge / Loop)",
                    info="Off by default. Pins the End latent's overlap tokens directly in-place instead of using soft end-cond rows to reduce end-seam snaps. Auto-defers to Spot-Repair Studio's Bridge BG lock.",
                    elem_id=f"{self.tab}_h3_cont_pin_end_overlap",
                )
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
            with gr.Accordion("Trim / Salvage / Splice / Edit latent", open=False,
                              elem_id=f"{self.tab}_h3_trim_acc"):
                gr.Markdown(
                    "Trim or splice a `.h3cont` or `.h3full` latent on H3's causal `17k + 5` frame grid "
                    "(keep first half, front-trim a bad start, excise a bad middle for 1-click Bridge, "
                    "or extract a middle slice for `[Shot X]` bridging / seamless looping). "
                    "Companion MP4s are trimmed to match when present so stitching stays aligned."
                )
                self.trim_source = gr.File(
                    file_types=[".safetensors"],
                    label="Latent to trim (.h3cont / .h3full.safetensors)",
                    elem_id=f"{self.tab}_h3_trim_source",
                )
                self.trim_mode = gr.Radio(
                    list(TRIM_MODES),
                    value=TRIM_MODE_FIRST,
                    label="Trim / splice mode",
                    elem_id=f"{self.tab}_h3_trim_mode",
                )
                self.trim_mode.do_not_save_to_config = True
                self.trim_filmstrip = gr.Image(
                    type="pil",
                    interactive=False,
                    label="Cut-point filmstrip (17k+5 grid)",
                    height=300,
                    visible=False,
                    elem_id=f"{self.tab}_h3_trim_filmstrip",
                )
                self.trim_filmstrip.do_not_save_to_config = True
                start_hidden(self.trim_filmstrip)
                with gr.Row():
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
                    self.trim_end_frame = gr.Slider(
                        minimum=17,
                        maximum=119,
                        step=17,
                        value=34,
                        label="Resume from frame N (front-trim, 17·m)",
                        interactive=False,
                        visible=False,
                        elem_id=f"{self.tab}_h3_trim_end_frame",
                    )
                    self.trim_end_frame.do_not_save_to_config = True
                    start_hidden(self.trim_end_frame)
                with gr.Row():
                    self.trim_preview = gr.Image(
                        type="pil",
                        interactive=False,
                        label="Cutoff frame (last kept frame)",
                        height=180,
                        visible=False,
                        elem_id=f"{self.tab}_h3_trim_preview",
                    )
                    start_hidden(self.trim_preview)
                    self.trim_preview_right = gr.Image(
                        type="pil",
                        interactive=False,
                        label="Resume frame (first kept tail frame)",
                        height=180,
                        visible=False,
                        elem_id=f"{self.tab}_h3_trim_preview_right",
                    )
                    self.trim_preview_right.do_not_save_to_config = True
                    start_hidden(self.trim_preview_right)
                with gr.Row():
                    self.trim_play_prev_btn = gr.Button(
                        "▶ Prev 3s", variant="secondary", size="sm", elem_id=f"{self.tab}_h3_trim_play_prev"
                    )
                    self.trim_play_sel_btn = gr.Button(
                        "▶ Play selection", variant="secondary", size="sm", elem_id=f"{self.tab}_h3_trim_play_sel"
                    )
                    self.trim_play_next_btn = gr.Button(
                        "▶ Next 3s", variant="secondary", size="sm", elem_id=f"{self.tab}_h3_trim_play_next"
                    )
                    self.trim_play_around_btn = gr.Button(
                        "▶ Across cut (±3s)", variant="secondary", size="sm", elem_id=f"{self.tab}_h3_trim_play_around"
                    )
                    for _pb in (
                        self.trim_play_prev_btn,
                        self.trim_play_sel_btn,
                        self.trim_play_next_btn,
                        self.trim_play_around_btn,
                    ):
                        _pb.do_not_save_to_config = True
                self.trim_video_preview = gr.Video(
                    interactive=False,
                    autoplay=True,
                    show_download_button=False,
                    show_share_button=False,
                    label="Selection video preview",
                    height=260,
                    visible=False,
                    elem_id=f"{self.tab}_h3_trim_video_preview",
                )
                self.trim_video_preview.do_not_save_to_config = True
                start_hidden(self.trim_video_preview)
                with gr.Row():
                    self.trim_detect_frozen_btn = gr.Button(
                        "Detect frozen tail", variant="secondary", elem_id=f"{self.tab}_h3_trim_detect_frozen"
                    )
                    self.trim_audio_repair_btn = gr.Button(
                        "Arm audio repair", variant="secondary", elem_id=f"{self.tab}_h3_trim_audio_repair"
                    )
                    self.trim_audio_repair_btn.do_not_save_to_config = True
                    self.trim_clear_repair_btn = gr.Button(
                        "Clear armed repair", variant="secondary", elem_id=f"{self.tab}_h3_trim_clear_repair"
                    )
                    self.trim_clear_repair_btn.do_not_save_to_config = True
                    self.trim_save_btn = gr.Button(
                        "Trim & Save", variant="secondary", elem_id=f"{self.tab}_h3_trim_save"
                    )
                    self.trim_load_btn = gr.Button(
                        "Trim & Load as Start anchor", variant="primary", elem_id=f"{self.tab}_h3_trim_load"
                    )
                    self.trim_load_end_btn = gr.Button(
                        "Trim & Load as End anchor",
                        variant="secondary",
                        visible=False,
                        elem_id=f"{self.tab}_h3_trim_load_end",
                    )
                    self.trim_load_end_btn.do_not_save_to_config = True
                    start_hidden(self.trim_load_end_btn)
                    self.trim_loop_btn = gr.Button(
                        "Trim & Load into Loop",
                        variant="secondary",
                        interactive=False,
                        elem_id=f"{self.tab}_h3_trim_loop",
                    )
                    self.trim_loop_btn.do_not_save_to_config = True
                    self.trim_bridge_btn = gr.Button(
                        "Excise & Load into Bridge",
                        variant="primary",
                        visible=False,
                        elem_id=f"{self.tab}_h3_trim_bridge",
                    )
                    self.trim_bridge_btn.do_not_save_to_config = True
                    start_hidden(self.trim_bridge_btn)
                self.trim_status = gr.Markdown("", visible=False, elem_id=f"{self.tab}_h3_trim_status")
                start_hidden(self.trim_status)
                self.latent_editor_accordion_fields(start_hidden)

    @property
    def continuation_inputs(self):
        """Continuation (PANEL_CONTINUATION) and Start/End anchor (PANEL_ANCHORS) script inputs in exact slice order."""
        return [
            self.cont_save, self.cont_from, self.cont_windows, self.cont_overlap, self.cont_crossfade,
            self.cont_stitch, self.cont_prompts, self.cont_direction, self.cont_to,
            self.start_mode, self.start_frame, self.end_mode,
            self.start_frame_scale, self.end_frame_scale,
        ]

    @property
    def continuation_extra_inputs(self):
        """Exact PANEL_CONT_EXTRAS slice order (indices 64..66, appended at the end of ui.Panel.inputs)."""
        return [self.cont_auto_trim_frozen, self.cont_match_luma, self.cont_pin_end_overlap]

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

        def _norm_trim_mode(mode_val) -> str:
            return mode_val if mode_val in TRIM_MODES else TRIM_MODE_FIRST

        def _trim_preview_at(file_obj, frame_index: int):
            roots, ffmpeg, taesd_folder = _latent_preview_env()
            return extend.extract_latent_preview_frame(
                file_obj,
                frame_index=max(0, int(frame_index)),
                allowed_roots=roots,
                ffmpeg=ffmpeg,
                taesd_folder=taesd_folder,
            )

        def _trim_filmstrip_mode_key(mode: str) -> str:
            if mode == TRIM_MODE_SECOND:
                return extend.FILMSTRIP_MODE_SECOND
            if mode == TRIM_MODE_EXCISE:
                return extend.FILMSTRIP_MODE_EXCISE
            if mode == TRIM_MODE_MIDDLE:
                return extend.FILMSTRIP_MODE_MIDDLE
            return extend.FILMSTRIP_MODE_FIRST

        def _trim_filmstrip_label(mode: str) -> str:
            if mode == TRIM_MODE_SECOND:
                return "Cut-point filmstrip (17·m grid)"
            if mode == TRIM_MODE_EXCISE:
                return "Cut-point filmstrip (17k+5 / 17·m grid)"
            if mode == TRIM_MODE_MIDDLE:
                return "Slice filmstrip (start 17·m, end 17k+5)"
            return "Cut-point filmstrip (17k+5 grid)"

        def _trim_save_label(mode: str) -> str:
            if mode == TRIM_MODE_EXCISE:
                return "Excise & Save (L+R)"
            if mode == TRIM_MODE_MIDDLE:
                return "Extract & Save"
            return "Trim & Save"

        def _trim_selection_valid(total_frames: int, mode: str, keep: int, end_start: int) -> bool:
            valid_left = extend.valid_trim_frame_counts(total_frames)
            valid_right = extend.valid_front_trim_starts(total_frames)
            if mode == TRIM_MODE_FIRST:
                return keep in valid_left
            if mode == TRIM_MODE_SECOND:
                return end_start in valid_right
            if mode == TRIM_MODE_EXCISE:
                return keep in valid_left and end_start in valid_right and end_start > keep
            if mode == TRIM_MODE_MIDDLE:
                valid_starts = extend.valid_middle_slice_starts(total_frames)
                valid_ends = extend.valid_middle_slice_ends(total_frames)
                return (
                    keep in valid_starts
                    and end_start in valid_ends
                    and end_start > keep
                    and (end_start - keep - 5) % 17 == 0
                    and (keep, end_start) != (0, total_frames)
                )
            return False

        def _trim_filmstrip(file_obj, mode: str, keep: int | None = None, end_start: int | None = None):
            roots, ffmpeg, taesd_folder = _latent_preview_env()
            sheet, _indices = extend.extract_trim_filmstrip(
                file_obj,
                allowed_roots=roots,
                ffmpeg=ffmpeg,
                taesd_folder=taesd_folder,
                mode=_trim_filmstrip_mode_key(mode),
                selected_left=keep,
                selected_right=end_start,
            )
            return sheet

        def _trim_filmstrip_cached(file_obj, mode: str, keep: int | None = None, end_start: int | None = None):
            sheet, _indices = extend.recompose_cached_trim_filmstrip(
                file_obj,
                mode=_trim_filmstrip_mode_key(mode),
                selected_left=keep,
                selected_right=end_start,
            )
            return sheet

        def _trim_visibility(mode: str):
            is_first = mode == TRIM_MODE_FIRST
            is_second = mode == TRIM_MODE_SECOND
            is_excise = mode == TRIM_MODE_EXCISE
            is_middle = mode == TRIM_MODE_MIDDLE
            return is_first, is_second, is_excise, is_middle

        def _default_trim_values(valid_left: list[int], valid_right: list[int]) -> tuple[int, int]:
            default_left = valid_left[len(valid_left) // 2] if valid_left else extend.MIN_TRIM_FRAMES
            default_right = valid_right[len(valid_right) // 2] if valid_right else 17
            return default_left, default_right

        def _default_excise_pair(valid_left: list[int], valid_right: list[int]) -> tuple[int, int] | None:
            if not valid_left or not valid_right:
                return None
            pick_left = valid_left[len(valid_left) // 3]
            after = [r for r in valid_right if r > pick_left]
            if after:
                return pick_left, after[len(after) // 2]
            for left_f in valid_left:
                after = [r for r in valid_right if r > left_f]
                if after:
                    return left_f, after[0]
            return None

        def _default_middle_pair(total_frames: int, valid_starts: list[int], valid_ends: list[int]) -> tuple[int, int] | None:
            if not valid_starts or not valid_ends:
                return None
            nonzero_starts = [s for s in valid_starts if s > 0 and s + 22 <= total_frames]
            pick_start = nonzero_starts[len(nonzero_starts) // 3] if nonzero_starts else valid_starts[0]
            if pick_start + 22 in valid_ends and (pick_start, pick_start + 22) != (0, total_frames):
                return pick_start, pick_start + 22
            for s in valid_starts:
                after = [e for e in valid_ends if e > s and (e - s - 5) % 17 == 0 and (s, e) != (0, total_frames)]
                if after:
                    return s, after[0]
            return None

        def _clamp_choice(raw_val, valid: list[int], fallback: int) -> int:
            try:
                candidate = int(raw_val)
            except (TypeError, ValueError):
                return fallback
            return candidate if candidate in valid else fallback

        def _format_saved_basenames(*paths: str) -> str:
            names = [f"`{Path(p).name}`" for p in paths if p]
            return f"Saved {', '.join(names)}" if names else "Saved."

        def _trim_status_msg(summary, mode: str, keep: int, end_start: int) -> str:
            src_info = f"Source: {summary.width}×{summary.height}, {summary.frames}f ({summary.frames / 24.0:.2f} s)"
            if mode == TRIM_MODE_SECOND:
                tail_len = max(0, summary.frames - end_start)
                return (
                    f"{src_info} → drop first **{end_start}f**, keep tail **{tail_len}f** "
                    f"({tail_len / 24.0:.2f} s)"
                )
            if mode == TRIM_MODE_EXCISE:
                if end_start <= keep:
                    return (
                        f"⚠️ {src_info} — Resume frame (**{end_start}f**) must be greater than "
                        f"cut start (**{keep}f**)."
                    )
                right_len = max(0, summary.frames - end_start)
                gap = end_start - keep
                return (
                    f"{src_info} → Left **{keep}f** + Right **{right_len}f** "
                    f"(excise **[{keep}, {end_start})**, {gap}f / {gap / 24.0:.2f} s)"
                )
            if mode == TRIM_MODE_MIDDLE:
                if end_start <= keep:
                    return (
                        f"⚠️ {src_info} — Slice end (**{end_start}f**) must be greater than "
                        f"slice start (**{keep}f**)."
                    )
                if keep == 0 and end_start == summary.frames:
                    return f"⚠️ {src_info} — Slice **[0, {summary.frames})** matches the full latent; choose a narrower range."
                span = end_start - keep
                return f"{src_info} → extract slice **[{keep}, {end_start})** (**{span}f** / {span / 24.0:.2f} s)"
            return f"{src_info} → keeping first **{keep}f** ({keep / 24.0:.2f} s)"

        _FILMSTRIP_MISSING_HINT = "\n\n*Filmstrip preview unavailable (needs companion MP4 + ffmpeg or TAEH3).*"

        def _trim_controls_for(
            file_obj,
            mode_val,
            *,
            keep_val=None,
            end_val=None,
            refresh_filmstrip: bool = False,
        ):
            mode = _norm_trim_mode(mode_val)
            is_first, is_second, is_excise, is_middle = _trim_visibility(mode)
            show_left_ctrl = is_first or is_excise or is_middle
            show_right_ctrl = is_second or is_excise or is_middle
            left_label = (
                "Slice start frame (17·m)"
                if is_middle
                else ("Keep left up to frame N (17k+5)" if is_excise else "Keep first N frames (H3 17k+5 grid)")
            )
            right_label = (
                "Slice end frame (17k+5)"
                if is_middle
                else ("Resume right from frame N (17·m)" if is_excise else "Keep tail starting at frame N (17·m)")
            )
            left_prev_label = (
                "Slice start frame (first kept)"
                if is_middle
                else ("Left cutoff frame (last kept left frame)" if is_excise else "Cutoff frame (last kept frame)")
            )
            right_prev_label = (
                "Slice end frame (last kept)"
                if is_middle
                else ("Resume frame (first kept tail frame)" if is_excise else "First kept tail frame")
            )
            film_label = _trim_filmstrip_label(mode)
            save_label = _trim_save_label(mode)
            film_update = (
                gr.update(value=None, visible=False, label=film_label)
                if refresh_filmstrip
                else gr.update(label=film_label)
            )

            def _empty_or_err(msg: str = "", show_status: bool = False):
                return (
                    gr.update(interactive=False, visible=show_left_ctrl, label=left_label),
                    gr.update(interactive=False, visible=show_right_ctrl, label=right_label),
                    film_update,
                    gr.update(value=None, visible=False, label=left_prev_label),
                    gr.update(value=None, visible=False, label=right_prev_label),
                    gr.update(value=save_label, visible=True, interactive=False),
                    gr.update(visible=is_first or is_second or is_middle, interactive=False),
                    gr.update(visible=is_second or is_middle, interactive=False),
                    gr.update(visible=is_excise, interactive=False),
                    gr.update(value=msg, visible=show_status),
                )

            if not extend.extract_file_path(file_obj):
                return _empty_or_err("", False)
            try:
                summary = extend.inspect_checkpoint(file_obj)
            except H3Error as exc:
                return _empty_or_err(f"⚠️ {exc}", True)

            if is_middle:
                valid_left = extend.valid_middle_slice_starts(summary.frames)
                valid_right = extend.valid_middle_slice_ends(summary.frames)
            else:
                valid_left = extend.valid_trim_frame_counts(summary.frames)
                valid_right = extend.valid_front_trim_starts(summary.frames)
            default_left, default_right = _default_trim_values(valid_left, valid_right)
            excise_short = False
            middle_short = False
            if is_excise:
                pair = _default_excise_pair(valid_left, valid_right)
                if pair is None:
                    excise_short = True
                else:
                    default_left, default_right = pair
            elif is_middle:
                pair = _default_middle_pair(summary.frames, valid_left, valid_right)
                if pair is None:
                    middle_short = True
                else:
                    default_left, default_right = pair

            keep = _clamp_choice(keep_val, valid_left, default_left) if valid_left else default_left
            end_start = _clamp_choice(end_val, valid_right, default_right) if valid_right else default_right
            if is_excise and not excise_short:
                if keep_val is None and end_val is None:
                    keep, end_start = default_left, default_right
                elif end_start <= keep:
                    after = [r for r in valid_right if r > keep]
                    if after:
                        end_start = after[0]
                    else:
                        keep, end_start = default_left, default_right
            elif is_middle and not middle_short:
                if keep_val is None and end_val is None:
                    keep, end_start = default_left, default_right
                elif end_start <= keep or (keep == 0 and end_start == summary.frames):
                    after = [
                        r for r in valid_right
                        if r > keep and (r - keep - 5) % 17 == 0 and (keep, r) != (0, summary.frames)
                    ]
                    if after:
                        end_start = after[0]
                    else:
                        keep, end_start = default_left, default_right

            film_unavailable = False
            if refresh_filmstrip:
                sheet = _trim_filmstrip(
                    file_obj,
                    mode,
                    keep=keep if show_left_ctrl and valid_left and not excise_short and not middle_short else None,
                    end_start=end_start if show_right_ctrl and valid_right and not excise_short and not middle_short else None,
                )
                film_update = gr.update(value=sheet, visible=sheet is not None, label=film_label)
                film_unavailable = sheet is None

            if is_excise and excise_short:
                short_msg = f"Latent is too short ({summary.frames}f) to excise a middle segment (minimum 56f)."
                if film_unavailable:
                    short_msg += _FILMSTRIP_MISSING_HINT
                return (
                    gr.update(interactive=False, visible=True, label=left_label),
                    gr.update(interactive=False, visible=True, label=right_label),
                    film_update,
                    gr.update(value=None, visible=False, label=left_prev_label),
                    gr.update(value=None, visible=False, label=right_prev_label),
                    gr.update(value=save_label, visible=True, interactive=False),
                    gr.update(visible=False, interactive=False),
                    gr.update(visible=False, interactive=False),
                    gr.update(visible=True, interactive=False),
                    gr.update(value=short_msg, visible=True),
                )
            if is_middle and middle_short:
                short_msg = f"Already minimum length ({summary.frames}f) — nothing to extract."
                if film_unavailable:
                    short_msg += _FILMSTRIP_MISSING_HINT
                return _empty_or_err(short_msg, True)

            if is_first and not valid_left:
                short_msg = f"Already minimum length ({summary.frames}f) — nothing to trim."
                if film_unavailable:
                    short_msg += _FILMSTRIP_MISSING_HINT
                return _empty_or_err(short_msg, True)
            if is_second and not valid_right:
                short_msg = f"Already minimum length ({summary.frames}f) — nothing to front-trim."
                if film_unavailable:
                    short_msg += _FILMSTRIP_MISSING_HINT
                return _empty_or_err(short_msg, True)

            left_slider = (
                gr.update(
                    minimum=valid_left[0],
                    maximum=valid_left[-1],
                    step=17,
                    value=keep,
                    interactive=True,
                    visible=show_left_ctrl,
                    label=left_label,
                )
                if valid_left
                else gr.update(interactive=False, visible=show_left_ctrl, label=left_label)
            )
            right_slider = (
                gr.update(
                    minimum=valid_right[0],
                    maximum=valid_right[-1],
                    step=17,
                    value=end_start,
                    interactive=True,
                    visible=show_right_ctrl,
                    label=right_label,
                )
                if valid_right
                else gr.update(interactive=False, visible=show_right_ctrl, label=right_label)
            )

            left_preview_idx = max(0, keep) if is_middle else max(0, keep - 1)
            right_preview_idx = max(0, end_start - 1) if is_middle else max(0, end_start)
            left_img = _trim_preview_at(file_obj, left_preview_idx) if show_left_ctrl else None
            right_img = _trim_preview_at(file_obj, right_preview_idx) if show_right_ctrl else None
            can_act = _trim_selection_valid(summary.frames, mode, keep, end_start)
            msg = _trim_status_msg(summary, mode, keep, end_start)
            if film_unavailable:
                msg += _FILMSTRIP_MISSING_HINT
            return (
                left_slider,
                right_slider,
                film_update,
                gr.update(value=left_img, visible=left_img is not None, label=left_prev_label),
                gr.update(value=right_img, visible=right_img is not None, label=right_prev_label),
                gr.update(value=save_label, visible=True, interactive=can_act),
                gr.update(visible=is_first or is_second or is_middle, interactive=can_act),
                gr.update(visible=is_second or is_middle, interactive=can_act),
                gr.update(visible=is_excise, interactive=can_act),
                gr.update(value=msg, visible=True),
            )

        def on_trim_source_change(file_obj, mode_val):
            return _trim_controls_for(file_obj, mode_val, refresh_filmstrip=True)

        def on_trim_mode_change(file_obj, mode_val, keep_frames, end_frame):
            return _trim_controls_for(
                file_obj,
                mode_val,
                keep_val=keep_frames,
                end_val=end_frame,
                refresh_filmstrip=True,
            )

        def on_trim_sliders_change(file_obj, mode_val, keep_frames, end_frame):
            mode = _norm_trim_mode(mode_val)
            save_label = _trim_save_label(mode)
            if not extend.extract_file_path(file_obj):
                return (
                    gr.update(value=None, visible=False, label=_trim_filmstrip_label(mode)),
                    gr.update(value=None, visible=False),
                    gr.update(value=None, visible=False),
                    gr.update(value=save_label, interactive=False),
                    gr.update(interactive=False),
                    gr.update(interactive=False),
                    gr.update(interactive=False),
                    gr.update(value="", visible=False),
                )
            try:
                summary = extend.inspect_checkpoint(file_obj)
                keep = int(keep_frames)
                end_start = int(end_frame)
            except (H3Error, TypeError, ValueError):
                return (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(value=save_label, interactive=False),
                    gr.update(interactive=False),
                    gr.update(interactive=False),
                    gr.update(interactive=False),
                    gr.update(),
                )
            is_first, is_second, is_excise, is_middle = _trim_visibility(mode)
            can_act = _trim_selection_valid(summary.frames, mode, keep, end_start)
            cached_sheet = _trim_filmstrip_cached(
                file_obj,
                mode,
                keep=keep if (is_first or is_excise or is_middle) else None,
                end_start=end_start if (is_second or is_excise or is_middle) else None,
            )
            film_update = (
                gr.update(value=cached_sheet, visible=True, label=_trim_filmstrip_label(mode))
                if cached_sheet is not None
                else gr.update()
            )
            left_preview_idx = max(0, keep) if is_middle else max(0, keep - 1)
            right_preview_idx = max(0, end_start - 1) if is_middle else max(0, end_start)
            left_img = _trim_preview_at(file_obj, left_preview_idx) if (is_first or is_excise or is_middle) else None
            right_img = _trim_preview_at(file_obj, right_preview_idx) if (is_second or is_excise or is_middle) else None
            msg = _trim_status_msg(summary, mode, keep, end_start)
            return (
                film_update,
                gr.update(value=left_img, visible=left_img is not None),
                gr.update(value=right_img, visible=right_img is not None),
                gr.update(value=save_label, interactive=can_act),
                gr.update(interactive=can_act),
                gr.update(interactive=can_act),
                gr.update(interactive=can_act),
                gr.update(value=msg, visible=True),
            )

        def _do_trim_single(file_obj, mode_val, keep_frames, end_frame):
            roots, ffmpeg, _taesd = _latent_preview_env()
            mode = _norm_trim_mode(mode_val)
            active_clip_name = clip_naming.get_clip_name(self.tab) or None
            if mode == TRIM_MODE_SECOND:
                saved_ckpt, saved_mp4 = extend.trim_checkpoint_tail(
                    file_obj, int(end_frame), allowed_roots=roots, ffmpeg=ffmpeg, clip_name=active_clip_name
                )
            elif mode == TRIM_MODE_MIDDLE:
                saved_ckpt, saved_mp4 = extend.extract_checkpoint_middle(
                    file_obj, int(keep_frames), int(end_frame),
                    allowed_roots=roots, ffmpeg=ffmpeg, clip_name=active_clip_name,
                )
            else:
                saved_ckpt, saved_mp4 = extend.trim_checkpoint(
                    file_obj, int(keep_frames), allowed_roots=roots, ffmpeg=ffmpeg, clip_name=active_clip_name
                )
            return saved_ckpt, _format_saved_basenames(saved_ckpt, saved_mp4)

        def _do_excise(file_obj, keep_frames, end_frame):
            roots, ffmpeg, _taesd = _latent_preview_env()
            active_clip_name = clip_naming.get_clip_name(self.tab) or None
            (left_ckpt, left_mp4), (right_ckpt, right_mp4) = extend.excise_checkpoint_middle(
                file_obj, int(keep_frames), int(end_frame), allowed_roots=roots, ffmpeg=ffmpeg, clip_name=active_clip_name
            )
            msg = _format_saved_basenames(left_ckpt, left_mp4, right_ckpt, right_mp4)
            return left_ckpt, right_ckpt, msg

        def on_trim_save(file_obj, mode_val, keep_frames, end_frame):
            try:
                mode = _norm_trim_mode(mode_val)
                if mode == TRIM_MODE_EXCISE:
                    _left, _right, msg = _do_excise(file_obj, keep_frames, end_frame)
                else:
                    _saved_ckpt, msg = _do_trim_single(file_obj, mode, keep_frames, end_frame)
                return gr.update(value=f"✅ {msg}", visible=True)
            except (H3Error, TypeError, ValueError) as exc:
                return gr.update(value=f"⚠️ {exc}", visible=True)

        def on_trim_load(file_obj, mode_val, keep_frames, end_frame):
            try:
                saved_ckpt, msg = _do_trim_single(file_obj, mode_val, keep_frames, end_frame)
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

        def on_trim_load_end(file_obj, mode_val, keep_frames, end_frame):
            try:
                saved_ckpt, msg = _do_trim_single(file_obj, mode_val, keep_frames, end_frame)
                return (
                    gr.update(value=f"✅ {msg} — loaded into End anchor.", visible=True),
                    gr.update(value=extend.ANCHOR_LATENT),
                    saved_ckpt,
                )
            except (H3Error, TypeError, ValueError) as exc:
                return (
                    gr.update(value=f"⚠️ {exc}", visible=True),
                    gr.update(),
                    gr.update(),
                )

        def on_trim_bridge(file_obj, keep_frames, end_frame):
            try:
                left_ckpt, right_ckpt, msg = _do_excise(file_obj, keep_frames, end_frame)
                return (
                    gr.update(value=f"✅ {msg} — loaded into Bridge (Start + End anchors).", visible=True),
                    gr.update(value=extend.ANCHOR_LATENT),
                    left_ckpt,
                    gr.update(value=extend.ANCHOR_LATENT),
                    right_ckpt,
                )
            except (H3Error, TypeError, ValueError) as exc:
                return (
                    gr.update(value=f"⚠️ {exc}", visible=True),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )

        trim_ctrl_outputs = [
            self.trim_frames,
            self.trim_end_frame,
            self.trim_filmstrip,
            self.trim_preview,
            self.trim_preview_right,
            self.trim_save_btn,
            self.trim_load_btn,
            self.trim_load_end_btn,
            self.trim_bridge_btn,
            self.trim_status,
        ]
        self.trim_source.change(
            on_trim_source_change,
            inputs=[self.trim_source, self.trim_mode],
            outputs=trim_ctrl_outputs,
            queue=False,
            show_progress=False,
        )
        self.trim_mode.change(
            on_trim_mode_change,
            inputs=[self.trim_source, self.trim_mode, self.trim_frames, self.trim_end_frame],
            outputs=trim_ctrl_outputs,
            queue=False,
            show_progress=False,
        )
        for slider in (self.trim_frames, self.trim_end_frame):
            slider.change(
                on_trim_sliders_change,
                inputs=[self.trim_source, self.trim_mode, self.trim_frames, self.trim_end_frame],
                outputs=[
                    self.trim_filmstrip,
                    self.trim_preview,
                    self.trim_preview_right,
                    self.trim_save_btn,
                    self.trim_load_btn,
                    self.trim_load_end_btn,
                    self.trim_bridge_btn,
                    self.trim_status,
                ],
                queue=False,
                show_progress=False,
            )
        def on_detect_frozen_tail(file_obj):
            if not extend.extract_file_path(file_obj):
                return gr.update(), gr.update(value="⚠️ Select a `.h3cont` or `.h3full` latent first.", visible=True)
            try:
                state = extend.load_checkpoint(file_obj)
                suggested = extend.detect_frozen_tail_latent(state.video_latent)
                valid = extend.valid_trim_frame_counts(state.frames)
                if suggested is not None and suggested in valid:
                    return (
                        gr.update(value=suggested),
                        gr.update(
                            value=f"✅ Frozen tail detected — suggested cutoff: {suggested}f (was {state.frames}f).",
                            visible=True,
                        ),
                    )
                return gr.update(), gr.update(value="ℹ️ No frozen tail detected.", visible=True)
            except (H3Error, TypeError, ValueError, OSError) as exc:
                return gr.update(), gr.update(value=f"⚠️ {exc}", visible=True)

        self.trim_detect_frozen_btn.click(
            on_detect_frozen_tail,
            inputs=[self.trim_source],
            outputs=[self.trim_frames, self.trim_status],
            queue=False,
        )
        self.trim_save_btn.click(
            on_trim_save,
            inputs=[self.trim_source, self.trim_mode, self.trim_frames, self.trim_end_frame],
            outputs=[self.trim_status],
            queue=False,
        )
        self.trim_load_btn.click(
            on_trim_load,
            inputs=[self.trim_source, self.trim_mode, self.trim_frames, self.trim_end_frame],
            outputs=[self.trim_status, self.start_mode, self.cont_from],
            queue=False,
        )
        self.trim_load_end_btn.click(
            on_trim_load_end,
            inputs=[self.trim_source, self.trim_mode, self.trim_frames, self.trim_end_frame],
            outputs=[self.trim_status, self.end_mode, self.cont_to],
            queue=False,
        )
        self.trim_bridge_btn.click(
            on_trim_bridge,
            inputs=[self.trim_source, self.trim_frames, self.trim_end_frame],
            outputs=[self.trim_status, self.start_mode, self.cont_from, self.end_mode, self.cont_to],
            queue=False,
        )

        def on_trim_loop(file_obj, mode_val, keep_frames, end_frame):
            try:
                saved_ckpt, msg = _do_trim_single(file_obj, mode_val, keep_frames, end_frame)
                return (
                    gr.update(value=f"✅ {msg} — loaded into Loop (Start latent → Loop).", visible=True),
                    gr.update(value=extend.ANCHOR_LATENT),
                    saved_ckpt,
                    gr.update(value=extend.ANCHOR_LOOP),
                )
            except (H3Error, TypeError, ValueError) as exc:
                return (
                    gr.update(value=f"⚠️ {exc}", visible=True),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )

        def on_trim_loop_btn_sync(file_obj, mode_val, keep_frames, end_frame):
            mode = _norm_trim_mode(mode_val)
            show = mode != TRIM_MODE_EXCISE
            if not show or not extend.extract_file_path(file_obj):
                return gr.update(visible=show, interactive=False)
            try:
                summary = extend.inspect_checkpoint(file_obj)
                can_act = _trim_selection_valid(summary.frames, mode, int(keep_frames), int(end_frame))
            except (H3Error, TypeError, ValueError):
                can_act = False
            return gr.update(visible=show, interactive=can_act)

        def on_trim_video_reset():
            return gr.update(value=None, visible=False)

        def on_trim_mode_play_labels(mode_val):
            mode = _norm_trim_mode(mode_val)
            around_label = (
                "▶ Selection ±3s" if mode in (TRIM_MODE_EXCISE, TRIM_MODE_MIDDLE) else "▶ Across cut (±3s)"
            )
            return gr.update(value=around_label), gr.update(value=None, visible=False)

        def _make_trim_play_handler(clip_kind: str):
            def _on_play(file_obj, mode_val, keep_frames, end_frame):
                if not extend.extract_file_path(file_obj):
                    return (
                        gr.update(value=None, visible=False),
                        gr.update(value="⚠️ Select a `.h3cont` or `.h3full` latent first.", visible=True),
                    )
                try:
                    summary = extend.inspect_checkpoint(file_obj)
                    mode = _norm_trim_mode(mode_val)
                    keep = int(keep_frames)
                    end_start = int(end_frame)
                    s, e, desc = extend.compute_trim_preview_range(
                        summary.frames, mode, keep, end_start, clip_kind
                    )
                    roots, ffmpeg, taesd_folder = _latent_preview_env()
                    preview_path, source_kind = extend.render_trim_preview_video(
                        file_obj,
                        s,
                        e,
                        allowed_roots=roots,
                        ffmpeg=ffmpeg,
                        taesd_folder=taesd_folder,
                    )
                    label = f"{desc} ({s}–{e}f · {s / 24.0:.2f}–{e / 24.0:.2f}s)"
                    markers: list[str] = []
                    if mode == TRIM_MODE_FIRST and s <= keep <= e:
                        markers.append(f"cut @ {keep}f ({keep / 24.0:.2f}s)")
                    elif mode == TRIM_MODE_SECOND and s <= end_start <= e:
                        markers.append(f"resume @ {end_start}f ({end_start / 24.0:.2f}s)")
                    elif mode == TRIM_MODE_EXCISE:
                        if s <= keep <= e:
                            markers.append(f"left cut @ {keep}f ({keep / 24.0:.2f}s)")
                        if s <= end_start <= e:
                            markers.append(f"right resume @ {end_start}f ({end_start / 24.0:.2f}s)")
                    elif mode == TRIM_MODE_MIDDLE:
                        if s <= keep <= e:
                            markers.append(f"start @ {keep}f ({keep / 24.0:.2f}s)")
                        if s <= end_start <= e:
                            markers.append(f"end @ {end_start}f ({end_start / 24.0:.2f}s)")
                    msg = f"▶ **{desc}**: frames **{s}–{e}** ({s / 24.0:.2f}–{e / 24.0:.2f} s)"
                    if markers:
                        msg += f" · {', '.join(markers)}"
                    if source_kind == "taeh3":
                        msg += " *(TAEH3 silent preview)*"
                    return gr.update(value=preview_path, visible=True, label=label), gr.update(value=msg, visible=True)
                except (H3Error, TypeError, ValueError, OSError) as exc:
                    return gr.update(value=None, visible=False), gr.update(value=f"⚠️ {exc}", visible=True)

            return _on_play

        def on_trim_arm_audio_repair(file_obj, mode_val, keep_frames, end_frame):
            if not extend.extract_file_path(file_obj):
                return gr.update(value="⚠️ Select a `.h3cont` or `.h3full` latent first.", visible=True)
            try:
                from . import spot_repair

                summary = extend.inspect_checkpoint(file_obj)
                mode = _norm_trim_mode(mode_val)
                s, e, desc = extend.compute_trim_preview_range(
                    summary.frames,
                    mode,
                    int(keep_frames),
                    int(end_frame),
                    extend.TRIM_PREVIEW_CLIP_SELECTION,
                )
                in_f = int(s)
                out_f = max(in_f, int(e) - 1)
                spec = spot_repair.SpotRepairSpec(
                    mode="audio_repair",
                    in_frame=in_f,
                    out_frame=out_f,
                    strength=1.0,
                    steps=8,
                )
                job = spot_repair.prepare_audio_repair_job(file_obj, spec, tab=self.tab)
                dur_s = (out_f - in_f + 1) / 24.0
                return gr.update(
                    value=(
                        f"✅ Armed **Audio Repair** for `{job.basename}` "
                        f"({desc}: frames **{in_f}–{out_f}**, {dur_s:.2f} s). "
                        "Video stays untouched — edit prompt for the desired audio and click **Generate** "
                        "(stays armed until you click **Clear armed repair**)."
                    ),
                    visible=True,
                )
            except (H3Error, TypeError, ValueError, OSError) as exc:
                return gr.update(value=f"⚠️ {exc}", visible=True)

        self.trim_loop_btn.click(
            on_trim_loop,
            inputs=[self.trim_source, self.trim_mode, self.trim_frames, self.trim_end_frame],
            outputs=[self.trim_status, self.start_mode, self.cont_from, self.end_mode],
            queue=False,
        )
        for _comp in (self.trim_source, self.trim_mode, self.trim_frames, self.trim_end_frame):
            _comp.change(
                on_trim_loop_btn_sync,
                inputs=[self.trim_source, self.trim_mode, self.trim_frames, self.trim_end_frame],
                outputs=[self.trim_loop_btn],
                queue=False,
                show_progress=False,
            )
        self.bind_latent_editor(_latent_preview_env)
        self.trim_source.change(
            on_trim_video_reset,
            inputs=[],
            outputs=[self.trim_video_preview],
            queue=False,
            show_progress=False,
        )
        self.trim_mode.change(
            on_trim_mode_play_labels,
            inputs=[self.trim_mode],
            outputs=[self.trim_play_around_btn, self.trim_video_preview],
            queue=False,
            show_progress=False,
        )
        for play_btn, clip_kind in (
            (self.trim_play_prev_btn, extend.TRIM_PREVIEW_CLIP_PREV),
            (self.trim_play_sel_btn, extend.TRIM_PREVIEW_CLIP_SELECTION),
            (self.trim_play_next_btn, extend.TRIM_PREVIEW_CLIP_NEXT),
            (self.trim_play_around_btn, extend.TRIM_PREVIEW_CLIP_AROUND),
        ):
            play_btn.click(
                _make_trim_play_handler(clip_kind),
                inputs=[self.trim_source, self.trim_mode, self.trim_frames, self.trim_end_frame],
                outputs=[self.trim_video_preview, self.trim_status],
                queue=False,
            )
        self.trim_audio_repair_btn.click(
            on_trim_arm_audio_repair,
            inputs=[self.trim_source, self.trim_mode, self.trim_frames, self.trim_end_frame],
            outputs=[self.trim_status],
            queue=False,
        )

        def on_trim_clear_armed_repair():
            from . import spot_repair

            if spot_repair.clear_job(self.tab):
                return gr.update(value="✅ Cleared armed repair job.", visible=True)
            return gr.update(value="ℹ️ No armed repair job to clear.", visible=True)

        self.trim_clear_repair_btn.click(
            on_trim_clear_armed_repair,
            inputs=[],
            outputs=[self.trim_status],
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
