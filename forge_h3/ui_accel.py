"""The H3 prompt bar's 2-Stage & Attention row, Speed & 2-Stage accordion, and live status callbacks."""

from __future__ import annotations

import gradio as gr

from . import detail, extend, temporal_desmear, video_hires
from .native.veda import bridge as veda_bridge


def _lora_search_folders() -> list[str]:
    try:
        from .integration import lora_folders

        return lora_folders()
    except Exception:
        return []


def regen_lora_status() -> tuple[bool, str]:
    """Check whether Open-H3 Regenerate 2K LoRA is present in Forge's LoRA folders (never downloads)."""
    folders = _lora_search_folders()
    if not folders:
        return False, ""
    try:
        found = detail.find_lora(folders)
    except Exception:
        return False, ""
    if found:
        return True, f"Found `{detail.LORA_STEM}` in `models/Lora`."
    return False, f"Optional `{detail.LORA_STEM}.safetensors` (6.2 GB) not found in `models/Lora`."


class AccelFields:
    """Mixin adding 2-Stage Video Latent Upscale and Veda/H3-Sparse Attention controls to Panel."""

    def accel_prompt_bar_row(self, start_hidden):
        """Compact 2-Stage + Attention segmented controls placed inside `self.prompt_bar`."""
        with gr.Row(elem_id=f"{self.tab}_h3_accel_row", elem_classes=["h3-bar-row", "h3-accel-row"]):
            self.hires_scale = gr.Radio(
                list(video_hires.SCALE_CHOICES),
                value=video_hires.SCALE_OFF,
                label="2-Stage",
                elem_id=f"{self.tab}_h3_hires_scale",
                elem_classes=["h3-seg"],
            )
            self.attention_mode = gr.Radio(
                list(veda_bridge.ATTN_CHOICES),
                value=veda_bridge.ATTN_DEFAULT,
                label="Attention",
                elem_id=f"{self.tab}_h3_attention_mode",
                elem_classes=["h3-seg"],
            )
            self.desmear_mode = gr.Dropdown(
                choices=list(temporal_desmear.MODE_CHOICES),
                value=temporal_desmear.MODE_OFF,
                label="De-Smear",
                elem_id=f"{self.tab}_h3_desmear_mode",
                scale=1,
                min_width=140,
            )
            self.async_prefetch = gr.Checkbox(
                value=True,
                label="Async block prefetch (exp)",
                elem_id=f"{self.tab}_h3_async_prefetch",
                elem_classes=["h3-bar-check"],
            )
            # Prevent Forge's ui-config.json from restoring an old False default across restarts.
            self.async_prefetch.do_not_save_to_config = True
        with gr.Row(
            visible=False,
            elem_id=f"{self.tab}_h3_hires_opts_row",
            elem_classes=["h3-bar-row", "h3-hires-opts-row"],
        ) as self.hires_opts_row:
            start_hidden(self.hires_opts_row)
            self.hires_refiner = gr.Dropdown(
                choices=list(video_hires.REFINER_CHOICES),
                value=video_hires.REFINER_CURRENT,
                label="Stage 2 refiner",
                elem_id=f"{self.tab}_h3_hires_refiner",
                scale=2,
                min_width=170,
            )
            # UI slider ranges (1-6 steps, 0.20-0.91 sigma) are intentionally narrower than video_hires API bounds.
            self.hires_steps = gr.Slider(
                minimum=1,
                maximum=6,
                step=1,
                value=video_hires.DEFAULT_STEPS,
                label="Refine steps",
                elem_id=f"{self.tab}_h3_hires_steps",
                scale=1,
                min_width=130,
            )
            self.hires_strength = gr.Slider(
                minimum=0.20,
                maximum=0.91,
                step=0.01,
                value=video_hires.DEFAULT_STRENGTH_CURRENT,
                label="Refine strength (start sigma)",
                elem_id=f"{self.tab}_h3_hires_strength",
                scale=2,
                min_width=160,
            )
        self.hires_source_latent = gr.File(
            file_types=[".safetensors"],
            label="Source latent (.h3full.safetensors or .h3cont.safetensors)",
            visible=False,
            elem_id=f"{self.tab}_h3_hires_source_latent",
        )
        start_hidden(self.hires_source_latent)
        with gr.Row(
            visible=False,
            elem_id=f"{self.tab}_h3_from_latent_row",
            elem_classes=["h3-bar-row", "h3-from-latent-row"],
        ) as self.hires_from_latent_row:
            start_hidden(self.hires_from_latent_row)
            self.hires_from_latent_factor = gr.Slider(
                minimum=video_hires.FROM_LATENT_FACTOR_MIN,
                maximum=video_hires.FROM_LATENT_FACTOR_MAX,
                step=video_hires.FROM_LATENT_FACTOR_STEP,
                value=video_hires.FROM_LATENT_FACTOR_DEFAULT,
                label="Latent upscale factor",
                info="Auto-sets Width × Height from the source latent (snapped to 32px).",
                visible=False,
                elem_id=f"{self.tab}_h3_hires_from_latent_factor",
                scale=2,
                min_width=200,
            )
            start_hidden(self.hires_from_latent_factor)
            self.hires_override_loras = gr.Checkbox(
                value=False,
                label="Ignore latent LoRAs",
                info=(
                    "Ignore LoRA tags saved in the latent and use only <lora:...> tags in the prompt box "
                    "(leave box empty for base model; stored per-window prompts are still restored)."
                ),
                visible=False,
                elem_id=f"{self.tab}_h3_hires_override_loras",
                scale=1,
                min_width=170,
            )
            start_hidden(self.hires_override_loras)
        self.accel_status = gr.Markdown(
            "",
            visible=False,
            elem_id=f"{self.tab}_h3_accel_status",
            elem_classes=["h3-bar-status", "h3-accel-status"],
        )
        start_hidden(self.accel_status)

    def accel_accordion_fields(self, start_hidden):
        """Finer 2-Stage and Veda Sparse Attention settings inside the MiniMax H3 panel."""
        with gr.Accordion(
            "Speed & 2-Stage — finer options",
            open=False,
            visible=False,
            elem_id=f"{self.tab}_h3_accel",
        ) as self.accel_accordion:
            start_hidden(self.accel_accordion)
            gr.Markdown(
                "**2-Stage Latent Upscale** keeps **Width × Height** as the final output resolution, "
                "drafts at a smaller grid (`0.5x` or `0.6x`), upscales in 3D latent space "
                "(auto-downloads 0.69 GB upscaler once), and runs a short Euler refine pass. "
                "**Stage 2 refiner**, **Refine steps**, and **Refine strength** appear in the top H3 bar "
                "whenever 2-Stage is active. "
                "Choose **`From latent`** to upscale + refine a saved `.h3full.safetensors` or "
                "`.h3cont.safetensors` clip as a separate step — multi-window and long drafts "
                "automatically chunk within a safe token budget and chain high-res tails seamlessly. "
                "With an 8-step PDD Acc LoRA, Stage 2 automatically snaps to the last N trained PDD blocks "
                "(2 steps = balanced `0.80 → 0.63`, 1 = subtle, 3 = strong; Refine strength is used for "
                "non-PDD models / Regenerate 2K)."
            )
            self.hires_keep_audio = gr.Checkbox(
                value=True,
                label="Keep Stage 1 audio",
                info="Pins Stage 1 stereo audio during Stage 2 video refinement so sound never drifts.",
                elem_id=f"{self.tab}_h3_hires_keep_audio",
            )
            _, initial_lora_note = regen_lora_status()
            self.hires_lora_note = gr.Markdown(
                initial_lora_note,
                visible=bool(initial_lora_note),
                elem_id=f"{self.tab}_h3_hires_lora_note",
            )
            gr.Markdown(
                "**Temporal De-Smear (4×)** detects fast-motion 17-frame blocks directly in latent space, "
                "expands only the active bursts (`1x`–`4x`), runs a short masked Pass-2 repair with static "
                "blocks and audio pinned, then collapses back to exact 24 fps (or keeps 2× frames at 48 fps). "
                "Combines with `2-Stage` (runs before spatial upscale) and `From latent`. Place "
                "`minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors` in "
                "`models/latent_upscale_models` or `models/h3_temporal_models`."
            )
            with gr.Row():
                self.desmear_steps = gr.Slider(
                    minimum=temporal_desmear.MIN_STEPS,
                    maximum=temporal_desmear.MAX_STEPS,
                    step=1,
                    value=temporal_desmear.DEFAULT_STEPS,
                    label="De-Smear repair steps",
                    elem_id=f"{self.tab}_h3_desmear_steps",
                )
                self.desmear_48fps = gr.Checkbox(
                    value=False,
                    label="Output 48 fps",
                    info="Keep 2× De-Smear frames for smooth 48 fps playback (0 extra GPU compute; doubles calm frames in Auto mode).",
                    elem_id=f"{self.tab}_h3_desmear_48fps",
                )
            _, initial_desmear_note = temporal_desmear.model_status()
            self.desmear_model_note = gr.Markdown(
                initial_desmear_note,
                visible=bool(initial_desmear_note),
                elem_id=f"{self.tab}_h3_desmear_model_note",
            )
            gr.Markdown(
                "**Veda Sparse Attention** skips ~90% of video attention tiles using a tiny 275 MB "
                "distilled predictor (auto-downloaded into `models/veda` on first run) with text, "
                "keyframes, and audio kept dense. Requires `triton-windows` on Windows / `triton` on Linux. "
                "Auto-uses dense attention below 16k video tokens (e.g. 2-Stage drafts) to avoid small-grid wobble."
            )
            with gr.Row():
                self.veda_sparsity = gr.Dropdown(
                    choices=list(veda_bridge.SPARSITY_CHOICES),
                    value="trained",
                    allow_custom_value=True,
                    label="Video sparsity",
                    elem_id=f"{self.tab}_h3_veda_sparsity",
                )
                self.veda_ref_sparsity = gr.Dropdown(
                    choices=list(veda_bridge.REF_SPARSITY_CHOICES),
                    value="trained",
                    allow_custom_value=True,
                    label="Reference sparsity",
                    elem_id=f"{self.tab}_h3_veda_ref_sparsity",
                )
            with gr.Row():
                self.veda_full_steps = gr.Textbox(
                    value="",
                    placeholder="e.g. 0",
                    label="Full-attention steps",
                    elem_id=f"{self.tab}_h3_veda_full_steps",
                )
                self.veda_full_layers = gr.Textbox(
                    value="",
                    placeholder="e.g. 0, 1, 48, 49",
                    label="Full-attention blocks",
                    elem_id=f"{self.tab}_h3_veda_full_layers",
                )
            self.veda_verbose = gr.Checkbox(
                value=False,
                label="Verbose Veda timing log",
                elem_id=f"{self.tab}_h3_veda_verbose",
            )

    @property
    def accel_inputs(self):
        """Exact PANEL_ACCEL slice order (12 inputs, appended after PANEL_ANCHORS).

        `self.hires_override_loras` (index 58) and `self.desmear_inputs` (indices 59..60) are appended
        separately at the end of `ui.Panel.inputs` to keep `PANEL_ACCEL = slice(45, 57)` backward-compatible.
        """
        return [
            self.hires_scale,
            self.attention_mode,
            self.hires_refiner,
            self.hires_steps,
            self.hires_strength,
            self.hires_keep_audio,
            self.veda_sparsity,
            self.veda_ref_sparsity,
            self.veda_full_steps,
            self.veda_full_layers,
            self.veda_verbose,
            self.hires_source_latent,
        ]

    @property
    def desmear_inputs(self):
        """Exact PANEL_DESMEAR slice order (indices 59..61, appended at the end of ui.Panel.inputs)."""
        return [self.desmear_mode, self.desmear_steps, self.desmear_48fps]

    def bind_accel(self, native_frames, components):
        """Wire live status updates and refiner strength defaults for 2-Stage & Attention."""
        width_comp = components.get(f"{self.tab}_width")
        height_comp = components.get(f"{self.tab}_height")

        def update_accel_status(
            saved,
            hires_scale,
            attention_mode,
            hires_refiner,
            hires_steps,
            hires_strength,
            hires_source_latent,
            hires_override_loras,
            desmear_mode,
            desmear_steps,
            desmear_48fps,
            frames,
            width,
            height,
            control_model,
            control_video,
            control_mask,
            guide_video,
            guide_audio,
            start_mode,
            end_mode,
            cont_from,
            cont_to,
            cont_overlap,
            async_prefetch=False,
        ):
            saved = saved or {}
            mode = saved.get("mode", "fl2va")
            settings = video_hires.parse_settings(
                (
                    hires_scale,
                    hires_refiner,
                    hires_steps,
                    hires_strength,
                    True,
                    hires_source_latent,
                    hires_override_loras,
                )
            )
            desmear = temporal_desmear.parse_settings((desmear_mode, desmear_steps, desmear_48fps))
            lora_found, lora_note = regen_lora_status()
            desmear_found, desmear_note = temporal_desmear.model_status()
            has_start_latent = str(start_mode or "") == extend.ANCHOR_LATENT
            has_end_latent = str(end_mode or "") == extend.ANCHOR_LATENT
            try:
                ov_frames = extend.parse_overlap_frames(cont_overlap)
            except Exception:
                ov_frames = extend.DEFAULT_OVERLAP_FRAMES
            summary, warnings = video_hires.format_status_line(
                settings,
                frames,
                width,
                height,
                has_control=bool(control_model or control_video or control_mask),
                has_guide=bool(guide_video or guide_audio),
                regen_lora_found=lora_found,
                has_start_latent=has_start_latent,
                has_end_latent=has_end_latent,
                start_latent_path=extend.extract_file_path(cont_from) if has_start_latent else "",
                end_latent_path=extend.extract_file_path(cont_to) if has_end_latent else "",
                overlap_frames=ov_frames,
                attention_mode=str(attention_mode or veda_bridge.ATTN_DEFAULT),
                async_prefetch=bool(async_prefetch),
            )
            if desmear.active:
                if desmear_found:
                    summary = f"{summary} · De-Smear: {desmear.label()}" if summary else f"De-Smear: {desmear.label()}"
                else:
                    warnings.append(
                        f"Missing `{temporal_desmear.PRIMARY_NAME}` in `models/latent_upscale_models` or "
                        f"`models/{temporal_desmear.EXTRA_FOLDER}`"
                    )
                if control_model or control_video or control_mask:
                    warnings.append("Temporal De-Smear is not compatible with Fun ControlNet")
                if guide_video or guide_audio:
                    warnings.append("Temporal De-Smear is not compatible with Guide video/audio")
            attn = str(attention_mode or veda_bridge.ATTN_DEFAULT)
            if attn == veda_bridge.ATTN_VEDA:
                ok, veda_msg = veda_bridge.probe_veda_status(mode)
                if ok:
                    summary = f"{summary} · {veda_msg}" if summary else veda_msg
                else:
                    warnings.append(veda_msg)
            elif attn == veda_bridge.ATTN_H3_SPARSE:
                summary = f"{summary} · H3 Sparse (0–100%)" if summary else "H3 Sparse (0–100%)"
            lines = []
            if summary:
                lines.append(summary)
            for warn in warnings:
                lines.append(f"⚠️ {warn}")
            text = "  \n".join(lines)
            return (
                gr.update(value=text, visible=bool(text)),
                gr.update(value=lora_note, visible=bool(lora_note)),
                gr.update(value=desmear_note, visible=bool(desmear_note)),
                gr.update(visible=settings.is_from_latent),
                gr.update(visible=settings.is_from_latent),
                gr.update(visible=settings.is_from_latent),
                gr.update(visible=settings.is_from_latent),
                gr.update(visible=settings.active),
            )

        def on_refiner_change(refiner):
            return gr.update(value=video_hires.default_strength_for(str(refiner or video_hires.REFINER_CURRENT)))

        def _slider_max(comp) -> int | None:
            raw = getattr(comp, "maximum", None)
            try:
                val = int(raw) if raw not in (None, "") else 0
            except (TypeError, ValueError):
                return None
            return val if val > 0 else None

        def apply_from_latent_factor(hires_scale, source_latent, factor):
            if str(hires_scale or "") != video_hires.SCALE_FROM_LATENT:
                return gr.update(), gr.update()
            target = video_hires.from_latent_target_size(
                source_latent,
                factor,
                max_width=_slider_max(width_comp),
                max_height=_slider_max(height_comp),
            )
            if target is None:
                return gr.update(), gr.update()
            return gr.update(value=target[0]), gr.update(value=target[1])

        accel_inputs = [
            self.saved,
            self.hires_scale,
            self.attention_mode,
            self.hires_refiner,
            self.hires_steps,
            self.hires_strength,
            self.hires_source_latent,
            self.hires_override_loras,
            self.desmear_mode,
            self.desmear_steps,
            self.desmear_48fps,
            native_frames,
            width_comp if width_comp is not None else gr.State(0),
            height_comp if height_comp is not None else gr.State(0),
            self.control_model,
            self.control_video,
            self.control_mask,
            self.guide_video,
            self.guide_audio,
            self.start_mode,
            self.end_mode,
            self.cont_from,
            self.cont_to,
            self.cont_overlap,
            self.async_prefetch,
        ]
        accel_outputs = [
            self.accel_status,
            self.hires_lora_note,
            self.desmear_model_note,
            self.hires_source_latent,
            self.hires_from_latent_row,
            self.hires_from_latent_factor,
            self.hires_override_loras,
            self.hires_opts_row,
        ]
        accel_kw = dict(
            fn=update_accel_status,
            inputs=accel_inputs,
            outputs=accel_outputs,
            queue=False,
            show_progress=False,
        )
        self.hires_refiner.change(
            on_refiner_change,
            inputs=[self.hires_refiner],
            outputs=[self.hires_strength],
            queue=False,
            show_progress=False,
        ).then(**accel_kw)
        if width_comp is not None and height_comp is not None:
            for comp in (self.hires_from_latent_factor, self.hires_source_latent, self.hires_scale):
                comp.change(
                    apply_from_latent_factor,
                    inputs=[self.hires_scale, self.hires_source_latent, self.hires_from_latent_factor],
                    outputs=[width_comp, height_comp],
                    queue=False,
                    show_progress=False,
                )
        watched = [
            self.hires_scale,
            self.attention_mode,
            self.hires_steps,
            self.hires_strength,
            self.hires_source_latent,
            self.hires_override_loras,
            self.desmear_mode,
            self.desmear_steps,
            self.desmear_48fps,
            native_frames,
            self.control_model,
            self.control_video,
            self.control_mask,
            self.guide_video,
            self.guide_audio,
            self.start_mode,
            self.end_mode,
            self.cont_from,
            self.cont_to,
            self.cont_overlap,
            self.async_prefetch,
        ]
        for comp in (width_comp, height_comp):
            if comp is not None:
                watched.append(comp)
        for comp in watched:
            comp.change(**accel_kw)
        return accel_kw
