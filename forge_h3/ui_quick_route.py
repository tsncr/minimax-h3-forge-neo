"""Zero-explorer 1-click result routing row and recent latents picker for the H3 prompt bar."""

from __future__ import annotations

import inspect
from pathlib import Path

import gradio as gr

from . import clip_naming, extend, recent_latents, video_hires
from .contracts import H3Error

EMPTY_PICKER_LABEL = "No recent latents yet — generate a clip or click ↻"

_TARGET_LABELS = {
    "start": "Start anchor",
    "end": "End anchor",
    "from_latent": "From-latent",
    "trim": "Trim",
    "edit": "Window Editor",
}


def _dropdown_placeholder_kwarg() -> dict:
    """Pass `placeholder` only when the active Gradio Dropdown accepts it (safe on Gradio 4.x)."""
    try:
        params = inspect.signature(gr.Dropdown.__init__).parameters
        if "placeholder" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return {"placeholder": EMPTY_PICKER_LABEL}
    except (TypeError, ValueError):
        pass
    return {}


def allowed_video_roots() -> list[Path]:
    """Return Forge's configured H3 video output roots (gracefully empty outside Forge)."""
    try:
        from modules import shared

        from . import video_save

        opts = getattr(shared, "opts", None)
        return list(video_save.allowed_video_roots(opts))
    except Exception:
        return []


def refresh_choices(allowed_roots, current_value: str | None = None, *, limit: int = 50) -> dict:
    """Build a Gradio dropdown update for `recent_latent_picker` keeping valid selection."""
    cap = max(0, int(limit))
    preferred = recent_latents.pop_select_next()
    if preferred:
        try:
            preferred = recent_latents.resolve_recent_latent(preferred, allowed_roots)
        except H3Error:
            preferred = None
    choices = recent_latents.list_recent_latents(allowed_roots, limit=cap)
    if preferred and cap > 0:
        valid_values = {value for _label, value in choices}
        if preferred not in valid_values:
            pref_choice = (recent_latents.format_latent_label(preferred), preferred)
            choices = [pref_choice, *choices[: max(0, cap - 1)]]
        else:
            choices = sorted(choices, key=lambda item: (0 if item[1] == preferred else 1))
    if not choices:
        return gr.update(choices=[(EMPTY_PICKER_LABEL, "")], value="")
    valid_values = {value for _label, value in choices}
    if preferred and preferred in valid_values:
        next_value = preferred
    elif current_value in valid_values:
        next_value = current_value
    else:
        next_value = choices[0][1]
    return gr.update(choices=choices, value=next_value)


def resolve_route_target(selected: str | None, allowed_roots) -> tuple[str | None, str]:
    """Resolve `selected` (or latest saved fallback) strictly inside `allowed_roots`.

    Returns `(resolved_path, "")` on success or `(None, privacy_safe_error_message)` on failure.
    """
    candidate = selected if selected not in (None, "") else recent_latents.latest_saved(prefer_full=True)
    if candidate in (None, ""):
        return None, "No recent latent found. Generate a clip or click ↻ to refresh."
    try:
        resolved = recent_latents.resolve_recent_latent(candidate, allowed_roots)
    except H3Error as exc:
        return None, str(exc)
    return resolved, ""


def route_selected(selected: str | None, target: str, allowed_roots) -> tuple:
    """Route the selected (or latest saved) latent to a target slot, returning Gradio updates.

    - `"start"` -> `(start_mode_update, cont_from_update, status_update)`
    - `"end"` -> `(end_mode_update, cont_to_update, status_update)`
    - `"from_latent"` -> `(hires_scale_update, hires_source_latent_update, status_update)`
    - `"trim"` -> `(trim_source_update, status_update)`
    """
    used_fallback = selected in (None, "")
    resolved, err = resolve_route_target(selected, allowed_roots)
    if resolved is None:
        status = gr.update(value=f"⚠️ {err}", visible=True)
        if target == "trim":
            return gr.update(), status
        return gr.update(), gr.update(), status

    name = Path(resolved).name
    label = _TARGET_LABELS.get(target, target)
    prefix = "Routed latest saved" if used_fallback else "Routed"
    status = gr.update(value=f"{prefix} `{name}` → {label}.", visible=True)
    if target == "start":
        return gr.update(value=extend.ANCHOR_LATENT), resolved, status
    if target == "end":
        return gr.update(value=extend.ANCHOR_LATENT), resolved, status
    if target == "from_latent":
        return gr.update(value=video_hires.SCALE_FROM_LATENT), resolved, status
    if target == "trim":
        return resolved, status
    if target == "edit":
        return resolved, status
    raise ValueError(f"Unknown quick-route target: {target!r}")


def rename_selected_latent(selected: str | None, new_name: str | None, allowed_roots) -> tuple:
    """Rename the selected latent bundle and return `(picker_update, status_update)` with basename-only status."""
    roots = list(allowed_roots) if allowed_roots else []
    try:
        summary = clip_naming.rename_latent_bundle(selected, new_name or "", allowed_roots=roots)
    except H3Error as exc:
        return gr.update(), gr.update(value=f"⚠️ {exc}", visible=True)
    picker_update = refresh_choices(roots, summary["new_path"])
    count = int(summary["renamed_count"])
    noun = "file" if count == 1 else "files"
    msg = (
        f"Renamed {count} {noun} → `{summary['new_name']}`."
        if count > 0
        else f"Already named `{summary['new_name']}`."
    )
    return picker_update, gr.update(value=msg, visible=True)


class QuickRouteFields:
    """Mixin adding the recent-latents dropdown and 1-click route buttons inside `self.prompt_bar`."""

    def quick_route_bar_row(self, start_hidden):
        """Append the compact quick-route row to `self.prompt_bar` (strictly outside `Panel.inputs`)."""
        with self.prompt_bar:
            with gr.Row(
                elem_id=f"{self.tab}_h3_quick_route_row",
                elem_classes=["h3-bar-row", "h3-quick-route"],
            ) as self.quick_route_row:
                self.recent_latent_picker = gr.Dropdown(
                    choices=[(EMPTY_PICKER_LABEL, "")],
                    value="",
                    allow_custom_value=False,
                    label="Recent latent",
                    show_label=False,
                    interactive=True,
                    scale=3,
                    min_width=180,
                    elem_id=f"{self.tab}_h3_recent_latent",
                    elem_classes=["h3-quick-route-picker"],
                    **_dropdown_placeholder_kwarg(),
                )
                # Prevent Forge's ui-config.json from persisting ephemeral session paths/values.
                self.recent_latent_picker.do_not_save_to_config = True
                self.recent_latent_refresh_btn = gr.Button(
                    "↻",
                    size="sm",
                    scale=0,
                    min_width=32,
                    elem_id=f"{self.tab}_h3_recent_refresh",
                    elem_classes=["h3-quick-route-btn", "h3-quick-route-refresh"],
                )
                self.route_start_btn = gr.Button(
                    "→ Start",
                    size="sm",
                    scale=0,
                    min_width=64,
                    elem_id=f"{self.tab}_h3_route_start",
                    elem_classes=["h3-quick-route-btn"],
                )
                self.route_end_btn = gr.Button(
                    "→ End",
                    size="sm",
                    scale=0,
                    min_width=58,
                    elem_id=f"{self.tab}_h3_route_end",
                    elem_classes=["h3-quick-route-btn"],
                )
                self.route_from_latent_btn = gr.Button(
                    "→ From-latent",
                    size="sm",
                    scale=0,
                    min_width=92,
                    elem_id=f"{self.tab}_h3_route_from_latent",
                    elem_classes=["h3-quick-route-btn"],
                )
                self.route_trim_btn = gr.Button(
                    "→ Trim",
                    size="sm",
                    scale=0,
                    min_width=58,
                    elem_id=f"{self.tab}_h3_route_trim",
                    elem_classes=["h3-quick-route-btn"],
                )
                self.route_edit_btn = gr.Button(
                    "→ Edit",
                    size="sm",
                    scale=0,
                    min_width=56,
                    elem_id=f"{self.tab}_h3_route_edit",
                    elem_classes=["h3-quick-route-btn"],
                )
                self.route_spot_repair_btn = gr.Button(
                    "→ Spot-Repair",
                    size="sm",
                    scale=0,
                    min_width=98,
                    elem_id=f"{self.tab}_h3_route_spot_repair",
                    elem_classes=["h3-quick-route-btn", "h3-spot-repair-trigger"],
                )
            with gr.Row(
                elem_id=f"{self.tab}_h3_clip_name_row",
                elem_classes=["h3-bar-row", "h3-clip-name-row"],
            ) as self.clip_name_row:
                self.clip_name_input = gr.Textbox(
                    value="",
                    lines=1,
                    max_lines=1,
                    placeholder="Optional clip name (or folder/name) — applies to new gens & Rename",
                    show_label=False,
                    container=False,
                    scale=4,
                    min_width=180,
                    elem_id=f"{self.tab}_h3_clip_name",
                    elem_classes=["h3-clip-name-input"],
                )
                self.clip_name_input.do_not_save_to_config = True
                self.rename_latent_btn = gr.Button(
                    "Rename",
                    size="sm",
                    scale=0,
                    min_width=64,
                    elem_id=f"{self.tab}_h3_rename_latent",
                    elem_classes=["h3-quick-route-btn"],
                )
            self.spot_repair_badge = gr.Markdown(
                "",
                visible=True,
                elem_id=f"{self.tab}_h3_spot_repair_badge",
                elem_classes=["h3-spot-repair-badge"],
            )
            self.quick_route_status = gr.Markdown(
                "",
                visible=False,
                elem_id=f"{self.tab}_h3_route_status",
                elem_classes=["h3-bar-status", "h3-quick-route-status"],
            )
            start_hidden(self.quick_route_status)
            with gr.Group(visible=False) as self.spot_repair_sync_group:
                self.spot_repair_sync_bridge_btn = gr.Button(
                    "Sync Spot-Repair Bridge",
                    size="sm",
                    elem_id=f"{self.tab}_h3_sr_sync_bridge",
                )

    def bind_quick_route(self):
        """Wire refresh, 1-click routing, clip naming/rename, and hidden Spot-Repair Bridge sync callbacks without changing `Panel.inputs`."""

        def refresh_recent(current_value=None):
            return refresh_choices(allowed_video_roots(), current_value)

        def route_to_start(selected=None):
            return route_selected(selected, "start", allowed_video_roots())

        def route_to_end(selected=None):
            return route_selected(selected, "end", allowed_video_roots())

        def route_to_from_latent(selected=None):
            return route_selected(selected, "from_latent", allowed_video_roots())

        def route_to_trim(selected=None):
            return route_selected(selected, "trim", allowed_video_roots())

        def route_to_edit(selected=None):
            return route_selected(selected, "edit", allowed_video_roots())

        def on_clip_name_change(val=None):
            clip_naming.set_clip_name(self.tab, val)

        def on_rename_click(selected=None, name_val=None):
            return rename_selected_latent(selected, name_val, allowed_video_roots())

        def sync_spot_repair_bridge():
            return sync_armed_bridge(self.tab, allowed_video_roots())

        quiet = dict(queue=False, show_progress=False)
        self.recent_latent_refresh_btn.click(
            refresh_recent,
            inputs=[self.recent_latent_picker],
            outputs=[self.recent_latent_picker],
            **quiet,
        )
        self.route_start_btn.click(
            route_to_start,
            inputs=[self.recent_latent_picker],
            outputs=[self.start_mode, self.cont_from, self.quick_route_status],
            **quiet,
        )
        self.route_end_btn.click(
            route_to_end,
            inputs=[self.recent_latent_picker],
            outputs=[self.end_mode, self.cont_to, self.quick_route_status],
            **quiet,
        )
        self.route_from_latent_btn.click(
            route_to_from_latent,
            inputs=[self.recent_latent_picker],
            outputs=[self.hires_scale, self.hires_source_latent, self.quick_route_status],
            **quiet,
        )
        self.route_trim_btn.click(
            route_to_trim,
            inputs=[self.recent_latent_picker],
            outputs=[self.trim_source, self.quick_route_status],
            **quiet,
        )
        self.route_edit_btn.click(
            route_to_edit,
            inputs=[self.recent_latent_picker],
            outputs=[self.trim_source, self.quick_route_status],
            **quiet,
        )
        self.clip_name_input.change(
            on_clip_name_change,
            inputs=[self.clip_name_input],
            outputs=[],
            **quiet,
        )
        self.rename_latent_btn.click(
            on_rename_click,
            inputs=[self.recent_latent_picker, self.clip_name_input],
            outputs=[self.recent_latent_picker, self.quick_route_status],
            **quiet,
        )
        self.spot_repair_sync_bridge_btn.click(
            sync_spot_repair_bridge,
            inputs=[],
            outputs=[self.start_mode, self.cont_from, self.end_mode, self.cont_to, self.quick_route_status],
            **quiet,
        )
        root_block = getattr(gr.context.Context, "root_block", None)
        if root_block is not None:
            root_block.load(
                refresh_recent,
                inputs=[self.recent_latent_picker],
                outputs=[self.recent_latent_picker],
                **quiet,
            )


def _job_field(job, key: str):
    if isinstance(job, dict):
        return job.get(key)
    return getattr(job, key, None)


def _job_mode(job) -> str | None:
    if isinstance(job, dict):
        if job.get("mode"):
            return job.get("mode")
        spec = job.get("spec")
        return spec.get("mode") if isinstance(spec, dict) else getattr(spec, "mode", None)
    spec = getattr(job, "spec", None)
    if spec is not None and getattr(spec, "mode", None):
        return spec.mode
    return getattr(job, "mode", None)


def sync_armed_bridge(tab: str, allowed_roots=()) -> tuple:
    """Load an armed `bridge_bg_lock` Spot-Repair job's anchor checkpoints server-side with basename-only status."""
    noop = (gr.update(), gr.update(), gr.update(), gr.update())
    try:
        from . import spot_repair

        job = spot_repair.get_armed_job(tab)
    except Exception:
        return (*noop, gr.update(value="⚠️ No Spot-Repair Bridge job available.", visible=True))

    if not job or _job_mode(job) != "bridge_bg_lock":
        return (*noop, gr.update())

    left_raw = _job_field(job, "left_ckpt")
    right_raw = _job_field(job, "right_ckpt")
    if not left_raw or not right_raw:
        return (*noop, gr.update(value="⚠️ Armed Bridge job is missing anchor checkpoints.", visible=True))

    roots = list(allowed_roots) if allowed_roots else allowed_video_roots()
    try:
        left_path = recent_latents.resolve_recent_latent(left_raw, roots)
        right_path = recent_latents.resolve_recent_latent(right_raw, roots)
    except H3Error as exc:
        return (*noop, gr.update(value=f"⚠️ {exc}", visible=True))

    left_name = Path(left_path).name
    right_name = Path(right_path).name
    status = gr.update(
        value=f"Loaded Spot-Repair Bridge anchors `{left_name}` ↔ `{right_name}`.",
        visible=True,
    )
    return (
        gr.update(value=extend.ANCHOR_LATENT),
        left_path,
        gr.update(value=extend.ANCHOR_LATENT),
        right_path,
        status,
    )
