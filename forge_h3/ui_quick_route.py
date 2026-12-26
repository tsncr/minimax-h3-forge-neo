"""Zero-explorer 1-click result routing row and recent latents picker for the H3 prompt bar."""

from __future__ import annotations

import inspect
from pathlib import Path

import gradio as gr

from . import extend, recent_latents, video_hires
from .contracts import H3Error

EMPTY_PICKER_LABEL = "No recent latents yet — generate a clip or click ↻"

_TARGET_LABELS = {
    "start": "Start anchor",
    "end": "End anchor",
    "from_latent": "From-latent",
    "trim": "Trim",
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


def refresh_choices(allowed_roots, current_value: str | None = None, *, limit: int = 20) -> dict:
    """Build a Gradio dropdown update for `recent_latent_picker` keeping valid selection."""
    choices = recent_latents.list_recent_latents(allowed_roots, limit=limit)
    if not choices:
        return gr.update(choices=[(EMPTY_PICKER_LABEL, "")], value="")
    valid_values = {value for _label, value in choices}
    if current_value in valid_values:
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
    raise ValueError(f"Unknown quick-route target: {target!r}")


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
            self.quick_route_status = gr.Markdown(
                "",
                visible=False,
                elem_id=f"{self.tab}_h3_route_status",
                elem_classes=["h3-bar-status", "h3-quick-route-status"],
            )
            start_hidden(self.quick_route_status)

    def bind_quick_route(self):
        """Wire refresh and 1-click routing callbacks without changing `Panel.inputs`."""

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
        root_block = getattr(gr.context.Context, "root_block", None)
        if root_block is not None:
            root_block.load(
                refresh_recent,
                inputs=[self.recent_latent_picker],
                outputs=[self.recent_latent_picker],
                **quiet,
            )
