"""Pure backend helpers for inspecting, editing, splitting, merging, and saving H3 window_specs metadata."""

from __future__ import annotations

import os
from pathlib import Path

from . import extend
from .contracts import H3Error

_PERIOD = len(extend.FRAME_PER_TOKEN)
_STRIDE = sum(extend.FRAME_PER_TOKEN)
_PROMPT_CHOICE_CHARS = 48
_PROMPT_TABLE_CHARS = 120


def _coerce_seed(value, fallback: int = 0) -> int:
    """Safely parse a seed value into an int, defaulting blank/None to `fallback`."""
    if value is None:
        return int(fallback)
    if isinstance(value, bool):
        raise H3Error(f"Invalid seed value: {value!r}.")
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise H3Error(f"Invalid seed value: {value!r}.")
        return int(value)
    text = str(value).strip()
    if not text:
        return int(fallback)
    try:
        return int(text)
    except ValueError:
        try:
            fval = float(text)
        except ValueError:
            raise H3Error(f"Invalid seed value: {text!r}.") from None
        if fval != fval or fval in (float("inf"), float("-inf")):
            raise H3Error(f"Invalid seed value: {text!r}.")
        return int(fval)


def window_frame_bounds(spec: dict) -> tuple[int, int]:
    """Convert a window_spec entry's latent bounds into pixel `(start_frame, end_frame)`."""
    start_lat = int(spec["start_lat"])
    end_lat = int(spec["end_lat"])
    start_frame = (start_lat // _PERIOD) * _STRIDE
    end_frame = start_frame + extend.pixel_frames(end_lat - start_lat)
    return start_frame, end_frame


def validate_window_specs(specs, total_lat: int) -> list[dict]:
    """Validate and canonicalize H3 window_specs covering `[0, total_lat)` on the `5k + 2` latent grid."""
    total = int(total_lat)
    if total < 2 or (total - 2) % _PERIOD != 0:
        raise H3Error(f"Latent length {total} is not on H3's 5k + 2 grid.")
    raw = list(specs or ())
    if not raw:
        raise H3Error("Window list cannot be empty.")

    result: list[dict] = []
    prev_end: int | None = None
    prev_len: int | None = None
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise H3Error(f"Window {idx + 1} metadata must be a dictionary.")
        try:
            s_lat = int(item["start_lat"])
            e_lat = int(item["end_lat"])
        except (KeyError, TypeError, ValueError):
            raise H3Error(f"Window {idx + 1} is missing valid latent bounds.") from None
        length = e_lat - s_lat
        if s_lat < 0 or e_lat > total:
            raise H3Error(f"Window {idx + 1} bounds [{s_lat}, {e_lat}) exceed [0, {total}).")
        if s_lat % _PERIOD != 0 or length < 2 or (length - 2) % _PERIOD != 0:
            raise H3Error(f"Window {idx + 1} bounds [{s_lat}, {e_lat}) are not aligned to H3's 5k + 2 grid.")
        if idx == 0:
            if s_lat != 0:
                raise H3Error(f"First window must start at latent 0 (got {s_lat}).")
            ov_frames = 0
        else:
            assert prev_end is not None and prev_len is not None
            if e_lat <= prev_end:
                raise H3Error(f"Window {idx + 1} must extend past window {idx} (end {e_lat} <= {prev_end}).")
            ov = prev_end - s_lat
            if ov < 2 or ov >= length or ov >= prev_len or (ov - 2) % _PERIOD != 0:
                raise H3Error(
                    f"Overlap between window {idx} and window {idx + 1} ({ov} latents) is invalid for H3."
                )
            ov_frames = extend.pixel_frames(ov)
        seed = _coerce_seed(item.get("seed", 0), fallback=0)
        result.append(
            extend.window_spec_entry(
                s_lat,
                e_lat,
                overlap_frames=ov_frames,
                prompt=str(item.get("prompt") or ""),
                seed=seed,
            )
        )
        prev_end = e_lat
        prev_len = length

    if prev_end != total:
        raise H3Error(f"Last window must end at latent {total} (got {prev_end}).")
    return result


def load_editable_window_specs(path_or_file) -> tuple[extend.CheckpointSummary, list[dict]]:
    """Inspect a checkpoint header and return validated editable window_specs (or full-span fallback)."""
    summary = extend.inspect_checkpoint(path_or_file)
    total_lat = extend.latent_frames(summary.frames)
    try:
        specs = validate_window_specs(summary.window_specs, total_lat)
    except H3Error:
        specs = [extend.window_spec_entry(0, total_lat, overlap_frames=0, prompt="", seed=summary.seed)]
    return summary, specs


def update_window_spec(specs: list[dict], index: int, *, prompt: str, seed=None) -> list[dict]:
    """Return a copy of `specs` with window `index`'s prompt (and optional seed) updated."""
    result = [dict(item) for item in (specs or ())]
    if not (0 <= index < len(result)):
        raise H3Error(f"Window index {index + 1} is out of range.")
    result[index]["prompt"] = str(prompt or "")
    if seed is not None:
        fallback = int(result[index].get("seed", 0) or 0)
        result[index]["seed"] = _coerce_seed(seed, fallback=fallback)
    return result


def apply_prompt_to_all(specs: list[dict], prompt: str) -> list[dict]:
    """Return a copy of `specs` with `prompt` applied to every window."""
    text = str(prompt or "")
    return [{**dict(item), "prompt": text} for item in (specs or ())]


def valid_split_frames(
    specs: list[dict],
    index: int,
    overlap_frames: int = extend.DEFAULT_OVERLAP_FRAMES,
) -> list[int]:
    """Return all valid H3 `17·m` cut frames that can split `specs[index]` with `overlap_frames` overlap."""
    if not (0 <= index < len(specs)):
        raise H3Error(f"Window index {index + 1} is out of range.")
    ov_frames = extend.parse_overlap_frames(overlap_frames)
    ov_lat = extend.overlap_latent_t(ov_frames)
    a = int(specs[index]["start_lat"])
    b = int(specs[index]["end_lat"])

    c_min = a + _PERIOD
    if index > 0:
        prev_end = int(specs[index - 1]["end_lat"])
        min_past_prev = ((prev_end - ov_lat) // _PERIOD + 1) * _PERIOD
        c_min = max(c_min, min_past_prev)

    c_max = b - ov_lat - _PERIOD
    if index + 1 < len(specs):
        next_start = int(specs[index + 1]["start_lat"])
        c_max = min(c_max, ((next_start - 1) // _PERIOD) * _PERIOD)

    if c_min > c_max:
        return []
    return [(c // _PERIOD) * _STRIDE for c in range(c_min, c_max + 1, _PERIOD)]


def split_window_spec(
    specs: list[dict],
    index: int,
    cut_frame: int,
    overlap_frames: int = extend.DEFAULT_OVERLAP_FRAMES,
) -> list[dict]:
    """Split `specs[index]` at `cut_frame` into two overlapping H3-aligned windows."""
    ov_frames = extend.parse_overlap_frames(overlap_frames)
    ov_lat = extend.overlap_latent_t(ov_frames)
    if not (0 <= index < len(specs)):
        raise H3Error(f"Window index {index + 1} is out of range.")
    cut = int(cut_frame)
    allowed = valid_split_frames(specs, index, ov_frames)
    if cut not in allowed:
        raise H3Error(f"Frame {cut} is not a valid split point for window {index + 1} with {ov_frames}f overlap.")
    c_lat = (cut // _STRIDE) * _PERIOD
    cur = specs[index]
    a = int(cur["start_lat"])
    b = int(cur["end_lat"])
    cur_prompt = str(cur.get("prompt") or "")
    cur_seed = int(cur.get("seed", 0) or 0)
    left = extend.window_spec_entry(
        a,
        c_lat + ov_lat,
        overlap_frames=int(cur.get("overlap_frames", 0)),
        prompt=cur_prompt,
        seed=cur_seed,
    )
    right = extend.window_spec_entry(
        c_lat,
        b,
        overlap_frames=ov_frames,
        prompt=cur_prompt,
        seed=cur_seed,
    )
    updated = [dict(s) for s in specs[:index]] + [left, right] + [dict(s) for s in specs[index + 1 :]]
    return validate_window_specs(updated, total_lat=int(specs[-1]["end_lat"]))


def merge_window_with_next(specs: list[dict], index: int) -> list[dict]:
    """Merge `specs[index]` with `specs[index + 1]`, keeping window `index`'s prompt and seed."""
    if not (0 <= index < len(specs) - 1):
        raise H3Error("Select a window that has a following window to merge with.")
    cur = specs[index]
    nxt = specs[index + 1]
    merged = extend.window_spec_entry(
        int(cur["start_lat"]),
        int(nxt["end_lat"]),
        overlap_frames=int(cur.get("overlap_frames", 0)),
        prompt=str(cur.get("prompt") or ""),
        seed=int(cur.get("seed", 0) or 0),
    )
    updated = [dict(s) for s in specs[:index]] + [merged] + [dict(s) for s in specs[index + 2 :]]
    return validate_window_specs(updated, total_lat=int(specs[-1]["end_lat"]))


def _is_safe_in_place_target(ckpt: Path, allowed_roots) -> bool:
    """True only when `ckpt` is not a Gradio temp file and sits inside `allowed_roots` (when specified)."""
    if extend._is_gradio_temp_path(str(ckpt)):
        return False
    try:
        ckpt_resolved = ckpt.resolve()
    except (OSError, ValueError):
        return False
    roots = [r for r in (allowed_roots or ()) if r]
    if not roots:
        return True
    for root in roots:
        try:
            if ckpt_resolved.is_relative_to(Path(root).resolve()):
                return True
        except (OSError, ValueError):
            continue
    return False


def _unique_edited_path(out_dir: Path, stem: str, suffix: str) -> Path:
    idx = 1
    while True:
        cur = f"{stem}_edited" if idx == 1 else f"{stem}_edited_{idx}"
        candidate = out_dir / f"{cur}{suffix}"
        if not candidate.exists():
            return candidate
        idx += 1


def save_edited_checkpoint(
    path_or_file,
    window_specs: list[dict],
    *,
    in_place: bool = False,
    allowed_roots=(),
    output_dir: str | Path | None = None,
    relative_paths: bool | None = None,
    clip_name: str | None = None,
) -> tuple[str, bool]:
    """Save edited `window_specs` atomically, preserving exact video/audio latents.

    Returns `(saved_path, overwrote_in_place)`. If `in_place=True` targets a Gradio temp upload or a path
    outside `allowed_roots`, falls back cleanly to saving an `_edited` copy without modifying the source file.
    """
    raw = extend.extract_file_path(path_or_file)
    if not raw:
        raise H3Error("Select a .h3cont.safetensors or .h3full.safetensors file to edit.")
    ckpt = Path(raw)
    state = extend.load_checkpoint(ckpt)
    total_lat = int(state.video_latent.shape[2])
    validated = validate_window_specs(window_specs, total_lat)
    top_seed = int(validated[0]["seed"])

    can_overwrite = bool(in_place) and _is_safe_in_place_target(ckpt, allowed_roots)
    if can_overwrite:
        target = ckpt.resolve()
        stored_prev = state.previous_video
        overwrote = True
    else:
        prev_video, _note = extend.resolve_previous_video(state, allowed_roots=allowed_roots)
        if prev_video is None:
            prev_video = extend.sibling_video_for(ckpt)
        out_dir = extend._pick_trim_output_dir(ckpt, prev_video, output_dir, allowed_roots=allowed_roots)
        out_dir.mkdir(parents=True, exist_ok=True)
        suffix = extend.FULL_SUFFIX if state.is_full else extend.SUFFIX
        stem = extend._trim_base_stem(ckpt, prev_video, clip_name=clip_name)
        out_dir, stem = extend._apply_clip_name_to_dir_and_stem(out_dir, stem, clip_name, allowed_roots=allowed_roots)
        target = _unique_edited_path(out_dir, stem, suffix)
        use_relative = extend._default_relative_paths() if relative_paths is None else bool(relative_paths)
        if prev_video is not None and prev_video.is_file():
            stored_prev = extend.portable_video_path(
                prev_video,
                base_dir=target.parent,
                allowed_roots=allowed_roots,
                relative=use_relative,
            )
        else:
            stored_prev = state.previous_video
        overwrote = False

    saved_path = extend.save_checkpoint(
        target,
        state.video_latent,
        state.audio_latent,
        frames=state.frames,
        width=state.width,
        height=state.height,
        seed=top_seed,
        previous_video=stored_prev,
        window_index=state.window_index,
        total_frames=state.total_frames,
        is_full=state.is_full,
        window_specs=validated,
        direction=state.direction,
    )
    extend._record_recent_saved(saved_path, is_full=state.is_full)
    return saved_path, overwrote


def _snippet(text: str, max_chars: int, *, escape_pipes: bool = False) -> str:
    single = " ".join(str(text or "").split())
    if not single:
        return "(empty)"
    if len(single) > max_chars:
        single = single[: max_chars - 1].rstrip() + "…"
    if escape_pipes:
        single = single.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("|", "\\|")
    return single


def dirty_window_indices(current_specs: list[dict], disk_specs: list[dict]) -> set[int]:
    """Return 0-based indices of windows that differ from disk (all indices when chain length changed)."""
    cur = list(current_specs or ())
    orig = list(disk_specs or ())
    if len(cur) != len(orig):
        return set(range(len(cur)))
    return {idx for idx, (c, o) in enumerate(zip(cur, orig)) if c != o}


def format_window_choices(
    specs: list[dict],
    *,
    dirty_indices: set[int] | None = None,
) -> list[tuple[str, str]]:
    """Build Gradio Dropdown `(label, str_index)` choices for `specs`."""
    dirty_set = dirty_indices or set()
    choices: list[tuple[str, str]] = []
    for idx, spec in enumerate(specs or ()):
        sf, ef = window_frame_bounds(spec)
        ov = int(spec.get("overlap_frames", 0) or 0)
        ov_tag = f", {ov}f ov" if idx > 0 and ov > 0 else ""
        preview = _snippet(str(spec.get("prompt") or ""), _PROMPT_CHOICE_CHARS)
        mark = " ✏️" if idx in dirty_set else ""
        label = f"W{idx + 1}{mark} · {sf}–{ef}f ({sf / extend.FPS:.2f}–{ef / extend.FPS:.2f}s{ov_tag}) — {preview}"
        choices.append((label, str(idx)))
    return choices


def format_split_frame_choices(cut_frames: list[int]) -> list[tuple[str, str]]:
    """Build Gradio Dropdown `(label, str_frame)` choices for valid split frames."""
    return [(f"{int(f)}f ({int(f) / extend.FPS:.2f}s)", str(int(f))) for f in cut_frames or ()]


def format_window_table_md(
    summary: extend.CheckpointSummary,
    specs: list[dict],
    *,
    dirty: bool = False,
    selected_idx: int | None = None,
    dirty_indices: set[int] | None = None,
) -> str:
    """Format a privacy-safe markdown summary table of a checkpoint's windows (basename only)."""
    name = os.path.basename(str(summary.path))
    dur_s = summary.frames / extend.FPS
    count = len(specs or ())
    noun = "window" if count == 1 else "windows"
    dirty_set = dirty_indices or set()
    dirty_tag = " · *(unsaved edits)*" if dirty else ""
    lines = [
        f"**`{name}`** — {summary.width}×{summary.height}, **{summary.frames}f** ({dur_s:.2f}s), "
        f"**{count} {noun}**{dirty_tag}",
        "",
        "| Window | Frames | Time | Overlap | Seed | Prompt |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for idx, spec in enumerate(specs or ()):
        sf, ef = window_frame_bounds(spec)
        ov = int(spec.get("overlap_frames", 0) or 0)
        ov_txt = f"{ov}f" if idx > 0 and ov > 0 else "—"
        seed = int(spec.get("seed", 0) or 0)
        prompt_txt = _snippet(str(spec.get("prompt") or ""), _PROMPT_TABLE_CHARS, escape_pipes=True)
        mark = " ✏️" if idx in dirty_set else ""
        if selected_idx is not None and idx == selected_idx:
            win_cell = f"**▶ W{idx + 1}{mark}**"
            frames_cell = f"**{sf}–{ef}f**"
        else:
            win_cell = f"W{idx + 1}{mark}"
            frames_cell = f"{sf}–{ef}f"
        lines.append(
            f"| {win_cell} | {frames_cell} | {sf / extend.FPS:.2f}–{ef / extend.FPS:.2f}s | {ov_txt} | `{seed}` | {prompt_txt} |"
        )
    return "\n".join(lines)
