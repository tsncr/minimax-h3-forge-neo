"""H3 video output directories, path safety, manual Save/Zip, and UI save hooks."""

import functools
import json
import ntpath
import os
import secrets
import shutil
import types
from pathlib import Path
from zipfile import ZipFile

from . import extend
from .contracts import H3Error

portable_video_path = extend.portable_video_path


def unlink_quiet(*paths: Path | None) -> None:
    """Remove temporary files best-effort without masking primary errors."""
    for path in paths:
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


def is_img2img(p) -> bool:
    from .run_state import get_run_state
    state = get_run_state(p)
    if state is not None and (state.is_img2img or state.request is not None):
        return bool(state.is_img2img)
    try:
        from modules import processing
        cls = getattr(processing, "StableDiffusionProcessingImg2Img", None)
        if isinstance(cls, type):
            return isinstance(p, cls)
    except Exception:
        pass
    return bool(getattr(p, "init_images", None))


def video_output_dirs(opts) -> tuple[Path, Path, Path]:
    """Return (txt2img_dir, img2img_dir, manual_save_dir) derived from opts.outdir_videos."""
    raw = str(getattr(opts, "outdir_videos", "") or "").strip() or "outputs/videos"
    manual_dir = Path(raw)
    base = manual_dir.parent if manual_dir.name.lower() == "videos" else manual_dir
    return base / "txt2img-videos", base / "img2img-videos", manual_dir


def allowed_video_roots(opts, *extra) -> list[Path]:
    """Return all configured H3 video output directories for safe cross-tab lookup and manual saving."""
    candidates: list[Path] = list(video_output_dirs(opts))
    outdir_samples = getattr(opts, "outdir_samples", "")
    if outdir_samples:
        candidates.append(Path(outdir_samples))
    for item in extra:
        if item:
            candidates.append(Path(item))
    seen: set[Path] = set()
    unique: list[Path] = []
    for root in candidates:
        try:
            resolved = root.resolve()
        except (OSError, ValueError):
            continue
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def _video_sidecar_suffix(path: Path) -> str:
    lower = path.name.lower()
    for suffix in extend.ALL_LATENT_SUFFIXES:
        if lower.endswith(suffix.lower()):
            return suffix
    return path.suffix.lower()


def _clip_base_stem(path: Path) -> str:
    name = path.name
    lower_name = name.lower()
    stem = path.stem
    for suffix in extend.ALL_LATENT_SUFFIXES:
        if lower_name.endswith(suffix.lower()):
            stem = name[: -len(suffix)]
            break
    while True:
        lower = stem.lower()
        if lower.endswith("-upscaled"):
            stem = stem[: -len("-upscaled")]
        elif lower.endswith("-stitched"):
            stem = stem[: -len("-stitched")]
        elif lower.endswith("-loop"):
            stem = stem[: -len("-loop")]
        else:
            return stem


def safe_subfolder(root: Path, raw_subfolder: str) -> Path | None:
    """Resolve a relative subfolder under root, rejecting UNC, drive, absolute, null-byte, or '..' paths first."""
    subfolder = str(raw_subfolder or "").lstrip(" ").rstrip("\\ /")
    if not subfolder or "\x00" in subfolder:
        return None
    normalized = subfolder.replace("/", "\\")
    if normalized.startswith("\\") or ntpath.splitdrive(normalized)[0] or Path(subfolder).is_absolute():
        return None
    if any(part == ".." for part in normalized.split("\\")):
        return None
    try:
        candidate = (root / subfolder).resolve()
        root_resolved = root.resolve()
    except (OSError, ValueError):
        return None
    if not candidate.is_relative_to(root_resolved):
        return None
    return candidate


def _validate_h3_save_path(raw: str, allowed_roots: list[Path], *, allowed_suffixes: tuple[str, ...]) -> Path | None:
    text = str(raw or "").strip()
    if not text or "\x00" in text or text.replace("/", "\\").startswith("\\\\"):
        return None
    try:
        resolved = Path(text).resolve(strict=True)
    except (OSError, ValueError):
        return None
    if not resolved.is_file():
        return None
    if _video_sidecar_suffix(resolved).lower() not in allowed_suffixes:
        return None
    if not any(resolved.is_relative_to(root) for root in allowed_roots):
        return None
    return resolved


def _collect_save_sources(primary: Path, raw_files, allowed_roots: list[Path]) -> list[Path]:
    primary_base = _clip_base_stem(primary)
    sources: list[Path] = [primary]
    seen_sources: set[Path] = {primary}
    seen_suffixes: set[str] = {".mp4"}
    if not isinstance(raw_files, (list, tuple)):
        return sources
    for item in raw_files:
        resolved = _validate_h3_save_path(
            item, allowed_roots, allowed_suffixes=(".json", *(s.lower() for s in extend.ALL_LATENT_SUFFIXES))
        )
        if resolved is None or resolved in seen_sources:
            continue
        if resolved.parent != primary.parent or _clip_base_stem(resolved) != primary_base:
            continue
        sfx = _video_sidecar_suffix(resolved).lower()
        if sfx in seen_suffixes:
            continue
        seen_sources.add(resolved)
        seen_suffixes.add(sfx)
        sources.append(resolved)
    return sources


def _resolve_manual_save_dir(opts, data: dict, dest_root: Path) -> Path:
    if not getattr(opts, "use_save_to_dirs_for_ui", False):
        return dest_root
    try:
        from modules import images
        p_stub = types.SimpleNamespace(**data)
        namegen = images.FilenameGenerator(p_stub, data.get("seed", 0), data.get("prompt", ""), image=None)
        raw_sub = namegen.apply(getattr(opts, "directories_filename_pattern", "") or "[prompt_words]")
        safe_dir = safe_subfolder(dest_root, raw_sub)
        if safe_dir is not None:
            return safe_dir
    except Exception:
        pass
    return dest_root


def _next_free_save_stem(dest_dir: Path, base_stem: str, do_make_zip: bool) -> str | None:
    collision_suffixes = (".mp4", ".json", *extend.ALL_LATENT_SUFFIXES)
    for n in range(501):
        candidate_stem = base_stem if n == 0 else f"{base_stem}-{n}"
        zip_clash = do_make_zip and (dest_dir / f"{candidate_stem}.zip").exists()
        if not zip_clash and not any((dest_dir / f"{candidate_stem}{sfx}").exists() for sfx in collision_suffixes):
            return candidate_stem
    return None


def save_h3_video_files(data: dict, *, do_make_zip: bool = False):
    """Copy an H3 MP4 and its .json/.h3cont/.h3full.safetensors sidecars into the manual save folder (outdir_videos).

    Matches Forge Neo's manual Save for images (ui_common.save_files), which always writes to outdir_save
    rather than outdir_samples.
    """
    import gradio as gr
    from modules import shared
    from modules.ui_common import plaintext_to_html

    opts = shared.opts
    allowed_roots = allowed_video_roots(opts)
    primary = _validate_h3_save_path(data.get("h3_video_path", ""), allowed_roots, allowed_suffixes=(".mp4",))
    if primary is None:
        return gr.update(value=[], visible=False), plaintext_to_html("H3 video not found to save.")

    sources = _collect_save_sources(primary, data.get("h3_saved_files"), allowed_roots)
    _, _, dest_root = video_output_dirs(opts)
    dest_dir = _resolve_manual_save_dir(opts, data, dest_root)
    dest_dir.mkdir(parents=True, exist_ok=True)

    dest_stem = _next_free_save_stem(dest_dir, primary.stem, do_make_zip)
    if dest_stem is None:
        return gr.update(value=[], visible=False), plaintext_to_html(f"No free file name in {dest_dir}.")

    dest_mp4 = (dest_dir / f"{dest_stem}.mp4").resolve()
    use_relative = bool(getattr(opts, "h3_relative_paths", True))
    fullfns: list[str] = []
    filenames: list[str] = []
    created: list[Path] = []
    tmp_zip: Path | None = None
    dest_root_resolved = dest_root.resolve()
    latent_suffixes = {s.lower() for s in extend.ALL_LATENT_SUFFIXES}
    try:
        for src in sources:
            sfx = _video_sidecar_suffix(src)
            if sfx.lower() in latent_suffixes:
                dest = (dest_dir / f"{dest_stem}{sfx}").resolve()
                try:
                    state = extend.load_checkpoint(src)
                    stored_prev = extend.portable_video_path(
                        dest_mp4,
                        base_dir=dest.parent,
                        allowed_roots=allowed_roots,
                        relative=use_relative,
                    )
                    extend.save_checkpoint(
                        dest, state.video_latent, state.audio_latent,
                        frames=state.frames, width=state.width, height=state.height,
                        seed=state.seed, previous_video=stored_prev,
                        window_index=state.window_index, total_frames=state.total_frames,
                        is_full=state.is_full, window_specs=state.window_specs,
                        direction=state.direction,
                    )
                except (H3Error, ValueError) as exc:
                    print(f"[MiniMax H3] copying continuation checkpoint unchanged ({exc})")
                    shutil.copy2(src, dest)
            else:
                dest = (dest_dir / f"{dest_stem}{sfx}").resolve()
                shutil.copy2(src, dest)
            created.append(dest)
            fullfns.append(str(dest))
            try:
                filenames.append(os.path.relpath(dest, dest_root_resolved))
            except ValueError:
                filenames.append(dest.name)

        if do_make_zip:
            zip_path = (dest_dir / f"{dest_stem}.zip").resolve()
            tmp_zip = zip_path.with_name(f".{zip_path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
            with ZipFile(tmp_zip, "w") as zip_file:
                for fullfn, arcname in zip(fullfns, filenames):
                    zip_file.write(fullfn, arcname=arcname)
            os.replace(tmp_zip, zip_path)
            tmp_zip = None
            created.append(zip_path)
            fullfns.insert(0, str(zip_path))
    except Exception as exc:
        unlink_quiet(tmp_zip, *created)
        return gr.update(value=[], visible=False), plaintext_to_html(f"Failed to save H3 video: {exc}")

    return gr.update(value=fullfns, visible=True), plaintext_to_html(f"Saved: {', '.join(filenames)}")


def wrap_processed_js(original):
    """Wrap Processed.js to include h3_video_path and h3_saved_files when set by _write_video."""
    if getattr(original, "_h3_wrapped", False):
        return original

    @functools.wraps(original)
    def js(self):
        result = original(self)
        video_path = getattr(self, "h3_video_path", None)
        if not video_path:
            return result
        try:
            payload = json.loads(result) if isinstance(result, str) else dict(result)
        except Exception:
            return result
        if not isinstance(payload, dict):
            return result
        payload["h3_video_path"] = str(video_path)
        payload["h3_saved_files"] = [str(item) for item in (getattr(self, "h3_saved_files", None) or [video_path])]
        return json.dumps(payload, default=lambda o: None) if isinstance(result, str) else payload

    js._h3_wrapped = True
    return js


def wrap_ui_save(original):
    """Wrap modules.ui_common.save_files so manual Save/Zip buttons copy H3 videos and sidecars."""
    if getattr(original, "_h3_wrapped", False):
        return original

    @functools.wraps(original)
    def save_files(js_data, images, do_make_zip, index):
        if not images and js_data:
            try:
                data = json.loads(js_data) if isinstance(js_data, str) else js_data
            except Exception:
                data = None
            if isinstance(data, dict) and str(data.get("h3_video_path") or "").strip():
                return save_h3_video_files(data, do_make_zip=bool(do_make_zip))
        return original(js_data, images, do_make_zip, index)

    save_files._h3_wrapped = True
    return save_files
