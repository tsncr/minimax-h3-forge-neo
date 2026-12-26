"""Thread-safe clip naming/subfolder tags, strict path sanitizer, and bundle-safe atomic latent rename."""

from __future__ import annotations

import json
import ntpath
import os
import re
import secrets
import threading
from pathlib import Path

from . import extend, recent_latents, video_save
from .contracts import H3Error

MAX_SUBFOLDER_DEPTH = 3
MAX_SEGMENT_LEN = 48
MAX_STEM_LEN = 80

_LOCK = threading.Lock()
_CLIP_NAMES: dict[str, str] = {}

_UNSAFE_CHARS_RE = re.compile(r'[<>:"|?*\x00-\x1f\x7f]+')
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_SEP_SPLIT_RE = re.compile(r"[/\\]")
_WIN_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_BUNDLE_EXTENSIONS: tuple[str, ...] = (*extend.ALL_LATENT_SUFFIXES, ".mp4", ".json")
_LATENT_EXTS_LOWER = frozenset(s.lower() for s in extend.ALL_LATENT_SUFFIXES)


def _norm_tab(tab: str | None) -> str:
    val = str(tab or "txt2img").strip().lower()
    return val if val else "txt2img"


def _check_reserved_name(segment: str) -> None:
    base = segment.split(".", 1)[0].strip().upper()
    if base in _WIN_RESERVED_NAMES:
        raise H3Error(f"Clip name cannot use reserved name '{base}'.")


def _clean_segment(raw_segment: str, *, max_len: int, kind: str) -> str:
    seg = raw_segment.strip()
    if not seg:
        raise H3Error(f"Clip name contains an empty {kind}.")
    if seg in (".", ".."):
        raise H3Error(f"Clip name cannot contain '{seg}'.")
    if _DRIVE_PREFIX_RE.match(seg):
        raise H3Error("Clip name cannot include a drive letter.")

    cleaned = _UNSAFE_CHARS_RE.sub("_", seg)
    cleaned = cleaned.strip(". ")
    if not cleaned:
        raise H3Error(f"Clip name {kind} cannot be empty or contain only dots/spaces.")
    if cleaned in (".", ".."):
        raise H3Error(f"Clip name cannot contain '{cleaned}'.")
    _check_reserved_name(cleaned)

    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip(". ")
        if not cleaned or cleaned in (".", ".."):
            raise H3Error(f"Clip name {kind} is invalid.")
        _check_reserved_name(cleaned)
    return cleaned


def sanitize_clip_name(raw: str | None) -> tuple[tuple[str, ...], str]:
    """Sanitize an optional clip name or `'folder/name'` into `(subfolder_segments, safe_stem)`.

    Returns `((), "")` when `raw` is empty or whitespace-only.
    Raises `H3Error` with a privacy-safe message on traversal, absolute/UNC/drive paths,
    null bytes, Windows reserved device names, excessive nesting depth, or empty segments.
    """
    if raw is None:
        return (), ""
    text = str(raw)
    if "\x00" in text:
        raise H3Error("Clip name contains an invalid null byte.")
    text = text.strip()
    if not text:
        return (), ""

    if text.startswith("\\\\") or text.startswith("//"):
        raise H3Error("Clip name cannot be a network/UNC path.")
    if text.startswith("/") or text.startswith("\\"):
        raise H3Error("Clip name cannot start with a slash.")
    if _DRIVE_PREFIX_RE.match(text) or ntpath.splitdrive(text.replace("/", "\\"))[0]:
        raise H3Error("Clip name cannot include a drive letter.")
    if text.endswith("/") or text.endswith("\\"):
        raise H3Error("Clip name must end with a file name, not a slash.")

    parts = _SEP_SPLIT_RE.split(text)
    if any(p == "" for p in parts):
        raise H3Error("Clip name contains an empty path segment.")

    raw_folders = parts[:-1]
    raw_stem = parts[-1]
    if len(raw_folders) > MAX_SUBFOLDER_DEPTH:
        raise H3Error(f"Clip name subfolder depth cannot exceed {MAX_SUBFOLDER_DEPTH}.")

    subfolders = tuple(
        _clean_segment(seg, max_len=MAX_SEGMENT_LEN, kind="folder segment") for seg in raw_folders
    )
    safe_stem = _clean_segment(raw_stem, max_len=MAX_STEM_LEN, kind="name")
    return subfolders, safe_stem


def format_display_tag(raw: str | None) -> str:
    """Return normalized `'folder/stem'` or `'stem'` display tag (or `''` when empty)."""
    subfolders, stem = sanitize_clip_name(raw)
    if not stem:
        return ""
    if subfolders:
        return "/".join((*subfolders, stem))
    return stem


def set_clip_name(tab: str, raw_name: str | None) -> str:
    """Store the sanitized per-tab clip name tag; clears and returns `''` if empty or invalid."""
    key = _norm_tab(tab)
    try:
        tag = format_display_tag(raw_name)
    except H3Error:
        tag = ""
    with _LOCK:
        if tag:
            _CLIP_NAMES[key] = tag
        else:
            _CLIP_NAMES.pop(key, None)
    return tag


def get_clip_name(tab: str) -> str:
    """Return the active per-tab clip name tag (or `''` when unset)."""
    key = _norm_tab(tab)
    with _LOCK:
        return _CLIP_NAMES.get(key, "")


def clear_clip_names() -> None:
    """Clear all stored per-tab clip names (intended for tests)."""
    with _LOCK:
        _CLIP_NAMES.clear()


def safe_subfolder_path(
    base_dir: Path,
    subfolders: tuple[str, ...],
    allowed_roots=(),
) -> Path | None:
    """Resolve `base_dir / Path(*subfolders)` rejecting symlinks and escapes from `base_dir`/`allowed_roots`."""
    if not subfolders:
        return base_dir
    try:
        base_resolved = base_dir.resolve()
    except (OSError, ValueError, RuntimeError):
        return None
    cur = base_resolved
    for seg in subfolders:
        if not seg or seg in (".", "..") or "/" in seg or "\\" in seg or "\x00" in seg:
            return None
        cur = cur / seg
        try:
            if cur.is_symlink():
                return None
        except OSError:
            return None
    try:
        dst_resolved = cur.resolve(strict=False)
    except (OSError, ValueError, RuntimeError):
        return None
    if not dst_resolved.is_relative_to(base_resolved):
        return None
    roots = recent_latents._normalize_roots(allowed_roots)
    if roots and not any(dst_resolved.is_relative_to(root) for root in roots):
        return None
    return dst_resolved


def _split_bundle_suffix(filename: str) -> tuple[str, str] | None:
    """Return `(file_stem, matched_extension)` if `filename` has an H3 bundle extension."""
    lower = filename.lower()
    for ext in _BUNDLE_EXTENSIONS:
        if lower.endswith(ext.lower()):
            return filename[: -len(ext)], filename[-len(ext) :]
    return None


def _resolve_latent_input(path_or_file, roots: list[Path]) -> str:
    from . import spot_repair_routes

    raw = extend.extract_file_path(path_or_file)
    if not raw:
        raw = "" if path_or_file is None else str(path_or_file).strip()
    return spot_repair_routes._resolve_path_or_token(raw, roots, allow_empty_latest=False)


def _discover_bundle_files(primary: Path) -> list[tuple[Path, str, str]]:
    """Find all regular, non-symlink bundle files in `primary.parent` sharing `_clip_base_stem(primary)`.

    Returns list of `(path, mid_tag, ext)` tuples sorted deterministically with `primary` first.
    """
    src_dir = primary.parent
    old_base_stem = video_save._clip_base_stem(primary)
    primary_resolved = primary.resolve()
    items: list[tuple[Path, str, str]] = []
    seen: set[Path] = set()

    try:
        with os.scandir(src_dir) as it:
            for entry in it:
                try:
                    if not entry.is_file(follow_symlinks=False):
                        continue
                except OSError:
                    continue
                split = _split_bundle_suffix(entry.name)
                if split is None:
                    continue
                file_stem, ext = split
                entry_path = Path(entry.path)
                if video_save._clip_base_stem(entry_path) != old_base_stem:
                    continue
                if not file_stem.startswith(old_base_stem):
                    continue
                mid_tag = file_stem[len(old_base_stem) :]
                resolved = entry_path.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                items.append((resolved, mid_tag, ext))
    except OSError:
        raise H3Error("Could not inspect bundle directory.") from None

    if primary_resolved not in seen:
        split = _split_bundle_suffix(primary_resolved.name)
        if split is None:
            raise H3Error("Unsupported latent file type.")
        file_stem, ext = split
        mid_tag = file_stem[len(old_base_stem) :] if file_stem.startswith(old_base_stem) else ""
        items.append((primary_resolved, mid_tag, ext))

    items.sort(key=lambda item: (0 if item[0] == primary_resolved else 1, item[0].name.lower()))
    return items


def _remap_video_pointer(
    raw_value,
    *,
    src_dir: Path,
    new_dir: Path,
    old_mp4_by_resolved: dict[Path, Path],
    old_mp4_by_name: dict[str, Path],
    roots: list[Path],
    relative: bool,
):
    if not isinstance(raw_value, str):
        return raw_value
    text = raw_value.strip()
    if not text or "\x00" in text:
        return raw_value

    norm_slashes = text.replace("\\", "/")
    matched_new: Path | None = None

    if Path(text).is_absolute():
        try:
            cand = Path(text).resolve(strict=False)
            matched_new = old_mp4_by_resolved.get(cand)
        except (OSError, ValueError, RuntimeError):
            matched_new = None
    else:
        if norm_slashes.replace("/", "\\").startswith("\\\\"):
            return raw_value
        candidates: list[Path] = []
        try:
            candidates.append((src_dir / norm_slashes).resolve(strict=False))
            candidates.append((src_dir.parent / norm_slashes).resolve(strict=False))
        except (OSError, ValueError, RuntimeError):
            pass
        for root in roots:
            try:
                candidates.append((root / norm_slashes).resolve(strict=False))
            except (OSError, ValueError, RuntimeError):
                continue
        for cand in candidates:
            if cand in old_mp4_by_resolved:
                matched_new = old_mp4_by_resolved[cand]
                break
        if matched_new is None and "/" not in norm_slashes:
            matched_new = old_mp4_by_name.get(norm_slashes.lower())

    if matched_new is not None:
        return extend.portable_video_path(
            matched_new,
            base_dir=new_dir,
            allowed_roots=roots,
            relative=relative,
        )

    if new_dir != src_dir and not Path(text).is_absolute():
        win_norm = text.replace("/", "\\")
        if not ntpath.splitdrive(win_norm)[0] and not win_norm.startswith("\\"):
            if ".." not in [seg for seg in norm_slashes.split("/") if seg]:
                for base in (src_dir, *roots):
                    try:
                        resolved_ext = (base / norm_slashes).resolve(strict=True)
                    except (OSError, ValueError, RuntimeError):
                        continue
                    if resolved_ext.is_file() and any(resolved_ext.is_relative_to(r) for r in roots):
                        return extend.portable_video_path(
                            resolved_ext,
                            base_dir=new_dir,
                            allowed_roots=roots,
                            relative=relative,
                        )
    return raw_value


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        video_save.unlink_quiet(tmp)
        raise


def _rewrite_json_pointers(
    path: Path,
    *,
    src_dir: Path,
    old_mp4_by_resolved: dict[Path, Path],
    old_mp4_by_name: dict[str, Path],
    roots: list[Path],
    relative: bool,
) -> None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return
    if not isinstance(data, dict):
        return
    changed = False
    for key in ("previous_video", "end_video"):
        if key not in data:
            continue
        old_val = data[key]
        new_val = _remap_video_pointer(
            old_val,
            src_dir=src_dir,
            new_dir=path.parent,
            old_mp4_by_resolved=old_mp4_by_resolved,
            old_mp4_by_name=old_mp4_by_name,
            roots=roots,
            relative=relative,
        )
        if new_val != old_val:
            data[key] = new_val
            changed = True
    if changed:
        _atomic_write_text(path, json.dumps(data, indent=2))


def _rewrite_safetensors_pointers(
    path: Path,
    *,
    src_dir: Path,
    old_mp4_by_resolved: dict[Path, Path],
    old_mp4_by_name: dict[str, Path],
    roots: list[Path],
    relative: bool,
) -> None:
    try:
        from safetensors import safe_open
        from safetensors.torch import save_file
    except Exception:
        return

    try:
        with safe_open(str(path), framework="pt", device="cpu") as reader:
            meta = dict(reader.metadata() or {})
            updated_meta = dict(meta)
            changed = False
            for key in ("previous_video", "end_video"):
                if key not in meta:
                    continue
                old_val = meta[key]
                new_val = _remap_video_pointer(
                    old_val,
                    src_dir=src_dir,
                    new_dir=path.parent,
                    old_mp4_by_resolved=old_mp4_by_resolved,
                    old_mp4_by_name=old_mp4_by_name,
                    roots=roots,
                    relative=relative,
                )
                if new_val != old_val:
                    updated_meta[key] = str(new_val)
                    changed = True
            if not changed:
                return
            tensors = {k: reader.get_tensor(k) for k in reader.keys()}
    except Exception:
        return

    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        save_file(tensors, str(tmp), metadata=updated_meta)
        os.replace(tmp, path)
    except BaseException:
        video_save.unlink_quiet(tmp)
        raise


def _cleanup_empty_dirs(created_dirs: list[Path]) -> None:
    for d in reversed(created_dirs):
        try:
            d.rmdir()
        except OSError:
            break


def rename_latent_bundle(path_or_file, new_name: str, *, allowed_roots) -> dict:
    """Atomically rename a latent checkpoint and all linked companions in the same directory.

    Validates `path_or_file` strictly inside `allowed_roots` (accepting resolved paths,
    Gradio 4 dropdown display labels, or safe bare basenames via `spot_repair_routes`),
    refuses collisions before renaming any file, rolls back on mid-rename `OSError`,
    rewrites internal `previous_video`/`end_video` metadata preserving `h3_relative_paths`,
    and updates/auto-selects the renamed primary latent in `recent_latents`.
    """
    roots = recent_latents._normalize_roots(allowed_roots)
    if not roots:
        raise H3Error("No allowed video directories are configured.")

    subfolders, safe_stem = sanitize_clip_name(new_name)
    if not safe_stem:
        raise H3Error("Enter a clip name to rename.")

    resolved_primary = Path(_resolve_latent_input(path_or_file, roots))
    src_dir = resolved_primary.parent
    dst_dir = safe_subfolder_path(src_dir, subfolders, roots)
    if dst_dir is None:
        raise H3Error("Target subfolder is not allowed.")

    bundle = _discover_bundle_files(resolved_primary)
    moves: list[tuple[Path, Path, str]] = []
    seen_targets: set[str] = set()
    for src, mid_tag, ext in bundle:
        dst = dst_dir / f"{safe_stem}{mid_tag}{ext}"
        norm_dst = os.path.normcase(str(dst))
        if norm_dst in seen_targets:
            raise H3Error(f"Duplicate target filename in bundle: {dst.name}.")
        seen_targets.add(norm_dst)
        moves.append((src, dst, ext))

    primary_dst = moves[0][1]
    is_full = recent_latents._is_full_name(primary_dst.name)
    display_tag = "/".join((*subfolders, safe_stem)) if subfolders else safe_stem

    # Detect pure no-op rename.
    if all(os.path.normcase(str(src)) == os.path.normcase(str(dst)) and src.name == dst.name for src, dst, _ in moves):
        recent_latents.record_saved(primary_dst, is_full=is_full)
        recent_latents.request_select_next(primary_dst)
        return {
            "old_name": resolved_primary.name,
            "new_name": display_tag,
            "renamed_count": 0,
            "new_path": str(primary_dst),
        }

    # Check ALL target collisions before touching a single file.
    for src, dst, _ext in moves:
        same_path = os.path.normcase(str(src)) == os.path.normcase(str(dst))
        if not same_path and (dst.exists() or dst.is_symlink()):
            raise H3Error(f"Target file already exists: {dst.name}.")

    # Create missing subfolder(s) only after validation and collision checks pass.
    created_dirs: list[Path] = []
    if subfolders:
        cur = src_dir.resolve()
        for seg in subfolders:
            cur = cur / seg
            if cur.is_symlink():
                _cleanup_empty_dirs(created_dirs)
                raise H3Error("Target subfolder is not allowed.")
            if not cur.exists():
                try:
                    cur.mkdir()
                except OSError:
                    _cleanup_empty_dirs(created_dirs)
                    raise H3Error(f"Could not create subfolder '{seg}'.") from None
                created_dirs.append(cur)
        try:
            verified_dst = dst_dir.resolve(strict=True)
        except OSError:
            _cleanup_empty_dirs(created_dirs)
            raise H3Error("Target subfolder is not accessible.") from None
        if not verified_dst.is_dir() or not any(verified_dst.is_relative_to(r) for r in roots):
            _cleanup_empty_dirs(created_dirs)
            raise H3Error("Target subfolder is not allowed.")
        dst_dir = verified_dst

    moved: list[tuple[Path, Path]] = []
    try:
        for src, dst, _ext in moves:
            if src == dst:
                continue
            os.rename(src, dst)
            moved.append((src, dst))
    except OSError:
        for old_p, new_p in reversed(moved):
            try:
                os.rename(new_p, old_p)
            except OSError:
                pass
        _cleanup_empty_dirs(created_dirs)
        failed_name = moves[len(moved)][0].name if len(moved) < len(moves) else resolved_primary.name
        raise H3Error(f"Failed to rename {failed_name}.") from None

    # Rewrite internal video pointers inside renamed sidecars and checkpoints.
    old_mp4_by_resolved: dict[Path, Path] = {}
    old_mp4_by_name: dict[str, Path] = {}
    for src, dst, ext in moves:
        if ext.lower() == ".mp4":
            old_mp4_by_resolved[src.resolve(strict=False)] = dst
            old_mp4_by_name[src.name.lower()] = dst

    use_relative = extend._default_relative_paths()
    for _src, dst, ext in moves:
        ext_lower = ext.lower()
        if ext_lower == ".json":
            _rewrite_json_pointers(
                dst,
                src_dir=src_dir,
                old_mp4_by_resolved=old_mp4_by_resolved,
                old_mp4_by_name=old_mp4_by_name,
                roots=roots,
                relative=use_relative,
            )
        elif ext_lower in _LATENT_EXTS_LOWER:
            _rewrite_safetensors_pointers(
                dst,
                src_dir=src_dir,
                old_mp4_by_resolved=old_mp4_by_resolved,
                old_mp4_by_name=old_mp4_by_name,
                roots=roots,
                relative=use_relative,
            )

    recent_latents.record_saved(primary_dst, is_full=is_full)
    recent_latents.request_select_next(primary_dst)
    return {
        "old_name": resolved_primary.name,
        "new_name": display_tag,
        "renamed_count": len(moved),
        "new_path": str(primary_dst),
    }
