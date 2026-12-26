"""Thread-safe recent H3 latent tracker and path-validated picker helpers (no Gradio/Forge imports)."""

from __future__ import annotations

import ntpath
import os
import stat
import threading
from pathlib import Path

from . import extend
from .contracts import H3Error

_MAX_TRACKED = 64
_MAX_SCAN_DEPTH = 3
_MAX_SCAN_DIRS = 128
_MAX_SCAN_ENTRIES = 2000
UPLOAD_STAGING_DIRNAME = ".h3_spot_repair_uploads"

_LOCK = threading.Lock()
# Ordered newest-first: list of (resolved_path_str, is_full)
_RECENT: list[tuple[str, bool]] = []
_SELECT_NEXT: str | None = None


def _has_latent_suffix(name: str) -> bool:
    lower = name.lower()
    return lower.endswith(extend.SUFFIX.lower()) or lower.endswith(extend.FULL_SUFFIX.lower())


def _is_full_name(name: str) -> bool:
    return name.lower().endswith(extend.FULL_SUFFIX.lower())


def _safe_basename(raw: str) -> str:
    """Extract a basename safe for error messages without leaking host directories or usernames."""
    cleaned = str(raw or "").strip().replace("\\", "/")
    if not cleaned or "\x00" in cleaned or cleaned.endswith("/"):
        return "latent file"
    name = cleaned.split("/")[-1]
    if not name or name in (".", ".."):
        return "latent file"
    if ntpath.splitdrive(name)[0] or ":" in name:
        return "latent file"
    if "." not in name:
        return "latent file"
    return name


def _normalize_roots(allowed_roots) -> list[Path]:
    """Resolve and deduplicate configured allowed root directories."""
    if not allowed_roots:
        return []
    seen: set[Path] = set()
    roots: list[Path] = []
    for raw in allowed_roots:
        if raw in (None, ""):
            continue
        text = str(raw).strip()
        if not text or "\x00" in text:
            continue
        try:
            resolved = Path(text).resolve()
        except (OSError, ValueError, RuntimeError):
            continue
        if resolved not in seen:
            seen.add(resolved)
            roots.append(resolved)
    return roots


def record_saved(path: str | Path | None, *, is_full: bool = False) -> None:
    """Record a newly saved `.h3cont.safetensors` or `.h3full.safetensors` path (newest-first)."""
    if path in (None, ""):
        return
    text = str(path).strip()
    if not text or "\x00" in text:
        return
    norm = text.replace("/", "\\")
    if os.name != "nt" and (ntpath.splitdrive(norm)[0] or text.startswith("\\")):
        return
    if not _has_latent_suffix(Path(text).name):
        return
    try:
        resolved = str(Path(text).resolve(strict=False))
    except (OSError, ValueError, RuntimeError):
        return
    effective_full = bool(is_full) or _is_full_name(resolved)
    with _LOCK:
        _RECENT[:] = [item for item in _RECENT if item[0] != resolved]
        _RECENT.insert(0, (resolved, effective_full))
        if len(_RECENT) > _MAX_TRACKED:
            del _RECENT[_MAX_TRACKED:]


def latest_saved(prefer_full: bool = True) -> str | None:
    """Return the most recently recorded latent path, preferring `.h3full` when `prefer_full` is True."""
    with _LOCK:
        if not _RECENT:
            return None
        if prefer_full:
            for path_str, is_full in _RECENT:
                if is_full:
                    return path_str
        return _RECENT[0][0]


def request_select_next(path: str | Path | None) -> None:
    """Request that the next `ui_quick_route.refresh_choices()` auto-select `path`."""
    global _SELECT_NEXT
    if path in (None, ""):
        return
    text = str(path).strip()
    if not text or "\x00" in text:
        return
    try:
        resolved = str(Path(text).resolve(strict=False))
    except (OSError, ValueError, RuntimeError):
        return
    with _LOCK:
        _SELECT_NEXT = resolved


def pop_select_next() -> str | None:
    """Return and clear any pending auto-select path requested via `request_select_next()`."""
    global _SELECT_NEXT
    with _LOCK:
        val = _SELECT_NEXT
        _SELECT_NEXT = None
        return val


def clear_recent() -> None:
    """Clear the in-memory recent latent tracker (intended for tests)."""
    global _SELECT_NEXT
    with _LOCK:
        _RECENT.clear()
        _SELECT_NEXT = None


def resolve_recent_latent(path_str: str | Path | None, allowed_roots) -> str:
    """Validate and resolve a recent latent path strictly inside `allowed_roots`.

    Raises `H3Error` with a privacy-safe message (basename only, never echoing host paths).
    """
    if path_str in (None, ""):
        raise H3Error("No latent file selected.")
    text = str(path_str).strip()
    if not text:
        raise H3Error("No latent file selected.")
    if "\x00" in text:
        raise H3Error("Invalid latent file path.")

    label = _safe_basename(text)
    norm = text.replace("/", "\\")

    if norm.startswith("\\\\"):
        raise H3Error(f"Latent path is not allowed: {label}.")
    if os.name != "nt" and (ntpath.splitdrive(norm)[0] or text.startswith("\\")):
        raise H3Error(f"Latent path is not allowed: {label}.")
    if any(part == ".." for part in norm.split("\\")):
        raise H3Error(f"Path traversal blocked for {label}.")

    if not _has_latent_suffix(label):
        raise H3Error(f"Unsupported latent file type: {label}.")

    roots = _normalize_roots(allowed_roots)
    if not roots:
        raise H3Error("No allowed video directories are configured.")

    candidate = Path(text)
    if not candidate.is_absolute():
        raise H3Error(f"Invalid latent path: {label}.")

    try:
        resolved = candidate.resolve(strict=True)
    except (FileNotFoundError, OSError, ValueError, RuntimeError):
        raise H3Error(f"Latent file not found: {label}.") from None

    try:
        st = resolved.stat()
    except OSError:
        raise H3Error(f"Latent file not accessible: {label}.") from None
    if not stat.S_ISREG(st.st_mode):
        raise H3Error(f"Latent path is not a regular file: {label}.")

    if not _has_latent_suffix(resolved.name):
        raise H3Error(f"Unsupported latent file type: {label}.")

    if not any(resolved.is_relative_to(root) for root in roots):
        raise H3Error(f"Latent file is outside allowed video directories: {label}.")

    return str(resolved)


def format_latent_label(path: str | Path) -> str:
    """Format a privacy-safe dropdown label strictly from basename and safetensors header metadata."""
    target = Path(path)
    name = target.name
    try:
        summary = extend.inspect_checkpoint(target)
        kind = "full" if summary.is_full else "cont"
        return f"{name} ({kind} · {summary.frames}f · {summary.width}x{summary.height})"
    except Exception:
        return name


def _scan_root_latents(roots: list[Path]) -> list[tuple[float, str]]:
    """Bounded non-symlink-following scan of `roots` for `.h3cont`/`.h3full` files."""
    found: dict[str, float] = {}
    dirs_visited = 0
    entries_visited = 0
    seen_dirs: set[Path] = set()

    for root in roots:
        if not root.is_dir():
            continue
        stack: list[tuple[Path, int]] = [(root, 0)]
        while stack and dirs_visited < _MAX_SCAN_DIRS and entries_visited < _MAX_SCAN_ENTRIES:
            current_dir, depth = stack.pop()
            if current_dir in seen_dirs:
                continue
            seen_dirs.add(current_dir)
            dirs_visited += 1
            try:
                with os.scandir(current_dir) as it:
                    for entry in it:
                        entries_visited += 1
                        if entries_visited > _MAX_SCAN_ENTRIES:
                            break
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                if entry.name == UPLOAD_STAGING_DIRNAME:
                                    continue
                                if depth < _MAX_SCAN_DEPTH:
                                    stack.append((Path(entry.path), depth + 1))
                                continue
                            if not _has_latent_suffix(entry.name):
                                continue
                            if not entry.is_file(follow_symlinks=False):
                                continue
                            resolved = resolve_recent_latent(entry.path, roots)
                            mtime = entry.stat(follow_symlinks=False).st_mtime
                        except (OSError, H3Error):
                            continue
                        prev = found.get(resolved)
                        if prev is None or mtime > prev:
                            found[resolved] = mtime
            except OSError:
                continue
    return [(mtime, path_str) for path_str, mtime in found.items()]


def list_recent_latents(allowed_roots, *, limit: int = 50) -> list[tuple[str, str]]:
    """Return newest-first `(privacy_safe_label, resolved_path)` choices for recent H3 latents."""
    cap = max(0, int(limit))
    if cap == 0:
        return []
    roots = _normalize_roots(allowed_roots)
    if not roots:
        return []

    by_path: dict[str, float] = {}
    for mtime, path_str in _scan_root_latents(roots):
        by_path[path_str] = mtime

    with _LOCK:
        tracked = list(_RECENT)
    for path_str, _is_full in tracked:
        try:
            resolved = resolve_recent_latent(path_str, roots)
            mtime = Path(resolved).stat().st_mtime
        except (OSError, H3Error):
            continue
        prev = by_path.get(resolved)
        if prev is None or mtime > prev:
            by_path[resolved] = mtime

    ordered = sorted(by_path.items(), key=lambda item: (-item[1], Path(item[0]).name.lower()))
    return [(format_latent_label(path_str), path_str) for path_str, _mtime in ordered[:cap]]
