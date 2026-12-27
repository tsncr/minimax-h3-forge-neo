"""FastAPI routes for H3 Spot-Repair & Stretch Studio (opaque tokens, privacy-safe errors, idempotent setup)."""

import getpass
import hashlib
import io
import json
import math
import ntpath
import os
import re
import secrets
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from . import extend, recent_latents
from .contracts import FPS, H3Error

ROUTE_PREFIX = "/h3/spot_repair"
VALID_TABS = ("txt2img", "img2img")
VALID_MODES = ("repair", "audio_repair", "bridge_bg_lock", "controlnet")
VALID_TRACKING_MODES = ("static", "keyframes", "sam3")
VALID_FILMSTRIP_MODES = ("first", "second", "excise")

_MAX_PATH_TOKENS = 256
_MAX_KEYFRAMES = 256
_MAX_SINGLE_MASK_B64 = 4_000_000
_MAX_TOTAL_MASK_B64 = 32_000_000
_MAX_POINTS = 128
_MAX_TEXT_LEN = 512
_MAX_JSON_BODY_BYTES = 40_000_000
_MAX_UPLOAD_BYTES = 1024 * 1024 * 1024  # 1 GiB
_MAX_ERR_LEN = 240

_SAFE_UPLOAD_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
_DISPLAY_LABEL_SUFFIX_RE = re.compile(r"\s+\((?:full|cont)\b[^)]*\)$", re.IGNORECASE)
_EMPTY_PICKER_RE = re.compile(r"^no recent (?:h3 )?latents\b", re.IGNORECASE)

_TOKEN_LOCK = threading.Lock()
_PATH_TOKENS: OrderedDict[str, str] = OrderedDict()

_WIN_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s\"'<>|:,;()]*")
_UNC_PATH_RE = re.compile(r"\\\\[^\s\"'<>|:,;()]+")
_POSIX_ABS_RE = re.compile(
    r"(?<![A-Za-z0-9_])/(?i:home|users|tmp|var|opt|root|data|mnt|media|private|etc|usr|srv|workspaces|workspace|work|app|storage|volumes|run|scratch)(?:/[^\s\"'<>|:,;()]*|(?![A-Za-z0-9_-]))"
)
_GENERIC_POSIX_PATH_RE = re.compile(r"(?<![A-Za-z0-9_:])/(?:[^\s/\"'<>|:,;()]+/)+[^\s\"'<>|:,;()]*")
_BARE_HOME_RE = re.compile(r"^(?:[A-Za-z]:/users|/(?:home|users))/[^/]+$", re.IGNORECASE)
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


def _current_usernames() -> tuple[str, ...]:
    names: list[str] = []
    for candidate in (
        os.environ.get("USER"),
        os.environ.get("USERNAME"),
        os.environ.get("LOGNAME"),
    ):
        if candidate and len(candidate) >= 2:
            names.append(candidate)
    try:
        user = getpass.getuser()
        if user and len(user) >= 2:
            names.append(user)
    except Exception:
        pass
    seen: set[str] = set()
    out: list[str] = []
    for name in names:
        key = name.lower()
        if key not in seen:
            seen.add(key)
            out.append(name)
    return tuple(out)


def _safe_basename(raw: Any, fallback: str = "") -> str:
    """Return a bare filename without directory separators, drives, or null bytes."""
    if raw in (None, ""):
        return fallback
    cleaned = str(raw).strip().replace("\\", "/")
    if not cleaned or "\x00" in cleaned or cleaned.endswith("/"):
        return fallback
    name = cleaned.split("/")[-1]
    if not name or name in (".", "..") or ntpath.splitdrive(name)[0] or ":" in name:
        return fallback
    return name


def _safe_optional_basename(raw: Any) -> str | None:
    name = _safe_basename(raw, fallback="")
    return name if name else None


def _sanitize_error_text(raw: Any, allowed_roots=()) -> str:
    """Redact host directories, drive letters, UNC paths, and usernames from outward-facing text."""
    text = _CONTROL_RE.sub(" ", str(raw or "")).strip()
    if not text:
        return "Request failed."

    for root in allowed_roots or ():
        root_str = str(root or "").strip()
        if root_str:
            text = text.replace(root_str, "")
            posix_root = root_str.replace("\\", "/")
            if posix_root != root_str:
                text = text.replace(posix_root, "")

    def _replace_with_basename(match: re.Match[str]) -> str:
        raw_match = match.group(0)
        core = raw_match.rstrip(".")
        suffix = raw_match[len(core) :]
        norm = core.replace("\\", "/").rstrip("/")
        if _BARE_HOME_RE.match(norm):
            return f"<path>{suffix}"
        return f"{_safe_basename(core, fallback='<path>')}{suffix}"

    text = _UNC_PATH_RE.sub(_replace_with_basename, text)
    text = _WIN_PATH_RE.sub(_replace_with_basename, text)
    text = _POSIX_ABS_RE.sub(_replace_with_basename, text)
    text = _GENERIC_POSIX_PATH_RE.sub(_replace_with_basename, text)

    for username in _current_usernames():
        if re.search(rf"\b{re.escape(username)}\b", text, flags=re.IGNORECASE):
            text = re.sub(rf"\b{re.escape(username)}\b", "user", text, flags=re.IGNORECASE)

    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return "Request failed."
    if len(text) > _MAX_ERR_LEN:
        return text[: _MAX_ERR_LEN - 1].rstrip() + "…"
    return text


def clear_path_tokens() -> None:
    """Clear the opaque path token registry (intended for tests)."""
    with _TOKEN_LOCK:
        _PATH_TOKENS.clear()


def _issue_token(resolved_path: str) -> str:
    """Return a bounded LRU opaque token mapped to a validated resolved path."""
    with _TOKEN_LOCK:
        for tok, existing in _PATH_TOKENS.items():
            if existing == resolved_path:
                _PATH_TOKENS.move_to_end(tok)
                return tok
        token = secrets.token_urlsafe(16)
        while token in _PATH_TOKENS:
            token = secrets.token_urlsafe(16)
        _PATH_TOKENS[token] = resolved_path
        _PATH_TOKENS.move_to_end(token)
        while len(_PATH_TOKENS) > _MAX_PATH_TOKENS:
            _PATH_TOKENS.popitem(last=False)
        return token


def _lookup_token(token: str) -> str | None:
    if not token or len(token) > 128 or "\x00" in token:
        return None
    with _TOKEN_LOCK:
        resolved = _PATH_TOKENS.get(token)
        if resolved is not None:
            _PATH_TOKENS.move_to_end(token)
        return resolved


def _env_settings() -> tuple[list[Path], str, str, bool]:
    """Return `(allowed_video_roots, ffmpeg_path, taesd_folder, relative_paths)` gracefully outside Forge."""
    roots: list[Path] = []
    ffmpeg = ""
    taesd_folder = ""
    relative_paths = True
    try:
        from modules import paths_internal, shared

        from . import integration, video_save

        opts = getattr(shared, "opts", None)
        roots = list(video_save.allowed_video_roots(opts))
        ffmpeg = str(getattr(opts, "h3_ffmpeg_path", "") or "")
        relative_paths = bool(getattr(opts, integration.RELATIVE_PATHS_SETTING, True))
        models_path = getattr(paths_internal, "models_path", "")
        if models_path:
            taesd_folder = str(Path(models_path) / "VAE-taesd")
    except Exception:
        pass
    return roots, ffmpeg, taesd_folder, relative_paths


def _is_empty_picker_label(raw: str) -> bool:
    if not raw:
        return True
    if _EMPTY_PICKER_RE.match(raw):
        return True
    try:
        from . import ui_quick_route

        return raw == ui_quick_route.EMPTY_PICKER_LABEL
    except Exception:
        return False


def _is_safe_bare_latent_basename(raw: str) -> bool:
    if not raw or "\x00" in raw:
        return False
    if "/" in raw or "\\" in raw or ":" in raw or ntpath.splitdrive(raw)[0]:
        return False
    if raw in (".", ".."):
        return False
    if _safe_basename(raw, fallback="") != raw:
        return False
    return recent_latents._has_latent_suffix(raw)


def _resolve_label_or_basename(raw: str, roots: list[Path]) -> str | None:
    """Resolve a Gradio 4 dropdown display label or safe bare latent basename inside `roots`."""
    if not roots or not raw or "\x00" in raw:
        return None
    if "/" in raw or "\\" in raw or ":" in raw or ntpath.splitdrive(raw)[0]:
        return None
    stripped = _DISPLAY_LABEL_SUFFIX_RE.sub("", raw).strip()
    bare_candidate = stripped if stripped != raw else raw
    if not _is_safe_bare_latent_basename(bare_candidate):
        return None

    choices = recent_latents.list_recent_latents(roots, limit=200)
    # 1) Exact display-label match (disambiguates identical basenames across subdirs)
    for label, path_str in choices:
        if label == raw:
            return path_str
    # 2) Fallback: newest file with exact matching safe bare latent basename
    for _label, path_str in choices:
        if Path(path_str).name == bare_candidate:
            return path_str
    return None


def _validate_upload_filename(raw_header: Any) -> tuple[str, str, str]:
    """Validate `X-H3-Filename` and return `(display_name, safe_stem, canonical_suffix)`."""
    if raw_header in (None, ""):
        raise H3Error("Missing upload filename.")
    try:
        decoded = unquote(str(raw_header)).strip()
    except Exception:
        raise H3Error("Invalid upload filename.") from None
    if not decoded or "\x00" in decoded or _CONTROL_RE.search(decoded):
        raise H3Error("Invalid upload filename.")
    display_name = _safe_basename(decoded, fallback="")
    if not display_name or not recent_latents._has_latent_suffix(display_name):
        raise H3Error("Upload must be a .h3full.safetensors or .h3cont.safetensors file.")

    lower = display_name.lower()
    if lower.endswith(extend.FULL_SUFFIX.lower()):
        suffix = extend.FULL_SUFFIX
        raw_stem = display_name[: -len(extend.FULL_SUFFIX)]
    else:
        suffix = extend.SUFFIX
        raw_stem = display_name[: -len(extend.SUFFIX)]
    safe_stem = _SAFE_UPLOAD_STEM_RE.sub("_", raw_stem).strip("._-")[:80]
    if not raw_stem.strip():
        raise H3Error("Upload must have a non-empty filename before .h3full/.h3cont.safetensors.")
    if not safe_stem:
        safe_stem = "upload"
    return display_name, safe_stem, suffix


def _ensure_upload_staging_dir(roots: list[Path]) -> Path:
    """Create and validate `<first_allowed_root>/.h3_spot_repair_uploads` without following symlinks."""
    norm_roots = recent_latents._normalize_roots(roots)
    if not norm_roots:
        raise H3Error("No allowed video directories are configured.")
    first_root = norm_roots[0]
    staging_dir = first_root / recent_latents.UPLOAD_STAGING_DIRNAME
    if staging_dir.is_symlink():
        raise H3Error("Upload staging directory is not allowed.")
    try:
        staging_dir.mkdir(parents=True, exist_ok=True)
        resolved = staging_dir.resolve(strict=True)
    except OSError:
        raise H3Error("Could not prepare upload staging directory.") from None
    if not resolved.is_dir() or not resolved.is_relative_to(first_root):
        raise H3Error("Upload staging directory is not allowed.")
    return resolved


def _cleanup_file(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


_HEADER_HASH_BYTES = 65536


def _file_header_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        hasher.update(handle.read(_HEADER_HASH_BYTES))
    return hasher.hexdigest()


def _find_matching_existing_latent(
    roots: list[Path],
    display_name: str,
    file_size: int,
    header_sha256: str,
) -> str | None:
    """Return newest existing non-staged latent in `roots` matching basename, size, and first-64KiB SHA-256."""
    if not roots or not display_name or file_size <= 0 or not header_sha256:
        return None
    norm_roots = recent_latents._normalize_roots(roots)
    if not norm_roots:
        return None
    candidates = sorted(recent_latents._scan_root_latents(norm_roots), key=lambda item: -item[0])
    for _mtime, path_str in candidates:
        p = Path(path_str)
        if p.name != display_name:
            continue
        try:
            st = p.stat()
            if st.st_size != file_size:
                continue
            if _file_header_sha256(p) != header_sha256:
                continue
            return recent_latents.resolve_recent_latent(str(p), norm_roots)
        except (OSError, H3Error):
            continue
    return None


def _resolve_path_or_token(raw_path: Any, roots: list[Path], *, allow_empty_latest: bool = False) -> str:
    """Resolve an opaque token, validated latent path, Gradio display label, or bare latent basename inside `roots`."""
    raw = "" if raw_path is None else str(raw_path).strip()
    if _is_empty_picker_label(raw):
        if allow_empty_latest:
            latest = recent_latents.latest_saved(prefer_full=True)
            if not latest:
                raise H3Error("No recent latent found. Generate a clip first.")
            return recent_latents.resolve_recent_latent(latest, roots)
        raise H3Error("No latent file selected.")

    if "\x00" in raw:
        raise H3Error("Invalid latent file path.")

    mapped = _lookup_token(raw)
    if mapped is not None:
        return recent_latents.resolve_recent_latent(mapped, roots)

    matched = _resolve_label_or_basename(raw, roots)
    if matched is not None:
        return recent_latents.resolve_recent_latent(matched, roots)

    return recent_latents.resolve_recent_latent(raw, roots)


def _validate_tab(raw: Any) -> str:
    tab = str(raw or "txt2img").strip().lower()
    if tab not in VALID_TABS:
        raise H3Error("Invalid tab.")
    return tab


def _validate_int(raw: Any, name: str, *, minimum: int | None = None, maximum: int | None = None) -> int:
    if isinstance(raw, bool):
        raise H3Error(f"Invalid {name}.")
    if isinstance(raw, float) and (not math.isfinite(raw) or int(raw) != raw):
        raise H3Error(f"Invalid {name}.")
    try:
        val = int(raw)
    except (TypeError, ValueError):
        raise H3Error(f"Invalid {name}.") from None
    if minimum is not None and val < minimum:
        raise H3Error(f"{name} must be at least {minimum}.")
    if maximum is not None and val > maximum:
        raise H3Error(f"{name} must be at most {maximum}.")
    return val


def _validate_float(raw: Any, name: str, *, minimum: float, maximum: float) -> float:
    if isinstance(raw, bool):
        raise H3Error(f"Invalid {name}.")
    try:
        val = float(raw)
    except (TypeError, ValueError):
        raise H3Error(f"Invalid {name}.") from None
    if not math.isfinite(val):
        raise H3Error(f"Invalid {name}.")
    if val < minimum or val > maximum:
        raise H3Error(f"{name} must be between {minimum} and {maximum}.")
    return val


def _validate_point_number(val: Any, message: str) -> float:
    if isinstance(val, bool):
        raise H3Error(message)
    try:
        fval = float(val)
    except (TypeError, ValueError):
        raise H3Error(message) from None
    if not math.isfinite(fval):
        raise H3Error(message)
    return fval


def _validate_points(raw: Any) -> list[list[float]] | None:
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise H3Error("Invalid points list.")
    if len(raw) > _MAX_POINTS:
        raise H3Error("Too many prompt points.")
    out: list[list[float]] = []
    for pt in raw:
        if isinstance(pt, dict):
            if "x" not in pt or "y" not in pt:
                raise H3Error("Each point dict must include x and y.")
            fx = _validate_point_number(pt["x"], "Invalid point coordinate.")
            fy = _validate_point_number(pt["y"], "Invalid point coordinate.")
            raw_label = pt.get("label", 1.0)
            fl = _validate_point_number(raw_label, "Point label must be 0 or 1.")
        elif isinstance(pt, (list, tuple)) and len(pt) in (2, 3):
            fx = _validate_point_number(pt[0], "Invalid point coordinate.")
            fy = _validate_point_number(pt[1], "Invalid point coordinate.")
            fl = 1.0 if len(pt) == 2 else _validate_point_number(pt[2], "Point label must be 0 or 1.")
        else:
            raise H3Error("Each point must be {x, y, label}, [x, y], or [x, y, label].")
        if fl not in (0.0, 1.0):
            raise H3Error("Point label must be 0 or 1.")
        out.append([fx, fy, fl])
    return out


def _validate_box(raw: Any) -> list[float] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise H3Error("Box must contain exactly 4 coordinates.")
    out: list[float] = []
    for val in raw:
        if isinstance(val, bool):
            raise H3Error("Invalid box coordinate.")
        try:
            fval = float(val)
        except (TypeError, ValueError):
            raise H3Error("Invalid box coordinate.") from None
        if not math.isfinite(fval):
            raise H3Error("Invalid box coordinate.")
        out.append(fval)
    return out


def _validate_text(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if "\x00" in text:
        raise H3Error("Invalid text prompt.")
    if len(text) > _MAX_TEXT_LEN:
        raise H3Error(f"Text prompt must be at most {_MAX_TEXT_LEN} characters.")
    return text


def _validate_keyframes(raw: Any) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise H3Error("Keyframes must be an object mapping frame index to base64 mask.")
    if len(raw) > _MAX_KEYFRAMES:
        raise H3Error(f"Too many mask keyframes (max {_MAX_KEYFRAMES}).")
    out: dict[str, str] = {}
    total_len = 0
    for key, val in raw.items():
        key_str = str(key).strip()
        if not key_str.isdigit():
            raise H3Error("Keyframe indices must be non-negative integers.")
        if not isinstance(val, str):
            raise H3Error("Each keyframe mask must be a base64 string.")
        if len(val) > _MAX_SINGLE_MASK_B64:
            raise H3Error("Keyframe mask exceeds maximum allowed size.")
        total_len += len(val)
        if total_len > _MAX_TOTAL_MASK_B64:
            raise H3Error("Combined keyframe masks exceed maximum allowed size.")
        out[str(int(key_str))] = val
    return out


def _sanitize_public_job(raw_job: dict[str, Any] | None, roots=()) -> dict[str, Any] | None:
    """Defense-in-depth sanitization of a serialized armed job dict (no raw host paths)."""
    if not raw_job:
        return None
    summary = raw_job.get("summary") or ""
    fallback = raw_job.get("fallback_note")
    out = dict(raw_job)
    out["basename"] = _safe_optional_basename(out.get("basename"))
    out["summary"] = _sanitize_error_text(summary, roots) if summary else ""
    out["left_ckpt"] = _safe_optional_basename(out.get("left_ckpt"))
    out["right_ckpt"] = _safe_optional_basename(out.get("right_ckpt"))
    out["mask_mp4_name"] = _safe_optional_basename(out.get("mask_mp4_name"))
    out["source_mp4_name"] = _safe_optional_basename(out.get("source_mp4_name"))
    out["control_model"] = _safe_optional_basename(out.get("control_model"))
    out["fallback_note"] = _sanitize_error_text(fallback, roots) if fallback else None
    return out


def _get_safe_capabilities(spot_repair) -> dict[str, Any]:
    caps = spot_repair.capabilities()
    raw_models = caps.get("fun_controlnet_models") or []
    safe_models: list[str] = []
    seen: set[str] = set()
    for item in raw_models:
        name = _safe_basename(item, fallback="")
        if name and name not in seen:
            seen.add(name)
            safe_models.append(name)
    return {
        "sam3_available": bool(caps.get("sam3_available", False)),
        "sam3_text_available": bool(caps.get("sam3_text_available", False)),
        "fun_controlnet_models": safe_models,
        "default_fps": int(caps.get("default_fps", FPS)),
    }


def _error_json(status_code: int, message: str, roots=()):
    from fastapi.responses import JSONResponse

    return JSONResponse(
        {"ok": False, "error": _sanitize_error_text(message, roots)},
        status_code=status_code,
        headers={"Cache-Control": "no-store"},
    )


async def _read_json_body(request) -> dict[str, Any]:
    """Read and parse a bounded JSON object body without echoing raw payloads on error."""
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > _MAX_JSON_BODY_BYTES:
                raise H3Error("Request body exceeds maximum allowed size.")
        except ValueError:
            raise H3Error("Invalid content length.") from None
    raw = await request.body()
    if len(raw) > _MAX_JSON_BODY_BYTES:
        raise H3Error("Request body exceeds maximum allowed size.")
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        raise H3Error("Invalid JSON request body.") from None
    if not isinstance(data, dict):
        raise H3Error("Request body must be a JSON object.")
    return data


def _pil_to_png_bytes(img: Any) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_router():
    """Build and return the FastAPI APIRouter for `/h3/spot_repair/*`."""
    from fastapi import APIRouter, Request
    from fastapi.responses import JSONResponse, Response

    router = APIRouter(prefix=ROUTE_PREFIX, tags=["h3-spot-repair"])

    @router.get("/capabilities")
    async def capabilities():
        from . import spot_repair

        return JSONResponse(_get_safe_capabilities(spot_repair), headers={"Cache-Control": "no-store"})

    def _inspect_payload(resolved: str, info: dict[str, Any], roots: list[Path], *, basename_override: str | None = None):
        token = _issue_token(resolved)
        raw_name = basename_override if basename_override else (info.get("basename") or Path(resolved).name)
        return JSONResponse(
            {
                "ok": True,
                "path": token,
                "basename": _safe_basename(raw_name, fallback="latent"),
                "width": int(info["width"]),
                "height": int(info["height"]),
                "frames": int(info["frames"]),
                "fps": int(info.get("fps", FPS)),
                "valid_left_cuts": [int(v) for v in (info.get("valid_left_cuts") or ())],
                "valid_right_starts": [int(v) for v in (info.get("valid_right_starts") or ())],
                "has_mp4": bool(info.get("has_mp4", False)),
                "has_audio": bool(info.get("has_audio", False)),
                "armed_job": _sanitize_public_job(info.get("armed_job"), roots),
            },
            headers={"Cache-Control": "no-store"},
        )

    @router.post("/inspect")
    async def inspect_clip(request: Request):
        roots, _ffmpeg, _taesd, _rel = _env_settings()
        try:
            body = await _read_json_body(request)
            tab = _validate_tab(body.get("tab", "txt2img"))
            resolved = _resolve_path_or_token(body.get("path", ""), roots, allow_empty_latest=True)

            from . import spot_repair

            info = spot_repair.inspect_latent_info(resolved, tab=tab, allowed_roots=tuple(roots))
            return _inspect_payload(resolved, info, roots)
        except H3Error as exc:
            return _error_json(400, str(exc), roots)
        except Exception as exc:
            return _error_json(500, f"Could not inspect clip: {exc}", roots)

    @router.post("/upload")
    async def upload_clip(request: Request):
        roots, _ffmpeg, _taesd, _rel = _env_settings()
        tmp_path: Path | None = None
        staged_path: Path | None = None
        display_name = "latent file"
        try:
            tab = _validate_tab(request.headers.get("x-h3-tab", "txt2img"))
            display_name, safe_stem, suffix = _validate_upload_filename(request.headers.get("x-h3-filename", ""))

            content_length = request.headers.get("content-length")
            if content_length is not None:
                try:
                    cl_val = int(content_length)
                except ValueError:
                    return _error_json(400, "Invalid content length.", roots)
                if cl_val < 0:
                    return _error_json(400, "Invalid content length.", roots)
                if cl_val > _MAX_UPLOAD_BYTES:
                    return _error_json(413, f"Upload exceeds maximum size (1 GiB): {display_name}.", roots)

            staging_dir = _ensure_upload_staging_dir(roots)

            total_bytes = 0
            header_hashed = 0
            header_hasher = hashlib.sha256()
            fd, raw_tmp = tempfile.mkstemp(dir=staging_dir, prefix=".tmp_", suffix=".part")
            tmp_path = Path(raw_tmp)
            try:
                with os.fdopen(fd, "wb") as handle:
                    async for chunk in request.stream():
                        if not chunk:
                            continue
                        total_bytes += len(chunk)
                        if total_bytes > _MAX_UPLOAD_BYTES:
                            handle.close()
                            _cleanup_file(tmp_path)
                            tmp_path = None
                            return _error_json(413, f"Upload exceeds maximum size (1 GiB): {display_name}.", roots)
                        if header_hashed < _HEADER_HASH_BYTES:
                            need = _HEADER_HASH_BYTES - header_hashed
                            piece = chunk[:need]
                            header_hasher.update(piece)
                            header_hashed += len(piece)
                        handle.write(chunk)
            except Exception:
                _cleanup_file(tmp_path)
                tmp_path = None
                raise

            if total_bytes == 0:
                _cleanup_file(tmp_path)
                tmp_path = None
                return _error_json(400, f"Uploaded file is empty: {display_name}.", roots)

            staged_path = staging_dir / f"{secrets.token_hex(8)}_{safe_stem}{suffix}"
            os.replace(tmp_path, staged_path)
            tmp_path = None

            # Validate checkpoint contents strictly before accepting.
            try:
                extend.inspect_checkpoint(staged_path)
            except Exception:
                _cleanup_file(staged_path)
                staged_path = None
                return _error_json(400, f"Invalid or corrupt H3 latent checkpoint: {display_name}.", roots)

            # Reuse matching original file inside allowed roots so companion MP4 stays attached
            # with zero duplicate file left in .h3_spot_repair_uploads.
            matched_existing = _find_matching_existing_latent(
                roots,
                display_name,
                total_bytes,
                header_hasher.hexdigest(),
            )
            if matched_existing is not None:
                _cleanup_file(staged_path)
                staged_path = None
                resolved = matched_existing
            else:
                resolved = recent_latents.resolve_recent_latent(str(staged_path), roots)

            add_recent = str(request.headers.get("x-h3-add-recent", "")).strip().lower() in ("1", "true", "yes")
            if add_recent:
                recent_latents.record_saved(
                    resolved,
                    is_full=resolved.lower().endswith(extend.FULL_SUFFIX.lower()),
                )
                recent_latents.request_select_next(resolved)

            from . import spot_repair

            info = spot_repair.inspect_latent_info(resolved, tab=tab, allowed_roots=tuple(roots))
            return _inspect_payload(resolved, info, roots, basename_override=display_name)
        except H3Error as exc:
            _cleanup_file(tmp_path)
            _cleanup_file(staged_path)
            return _error_json(400, str(exc), roots)
        except Exception as exc:
            _cleanup_file(tmp_path)
            _cleanup_file(staged_path)
            return _error_json(500, f"Could not upload {display_name}: {exc}", roots)

    @router.get("/frame")
    async def get_frame(path: str = "", frame: str = "0"):
        roots, ffmpeg, taesd_folder, _rel = _env_settings()
        try:
            resolved = _resolve_path_or_token(path, roots)
            frame_idx = _validate_int(frame, "frame", minimum=0)

            from . import spot_repair

            png_bytes = spot_repair.extract_single_frame_png(
                resolved,
                frame_idx,
                allowed_roots=tuple(roots),
                ffmpeg=ffmpeg,
                taesd_folder=taesd_folder,
            )
            return Response(
                content=png_bytes,
                media_type="image/png",
                headers={"Cache-Control": "no-store"},
            )
        except H3Error as exc:
            msg = str(exc)
            status = 404 if "unavailable" in msg.lower() else 400
            return _error_json(status, msg, roots)
        except Exception as exc:
            return _error_json(500, f"Could not render frame preview: {exc}", roots)

    @router.get("/filmstrip")
    async def get_filmstrip(path: str = "", mode: str = "first"):
        roots, ffmpeg, taesd_folder, _rel = _env_settings()
        try:
            resolved = _resolve_path_or_token(path, roots)
            norm_mode = str(mode or "first").strip().lower()
            if norm_mode not in VALID_FILMSTRIP_MODES:
                raise H3Error("Filmstrip mode must be first, second, or excise.")
            from . import spot_repair

            strip = spot_repair.extract_timeline_filmstrip(
                resolved,
                allowed_roots=tuple(roots),
                ffmpeg=ffmpeg,
                taesd_folder=taesd_folder,
            )
            if strip is None:
                return _error_json(404, "Filmstrip preview unavailable for this clip.", roots)
            return Response(
                content=_pil_to_png_bytes(strip),
                media_type="image/png",
                headers={"Cache-Control": "no-store"},
            )
        except H3Error as exc:
            return _error_json(400, str(exc), roots)
        except Exception as exc:
            return _error_json(500, f"Could not render filmstrip preview: {exc}", roots)

    @router.post("/sam_segment")
    async def sam_segment(request: Request):
        roots, ffmpeg, taesd_folder, _rel = _env_settings()
        try:
            body = await _read_json_body(request)
            resolved = _resolve_path_or_token(body.get("path", ""), roots)
            frame_idx = _validate_int(body.get("frame", 0), "frame", minimum=0)
            text = _validate_text(body.get("text"))
            points = _validate_points(body.get("points"))
            box = _validate_box(body.get("box"))

            from . import spot_repair

            caps = _get_safe_capabilities(spot_repair)
            if not caps["sam3_available"]:
                return _error_json(503, "SAM3 is not available. Draw a brush mask or install SAM3.", roots)
            if text and not points and not box and not caps["sam3_text_available"]:
                return _error_json(
                    503,
                    "SAM3 text prompting is unavailable. Use click points, a box, or the brush tool.",
                    roots,
                )

            import numpy as np
            from PIL import Image

            png_bytes = spot_repair.extract_single_frame_png(
                resolved,
                frame_idx,
                allowed_roots=tuple(roots),
                ffmpeg=ffmpeg,
                taesd_folder=taesd_folder,
            )
            with Image.open(io.BytesIO(png_bytes)) as img:
                rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
            mask = spot_repair.segment_frame_with_sam3(
                rgb,
                text=text,
                points=points,
                box=box,
                offload_after=True,
            )
            coverage_pct = round(float((np.asarray(mask) > 0.25).mean() * 100.0), 2)
            mask_b64 = spot_repair.encode_mask_b64(mask)
            return JSONResponse(
                {"ok": True, "mask_b64": mask_b64, "coverage_pct": coverage_pct},
                headers={"Cache-Control": "no-store"},
            )
        except H3Error as exc:
            from . import spot_repair

            if isinstance(exc, spot_repair.SAM3UnavailableError):
                return _error_json(503, str(exc), roots)
            return _error_json(400, str(exc), roots)
        except Exception as exc:
            return _error_json(500, f"SAM3 segmentation failed: {exc}", roots)

    @router.post("/sam_track")
    async def sam_track(request: Request):
        roots, ffmpeg, taesd_folder, _rel = _env_settings()
        try:
            body = await _read_json_body(request)
            resolved = _resolve_path_or_token(body.get("path", ""), roots)
            in_frame = _validate_int(body.get("in_frame", 0), "in_frame", minimum=0)
            out_frame = _validate_int(body.get("out_frame", 0), "out_frame", minimum=in_frame)
            raw_seed = body.get("seed_frame")
            seed_frame = None if raw_seed is None else _validate_int(raw_seed, "seed_frame", minimum=0)
            step = _validate_int(body.get("step", 0), "step", minimum=0, maximum=64)
            text = _validate_text(body.get("text"))
            seed_points = _validate_points(body.get("seed_points"))
            seed_box = _validate_box(body.get("seed_box"))

            from . import spot_repair

            caps = _get_safe_capabilities(spot_repair)
            if not caps["sam3_available"]:
                return _error_json(503, "SAM3 is not available. Draw keyframes manually or install SAM3.", roots)
            if text and not seed_points and not seed_box and not caps["sam3_text_available"]:
                return _error_json(
                    503,
                    "SAM3 text prompting is unavailable. Use click points, a box, or manual keyframes.",
                    roots,
                )

            keyframes, tracked_frames, coverage_pct = spot_repair.track_range_with_sam3(
                resolved,
                in_frame=in_frame,
                out_frame=out_frame,
                text=text,
                seed_frame=seed_frame,
                seed_points=seed_points,
                seed_box=seed_box,
                step=step,
                allowed_roots=tuple(roots),
                ffmpeg=ffmpeg,
                taesd_folder=taesd_folder,
            )
            return JSONResponse(
                {
                    "ok": True,
                    "keyframes": {str(k): str(v) for k, v in (keyframes or {}).items()},
                    "tracked_frames": [int(i) for i in (tracked_frames or ())],
                    "coverage_pct": round(float(coverage_pct or 0.0), 2),
                },
                headers={"Cache-Control": "no-store"},
            )
        except H3Error as exc:
            from . import spot_repair

            if isinstance(exc, spot_repair.SAM3UnavailableError):
                return _error_json(503, str(exc), roots)
            return _error_json(400, str(exc), roots)
        except Exception as exc:
            return _error_json(500, f"SAM3 tracking failed: {exc}", roots)

    @router.post("/apply")
    async def apply_job(request: Request):
        roots, ffmpeg, _taesd, relative_paths = _env_settings()
        try:
            body = await _read_json_body(request)
            tab = _validate_tab(body.get("tab", "txt2img"))
            resolved = _resolve_path_or_token(body.get("path", ""), roots)
            mode = str(body.get("mode", "repair")).strip().lower()
            if mode not in VALID_MODES:
                raise H3Error("Mode must be repair, audio_repair, bridge_bg_lock, or controlnet.")
            tracking_mode = str(body.get("tracking_mode", "static")).strip().lower()
            if tracking_mode not in VALID_TRACKING_MODES:
                raise H3Error("Tracking mode must be static, keyframes, or sam3.")

            in_frame = _validate_int(body.get("in_frame", 0), "in_frame", minimum=0)
            out_frame = _validate_int(body.get("out_frame", 0), "out_frame", minimum=in_frame)
            raw_target = body.get("target_frames")
            target_frames = (
                None if raw_target is None else _validate_int(raw_target, "target_frames", minimum=5, maximum=4096)
            )
            strength = _validate_float(body.get("strength", 0.75), "strength", minimum=0.0, maximum=1.0)
            steps = _validate_int(body.get("steps", 4), "steps", minimum=1, maximum=50)
            grow_px = _validate_int(body.get("grow_px", 0), "grow_px", minimum=-128, maximum=128)
            feather_px = _validate_int(body.get("feather_px", 0), "feather_px", minimum=0, maximum=128)
            temporal_fade = _validate_int(body.get("temporal_fade", 0), "temporal_fade", minimum=0, maximum=240)
            invert = bool(body.get("invert", False))
            pin_audio = bool(body.get("pin_audio", True))
            lock_background = bool(body.get("lock_background", False))
            keyframes = _validate_keyframes(body.get("keyframes", {}))

            ckpt_path = Path(resolved)
            summary_info = extend.inspect_checkpoint(ckpt_path)
            if out_frame >= summary_info.frames:
                raise H3Error(f"out_frame must be less than clip frame count ({summary_info.frames}).")

            from . import spot_repair

            spec = spot_repair.SpotRepairSpec(
                mode=mode,
                in_frame=in_frame,
                out_frame=out_frame,
                target_frames=target_frames,
                strength=strength,
                steps=steps,
                grow_px=grow_px,
                feather_px=feather_px,
                temporal_fade=temporal_fade,
                invert=invert,
                pin_audio=pin_audio,
                lock_background=lock_background,
                tracking_mode=tracking_mode,
                keyframes_b64=keyframes,
            )

            if mode == "repair":
                job = spot_repair.prepare_repair_job(resolved, spec, tab=tab)
            elif mode == "audio_repair":
                job = spot_repair.prepare_audio_repair_job(resolved, spec, tab=tab)
            elif mode == "bridge_bg_lock":
                job = spot_repair.prepare_bridge_bg_lock_job(
                    resolved,
                    spec,
                    tab=tab,
                    allowed_roots=tuple(roots),
                    ffmpeg=ffmpeg,
                    relative_paths=relative_paths,
                )
            else:
                job = spot_repair.prepare_controlnet_job(
                    resolved,
                    spec,
                    tab=tab,
                    allowed_roots=tuple(roots),
                    ffmpeg=ffmpeg,
                )

            pub = _sanitize_public_job(spot_repair.job_public_dict(job), roots) or {}
            return JSONResponse(
                {
                    "ok": True,
                    "mode": pub.get("mode", mode),
                    "armed": bool(pub.get("armed", True)),
                    "summary": pub.get("summary", ""),
                    "basename": pub.get("basename") or ckpt_path.name,
                    "area_pct": round(float(pub.get("area_pct", 0.0) or 0.0), 2),
                    "target_frames": pub.get("target_frames"),
                    "left_ckpt": pub.get("left_ckpt"),
                    "right_ckpt": pub.get("right_ckpt"),
                    "mask_mp4_name": pub.get("mask_mp4_name"),
                    "source_mp4_name": pub.get("source_mp4_name"),
                    "control_model": pub.get("control_model"),
                    "fallback_note": pub.get("fallback_note"),
                },
                headers={"Cache-Control": "no-store"},
            )
        except H3Error as exc:
            return _error_json(400, str(exc), roots)
        except Exception as exc:
            return _error_json(500, f"Could not apply Spot-Repair job: {exc}", roots)

    @router.post("/clear")
    async def clear_job(request: Request):
        roots, _ffmpeg, _taesd, _rel = _env_settings()
        try:
            body = await _read_json_body(request)
            tab = _validate_tab(body.get("tab", "txt2img"))

            from . import spot_repair

            cleared = bool(spot_repair.clear_job(tab))
            return JSONResponse({"ok": True, "cleared": cleared}, headers={"Cache-Control": "no-store"})
        except H3Error as exc:
            return _error_json(400, str(exc), roots)
        except Exception as exc:
            return _error_json(500, f"Could not clear Spot-Repair job: {exc}", roots)

    @router.get("/status")
    async def status(tab: str = "txt2img"):
        roots, _ffmpeg, _taesd, _rel = _env_settings()
        try:
            norm_tab = _validate_tab(tab)

            from . import spot_repair

            st = spot_repair.job_status_dict(norm_tab)
            summary = st.get("summary") or ""
            return JSONResponse(
                {
                    "armed": bool(st.get("armed", False)),
                    "summary": _sanitize_error_text(summary, roots) if summary else "",
                    "mode": st.get("mode"),
                    "basename": _safe_optional_basename(st.get("basename")),
                },
                headers={"Cache-Control": "no-store"},
            )
        except H3Error as exc:
            return _error_json(400, str(exc), roots)

    return router


def _iter_route_paths(app) -> set[str]:
    paths: set[str] = set()
    stack = list(getattr(app, "routes", ()))
    while stack:
        route = stack.pop()
        path = getattr(route, "path", None)
        if path:
            paths.add(path)
        nested = getattr(route, "routes", None)
        if nested:
            stack.extend(nested)
        orig = getattr(route, "original_router", None)
        if orig is not None:
            orig_routes = getattr(orig, "routes", None)
            if orig_routes:
                stack.extend(orig_routes)
    return paths


def register_routes(app) -> bool:
    """Idempotently register `/h3/spot_repair/*` routes on a FastAPI app instance."""
    if app is None:
        return False
    state = getattr(app, "state", None)
    if state is not None and getattr(state, "_h3_spot_repair_routes_registered", False):
        return False
    if f"{ROUTE_PREFIX}/capabilities" in _iter_route_paths(app):
        if state is not None:
            setattr(state, "_h3_spot_repair_routes_registered", True)
        return False
    app.include_router(build_router())
    if state is not None:
        setattr(state, "_h3_spot_repair_routes_registered", True)
    return True
