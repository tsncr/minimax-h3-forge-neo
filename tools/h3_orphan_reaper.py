#!/usr/bin/env python3
"""MiniMax H3 & Forge Neo Orphan Reaper, Duplicate Finder, and Offline Gallery Builder.

Zero-dependency Python 3.12 stdlib-only CLI:
- DRY-RUN by default: never modifies, moves, or deletes files unless `--quarantine <dir>` is passed.
- Header-only safetensors & MP4 parsing: reads only the 8-byte uint64 LE safetensors header + JSON
  metadata and skips MP4 `mdat` payloads via file seeking (no torch/safetensors/ffmpeg required).
- Detects orphaned `.h3cont.safetensors` / `.h3full.safetensors` checkpoints (checking both sibling
  `.mp4` and `previous_video` metadata, including Windows-style paths) and broken `.json` sidecars.
- Optional `--find-dupes` fast 3-stage (size -> partial SHA-256 -> full SHA-256) duplicate detector.
- Safe `--quarantine <dir>` moves orphans with a manifest and runnable `undo_quarantine.py` script.
- Optional `--gallery <out.html>` generates a static, offline, CSP-locked, XSS-safe searchable
  HTML gallery with `--redact-prompts` support.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import ntpath
import os
import re
import shutil
import stat
import struct
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

H3_FORMAT_TAG = "forge_h3_continuation_v1"
CONT_SUFFIX = ".h3cont.safetensors"
FULL_SUFFIX = ".h3full.safetensors"
LATENT_SUFFIXES = (CONT_SUFFIX, FULL_SUFFIX)
DUPE_EXTENSIONS = (".safetensors", ".ckpt", ".pt", ".pth", ".gguf", ".bin", ".mp4")

MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024
MAX_JSON_BYTES = 2 * 1024 * 1024
MAX_MOOV_BYTES = 16 * 1024 * 1024
MAX_MP4_BOXES = 256
PARTIAL_HASH_CHUNK = 64 * 1024
FULL_HASH_CHUNK = 1024 * 1024

LORA_TAG_RE = re.compile(r"<(?:lora|lyco):[^>]+>", re.IGNORECASE)
_H3_SIDECAR_KEYS = frozenset({
    "infotext",
    "frames",
    "previous_video",
    "end_video",
    "include_audio",
    "video_hires",
    "temporal_desmear",
    "window_index",
    "total_frames",
})
_INFOTEXT_MARKERS = ("Steps: ", "H3 Frames: ", "Negative prompt: ")
_GALLERY_CSP = (
    "default-src 'none'; "
    "script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; "
    "img-src blob: data: file:; "
    "media-src file: blob:; "
    "connect-src 'none';"
)


@dataclass
class LatentMetadata:
    path: Path
    size_bytes: int
    is_full: bool
    format_tag: str = ""
    frames: int = 0
    total_frames: int = 0
    width: int = 0
    height: int = 0
    fps: int = 24
    seed: int = 0
    has_audio: bool = False
    previous_video: str = ""
    window_index: int = 0
    direction: str = "Forward"
    video_shape: tuple[int, ...] = ()
    audio_shape: tuple[int, ...] = ()
    window_specs: list[dict[str, Any]] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)
    loras: list[str] = field(default_factory=list)
    error: str = ""


@dataclass
class OrphanRecord:
    path: Path
    kind: str  # orphan_latent | corrupt_latent | orphan_json | corrupt_json
    size_bytes: int
    reason: str
    previous_video: str = ""
    frames: int = 0
    resolution: str = ""
    seed: int | None = None


@dataclass
class DuplicateGroup:
    sha256: str
    size_bytes: int
    paths: list[Path]

    @property
    def reclaimable_bytes(self) -> int:
        return self.size_bytes * max(0, len(self.paths) - 1)


@dataclass
class GalleryItem:
    media_path: Path
    rel_path: str
    name: str
    kind: str  # video | image
    size_bytes: int
    mtime_iso: str
    prompt: str = ""
    negative_prompt: str = ""
    loras: list[str] = field(default_factory=list)
    seed: int | None = None
    width: int = 0
    height: int = 0
    frames: int = 0
    fps: int = 24
    has_audio: bool | None = None
    direction: str = ""
    latent_kind: str = "none"  # none | h3cont | h3full | both
    latent_files: list[str] = field(default_factory=list)
    sidecar_file: str = ""
    steps: str = ""
    sampler: str = ""
    cfg: str = ""
    window_count: int = 0


@dataclass
class ScanReport:
    roots: list[Path]
    scanned_latents: int = 0
    scanned_sidecars: int = 0
    scanned_videos: int = 0
    valid_latents: int = 0
    bare_latent_count: int = 0
    orphans: list[OrphanRecord] = field(default_factory=list)
    duplicates: list[DuplicateGroup] = field(default_factory=list)
    gallery_items: list[GalleryItem] = field(default_factory=list)

    @property
    def orphan_bytes(self) -> int:
        return sum(item.size_bytes for item in self.orphans)


def extract_lora_tags(text: str | None) -> list[str]:
    """Extract deduplicated `<lora:...>` / `<lyco:...>` tags in first-seen key order."""
    if not text:
        return []
    ordered: dict[str, str] = {}
    for match in LORA_TAG_RE.finditer(text):
        tag = match.group(0).strip()
        inner = tag[1:-1] if tag.startswith("<") and tag.endswith(">") else tag
        parts = inner.split(":")
        key = parts[1].strip().lower() if len(parts) >= 2 else inner.strip().lower()
        if key:
            ordered[key] = tag
    return list(ordered.values())


def format_bytes(num_bytes: int) -> str:
    value = float(max(0, num_bytes))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{int(value)} B" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def _latent_suffix(path: Path) -> str:
    lower = path.name.lower()
    for suffix in LATENT_SUFFIXES:
        if lower.endswith(suffix):
            return suffix
    return ""


def _strip_latent_or_json_stem(path: Path) -> str:
    name = path.name
    lower = name.lower()
    for suffix in LATENT_SUFFIXES:
        if lower.endswith(suffix):
            return name[: -len(suffix)]
    if lower.endswith(".json"):
        return name[:-5]
    return path.stem


def read_safetensors_header(path: Path) -> dict[str, Any]:
    """Parse a safetensors JSON header reading ONLY the 8-byte uint64 LE length + JSON header."""
    file_size = path.stat().st_size
    if file_size < 10:
        raise ValueError("File too small to be a valid safetensors file.")
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError("Truncated safetensors header length.")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(f"Safetensors header length out of bounds: {header_len}.")
        if 8 + header_len > file_size:
            raise ValueError(
                f"Safetensors header length ({header_len}) exceeds file size ({file_size})."
            )
        header_bytes = fh.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError("Truncated safetensors JSON header.")
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"Invalid safetensors JSON header: {exc}") from None
    if not isinstance(header, dict):
        raise ValueError("Safetensors header JSON is not an object.")
    return header


def _safe_int(val: Any, default: int = 0) -> int:
    if val in (None, ""):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def parse_h3_latent_metadata(path: Path) -> LatentMetadata:
    """Read header-only metadata from a `.h3cont.safetensors` or `.h3full.safetensors` file."""
    size_bytes = path.stat().st_size
    is_full = path.name.lower().endswith(FULL_SUFFIX)
    info = LatentMetadata(path=path, size_bytes=size_bytes, is_full=is_full)
    try:
        header = read_safetensors_header(path)
    except (OSError, ValueError) as exc:
        info.error = str(exc)
        return info

    meta = header.get("__metadata__")
    if not isinstance(meta, dict):
        meta = {}

    info.format_tag = str(meta.get("format") or "")
    info.fps = _safe_int(meta.get("fps"), 24)
    info.frames = _safe_int(meta.get("frames"), 0)
    info.total_frames = max(info.frames, _safe_int(meta.get("total_frames"), info.frames))
    info.width = _safe_int(meta.get("width"), 0)
    info.height = _safe_int(meta.get("height"), 0)
    info.seed = _safe_int(meta.get("seed"), 0)
    info.window_index = _safe_int(meta.get("window_index"), 0)
    info.previous_video = str(meta.get("previous_video") or "")
    info.direction = str(meta.get("direction") or "Forward")
    if meta.get("full_clip") == "1":
        info.is_full = True

    v_entry = header.get("video_latent")
    if isinstance(v_entry, dict) and isinstance(v_entry.get("shape"), list):
        info.video_shape = tuple(_safe_int(x) for x in v_entry["shape"])
        if not info.frames and len(info.video_shape) == 5 and info.video_shape[2] >= 2:
            info.frames = max(1, (info.video_shape[2] - 2) // 5 * 17 + 5)
            info.total_frames = max(info.total_frames, info.frames)
        if not info.height and len(info.video_shape) == 5:
            info.height = info.video_shape[3] * 16
        if not info.width and len(info.video_shape) == 5:
            info.width = info.video_shape[4] * 16

    a_entry = header.get("audio_latent")
    if isinstance(a_entry, dict) and isinstance(a_entry.get("shape"), list):
        info.audio_shape = tuple(_safe_int(x) for x in a_entry["shape"])
        info.has_audio = True
    elif meta.get("has_audio") == "1":
        info.has_audio = True

    raw_specs = meta.get("window_specs")
    if isinstance(raw_specs, str) and raw_specs.strip():
        try:
            parsed_specs = json.loads(raw_specs)
            if isinstance(parsed_specs, list):
                info.window_specs = [s for s in parsed_specs if isinstance(s, dict)]
        except ValueError:
            pass

    prompts: list[str] = []
    for spec in info.window_specs:
        p = str(spec.get("prompt") or "").strip()
        if p:
            prompts.append(p)
    info.prompts = prompts
    info.loras = extract_lora_tags("\n".join(prompts))
    return info


# --- Header-only MP4 moov/udta/meta/ilst/©cmt parser (seeks over mdat) ---

def _iter_mp4_boxes_mem(buf: memoryview, start: int, end: int, budget: list[int]):
    pos = max(0, start)
    limit = min(len(buf), end)
    count = 0
    while pos + 8 <= limit and count < MAX_MP4_BOXES:
        if budget[0] <= 0:
            return
        budget[0] -= 1
        size = struct.unpack_from(">I", buf, pos)[0]
        box_type = bytes(buf[pos + 4 : pos + 8])
        if size == 0:
            header_len = 8
            box_end = limit
        elif size == 1:
            if pos + 16 > limit:
                return
            large = struct.unpack_from(">Q", buf, pos + 8)[0]
            if large < 16:
                return
            header_len = 16
            box_end = pos + large
        else:
            if size < 8:
                return
            header_len = 8
            box_end = pos + size
        if box_end > limit or box_end <= pos:
            return
        yield box_type, pos + header_len, box_end
        pos = box_end
        count += 1


def _decode_ilst_data(buf: memoryview, start: int, end: int, budget: list[int]) -> str | None:
    for box_type, data_start, box_end in _iter_mp4_boxes_mem(buf, start, end, budget):
        if box_type != b"data" or box_end - data_start < 8:
            continue
        payload_len = box_end - (data_start + 8)
        if payload_len <= 0 or payload_len > MAX_JSON_BYTES:
            continue
        type_ind = struct.unpack_from(">I", buf, data_start)[0]
        payload = bytes(buf[data_start + 8 : box_end])
        if type_ind == 1:
            text = payload.decode("utf-8", "replace").strip()
        elif type_ind == 2:
            text = payload.decode("utf-16-be", "replace").strip()
        else:
            continue
        if text:
            return text
    return None


def _decode_qt_string(buf: memoryview, start: int, end: int) -> str | None:
    if end - start < 4:
        return None
    length = struct.unpack_from(">H", buf, start)[0]
    text_end = start + 4 + length
    if length == 0 or length > MAX_JSON_BYTES or text_end > end:
        return None
    text = bytes(buf[start + 4 : text_end]).decode("utf-8", "replace").strip()
    return text or None


def _parse_moov_comment(moov_bytes: bytes) -> str | None:
    buf = memoryview(moov_bytes)
    budget = [MAX_MP4_BOXES * 4]
    desc_fallback: str | None = None
    qt_fallback: str | None = None
    for moov_child, udta_start, udta_end in _iter_mp4_boxes_mem(buf, 0, len(buf), budget):
        if moov_child != b"udta":
            continue
        for udta_child, child_start, child_end in _iter_mp4_boxes_mem(buf, udta_start, udta_end, budget):
            if udta_child == b"meta":
                offsets = [child_start + 4, child_start] if child_end - child_start >= 4 else [child_start]
                for offset in offsets:
                    saw_ilst = False
                    for btype, dstart, bend in _iter_mp4_boxes_mem(buf, offset, child_end, budget):
                        if btype != b"ilst":
                            continue
                        saw_ilst = True
                        for itype, istart, iend in _iter_mp4_boxes_mem(buf, dstart, bend, budget):
                            if itype == b"\xa9cmt":
                                cmt = _decode_ilst_data(buf, istart, iend, budget)
                                if cmt:
                                    return cmt
                            elif itype == b"\xa9des" and desc_fallback is None:
                                desc_fallback = _decode_ilst_data(buf, istart, iend, budget)
                    if saw_ilst:
                        break
            elif udta_child == b"\xa9cmt" and qt_fallback is None:
                qt_fallback = _decode_qt_string(buf, child_start, child_end)
    return desc_fallback or qt_fallback


def read_mp4_comment_header_only(path: Path) -> str | None:
    """Read `moov/udta/meta/ilst/©cmt` from an MP4 file by seeking past `mdat` without reading video bytes."""
    try:
        file_size = path.stat().st_size
    except OSError:
        return None
    if file_size < 16:
        return None
    try:
        with path.open("rb") as fh:
            pos = 0
            count = 0
            while pos + 8 <= file_size and count < MAX_MP4_BOXES:
                fh.seek(pos)
                head = fh.read(16)
                if len(head) < 8:
                    return None
                size = struct.unpack_from(">I", head, 0)[0]
                box_type = head[4:8]
                if size == 0:
                    header_len = 8
                    box_end = file_size
                elif size == 1:
                    if len(head) < 16:
                        return None
                    large = struct.unpack_from(">Q", head, 8)[0]
                    if large < 16:
                        return None
                    header_len = 16
                    box_end = pos + large
                else:
                    if size < 8:
                        return None
                    header_len = 8
                    box_end = pos + size
                if box_end > file_size or box_end <= pos:
                    return None
                if box_type == b"moov":
                    moov_size = box_end - (pos + header_len)
                    if 0 < moov_size <= MAX_MOOV_BYTES:
                        fh.seek(pos + header_len)
                        comment = _parse_moov_comment(fh.read(moov_size))
                        if comment:
                            return comment
                pos = box_end
                count += 1
    except OSError:
        return None
    return None


def parse_infotext(text: str | None) -> dict[str, str]:
    """Parse Forge/H3 infotext into prompt, negative_prompt, and key-value parameters."""
    result: dict[str, str] = {}
    if not text or not isinstance(text, str):
        return result
    lines = text.strip().splitlines()
    if not lines:
        return result
    param_line = ""
    body_lines = lines
    if any(marker in lines[-1] for marker in ("Steps: ", "H3 Frames: ", "Seed: ", "Size: ")):
        param_line = lines[-1]
        body_lines = lines[:-1]

    prompt_lines: list[str] = []
    neg_lines: list[str] = []
    in_neg = False
    for line in body_lines:
        if not in_neg and line.startswith("Negative prompt:"):
            in_neg = True
            neg_lines.append(line[len("Negative prompt:") :].strip())
        elif in_neg:
            neg_lines.append(line)
        else:
            prompt_lines.append(line)

    if prompt_lines:
        result["prompt"] = "\n".join(prompt_lines).strip()
    if neg_lines:
        result["negative_prompt"] = "\n".join(neg_lines).strip()

    if param_line:
        # Split on ", Key: " boundaries so commas inside values (like quoted JSON/lists) stay intact.
        for match in re.finditer(r"(?:^|,\s*)([A-Za-z0-9 _./-]+?):\s*(.*?)(?=,\s*[A-Za-z0-9 _./-]+?:\s*|$)", param_line):
            key = match.group(1).strip()
            val = match.group(2).strip()
            if key:
                result[key] = val
    return result


# --- Windows-safe companion MP4 resolution ---

def is_safe_reference_path(raw: str) -> bool:
    """Reject empty, null-byte, or UNC network paths (`\\\\server\\share`)."""
    text = (raw or "").strip()
    if not text or "\x00" in text:
        return False
    if text.replace("/", "\\").startswith("\\\\"):
        return False
    return True


def _split_portable_parts(raw: str) -> tuple[bool, list[str]]:
    """Split a Windows or POSIX path into (is_absolute_or_drive, clean_parts) without crashing on Linux."""
    cleaned = raw.strip().replace("\\", "/")
    drive, rest = ntpath.splitdrive(raw.strip().replace("/", "\\"))
    has_drive = bool(drive)
    if has_drive:
        cleaned = rest.replace("\\", "/")
    is_abs = has_drive or cleaned.startswith("/")
    parts = [p for p in cleaned.split("/") if p and p != "."]
    return is_abs, parts


def _clip_base_stem(stem: str) -> str:
    """Strip trailing H3 export modifiers (-upscaled, -stitched, -loop) matching forge_h3/video_save.py."""
    cur = stem
    while True:
        lower = cur.lower()
        if lower.endswith("-upscaled"):
            cur = cur[: -len("-upscaled")]
        elif lower.endswith("-stitched"):
            cur = cur[: -len("-stitched")]
        elif lower.endswith("-loop"):
            cur = cur[: -len("-loop")]
        else:
            return cur


def _resolve_video_ref(raw_ref: str, parent: Path, scan_roots: Sequence[Path]) -> Path | None:
    raw = (raw_ref or "").strip()
    if not is_safe_reference_path(raw):
        return None

    is_abs, parts = _split_portable_parts(raw)
    if not parts:
        return None
    basename = parts[-1]
    if not basename.lower().endswith(".mp4"):
        return None

    # Native direct path check (if not a Windows drive path on POSIX)
    drive, _ = ntpath.splitdrive(raw.replace("/", "\\"))
    if not drive or os.name == "nt":
        direct = Path(raw)
        if not direct.is_absolute():
            direct = parent / direct
        try:
            if direct.is_file() and direct.suffix.lower() == ".mp4":
                return direct.resolve()
        except OSError:
            pass

    # Relative path normalized for POSIX (handles Windows relative paths like `sub\clip.mp4` on Linux)
    if not is_abs and ".." not in parts:
        rel_candidate = parent.joinpath(*parts)
        try:
            if rel_candidate.is_file():
                return rel_candidate.resolve()
        except OSError:
            pass
        for root in scan_roots:
            cand = root.joinpath(*parts)
            try:
                if cand.is_file():
                    return cand.resolve()
            except OSError:
                continue

    # Relocated / cross-OS absolute path (e.g. `C:\Forge\outputs\sub\clip.mp4` scanned on Linux)
    if ".." not in parts:
        for tail_len in range(min(len(parts), 4), 0, -1):
            tail = parts[-tail_len:]
            for root in scan_roots:
                cand = root.joinpath(*tail)
                try:
                    if cand.is_file():
                        return cand.resolve()
                except OSError:
                    continue

    basename_candidate = parent / basename
    try:
        if basename_candidate.is_file():
            return basename_candidate.resolve()
    except OSError:
        pass
    return None


def resolve_companion_mp4(
    source_path: Path,
    previous_video: str,
    scan_roots: Sequence[Path],
    *,
    extra_refs: Sequence[str] = (),
) -> Path | None:
    """Find an existing companion `.mp4` for a latent checkpoint or JSON sidecar.

    Checks:
    1. Sibling `<stem>.mp4` plus H3 base/modifier variants (`-stitched`, `-upscaled`,
       `-stitched-upscaled`, `-upscaled-stitched`) in `source_path.parent`.
    2. `previous_video` and any `extra_refs` (such as Bridge `end_video`), supporting native POSIX
       paths, relative paths, and Windows backslash/drive paths while blocking UNC & null bytes.
    """
    stem = _strip_latent_or_json_stem(source_path)
    base_stem = _clip_base_stem(stem)
    parent = source_path.parent

    # 1. Sibling MP4 check (exact stem + H3 -stitched / -upscaled variants)
    candidate_stems: list[str] = [stem]
    for variant in (
        base_stem,
        f"{base_stem}-stitched",
        f"{base_stem}-loop",
        f"{base_stem}-upscaled",
        f"{base_stem}-stitched-upscaled",
        f"{base_stem}-upscaled-stitched",
        f"{base_stem}-loop-upscaled",
        f"{base_stem}-upscaled-loop",
    ):
        if variant and variant not in candidate_stems:
            candidate_stems.append(variant)

    for cand_stem in candidate_stems:
        for ext in (".mp4", ".MP4"):
            sibling = parent / f"{cand_stem}{ext}"
            if sibling.is_file():
                return sibling.resolve()

    # 2. Metadata reference checks (previous_video, plus Bridge end_video etc.)
    for ref in (previous_video, *extra_refs):
        found = _resolve_video_ref(ref, parent, scan_roots)
        if found is not None:
            return found

    return None


def _is_h3_sidecar_dict(obj: dict[str, Any]) -> bool:
    """Return True if a JSON object looks like a Forge/H3 video metadata sidecar."""
    if any(k in obj for k in _H3_SIDECAR_KEYS):
        return True
    if "prompt" in obj and ("seed" in obj or "steps" in obj or "sampler" in obj):
        return True
    return False


def _read_json_file(path: Path) -> tuple[Any, str]:
    try:
        size = path.stat().st_size
    except OSError as exc:
        return None, f"stat failed: {exc}"
    if size == 0:
        return None, "empty JSON file"
    if size > MAX_JSON_BYTES:
        return None, f"JSON file exceeds {MAX_JSON_BYTES} bytes"
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        return None, f"unreadable JSON file: {exc}"
    try:
        obj = json.loads(raw)
    except ValueError as exc:
        return None, f"malformed JSON: {exc}"
    return obj, ""


def _iter_files(
    roots: Sequence[Path],
    *,
    recursive: bool = True,
    exclude_dir: Path | None = None,
) -> list[Path]:
    excluded = exclude_dir.resolve() if exclude_dir is not None else None
    seen: set[Path] = set()
    files: list[Path] = []
    for root in roots:
        resolved_root = root.resolve()
        if not resolved_root.exists():
            continue
        if resolved_root.is_file():
            if resolved_root not in seen:
                seen.add(resolved_root)
                files.append(resolved_root)
            continue
        if recursive:
            for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
                cur_dir = Path(dirpath)
                try:
                    resolved_dir = cur_dir.resolve()
                except OSError:
                    dirnames[:] = []
                    continue
                if excluded is not None and resolved_dir.is_relative_to(excluded):
                    dirnames[:] = []
                    continue
                # Prune any nested quarantine directory containing quarantine_manifest.json
                # (along with its files/ subtree) so quarantined artifacts are never re-flagged.
                if "quarantine_manifest.json" in filenames:
                    dirnames[:] = []
                    continue
                # Prune excluded subdirectories and symlinks before descending.
                kept_dirs: list[str] = []
                for dname in dirnames:
                    sub = cur_dir / dname
                    try:
                        if sub.is_symlink():
                            continue
                        sub_resolved = sub.resolve()
                    except OSError:
                        continue
                    if excluded is not None and sub_resolved.is_relative_to(excluded):
                        continue
                    kept_dirs.append(dname)
                dirnames[:] = kept_dirs
                for fname in filenames:
                    entry = cur_dir / fname
                    try:
                        if entry.is_symlink() or not entry.is_file():
                            continue
                        resolved = entry.resolve()
                    except OSError:
                        continue
                    if excluded is not None and resolved.is_relative_to(excluded):
                        continue
                    if resolved not in seen:
                        seen.add(resolved)
                        files.append(resolved)
        else:
            if (resolved_root / "quarantine_manifest.json").is_file():
                continue
            for entry in resolved_root.iterdir():
                try:
                    if entry.is_symlink() or not entry.is_file():
                        continue
                    resolved = entry.resolve()
                except OSError:
                    continue
                if excluded is not None and resolved.is_relative_to(excluded):
                    continue
                if resolved not in seen:
                    seen.add(resolved)
                    files.append(resolved)
    files.sort()
    return files


def _resolve_sidecar_companion_with_priority(
    fpath: Path,
    prev_vid: str,
    end_vid: str,
    scan_roots: Sequence[Path],
) -> tuple[Path | None, int]:
    """Return `(companion_mp4, priority)` preferring exact/sibling sidecars over secondary refs.

    Priorities:
      3 = exact `<stem>.mp4` sibling
      2 = base/modifier sibling (`-stitched`, `-upscaled`, etc.)
      1 = `previous_video` reference
      0 = `end_video` reference (Bridge target clip)
    """
    stem = _strip_latent_or_json_stem(fpath)
    base_stem = _clip_base_stem(stem)
    parent = fpath.parent

    # Exact stem sibling
    for ext in (".mp4", ".MP4"):
        exact = parent / f"{stem}{ext}"
        if exact.is_file():
            return exact.resolve(), 3

    # Base/modifier variant sibling
    for variant in (
        base_stem,
        f"{base_stem}-stitched",
        f"{base_stem}-loop",
        f"{base_stem}-upscaled",
        f"{base_stem}-stitched-upscaled",
        f"{base_stem}-upscaled-stitched",
        f"{base_stem}-loop-upscaled",
        f"{base_stem}-upscaled-loop",
    ):
        if not variant or variant == stem:
            continue
        for ext in (".mp4", ".MP4"):
            sibling = parent / f"{variant}{ext}"
            if sibling.is_file():
                return sibling.resolve(), 2

    if prev_vid:
        found = _resolve_video_ref(prev_vid, parent, scan_roots)
        if found is not None:
            return found, 1

    if end_vid:
        found = _resolve_video_ref(end_vid, parent, scan_roots)
        if found is not None:
            return found, 0

    return None, -1


def scan_outputs(
    roots: Sequence[Path],
    *,
    recursive: bool = True,
    exclude_dir: Path | None = None,
) -> ScanReport:
    """Scan output directories for orphaned latents, broken sidecars, and gallery media items."""
    resolved_roots = [r.resolve() for r in roots]
    report = ScanReport(roots=resolved_roots)
    files = _iter_files(resolved_roots, recursive=recursive, exclude_dir=exclude_dir)

    latents_by_mp4: dict[Path, list[LatentMetadata]] = {}
    sidecars_by_mp4: dict[Path, tuple[Path, dict[str, Any]]] = {}
    sidecar_priority_by_mp4: dict[Path, int] = {}
    mp4_files: list[Path] = []

    for fpath in files:
        lower = fpath.name.lower()
        if lower.endswith(".mp4"):
            mp4_files.append(fpath)
            report.scanned_videos += 1
        elif lower.endswith(".h3cont") or lower.endswith(".h3full"):
            report.bare_latent_count += 1
        elif _latent_suffix(fpath):
            report.scanned_latents += 1
            meta = parse_h3_latent_metadata(fpath)
            if meta.error:
                report.orphans.append(
                    OrphanRecord(
                        path=fpath,
                        kind="corrupt_latent",
                        size_bytes=meta.size_bytes,
                        reason=f"Corrupt safetensors header: {meta.error}",
                    )
                )
                continue
            companion = resolve_companion_mp4(fpath, meta.previous_video, resolved_roots)
            if companion is None:
                res = f"{meta.width}x{meta.height}" if meta.width and meta.height else ""
                reason = (
                    f"Missing sibling .mp4 and previous_video ({meta.previous_video})"
                    if meta.previous_video
                    else "Missing companion sibling .mp4"
                )
                report.orphans.append(
                    OrphanRecord(
                        path=fpath,
                        kind="orphan_latent",
                        size_bytes=meta.size_bytes,
                        reason=reason,
                        previous_video=meta.previous_video,
                        frames=meta.total_frames or meta.frames,
                        resolution=res,
                        seed=meta.seed,
                    )
                )
            else:
                report.valid_latents += 1
                latents_by_mp4.setdefault(companion, []).append(meta)
        elif lower.endswith(".json"):
            # Skip our own quarantine manifests if encountered
            if fpath.name == "quarantine_manifest.json":
                continue
            report.scanned_sidecars += 1
            obj, err = _read_json_file(fpath)
            if err:
                report.orphans.append(
                    OrphanRecord(
                        path=fpath,
                        kind="corrupt_json",
                        size_bytes=fpath.stat().st_size,
                        reason=f"Broken JSON sidecar: {err}",
                    )
                )
                continue
            if not isinstance(obj, dict) or not _is_h3_sidecar_dict(obj):
                continue
            prev_vid = str(obj.get("previous_video") or "")
            end_vid = str(obj.get("end_video") or "")
            companion, prio = _resolve_sidecar_companion_with_priority(
                fpath,
                prev_vid,
                end_vid,
                resolved_roots,
            )
            if companion is None:
                report.orphans.append(
                    OrphanRecord(
                        path=fpath,
                        kind="orphan_json",
                        size_bytes=fpath.stat().st_size,
                        reason="Orphaned H3 JSON sidecar (companion .mp4 missing)",
                        previous_video=prev_vid or end_vid,
                        frames=_safe_int(obj.get("frames"), 0),
                        seed=_safe_int(obj.get("seed")) if obj.get("seed") is not None else None,
                    )
                )
            else:
                existing_prio = sidecar_priority_by_mp4.get(companion, -1)
                if prio > existing_prio:
                    sidecars_by_mp4[companion] = (fpath, obj)
                    sidecar_priority_by_mp4[companion] = prio

    # Build gallery items from discovered MP4 clips
    for mp4 in mp4_files:
        item = _build_gallery_item(mp4, resolved_roots, sidecars_by_mp4.get(mp4), latents_by_mp4.get(mp4, []))
        report.gallery_items.append(item)

    return report


def _relative_display_path(path: Path, roots: Sequence[Path]) -> str:
    for root in roots:
        if path.is_relative_to(root):
            return path.relative_to(root).as_posix()
    return path.name


def _build_gallery_item(
    mp4: Path,
    roots: Sequence[Path],
    sidecar_entry: tuple[Path, dict[str, Any]] | None,
    latents: list[LatentMetadata],
) -> GalleryItem:
    st = mp4.stat()
    mtime_iso = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    item = GalleryItem(
        media_path=mp4,
        rel_path=_relative_display_path(mp4, roots),
        name=mp4.name,
        kind="video",
        size_bytes=st.st_size,
        mtime_iso=mtime_iso,
    )

    lora_sources: list[str] = []

    # 1. Sidecar JSON metadata
    if sidecar_entry is not None:
        sc_path, obj = sidecar_entry
        item.sidecar_file = sc_path.name
        item.prompt = str(obj.get("prompt") or "")
        item.negative_prompt = str(obj.get("negative_prompt") or "")
        if obj.get("seed") is not None:
            item.seed = _safe_int(obj.get("seed"))
        item.width = _safe_int(obj.get("width"), item.width)
        item.height = _safe_int(obj.get("height"), item.height)
        item.frames = _safe_int(obj.get("frames"), item.frames)
        item.fps = _safe_int(obj.get("fps"), item.fps)
        if isinstance(obj.get("include_audio"), bool):
            item.has_audio = obj["include_audio"]
        if obj.get("direction"):
            item.direction = str(obj["direction"])
        if obj.get("steps") is not None:
            item.steps = str(obj["steps"])
        if obj.get("sampler"):
            item.sampler = str(obj["sampler"])
        if obj.get("cfg") is not None:
            item.cfg = str(obj["cfg"])
        if item.prompt:
            lora_sources.append(item.prompt)
        if isinstance(obj.get("infotext"), str):
            lora_sources.append(obj["infotext"])

    # 2. MP4 embedded infotext comment (header-only seek)
    mp4_comment = read_mp4_comment_header_only(mp4)
    if mp4_comment and any(m in mp4_comment for m in _INFOTEXT_MARKERS):
        parsed = parse_infotext(mp4_comment)
        if not item.prompt and parsed.get("prompt"):
            item.prompt = parsed["prompt"]
        if not item.negative_prompt and parsed.get("negative_prompt"):
            item.negative_prompt = parsed["negative_prompt"]
        if item.seed is None and parsed.get("Seed"):
            item.seed = _safe_int(parsed["Seed"])
        if not item.steps and parsed.get("Steps"):
            item.steps = parsed["Steps"]
        if not item.sampler and parsed.get("Sampler"):
            item.sampler = parsed["Sampler"]
        if not item.cfg and parsed.get("CFG scale"):
            item.cfg = parsed["CFG scale"]
        if (not item.width or not item.height) and parsed.get("Size"):
            m_size = re.match(r"(\d+)\s*x\s*(\d+)", parsed["Size"])
            if m_size:
                item.width, item.height = int(m_size.group(1)), int(m_size.group(2))
        if not item.frames and parsed.get("H3 Frames"):
            item.frames = _safe_int(parsed["H3 Frames"])
        if parsed.get("H3 FPS"):
            item.fps = _safe_int(parsed["H3 FPS"], item.fps)
        if item.has_audio is None and parsed.get("H3 Audio"):
            item.has_audio = parsed["H3 Audio"].strip().lower() in ("true", "1", "yes", "on")
        lora_sources.append(mp4_comment)

    # 3. Paired latent checkpoints (.h3cont / .h3full)
    has_cont = False
    has_full = False
    for lat in latents:
        item.latent_files.append(lat.path.name)
        if lat.is_full:
            has_full = True
        else:
            has_cont = True
        if not item.width and lat.width:
            item.width = lat.width
        if not item.height and lat.height:
            item.height = lat.height
        if not item.frames and (lat.total_frames or lat.frames):
            item.frames = lat.total_frames or lat.frames
        if item.seed is None and lat.seed:
            item.seed = lat.seed
        if item.has_audio is None:
            item.has_audio = lat.has_audio
        if not item.direction and lat.direction:
            item.direction = lat.direction
        if lat.window_specs:
            item.window_count = max(item.window_count, len(lat.window_specs))
        if not item.prompt and lat.prompts:
            item.prompt = lat.prompts[0]
        lora_sources.extend(lat.prompts)

    if has_cont and has_full:
        item.latent_kind = "both"
    elif has_full:
        item.latent_kind = "h3full"
    elif has_cont:
        item.latent_kind = "h3cont"
    else:
        item.latent_kind = "none"

    item.loras = extract_lora_tags("\n".join(lora_sources))
    return item


# --- Fast 3-stage duplicate detector (size -> partial SHA-256 -> full SHA-256) ---

def _partial_sha256(path: Path, size: int) -> str:
    """Hash file size + first, middle, and last 64 KiB blocks for fast duplicate pre-filtering."""
    h = hashlib.sha256()
    h.update(struct.pack("<Q", size))
    with path.open("rb") as fh:
        if size <= PARTIAL_HASH_CHUNK * 3:
            while True:
                chunk = fh.read(PARTIAL_HASH_CHUNK)
                if not chunk:
                    break
                h.update(chunk)
        else:
            h.update(fh.read(PARTIAL_HASH_CHUNK))
            mid_offset = (size - PARTIAL_HASH_CHUNK) // 2
            fh.seek(mid_offset)
            h.update(fh.read(PARTIAL_HASH_CHUNK))
            fh.seek(size - PARTIAL_HASH_CHUNK)
            h.update(fh.read(PARTIAL_HASH_CHUNK))
    return h.hexdigest()


def _full_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(FULL_HASH_CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def find_duplicates(
    roots: Sequence[Path],
    *,
    recursive: bool = True,
    extensions: tuple[str, ...] = DUPE_EXTENSIONS,
    exclude_dir: Path | None = None,
) -> list[DuplicateGroup]:
    """Detect exact duplicate checkpoints/LoRAs via size -> partial SHA-256 -> full SHA-256."""
    exts = tuple(e.lower() for e in extensions)
    by_size: dict[int, list[Path]] = {}
    for fpath in _iter_files(roots, recursive=recursive, exclude_dir=exclude_dir):
        if exts and not fpath.name.lower().endswith(exts):
            continue
        try:
            size = fpath.stat().st_size
        except OSError:
            continue
        if size <= 0:
            continue
        by_size.setdefault(size, []).append(fpath)

    by_partial: dict[tuple[int, str], list[Path]] = {}
    for size, candidates in by_size.items():
        if len(candidates) < 2:
            continue
        for fpath in candidates:
            try:
                phash = _partial_sha256(fpath, size)
            except OSError:
                continue
            by_partial.setdefault((size, phash), []).append(fpath)

    groups: list[DuplicateGroup] = []
    for (size, _phash), candidates in by_partial.items():
        if len(candidates) < 2:
            continue
        by_full: dict[str, list[Path]] = {}
        for fpath in candidates:
            try:
                fhash = _full_sha256(fpath)
            except OSError:
                continue
            by_full.setdefault(fhash, []).append(fpath)
        for fhash, dupes in by_full.items():
            if len(dupes) >= 2:
                groups.append(DuplicateGroup(sha256=fhash, size_bytes=size, paths=sorted(dupes)))

    groups.sort(key=lambda g: g.reclaimable_bytes, reverse=True)
    return groups


# --- Safe Quarantine + Manifest + Undo Script (NEVER deletes files) ---

_UNDO_SCRIPT_TEMPLATE = '''#!/usr/bin/env python3
"""Restore files quarantined by h3_orphan_reaper.py using quarantine_manifest.json."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Undo an h3_orphan_reaper quarantine.")
    parser.add_argument("--dry-run", action="store_true", help="Show restores without moving files.")
    parser.add_argument("--force", action="store_true", help="Overwrite if destination already exists.")
    args = parser.parse_args(argv)

    base = Path(__file__).resolve().parent
    manifest_path = base / "quarantine_manifest.json"
    if not manifest_path.is_file():
        print(f"Manifest not found: {manifest_path}", file=sys.stderr)
        return 1

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = data.get("entries", [])
    restored = 0
    skipped = 0
    for entry in entries:
        src = (base / entry["quarantined_rel"]).resolve()
        dst = Path(entry["original_path"])
        if not src.is_relative_to(base) or not src.is_file():
            print(f"[SKIP] Invalid or missing in quarantine: {src}")
            skipped += 1
            continue
        if dst.exists() and not args.force:
            print(f"[SKIP] Destination exists (use --force to overwrite): {dst}")
            skipped += 1
            continue
        if args.dry_run:
            print(f"[DRY-RUN] Would restore {src} -> {dst}")
            restored += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        print(f"[RESTORED] {dst}")
        restored += 1

    print(f"Done: {restored} restored, {skipped} skipped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _unique_quarantine_dest(files_root: Path, rel: Path) -> Path:
    candidate = files_root / rel
    if not candidate.exists():
        return candidate
    stem = candidate.stem
    suffix = candidate.suffix
    name = candidate.name
    for lat_sfx in LATENT_SUFFIXES:
        if name.lower().endswith(lat_sfx):
            stem = name[: -len(lat_sfx)]
            suffix = lat_sfx
            break
    idx = 2
    while True:
        alt = candidate.with_name(f"{stem}_{idx}{suffix}")
        if not alt.exists():
            return alt
        idx += 1


def quarantine_orphans(
    orphans: Sequence[OrphanRecord],
    quarantine_dir: Path,
    scan_roots: Sequence[Path],
) -> tuple[Path, Path, int]:
    """Safely move flagged orphan files into `quarantine_dir` with manifest + undo script.

    NEVER deletes files. Returns `(manifest_path, undo_script_path, moved_count)`.
    """
    qdir = quarantine_dir.resolve()
    files_root = qdir / "files"
    files_root.mkdir(parents=True, exist_ok=True)

    manifest_path = qdir / "quarantine_manifest.json"
    existing_entries: list[dict[str, Any]] = []
    if manifest_path.is_file():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(old, dict) and isinstance(old.get("entries"), list):
                existing_entries = list(old["entries"])
        except ValueError:
            pass

    moved_entries: list[dict[str, Any]] = []
    resolved_roots = [r.resolve() for r in scan_roots]

    for rec in orphans:
        src = rec.path.resolve()
        if not src.is_file():
            continue
        rel_path: Path | None = None
        for idx, root in enumerate(resolved_roots):
            if src.is_relative_to(root):
                sub = src.relative_to(root)
                rel_path = Path(f"root_{idx}") / sub if len(resolved_roots) > 1 else sub
                break
        if rel_path is None:
            rel_path = Path(src.name)

        dest = _unique_quarantine_dest(files_root, rel_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest))
        moved_entries.append({
            "original_path": str(src),
            "quarantined_rel": dest.relative_to(qdir).as_posix(),
            "kind": rec.kind,
            "size_bytes": rec.size_bytes,
            "reason": rec.reason,
            "moved_at": datetime.now(timezone.utc).isoformat(),
        })

    manifest_payload = {
        "schema": "h3_orphan_quarantine_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "quarantine_dir": str(qdir),
        "entries": existing_entries + moved_entries,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    undo_path = qdir / "undo_quarantine.py"
    undo_path.write_text(_UNDO_SCRIPT_TEMPLATE, encoding="utf-8")
    try:
        mode = undo_path.stat().st_mode
        undo_path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        pass

    return manifest_path, undo_path, len(moved_entries)


def undo_quarantine(
    quarantine_dir: Path,
    *,
    dry_run: bool = False,
    force: bool = False,
    print_progress: bool = False,
) -> tuple[int, int]:
    """Restore quarantined files from `quarantine_dir` using `quarantine_manifest.json`."""
    qdir = quarantine_dir.resolve()
    manifest_path = qdir / "quarantine_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Quarantine manifest not found: {manifest_path}")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"Invalid quarantine manifest JSON ({manifest_path}): {exc}") from None
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ValueError(f"Invalid quarantine manifest format ({manifest_path}): expected object with 'entries' list.")
    restored = 0
    skipped = 0
    for entry in data["entries"]:
        if not isinstance(entry, dict):
            if print_progress:
                print(f"[SKIP] Malformed manifest entry: {entry!r}")
            skipped += 1
            continue
        q_rel = entry.get("quarantined_rel")
        orig_raw = entry.get("original_path")
        if not isinstance(q_rel, str) or not isinstance(orig_raw, str):
            if print_progress:
                print(f"[SKIP] Manifest entry missing path fields: {entry!r}")
            skipped += 1
            continue
        src = (qdir / q_rel).resolve()
        dst = Path(orig_raw)
        if not src.is_relative_to(qdir) or not src.is_file():
            if print_progress:
                print(f"[SKIP] Invalid or missing in quarantine: {src}")
            skipped += 1
            continue
        if dst.exists() and not force:
            if print_progress:
                print(f"[SKIP] Destination exists (use --force to overwrite): {dst}")
            skipped += 1
            continue
        if dry_run:
            if print_progress:
                print(f"[DRY-RUN] Would restore {src} -> {dst}")
            restored += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        if print_progress:
            print(f"[RESTORED] {dst}")
        restored += 1
    return restored, skipped


# --- Static Offline XSS-Safe Searchable HTML Gallery ---

def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safely for embedding inside `<script>` (escapes `<`, `>`, `&`, U+2028/2029)."""
    raw = json.dumps(obj, ensure_ascii=True)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def generate_gallery_html(
    items: Sequence[GalleryItem],
    out_path: Path,
    *,
    redact_prompts: bool = False,
    title: str = "MiniMax H3 Output Gallery",
) -> Path:
    """Emit a static, 100% offline, CSP-locked, XSS-safe searchable HTML gallery."""
    out_resolved = out_path.resolve()
    out_resolved.parent.mkdir(parents=True, exist_ok=True)

    payload_items: list[dict[str, Any]] = []
    all_loras: set[str] = set()
    all_resolutions: set[str] = set()

    for it in items:
        res = f"{it.width}x{it.height}" if it.width and it.height else "unknown"
        if res != "unknown":
            all_resolutions.add(res)
        loras_out = [] if redact_prompts else list(it.loras)
        if not redact_prompts:
            for lora in loras_out:
                all_loras.add(lora)
        prompt_out = "[REDACTED]" if redact_prompts else it.prompt
        neg_out = "[REDACTED]" if redact_prompts else it.negative_prompt
        payload_items.append({
            "name": it.name,
            "rel_path": it.rel_path,
            "size_bytes": it.size_bytes,
            "size_human": format_bytes(it.size_bytes),
            "mtime": it.mtime_iso,
            "prompt": prompt_out,
            "negative_prompt": neg_out,
            "loras": loras_out,
            "seed": it.seed,
            "resolution": res,
            "width": it.width,
            "height": it.height,
            "frames": it.frames,
            "fps": it.fps,
            "has_audio": it.has_audio,
            "direction": it.direction,
            "latent_kind": it.latent_kind,
            "latent_files": list(it.latent_files),
            "sidecar_file": it.sidecar_file,
            "steps": it.steps,
            "sampler": it.sampler,
            "cfg": it.cfg,
            "window_count": it.window_count,
        })

    data_blob = _safe_json_for_script({
        "title": title,
        "redacted": bool(redact_prompts),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "loras": sorted(all_loras),
        "resolutions": sorted(all_resolutions),
        "items": payload_items,
    })

    escaped_title = html.escape(title, quote=True)
    redacted_badge = (
        '<span class="badge badge-warn">Prompts Redacted</span>' if redact_prompts else ""
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="{_GALLERY_CSP}">
<title>{escaped_title}</title>
<style>
:root {{
  --bg: #0b0e14;
  --panel: #131926;
  --card: #182032;
  --border: #28344d;
  --text: #e6edf7;
  --muted: #93a4c3;
  --accent: #38bdf8;
  --good: #22c55e;
  --warn: #f59e0b;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  --sans: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: var(--sans);
  line-height: 1.45;
}}
header {{
  padding: 16px 24px;
  background: var(--panel);
  border-bottom: 1px solid var(--border);
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}}
header h1 {{
  margin: 0;
  font-size: 18px;
  letter-spacing: 0.2px;
}}
.meta-row {{
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  color: var(--muted);
}}
.controls {{
  padding: 14px 24px;
  background: var(--panel);
  border-bottom: 1px solid var(--border);
  display: grid;
  grid-template-columns: minmax(200px, 2fr) repeat(5, minmax(120px, 1fr)) auto;
  gap: 10px;
  align-items: center;
}}
@media (max-width: 1080px) {{
  .controls {{ grid-template-columns: 1fr 1fr 1fr; }}
}}
@media (max-width: 720px) {{
  .controls {{ grid-template-columns: 1fr 1fr; }}
}}
input, select, button {{
  background: var(--bg);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 8px 10px;
  font-size: 13px;
  font-family: inherit;
}}
input, select {{ width: 100%; }}
button {{
  cursor: pointer;
  white-space: nowrap;
  background: #1a2438;
}}
button:hover {{
  border-color: var(--accent);
  background: #21304b;
}}
button.btn-sm {{
  padding: 3px 8px;
  font-size: 11px;
  border-radius: 5px;
}}
input:focus, select:focus, button:focus {{
  outline: 1px solid var(--accent);
  border-color: var(--accent);
}}
.summary {{
  padding: 10px 24px;
  font-size: 13px;
  color: var(--muted);
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}}
.grid {{
  padding: 0 24px 32px;
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(340px, 1fr));
  gap: 14px;
}}
.card {{
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  min-width: 0;
}}
.card-head {{
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 8px;
  min-width: 0;
}}
.card-title-box {{
  min-width: 0;
  flex: 1;
}}
.card-title {{
  font-weight: 600;
  font-size: 14px;
  overflow-wrap: anywhere;
}}
.card-path {{
  font-family: var(--mono);
  font-size: 11px;
  color: var(--muted);
  overflow-wrap: anywhere;
}}
.nowrap {{
  white-space: nowrap;
}}
.badges {{
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
}}
.badge {{
  display: inline-block;
  padding: 2px 7px;
  border-radius: 999px;
  font-size: 11px;
  font-family: var(--mono);
  background: #1f2b42;
  color: var(--text);
  border: 1px solid var(--border);
}}
.badge-good {{ background: rgba(34, 197, 94, 0.14); border-color: rgba(34, 197, 94, 0.45); color: #86efac; }}
.badge-warn {{ background: rgba(245, 158, 11, 0.16); border-color: rgba(245, 158, 11, 0.45); color: #fcd34d; }}
.badge-accent {{ background: rgba(56, 189, 248, 0.14); border-color: rgba(56, 189, 248, 0.45); color: #7dd3fc; }}
.prompt-wrap {{
  display: flex;
  flex-direction: column;
  gap: 4px;
}}
.prompt-box {{
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 8px 10px;
  font-size: 12px;
  white-space: pre-wrap;
  word-break: break-word;
  max-height: 120px;
  overflow-y: auto;
}}
.card-actions {{
  display: flex;
  justify-content: flex-end;
  gap: 6px;
}}
.kv-row {{
  margin-top: auto;
  display: flex;
  flex-wrap: wrap;
  gap: 4px 10px;
  font-family: var(--mono);
  font-size: 11px;
  color: var(--muted);
}}
.empty {{
  grid-column: 1 / -1;
  text-align: center;
  padding: 40px 16px;
  color: var(--muted);
  border: 1px dashed var(--border);
  border-radius: 10px;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 12px;
}}
</style>
</head>
<body>
<header>
  <div>
    <h1>{escaped_title}</h1>
    <div class="meta-row">
      <span class="badge badge-good">100% Offline &amp; CSP-Locked</span>
      {redacted_badge}
      <span id="generatedAt"></span>
    </div>
  </div>
  <div class="meta-row" id="headerStats"></div>
</header>

<section class="controls" aria-label="Gallery filters">
  <input id="filterQuery" type="search" placeholder="Search prompt, filename, LoRA, seed..." aria-label="Search prompt or filename">
  <select id="filterLora" aria-label="Filter by LoRA">
    <option value="">All LoRAs</option>
  </select>
  <input id="filterSeed" type="text" placeholder="Filter seed..." aria-label="Filter by seed">
  <select id="filterRes" aria-label="Filter by resolution">
    <option value="">All resolutions</option>
  </select>
  <select id="filterLatent" aria-label="Filter by latent availability">
    <option value="all">All latent states</option>
    <option value="any">Has latent (.h3cont / .h3full)</option>
    <option value="h3full">Full clip (.h3full)</option>
    <option value="h3cont">Continuation (.h3cont)</option>
    <option value="none">No latent</option>
  </select>
  <select id="sortBy" aria-label="Sort clips">
    <option value="date_desc">Sort: Newest</option>
    <option value="date_asc">Sort: Oldest</option>
    <option value="size_desc">Sort: Largest</option>
    <option value="size_asc">Sort: Smallest</option>
    <option value="name_asc">Sort: Name A–Z</option>
    <option value="frames_desc">Sort: Most frames</option>
  </select>
  <button id="clearFilters" type="button">Clear filters</button>
</section>

<div class="summary">
  <span id="resultCount">Loading...</span>
  <span id="latentSummary"></span>
</div>

<main id="galleryGrid" class="grid"></main>

<script id="gallery-data" type="application/json">{data_blob}</script>
<script>
(function () {{
  "use strict";
  const rawEl = document.getElementById("gallery-data");
  const data = JSON.parse(rawEl.textContent || "{{}}");
  const items = Array.isArray(data.items) ? data.items : [];
  const isRedacted = Boolean(data.redacted);

  const qInput = document.getElementById("filterQuery");
  const loraSelect = document.getElementById("filterLora");
  const seedInput = document.getElementById("filterSeed");
  const resSelect = document.getElementById("filterRes");
  const latentSelect = document.getElementById("filterLatent");
  const sortSelect = document.getElementById("sortBy");
  const clearBtn = document.getElementById("clearFilters");
  const grid = document.getElementById("galleryGrid");
  const resultCount = document.getElementById("resultCount");
  const latentSummary = document.getElementById("latentSummary");
  const headerStats = document.getElementById("headerStats");
  const generatedAt = document.getElementById("generatedAt");

  generatedAt.textContent = data.generated_at ? ("Generated " + data.generated_at) : "";
  headerStats.textContent = items.length + " clips indexed";

  for (const lora of (data.loras || [])) {{
    const opt = document.createElement("option");
    opt.value = lora;
    opt.textContent = lora;
    loraSelect.appendChild(opt);
  }}
  for (const res of (data.resolutions || [])) {{
    const opt = document.createElement("option");
    opt.value = res;
    opt.textContent = res;
    resSelect.appendChild(opt);
  }}

  function makeBadge(text, cls) {{
    const span = document.createElement("span");
    span.className = cls ? ("badge " + cls) : "badge";
    span.textContent = text;
    return span;
  }}

  function matchesLatent(item, mode) {{
    if (mode === "all") return true;
    if (mode === "any") return item.latent_kind !== "none";
    if (mode === "h3full") return item.latent_kind === "h3full" || item.latent_kind === "both";
    if (mode === "h3cont") return item.latent_kind === "h3cont" || item.latent_kind === "both";
    if (mode === "none") return item.latent_kind === "none";
    return true;
  }}

  function clearAllFilters() {{
    qInput.value = "";
    loraSelect.value = "";
    seedInput.value = "";
    resSelect.value = "";
    latentSelect.value = "all";
    render();
  }}

  function compareItems(a, b, mode) {{
    if (mode === "date_asc") return String(a.mtime || "").localeCompare(String(b.mtime || ""));
    if (mode === "date_desc") return String(b.mtime || "").localeCompare(String(a.mtime || ""));
    if (mode === "size_desc") return (b.size_bytes || 0) - (a.size_bytes || 0);
    if (mode === "size_asc") return (a.size_bytes || 0) - (b.size_bytes || 0);
    if (mode === "frames_desc") return (b.frames || 0) - (a.frames || 0);
    return String(a.name || "").localeCompare(String(b.name || ""));
  }}

  function render() {{
    const q = (qInput.value || "").trim().toLowerCase();
    const lora = loraSelect.value || "";
    const seed = (seedInput.value || "").trim();
    const res = resSelect.value || "";
    const lat = latentSelect.value || "all";
    const sortMode = sortSelect.value || "date_desc";

    const filtered = items.filter((item) => {{
      if (lora && !(item.loras || []).includes(lora)) return false;
      if (seed && String(item.seed ?? "") !== seed) return false;
      if (res && item.resolution !== res) return false;
      if (!matchesLatent(item, lat)) return false;
      if (q) {{
        const hay = [
          item.name || "",
          item.rel_path || "",
          item.prompt || "",
          item.negative_prompt || "",
          String(item.seed ?? ""),
          (item.loras || []).join(" "),
        ].join("\\n").toLowerCase();
        if (!hay.includes(q)) return false;
      }}
      return true;
    }});
    filtered.sort((a, b) => compareItems(a, b, sortMode));

    const withLatent = filtered.filter((i) => i.latent_kind !== "none").length;
    resultCount.textContent = "Showing " + filtered.length + " of " + items.length + " clips";
    latentSummary.textContent = withLatent + " with saved clean latents";

    grid.textContent = "";
    if (!filtered.length) {{
      const empty = document.createElement("div");
      empty.className = "empty";
      const msg = document.createElement("div");
      msg.textContent = "No clips match the current filters.";
      const resetBtn = document.createElement("button");
      resetBtn.type = "button";
      resetBtn.textContent = "Clear filters";
      resetBtn.addEventListener("click", clearAllFilters);
      empty.appendChild(msg);
      empty.appendChild(resetBtn);
      grid.appendChild(empty);
      return;
    }}

    for (const item of filtered) {{
      const card = document.createElement("article");
      card.className = "card";

      const head = document.createElement("div");
      head.className = "card-head";
      const titleBox = document.createElement("div");
      titleBox.className = "card-title-box";
      const titleEl = document.createElement("div");
      titleEl.className = "card-title";
      titleEl.textContent = item.name;
      const pathEl = document.createElement("div");
      pathEl.className = "card-path";
      const relSpan = document.createElement("span");
      relSpan.textContent = item.rel_path;
      const sepSpan = document.createElement("span");
      sepSpan.textContent = " · ";
      const sizeSpan = document.createElement("span");
      sizeSpan.className = "nowrap";
      sizeSpan.textContent = item.size_human;
      pathEl.appendChild(relSpan);
      pathEl.appendChild(sepSpan);
      pathEl.appendChild(sizeSpan);
      titleBox.appendChild(titleEl);
      titleBox.appendChild(pathEl);
      head.appendChild(titleBox);
      card.appendChild(head);

      const badges = document.createElement("div");
      badges.className = "badges";
      if (item.resolution && item.resolution !== "unknown") {{
        badges.appendChild(makeBadge(item.resolution, "badge-accent"));
      }}
      if (item.frames) {{
        badges.appendChild(makeBadge(item.frames + "f @ " + (item.fps || 24) + "fps", ""));
      }}
      if (item.seed !== null && item.seed !== undefined) {{
        badges.appendChild(makeBadge("Seed " + item.seed, ""));
      }}
      if (item.latent_kind === "both") {{
        badges.appendChild(makeBadge(".h3cont + .h3full", "badge-good"));
      }} else if (item.latent_kind === "h3full") {{
        badges.appendChild(makeBadge(".h3full", "badge-good"));
      }} else if (item.latent_kind === "h3cont") {{
        badges.appendChild(makeBadge(".h3cont", "badge-good"));
      }} else {{
        badges.appendChild(makeBadge("No latent", "badge-warn"));
      }}
      if (item.has_audio === true) {{
        badges.appendChild(makeBadge("Audio", ""));
      }}
      if (item.direction) {{
        badges.appendChild(makeBadge(item.direction, ""));
      }}
      card.appendChild(badges);

      if (item.prompt) {{
        const pwrap = document.createElement("div");
        pwrap.className = "prompt-wrap";
        const pbox = document.createElement("div");
        pbox.className = "prompt-box";
        pbox.textContent = item.prompt;
        pwrap.appendChild(pbox);
        if (!isRedacted) {{
          const act = document.createElement("div");
          act.className = "card-actions";
          const copyBtn = document.createElement("button");
          copyBtn.type = "button";
          copyBtn.className = "btn-sm copy-prompt-btn";
          copyBtn.textContent = "Copy prompt";
          copyBtn.addEventListener("click", () => {{
            const text = item.prompt;
            if (navigator.clipboard && navigator.clipboard.writeText) {{
              navigator.clipboard.writeText(text).catch(() => {{}});
            }}
            copyBtn.textContent = "Copied!";
            setTimeout(() => {{ copyBtn.textContent = "Copy prompt"; }}, 1200);
          }});
          act.appendChild(copyBtn);
          pwrap.appendChild(act);
        }}
        card.appendChild(pwrap);
      }}

      if (item.loras && item.loras.length) {{
        const lrow = document.createElement("div");
        lrow.className = "badges";
        for (const tag of item.loras) {{
          lrow.appendChild(makeBadge(tag, "badge-accent"));
        }}
        card.appendChild(lrow);
      }}

      const kv = document.createElement("div");
      kv.className = "kv-row";
      const parts = [];
      if (item.steps) parts.push("Steps " + item.steps);
      if (item.sampler) parts.push(item.sampler);
      if (item.cfg) parts.push("CFG " + item.cfg);
      if (item.window_count) parts.push(item.window_count + " win");
      if (item.mtime) parts.push(item.mtime);
      parts.forEach((txt, idx) => {{
        const sp = document.createElement("span");
        sp.className = "nowrap";
        sp.textContent = idx < parts.length - 1 ? (txt + " ·") : txt;
        kv.appendChild(sp);
      }});
      card.appendChild(kv);

      grid.appendChild(card);
    }}
  }}

  qInput.addEventListener("input", render);
  loraSelect.addEventListener("change", render);
  seedInput.addEventListener("input", render);
  resSelect.addEventListener("change", render);
  latentSelect.addEventListener("change", render);
  sortSelect.addEventListener("change", render);
  clearBtn.addEventListener("click", clearAllFilters);
  render();
}})();
</script>
</body>
</html>
"""
    out_resolved.write_text(html_doc, encoding="utf-8")
    return out_resolved


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="h3_orphan_reaper",
        description=(
            "Scan Forge Neo / MiniMax H3 output directories for orphaned "
            ".h3cont.safetensors/.h3full.safetensors latents, broken .json sidecars, "
            "duplicate checkpoints/videos, and build an offline gallery. "
            "DRY-RUN by default — never deletes files."
        ),
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="One or more output/model directories to scan.",
    )
    parser.add_argument(
        "--quarantine",
        type=Path,
        default=None,
        help="Move flagged orphan files safely into this quarantine directory (writes manifest + undo script).",
    )
    parser.add_argument(
        "--undo",
        type=Path,
        default=None,
        help="Restore files from an existing quarantine directory (expects quarantine_manifest.json) and exit.",
    )
    parser.add_argument(
        "--find-dupes",
        action="store_true",
        help="Find exact duplicate checkpoints/LoRAs/.mp4 videos via fast size -> partial + full SHA-256.",
    )
    parser.add_argument(
        "--gallery",
        type=Path,
        default=None,
        help="Generate a static, offline, XSS-safe searchable HTML gallery at this path.",
    )
    parser.add_argument(
        "--redact-prompts",
        action="store_true",
        help="Redact prompt, negative prompt, and extracted LoRA tags in the generated HTML gallery.",
    )
    parser.add_argument(
        "--json-report",
        type=Path,
        default=None,
        help="Write a structured JSON scan report to this path.",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Only scan top-level files in each target directory.",
    )
    return parser


def _print_summary(report: ScanReport, *, mode: str) -> None:
    print(f"=== MiniMax H3 Orphan Reaper [{mode}] ===")
    print(f"Roots scanned : {', '.join(str(r) for r in report.roots)}")
    print(
        f"Summary       : {report.scanned_videos} videos | "
        f"{report.scanned_latents} latents ({report.valid_latents} paired) | "
        f"{report.scanned_sidecars} JSON sidecars"
    )
    if report.scanned_latents == 0 and report.bare_latent_count > 0:
        print(
            f"Hint          : Found {report.bare_latent_count} bare .h3cont/.h3full file(s); "
            f"expected suffixes are {CONT_SUFFIX} / {FULL_SUFFIX}."
        )
    print(f"Flagged items : {len(report.orphans)} ({format_bytes(report.orphan_bytes)})")
    for rec in report.orphans:
        print(f"  [{rec.kind}] {rec.path} ({format_bytes(rec.size_bytes)}) — {rec.reason}")
    if report.duplicates:
        total_reclaim = sum(g.reclaimable_bytes for g in report.duplicates)
        print(
            f"Duplicate sets: {len(report.duplicates)} "
            f"(reclaimable {format_bytes(total_reclaim)})"
        )
        orphan_paths = {rec.path.resolve() for rec in report.orphans}
        overlap_paths: set[Path] = set()
        for grp in report.duplicates:
            print(f"  [dupe {grp.sha256[:12]}] {format_bytes(grp.size_bytes)} x {len(grp.paths)}:")
            for p in grp.paths:
                print(f"    - {p}")
                if p.resolve() in orphan_paths:
                    overlap_paths.add(p.resolve())
        if overlap_paths:
            print(
                f"Note          : {len(overlap_paths)} duplicate file(s) also appear in Flagged items "
                "(do not sum orphan and duplicate byte totals)."
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.undo is not None:
        try:
            restored, skipped = undo_quarantine(args.undo, print_progress=True)
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(
                f"Error: {exc}\n"
                "Expected a quarantine directory containing quarantine_manifest.json "
                "(or run its undo_quarantine.py script with --dry-run / --force).",
                file=sys.stderr,
            )
            return 1
        print(f"Undo quarantine ({args.undo}): {restored} restored, {skipped} skipped.")
        return 0

    if not args.paths:
        parser.error("At least one directory path is required (or pass --undo <quarantine_dir>).")

    for raw_root in args.paths:
        if not raw_root.exists():
            print(f"Error: scan path does not exist: {raw_root}", file=sys.stderr)
            return 2
        if not raw_root.is_dir():
            print(f"Error: scan path is not a directory: {raw_root}", file=sys.stderr)
            return 2

    recursive = not args.no_recursive
    qdir = args.quarantine.resolve() if args.quarantine is not None else None
    if qdir is not None:
        for raw_root in args.paths:
            if raw_root.resolve().is_relative_to(qdir):
                parser.error(
                    f"--quarantine ({qdir}) cannot be a scan root or parent of a scan root ({raw_root}). "
                    "Choose a dedicated quarantine directory."
                )
    report = scan_outputs(args.paths, recursive=recursive, exclude_dir=qdir)

    if args.find_dupes:
        report.duplicates = find_duplicates(args.paths, recursive=recursive, exclude_dir=qdir)

    mode = "QUARANTINE" if qdir is not None else "DRY-RUN"
    _print_summary(report, mode=mode)

    if qdir is not None:
        manifest_path, undo_path, moved = quarantine_orphans(report.orphans, qdir, report.roots)
        print(f"Quarantined {moved} file(s) -> {qdir}")
        print(f"Manifest : {manifest_path}")
        print(f"Undo CLI : {undo_path}")
    elif report.orphans:
        print("Dry-run only: no files were moved or deleted. Pass --quarantine <dir> to quarantine orphans.")

    if args.gallery is not None:
        gallery_path = generate_gallery_html(
            report.gallery_items,
            args.gallery,
            redact_prompts=bool(args.redact_prompts),
        )
        print(f"Gallery  : {gallery_path} ({len(report.gallery_items)} items)")

    if args.json_report is not None:
        payload = {
            "mode": mode,
            "roots": [str(r) for r in report.roots],
            "scanned_videos": report.scanned_videos,
            "scanned_latents": report.scanned_latents,
            "valid_latents": report.valid_latents,
            "scanned_sidecars": report.scanned_sidecars,
            "orphan_bytes": report.orphan_bytes,
            "orphans": [{**asdict(o), "path": str(o.path)} for o in report.orphans],
            "duplicates": [
                {
                    "sha256": g.sha256,
                    "size_bytes": g.size_bytes,
                    "reclaimable_bytes": g.reclaimable_bytes,
                    "paths": [str(p) for p in g.paths],
                }
                for g in report.duplicates
            ],
        }
        out_json = args.json_report.resolve()
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
