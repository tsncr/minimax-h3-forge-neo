#!/usr/bin/env python3
"""Offline baker: merge one or more LoRA/PDD safetensors into a MiniMax H3 INT8 ConvRot checkpoint.

Because ConvRot's regular Hadamard rotation H is linear, for any rotated INT8 layer we compute:
    W_rot_new = dequant(W_rot_int8) + (delta_W @ H^T)
and re-quantize W_rot_new symmetrically to INT8 in-place, preserving `comfy_quant` metadata and
never un-rotating the base weights. Float layers (such as FP32 `final_layer.video_out` /
`audio_out` PDD head banks and FP16 `adaln_proj.linear`) are merged directly in FP32 and cast
back to the base tensor's dtype.

Requires only `torch`, `safetensors`, and the Python standard library so it can run directly
with Forge Neo's venv Python from any working directory.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

_HADAMARD_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}

_LORA_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.")
_BASE_PREFIX_ANCHOR = "video_patch_proj.weight"

# Ordered longest suffix first so compound suffixes match before shorter ones.
_SUFFIX_OPS: tuple[tuple[str, str], ...] = (
    (".lora_A.default.weight", "lora_down"),
    (".lora_B.default.weight", "lora_up"),
    (".lora_down.weight", "lora_down"),
    (".lora_up.weight", "lora_up"),
    (".lora_A.weight", "lora_down"),
    (".lora_B.weight", "lora_up"),
    (".reshape_weight", "reshape_weight"),
    (".set_weight", "set_weight"),
    (".set_bias", "set_bias"),
    (".lora_down", "lora_down"),
    (".lora_up", "lora_up"),
    (".diff_b", "diff_b"),
    (".alpha", "alpha"),
    (".diff", "diff"),
)

_UNSUPPORTED_SUFFIXES: tuple[str, ...] = (
    ".dora_scale",
    ".lora_mid.weight",
    ".hada_w1_a",
    ".lokr_w1",
)

_BLOCK_RE = re.compile(r"^transformer_blocks\.(\d+)\.(.+)$")
_REFINER_RE = re.compile(r"^token_refiner\.refiner_blocks\.(\d+)\.(.+)$")

_QKV_PARTS = {"attn.to_q": 0, "attn.to_k": 1, "attn.to_v": 2}
_DIFFUSERS_FINAL = {
    "norm_out.linear": "final_layer.adaln_proj.linear",
    "norm_out.norm": "final_layer.norm",
    "proj_out": "final_layer.video_out",
    "audio_proj_out": "final_layer.audio_out",
}

_PDD_FINAL_STEMS = ("final_layer.video_out", "final_layer.audio_out")


@dataclass
class PatchOp:
    """One validated patch targeting a single tensor key in the base checkpoint."""

    kind: str  # "lora", "diff", "diff_b", "set_weight", "set_bias"
    lora_index: int
    target_key: str
    raw_stem: str
    strength: float
    keys: dict[str, str]  # role -> safetensors key inside lora file
    scale: float = 1.0  # for "lora": strength * (alpha / rank)
    reshape: tuple[int, ...] | None = None
    row_slice: tuple[int, int] | None = None
    swap_halves: bool = False
    output_shape: tuple[int, ...] | None = None


@dataclass
class BakeSummary:
    device: str
    convrot_layers: int = 0
    plain_int8_layers: int = 0
    float_layers: int = 0
    unchanged_tensors: int = 0
    pdd_heads: dict[str, int] = field(default_factory=dict)
    rel_rmses: list[float] = field(default_factory=list)
    unmatched_keys: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0
    output_bytes: int = 0

    @property
    def mean_rel_rmse(self) -> float:
        return sum(self.rel_rmses) / len(self.rel_rmses) if self.rel_rmses else 0.0

    @property
    def max_rel_rmse(self) -> float:
        return max(self.rel_rmses) if self.rel_rmses else 0.0


def regular_hadamard(size: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Normalized regular Hadamard matrix matching forge_h3.native.ph3.regular_hadamard."""
    dev = torch.device(device)
    key = (int(size), dev)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    if size < 4 or (size & (size - 1)) != 0 or round(math.log(size, 4)) != math.log(size, 4):
        raise ValueError(f"ConvRot group size must be a power of 4, got {size}")
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=torch.float32,
        device=dev,
    )
    h = h4
    while h.shape[0] < size:
        h = torch.kron(h, h4)
    h = h / math.sqrt(size)
    _HADAMARD_CACHE[key] = h
    return h


def rotate_convrot(
    weight: torch.Tensor,
    group_size: int,
    h: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply ConvRot block-diagonal Hadamard rotation W_rot = W @ H^T along the input axis."""
    if weight.ndim != 2:
        raise ValueError(f"ConvRot expects a 2D weight matrix, got shape {tuple(weight.shape)}")
    if weight.shape[1] % group_size != 0:
        raise ValueError(
            f"Weight input dim {weight.shape[1]} is not divisible by ConvRot group size {group_size}"
        )
    if h is None:
        h = regular_hadamard(group_size, weight.device)
    w = weight.to(torch.float32)
    h_t = h.to(device=w.device, dtype=torch.float32).T
    return (w.reshape(w.shape[0], -1, group_size) @ h_t).reshape(w.shape)


def quantize_int8_symmetric(
    w_rot: torch.Tensor,
    scale_shape: tuple[int, ...],
    scale_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetrically quantize a float32 matrix to INT8 with per-row or scalar scale."""
    w = w_rot.to(torch.float32)
    per_row = (
        len(scale_shape) >= 1
        and scale_shape[0] == w.shape[0]
        and math.prod(scale_shape) == w.shape[0]
    )
    if per_row:
        row_max = w.abs().amax(dim=1, keepdim=True)
        scale = torch.where(row_max > 0, row_max / 127.0, torch.ones_like(row_max))
        q = (w / scale).round().clamp(-127.0, 127.0).to(torch.int8)
        return q, scale.reshape(scale_shape).to(scale_dtype)

    if math.prod(scale_shape) != 1:
        raise ValueError(
            f"Unsupported INT8 scale shape {scale_shape} for weight shape {tuple(w.shape)}"
        )
    abs_max = w.abs().amax()
    scale_val = (abs_max / 127.0) if float(abs_max) > 0.0 else torch.ones((), device=w.device, dtype=torch.float32)
    q = (w / scale_val).round().clamp(-127.0, 127.0).to(torch.int8)
    return q, scale_val.reshape(scale_shape).to(scale_dtype)


def _parse_quant_config(tensor: torch.Tensor) -> dict:
    return json.loads(bytes(tensor.to(torch.uint8).cpu().flatten().tolist()).decode("utf-8"))


def _zero_pad_to_shape(tensor: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    if tuple(tensor.shape) == tuple(target_shape):
        return tensor
    if len(tensor.shape) != len(target_shape) or any(t < b for t, b in zip(target_shape, tensor.shape)):
        raise ValueError(f"Cannot zero-pad shape {tuple(tensor.shape)} to {tuple(target_shape)}")
    out = torch.zeros(target_shape, dtype=tensor.dtype, device=tensor.device)
    slices = tuple(slice(0, s) for s in tensor.shape)
    out[slices] = tensor
    return out


def _swap_halves(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.shape[0] % 2 != 0:
        raise ValueError(f"Cannot swap row halves of tensor with odd row count {tensor.shape[0]}")
    half = tensor.shape[0] // 2
    return torch.cat((tensor[half:], tensor[:half]), dim=0)


def _strip_leading_prefix(key: str) -> str:
    for prefix in _LORA_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def _detect_base_prefix(base_keys: set[str]) -> str:
    for key in sorted(base_keys):
        if key == _BASE_PREFIX_ANCHOR:
            return ""
        if key.endswith("." + _BASE_PREFIX_ANCHOR):
            return key[: -len(_BASE_PREFIX_ANCHOR)]
    return ""


def _split_suffix(key: str) -> tuple[str, str] | None:
    for bad in _UNSUPPORTED_SUFFIXES:
        if key.endswith(bad):
            raise ValueError(
                f"Unsupported adapter tensor '{key}' (suffix '{bad}'). "
                "Only plain LoRA, diff/diff_b, and set_weight/set_bias patches are supported."
            )
    for suffix, op in _SUFFIX_OPS:
        if key.endswith(suffix):
            stem = key[: -len(suffix)]
            if op == "diff" and stem.endswith(".bias"):
                return stem[: -len(".bias")], "diff_b"
            if op in ("set_weight", "diff") and stem.endswith(".weight"):
                stem = stem[: -len(".weight")]
            elif op in ("set_bias", "diff_b") and stem.endswith(".bias"):
                stem = stem[: -len(".bias")]
            return stem, op
    return None


def _resolve_target(
    bare_stem: str,
    is_bias: bool,
    bare_to_base: dict[str, str],
    base_shapes: dict[str, tuple[int, ...]],
) -> tuple[str, tuple[int, int] | None, bool] | None:
    """Resolve a prefix-stripped LoRA stem to (base_key, row_slice, swap_halves)."""
    ext = ".bias" if is_bias else ".weight"
    direct_bare = bare_stem + ext
    if direct_bare in bare_to_base:
        return bare_to_base[direct_bare], None, False

    if bare_stem in _DIFFUSERS_FINAL:
        mapped = _DIFFUSERS_FINAL[bare_stem] + ext
        if mapped in bare_to_base:
            return bare_to_base[mapped], None, False

    block_prefix = None
    child = None
    m = _BLOCK_RE.match(bare_stem)
    if m is not None:
        block_prefix = f"blocks.{m.group(1)}."
        child = m.group(2)
    else:
        m = _REFINER_RE.match(bare_stem)
        if m is not None:
            block_prefix = f"token_refiner.blocks.{m.group(1)}."
            child = m.group(2)

    if block_prefix is None or child is None:
        return None

    if child in _QKV_PARTS:
        part_idx = _QKV_PARTS[child]
        target_bare = f"{block_prefix}attn.qkv_proj{ext}"
        if target_bare not in bare_to_base:
            return None
        target_key = bare_to_base[target_bare]
        rows = base_shapes[target_key][0]
        if rows % 3 != 0:
            raise ValueError(f"Fused qkv projection {target_key} rows ({rows}) not divisible by 3")
        inner = rows // 3
        return target_key, (part_idx * inner, (part_idx + 1) * inner), False

    if child == "attn.to_out.0":
        target_bare = f"{block_prefix}attn.out_proj{ext}"
        if target_bare in bare_to_base:
            return bare_to_base[target_bare], None, False
    elif child == "ff.net.0.proj":
        target_bare = f"{block_prefix}mlp.fc1{ext}"
        if target_bare in bare_to_base:
            return bare_to_base[target_bare], None, True
    elif child == "ff.net.2":
        target_bare = f"{block_prefix}mlp.fc2{ext}"
        if target_bare in bare_to_base:
            return bare_to_base[target_bare], None, False

    return None


def _expected_shape(
    base_shape: tuple[int, ...],
    row_slice: tuple[int, int] | None,
) -> tuple[int, ...]:
    if row_slice is None:
        return base_shape
    return (row_slice[1] - row_slice[0], *base_shape[1:])


def _adaln_mismatch_hint(target_key: str, patch_in: int, base_in: int) -> str:
    if "adaln_proj.linear.weight" not in target_key or patch_in == base_in:
        return ""
    if base_in <= 256 < patch_in:
        return (
            " Hint: this looks like a full-build adaLN LoRA (width "
            f"{patch_in}) applied to a pruned curve checkpoint (rank {base_in}). "
            "Use the *_pruned_comfy.safetensors variant."
        )
    if patch_in <= 256 < base_in:
        return (
            " Hint: this looks like a pruned adaLN LoRA (rank "
            f"{patch_in}) applied to a full checkpoint (width {base_in}). "
            "Use the non-pruned *_comfy.safetensors variant."
        )
    return ""


def _validate_patch_shape(
    op: PatchOp,
    base_shape: tuple[int, ...],
    lora_shapes: dict[str, tuple[int, ...]],
    base_is_quantized: bool,
) -> None:
    expected = _expected_shape(base_shape, op.row_slice)

    if op.kind == "lora":
        down_shape = lora_shapes[op.keys["lora_down"]]
        up_shape = lora_shapes[op.keys["lora_up"]]
        if len(down_shape) != 2 or len(up_shape) != 2:
            raise ValueError(
                f"LoRA '{op.raw_stem}' expects 2D matrices, got down={down_shape}, up={up_shape}"
            )
        if up_shape[1] != down_shape[0]:
            raise ValueError(
                f"LoRA '{op.raw_stem}' rank mismatch: up={up_shape}, down={down_shape}"
            )
        if op.reshape is not None:
            if math.prod(op.reshape) != up_shape[0] * down_shape[1]:
                raise ValueError(
                    f"LoRA '{op.raw_stem}' reshape_weight {op.reshape} does not match "
                    f"up @ down product ({up_shape[0]} x {down_shape[1]})"
                )
            if base_is_quantized and op.reshape != base_shape:
                raise ValueError(
                    f"Cannot reshape quantized layer '{op.target_key}' from {base_shape} to {op.reshape}"
                )
            if op.row_slice is not None:
                raise ValueError(
                    f"Cannot combine reshape_weight with fused row slice on '{op.target_key}'"
                )
            if len(op.reshape) != len(base_shape) or any(r < b for r, b in zip(op.reshape, base_shape)):
                raise ValueError(
                    f"LoRA '{op.raw_stem}' reshape_weight {op.reshape} cannot expand base shape {base_shape}"
                )
        else:
            delta_shape = (up_shape[0], down_shape[1])
            if len(expected) == 1 and delta_shape == (expected[0], 1):
                return
            if delta_shape != expected:
                hint = _adaln_mismatch_hint(op.target_key, delta_shape[1], expected[1])
                raise ValueError(
                    f"Shape mismatch for '{op.raw_stem}' -> '{op.target_key}': "
                    f"LoRA delta is {delta_shape}, expected {expected}.{hint}"
                )
        return

    tensor_key = op.keys[op.kind]
    t_shape = lora_shapes[tensor_key]
    if op.row_slice is not None:
        if t_shape != expected:
            raise ValueError(
                f"Shape mismatch for '{tensor_key}' -> '{op.target_key}'[{op.row_slice[0]}:{op.row_slice[1]}]: "
                f"got {t_shape}, expected {expected}"
            )
        return
    if t_shape == base_shape:
        return
    if base_is_quantized:
        raise ValueError(
            f"Shape mismatch for '{tensor_key}' -> quantized '{op.target_key}': "
            f"got {t_shape}, expected {base_shape}"
        )
    if len(t_shape) == len(base_shape) and all(t >= b for t, b in zip(t_shape, base_shape)):
        # Allow PDD head-bank expansion (e.g. [96, 5376] -> [3072, 5376] or [96] -> [3072]).
        return
    hint = ""
    if len(t_shape) == 2 and len(base_shape) == 2:
        hint = _adaln_mismatch_hint(op.target_key, t_shape[1], base_shape[1])
    raise ValueError(
        f"Shape mismatch for '{tensor_key}' -> '{op.target_key}': got {t_shape}, expected {base_shape}.{hint}"
    )


def parse_lora_patches(
    base_keys: set[str],
    base_shapes: dict[str, tuple[int, ...]],
    lora_paths: list[str | Path],
    strengths: list[float],
    *,
    allow_unmatched: bool = False,
) -> tuple[dict[str, list[PatchOp]], list[str]]:
    """Parse and validate all LoRA/PDD patches across one or more safetensors files."""
    if len(strengths) == 1 and len(lora_paths) > 1:
        strengths = strengths * len(lora_paths)
    elif len(strengths) != len(lora_paths):
        raise ValueError(
            f"Got {len(lora_paths)} --lora file(s) but {len(strengths)} --strength value(s). "
            "Pass either a single --strength or one per --lora."
        )

    base_prefix = _detect_base_prefix(base_keys)
    bare_to_base = {k[len(base_prefix):]: k for k in base_keys if k.startswith(base_prefix)}

    grouped_ops: dict[str, list[PatchOp]] = {}
    unmatched: list[str] = []

    for lora_idx, (lora_path, strength) in enumerate(zip(lora_paths, strengths)):
        strength = float(strength)
        with safe_open(str(lora_path), framework="pt", device="cpu") as f:
            lora_keys = list(f.keys())
            lora_shapes = {k: tuple(int(d) for d in f.get_slice(k).get_shape()) for k in lora_keys}

            lora_groups: dict[str, dict[str, str]] = {}
            standalone: list[tuple[str, str, str]] = []  # (stem, op, raw_key)

            for raw_key in lora_keys:
                stripped = _strip_leading_prefix(raw_key)
                parsed = _split_suffix(stripped)
                if parsed is None:
                    unmatched.append(raw_key)
                    continue
                stem, op = parsed
                if op in ("lora_down", "lora_up", "alpha", "reshape_weight"):
                    lora_groups.setdefault(stem, {})[op] = raw_key
                else:
                    standalone.append((stem, op, raw_key))

            for stem, roles in sorted(lora_groups.items()):
                has_down = "lora_down" in roles
                has_up = "lora_up" in roles
                if has_down != has_up:
                    raise ValueError(
                        f"Incomplete LoRA pair for '{stem}' in '{lora_path}': found roles {sorted(roles)}"
                    )
                if not has_down:
                    # Orphan alpha or reshape_weight without LoRA weights.
                    unmatched.extend(roles.values())
                    continue

                if stem.endswith(".bias"):
                    resolved = _resolve_target(stem[: -len(".bias")], True, bare_to_base, base_shapes)
                elif stem.endswith(".weight"):
                    resolved = _resolve_target(stem[: -len(".weight")], False, bare_to_base, base_shapes)
                else:
                    resolved = _resolve_target(stem, False, bare_to_base, base_shapes)
                if resolved is None:
                    unmatched.extend(roles.values())
                    continue
                target_key, row_slice, swap_halves = resolved
                down_shape = lora_shapes[roles["lora_down"]]
                rank = float(down_shape[0])
                alpha_val = float(f.get_tensor(roles["alpha"]).float().item()) if "alpha" in roles else None
                scale = strength * (alpha_val / rank if alpha_val is not None else 1.0)
                if "reshape_weight" in roles:
                    rt = f.get_tensor(roles["reshape_weight"])
                    if rt.ndim != 1 or rt.numel() == 0:
                        raise ValueError(
                            f"LoRA '{stem}' reshape_weight must be a non-empty 1D shape tensor, "
                            f"got shape {tuple(rt.shape)}"
                        )
                    reshape = tuple(int(v) for v in rt.tolist())
                    if any(v <= 0 for v in reshape):
                        raise ValueError(
                            f"LoRA '{stem}' reshape_weight must contain positive dimensions, got {reshape}"
                        )
                else:
                    reshape = None

                patch_op = PatchOp(
                    kind="lora",
                    lora_index=lora_idx,
                    target_key=target_key,
                    raw_stem=stem,
                    strength=strength,
                    keys=roles,
                    scale=scale,
                    reshape=reshape,
                    row_slice=row_slice,
                    swap_halves=swap_halves,
                    output_shape=reshape,
                )
                target_stem = target_key.rpartition(".")[0]
                is_quant = target_key.endswith(".weight") and f"{target_stem}.comfy_quant" in base_keys
                _validate_patch_shape(patch_op, base_shapes[target_key], lora_shapes, is_quant)
                grouped_ops.setdefault(target_key, []).append(patch_op)

            for stem, op, raw_key in standalone:
                is_bias = op in ("diff_b", "set_bias")
                resolved = _resolve_target(stem, is_bias, bare_to_base, base_shapes)
                if resolved is None:
                    unmatched.append(raw_key)
                    continue
                target_key, row_slice, swap_halves = resolved
                t_shape = lora_shapes[raw_key]
                patch_op = PatchOp(
                    kind=op,
                    lora_index=lora_idx,
                    target_key=target_key,
                    raw_stem=stem,
                    strength=strength,
                    keys={op: raw_key},
                    scale=strength,
                    row_slice=row_slice,
                    swap_halves=swap_halves,
                    output_shape=t_shape if row_slice is None else None,
                )
                target_stem = target_key.rpartition(".")[0]
                is_quant = target_key.endswith(".weight") and f"{target_stem}.comfy_quant" in base_keys
                _validate_patch_shape(patch_op, base_shapes[target_key], lora_shapes, is_quant)
                grouped_ops.setdefault(target_key, []).append(patch_op)

    if unmatched and not allow_unmatched:
        preview = ", ".join(unmatched[:10])
        more = f" (+{len(unmatched) - 10} more)" if len(unmatched) > 10 else ""
        raise ValueError(
            f"Found {len(unmatched)} unmatched LoRA key(s): {preview}{more}. "
            "Pass --allow-unmatched to ignore them."
        )

    return grouped_ops, unmatched


def _compute_lora_delta(op: PatchOp, lora_file, device: torch.device) -> torch.Tensor:
    down = lora_file.get_tensor(op.keys["lora_down"]).to(device=device, dtype=torch.float32)
    up = lora_file.get_tensor(op.keys["lora_up"]).to(device=device, dtype=torch.float32)
    delta = (up @ down) * float(op.scale)
    if op.reshape is not None:
        delta = delta.reshape(op.reshape)
    elif delta.ndim == 2 and delta.shape[1] == 1 and op.target_key.endswith(".bias"):
        delta = delta.squeeze(1)
    if op.swap_halves:
        delta = _swap_halves(delta)
    return delta


def _apply_float_ops(
    base_tensor: torch.Tensor,
    ops: list[PatchOp],
    lora_files: list,
    device: torch.device,
) -> torch.Tensor:
    orig_dtype = base_tensor.dtype
    w = base_tensor.to(device=device, dtype=torch.float32)
    for op in ops:
        lora_file = lora_files[op.lora_index]
        if op.kind == "lora":
            delta = _compute_lora_delta(op, lora_file, device)
            if op.row_slice is not None:
                lo, hi = op.row_slice
                w[lo:hi].add_(delta)
            else:
                if op.reshape is not None and tuple(w.shape) != tuple(op.reshape):
                    w = _zero_pad_to_shape(w, op.reshape)
                w.add_(delta)
        elif op.kind in ("diff", "diff_b"):
            diff = lora_file.get_tensor(op.keys[op.kind]).to(device=device, dtype=torch.float32)
            if op.swap_halves:
                diff = _swap_halves(diff)
            if op.row_slice is not None:
                lo, hi = op.row_slice
                w[lo:hi].add_(diff, alpha=float(op.strength))
            else:
                if tuple(w.shape) != tuple(diff.shape):
                    w = _zero_pad_to_shape(w, tuple(diff.shape))
                w.add_(diff, alpha=float(op.strength))
        elif op.kind in ("set_weight", "set_bias"):
            replacement = lora_file.get_tensor(op.keys[op.kind]).to(device=device, dtype=torch.float32)
            if op.swap_halves:
                replacement = _swap_halves(replacement)
            if op.row_slice is not None:
                lo, hi = op.row_slice
                if op.strength == 1.0:
                    w[lo:hi].copy_(replacement)
                else:
                    w[lo:hi].lerp_(replacement, float(op.strength))
            else:
                if op.strength == 1.0:
                    w = replacement
                else:
                    if tuple(w.shape) != tuple(replacement.shape):
                        w = _zero_pad_to_shape(w, tuple(replacement.shape))
                    w.add_(replacement - w, alpha=float(op.strength))
        else:
            raise ValueError(f"Unknown patch op kind: {op.kind}")
    return w.to(device="cpu", dtype=orig_dtype).contiguous()


def _apply_quantized_ops(
    q_base: torch.Tensor,
    scale_base: torch.Tensor,
    quant_config: dict,
    layer_stem: str,
    ops: list[PatchOp],
    lora_files: list,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, bool, float]:
    """Merge unrotated LoRA deltas directly into rotated INT8 space and re-quantize once."""
    fmt = quant_config.get("format")
    if fmt != "int8_tensorwise":
        raise ValueError(
            f"Layer '{layer_stem}' uses unsupported quantization format {fmt!r}. "
            "Only 'int8_tensorwise' checkpoints can be baked."
        )
    use_convrot = bool(quant_config.get("convrot", False))
    group_size = int(quant_config.get("convrot_groupsize", 256)) if use_convrot else None

    for op in ops:
        if op.kind in ("set_weight", "set_bias"):
            raise ValueError(
                f"Cannot apply '{op.kind}' to quantized INT8 layer '{layer_stem}'"
            )

    delta_unrot = torch.zeros(tuple(q_base.shape), dtype=torch.float32, device=device)
    for op in ops:
        lora_file = lora_files[op.lora_index]
        if op.kind == "lora":
            delta = _compute_lora_delta(op, lora_file, device)
        elif op.kind == "diff":
            delta = lora_file.get_tensor(op.keys[op.kind]).to(device=device, dtype=torch.float32)
            if op.swap_halves:
                delta = _swap_halves(delta)
            delta = delta * float(op.strength)
        else:
            raise ValueError(f"Unsupported patch op '{op.kind}' for quantized layer '{layer_stem}'")

        if op.row_slice is not None:
            lo, hi = op.row_slice
            delta_unrot[lo:hi].add_(delta)
        else:
            delta_unrot.add_(delta)

    if use_convrot and group_size is not None:
        h = regular_hadamard(group_size, device)
        delta_rot = rotate_convrot(delta_unrot, group_size, h)
    else:
        delta_rot = delta_unrot
    del delta_unrot

    scale_shape = tuple(int(d) for d in scale_base.shape)
    scale_dtype = scale_base.dtype
    scale_f32 = scale_base.to(device=device, dtype=torch.float32)
    w_rot = q_base.to(device=device, dtype=torch.float32) * scale_f32
    w_rot.add_(delta_rot)
    del delta_rot

    q_new, scale_new = quantize_int8_symmetric(w_rot, scale_shape, scale_dtype)

    denom = float(w_rot.norm().item())
    if denom > 0.0:
        deq = q_new.to(torch.float32) * scale_new.to(torch.float32)
        rel_rmse = float((w_rot - deq).norm().item()) / denom
    else:
        rel_rmse = 0.0

    return q_new.to("cpu").contiguous(), scale_new.to("cpu").contiguous(), use_convrot, rel_rmse


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is not available")
    return torch.device(device_arg)


def bake_checkpoint(
    base_path: str | Path,
    lora_paths: list[str | Path],
    out_path: str | Path | None = None,
    strengths: list[float] | None = None,
    *,
    device: str = "auto",
    allow_unmatched: bool = False,
    dry_run: bool = False,
) -> BakeSummary:
    """Bake LoRA/PDD patches into a MiniMax H3 safetensors checkpoint."""
    t0 = time.perf_counter()
    base_path = Path(base_path)
    lora_paths = [Path(p) for p in lora_paths]
    if not lora_paths:
        raise ValueError("At least one --lora file is required")
    if strengths is None:
        strengths = [1.0]

    if not dry_run:
        if out_path is None:
            raise ValueError("--out is required unless --dry-run is set")
        out_path = Path(out_path)
        out_resolved = out_path.resolve()
        if out_resolved == base_path.resolve():
            raise ValueError("--out must not overwrite --base")
        for lp in lora_paths:
            if out_resolved == lp.resolve():
                raise ValueError(f"--out must not overwrite --lora ({lp})")

    compute_device = _resolve_device(device)

    with safe_open(str(base_path), framework="pt", device="cpu") as base_f:
        metadata = dict(base_f.metadata() or {})
        base_keys_list = list(base_f.keys())
        base_keys = set(base_keys_list)
        base_shapes = {k: tuple(int(d) for d in base_f.get_slice(k).get_shape()) for k in base_keys_list}

        grouped_ops, unmatched = parse_lora_patches(
            base_keys,
            base_shapes,
            lora_paths,
            strengths,
            allow_unmatched=allow_unmatched,
        )

        # Verify quantized patched layers declare int8_tensorwise up front (fails fast in --dry-run too).
        base_prefix = _detect_base_prefix(base_keys)
        for target_key in sorted(grouped_ops):
            stem = target_key.rpartition(".")[0]
            quant_key = f"{stem}.comfy_quant"
            if target_key.endswith(".weight") and quant_key in base_keys:
                qcfg = _parse_quant_config(base_f.get_tensor(quant_key))
                fmt = qcfg.get("format")
                if fmt != "int8_tensorwise":
                    raise ValueError(
                        f"Layer '{stem}' uses unsupported quantization format {fmt!r}. "
                        "Only 'int8_tensorwise' checkpoints can be baked."
                    )

        summary = BakeSummary(device=str(compute_device), unmatched_keys=unmatched)

        if dry_run:
            seen_quant_stems: set[str] = set()
            for target_key in sorted(grouped_ops):
                stem = target_key.rpartition(".")[0]
                quant_key = f"{stem}.comfy_quant"
                if target_key.endswith(".weight") and quant_key in base_keys:
                    if stem in seen_quant_stems:
                        continue
                    seen_quant_stems.add(stem)
                    qcfg = _parse_quant_config(base_f.get_tensor(quant_key))
                    if qcfg.get("convrot", False):
                        summary.convrot_layers += 1
                    else:
                        summary.plain_int8_layers += 1
                else:
                    summary.float_layers += 1
            for bare_stem in _PDD_FINAL_STEMS:
                w_key = f"{base_prefix}{bare_stem}.weight"
                if w_key in grouped_ops and w_key in base_shapes:
                    orig_rows = base_shapes[w_key][0]
                    new_rows = max(
                        (op.output_shape[0] for op in grouped_ops[w_key] if op.output_shape),
                        default=orig_rows,
                    )
                    if new_rows > orig_rows and new_rows % orig_rows == 0:
                        summary.pdd_heads[bare_stem] = new_rows // orig_rows
            summary.unchanged_tensors = len(base_keys) - sum(
                2 if k.endswith(".weight") and f"{k.rpartition('.')[0]}.comfy_quant" in base_keys else 1
                for k in grouped_ops
            )
            summary.elapsed_s = time.perf_counter() - t0
            return summary

        out_tensors: dict[str, torch.Tensor] = {}
        quantized_scale_keys = {
            f"{k.rpartition('.')[0]}.weight_scale"
            for k in grouped_ops
            if k.endswith(".weight") and f"{k.rpartition('.')[0]}.comfy_quant" in base_keys
        }

        with contextlib.ExitStack() as stack:
            lora_files = [
                stack.enter_context(safe_open(str(lp), framework="pt", device="cpu"))
                for lp in lora_paths
            ]

            for key in base_keys_list:
                if key in quantized_scale_keys:
                    continue

                if key not in grouped_ops:
                    out_tensors[key] = base_f.get_tensor(key)
                    summary.unchanged_tensors += 1
                    continue

                ops = grouped_ops[key]
                stem = key.rpartition(".")[0]
                quant_key = f"{stem}.comfy_quant"
                scale_key = f"{stem}.weight_scale"

                if quant_key in base_keys and key.endswith(".weight"):
                    if scale_key not in base_keys:
                        raise ValueError(f"Quantized layer '{stem}' is missing '{scale_key}'")
                    qcfg = _parse_quant_config(base_f.get_tensor(quant_key))
                    q_new, scale_new, used_convrot, rel_rmse = _apply_quantized_ops(
                        base_f.get_tensor(key),
                        base_f.get_tensor(scale_key),
                        qcfg,
                        stem,
                        ops,
                        lora_files,
                        compute_device,
                    )
                    out_tensors[key] = q_new
                    out_tensors[scale_key] = scale_new
                    summary.rel_rmses.append(rel_rmse)
                    if used_convrot:
                        summary.convrot_layers += 1
                    else:
                        summary.plain_int8_layers += 1
                else:
                    out_tensors[key] = _apply_float_ops(
                        base_f.get_tensor(key),
                        ops,
                        lora_files,
                        compute_device,
                    )
                    summary.float_layers += 1

        # PDD bias consistency safeguard: if final_layer.{video,audio}_out.weight expanded to
        # heads * out_dim rows and the matching bias is still out_dim, zero-pad the bias.
        for bare_stem in _PDD_FINAL_STEMS:
            w_key = f"{base_prefix}{bare_stem}.weight"
            b_key = f"{base_prefix}{bare_stem}.bias"
            if w_key in out_tensors and b_key in out_tensors:
                orig_rows = base_shapes[w_key][0]
                new_rows = out_tensors[w_key].shape[0]
                if new_rows > orig_rows and new_rows % orig_rows == 0:
                    heads = new_rows // orig_rows
                    summary.pdd_heads[bare_stem] = heads
                    bias_tensor = out_tensors[b_key]
                    if bias_tensor.shape[0] == orig_rows:
                        out_tensors[b_key] = _zero_pad_to_shape(bias_tensor, (new_rows,))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    try:
        save_file(out_tensors, str(tmp_path), metadata=metadata or None)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    summary.output_bytes = out_path.stat().st_size
    summary.elapsed_s = time.perf_counter() - t0
    return summary


def _format_summary(summary: BakeSummary, *, dry_run: bool) -> str:
    prefix = "[dry-run] " if dry_run else ""
    parts = [
        f"{prefix}Bake complete on {summary.device} in {summary.elapsed_s:.1f}s:",
        f"  INT8 ConvRot layers baked: {summary.convrot_layers}",
        f"  INT8 plain layers baked:   {summary.plain_int8_layers}",
        f"  Float layers baked:        {summary.float_layers}",
        f"  Unchanged tensors:         {summary.unchanged_tensors}",
    ]
    if summary.rel_rmses:
        parts.append(
            f"  Re-quant relative RMSE:    mean={summary.mean_rel_rmse:.5f}, max={summary.max_rel_rmse:.5f}"
        )
    if summary.pdd_heads:
        heads_str = ", ".join(f"{k}={v}h" for k, v in sorted(summary.pdd_heads.items()))
        parts.append(f"  PDD head banks expanded:   {heads_str}")
    if summary.unmatched_keys:
        parts.append(f"  Unmatched keys ignored:    {len(summary.unmatched_keys)}")
    if not dry_run:
        gib = summary.output_bytes / float(1024**3)
        parts.append(f"  Output size:               {gib:.2f} GiB ({summary.output_bytes:,} bytes)")
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bake one or more LoRA/PDD safetensors into a MiniMax H3 INT8 ConvRot checkpoint."
    )
    parser.add_argument("--base", required=True, help="Path to base INT8 ConvRot safetensors checkpoint.")
    parser.add_argument(
        "--lora",
        required=True,
        action="append",
        help="Path to a LoRA/PDD safetensors file (repeatable to stack multiple LoRAs).",
    )
    parser.add_argument(
        "--out",
        help="Output safetensors path (required unless --dry-run is set).",
    )
    parser.add_argument(
        "--strength",
        type=float,
        action="append",
        help="LoRA strength (default: 1.0). Pass once for all LoRAs or once per --lora.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Compute device for matrix math and Hadamard rotation (default: auto).",
    )
    parser.add_argument(
        "--allow-unmatched",
        action="store_true",
        help="Ignore LoRA keys that do not match any tensor in the base checkpoint.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate keys, shapes, and quantization formats without writing an output file.",
    )
    args = parser.parse_args(argv)

    strengths = args.strength if args.strength is not None else [1.0]
    summary = bake_checkpoint(
        args.base,
        args.lora,
        args.out,
        strengths,
        device=args.device,
        allow_unmatched=args.allow_unmatched,
        dry_run=args.dry_run,
    )
    print(_format_summary(summary, dry_run=args.dry_run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
