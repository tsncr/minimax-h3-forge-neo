"""Opt-in 1-block-ahead async host-to-GPU prefetch for offloaded H3 DiT blocks.

When Forge Neo partially or fully offloads the H3 DiT to system RAM, Forge's default
``LowVramPatch`` copies each Linear weight synchronously on the compute stream right
before its matmul, stalling the GPU on every layer. This module overlaps those H2D
copies at DiT-block granularity using a dedicated CUDA copy stream and a 2-slot
reusable pinned host staging pool (~0.8 GiB for INT8 ConvRot, hard-capped at 2 GiB;
leaving ``filebacked.py``'s original mmap views untouched).

The fast path when disabled or when every block is already resident on the target
device performs zero stream creation, zero pinning, and zero allocations.
"""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

PREFETCH_STAGING_SLOTS = 2
PREFETCH_MIN_FREE_RAM_BYTES = 6 * 1024**3
PREFETCH_MAX_PINNED_BYTES = 2 * 1024**3
PREFETCH_MAX_RESERVE_BYTES = 1536 * 1024**2


@dataclass
class _StagingSlot:
    buffers: dict[tuple[tuple[int, ...], torch.dtype], list[torch.Tensor]] = dataclasses.field(default_factory=dict)
    used: dict[tuple[tuple[int, ...], torch.dtype], int] = dataclasses.field(default_factory=dict)
    copy_done_event: Any = None


_STAGING_SLOTS: list[_StagingSlot] = [_StagingSlot() for _ in range(PREFETCH_STAGING_SLOTS)]
_PINNED_BYTES: int = 0
_COPY_STREAMS: dict[int, Any] = {}
_LOGGED_KEYS: set[tuple[int, int, int]] = set()


@dataclass
class _StagedBlock:
    block_idx: int
    param_swaps: list[tuple[nn.Module, str, torch.Tensor, torch.Tensor]]
    buffer_swaps: list[tuple[nn.Module, str, torch.Tensor, torch.Tensor]]
    lora_swaps: list[tuple[Any, tuple[torch.device, torch.dtype], list]]
    ready_event: Any
    pinned_count: int = 0


def _sync_slot_event(slot: _StagingSlot) -> None:
    ev = slot.copy_done_event
    if ev is None:
        return
    sync = getattr(ev, "synchronize", None)
    if callable(sync):
        try:
            sync()
        except Exception:
            pass
    slot.copy_done_event = None


def clear_pinned_cache() -> int:
    """Synchronize any in-flight copies and release all reusable pinned staging buffers."""
    global _PINNED_BYTES
    freed = _PINNED_BYTES
    for slot in _STAGING_SLOTS:
        _sync_slot_event(slot)
        slot.buffers.clear()
        slot.used.clear()
    _PINNED_BYTES = 0
    _LOGGED_KEYS.clear()
    return freed


def _available_ram_bytes() -> int | None:
    """Best-effort available system RAM in bytes, or None if unavailable."""
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    try:
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except Exception:
        pass
    try:
        if hasattr(ctypes, "windll") and hasattr(ctypes.windll, "kernel32"):

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullAvailPhys)
    except Exception:
        pass
    return None


def _payload(tensor: torch.Tensor) -> torch.Tensor:
    """Underlying packed tensor for a ``QuantizedTensor``, or ``tensor`` itself."""
    qdata = getattr(tensor, "_qdata", None)
    return qdata if isinstance(qdata, torch.Tensor) else tensor


def _storage_ptr(tensor: torch.Tensor) -> int | None:
    try:
        return int(_payload(tensor).untyped_storage().data_ptr())
    except (RuntimeError, NotImplementedError, TypeError, AttributeError):
        return None


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    try:
        p = _payload(tensor)
        return int(p.numel()) * int(p.element_size())
    except (RuntimeError, NotImplementedError, TypeError, AttributeError):
        return 0


def _block_param_bytes(block: nn.Module) -> int:
    """Total unique storage bytes across a DiT block's parameters and buffers."""
    seen: set[int] = set()
    total = 0
    for mod in block.modules():
        for tensor in (*mod._parameters.values(), *mod._buffers.values()):
            if not isinstance(tensor, torch.Tensor):
                continue
            ptr = _storage_ptr(tensor)
            if ptr is not None:
                if ptr in seen:
                    continue
                seen.add(ptr)
            total += _tensor_nbytes(tensor)
    return total


def reserve_bytes(unet_patcher) -> int:
    """Extra VRAM headroom for holding up to 2 prefetched DiT blocks concurrently."""
    blocks = getattr(getattr(getattr(unet_patcher, "model", None), "diffusion_model", None), "blocks", None)
    if not blocks:
        return 0
    return min(PREFETCH_MAX_RESERVE_BYTES, 2 * _block_param_bytes(blocks[0]))


def _is_gguf(tensor: torch.Tensor) -> bool:
    return hasattr(tensor, "gguf_cls")


def _is_offloaded_tensor(tensor: torch.Tensor | None, target_device: torch.device) -> bool:
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.numel() > 0
        and tensor.device != target_device
        and tensor.device.type == "cpu"
        and not _is_gguf(tensor)
    )


def _is_pinned(tensor: torch.Tensor) -> bool:
    try:
        return bool(_payload(tensor).is_pinned())
    except (RuntimeError, NotImplementedError, TypeError, AttributeError):
        return False


def _alloc_pinned_buffer(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor | None:
    try:
        buf = torch.empty(shape, dtype=dtype, pin_memory=True)
        return buf if buf.is_pinned() else None
    except Exception:
        return None


def _can_allocate_pinned(nbytes: int) -> bool:
    if nbytes <= 0 or _PINNED_BYTES + nbytes > PREFETCH_MAX_PINNED_BYTES:
        return False
    avail = _available_ram_bytes()
    if avail is not None and avail - nbytes < PREFETCH_MIN_FREE_RAM_BYTES:
        return False
    return True


def _acquire_slot_buffer(
    slot: _StagingSlot,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    nbytes: int,
    *,
    alloc_fn: Callable[[tuple[int, ...], torch.dtype], torch.Tensor | None] | None = None,
) -> torch.Tensor | None:
    global _PINNED_BYTES
    spec = (tuple(shape), dtype)
    idx = slot.used.get(spec, 0)
    bucket = slot.buffers.setdefault(spec, [])
    if idx < len(bucket):
        slot.used[spec] = idx + 1
        return bucket[idx]
    if not _can_allocate_pinned(nbytes):
        return None
    allocator = alloc_fn or _alloc_pinned_buffer
    try:
        buf = allocator(spec[0], dtype)
    except Exception:
        return None
    if buf is None:
        return None
    bucket.append(buf)
    slot.used[spec] = idx + 1
    _PINNED_BYTES += nbytes
    return buf


def _stage_raw_in_slot(
    slot: _StagingSlot,
    tensor: torch.Tensor,
    *,
    alloc_fn: Callable[[tuple[int, ...], torch.dtype], torch.Tensor | None] | None = None,
    pin_fn: Callable[[torch.Tensor], tuple[torch.Tensor, bool]] | None = None,
) -> tuple[torch.Tensor, bool]:
    global _PINNED_BYTES
    raw = tensor.data if type(tensor) is nn.Parameter else tensor
    if _is_pinned(raw):
        return raw, True
    shape = tuple(raw.shape)
    dtype = raw.dtype
    nbytes = int(raw.numel()) * int(raw.element_size())
    spec = (shape, dtype)
    idx = slot.used.get(spec, 0)
    bucket = slot.buffers.setdefault(spec, [])
    if idx < len(bucket):
        buf = bucket[idx]
        slot.used[spec] = idx + 1
        buf.copy_(raw)
        return buf, True
    if alloc_fn is not None or pin_fn is None:
        buf = _acquire_slot_buffer(slot, shape, dtype, nbytes, alloc_fn=alloc_fn)
        if buf is None:
            return raw, False
        buf.copy_(raw)
        return buf, True
    if not _can_allocate_pinned(nbytes):
        return raw, False
    try:
        pinned, ok = pin_fn(raw)
    except Exception:
        return raw, False
    if not ok:
        return raw, False
    bucket.append(pinned)
    slot.used[spec] = idx + 1
    _PINNED_BYTES += nbytes
    return pinned, True


def _stage_params_dataclass_in_slot(
    slot: _StagingSlot,
    params: Any,
    *,
    alloc_fn: Callable[[tuple[int, ...], torch.dtype], torch.Tensor | None] | None = None,
    pin_fn: Callable[[torch.Tensor], tuple[torch.Tensor, bool]] | None = None,
) -> Any:
    if not dataclasses.is_dataclass(params):
        return params
    updates: dict[str, Any] = {}
    for field in dataclasses.fields(params):
        val = getattr(params, field.name, None)
        if isinstance(val, torch.Tensor) and val.device.type == "cpu" and val.numel() > 0:
            staged, ok = _stage_raw_in_slot(slot, val, alloc_fn=alloc_fn, pin_fn=pin_fn)
            if ok:
                updates[field.name] = staged
    return dataclasses.replace(params, **updates) if updates else params


def _stage_cpu_tensor_in_slot(
    slot: _StagingSlot,
    tensor: torch.Tensor,
    *,
    allow_pin: bool,
    pin_fn: Callable[[torch.Tensor], tuple[torch.Tensor, bool]] | None = None,
    alloc_fn: Callable[[tuple[int, ...], torch.dtype], torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, bool]:
    """Copy a CPU tensor (or ``QuantizedTensor`` payload/params) into a reusable pinned slot buffer."""
    if not allow_pin:
        if type(tensor) is nn.Parameter and not hasattr(tensor, "_qdata"):
            return tensor.data, False
        return tensor, False

    if not hasattr(tensor, "_qdata"):
        if type(tensor) in (torch.Tensor, nn.Parameter):
            return _stage_raw_in_slot(slot, tensor, alloc_fn=alloc_fn, pin_fn=pin_fn)
        return tensor, False

    if hasattr(tensor, "_layout_cls") and hasattr(tensor, "_params"):
        try:
            q_buf, ok = _stage_raw_in_slot(slot, tensor._qdata, alloc_fn=alloc_fn, pin_fn=pin_fn)
            if not ok:
                return tensor, False
            staged_params = _stage_params_dataclass_in_slot(slot, tensor._params, alloc_fn=alloc_fn, pin_fn=pin_fn)
            rebuilt = type(tensor)(q_buf, tensor._layout_cls, staged_params)
            if rebuilt.shape == tensor.shape:
                return rebuilt, True
        except Exception:
            pass
    return tensor, False


def _record_stream_one(obj: Any, stream: Any) -> None:
    fn = getattr(obj, "record_stream", None)
    if not callable(fn):
        return
    try:
        fn(stream)
    except (RuntimeError, AttributeError, TypeError):
        pass


def _record_stream_tensor(tensor: Any, stream: Any) -> None:
    if not isinstance(tensor, torch.Tensor):
        return
    _record_stream_one(tensor, stream)
    qdata = getattr(tensor, "_qdata", None)
    if isinstance(qdata, torch.Tensor) and qdata is not tensor:
        _record_stream_one(qdata, stream)
    params = getattr(tensor, "_params", None)
    if params is not None:
        if dataclasses.is_dataclass(params):
            for field in dataclasses.fields(params):
                val = getattr(params, field.name, None)
                if isinstance(val, torch.Tensor):
                    _record_stream_one(val, stream)
        elif hasattr(params, "__dict__"):
            for val in params.__dict__.values():
                if isinstance(val, torch.Tensor):
                    _record_stream_one(val, stream)


def _as_param(gpu_tensor: torch.Tensor, orig: torch.Tensor) -> torch.Tensor:
    if isinstance(orig, nn.Parameter) and not isinstance(gpu_tensor, nn.Parameter):
        try:
            return nn.Parameter(gpu_tensor, requires_grad=False)
        except (TypeError, RuntimeError):
            return gpu_tensor
    return gpu_tensor


def _collect_offloaded_entries(
    block: nn.Module,
    target_device: torch.device,
    lora_dtype: torch.dtype,
) -> tuple[
    list[tuple[nn.Module, str, torch.Tensor]],
    list[tuple[nn.Module, str, torch.Tensor]],
    list[Any],
]:
    from . import lora

    param_entries: list[tuple[nn.Module, str, torch.Tensor]] = []
    buffer_entries: list[tuple[nn.Module, str, torch.Tensor]] = []
    lora_hooks: list[Any] = []
    lora_key = (target_device, lora_dtype)

    for mod in block.modules():
        for name, param in list(mod._parameters.items()):
            if _is_offloaded_tensor(param, target_device):
                param_entries.append((mod, name, param))
        for name, buf in list(mod._buffers.items()):
            if _is_offloaded_tensor(buf, target_device):
                buffer_entries.append((mod, name, buf))
        hook = mod.__dict__.get("forward")
        if (
            isinstance(hook, lora.LowRankForward)
            and hook.active
            and hook.terms
            and not hook.cache_on_device
            and lora_key not in hook._cache
            and hook._staged_terms is None
        ):
            lora_hooks.append(hook)
    return param_entries, buffer_entries, lora_hooks


def _stream_ctx(copy_stream: Any):
    stream_cls = getattr(torch.cuda, "Stream", None)
    if stream_cls is not None and isinstance(copy_stream, stream_cls):
        return torch.cuda.stream(copy_stream)
    if hasattr(copy_stream, "__enter__") and hasattr(copy_stream, "__exit__"):
        return copy_stream
    return contextlib.nullcontext()


def _default_move(src: torch.Tensor, target_device: torch.device, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    if dtype is not None:
        return src.to(device=target_device, dtype=dtype, non_blocking=True)
    return src.to(device=target_device, non_blocking=True)


def _prefetch_block(
    block_idx: int,
    entries: tuple[
        list[tuple[nn.Module, str, torch.Tensor]],
        list[tuple[nn.Module, str, torch.Tensor]],
        list[Any],
    ],
    slot: _StagingSlot,
    target_device: torch.device,
    lora_dtype: torch.dtype,
    copy_stream: Any,
    event_factory: Callable[[], Any],
    *,
    allow_pin: bool,
    pin_fn: Callable[[torch.Tensor], tuple[torch.Tensor, bool]] | None,
    alloc_fn: Callable[[tuple[int, ...], torch.dtype], torch.Tensor | None] | None,
    move_fn: Callable[..., torch.Tensor] | None,
    prev_done_event: Any,
) -> _StagedBlock | None:
    from . import oom_recovery

    param_entries, buffer_entries, lora_hooks = entries
    param_swaps: list[tuple[nn.Module, str, torch.Tensor, torch.Tensor]] = []
    buffer_swaps: list[tuple[nn.Module, str, torch.Tensor, torch.Tensor]] = []
    lora_swaps: list[tuple[Any, tuple[torch.device, torch.dtype], list]] = []
    lora_key = (target_device, lora_dtype)
    pinned_count = 0

    def _move(src: torch.Tensor, dev: torch.device, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        if move_fn is not None:
            try:
                return move_fn(src, dev) if dtype is None else move_fn(src, dev, dtype=dtype)
            except TypeError:
                moved = move_fn(src, dev)
                return moved.to(dtype=dtype) if dtype is not None and moved.dtype != dtype else moved
        return _default_move(src, dev, dtype=dtype)

    _sync_slot_event(slot)
    slot.used.clear()

    try:
        with _stream_ctx(copy_stream):
            if prev_done_event is not None:
                copy_stream.wait_event(prev_done_event)
            for mod, name, orig_param in param_entries:
                src, was_pinned = _stage_cpu_tensor_in_slot(
                    slot, orig_param, allow_pin=allow_pin, pin_fn=pin_fn, alloc_fn=alloc_fn
                )
                if was_pinned:
                    pinned_count += 1
                gpu_tensor = _move(src, target_device)
                param_swaps.append((mod, name, orig_param, _as_param(gpu_tensor, orig_param)))
            for mod, name, orig_buf in buffer_entries:
                src, was_pinned = _stage_cpu_tensor_in_slot(
                    slot, orig_buf, allow_pin=allow_pin, pin_fn=pin_fn, alloc_fn=alloc_fn
                )
                if was_pinned:
                    pinned_count += 1
                gpu_tensor = _move(src, target_device)
                buffer_swaps.append((mod, name, orig_buf, gpu_tensor))
            for hook in lora_hooks:
                moved_downs: dict[int, torch.Tensor] = {}
                moved_terms = []
                for down, up, scale, row in hook.terms:
                    down_id = id(down)
                    moved_down = moved_downs.get(down_id)
                    if moved_down is None:
                        down_src, d_pinned = _stage_cpu_tensor_in_slot(
                            slot, down, allow_pin=allow_pin, pin_fn=pin_fn, alloc_fn=alloc_fn
                        )
                        if d_pinned:
                            pinned_count += 1
                        moved_down = moved_downs[down_id] = _move(down_src, target_device, dtype=lora_dtype)
                    up_src, u_pinned = _stage_cpu_tensor_in_slot(
                        slot, up, allow_pin=allow_pin, pin_fn=pin_fn, alloc_fn=alloc_fn
                    )
                    if u_pinned:
                        pinned_count += 1
                    moved_up = _move(up_src, target_device, dtype=lora_dtype)
                    moved_terms.append((moved_down, moved_up, scale, row))
                lora_swaps.append((hook, lora_key, moved_terms))
            ready_event = event_factory()
            ready_event.record(copy_stream)
            slot.copy_done_event = ready_event
    except RuntimeError as exc:
        if not oom_recovery.is_oom_error(exc):
            raise
        try:
            with _stream_ctx(copy_stream):
                abort_ev = event_factory()
                abort_ev.record(copy_stream)
                slot.copy_done_event = abort_ev
        except Exception:
            pass
        param_swaps.clear()
        buffer_swaps.clear()
        lora_swaps.clear()
        return None

    return _StagedBlock(
        block_idx=block_idx,
        param_swaps=param_swaps,
        buffer_swaps=buffer_swaps,
        lora_swaps=lora_swaps,
        ready_event=ready_event,
        pinned_count=pinned_count,
    )


def _get_copy_stream(device: torch.device) -> Any:
    dev_idx = 0 if device.index is None else int(device.index)
    stream = _COPY_STREAMS.get(dev_idx)
    if stream is None:
        stream = _COPY_STREAMS[dev_idx] = torch.cuda.Stream(device=device)
    return stream


def run_blocks(
    blocks,
    run_block_fn: Callable[[int, nn.Module], None],
    *,
    device: torch.device,
    lora_dtype: torch.dtype,
    enabled: bool = True,
    stream_factory: Callable[[torch.device], tuple[Any, Any]] | None = None,
    event_factory: Callable[[], Any] | None = None,
    pin_fn: Callable[[torch.Tensor], tuple[torch.Tensor, bool]] | None = None,
    alloc_fn: Callable[[tuple[int, ...], torch.dtype], torch.Tensor | None] | None = None,
    move_fn: Callable[..., torch.Tensor] | None = None,
) -> None:
    """Run ``blocks`` with optional 1-block-ahead async H2D prefetch for offloaded blocks."""
    if not enabled or not blocks or (device.type != "cuda" and stream_factory is None):
        for i, block in enumerate(blocks):
            run_block_fn(i, block)
        return

    offloaded_map: dict[int, tuple[list, list, list]] = {}
    for i, block in enumerate(blocks):
        entries = _collect_offloaded_entries(block, device, lora_dtype)
        if entries[0] or entries[1] or entries[2]:
            offloaded_map[i] = entries

    if not offloaded_map:
        for i, block in enumerate(blocks):
            run_block_fn(i, block)
        return

    if stream_factory is not None:
        compute_stream, copy_stream = stream_factory(device)
    else:
        compute_stream = torch.cuda.current_stream(device)
        copy_stream = _get_copy_stream(device)
    ev_factory = event_factory or torch.cuda.Event
    allow_pin = (device.type == "cuda") or (pin_fn is not None) or (alloc_fn is not None)

    in_flight: dict[int, _StagedBlock] = {}
    prev_done_event: Any = None
    next_slot = 0
    prefetch_aborted = False
    logged = False

    def _maybe_prefetch(idx: int) -> None:
        nonlocal prefetch_aborted, logged, next_slot
        if prefetch_aborted or idx not in offloaded_map or idx in in_flight:
            return
        slot = _STAGING_SLOTS[next_slot % len(_STAGING_SLOTS)]
        next_slot += 1
        staged = _prefetch_block(
            idx,
            offloaded_map[idx],
            slot,
            device,
            lora_dtype,
            copy_stream,
            ev_factory,
            allow_pin=allow_pin,
            pin_fn=pin_fn,
            alloc_fn=alloc_fn,
            move_fn=move_fn,
            prev_done_event=prev_done_event,
        )
        if staged is None:
            prefetch_aborted = True
            return
        in_flight[idx] = staged
        if not logged:
            logged = True
            log_key = (len(offloaded_map), len(blocks), int(_PINNED_BYTES > 0))
            if log_key not in _LOGGED_KEYS:
                _LOGGED_KEYS.add(log_key)
                print(
                    f"[MiniMax H3] Async block prefetch: streaming {len(offloaded_map)}/{len(blocks)} "
                    f"offloaded DiT blocks (2-slot staging pool)"
                )

    try:
        for i, block in enumerate(blocks):
            if i not in offloaded_map:
                if i + 1 in offloaded_map:
                    _maybe_prefetch(i + 1)
                run_block_fn(i, block)
                continue

            if i not in in_flight and not prefetch_aborted:
                _maybe_prefetch(i)
            staged = in_flight.pop(i, None)
            if staged is None:
                run_block_fn(i, block)
                continue

            compute_stream.wait_event(staged.ready_event)
            for mod, name, _orig_param, gpu_param in staged.param_swaps:
                _record_stream_tensor(gpu_param, compute_stream)
                mod._parameters[name] = gpu_param
            for mod, name, _orig_buf, gpu_buf in staged.buffer_swaps:
                _record_stream_tensor(gpu_buf, compute_stream)
                mod._buffers[name] = gpu_buf
            for hook, lora_key, moved_terms in staged.lora_swaps:
                for down, up, _scale, _row in moved_terms:
                    _record_stream_tensor(down, compute_stream)
                    _record_stream_tensor(up, compute_stream)
                hook._staged_key = lora_key
                hook._staged_terms = moved_terms

            if i + 1 in offloaded_map:
                _maybe_prefetch(i + 1)

            try:
                run_block_fn(i, block)
            finally:
                for mod, name, orig_param, _gpu_param in staged.param_swaps:
                    mod._parameters[name] = orig_param
                for mod, name, orig_buf, _gpu_buf in staged.buffer_swaps:
                    mod._buffers[name] = orig_buf
                for hook, _lora_key, _moved_terms in staged.lora_swaps:
                    hook._staged_terms = None
                    hook._staged_key = None
                done_ev = ev_factory()
                done_ev.record(compute_stream)
                prev_done_event = done_ev
                del staged
    finally:
        in_flight.clear()
