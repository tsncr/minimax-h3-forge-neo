"""Keeping H3's weights file-backed when they return to system RAM.

Forge Neo loads safetensors and GGUF weights as views of the memory-mapped file (load_state_dict with assign=True),
so a freshly loaded model costs clean file pages that the kernel can drop and read again. Moving a model to the GPU
and back makes anonymous copies instead: when Forge moves H3's text encoder (15 GB with the INT4 file) out of VRAM
to make room for the DiT, those copies land next to the DiT and the VAEs, and on a 32 GB machine the process is
killed. Here every module that owns file-backed weights gets the original views back when it returns to the CPU,
so nothing is copied and the RAM they use stays reclaimable.

Only weights that are still the loader's own views are remembered; anything Forge cast or converted on load moves
the usual way. Quantized weights (comfy-kitchen's QuantizedTensor, as in the INT4 and INT8 files) are recognized by
their packed data, and Forge replaces their Parameter objects on every move, so the original object is kept whole.
"""

import weakref
from typing import NamedTuple

import torch
import torch.nn as nn


class _SavedWeight(NamedTuple):
    original: torch.Tensor
    raw_data: torch.Tensor | None
    storage: int
    keep_whole: bool


def _payload(tensor: torch.Tensor) -> torch.Tensor:
    """The tensor that holds the bytes: the packed data of a QuantizedTensor, the tensor itself otherwise."""
    qdata = getattr(tensor, "_qdata", None)
    return qdata if isinstance(qdata, torch.Tensor) else tensor


def _storage(tensor: torch.Tensor) -> int | None:
    try:
        return _payload(tensor).untyped_storage().data_ptr()
    except (RuntimeError, NotImplementedError, TypeError):
        return None


def _size(tensor: torch.Tensor) -> int:
    payload = _payload(tensor)
    return payload.numel() * payload.element_size()


def _keep_whole(tensor: torch.Tensor) -> bool:
    """True for quantized, GGUF, or custom Parameter subclasses whose whole wrapper object must be preserved."""
    return (
        hasattr(tensor, "_qdata")
        or hasattr(tensor, "gguf_cls")
        or (isinstance(tensor, nn.Parameter) and type(tensor) is not nn.Parameter)
    )


def file_storages(state_dict: dict) -> set[int]:
    """The storages of a loaded state dict's CPU tensors: views of the mapped file, for the loaders Forge uses."""
    storages = set()
    for value in state_dict.values():
        if isinstance(value, torch.Tensor) and value.device.type == "cpu":
            storage = _storage(value)
            if storage:
                storages.add(storage)
    return storages


def _is_cpu_move(fn, tensor: torch.Tensor) -> bool:
    """True when fn is a pure move to CPU preserving tensor.dtype (not a cast, arithmetic op, or GPU move)."""
    probe_device = tensor.device if tensor.device.type != "cpu" else torch.device("meta")
    try:
        probe = fn(torch.empty(0, dtype=tensor.dtype, device=probe_device))
    except NotImplementedError:
        # meta tensors (and CPU tests' stand-in for VRAM) cannot be copied out; the target is the same from CPU
        try:
            probe = fn(torch.empty(0, dtype=tensor.dtype))
        except (RuntimeError, NotImplementedError):
            return False
    except RuntimeError:
        # CPU-only ops like share_memory() or pin_memory() reject meta tensors; they are not device moves
        return False
    return probe.device.type == "cpu" and probe.dtype == tensor.dtype


def _invalidate_gguf_baked(module: nn.Module, owners: list[weakref.ref[nn.Module]] | None) -> None:
    if getattr(module, "gguf_baked", False):
        module.gguf_baked = False
    if not owners:
        return
    for ref in owners:
        owner = ref()
        if owner is not None and getattr(owner, "gguf_baked", False):
            owner.gguf_baked = False


def register_gguf_owner(model: nn.Module | None, owner: nn.Module | None) -> None:
    """Register a parent container (such as JointTextEncoder) whose gguf_baked flag must be cleared on offload."""
    if model is None or owner is None:
        return
    owners: list[weakref.ref[nn.Module]] | None = getattr(model, "_h3_filebacked_owners", None)
    if owners is None:
        return
    live_owners = [ref for ref in owners if ref() is not None]
    if any(ref() is owner for ref in live_owners):
        owners[:] = live_owners
        return
    live_owners.append(weakref.ref(owner))
    owners[:] = live_owners


def _restore(
    module: nn.Module,
    saved: dict[str, _SavedWeight],
    fn,
    owners: list[weakref.ref[nn.Module]] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    restored_params: dict[str, torch.Tensor] = {}
    restored_buffers: dict[str, torch.Tensor] = {}
    restored_unbaked_gguf = False
    for name, entry in saved.items():
        is_param = name in module._parameters
        tensor = module._parameters.get(name) if is_param else module._buffers.get(name)
        if tensor is None:
            continue
        ref = entry.original if entry.keep_whole else (entry.raw_data if entry.raw_data is not None else entry.original)
        if tensor.shape != ref.shape or tensor.dtype != ref.dtype:
            continue
        # a pure move to the CPU (not a cast): the file view replaces the copy that fn would make
        if not _is_cpu_move(fn, tensor):
            continue
        if tensor.device.type == "cpu":
            # Already on CPU with its file-backed storage: shield from original_apply re-copying it.
            if _storage(tensor) == entry.storage:
                if getattr(tensor, "gguf_cls", None) is not None and not getattr(tensor, "baked", True):
                    restored_unbaked_gguf = True
                if is_param:
                    if getattr(tensor, "grad", None) is None:
                        restored_params[name] = tensor
                else:
                    restored_buffers[name] = tensor
            continue

        restored: torch.Tensor | None = None
        if entry.keep_whole:
            if entry.original is not tensor:
                # QuantizedTensor / ParameterGGUF: restore the original wrapper object intact.
                if entry.raw_data is not None and entry.original.device.type != "cpu":
                    try:
                        entry.original.data = entry.raw_data
                    except RuntimeError:
                        continue
                (module._parameters if is_param else module._buffers)[name] = entry.original
                restored = entry.original
            elif entry.raw_data is not None:
                # Same Parameter subclass instance mutated in-place on GPU move: restore its CPU mmap data.
                try:
                    tensor.data = entry.raw_data
                    restored = tensor
                except RuntimeError:
                    continue
        elif is_param:
            parameter = module._parameters[name]
            try:
                parameter.data = entry.original
                restored = parameter
            except RuntimeError:
                # torch refuses some device pairs (meta to CPU); a plain Parameter can be swapped instead
                if type(parameter) is nn.Parameter:
                    swapped = nn.Parameter(entry.original, requires_grad=parameter.requires_grad)
                    module._parameters[name] = swapped
                    restored = swapped
        else:
            module._buffers[name] = entry.original
            restored = entry.original

        if restored is not None:
            if getattr(restored, "gguf_cls", None) is not None and not getattr(restored, "baked", True):
                restored_unbaked_gguf = True
            if is_param:
                if getattr(restored, "grad", None) is None:
                    restored_params[name] = restored
            else:
                restored_buffers[name] = restored

    if restored_unbaked_gguf:
        _invalidate_gguf_baked(module, owners)
    return restored_params, restored_buffers


def _remember(
    module: nn.Module,
    saved: dict[str, _SavedWeight],
    owners: list[weakref.ref[nn.Module]] | None = None,
) -> None:
    original_apply = module._apply
    is_std_apply = getattr(original_apply, "__func__", None) is nn.Module._apply

    module._h3_filebacked_saved = saved
    if getattr(original_apply, "_h3_filebacked", False):
        return

    def _apply(fn, recurse=True):
        cur_saved = getattr(module, "_h3_filebacked_saved", saved)
        restored_params, restored_buffers = _restore(module, cur_saved, fn, owners=owners)
        if not restored_params and not restored_buffers:
            return original_apply(fn, recurse)
        if is_std_apply:
            # Hide restored file-backed tensors from nn.Module._apply so fn cannot re-copy them into anonymous RAM.
            for name in restored_params:
                module._parameters[name] = None
            for name in restored_buffers:
                module._buffers[name] = None
            try:
                return original_apply(fn, recurse)
            finally:
                for name, value in restored_params.items():
                    module._parameters[name] = value
                for name, value in restored_buffers.items():
                    module._buffers[name] = value

        # Custom _apply hook (e.g. Forge's quantized/GGUF apply): skip fn on restored storages and re-bind wrappers.
        restored_storages = {
            s for s in (_storage(v) for v in (*restored_params.values(), *restored_buffers.values())) if s
        }

        def _guarded_fn(t):
            if isinstance(t, torch.Tensor) and t.device.type == "cpu" and _storage(t) in restored_storages:
                return t
            return fn(t)

        try:
            return original_apply(_guarded_fn, recurse)
        finally:
            for name, value in restored_params.items():
                module._parameters[name] = value
            for name, value in restored_buffers.items():
                module._buffers[name] = value

    _apply._h3_filebacked = True
    module._apply = _apply


def _clone_unbaked_gguf(param: torch.Tensor) -> torch.Tensor:
    """Return a detached unbaked copy of a ParameterGGUF so TorchQuant.bake never mutates mmap storage."""
    cloned_data = param.data.clone()
    copy_with_data = getattr(param, "copy_with_data", None)
    if callable(copy_with_data):
        try:
            copied = copy_with_data(cloned_data)
            if hasattr(copied, "baked"):
                copied.baked = False
            return copied
        except Exception:
            pass
    cls = type(param)
    try:
        copied = cls(
            cloned_data,
            gguf_cls=param.gguf_cls,
            tensor_shape=getattr(param, "real_shape", getattr(param, "tensor_shape", cloned_data.shape)),
        )
        if hasattr(copied, "baked"):
            copied.baked = False
        return copied
    except Exception:
        copied = nn.Parameter(cloned_data, requires_grad=False)
        for attr in ("gguf_cls", "real_shape", "tensor_shape", "tensor_type", "quant_type"):
            if hasattr(param, attr):
                setattr(copied, attr, getattr(param, attr))
        copied.baked = False
        return copied


def detach_cpu_gguf_before_bake(target: nn.Module | None) -> int:
    """Clone file-backed CPU unbaked ParameterGGUF tensors before TorchQuant.bake mutates them in-place (C4)."""
    if target is None or not isinstance(target, nn.Module):
        return 0
    detached = 0
    for module in target.modules():
        saved: dict[str, _SavedWeight] | None = getattr(module, "_h3_filebacked_saved", None)
        if not saved:
            continue
        for name, entry in saved.items():
            param = module._parameters.get(name)
            if param is None or param is not entry.original:
                continue
            if (
                getattr(param, "gguf_cls", None) is not None
                and param.device.type == "cpu"
                and not getattr(param, "baked", True)
            ):
                module._parameters[name] = _clone_unbaked_gguf(param)
                detached += 1
    return detached


def ensure_gguf_baked_for_dequant(tensor: torch.Tensor) -> torch.Tensor:
    """Bake an unbaked ParameterGGUF on demand after partial offload (cloning first on CPU to protect mmap)."""
    if getattr(tensor, "gguf_cls", None) is None or getattr(tensor, "baked", True):
        return tensor
    try:
        from modules_forge.packages.gguf.quants import TorchQuant
    except Exception:
        return tensor
    target = _clone_unbaked_gguf(tensor) if tensor.device.type == "cpu" else tensor
    bake_fn = getattr(TorchQuant, "bake", None)
    if not callable(bake_fn):
        return target
    result = bake_fn(target)
    return result if isinstance(result, torch.Tensor) else target


def keep_file_backed(model: nn.Module, storages: set[int]) -> tuple[int, int]:
    """Make model's file-backed weights go back to their file views on every move to the CPU.

    Returns (file-backed bytes, all bytes) for the console."""
    owners: list[weakref.ref[nn.Module]] | None = getattr(model, "_h3_filebacked_owners", None)
    if owners is None:
        owners = [weakref.ref(model)]
        model._h3_filebacked_owners = owners
    elif not any(ref() is model for ref in owners):
        owners.append(weakref.ref(model))
    backed = total = 0
    for module in model.modules():
        saved: dict[str, _SavedWeight] = {}
        for name, tensor in [*module._parameters.items(), *module._buffers.items()]:
            if tensor is None:
                continue
            total += _size(tensor)
            storage = _storage(tensor) if tensor.device.type == "cpu" else None
            if storage is not None and storage in storages:
                whole = _keep_whole(tensor)
                if whole:
                    raw_data = None if (hasattr(tensor, "_qdata") or hasattr(tensor, "gguf_cls")) else tensor.data
                    saved[name] = _SavedWeight(tensor, raw_data, storage, True)
                else:
                    raw_data = tensor.data
                    saved[name] = _SavedWeight(raw_data, raw_data, storage, False)
                backed += _size(tensor)
        if saved:
            _remember(module, saved, owners)
    return backed, total
