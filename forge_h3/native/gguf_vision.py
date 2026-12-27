"""unsloth's GGUF text encoder (qwen3vl_32b_minimax_h3-Q*_K_M.gguf): one file with the quantized language model and
Qwen3-VL's vision tower in BF16, with Hugging Face tensor names and no GGUF metadata.

Forge Neo builds a GGUF text encoder with its GGUF operations, which dequantize Linear and Embedding weights only, so
the vision tensors become plain parameters before the load, and the vision layers cast their weights to the input
as they do with a safetensors text encoder.
"""

import torch

VISION_PREFIXES = ("visual.", "model.visual.")
PATCH_EMBED = "patch_embed.proj.weight"


def is_gguf(state_dict: dict) -> bool:
    # Forge Neo's own test (backend.utils.weight_dtype)
    return any(hasattr(v, "gguf_cls") for v in state_dict.values())


def plain_vision(state_dict: dict, dequantize, in_channels: int = 3) -> int:
    """The vision tensors of a GGUF state dict as plain BF16 parameters, in place; returns how many changed.

    dequantize is Forge Neo's backend.loader_gguf.dequantize(parameter, dtype)."""
    changed = 0
    for key, value in list(state_dict.items()):
        if not key.startswith(VISION_PREFIXES):
            continue
        # the raw GGUF data has its real shape only once dequantized
        if hasattr(value, "gguf_cls"):
            value = dequantize(value, torch.bfloat16)
        elif not (key.endswith(PATCH_EMBED) and value.ndim == 4):
            continue
        if key.endswith(PATCH_EMBED) and value.ndim == 4:
            # GGUF keeps at most four dimensions: the Conv3d weight [1152, 3, 2, 16, 16] is written [3456, 2, 16, 16]
            value = value.reshape(value.shape[0] // in_channels, in_channels, *value.shape[1:])
        state_dict[key] = torch.nn.Parameter(value.contiguous(), requires_grad=False)
        changed += 1
    return changed


def plain_embeddings(state_dict: dict, dequantize) -> int:
    """Turn GGUF token embeddings into plain BF16 parameters before load.

    Forge Neo's GGUF Embedding calls dequantize_pytorch on the whole [vocab, hidden] table (for Qwen3-VL 32B's
    BF16 embed_tokens, allocating two ~2.9 GiB int32/fp32 temporaries just to gather ~160 prompt rows).
    Unwrapping to a plain BF16 Parameter lets F.embedding gather only the requested rows directly.
    """
    changed = 0
    for key, value in list(state_dict.items()):
        if not key.endswith("embed_tokens.weight") or not hasattr(value, "gguf_cls"):
            continue
        value = dequantize(value, torch.bfloat16)
        state_dict[key] = torch.nn.Parameter(value.contiguous(), requires_grad=False)
        changed += 1
    return changed


def _match_weight_dtype_hook(module: torch.nn.Module, args):
    if not args or not isinstance(args[0], torch.Tensor) or not args[0].is_floating_point():
        return None
    weight = getattr(module, "weight", None)
    if weight is None or getattr(weight, "gguf_cls", None) is not None or not weight.is_floating_point():
        return None
    if args[0].dtype == weight.dtype:
        return None
    return (args[0].to(dtype=weight.dtype), *args[1:])


def cast_to_input(module: torch.nn.Module) -> None:
    """Keep BF16 vision weights from being permanently upcast to fp32 by Forge's GGUF Linear forward (M1)."""
    for layer in module.modules():
        if hasattr(layer, "parameters_manual_cast"):
            layer.parameters_manual_cast = True
        weight = getattr(layer, "weight", None)
        if (
            isinstance(weight, torch.Tensor)
            and getattr(weight, "gguf_cls", None) is None
            and weight.is_floating_point()
            and weight.dtype in (torch.bfloat16, torch.float16)
            and not getattr(layer, "_h3_gguf_dtype_hook", False)
        ):
            layer.register_forward_pre_hook(_match_weight_dtype_hook)
            layer._h3_gguf_dtype_hook = True
