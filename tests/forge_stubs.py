"""Minimal stand-ins for the Forge Neo modules the extension imports, for CPU tests without Forge.

Only the names the extension touches exist; anything else raises AttributeError, so a test notices when the
extension starts depending on more of Forge.
"""

import importlib.machinery
import importlib.util
import math
import sys
import types

# the extension's kernels need Forge Neo's comfy-kitchen; a Python without it (the system one) skips what imports them
KITCHEN = importlib.util.find_spec("comfy_kitchen") is not None


def _build_hadamard(size: int, device=None, dtype=None):
    """Normalized regular Hadamard matrix matching comfy-kitchen's ConvRot basis."""
    import torch

    if size < 4 or (size & (size - 1)) or math.log(size, 4) % 1:
        raise ValueError(f"ConvRot group size must be a power of 4, got {size}")
    h4 = torch.tensor(
        [[1.0, 1.0, 1.0, -1.0],
         [1.0, 1.0, -1.0, 1.0],
         [1.0, -1.0, 1.0, 1.0],
         [-1.0, 1.0, 1.0, 1.0]],
        dtype=torch.float32,
    )
    h = h4
    while h.shape[0] < size:
        h = torch.kron(h, h4)
    out = h / math.sqrt(size)
    return out.to(device=device, dtype=dtype if dtype is not None else torch.float32)


def _apply_rms_rope_split_half_(x, freqs, weight, epsilon: float, rot_dim: int | None):
    """In-place per-head RMSNorm + partial split-half 2x2 RoPE in fp32, cast back to x.dtype."""
    import torch
    import torch.nn.functional as F

    orig_dtype = x.dtype
    xf = x.float()
    wf = weight.to(device=xf.device, dtype=torch.float32) if weight is not None else None
    normed = F.rms_norm(xf, (xf.shape[-1],), weight=wf, eps=float(epsilon))

    dim_rot = freqs.shape[-3] * 2 if rot_dim is None else int(rot_dim)
    if dim_rot > 0:
        half = dim_rot // 2
        f = freqs[..., :half, :, :].to(device=xf.device, dtype=torch.float32)
        rot = normed[..., :dim_rot]
        first = rot[..., :half]
        second = rot[..., half:]
        out_first = first * f[..., 0, 0] + second * f[..., 0, 1]
        out_second = first * f[..., 1, 0] + second * f[..., 1, 1]
        if dim_rot < normed.shape[-1]:
            rotated = torch.cat((out_first, out_second, normed[..., dim_rot:]), dim=-1)
        else:
            rotated = torch.cat((out_first, out_second), dim=-1)
    else:
        rotated = normed
    x.copy_(rotated.to(orig_dtype))


def rms_rope_split_half_(q, k, freqs, q_weight, k_weight=None, epsilon: float = 1e-6, rot_dim: int | None = None):
    """Pure-PyTorch equivalent of comfy_kitchen.rms_rope_split_half_ (in-place RMSNorm + split-half RoPE)."""
    if k_weight is None:
        k_weight = q_weight
    _apply_rms_rope_split_half_(q, freqs, q_weight, epsilon, rot_dim)
    _apply_rms_rope_split_half_(k, freqs, k_weight, epsilon, rot_dim)
    return q, k


def quantize_int8_convrot_weight(weight, group_size: int = 256):
    """Per-row symmetric INT8 weight quantization in the regular Hadamard (ConvRot) basis."""
    import torch

    w = weight.float()
    if w.ndim != 2 or w.shape[1] % group_size != 0:
        raise ValueError(f"Expected 2D weight with columns divisible by {group_size}, got {tuple(w.shape)}")
    h = _build_hadamard(group_size, device=w.device, dtype=torch.float32)
    rotated = (w.reshape(w.shape[0], -1, group_size) @ h).reshape(w.shape)
    scale = rotated.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
    q = torch.clamp(torch.round(rotated / scale), -127.0, 127.0).to(torch.int8)
    return q, scale


def dequantize_int8_convrot_weight(q, scale, group_size: int = 256):
    """Inverse of quantize_int8_convrot_weight: W = (q * scale) @ H^T per group."""
    import torch

    w_rot = q.float() * torch.as_tensor(scale, device=q.device, dtype=torch.float32)
    if w_rot.ndim != 2 or w_rot.shape[1] % group_size != 0:
        raise ValueError(f"Expected 2D quantized weight with columns divisible by {group_size}, got {tuple(w_rot.shape)}")
    h = _build_hadamard(group_size, device=q.device, dtype=torch.float32)
    return (w_rot.reshape(w_rot.shape[0], -1, group_size) @ h.T).reshape(w_rot.shape)


def _package_module(name: str, *, is_package: bool = False, **attributes) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=is_package)
    if is_package:
        mod.__path__ = []
    for key, value in attributes.items():
        setattr(mod, key, value)
    return mod


def build_comfy_kitchen_shim() -> dict[str, types.ModuleType]:
    """Build pure-PyTorch comfy_kitchen package + submodules for CPU testing without comfy-kitchen."""
    quantization = _package_module(
        "comfy_kitchen.backends.eager.quantization",
        quantize_int8_convrot_weight=quantize_int8_convrot_weight,
        dequantize_int8_convrot_weight=dequantize_int8_convrot_weight,
    )
    eager = _package_module(
        "comfy_kitchen.backends.eager",
        is_package=True,
        quantization=quantization,
    )
    backends = _package_module(
        "comfy_kitchen.backends",
        is_package=True,
        eager=eager,
    )
    root = _package_module(
        "comfy_kitchen",
        is_package=True,
        __h3_test_shim__=True,
        rms_rope_split_half_=rms_rope_split_half_,
        sol_attn_is_available=lambda device=None: False,
        backends=backends,
    )
    return {
        "comfy_kitchen": root,
        "comfy_kitchen.backends": backends,
        "comfy_kitchen.backends.eager": eager,
        "comfy_kitchen.backends.eager.quantization": quantization,
    }


def install_comfy_kitchen_shim() -> bool:
    """Install the pure-PyTorch comfy_kitchen shim when real comfy_kitchen is absent and torch is available.

    Never overrides an already-installed real comfy_kitchen package.
    Returns True if the shim was newly installed, False otherwise.
    """
    global KITCHEN
    if "comfy_kitchen" in sys.modules:
        KITCHEN = True
        return False
    if importlib.util.find_spec("comfy_kitchen") is not None:
        KITCHEN = True
        return False
    if importlib.util.find_spec("torch") is None:
        KITCHEN = False
        return False
    sys.modules.update(build_comfy_kitchen_shim())
    KITCHEN = True
    return True


def module(name, **attributes):
    result = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(result, key, value)
    return result


class FakeTokenizer:
    """SDTokenizer stand-in: one token per character, offset above the special ids."""

    def __init__(self, *args, **kwargs):
        self.tokenizer = None

    def tokenize_with_weights(self, text, disable_weights=True):
        return [[(1000 + ord(c), 1.0) for c in text]]


def text_processing():
    """backend.args and backend.text_processing, enough to import forge_h3.native.text_engine."""
    comfy = module("backend.text_processing._comfy", EMBEDDINGS=list, INF=float("inf"), SDTokenizer=FakeTokenizer,
                   SDClipModel=type("SDClipModel", (), {"__init__": lambda self, *a, **k: None}))
    emphasis = module("backend.text_processing.emphasis", uses_emphasis=lambda text: False,
                      EmphasisNone=type("EmphasisNone", (), {}))
    package = module("backend.text_processing", emphasis=emphasis, _comfy=comfy)
    args = module("backend.args", dynamic_args=types.SimpleNamespace(last_extra_generation_params={}),
                  args=types.SimpleNamespace(fp32_vae=False))
    return {"backend.args": args, "backend.text_processing": package,
            "backend.text_processing.emphasis": emphasis, "backend.text_processing._comfy": comfy}


def k_prediction():
    """backend.modules.k_prediction: Forge Neo's PredictionDiscreteFlow, as far as its sigma table goes."""
    import torch

    class PredictionDiscreteFlow(torch.nn.Module):
        def __init__(self, model_config):
            super().__init__()
            settings = getattr(model_config, "sampling_settings", None) or {}
            self.shift = self.multiplier = None
            self.set_parameters(shift=settings.get("shift", 1.0), multiplier=settings.get("multiplier", 1000))

        def set_parameters(self, *, shift=None, multiplier=None, timesteps=1000):
            self.shift = shift or self.shift
            self.multiplier = multiplier or self.multiplier
            self.register_buffer("sigmas", self.sigma((torch.arange(1, timesteps + 1, 1) / timesteps) * self.multiplier))

    return module("backend.modules.k_prediction", PredictionDiscreteFlow=PredictionDiscreteFlow)


def simple_schedule(predictor, n):
    """Forge Neo's Simple schedule (modules/sd_schedulers.py simple_scheduler) on a predictor's sigma table."""
    import torch
    step = len(predictor.sigmas) / n
    return torch.FloatTensor([float(predictor.sigmas[-(1 + int(x * step))]) for x in range(n)] + [0.0])


def engine_modules():
    """Everything forge_h3.native.engine imports from Forge Neo and huggingface_guess."""
    stubs = text_processing()
    prediction = k_prediction()
    memory = module("backend.memory_management", load_model_gpu=lambda patcher: None,
                    load_models_gpu=lambda patchers, memory_required=0: None, dtype_size=lambda dtype: 2,
                    should_use_fp16=lambda device: False, vae_device=lambda: "cpu")
    base = module("backend.diffusion_engine.base", ForgeDiffusionEngine=type("ForgeDiffusionEngine", (), {
                      # Forge Neo's own: the shift goes to the predictor
                      "set_shift": lambda self, shift, *args, **kwargs: setattr(self, "predictor_shift", shift)}),
                  ForgeObjects=types.SimpleNamespace)
    stubs.update({
        "backend": module("backend", memory_management=memory, args=stubs["backend.args"],
                          text_processing=stubs["backend.text_processing"]),
        "backend.memory_management": memory,
        "backend.modules": module("backend.modules", k_prediction=prediction),
        "backend.modules.k_prediction": prediction,
        "backend.diffusion_engine": module("backend.diffusion_engine", base=base),
        "backend.diffusion_engine.base": base,
        "backend.patcher": module("backend.patcher"),
        "backend.patcher.clip": module("backend.patcher.clip", CLIP=object),
        "backend.patcher.unet": module("backend.patcher.unet", UnetPatcher=object),
        "backend.patcher.vae": module("backend.patcher.vae", VAE=object),
        "huggingface_guess": module("huggingface_guess"),
        "huggingface_guess.latent": module("huggingface_guess.latent", LatentFormat=object),
        "huggingface_guess.model_list": module("huggingface_guess.model_list", BASE=object,
                                               ModelType=types.SimpleNamespace(FLOW="flow")),
    })
    return stubs
