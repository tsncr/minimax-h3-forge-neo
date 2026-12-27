"""Pure-PyTorch MiniMax H3 Temporal Latent Upscaler (V3/V2/V1/stock De-Smear / De-Rope).

Matches the tensor layout and metadata flags of `HyRo34/Minimax-H3-Temporal-Latent-Upscaler`
(`BobMcoy/MinimaxH3_Temporal_Upscaler4x`, CC BY-NC 4.0) 1-for-1 for `strict=True` loading:
- Stock (`h3_temporal_v2_bf16`): 326 tensors (adds `t_embed`)
- V1 (`has_phase`): 334 tensors (adds `in_phase_mlp`, `out_phase_mlp`)
- V2 (`has_deghost`): 348 tensors (adds `deghost_bridge`)
- V3-A (`has_motion_warp` + `win_attn` + `has_c16_head`): 385 tensors (recommended)
- V3-B RF (`has_rf_head`): 491 tensors (supported for loading; runs deterministic V3-A pass)

Plain PyTorch with zero ComfyUI dependency so CPU tests cover every architecture variant.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .video_vae import LATENTS_MEAN, LATENTS_STD

PRIMARY_NAME = "minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors"
KNOWN_NAMES = (
    PRIMARY_NAME,
    "minimax_h3_temporal_upscaler_4x_desmear_v2_bf16.safetensors",
    "minimax_h3_temporal_upscaler_4x_desmear_v1_bf16.safetensors",
    "h3_temporal_v2_bf16.safetensors",
    "minimax_h3_temporal_upscaler_4x_desmear_v3b_rf_exp_bf16.safetensors",
)
EXTRA_FOLDER = "h3_temporal_models"

CHANNELS = 512
LATENT_CHANNELS = 24
BLOCKS = 12
TEMPORAL_EVERY = 2
TEMPORAL_KERNEL = 5
EMBED_DIM = 64
GROUPS = 32
CHUNK_TRIGGER_T = 40
CHUNK_TRIGGER_VOXELS = 110_000
CHUNK_CORE = 30
CHUNK_HALO = 5


def is_temporal_upscaler(header: dict) -> bool:
    """True when a safetensors header matches the MiniMax H3 Temporal Latent Upscaler layout."""
    conv_in = header.get("conv_in.weight")
    shape = tuple(conv_in.get("shape", ())) if isinstance(conv_in, dict) else ()
    return (
        shape == (CHANNELS, LATENT_CHANNELS, 3, 3, 3)
        and "t_embed.0.weight" in header
        and "embed.0.weight" in header
        and "spatial_residual.depthwise.weight" not in header
    )


def rank_checkpoint_header(header: dict, name: str = "") -> int:
    """Rank temporal checkpoints, preferring deterministic V3-A > V2 > V1 > stock > V3-B RF."""
    has_rf = "rf_conv_in.weight" in header
    has_mw = "motion_warp.flow_head.weight" in header
    has_c16 = "c16_head.out_proj.weight" in header
    has_deghost = "deghost_bridge.out_proj.weight" in header
    has_phase = "in_phase_mlp.0.weight" in header
    if has_mw and has_c16 and not has_rf:
        return 500
    if has_deghost and not has_rf:
        return 400
    if has_phase and not has_rf:
        return 300
    if not has_rf:
        return 200
    # Experimental V3-B RF works in deterministic mode, but V3-A is preferred when both exist.
    return 100 if "v3b" in (name or "").lower() else 150


def strip_state_dict_prefix(sd: dict) -> dict:
    """Unwrap nested state_dict containers and strip common `model.`/`upscaler.`/`module.` prefixes."""
    for key in ("state_dict", "model", "upscaler"):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    for prefix in ("model.", "upscaler.", "module."):
        if any(k.startswith(prefix) for k in sd):
            sd = {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in sd.items()}
    return sd


def _block_layout(blocks: int = BLOCKS) -> list[str]:
    layout = []
    for index in range(blocks):
        layout.append("res")
        if index % TEMPORAL_EVERY == 0:
            layout.append("temporal")
    return layout


def _fp32_group_norm(x: torch.Tensor, norm: nn.GroupNorm) -> torch.Tensor:
    w = norm.weight.float() if norm.weight is not None else None
    b = norm.bias.float() if norm.bias is not None else None
    return F.group_norm(x.float(), norm.num_groups, w, b, norm.eps).to(x.dtype)


def _film_mod(emb_proj: nn.Linear, out_emb: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    emb_out = emb_proj(F.silu(out_emb).to(emb_proj.weight.dtype))
    if emb_out.shape[0] == 1:
        scale, shift = emb_out.view(1, -1, 1, 1, 1).chunk(2, dim=1)
    else:
        scale, shift = emb_out.transpose(0, 1).contiguous().view(1, -1, emb_out.shape[0], 1, 1).chunk(2, dim=1)
    return scale.to(dtype), shift.to(dtype)


def compute_in_phase_features(t_in: int, device, dtype: torch.dtype) -> torch.Tensor:
    """8-channel mod-5 phase encoding for input latent tokens."""
    idx = torch.arange(t_in, device=device)
    mod5 = idx % 5
    oh = F.one_hot(mod5, 5).float()
    is_single = (mod5 == 0).float()[:, None]
    ang = (2.0 * math.pi / 5.0) * mod5.float()[:, None]
    return torch.cat((oh, is_single, torch.sin(ang), torch.cos(ang)), dim=1).to(dtype)


def compute_out_phase_features(source_times, target_times, device, dtype: torch.dtype) -> torch.Tensor:
    """21-channel phase & harmonic encoding aligning dilated output tokens to H3's 17-frame block grid."""
    src_t = torch.as_tensor(source_times, dtype=torch.float64, device=device)
    dst_t = torch.as_tensor(target_times, dtype=torch.float64, device=device).clamp(src_t[0], src_t[-1])
    hi = torch.searchsorted(src_t, dst_t, right=True).clamp(1, src_t.numel() - 1)
    lo = hi - 1
    span = (src_t[hi] - src_t[lo]).clamp_min(1e-6)
    frac = ((dst_t - src_t[lo]) / span).float()[:, None]
    span_norm = (span / 4.0).float()[:, None]

    t_out = dst_t.numel()
    out_idx = torch.arange(t_out, device=device)
    out_oh = F.one_hot(out_idx % 5, 5).float()
    lo_oh = F.one_hot(lo % 5, 5).float()

    block_pos = torch.remainder(dst_t, 17.0).float()[:, None]
    harmonics = []
    for k in (1.0, 2.0, 4.0):
        a = (2.0 * math.pi * k / 17.0) * block_pos
        harmonics.extend((torch.sin(a), torch.cos(a)))
    sub4 = torch.remainder(block_pos - 1.0, 4.0) / 4.0
    sub4_ang = 2.0 * math.pi * sub4
    feats = torch.cat(
        (out_oh, lo_oh, frac, span_norm, *harmonics, sub4, torch.sin(sub4_ang), torch.cos(sub4_ang)), dim=1
    )
    return feats.to(dtype)


def _slabs(t_out: int, slab_size: int = 8):
    for t0 in range(0, t_out, slab_size):
        yield t0, min(t_out, t0 + slab_size)


def resample_temporal(features: torch.Tensor, source_times, target_times) -> torch.Tensor:
    """Linearly resample `[B, C, T_in, H, W]` along time onto `target_times`."""
    device = features.device
    src_t = torch.as_tensor(source_times, dtype=torch.float64)
    dst_t = torch.as_tensor(target_times, dtype=torch.float64).clamp(src_t[0], src_t[-1])
    hi = torch.searchsorted(src_t, dst_t, right=True).clamp(1, src_t.numel() - 1)
    lo = hi - 1
    span = (src_t[hi] - src_t[lo]).clamp_min(1e-6)
    fraction = ((dst_t - src_t[lo]) / span).to(device=device, dtype=features.dtype)
    lo_dev = lo.to(device)
    hi_dev = hi.to(device)
    n, c, _, h, w = features.shape
    out_t = int(dst_t.numel())
    out = torch.empty((n, c, out_t, h, w), dtype=features.dtype, device=device)
    for t0, t1 in _slabs(out_t):
        w_slab = fraction[t0:t1].view(1, 1, -1, 1, 1)
        out[:, :, t0:t1] = torch.lerp(
            features.index_select(2, lo_dev[t0:t1]),
            features.index_select(2, hi_dev[t0:t1]),
            w_slab,
        )
    return out


class TemporalResBlock(nn.Module):
    """3D ResBlock supporting both broadcast `[1, 64]` and per-token `[T, 64]` embeddings."""

    def __init__(self, channels: int, emb_dim: int = EMBED_DIM):
        super().__init__()
        self.in_layers = nn.Sequential(
            nn.GroupNorm(GROUPS, channels),
            nn.SiLU(),
            nn.Conv3d(channels, channels, 3, padding=1),
        )
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(emb_dim, 2 * channels))
        self.out_norm = nn.GroupNorm(GROUPS, channels)
        self.out_layers = nn.Sequential(nn.SiLU(), nn.Identity(), nn.Conv3d(channels, channels, 3, padding=1))

    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        h = self.in_layers[2](F.silu(_fp32_group_norm(x, self.in_layers[0])))
        emb_out = self.emb_layers(embedding.to(self.emb_layers[1].weight.dtype))
        if emb_out.shape[0] == 1:
            scale, shift = emb_out.to(h.dtype)[:, :, None, None, None].chunk(2, dim=1)
        else:
            scale, shift = emb_out.transpose(0, 1).contiguous().view(1, -1, emb_out.shape[0], 1, 1).to(h.dtype).chunk(2, dim=1)
        h = _fp32_group_norm(h, self.out_norm) * (1.0 + scale) + shift
        return x + self.out_layers(h)


class TemporalConvBlock(nn.Module):
    """Depthwise temporal convolution followed by pointwise projection."""

    def __init__(self, channels: int, temporal_kernel: int = TEMPORAL_KERNEL):
        super().__init__()
        self.norm = nn.GroupNorm(GROUPS, channels)
        self.dwconv = nn.Conv3d(
            channels,
            channels,
            (temporal_kernel, 1, 1),
            padding=(temporal_kernel // 2, 0, 0),
            groups=channels,
        )
        self.pwconv = nn.Conv3d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pwconv(self.dwconv(F.silu(_fp32_group_norm(x, self.norm))))


class MotionWarpTemporalResampler(nn.Module):
    """Pure-PyTorch 2D motion-warped temporal resampler using slabbed `F.grid_sample`."""

    def __init__(self, channels: int = CHANNELS, proj_ch: int = 64, emb_dim: int = EMBED_DIM, max_shift: float = 8.0):
        super().__init__()
        self.max_shift = float(max_shift)
        self.norm = nn.GroupNorm(GROUPS, channels, eps=1e-6)
        self.feat_proj = nn.Conv3d(channels, proj_ch, 1)
        pair_ch = proj_ch * 3
        self.emb_proj = nn.Linear(emb_dim, pair_ch * 2)
        self.conv1 = nn.Conv3d(pair_ch, 96, (1, 3, 3), padding=(0, 1, 1))
        self.conv2 = nn.Conv3d(96, 64, (1, 3, 3), padding=(0, 1, 1))
        self.flow_head = nn.Conv3d(64, 5, (1, 3, 3), padding=(0, 1, 1))

    def forward(self, features: torch.Tensor, source_times, target_times, out_emb: torch.Tensor) -> torch.Tensor:
        device = features.device
        dtype = features.dtype
        b, c, _, h, w = features.shape
        src_t = torch.as_tensor(source_times, dtype=torch.float64)
        dst_t = torch.as_tensor(target_times, dtype=torch.float64).clamp(src_t[0], src_t[-1])
        hi = torch.searchsorted(src_t, dst_t, right=True).clamp(1, src_t.numel() - 1)
        lo = hi - 1
        span = (src_t[hi] - src_t[lo]).clamp_min(1e-6)
        fraction = ((dst_t - src_t[lo]) / span).to(device=device, dtype=torch.float32)
        lo_dev = lo.to(device)
        hi_dev = hi.to(device)
        t_out = int(dst_t.numel())

        p_in = self.feat_proj(F.silu(_fp32_group_norm(features, self.norm)))
        scale_all, shift_all = _film_mod(self.emb_proj, out_emb, p_in.dtype)

        ys = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=device, dtype=torch.float32)
        xs = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        base_grid = torch.stack((gx, gy), dim=-1).view(1, h, w, 2)
        sx = 2.0 / float(w)
        sy = 2.0 / float(h)

        out = torch.empty((b, c, t_out, h, w), dtype=dtype, device=device)
        for t0, t1 in _slabs(t_out):
            dt = t1 - t0
            lo_s, hi_s = lo_dev[t0:t1], hi_dev[t0:t1]
            p_lo = p_in.index_select(2, lo_s)
            p_hi = p_in.index_select(2, hi_s)
            pair = torch.cat((p_lo, p_hi, p_hi - p_lo), dim=1)
            sc = scale_all if scale_all.shape[2] == 1 else scale_all[:, :, t0:t1]
            sh = shift_all if shift_all.shape[2] == 1 else shift_all[:, :, t0:t1]
            pair = F.silu(pair * (1.0 + sc) + sh)
            flow = self.flow_head(F.silu(self.conv2(F.silu(self.conv1(pair))))).float()
            flow_hw = flow.permute(0, 2, 3, 4, 1).reshape(b * dt, h, w, 5)
            dx_lo = self.max_shift * torch.tanh(flow_hw[..., 0]) * sx
            dy_lo = self.max_shift * torch.tanh(flow_hw[..., 1]) * sy
            dx_hi = self.max_shift * torch.tanh(flow_hw[..., 2]) * sx
            dy_hi = self.max_shift * torch.tanh(flow_hw[..., 3]) * sy
            dg = 0.5 * torch.tanh(flow_hw[..., 4]).view(b, 1, dt, h, w)

            grid_lo = torch.stack((base_grid[..., 0] + dx_lo, base_grid[..., 1] + dy_lo), dim=-1)
            grid_hi = torch.stack((base_grid[..., 0] + dx_hi, base_grid[..., 1] + dy_hi), dim=-1)
            f_lo = features.index_select(2, lo_s).permute(0, 2, 1, 3, 4).reshape(b * dt, c, h, w).float()
            f_hi = features.index_select(2, hi_s).permute(0, 2, 1, 3, 4).reshape(b * dt, c, h, w).float()
            w_lo = F.grid_sample(f_lo, grid_lo, mode="bilinear", padding_mode="border", align_corners=False)
            w_hi = F.grid_sample(f_hi, grid_hi, mode="bilinear", padding_mode="border", align_corners=False)
            w_lo = w_lo.view(b, dt, c, h, w).permute(0, 2, 1, 3, 4)
            w_hi = w_hi.view(b, dt, c, h, w).permute(0, 2, 1, 3, 4)
            alpha = (fraction[t0:t1].view(1, 1, dt, 1, 1) + dg).clamp(0.0, 1.0)
            out[:, :, t0:t1] = torch.lerp(w_lo, w_hi, alpha).to(dtype)
        return out


class _Windowed3DAttentionExt(nn.Module):
    """Arbitrary-shape Windowed 3D Self-Attention (5x8x8 windows with auto pad/unpad)."""

    def __init__(self, channels: int = CHANNELS, dim: int = 192, heads: int = 6, emb_dim: int = EMBED_DIM,
                 window: tuple[int, int, int] = (5, 8, 8)):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.window = window
        self.norm = nn.GroupNorm(GROUPS, channels, eps=1e-6)
        self.in_proj = nn.Conv3d(channels, dim, 1)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.emb_proj = nn.Linear(emb_dim, dim * 2)
        self.out_proj = nn.Conv3d(dim, channels, 1)
        wt, wh, ww = window
        self.pos_emb = nn.Parameter(torch.zeros(1, wt * wh * ww, dim))

    def forward(self, x: torch.Tensor, out_emb: torch.Tensor) -> torch.Tensor:
        b, _, t, h, w = x.shape
        wt, wh, ww = self.window
        pt = (wt - (t % wt)) % wt
        ph = (wh - (h % wh)) % wh
        pw = (ww - (w % ww)) % ww
        f = self.in_proj(F.silu(_fp32_group_norm(x, self.norm)))
        if pt or ph or pw:
            f = F.pad(f, (0, pw, 0, ph, 0, pt))
        tp, hp, wp = t + pt, h + ph, w + pw
        nt, nh, nw = tp // wt, hp // wh, wp // ww
        n_win = nt * nh * nw
        win_len = wt * wh * ww
        fw = f.view(b, self.dim, nt, wt, nh, wh, nw, ww)
        fw = fw.permute(0, 2, 4, 6, 3, 5, 7, 1).contiguous().view(b * n_win, win_len, self.dim)
        fw = fw + self.pos_emb.to(dtype=fw.dtype, device=fw.device)
        qkv = self.qkv(fw).view(b * n_win, win_len, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_mask = None
        if pt or ph or pw:
            valid = torch.zeros((1, tp, hp, wp), device=x.device, dtype=torch.bool)
            valid[:, :t, :h, :w] = True
            vw = valid.view(1, nt, wt, nh, wh, nw, ww).permute(0, 1, 3, 5, 2, 4, 6).contiguous().view(n_win, win_len)
            if b > 1:
                vw = vw.repeat(b, 1)
            attn_mask = vw[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = self.proj(out.transpose(1, 2).contiguous().view(b * n_win, win_len, self.dim))
        out = out.view(b, nt, nh, nw, wt, wh, ww, self.dim).permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous()
        out = out.view(b, self.dim, tp, hp, wp)
        if pt or ph or pw:
            out = out[:, :, :t, :h, :w]
        scale, shift = _film_mod(self.emb_proj, out_emb, out.dtype)
        out = F.silu(out * (1.0 + scale) + shift)
        return x + self.out_proj(out)


class _MultiScalePyramidExt(nn.Module):
    """Multi-scale spatial-temporal dilation pyramid (alternate V3 wide-field mode)."""

    def __init__(self, channels: int = CHANNELS, mid_ch: int = 128, emb_dim: int = EMBED_DIM):
        super().__init__()
        self.norm = nn.GroupNorm(GROUPS, channels, eps=1e-6)
        self.in_proj = nn.Conv3d(channels, mid_ch, 1)
        self.dw_s2 = nn.Conv3d(mid_ch, mid_ch, 3, padding=(1, 2, 2), dilation=(1, 2, 2), groups=mid_ch)
        self.dw_t2s2 = nn.Conv3d(mid_ch, mid_ch, 3, padding=(2, 2, 2), dilation=(2, 2, 2), groups=mid_ch)
        self.dw_s4 = nn.Conv3d(mid_ch, mid_ch, 3, padding=(1, 4, 4), dilation=(1, 4, 4), groups=mid_ch)
        self.fuse = nn.Conv3d(mid_ch * 3, mid_ch, 1)
        self.emb_proj = nn.Linear(emb_dim, mid_ch * 2)
        self.out_proj = nn.Conv3d(mid_ch, channels, 1)

    def forward(self, x: torch.Tensor, out_emb: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(F.silu(_fp32_group_norm(x, self.norm)))
        f = self.fuse(torch.cat((self.dw_s2(h), self.dw_t2s2(h), self.dw_s4(h)), dim=1))
        scale, shift = _film_mod(self.emb_proj, out_emb, f.dtype)
        f = F.silu(f * (1.0 + scale) + shift)
        return x + self.out_proj(f)


class DeGhostTemporalBridge(nn.Module):
    """Multi-dilation residual temporal de-ghosting block with optional V3 wide-field extension."""

    def __init__(self, channels: int = CHANNELS, mid_ch: int = 128, emb_dim: int = EMBED_DIM,
                 fp32_norm: bool = False, wide_mode: str = "none"):
        super().__init__()
        self.fp32_norm = bool(fp32_norm)
        self.wide_mode = str(wide_mode)
        self.norm = nn.GroupNorm(GROUPS, channels, eps=1e-6)
        self.in_proj = nn.Conv3d(channels, mid_ch, 1)
        self.dw_d1 = nn.Conv3d(mid_ch, mid_ch, (5, 3, 3), padding=(2, 1, 1), dilation=(1, 1, 1), groups=mid_ch)
        self.dw_d2 = nn.Conv3d(mid_ch, mid_ch, (5, 3, 3), padding=(4, 1, 1), dilation=(2, 1, 1), groups=mid_ch)
        self.fuse = nn.Conv3d(mid_ch * 2, mid_ch, 1)
        self.emb_proj = nn.Linear(emb_dim, mid_ch * 2)
        self.out_proj = nn.Conv3d(mid_ch, channels, 1)
        if self.wide_mode == "win_attn":
            self.wide_ext = _Windowed3DAttentionExt(channels=channels, dim=192, heads=6, emb_dim=emb_dim)
        elif self.wide_mode == "ms_pyramid":
            self.wide_ext = _MultiScalePyramidExt(channels=channels, mid_ch=mid_ch, emb_dim=emb_dim)
        else:
            self.wide_ext = None

    def forward(self, x: torch.Tensor, out_emb: torch.Tensor) -> torch.Tensor:
        nx = _fp32_group_norm(x, self.norm) if self.fp32_norm else self.norm(x)
        h = self.in_proj(F.silu(nx))
        f = self.fuse(torch.cat((self.dw_d1(h), self.dw_d2(h)), dim=1))
        scale, shift = _film_mod(self.emb_proj, out_emb, f.dtype)
        f = F.silu(f * (1.0 + scale) + shift)
        x = x + self.out_proj(f)
        if self.wide_ext is not None:
            x = self.wide_ext(x, out_emb)
        return x


class C16MotionRefiner(nn.Module):
    """Lightweight motion-gated side-head for auxiliary channels `ch16..23`."""

    def __init__(self, channels: int = CHANNELS, mid_ch: int = 128, emb_dim: int = EMBED_DIM):
        super().__init__()
        self.in_proj = nn.Conv3d(channels, mid_ch, 1)
        self.mot_proj = nn.Conv3d(1, mid_ch, 1)
        self.emb_proj = nn.Linear(emb_dim, mid_ch * 2)
        self.dw = nn.Conv3d(mid_ch, mid_ch, 3, padding=1, groups=mid_ch)
        self.pw = nn.Conv3d(mid_ch, mid_ch, 1)
        self.out_proj = nn.Conv3d(mid_ch, 8, 1)

    def forward(self, h: torch.Tensor, out_emb: torch.Tensor) -> torch.Tensor:
        if h.shape[2] > 1:
            td = h.float().diff(dim=2).abs().mean(dim=1, keepdim=True)
            mot = 0.5 * (
                torch.cat((td[:, :, :1], td), dim=2) + torch.cat((td, td[:, :, -1:]), dim=2)
            )
            mot = mot.clamp(0.0, 4.0).to(h.dtype)
        else:
            mot = h.new_zeros((h.shape[0], 1, h.shape[2], h.shape[3], h.shape[4]))
        f = self.in_proj(h) + self.mot_proj(mot)
        scale, shift = _film_mod(self.emb_proj, out_emb, f.dtype)
        f = F.silu(f * (1.0 + scale) + shift)
        f = F.silu(self.pw(self.dw(f)))
        return self.out_proj(f)


class _RFLoRAConv3d(nn.Module):
    """Low-rank Conv3d residual adapter present on V3-B checkpoints (loaded for strict=True parity)."""

    def __init__(self, channels: int = CHANNELS, rank: int = 32):
        super().__init__()
        self.down = nn.Conv3d(channels, rank, 3, padding=1, bias=False)
        self.up = nn.Conv3d(rank, channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


class TemporalLatentUpscaler(nn.Module):
    """MiniMax H3 temporal latent upscaler supporting stock, V1, V2, V3-A, and V3-B checkpoints."""

    def __init__(
        self,
        in_channels: int = LATENT_CHANNELS,
        channels: int = CHANNELS,
        in_blocks: int = BLOCKS,
        out_blocks: int = BLOCKS,
        temporal_kernel: int = TEMPORAL_KERNEL,
        *,
        has_temporal: bool = True,
        has_phase: bool = False,
        has_deghost: bool = False,
        deghost_fp32_norm: bool = False,
        deghost_wide_mode: str = "none",
        has_motion_warp: bool = False,
        has_c16_head: bool = False,
        has_rf_head: bool = False,
        rf_lora_rank: int = 32,
        native_4x: bool = False,
        max_t_embed: float = 2.0,
    ):
        super().__init__()
        self.has_temporal = bool(has_temporal)
        self.has_phase = bool(has_phase)
        self.has_deghost = bool(has_deghost)
        self.deghost_fp32_norm = bool(deghost_fp32_norm)
        self.deghost_wide_mode = str(deghost_wide_mode)
        self.has_motion_warp = bool(has_motion_warp)
        self.has_c16_head = bool(has_c16_head)
        self.has_rf_head = bool(has_rf_head)
        self.native_4x = bool(native_4x)
        self.max_t_embed = float(max_t_embed)

        self.conv_in = nn.Conv3d(in_channels, channels, 3, padding=1)
        self.embed = nn.Sequential(nn.Linear(1, EMBED_DIM), nn.SiLU(), nn.Linear(EMBED_DIM, EMBED_DIM))

        def _stack(count: int) -> nn.ModuleList:
            return nn.ModuleList(
                TemporalResBlock(channels) if kind == "res" else TemporalConvBlock(channels, temporal_kernel)
                for kind in _block_layout(count)
            )

        self.in_blocks = _stack(in_blocks)
        self.out_blocks = _stack(out_blocks)
        self.norm_out = nn.GroupNorm(GROUPS, channels)
        self.conv_out = nn.Conv3d(channels, in_channels, 3, padding=1)

        if self.has_temporal:
            self.t_embed = nn.Sequential(nn.Linear(1, EMBED_DIM), nn.SiLU(), nn.Linear(EMBED_DIM, EMBED_DIM))
        else:
            self.t_embed = None
        if self.has_phase:
            self.in_phase_mlp = nn.Sequential(nn.Linear(8, EMBED_DIM), nn.SiLU(), nn.Linear(EMBED_DIM, EMBED_DIM))
            self.out_phase_mlp = nn.Sequential(nn.Linear(21, 128), nn.SiLU(), nn.Linear(128, EMBED_DIM))
        else:
            self.in_phase_mlp = None
            self.out_phase_mlp = None
        if self.has_deghost:
            self.deghost_bridge = DeGhostTemporalBridge(
                channels=channels,
                mid_ch=128,
                emb_dim=EMBED_DIM,
                fp32_norm=deghost_fp32_norm,
                wide_mode=deghost_wide_mode,
            )
        else:
            self.deghost_bridge = None
        if self.has_motion_warp:
            self.motion_warp = MotionWarpTemporalResampler(
                channels=channels, proj_ch=64, emb_dim=EMBED_DIM, max_shift=8.0
            )
        else:
            self.motion_warp = None
        if self.has_c16_head:
            self.c16_head = C16MotionRefiner(channels=channels, mid_ch=128, emb_dim=EMBED_DIM)
        else:
            self.c16_head = None
        if self.has_rf_head:
            self.rf_conv_in = nn.Conv3d(in_channels * 2, channels, 3, padding=1)
            self.rf_sigma_embed = nn.Sequential(nn.Linear(1, EMBED_DIM), nn.SiLU(), nn.Linear(EMBED_DIM, EMBED_DIM))
            self.rf_in_loras = nn.ModuleDict()
            for i, blk in enumerate(self.in_blocks):
                if isinstance(blk, TemporalResBlock):
                    self.rf_in_loras[f"b{i}_in"] = _RFLoRAConv3d(channels, rf_lora_rank)
                    self.rf_in_loras[f"b{i}_out"] = _RFLoRAConv3d(channels, rf_lora_rank)
            self.rf_out_loras = nn.ModuleDict()
            for i, blk in enumerate(self.out_blocks):
                if isinstance(blk, TemporalResBlock):
                    self.rf_out_loras[f"b{i}_in"] = _RFLoRAConv3d(channels, rf_lora_rank)
                    self.rf_out_loras[f"b{i}_out"] = _RFLoRAConv3d(channels, rf_lora_rank)
            self.rf_norm_out = nn.GroupNorm(GROUPS, channels, eps=1e-5)
            self.rf_conv_out = nn.Conv3d(channels, in_channels, 3, padding=1)
        else:
            self.rf_conv_in = None
            self.rf_sigma_embed = None
            self.rf_in_loras = None
            self.rf_out_loras = None
            self.rf_norm_out = None
            self.rf_conv_out = None

    def _run_blocks(self, blocks: nn.ModuleList, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        for block in blocks:
            x = block(x, emb) if isinstance(block, TemporalResBlock) else block(x)
        return x

    def memory_required(self, latent_shape, out_t: int, dtype=torch.bfloat16) -> int:
        """Estimated activation VRAM in bytes for one temporal expansion pass."""
        n, _, t_in, h, w = latent_shape[:5]
        out_t_i = int(out_t)
        t_max = max(int(t_in), out_t_i)
        if out_t_i > CHUNK_TRIGGER_T and out_t_i * int(h) * int(w) > CHUNK_TRIGGER_VOXELS:
            t_max = min(t_max, CHUNK_TRIGGER_T)
        itemsize = torch.finfo(dtype).bits // 8 if dtype.is_floating_point else 2
        return int(n * self.conv_in.out_channels * (2 * t_max + 96) * h * w * itemsize)

    def forward_temporal(
        self,
        x: torch.Tensor,
        *,
        ratio: float,
        source_times,
        target_times,
        t_embed_max: float | None = None,
    ) -> torch.Tensor:
        """Temporally expand a DiT video latent `[B, 24, T_in, H, W]` onto `target_times`."""
        dtype = self.conv_in.weight.dtype
        shape = (1, -1, 1, 1, 1)
        mean = torch.tensor(LATENTS_MEAN, device=x.device, dtype=torch.float32).view(shape)
        std = torch.tensor(LATENTS_STD, device=x.device, dtype=torch.float32).view(shape)
        # Double-normalized channel space matching LBH-123-AI & BobMcoy training convention.
        h_in = ((x.float() - mean) / std).to(dtype)

        spatial_emb = self.embed(torch.zeros((1, 1), device=x.device, dtype=dtype))
        if self.t_embed is not None:
            cap = self.max_t_embed if t_embed_max is None else float(t_embed_max)
            embed_val = min(float(ratio) - 1.0, cap)
            emb = spatial_emb + self.t_embed(torch.full((1, 1), embed_val, device=x.device, dtype=dtype))
        else:
            emb = spatial_emb

        if self.in_phase_mlp is not None and self.out_phase_mlp is not None:
            in_emb = emb + self.in_phase_mlp(compute_in_phase_features(h_in.shape[2], x.device, dtype))
            out_emb = emb + self.out_phase_mlp(compute_out_phase_features(source_times, target_times, x.device, dtype))
        else:
            in_emb = emb
            out_emb = emb

        h = self.conv_in(h_in)
        h = self._run_blocks(self.in_blocks, h, in_emb)
        if self.motion_warp is not None:
            h = self.motion_warp(h, source_times, target_times, out_emb)
        else:
            h = resample_temporal(h, source_times, target_times)
        if self.deghost_bridge is not None:
            h = self.deghost_bridge(h, out_emb)
        h = self._run_blocks(self.out_blocks, h, out_emb)

        h_out = F.silu(_fp32_group_norm(h, self.norm_out))
        out = self.conv_out(h_out)
        if self.c16_head is not None and out.shape[1] >= 24:
            delta_c16 = self.c16_head(h_out, out_emb)
            out = torch.cat((out[:, :16], out[:, 16:24] + delta_c16, out[:, 24:]), dim=1)
        return (out.float() * std + mean)


def build(state_dict: dict, metadata: dict | None = None, dtype=torch.bfloat16) -> TemporalLatentUpscaler:
    """Build a TemporalLatentUpscaler strictly from a safetensors state dict and header metadata."""
    sd = strip_state_dict_prefix(state_dict)
    meta = metadata or {}

    channels = int(sd["conv_in.weight"].shape[0])
    in_channels = int(sd["conv_in.weight"].shape[1])
    in_blocks = len({k.split(".")[1] for k in sd if k.startswith("in_blocks.") and ".in_layers." in k})
    out_blocks = len({k.split(".")[1] for k in sd if k.startswith("out_blocks.") and ".in_layers." in k})
    temporal_kernel = int(sd["in_blocks.1.dwconv.weight"].shape[2]) if "in_blocks.1.dwconv.weight" in sd else TEMPORAL_KERNEL

    has_temporal = "t_embed.0.weight" in sd
    has_phase = "in_phase_mlp.0.weight" in sd and "out_phase_mlp.0.weight" in sd
    has_deghost = "deghost_bridge.out_proj.weight" in sd
    has_motion_warp = "motion_warp.flow_head.weight" in sd
    has_c16_head = "c16_head.out_proj.weight" in sd
    has_rf_head = "rf_conv_in.weight" in sd and "rf_conv_out.weight" in sd

    native_4x = str(meta.get("native_4x", "")).strip().lower() in ("1", "true", "yes")
    max_t_embed = float(meta.get("max_t_embed", "3.0" if native_4x else "2.0"))
    deghost_fp32_norm = str(meta.get("deghost_fp32_norm", "0")).strip().lower() in ("1", "true", "yes")
    if "deghost_bridge.wide_ext.qkv.weight" in sd:
        deghost_wide_mode = "win_attn"
    elif "deghost_bridge.wide_ext.dw_s4.weight" in sd:
        deghost_wide_mode = "ms_pyramid"
    else:
        deghost_wide_mode = str(meta.get("deghost_wide_mode", "none"))
    if "rf_in_loras.b0_in.down.weight" in sd:
        rf_lora_rank = int(sd["rf_in_loras.b0_in.down.weight"].shape[0])
    else:
        rf_lora_rank = int(meta.get("rf_lora_rank", "32"))

    # Exit inference_mode so assigned parameters keep valid version counters when ModelPatcher moves them.
    with torch.inference_mode(False):
        with torch.device("meta"):
            model = TemporalLatentUpscaler(
                in_channels=in_channels,
                channels=channels,
                in_blocks=in_blocks,
                out_blocks=out_blocks,
                temporal_kernel=temporal_kernel,
                has_temporal=has_temporal,
                has_phase=has_phase,
                has_deghost=has_deghost,
                deghost_fp32_norm=deghost_fp32_norm,
                deghost_wide_mode=deghost_wide_mode,
                has_motion_warp=has_motion_warp,
                has_c16_head=has_c16_head,
                has_rf_head=has_rf_head,
                rf_lora_rank=rf_lora_rank,
                native_4x=native_4x,
                max_t_embed=max_t_embed,
            )
        model.load_state_dict(
            {k: v.clone().to(dtype) if v.is_inference() else v.to(dtype) for k, v in sd.items()},
            assign=True,
            strict=True,
        )
        return model.eval().requires_grad_(False)


# Exit inference_mode (not just no_grad) so outputs called from processing.py:915 stay ordinary mutable tensors.
def expand_temporal(
    model: TemporalLatentUpscaler,
    video: torch.Tensor,
    *,
    ratio: float,
    source_times,
    target_times,
    t_embed_max: float | None = None,
    force_chunked: bool = False,
) -> torch.Tensor:
    """Expand `video` `[B, 24, T_in, H, W]` onto `target_times` with phase-aligned chunking for long clips."""
    with torch.inference_mode(False), torch.no_grad():
        if video.is_inference():
            video = video.clone()
        out_t = len(target_times)
        h, w = int(video.shape[3]), int(video.shape[4])
        if force_chunked or (out_t > CHUNK_TRIGGER_T and out_t * h * w > CHUNK_TRIGGER_VOXELS):
            t_in = int(video.shape[2])
            chunk_core = CHUNK_CORE
            halo = CHUNK_HALO
            out_buf = torch.empty((video.shape[0], video.shape[1], out_t, h, w), dtype=torch.float32, device=video.device)
            for c0 in range(0, out_t, chunk_core):
                c1 = min(out_t, c0 + chunk_core)
                w0 = max(0, c0 - halo)
                w1 = min(out_t, c1 + halo)
                sub_targets = list(target_times[w0:w1])
                t_lo = float(sub_targets[0]) - 6.0
                t_hi = float(sub_targets[-1]) + 6.0
                s0 = 0
                while s0 + 5 < t_in and source_times[s0 + 5] <= t_lo:
                    s0 += 5
                s1 = t_in
                while s1 - 1 > s0 + 2 and source_times[s1 - 2] >= t_hi:
                    s1 -= 1
                if s1 - s0 < 2:
                    s0 = max(0, (s0 // 5) * 5)
                    s1 = min(t_in, max(s0 + 2, s1))
                sub_out = model.forward_temporal(
                    video[:, :, s0:s1],
                    ratio=ratio,
                    source_times=list(source_times[s0:s1]),
                    target_times=sub_targets,
                    t_embed_max=t_embed_max,
                )
                keep_start = c0 - w0
                keep_end = keep_start + (c1 - c0)
                out_buf[:, :, c0:c1] = sub_out[:, :, keep_start:keep_end].float()
                del sub_out
            return out_buf
        return model.forward_temporal(
            video,
            ratio=ratio,
            source_times=source_times,
            target_times=target_times,
            t_embed_max=t_embed_max,
        ).float()
