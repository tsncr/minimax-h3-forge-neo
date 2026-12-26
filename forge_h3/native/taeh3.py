"""TAE preview decoders for MiniMax H3, for Forge Neo's TAESD live preview.

Forge asks sd_vae_taesd.decoder_model() for a decoder; for H3 the extension answers with one of these, which turns
the packed latent into either the middle video frame or a multi-frame storyboard contact sheet:

- madebyollin's taeh3 (taehv, MIT, the default download): a temporal TAEHV decoder (MemBlocks carrying the previous
  latent frame, 4x time and 16x space upscale), decoded with H3's five-token chunks as taehv.py does;
- Kijai's earlier taeh3 (Kijai/MiniMax-H3-TAE): a per-frame 2D decoder in the TAESD layout, still read when that file
  is the one in models/VAE-taesd.

Which one a file holds is read from its tensor names.
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

# madebyollin/taehv at 62f7591 (its MIT license covers the decoder ported below)
URL = "https://github.com/madebyollin/taehv/raw/62f7591f59dfbb4c3c02b7a621d180a9eeaba26c/safetensors/taeh3.safetensors"
FILE_NAME = "taeh3.safetensors"
LATENT_CHANNELS = 24
PATCH_SIZE = 2
# H3's video VAE decodes five latent tokens per chunk; the temporal TAE output keeps that chunking
CHUNK_TOKENS = 5
DROPPED_TOKENS = 3
# the MemBlocks reach about 7.5 latent tokens back (three per stage, the last stage at twice the token rate)
WARMUP_CHUNKS = 2

LIVE_PREVIEW_GRID_SETTING = "h3_live_preview_grid"
PREVIEW_GRID_SINGLE = "Middle frame"
PREVIEW_GRID_2X2 = "2x2 (4 frames)"
PREVIEW_GRID_2X3 = "2x3 (6 frames)"
PREVIEW_GRID_CHOICES = (PREVIEW_GRID_2X2, PREVIEW_GRID_2X3, PREVIEW_GRID_SINGLE)
DEFAULT_PREVIEW_GRID = PREVIEW_GRID_2X2
MAX_STORYBOARD_EDGE = 1024
STORYBOARD_GAP = 2
STORYBOARD_BG = 0.08


def conv(n_in, n_out, bias=True):
    return nn.Conv2d(n_in, n_out, 3, padding=1, bias=bias)


class Clamp(nn.Module):
    def forward(self, x):
        return torch.tanh(x / 3) * 3


class Block(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.conv = nn.Sequential(conv(n_in, n_out), nn.ReLU(), conv(n_out, n_out), nn.ReLU(), conv(n_out, n_out))
        self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
        self.fuse = nn.ReLU()

    def forward(self, x):
        return self.fuse(self.conv(x) + self.skip(x))


def decoder() -> nn.Sequential:
    """Kijai's per-frame 2D decoder."""
    up = lambda: nn.Upsample(scale_factor=2)  # noqa: E731
    return nn.Sequential(
        Clamp(), conv(LATENT_CHANNELS, 96), nn.ReLU(),
        Block(96, 96), Block(96, 96), Block(96, 96), up(), conv(96, 96, bias=False),
        Block(96, 96), Block(96, 96), Block(96, 96), up(), conv(96, 96, bias=False),
        Block(96, 64), Block(64, 64), Block(64, 64), up(), conv(64, 64, bias=False),
        Block(64, 64), Block(64, 64), up(), conv(64, 64, bias=False),
        Block(64, 64), conv(64, 3),
    )


class MemBlock(nn.Module):
    """A residual block that also sees the previous latent frame's input (zeros for the first frame)."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.conv = nn.Sequential(conv(n_in * 2, n_out), nn.ReLU(), conv(n_out, n_out), nn.ReLU(), conv(n_out, n_out))
        self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
        self.act = nn.ReLU()

    def forward(self, x, past):
        return self.act(self.conv(torch.cat([x, past], 1)) + self.skip(x))


class TGrow(nn.Module):
    """Time upscale: one frame becomes `stride` frames."""

    def __init__(self, n_f, stride):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(n_f, n_f * stride, 1, bias=False)

    def forward(self, x):
        _nt, c, h, w = x.shape
        return self.conv(x).reshape(-1, c, h, w)


def video_decoder() -> nn.Sequential:
    """madebyollin's TAEHV decoder for H3: time upscale (1, 2, 2), space 2x three times, then a 2x2 pixel shuffle."""
    n_f = (256, 128, 64, 64)
    return nn.Sequential(
        Clamp(), conv(LATENT_CHANNELS, n_f[0]), nn.ReLU(),
        MemBlock(n_f[0], n_f[0]), MemBlock(n_f[0], n_f[0]), MemBlock(n_f[0], n_f[0]),
        nn.Upsample(scale_factor=2), TGrow(n_f[0], 1), conv(n_f[0], n_f[1], bias=False),
        MemBlock(n_f[1], n_f[1]), MemBlock(n_f[1], n_f[1]), MemBlock(n_f[1], n_f[1]),
        nn.Upsample(scale_factor=2), TGrow(n_f[1], 2), conv(n_f[1], n_f[2], bias=False),
        MemBlock(n_f[2], n_f[2]), MemBlock(n_f[2], n_f[2]), MemBlock(n_f[2], n_f[2]),
        nn.Upsample(scale_factor=2), TGrow(n_f[2], 2), conv(n_f[2], n_f[3], bias=False),
        nn.ReLU(), conv(n_f[3], 3 * PATCH_SIZE ** 2),
    )


def time_upscale(model: nn.Sequential) -> int:
    return 2 ** sum(b.stride == 2 for b in model if isinstance(b, TGrow))


def apply_parallel(model: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """NTCHW in, NTCHW out: every block over all frames at once; a MemBlock's memory is the previous frame."""
    n = x.shape[0]
    x = x.reshape(-1, *x.shape[2:])
    for block in model:
        if isinstance(block, MemBlock):
            frames = x.reshape(n, -1, *x.shape[1:])
            past = F.pad(frames, (0, 0, 0, 0, 0, 0, 1, 0))[:, :frames.shape[1]].reshape(x.shape)
            x = block(x, past)
        else:
            x = block(x)
    return x.view(n, -1, *x.shape[1:])


def decode_video(model: nn.Sequential, latent: torch.Tensor) -> torch.Tensor:
    """H3 video latent [N, 24, T, h, w] -> frames [N, T', 3, 16h, 16w] in [0, 1] (taehv.py _decode_h3_video)."""
    x = apply_parallel(model, latent.movedim(2, 1))
    up = time_upscale(model)
    chunk_frames = CHUNK_TOKENS * up
    x = F.pad(x, (0, 0, 0, 0, 0, 0, 0, -x.shape[1] % chunk_frames))
    x = x.unflatten(1, (-1, chunk_frames))[:, :, up - 1:].flatten(1, 2)
    x = x[:, :-DROPPED_TOKENS * up]
    return F.pixel_shuffle(x, PATCH_SIZE).clamp(0, 1)


def decode_middle(model: nn.Sequential, latent: torch.Tensor) -> torch.Tensor:
    """The middle frame [N, 3, 16h, 16w] of an H3 video latent, the same as decode_video gives, decoding only the
    five-token chunk that holds it and the chunks before it that reach its MemBlocks' memory: a constant cost
    whatever the clip length."""
    if latent.shape[2] == 1:
        # a single-frame still: one token repeated into a whole chunk, as the full VAE decodes it
        latent = latent.repeat(1, 1, CHUNK_TOKENS, 1, 1)
    up = time_upscale(model)
    per_chunk = CHUNK_TOKENS * up - (up - 1)  # 17 frames per chunk, H3's grid
    chunks = -(-latent.shape[2] // CHUNK_TOKENS)
    middle = (chunks * per_chunk - DROPPED_TOKENS * up) // 2
    chunk = middle // per_chunk
    start = max(chunk - WARMUP_CHUNKS, 0) * CHUNK_TOKENS
    x = apply_parallel(model, latent[:, :, start:(chunk + 1) * CHUNK_TOKENS].movedim(2, 1))
    x = F.pad(x, (0, 0, 0, 0, 0, 0, 0, -x.shape[1] % (CHUNK_TOKENS * up)))
    frames = x.unflatten(1, (-1, CHUNK_TOKENS * up))[:, -1, up - 1:]
    return F.pixel_shuffle(frames[:, middle - chunk * per_chunk], PATCH_SIZE).clamp(0, 1)


def parse_preview_grid(value: str | None) -> tuple[int, int]:
    """Parse a live preview layout label or shorthand into (rows, cols)."""
    if not value:
        return (1, 1)
    normalized = str(value).strip().lower()
    if normalized.startswith("2x2"):
        return (2, 2)
    if normalized.startswith("2x3"):
        return (2, 3)
    return (1, 1)


def storyboard_frame_indices(total_frames: int, count: int) -> list[int]:
    """Pick `count` evenly spaced frame indices across `[0, total_frames - 1]`."""
    if count <= 1:
        return [max(0, total_frames) // 2]
    if total_frames <= 1:
        return [0] * count
    return [round(i * (total_frames - 1) / (count - 1)) for i in range(count)]


def _storyboard_tile_size(
    frame_h: int,
    frame_w: int,
    rows: int,
    cols: int,
    *,
    max_edge: int = MAX_STORYBOARD_EDGE,
    gap: int = STORYBOARD_GAP,
) -> tuple[int, int]:
    """Compute even tile dimensions keeping the full grid within `max_edge` without upscaling."""
    if rows * frame_h + (rows - 1) * gap <= max_edge and cols * frame_w + (cols - 1) * gap <= max_edge:
        return (frame_h, frame_w)
    avail_h = max(2 * rows, max_edge - (rows - 1) * gap)
    avail_w = max(2 * cols, max_edge - (cols - 1) * gap)
    scale = min(avail_h / (rows * frame_h), avail_w / (cols * frame_w), 1.0)
    tile_h = max(2, int(round(frame_h * scale / 2)) * 2)
    tile_w = max(2, int(round(frame_w * scale / 2)) * 2)
    while tile_h > 2 and rows * tile_h + (rows - 1) * gap > max_edge:
        tile_h -= 2
    while tile_w > 2 and cols * tile_w + (cols - 1) * gap > max_edge:
        tile_w -= 2
    return (tile_h, tile_w)


def _resize_tile(frame: torch.Tensor, tile_h: int, tile_w: int) -> torch.Tensor:
    if frame.shape[-2:] == (tile_h, tile_w):
        return frame
    # Cast to float32 so area interpolation works reliably on CPU float16/bfloat16 tensors.
    return F.interpolate(frame.float(), size=(tile_h, tile_w), mode="area").clamp(0, 1).to(frame.dtype)


def _alloc_storyboard_canvas(
    ref: torch.Tensor,
    rows: int,
    cols: int,
    *,
    max_edge: int = MAX_STORYBOARD_EDGE,
    gap: int = STORYBOARD_GAP,
) -> tuple[torch.Tensor, int, int]:
    tile_h, tile_w = _storyboard_tile_size(ref.shape[2], ref.shape[3], rows, cols, max_edge=max_edge, gap=gap)
    canvas_h = rows * tile_h + (rows - 1) * gap
    canvas_w = cols * tile_w + (cols - 1) * gap
    canvas = torch.full((ref.shape[0], 3, canvas_h, canvas_w), STORYBOARD_BG, device=ref.device, dtype=ref.dtype)
    return canvas, tile_h, tile_w


def _place_tile(
    canvas: torch.Tensor,
    frame: torch.Tensor,
    cell_idx: int,
    cols: int,
    tile_h: int,
    tile_w: int,
    gap: int,
) -> None:
    row, col = divmod(cell_idx, cols)
    y0 = row * (tile_h + gap)
    x0 = col * (tile_w + gap)
    canvas[:, :, y0:y0 + tile_h, x0:x0 + tile_w] = _resize_tile(frame, tile_h, tile_w)


def tile_storyboard(
    frames: list[torch.Tensor],
    rows: int,
    cols: int,
    *,
    max_edge: int = MAX_STORYBOARD_EDGE,
    gap: int = STORYBOARD_GAP,
) -> torch.Tensor:
    """Assemble `rows * cols` `[N, 3, H, W]` frames into a capped-edge contact sheet."""
    if len(frames) != rows * cols:
        raise ValueError(f"Expected {rows * cols} frames for {rows}x{cols} storyboard, got {len(frames)}")
    canvas, tile_h, tile_w = _alloc_storyboard_canvas(frames[0], rows, cols, max_edge=max_edge, gap=gap)
    for cell_idx, frame in enumerate(frames):
        _place_tile(canvas, frame, cell_idx, cols, tile_h, tile_w, gap)
    return canvas


def decode_storyboard(
    model: nn.Sequential,
    latent: torch.Tensor,
    rows: int,
    cols: int,
    *,
    max_edge: int = MAX_STORYBOARD_EDGE,
    gap: int = STORYBOARD_GAP,
) -> torch.Tensor:
    """Decode `rows * cols` evenly spaced frames into a contact sheet using constant chunk-level memory."""
    if latent.shape[2] <= 1 or rows * cols <= 1:
        return decode_middle(model, latent)
    up = time_upscale(model)
    per_chunk = CHUNK_TOKENS * up - (up - 1)  # 17 frames per chunk, H3's grid
    chunks = -(-latent.shape[2] // CHUNK_TOKENS)
    total_frames = max(1, chunks * per_chunk - DROPPED_TOKENS * up)
    if total_frames <= 1:
        return decode_middle(model, latent)

    targets = storyboard_frame_indices(total_frames, rows * cols)
    by_chunk: dict[int, list[tuple[int, int]]] = {}
    for cell_idx, frame_idx in enumerate(targets):
        chunk, offset = divmod(frame_idx, per_chunk)
        by_chunk.setdefault(chunk, []).append((cell_idx, offset))

    canvas = None
    tile_h = tile_w = 0
    for chunk in sorted(by_chunk):
        start = max(chunk - WARMUP_CHUNKS, 0) * CHUNK_TOKENS
        x = apply_parallel(model, latent[:, :, start:(chunk + 1) * CHUNK_TOKENS].movedim(2, 1))
        x = F.pad(x, (0, 0, 0, 0, 0, 0, 0, -x.shape[1] % (CHUNK_TOKENS * up)))
        chunk_frames = x.unflatten(1, (-1, CHUNK_TOKENS * up))[:, -1, up - 1:]
        for cell_idx, offset in by_chunk[chunk]:
            frame = F.pixel_shuffle(chunk_frames[:, offset], PATCH_SIZE).clamp(0, 1)
            if canvas is None:
                canvas, tile_h, tile_w = _alloc_storyboard_canvas(frame, rows, cols, max_edge=max_edge, gap=gap)
            _place_tile(canvas, frame, cell_idx, cols, tile_h, tile_w, gap)
        del x, chunk_frames
    return canvas


class PreviewDecoder(nn.Module):
    """Packed H3 latent [1, 1, 1, N] -> middle frame or storyboard grid [1, 3, H, W] in [0, 1]."""

    def __init__(self, shapes_of, temporal=True, grid_of=None):
        super().__init__()
        self.temporal = temporal
        self.decoder = video_decoder() if temporal else decoder()
        self.shapes_of = shapes_of  # () -> the current generation's StreamShapes, or None
        self.grid_of = grid_of  # optional () -> live preview layout setting string; None keeps single middle frame

    @torch.inference_mode()
    def forward(self, sample):
        from .streams import preview_frame
        weight = self.decoder[1].weight
        shapes = self.shapes_of()
        rows, cols = parse_preview_grid(self.grid_of()) if self.grid_of is not None else (1, 1)
        if not self.temporal:
            if (
                rows * cols > 1
                and shapes is not None
                and sample.shape[-1] == shapes.video_size + int(torch.tensor(shapes.audio[1:]).prod())
            ):
                video, _ = shapes.unpack(sample[:1])
                if video.shape[2] > 1:
                    canvas = None
                    tile_h = tile_w = 0
                    for cell_idx, idx in enumerate(storyboard_frame_indices(video.shape[2], rows * cols)):
                        frame = self.decoder(video[:, :, idx].to(weight.device, weight.dtype)).clamp(0, 1)
                        if canvas is None:
                            canvas, tile_h, tile_w = _alloc_storyboard_canvas(frame, rows, cols)
                        _place_tile(canvas, frame, cell_idx, cols, tile_h, tile_w, STORYBOARD_GAP)
                    return canvas
            frame = preview_frame(sample, shapes)
            return self.decoder(frame.to(weight.device, weight.dtype)).clamp(0, 1)
        if shapes is None or sample.shape[-1] != shapes.video_size + int(torch.tensor(shapes.audio[1:]).prod()):
            raise ValueError("[MiniMax H3] the preview latent does not belong to the current H3 generation")
        video, _ = shapes.unpack(sample[:1])
        if rows * cols > 1 and video.shape[2] > 1:
            return decode_storyboard(self.decoder, video.to(weight.device, weight.dtype), rows, cols)
        return decode_middle(self.decoder, video.to(weight.device, weight.dtype))


def load(path: str, shapes_of, device=None, grid_of=None) -> PreviewDecoder:
    from safetensors.torch import load_file
    state = load_file(path)
    temporal = "decoder.1.weight" in state
    model = PreviewDecoder(shapes_of, temporal=temporal, grid_of=grid_of)
    if temporal:
        state = {k.removeprefix("decoder."): v for k, v in state.items() if k.startswith("decoder.")}
    model.decoder.load_state_dict(state)
    return model.eval().requires_grad_(False).to(device or "cpu")


def path_in(folder: str) -> str:
    return os.path.join(folder, FILE_NAME)
