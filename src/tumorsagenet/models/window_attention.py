"""Window (W-MSA) and shifted-window (SW-MSA) multi-head self-attention.

Paper p12-13: the merged 8x8 map is partitioned into non-overlapping 4x4
windows (W-MSA); the following block cyclically shifts the map and attends in
shifted windows (SW-MSA). Following Swin Transformer (Liu et al., ICCV 2021),
the shifted block uses a region mask so tokens that become neighbours only
because of the cyclic roll (wrap-around) cannot attend to each other. The
residual/LayerNorm/MLP structure and the relative position bias are
reproduction assumptions; the paper does not describe the block internals.
"""

from __future__ import annotations

import torch
from torch import nn

MASK_VALUE = -100.0  # finite so fp16 autocast stays safe; exp(-100) ~ 0


def window_partition(x: torch.Tensor, ws: int) -> torch.Tensor:
    """[B, H, W, C] -> [B * nW, ws*ws, C] (row-major windows, row-major tokens)."""
    b, h, w, c = x.shape
    if h % ws or w % ws:
        raise ValueError(f"grid {h}x{w} not divisible by window {ws}")
    x = x.view(b, h // ws, ws, w // ws, ws, c).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(-1, ws * ws, c)


def window_reverse(windows: torch.Tensor, ws: int, h: int, w: int) -> torch.Tensor:
    """Inverse of :func:`window_partition`."""
    n_windows = (h // ws) * (w // ws)
    b = windows.shape[0] // n_windows
    x = windows.view(b, h // ws, w // ws, ws, ws, -1).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(b, h, w, -1)


def shifted_window_mask(h: int, w: int, ws: int, shift: int, device=None) -> torch.Tensor:
    """Additive mask [nW, N, N]: 0 within a region, MASK_VALUE across regions."""
    img = torch.zeros(1, h, w, 1, device=device)
    region = 0
    for hs in (slice(0, -ws), slice(-ws, -shift), slice(-shift, None)):
        for wsl in (slice(0, -ws), slice(-ws, -shift), slice(-shift, None)):
            img[:, hs, wsl, :] = region
            region += 1
    ids = window_partition(img, ws).squeeze(-1)  # nW, N
    diff = ids.unsqueeze(1) - ids.unsqueeze(2)
    return diff.ne(0).float() * MASK_VALUE


class WindowAttention(nn.Module):
    def __init__(
        self, dim: int, window: int, heads: int, attn_drop: float = 0.0, proj_drop: float = 0.0
    ) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim {dim} must be divisible by heads {heads}")
        self.dim, self.window, self.heads = dim, window, heads
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)
        self.rel_bias = nn.Parameter(torch.zeros((2 * window - 1) ** 2, heads))
        nn.init.trunc_normal_(self.rel_bias, std=0.02)
        coords = torch.stack(torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij"))
        flat = coords.flatten(1)
        rel = (flat[:, :, None] - flat[:, None, :]).permute(1, 2, 0) + (window - 1)
        self.register_buffer("rel_index", rel[..., 0] * (2 * window - 1) + rel[..., 1], persistent=False)
        self.last_attention: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        bn, n, c = x.shape
        qkv = self.qkv(x).reshape(bn, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.rel_bias[self.rel_index.view(-1)].view(n, n, -1).permute(2, 0, 1)
        attn = attn + bias.unsqueeze(0)
        if mask is not None:
            n_w = mask.shape[0]
            attn = attn.view(bn // n_w, n_w, self.heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(bn, self.heads, n, n)
        attn = attn.softmax(dim=-1)
        self.last_attention = attn.detach()
        out = (self.attn_drop(attn) @ v).transpose(1, 2).reshape(bn, n, c)
        return self.proj_drop(self.proj(out))


class SwinBlock(nn.Module):
    """LayerNorm -> (S)W-MSA -> residual -> LayerNorm -> MLP -> residual on [B, H, W, C]."""

    def __init__(
        self, dim: int, heads: int, window: int, shift: int = 0, mlp_ratio: float = 4.0,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        if shift < 0 or shift >= window:
            raise ValueError("shift must satisfy 0 <= shift < window")
        self.window, self.shift = window, shift
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window, heads, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(hidden, dim), nn.Dropout(drop))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h, w, c = x.shape
        shortcut = x
        x = self.norm1(x)
        shift = self.shift if min(h, w) > self.window else 0
        mask = None
        if shift:
            x = torch.roll(x, shifts=(-shift, -shift), dims=(1, 2))
            mask = shifted_window_mask(h, w, self.window, shift, device=x.device).to(x.dtype)
        win = self.attn(window_partition(x, self.window), mask)
        x = window_reverse(win, self.window, h, w)
        if shift:
            x = torch.roll(x, shifts=(shift, shift), dims=(1, 2))
        x = shortcut + x
        return x + self.mlp(self.norm2(x))
