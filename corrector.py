"""The H3 unified corrector network, inference only.

A 55-block space-time transformer over 2x2 video-latent patches. Each block runs joint self-attention over all video
tokens (with T/Y/X rotary positions), cross-attention to the caption states, and an MLP, modulated by an embedding of
the step's sigma interval. It reads the noisy latent and H3's velocity and predicts a velocity residual.
"""
from __future__ import annotations

import dataclasses
import json
import math

import torch
import torch.nn.functional as F
from torch import nn

METADATA_KEY = "h3_corrector"


@dataclasses.dataclass(frozen=True)
class CorrectorConfig:
    video_channels: int = 24
    text_dim: int = 5120
    width: int = 1280
    depth: int = 55
    heads: int = 20
    head_dim: int = 64
    mlp_ratio: int = 4
    time_embed_dim: int = 256
    patch: tuple[int, int, int] = (1, 2, 2)
    norm_eps: float = 1e-5

    def __post_init__(self):
        if self.width != self.heads * self.head_dim:
            raise ValueError("width must equal heads * head_dim")

    @classmethod
    def from_metadata(cls, metadata):
        if not metadata or METADATA_KEY not in metadata:
            raise ValueError(f"not an H3 corrector: no {METADATA_KEY!r} entry in the safetensors metadata")
        raw = json.loads(metadata[METADATA_KEY])
        return cls(**{**raw, "patch": tuple(raw["patch"])})

    def to_metadata(self):
        return {METADATA_KEY: json.dumps(dataclasses.asdict(self), separators=(",", ":"))}


def _time_embedding(sigma, width, max_period=10_000.0):
    half = width // 2
    frequencies = torch.exp(-math.log(max_period) * torch.arange(half, device=sigma.device, dtype=torch.float32) / half)
    angles = sigma.float()[:, None] * frequencies[None] * 1000.0
    embedding = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)
    return F.pad(embedding, (0, width - embedding.shape[-1]))


def _apply_rope_segment(x, positions, start, width):
    """Rotate channels start..start+width of x [B,H,L,D] by positions [L]; consecutive pairs are complex coordinates."""
    if width == 0:
        return x
    segment = x[..., start:start + width]
    pairs = segment.reshape(*segment.shape[:-1], width // 2, 2)
    inv = torch.exp(-math.log(10_000.0) * torch.arange(width // 2, device=x.device, dtype=torch.float32) / max(1, width // 2))
    angle = positions.to(device=x.device, dtype=torch.float32)[:, None] * inv[None]
    cos = angle.cos().to(dtype=x.dtype)[None, None]
    sin = angle.sin().to(dtype=x.dtype)[None, None]
    first, second = pairs[..., 0], pairs[..., 1]
    rotated = torch.stack((first * cos - second * sin, first * sin + second * cos), dim=-1).flatten(-2)
    return torch.cat((x[..., :start], rotated, x[..., start + width:]), dim=-1)


class JointSelfAttention(nn.Module):
    """Attention over every video token, with independent T/Y/X rotary positions."""

    def __init__(self, config):
        super().__init__()
        self.heads, self.head_dim = config.heads, config.head_dim
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.out = nn.Linear(config.width, config.width)

    def forward(self, hidden):
        batch, frames, height, width, dim = hidden.shape
        rows = hidden.reshape(batch, frames * height * width, dim)
        qkv = self.qkv(rows).reshape(batch, rows.shape[1], 3, self.heads, self.head_dim)
        q, k, v = [part.transpose(1, 2) for part in qkv.unbind(2)]
        t = torch.arange(frames, device=hidden.device).repeat_interleave(height * width)
        y = torch.arange(height, device=hidden.device).repeat_interleave(width).repeat(frames)
        x = torch.arange(width, device=hidden.device).repeat(frames * height)
        temporal_width = 2 * (self.head_dim // 8)
        height_width = 2 * ((self.head_dim - temporal_width) // 4)
        widths = (temporal_width, height_width, self.head_dim - temporal_width - height_width)
        offset = 0
        for positions, segment_width in zip((t, y, x), widths):
            q = _apply_rope_segment(q, positions, offset, segment_width)
            k = _apply_rope_segment(k, positions, offset, segment_width)
            offset += segment_width
        values = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        return self.out(values.transpose(1, 2).reshape(batch, frames, height, width, dim))


class CrossAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads, self.head_dim = config.heads, config.head_dim
        self.q = nn.Linear(config.width, config.width)
        self.k = nn.Linear(config.width, config.width)
        self.v = nn.Linear(config.width, config.width)
        self.out = nn.Linear(config.width, config.width)

    def forward(self, hidden, text):
        batch, frames, height, width, dim = hidden.shape
        rows = hidden.reshape(batch, frames * height * width, dim)
        q = self.q(rows).reshape(batch, rows.shape[1], self.heads, self.head_dim).transpose(1, 2)
        k = self.k(text).reshape(batch, text.shape[1], self.heads, self.head_dim).transpose(1, 2)
        v = self.v(text).reshape(batch, text.shape[1], self.heads, self.head_dim).transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        return self.out(attended.transpose(1, 2).reshape(batch, rows.shape[1], dim)).reshape(batch, frames, height, width, dim)


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.width, config.width * config.mlp_ratio)
        self.fc2 = nn.Linear(config.width * config.mlp_ratio, config.width)

    def forward(self, hidden):
        return self.fc2(F.gelu(self.fc1(hidden), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm_self = nn.LayerNorm(config.width, eps=config.norm_eps)
        self.norm_cross = nn.LayerNorm(config.width, eps=config.norm_eps)
        self.norm_mlp = nn.LayerNorm(config.width, eps=config.norm_eps)
        self.self_attention = JointSelfAttention(config)
        self.cross_attention = CrossAttention(config)
        self.mlp = FeedForward(config)
        self.modulation = nn.Linear(config.width, 6 * config.width)

    def forward(self, hidden, time, text):
        shift_sa, scale_sa, gate_sa, shift_ff, scale_ff, gate_ff = self.modulation(time).chunk(6, dim=-1)
        broadcast = (slice(None), None, None, None, slice(None))
        self_input = self.norm_self(hidden) * (1.0 + scale_sa[broadcast]) + shift_sa[broadcast]
        hidden = hidden + (1.0 + gate_sa[broadcast]) * self.self_attention(self_input)
        hidden = hidden + self.cross_attention(self.norm_cross(hidden), text)
        mlp_input = self.norm_mlp(hidden) * (1.0 + scale_ff[broadcast]) + shift_ff[broadcast]
        return hidden + (1.0 + gate_ff[broadcast]) * self.mlp(mlp_input)


class H3Corrector(nn.Module):
    def __init__(self, config: CorrectorConfig):
        super().__init__()
        self.config = config
        self.patch_in = nn.Conv3d(2 * config.video_channels, config.width, kernel_size=config.patch, stride=config.patch)
        self.text_norm = nn.LayerNorm(config.text_dim, eps=config.norm_eps)
        self.text_projection = nn.Linear(config.text_dim, config.width)
        self.time_mlp = nn.Sequential(nn.Linear(3 * config.time_embed_dim, config.width), nn.SiLU(), nn.Linear(config.width, config.width))
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.depth))
        self.final_norm = nn.LayerNorm(config.width, eps=config.norm_eps)
        self.final_modulation = nn.Linear(config.width, 2 * config.width)
        self.patch_out = nn.Linear(config.width, config.video_channels * math.prod(config.patch))

    def forward(self, video_latents, velocity, sigma, sigma_next, text):
        """Velocity residual for the step sigma -> sigma_next. video_latents/velocity: [B,C,T,H,W]; text: [B,L,text_dim]."""
        batch, channels, frames, height, width = video_latents.shape
        pt, ph, pw = self.config.patch
        if velocity.shape != video_latents.shape or channels != self.config.video_channels or frames % pt or height % ph or width % pw:
            raise ValueError(f"latent {tuple(video_latents.shape)} does not fit the corrector")
        before = torch.as_tensor(sigma, device=video_latents.device, dtype=torch.float32).reshape(-1).expand(batch)
        after = torch.as_tensor(sigma_next, device=video_latents.device, dtype=torch.float32).reshape(-1).expand(batch)
        delta = before - after
        hidden = self.patch_in(torch.cat((video_latents, velocity), dim=1)).permute(0, 2, 3, 4, 1)
        text = self.text_projection(self.text_norm(text))
        time = self.time_mlp(torch.cat([_time_embedding(s, self.config.time_embed_dim) for s in (before, after, delta)],
                                       dim=-1).to(hidden.dtype))
        for block in self.blocks:
            hidden = block(hidden, time, text)
        shift, scale = self.final_modulation(time).chunk(2, dim=-1)
        hidden = self.final_norm(hidden) * (1 + scale[:, None, None, None]) + shift[:, None, None, None]
        patches = self.patch_out(hidden).reshape(batch, frames // pt, height // ph, width // pw, channels, pt, ph, pw)
        return patches.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(batch, channels, frames, height, width)


def bound_residual(raw, velocity, budget_fraction, velocity_floor, eps=1e-12):
    """Soft-cap the residual's RMS at budget_fraction * max(RMS(velocity), velocity_floor), per video.

    Returns (applied residual, applied RMS / velocity RMS).
    """
    raw, velocity = raw.float(), velocity.float()
    dims = tuple(range(1, raw.ndim))
    base_rms = velocity.square().mean(dim=dims).sqrt()
    budget = budget_fraction * torch.clamp_min(base_rms, velocity_floor)
    scale = torch.rsqrt(1.0 + raw.square().mean(dim=dims) / budget.square().clamp_min(eps))
    applied = raw * scale.reshape(-1, *([1] * (raw.ndim - 1)))
    ratio = applied.square().mean(dim=dims).sqrt() / base_rms.clamp_min(eps)
    return applied, ratio
