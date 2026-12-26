"""Two bake-off architectures behind one generator interface.

Track A: state-sequence rectified flow matching. A dilated residual
1D convolution stack over the 60 one-second steps learns the velocity
field from noise to a real window, conditioned on symbol and regime.
Track B: event-token style causal transformer. Each second is one
token carrying the 12 book/flow features; the decoder predicts the
next second as a diagonal Gaussian, conditioned on symbol and regime.

Both generate standardized (n, 60, 12) windows. Sizes target an
8GB RTX 3070 with mixed precision at batch 64: flow about 3.7M
parameters, transformer about 4.8M. Identical splits, conditioning,
and step budget keep the race honest.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from ..bench import campaign as campaign_mod
from ..bench import data as bench_data_mod


def _time_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device) / half)
    args = t[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class _FiLMBlock(nn.Module):
    def __init__(self, channels, cond_dim, dilation):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=dilation,
                               dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=dilation,
                               dilation=dilation)
        self.norm1 = nn.GroupNorm(8, channels)
        self.norm2 = nn.GroupNorm(8, channels)
        self.film = nn.Linear(cond_dim, channels * 2)

    def forward(self, x, cond):
        scale, shift = self.film(cond).chunk(2, dim=1)
        h = self.norm1(x) * (1 + scale[:, :, None]) + shift[:, :, None]
        h = F.silu(self.conv1(h))
        h = self.conv2(self.norm2(h))
        return x + h


class FlowMatchingGenerator(nn.Module):
    """Rectified flow over whole state-sequence windows."""

    arch = "flow"

    def __init__(self, channels=None, blocks=None, cond_dim=None,
                 grad_checkpointing=False):
        super().__init__()
        defaults = campaign_mod.DEFAULT_MODEL_CONFIGS[self.arch]
        channels = defaults["channels"] if channels is None else channels
        blocks = defaults["blocks"] if blocks is None else blocks
        cond_dim = defaults["cond_dim"] if cond_dim is None else cond_dim
        self.channels = channels
        self.blocks_n = blocks
        self.cond_dim = cond_dim
        self.grad_checkpointing = grad_checkpointing
        self.in_proj = nn.Conv1d(bench_data_mod.N_FEATURES, channels, 1)
        self.symbol_emb = nn.Embedding(len(campaign_mod.REQUIRED_SYMBOLS), cond_dim)
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim + len(bench_data_mod.REGIME_NAMES) + cond_dim, cond_dim),
            nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        self.blocks = nn.ModuleList(
            _FiLMBlock(channels, cond_dim, dilation=2 ** (i % 4))
            for i in range(blocks))
        self.out_norm = nn.GroupNorm(8, channels)
        self.out_proj = nn.Conv1d(channels, bench_data_mod.N_FEATURES, 1)

    def config(self):
        return {"arch": self.arch, "channels": self.channels,
                "blocks": self.blocks_n, "cond_dim": self.cond_dim}

    def velocity(self, x, t, symbol_id, regime):
        cond = self.cond_mlp(torch.cat(
            [_time_embedding(t, self.cond_dim),
             self.symbol_emb(symbol_id), regime], dim=1))
        h = self.in_proj(x.transpose(1, 2))
        for block in self.blocks:
            if self.grad_checkpointing and self.training:
                h = grad_checkpoint(block, h, cond, use_reentrant=False)
            else:
                h = block(h, cond)
        return self.out_proj(F.silu(self.out_norm(h))).transpose(1, 2)

    def loss(self, x, symbol_id, regime, generator=None):
        noise = torch.randn(x.shape, device=x.device, dtype=x.dtype,
                            generator=generator)
        t = torch.rand(x.shape[0], device=x.device, generator=generator)
        xt = (1 - t[:, None, None]) * noise + t[:, None, None] * x
        pred = self.velocity(xt, t, symbol_id, regime)
        return F.mse_loss(pred, x - noise)

    @torch.no_grad()
    def generate(self, symbol_id, regime, steps=20, generator=None):
        n = regime.shape[0]
        x = torch.randn(n, bench_data_mod.WINDOW, bench_data_mod.N_FEATURES, device=regime.device,
                        generator=generator)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((n,), i * dt, device=regime.device)
            x = x + dt * self.velocity(x, t, symbol_id, regime)
        return x


class TransformerGenerator(nn.Module):
    """Causal transformer over per-second book/flow tokens."""

    arch = "transformer"

    def __init__(self, d_model=None, layers=None, heads=None,
                 cond_dim=None, grad_checkpointing=False):
        super().__init__()
        defaults = campaign_mod.DEFAULT_MODEL_CONFIGS[self.arch]
        d_model = defaults["d_model"] if d_model is None else d_model
        layers = defaults["layers"] if layers is None else layers
        heads = defaults["heads"] if heads is None else heads
        cond_dim = defaults["cond_dim"] if cond_dim is None else cond_dim
        self.d_model = d_model
        self.layers_n = layers
        self.heads = heads
        self.cond_dim = cond_dim
        self.grad_checkpointing = grad_checkpointing
        self.in_proj = nn.Linear(bench_data_mod.N_FEATURES, d_model)
        self.pos_emb = nn.Embedding(bench_data_mod.WINDOW + 1, d_model)
        self.symbol_emb = nn.Embedding(len(campaign_mod.REQUIRED_SYMBOLS), d_model)
        self.regime_proj = nn.Linear(len(bench_data_mod.REGIME_NAMES), d_model)
        self.start = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=d_model * 4,
            dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.mean_head = nn.Linear(d_model, bench_data_mod.N_FEATURES)
        self.logscale_head = nn.Linear(d_model, bench_data_mod.N_FEATURES)

    def config(self):
        return {"arch": self.arch, "d_model": self.d_model,
                "layers": self.layers_n, "heads": self.heads,
                "cond_dim": self.cond_dim}

    def _encode(self, tokens, symbol_id, regime):
        n, steps, _ = tokens.shape
        pos = self.pos_emb(torch.arange(steps, device=tokens.device))
        cond = (self.symbol_emb(symbol_id) + self.regime_proj(regime))
        h = tokens + pos[None] + cond[:, None]
        mask = nn.Transformer.generate_square_subsequent_mask(
            steps, device=tokens.device)
        if self.grad_checkpointing and self.training:
            for layer in self.encoder.layers:
                h = grad_checkpoint(
                    lambda z, layer=layer: layer(z, src_mask=mask),
                    h, use_reentrant=False)
        else:
            h = self.encoder(h, mask=mask)
        h = self.out_norm(h)
        logscale = self.logscale_head(h).clamp(-6.0, 2.0)
        return self.mean_head(h), logscale

    def loss(self, x, symbol_id, regime, generator=None):
        start = self.start.expand(x.shape[0], 1, self.d_model)
        tokens = torch.cat([start, self.in_proj(x[:, :-1])], dim=1)
        mean, logscale = self._encode(tokens, symbol_id, regime)
        z = (x - mean) / torch.exp(logscale)
        nll = 0.5 * z ** 2 + logscale + 0.5 * math.log(2 * math.pi)
        return nll.sum(-1).mean()

    @torch.no_grad()
    def generate(self, symbol_id, regime, steps=None, generator=None,
                 temperature=1.0):
        n = regime.shape[0]
        device = regime.device
        tokens = self.start.expand(n, 1, self.d_model).clone()
        out = []
        for _ in range(bench_data_mod.WINDOW):
            mean, logscale = self._encode(tokens, symbol_id, regime)
            noise = torch.randn(n, bench_data_mod.N_FEATURES, device=device,
                                generator=generator)
            step = mean[:, -1] + temperature * torch.exp(
                logscale[:, -1]) * noise
            out.append(step)
            tokens = torch.cat([tokens, self.in_proj(step)[:, None]], dim=1)
        return torch.stack(out, dim=1)


def build_model(arch, grad_checkpointing=False, **overrides):
    if arch not in campaign_mod.CANDIDATE_ARCHS:
        raise ValueError(
            f"unknown arch {arch!r}; use "
            f"{' or '.join(campaign_mod.CANDIDATE_ARCHS)}")
    cfg = {k: v for k, v in
           campaign_mod.DEFAULT_MODEL_CONFIGS[arch].items()
           if k != "arch"}
    unknown = sorted(set(overrides) - set(cfg))
    if unknown:
        raise ValueError(f"unknown {arch} model overrides {unknown}")
    cfg.update(overrides)
    cls = (FlowMatchingGenerator if arch == FlowMatchingGenerator.arch
           else TransformerGenerator)
    return cls(grad_checkpointing=grad_checkpointing, **cfg)
