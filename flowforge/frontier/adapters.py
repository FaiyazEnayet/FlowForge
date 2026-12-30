# SPDX-License-Identifier: Apache-2.0
"""Unified adapters for FlowForge's live sequence architectures.

Every adapter operates on the depth-metrics-v3 contract:
- Standardized windows of shape (n, 60, 12)
- Regime vectors of shape (n, 4)
- Deterministic seeded generation returning finite float64 arrays
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch

from ..autoregressive import CausalGRUMixture
from ..bench import data as bench_data_mod
from ..depth_models.data import physical_projection
from ..depth_models.models import FlowMatchingGenerator, TransformerGenerator

ARCHITECTURES = (
    "flow_matching",
    "factorized_flow",
    "autoregressive_transformer",
    "autoregressive_gru",
)


def list_architectures() -> tuple[str, ...]:
    """Return supported architecture identifiers in canonical order."""
    return ARCHITECTURES


def encode_factorized_depth(windows: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Re-express depth pairs as total depth and imbalance on (n, L, 12).

    Maps (log_bid_depth5, log_ask_depth5) -> (log_total_depth5, imbalance5)
    and identically for level 20, keeping all other channels unchanged.
    """
    arr = np.asarray(windows, dtype=np.float64).copy()
    if arr.ndim != 3 or arr.shape[-1] != bench_data_mod.N_FEATURES:
        raise ValueError(
            f"expected shape (n, L, {bench_data_mod.N_FEATURES}), got {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError("encode_factorized_depth received non-finite values")
    for bid_idx, ask_idx, imb_idx in ((2, 3, 4), (5, 6, 7)):
        bid = np.exp(np.clip(arr[:, :, bid_idx], -20.0, 20.0))
        ask = np.exp(np.clip(arr[:, :, ask_idx], -20.0, 20.0))
        total = np.maximum(bid + ask, eps)
        imb = np.clip((bid - ask) / total, -1.0, 1.0)
        arr[:, :, bid_idx] = np.log(total)
        arr[:, :, ask_idx] = imb
        arr[:, :, imb_idx] = imb
    return arr


def decode_factorized_depth(windows: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Invert factorized depth representation back to feasible (n, L, 12).

    Guarantees positive spreads, imbalance in [-1, 1], and exact algebraic
    consistency: (bid - ask) / (bid + ask) == imbalance at levels 5 and 20.
    """
    arr = np.asarray(windows, dtype=np.float64).copy()
    if arr.ndim != 3 or arr.shape[-1] != bench_data_mod.N_FEATURES:
        raise ValueError(
            f"expected shape (n, L, {bench_data_mod.N_FEATURES}), got {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError("decode_factorized_depth received non-finite values")
    # Ensure spread is strictly positive via softplus safety mapping.
    arr[:, :, 1] = np.log1p(np.exp(np.clip(arr[:, :, 1], -20.0, 20.0)))
    for total_idx, imb_a_idx, imb_b_idx in ((2, 3, 4), (5, 6, 7)):
        total = np.exp(np.clip(arr[:, :, total_idx], -20.0, 20.0))
        imb = np.clip(arr[:, :, imb_b_idx], -1.0, 1.0)
        bid = np.maximum(0.5 * total * (1.0 + imb), eps)
        ask = np.maximum(0.5 * total * (1.0 - imb), eps)
        arr[:, :, total_idx] = np.log(bid)
        arr[:, :, imb_a_idx] = np.log(ask)
        arr[:, :, imb_b_idx] = (bid - ask) / (bid + ask)
    # Clamp signed volume ratio to [-1, 1] and non-negative trade/update logs.
    arr[:, :, 9] = np.clip(arr[:, :, 9], -1.0, 1.0)
    arr[:, :, 8] = np.maximum(arr[:, :, 8], 0.0)
    arr[:, :, 10] = np.maximum(arr[:, :, 10], 0.0)
    arr[:, :, 11] = np.maximum(arr[:, :, 11], 0.0)
    return arr


@dataclass
class ArchitectureAdapter:
    """Unified wrapper around a live FlowForge sequence model."""

    arch: str
    model: torch.nn.Module
    config: dict[str, int | float | str]
    nfe_steps: int

    def generate(
        self,
        symbol_id: torch.Tensor,
        regime: torch.Tensor,
        seed: int = 0,
    ) -> np.ndarray:
        """Generate finite (n, 60, 12) float64 windows deterministically."""
        if symbol_id.ndim != 1 or regime.ndim != 2:
            raise ValueError("symbol_id must be 1D and regime must be 2D")
        if symbol_id.shape[0] != regime.shape[0]:
            raise ValueError("symbol_id and regime batch sizes must match")
        if regime.shape[1] != len(bench_data_mod.REGIME_NAMES):
            raise ValueError(
                f"expected regime dim {len(bench_data_mod.REGIME_NAMES)}, "
                f"got {regime.shape[1]}"
            )
        if seed < 0:
            raise ValueError(f"seed must be non-negative, got {seed}")

        self.model.eval()
        gen = torch.Generator(device=regime.device).manual_seed(int(seed))
        with torch.no_grad():
            if self.arch == "flow_matching":
                out = self.model.generate(
                    symbol_id, regime, steps=self.nfe_steps, generator=gen
                )
                windows = physical_projection(out.detach().cpu().numpy())
            elif self.arch == "factorized_flow":
                out = self.model.generate(
                    symbol_id, regime, steps=self.nfe_steps, generator=gen
                )
                windows = decode_factorized_depth(out.detach().cpu().numpy())
            elif self.arch == "autoregressive_transformer":
                out = self.model.generate(symbol_id, regime, generator=gen)
                windows = physical_projection(out.detach().cpu().numpy())
            elif self.arch == "autoregressive_gru":
                out = self.model.generate(regime, seed=int(seed))
                windows = physical_projection(out.detach().cpu().numpy())
            else:
                raise ValueError(f"unknown architecture {self.arch!r}")

        windows = np.asarray(windows, dtype=np.float64)
        if not np.isfinite(windows).all():
            raise ValueError(f"architecture {self.arch!r} emitted non-finite values")
        return windows

    def train_steps(
        self,
        windows: torch.Tensor,
        symbol_id: torch.Tensor,
        regime: torch.Tensor,
        steps: int,
        lr: float = 1e-3,
        seed: int = 0,
    ) -> list[float]:
        """Run a short deterministic optimization loop on standardized windows."""
        if steps < 0:
            raise ValueError(f"steps must be non-negative, got {steps}")
        if steps == 0:
            return []
        torch.manual_seed(int(seed))
        gen = torch.Generator(device=windows.device).manual_seed(int(seed))
        target = windows
        if self.arch == "factorized_flow":
            enc = encode_factorized_depth(windows.detach().cpu().numpy())
            target = torch.tensor(enc, dtype=windows.dtype, device=windows.device)

        self.model.train()
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr)
        losses: list[float] = []
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            if self.arch in ("flow_matching", "factorized_flow", "autoregressive_transformer"):
                loss = self.model.loss(target, symbol_id, regime, generator=gen)
            elif self.arch == "autoregressive_gru":
                from ..autoregressive import mixture_nll

                logits, means, log_scales = self.model(target, regime)
                loss = mixture_nll(target, logits, means, log_scales)
            else:
                raise ValueError(f"unknown architecture {self.arch!r}")
            if not torch.isfinite(loss):
                raise ValueError(f"non-finite training loss for {self.arch!r}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu().item()))
        self.model.eval()
        return losses


def default_candidate_configs(arch: str) -> list[dict[str, int]]:
    """Return a compact, ordered grid of valid CPU-friendly configs."""
    if arch in ("flow_matching", "factorized_flow"):
        out: list[dict[str, int]] = []
        for channels in (16, 24, 32, 48, 64):
            for blocks in (1, 2, 3):
                for steps in (2, 4, 8, 12, 16, 20):
                    out.append({
                        "channels": channels,
                        "blocks": blocks,
                        "cond_dim": 32,
                        "steps": steps,
                    })
        return out
    if arch == "autoregressive_transformer":
        out = []
        for d_model, heads in ((16, 2), (24, 3), (32, 4), (48, 4), (64, 4)):
            for layers in (1, 2):
                out.append({
                    "d_model": d_model,
                    "layers": layers,
                    "heads": heads,
                    "cond_dim": 32,
                })
        return out
    if arch == "autoregressive_gru":
        return [
            {"hidden": h, "n_components": k}
            for h in (16, 24, 32, 48, 64, 96, 128, 192, 256)
            for k in (2, 4)
        ]
    raise ValueError(f"unknown architecture {arch!r}")


def build_adapter(
    arch: str,
    config: Mapping[str, int | float | str],
    seed: int = 0,
) -> ArchitectureAdapter:
    """Instantiate a live FlowForge architecture wrapped in ArchitectureAdapter."""
    torch.manual_seed(int(seed))
    cfg = dict(config)
    if arch in ("flow_matching", "factorized_flow"):
        steps = int(cfg.get("steps", 8))
        model = FlowMatchingGenerator(
            channels=int(cfg["channels"]),
            blocks=int(cfg["blocks"]),
            cond_dim=int(cfg.get("cond_dim", 32)),
        )
        return ArchitectureAdapter(arch=arch, model=model, config=cfg, nfe_steps=steps)
    if arch == "autoregressive_transformer":
        model = TransformerGenerator(
            d_model=int(cfg["d_model"]),
            layers=int(cfg["layers"]),
            heads=int(cfg["heads"]),
            cond_dim=int(cfg.get("cond_dim", 32)),
        )
        return ArchitectureAdapter(
            arch=arch,
            model=model,
            config=cfg,
            nfe_steps=bench_data_mod.WINDOW,
        )
    if arch == "autoregressive_gru":
        model = CausalGRUMixture(
            n_features=bench_data_mod.N_FEATURES,
            window=bench_data_mod.WINDOW,
            regime_dim=len(bench_data_mod.REGIME_NAMES),
            hidden=int(cfg["hidden"]),
            n_components=int(cfg.get("n_components", 4)),
            seed=int(seed),
        )
        return ArchitectureAdapter(
            arch=arch,
            model=model,
            config=cfg,
            nfe_steps=bench_data_mod.WINDOW,
        )
    raise ValueError(f"unknown architecture {arch!r}; expected one of {ARCHITECTURES}")
