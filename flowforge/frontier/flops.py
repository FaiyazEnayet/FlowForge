# SPDX-License-Identifier: Apache-2.0
"""Analytical FLOP accounting and locked compute-budget matching.

Counts multiply-add operations using the standard 2 * MACs convention
for linear, 1D convolution, GRU, and multi-head attention layers.
All public functions fail closed on invalid budgets or unknown specs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

import math
import torch
import torch.nn as nn

from ..bench import data as bench_data_mod


@dataclass(frozen=True)
class FlopBreakdown:
    """Detailed FLOP count for one forward pass or rollout."""

    linear_flops: int
    conv1d_flops: int
    gru_flops: int
    attention_flops: int
    norm_flops: int
    elementwise_flops: int
    nfe: int = 1

    @property
    def total_flops(self) -> int:
        return (
            self.linear_flops
            + self.conv1d_flops
            + self.gru_flops
            + self.attention_flops
            + self.norm_flops
            + self.elementwise_flops
        )

    def scaled(self, factor: int) -> "FlopBreakdown":
        if factor <= 0:
            raise ValueError(f"factor must be positive, got {factor}")
        return FlopBreakdown(
            linear_flops=self.linear_flops * factor,
            conv1d_flops=self.conv1d_flops * factor,
            gru_flops=self.gru_flops * factor,
            attention_flops=self.attention_flops * factor,
            norm_flops=self.norm_flops * factor,
            elementwise_flops=self.elementwise_flops * factor,
            nfe=self.nfe * factor,
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "linear_flops": self.linear_flops,
            "conv1d_flops": self.conv1d_flops,
            "gru_flops": self.gru_flops,
            "attention_flops": self.attention_flops,
            "norm_flops": self.norm_flops,
            "elementwise_flops": self.elementwise_flops,
            "nfe": self.nfe,
            "total_flops": self.total_flops,
        }


@dataclass(frozen=True)
class BudgetMatchResult:
    """Selected architecture configuration matching a locked FLOP budget."""

    arch: str
    target_flops_per_100: int
    actual_flops_per_100: int
    rel_error: float
    config: dict[str, int | float | str]
    param_count: int
    breakdown_per_window: FlopBreakdown
    nfe_per_window: int

    def to_dict(self) -> dict[str, object]:
        return {
            "arch": self.arch,
            "target_flops_per_100": self.target_flops_per_100,
            "actual_flops_per_100": self.actual_flops_per_100,
            "rel_error": round(self.rel_error, 8),
            "config": dict(self.config),
            "param_count": self.param_count,
            "nfe_per_window": self.nfe_per_window,
            "breakdown_per_window": self.breakdown_per_window.to_dict(),
        }


def _linear_flops(in_features: int, out_features: int, tokens: int, bias: bool) -> int:
    flops = 2 * in_features * out_features * tokens
    if bias:
        flops += out_features * tokens
    return int(flops)


def _conv1d_flops(layer: nn.Conv1d, length: int) -> int:
    out_len = (
        length + 2 * layer.padding[0] - layer.dilation[0] * (layer.kernel_size[0] - 1) - 1
    ) // layer.stride[0] + 1
    if out_len <= 0:
        raise ValueError(f"invalid conv1d output length {out_len} for input length {length}")
    macs = (
        out_len
        * layer.out_channels
        * (layer.in_channels // layer.groups)
        * layer.kernel_size[0]
    )
    flops = 2 * macs
    if layer.bias is not None:
        flops += out_len * layer.out_channels
    return int(flops)


def _gru_flops(layer: nn.GRU, seq_len: int) -> int:
    # Each GRU cell has 3 gates (reset, update, candidate) for input and hidden projections.
    num_dir = 2 if layer.bidirectional else 1
    total = 0
    for layer_idx in range(layer.num_layers):
        in_dim = layer.input_size if layer_idx == 0 else layer.hidden_size * num_dir
        h_dim = layer.hidden_size
        per_step_macs = 3 * (in_dim * h_dim + h_dim * h_dim)
        # Include gate activations, elementwise products, and bias additions (~15 * h_dim).
        per_step_flops = 2 * per_step_macs + 15 * h_dim
        total += seq_len * num_dir * per_step_flops
    return int(total)


def _mha_attention_flops(d_model: int, seq_len: int) -> int:
    # QK^T and AV matmuls across all heads (2 * 2 * L^2 * d) plus softmax (~3 * L^2 * heads ~ 3 * L^2).
    return int(4 * seq_len * seq_len * d_model)


def estimate_model_forward_flops(
    model: nn.Module,
    seq_len: int = bench_data_mod.WINDOW,
    batch_size: int = 1,
) -> FlopBreakdown:
    """Estimate FLOPs for a single forward pass of a sequence module.

    Walks leaf layers analytically so estimates are deterministic,
    device-independent, and fast to evaluate during budget search.
    """
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    linear_f = 0
    conv_f = 0
    gru_f = 0
    attn_f = 0
    norm_f = 0
    elem_f = 0

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv1d):
            conv_f += _conv1d_flops(mod, seq_len)
        elif isinstance(mod, nn.Linear):
            # Conditioning MLPs / FiLM layers execute once per window, not per token.
            is_cond = any(k in name for k in ("cond_mlp", "film", "regime_proj"))
            tokens = 1 if is_cond else seq_len
            linear_f += _linear_flops(mod.in_features, mod.out_features, tokens, mod.bias is not None)
        elif isinstance(mod, nn.GRU):
            gru_f += _gru_flops(mod, seq_len)
        elif isinstance(mod, nn.MultiheadAttention):
            # Q/K/V/out projections are counted explicitly because MHA wraps non-Linear params.
            linear_f += 4 * _linear_flops(mod.embed_dim, mod.embed_dim, seq_len, mod.in_proj_bias is not None)
            attn_f += _mha_attention_flops(mod.embed_dim, seq_len)
        elif isinstance(mod, (nn.LayerNorm, nn.GroupNorm)):
            width = mod.normalized_shape[0] if isinstance(mod, nn.LayerNorm) else mod.num_channels
            norm_f += 5 * width * seq_len
        elif isinstance(mod, (nn.SiLU, nn.GELU, nn.ReLU)):
            elem_f += 4 * seq_len

    return FlopBreakdown(
        linear_flops=linear_f * batch_size,
        conv1d_flops=conv_f * batch_size,
        gru_flops=gru_f * batch_size,
        attention_flops=attn_f * batch_size,
        norm_flops=norm_f * batch_size,
        elementwise_flops=elem_f * batch_size,
        nfe=1,
    )


def estimate_rollout_flops(
    arch: str,
    model: nn.Module,
    seq_len: int = bench_data_mod.WINDOW,
    nfe_steps: int = 1,
    rollout_events: int = 100,
) -> tuple[FlopBreakdown, int]:
    """Estimate FLOPs per window and per `rollout_events`-event rollout.

    For flow matching, each Euler step runs one full velocity pass over
    `seq_len`. For autoregressive causal transformers without KV cache,
    generation executes forward passes over prefixes of length 1..seq_len.
    For GRU autoregressors, generation unrolls `seq_len` recurrent steps.
    """
    if rollout_events <= 0:
        raise ValueError(f"rollout_events must be positive, got {rollout_events}")
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if nfe_steps <= 0:
        raise ValueError(f"nfe_steps must be positive, got {nfe_steps}")

    if arch in ("flow_matching", "factorized_flow"):
        per_step = estimate_model_forward_flops(model, seq_len=seq_len, batch_size=1)
        per_window = per_step.scaled(nfe_steps)
    elif arch == "autoregressive_transformer":
        linear_f = conv_f = gru_f = attn_f = norm_f = elem_f = 0
        # Full uncached autoregressive decoding calls _encode at prefix lengths 1..seq_len.
        for prefix_len in range(1, seq_len + 1):
            b = estimate_model_forward_flops(model, seq_len=prefix_len, batch_size=1)
            linear_f += b.linear_flops
            conv_f += b.conv1d_flops
            gru_f += b.gru_flops
            attn_f += b.attention_flops
            norm_f += b.norm_flops
            elem_f += b.elementwise_flops
        per_window = FlopBreakdown(
            linear_flops=linear_f,
            conv1d_flops=conv_f,
            gru_flops=gru_f,
            attention_flops=attn_f,
            norm_flops=norm_f,
            elementwise_flops=elem_f,
            nfe=seq_len,
        )
    elif arch == "autoregressive_gru":
        per_window_raw = estimate_model_forward_flops(model, seq_len=seq_len, batch_size=1)
        per_window = FlopBreakdown(
            linear_flops=per_window_raw.linear_flops,
            conv1d_flops=per_window_raw.conv1d_flops,
            gru_flops=per_window_raw.gru_flops,
            attention_flops=per_window_raw.attention_flops,
            norm_flops=per_window_raw.norm_flops,
            elementwise_flops=per_window_raw.elementwise_flops,
            nfe=seq_len,
        )
    else:
        raise ValueError(f"unknown architecture {arch!r}")

    windows_for_rollout = math.ceil(rollout_events / seq_len)
    total_rollout_flops = per_window.total_flops * windows_for_rollout
    return per_window, int(total_rollout_flops)


def _count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def match_compute_budget(
    arch: str,
    target_flops_per_100: int,
    candidate_configs: Iterable[Mapping[str, int | float | str]],
    builder: Callable[[Mapping[str, int | float | str]], tuple[nn.Module, int]],
    seq_len: int = bench_data_mod.WINDOW,
    rollout_events: int = 100,
    max_rel_error: float = 0.25,
) -> BudgetMatchResult:
    """Select the candidate config closest to a locked FLOP budget.

    Fails closed if `target_flops_per_100` is invalid, no candidates
    are supplied, or the closest match exceeds `max_rel_error`.
    """
    if target_flops_per_100 <= 0:
        raise ValueError(
            f"target_flops_per_100 must be positive, got {target_flops_per_100}"
        )
    if max_rel_error <= 0.0 or not math.isfinite(max_rel_error):
        raise ValueError(f"max_rel_error must be positive and finite, got {max_rel_error}")

    configs = list(candidate_configs)
    if not configs:
        raise ValueError(f"no candidate configs provided for arch {arch!r}")

    best: BudgetMatchResult | None = None
    for cfg in configs:
        model, nfe_steps = builder(cfg)
        breakdown, actual_flops = estimate_rollout_flops(
            arch=arch,
            model=model,
            seq_len=seq_len,
            nfe_steps=nfe_steps,
            rollout_events=rollout_events,
        )
        rel_err = abs(actual_flops - target_flops_per_100) / float(target_flops_per_100)
        candidate = BudgetMatchResult(
            arch=arch,
            target_flops_per_100=int(target_flops_per_100),
            actual_flops_per_100=int(actual_flops),
            rel_error=float(rel_err),
            config=dict(cfg),
            param_count=_count_params(model),
            breakdown_per_window=breakdown,
            nfe_per_window=int(nfe_steps),
        )
        if best is None or candidate.rel_error < best.rel_error:
            best = candidate

    assert best is not None
    if best.rel_error > max_rel_error:
        raise ValueError(
            f"arch {arch!r} could not match budget {target_flops_per_100} FLOPs "
            f"within {max_rel_error:.1%}: closest was {best.actual_flops_per_100} "
            f"(rel_error={best.rel_error:.1%}, config={best.config})"
        )
    return best
