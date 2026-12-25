"""Strict JSON serialization for public benchmark artifacts.

Bare Infinity and NaN tokens are not JSON and break strict
parsers in other languages. Every public report, sidecar, summary,
heartbeat, and registry write goes through here: non-finite floats
become null (the accompanying reason fields explain why), numpy
scalars become plain Python values, and allow_nan=False makes any
missed non-finite value a loud error instead of a corrupt file.
"""

from __future__ import annotations

import json
import math

import numpy as np


def sanitize(obj):
    """Recursively convert obj to strict-JSON-safe plain values."""
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        obj = float(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def dumps_strict(obj, **kwargs):
    kwargs.setdefault("allow_nan", False)
    return json.dumps(sanitize(obj), **kwargs)


def dump_strict(obj, fh, **kwargs):
    fh.write(dumps_strict(obj, **kwargs))


def loads_strict(text):
    """Parse JSON rejecting non-strict tokens and duplicate keys.

    Duplicate object keys are ambiguous evidence: two parsers
    can disagree about which value was approved. Overflow
    floats (1e999) parse to infinity in Python and are
    rejected for the same reason as bare Infinity.
    """
    def reject(token):
        raise ValueError(f"non-strict JSON token {token!r}")

    def finite_float(token):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError(f"non-finite JSON number {token!r}")
        return value

    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate JSON key {key!r}")
            obj[key] = value
        return obj

    return json.loads(text, parse_constant=reject,
                      parse_float=finite_float,
                      object_pairs_hook=no_duplicates)
