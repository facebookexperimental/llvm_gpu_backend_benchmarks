# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Problem FLOPs from a benchmark case's ``input_spec`` (stdlib only).

Shared by ``collect_metadata`` (corpus metadata) and ``prune_top`` (ranking
shapes without timing anything): both run CPU-only and must stay importable
without torch or triton.
"""

from __future__ import annotations


def _num(value):
    """Non-negative int from a spec value, else None (bools rejected)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and value.is_integer() and value >= 0:
        return int(value)
    return None


def _gemm_flops(spec: dict):
    """2*B*M*N*K dense matmul FLOPs (B defaults to 1)."""
    m, n, k = _num(spec.get("M")), _num(spec.get("N")), _num(spec.get("K"))
    if m is None or n is None or k is None:
        return None
    b = _num(spec.get("B"))
    return 2 * (b if b is not None else 1) * m * n * k


def _first(spec: dict, *keys):
    """First present numeric value under alias keys, else None."""
    for key in keys:
        if key in spec:
            return _num(spec[key])
    return None


def _flash_flops(spec: dict):
    """Attention FLOPs: 4*B*H*T^2*D fwd (half when causal, 2.5x when bwd).

    Accepts the tlx_ops key names and the tutorial B/H/S/D aliases.
    """
    b = _first(spec, "batch", "B")
    h = _first(spec, "heads", "H")
    t = _first(spec, "context", "S")
    d = _first(spec, "head_dim", "D")
    if b is None or h is None or t is None or d is None:
        return None
    flops = 4 * b * h * t * t * d
    if spec.get("causal"):
        flops //= 2
    if spec.get("bwd"):
        flops = flops * 5 // 2
    return flops


def _varlen_flops(spec: dict):
    """Packed-varlen attention FLOPs over the per-sequence lengths."""
    h, d = _num(spec.get("heads")), _num(spec.get("head_dim"))
    lengths = spec.get("lengths")
    if h is None or d is None or not isinstance(lengths, list) or not lengths:
        return None
    total = 0
    lengths_k = spec.get("lengths_k")
    if lengths_k is not None:
        if not isinstance(lengths_k, list) or len(lengths_k) != len(lengths):
            return None
        for length_q, length_k in zip(lengths, lengths_k):
            q, k = _num(length_q), _num(length_k)
            if q is None or k is None:
                return None
            if spec.get("causal"):
                visible = min(q, k)
                total += visible * (2 * k - visible + 1) // 2
            else:
                total += q * k
        return 4 * h * d * total
    for length in lengths:
        ell = _num(length)
        if ell is None:
            return None
        total += ell * ell
    flops = 4 * h * d * total
    if spec.get("causal"):
        flops //= 2
    return flops


def _grouped_flops(spec: dict):
    """Sum of 2*prod(group) over MoE [M, N, K] groups (order-free)."""
    groups = spec.get("groups")
    if not isinstance(groups, list) or not groups:
        return None
    total = 0
    for group in groups:
        if not isinstance(group, list) or len(group) != 3:
            return None
        dims = [_num(v) for v in group]
        m, n, k = dims
        if m is None or n is None or k is None:
            return None
        total += 2 * m * n * k
    return total


def _mxfp8_grouped_flops(spec: dict):
    """2*N*K*sum(splits) over the (possibly empty) row splits."""
    n, k = _num(spec.get("n")), _num(spec.get("k"))
    splits = spec.get("split_sizes")
    if n is None or k is None or not isinstance(splits, list) or not splits:
        return None
    total = 0
    for split in splits:
        m = _num(split)
        if m is None:
            return None
        total += 2 * m * n * k
    return total


def problem_flops(source: str | None, target: str | None, spec: dict | None):
    """Problem FLOPs from a case input_spec. Returns (flops, formula)."""
    if not isinstance(spec, dict):
        return None, None
    if "lengths" in spec:
        flops = _varlen_flops(spec)
        return (flops, "varlen-attn") if flops is not None else (None, None)
    if "groups" in spec:
        flops = _grouped_flops(spec)
        return (flops, "grouped-gemm") if flops is not None else (None, None)
    if "split_sizes" in spec:
        flops = _mxfp8_grouped_flops(spec)
        return (flops, "mxfp8-grouped") if flops is not None else (None, None)
    flops = _flash_flops(spec)
    if flops is not None:
        return flops, "flash-attn"
    flops = _gemm_flops(spec)
    if flops is not None:
        return flops, "gemm"
    return None, None
