"""Pure-NumPy forward pass for :class:`gaot.upt.UPT`.

Same purpose as :mod:`gaot.numpy_forward`: the sandbox promises GPU access but never
promises torch, and a bare ``import torch`` would turn a missing package into a score of
zero.  Primitives (``linear``, ``gelu``, ``layer_norm``, ``softmax``, ``run_mlp``) and the
conditioning encoder are shared with that module - UPT reuses GAOT's
:class:`~gaot.model.ConditionEncoder` and heads verbatim, so their NumPy counterparts are
reused too.

Batch size is 1: the evaluator hands over one case at a time.
"""

from __future__ import annotations

import math

import numpy as np

from gaot.numpy_forward import (
    GAMMA,
    _condition,
    _fourier,
    layer_norm,
    linear,
    run_mlp,
    softmax,
)


def cross_attention(w, prefix, q_in, kv_in, n_heads):
    """``nn.MultiheadAttention(batch_first=True)`` with distinct query and key/value inputs.

    torch packs the three projections into one ``in_proj_weight``; queries use the first
    third, keys and values the second and third.
    """
    dim = q_in.shape[-1]
    wp, bp = w[f"{prefix}.attn.in_proj_weight"], w[f"{prefix}.attn.in_proj_bias"]
    q = linear(q_in, wp[:dim], bp[:dim])
    k = linear(kv_in, wp[dim : 2 * dim], bp[dim : 2 * dim])
    v = linear(kv_in, wp[2 * dim :], bp[2 * dim :])

    hd = dim // n_heads
    shape = lambda t: t.reshape(-1, n_heads, hd).transpose(1, 0, 2)
    q, k, v = shape(q), shape(k), shape(v)
    attn = softmax(q @ k.transpose(0, 2, 1) / math.sqrt(hd), axis=-1)
    ctx = (attn @ v).transpose(1, 0, 2).reshape(-1, dim)
    return linear(ctx, w[f"{prefix}.attn.out_proj.weight"], w[f"{prefix}.attn.out_proj.bias"])


def _perceiver(w, prefix, queries, kv, n_heads):
    """One cross-attention block: attend, then feed forward, both residual."""
    k = layer_norm(kv, w[f"{prefix}.norm_kv.weight"], w[f"{prefix}.norm_kv.bias"])
    q = layer_norm(queries, w[f"{prefix}.norm_q.weight"], w[f"{prefix}.norm_q.bias"])
    x = queries + cross_attention(w, prefix, q, k, n_heads)
    h = layer_norm(x, w[f"{prefix}.norm_mlp.weight"], w[f"{prefix}.norm_mlp.bias"])
    return x + run_mlp(w, f"{prefix}.mlp", h)


def _self_attention(w, prefix, x, n_heads):
    return cross_attention(w, prefix, x, x, n_heads)


def _block(w, prefix, x, c, n_heads):
    """Mirror of :class:`gaot.model.AdaLNBlock` (norm1/norm2 have no affine parameters)."""
    mod = linear(c, w[f"{prefix}.ada.weight"], w[f"{prefix}.ada.bias"])
    sa, ba, ga, sm, bm, gm = np.split(mod, 6, axis=-1)
    h = layer_norm(x) * (1 + sa) + ba
    x = x + ga * _self_attention(w, prefix, h, n_heads)
    h = layer_norm(x) * (1 + sm) + bm
    return x + gm * run_mlp(w, f"{prefix}.mlp", h)


def numpy_forward_upt(w, cfg, coords, bf, case, code, surf):
    """Mirror of :meth:`gaot.upt.UPT.forward` for a single case; returns (1, N, 4)."""
    w = {k: v.astype(np.float32) for k, v in w.items()}
    n_heads = cfg["n_heads"]

    xy0, bf0 = coords[0].astype(np.float32), bf[0].astype(np.float32)
    eta, s = bf0[:, 0], bf0[:, 1]
    xy = np.sign(xy0) * np.log1p(np.abs(xy0))
    two_pi_s = 2 * math.pi * s
    frame = np.stack([np.cos(two_pi_s), np.sin(two_pi_s)], axis=-1)
    raw = np.concatenate([bf0, xy, frame], axis=-1)
    pf = run_mlp(w, "point_embed", np.concatenate([raw, _fourier(w, s, eta)], axis=-1))

    c = _condition(w, case.astype(np.float32), code.astype(np.float32), surf)

    z = _perceiver(w, "encoder", w["encoder.tokens"][0], pf, n_heads) + w["pos"][0]
    for i in range(cfg["n_blocks"]):
        z = _block(w, f"blocks.{i}", z, c, n_heads)
    z = layer_norm(z, w["norm.weight"], w["norm.bias"])

    q = pf + linear(c, w["cond_to_query.weight"], w["cond_to_query.bias"])
    h = _perceiver(w, "decoder", q, z, n_heads)
    raw_out = run_mlp(w, "head", h)

    m_inf = float(case[0, 2])
    mach = np.maximum(m_inf * (1.0 + raw_out[:, 0]), 0.0)
    cp = raw_out[:, 1]
    pressure = 1.0 + 0.5 * GAMMA * m_inf**2 * cp
    t_total = 1.0 + 0.5 * (GAMMA - 1.0) * m_inf**2
    temperature = t_total / (1.0 + 0.5 * (GAMMA - 1.0) * mach**2) * (1.0 + raw_out[:, 2])
    return np.stack([mach, cp, pressure, temperature], axis=-1)[None]
