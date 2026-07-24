"""Pure-NumPy forward pass for :class:`gaot.model.GAOT`.

The sandbox advertises GPU access but never promises that torch is installed, and the
mandated ``checkpoints.npz`` implies only NumPy.  A bare ``import torch`` at the top of
``submission.py`` would turn a missing package into a score of zero, so the whole network
is reimplemented here against the same weight dictionary.

Every operation mirrors ``model.py`` exactly, including PyTorch's conventions (erf-based
GELU, ``align_corners=False`` bilinear upsampling, ``nn.MultiheadAttention``'s packed
``in_proj_weight``).  :func:`gaot.export.check_backends` asserts the two agree
numerically, so this file is validated rather than merely hoped-for.

Batch size is 1: the evaluator hands over one case at a time.
"""

from __future__ import annotations

import math

import numpy as np

GAMMA = 1.4


# ---------------------------------------------------------------------------------
# primitives (PyTorch semantics)
# ---------------------------------------------------------------------------------
def erf(x):
    """Abramowitz & Stegun 7.1.26; |error| < 1.5e-7, far below inference tolerance."""
    s, z = np.sign(x), np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * z)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return s * (1.0 - poly * np.exp(-z * z))


def gelu(x):
    """Exact GELU, matching ``nn.GELU()``'s default (not the tanh approximation)."""
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def linear(x, w, b=None):
    y = x @ w.T
    return y if b is None else y + b


def layer_norm(x, w=None, b=None, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    y = (x - mu) / np.sqrt(var + eps)
    if w is not None:
        y = y * w + b
    return y


def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def run_mlp(w, prefix, x, n_layers=2):
    """``gaot.model.mlp`` is Linear -> GELU -> Linear ..., i.e. even indices only."""
    for i in range(n_layers):
        x = linear(x, w[f"{prefix}.{2 * i}.weight"], w[f"{prefix}.{2 * i}.bias"])
        if i < n_layers - 1:
            x = gelu(x)
    return x


def conv1d_circular(x, weight, bias, stride=1):
    """``nn.Conv1d(..., padding=k//2, padding_mode='circular')`` for one sample.

    ``x`` is (C_in, L); returns (C_out, L_out).
    """
    k = weight.shape[2]
    pad = k // 2
    xp = np.concatenate([x[:, -pad:], x, x[:, :pad]], axis=1)
    n_out = (xp.shape[1] - k) // stride + 1
    out = np.zeros((weight.shape[0], n_out), dtype=np.float32)
    for i in range(k):
        out += weight[:, :, i] @ xp[:, i : i + n_out * stride : stride]
    return out + bias[:, None]


def scatter_mean(values, weights, cell, n_cells):
    """Weighted sum per bin / weight sum per bin, over ``(N, C)`` values."""
    num = np.stack(
        [np.bincount(cell, weights=values[:, c] * weights, minlength=n_cells) for c in range(values.shape[1])],
        axis=1,
    )
    den = np.bincount(cell, weights=weights, minlength=n_cells)[:, None]
    return num / np.maximum(den, 1e-6)


def bilinear_upsample(grid, out_h, out_w):
    """``F.interpolate(mode='bilinear', align_corners=False)`` on an (H, W, C) array."""
    def axis_index(n_out, n_in):
        src = (np.arange(n_out) + 0.5) * (n_in / n_out) - 0.5
        src = np.clip(src, 0, n_in - 1)
        i0 = np.floor(src).astype(np.int64)
        i1 = np.minimum(i0 + 1, n_in - 1)
        return i0, i1, (src - i0)[:, None]

    h0, h1, wh = axis_index(out_h, grid.shape[0])
    g = grid[h0] * (1 - wh[..., None]) + grid[h1] * wh[..., None]
    w0, w1, ww = axis_index(out_w, grid.shape[1])
    return g[:, w0] * (1 - ww.T[..., None]) + g[:, w1] * ww.T[..., None]


# ---------------------------------------------------------------------------------
# the network
# ---------------------------------------------------------------------------------
def _fourier(w, s, eta):
    ks, kr = w["fourier.ks"], w["fourier.kr"]
    a = 2 * math.pi * s[:, None] * ks
    b = math.pi * eta[:, None] * kr
    return np.concatenate([np.sin(a), np.cos(a), np.sin(b), np.cos(b)], axis=-1)


def _condition(w, case, code, surf):
    """(1, 8), (1, 30), (1, 256, 2) -> (1, d_cond)."""
    h = surf[0].T.astype(np.float32)
    for i, stride in ((0, 1), (2, 2), (4, 2), (6, 2)):
        h = conv1d_circular(h, w[f"cond.shape_cnn.{i}.weight"], w[f"cond.shape_cnn.{i}.bias"], stride)
        if i < 6:
            h = gelu(h)
    e_shape = run_mlp(w, "cond.shape_proj", np.concatenate([h.mean(1), h.max(1)])[None])

    is_ft = case[:, :1]
    e_code = is_ft * linear(code[:, :14], w["cond.enc_ft.weight"], w["cond.enc_ft.bias"]) + (
        1 - is_ft
    ) * linear(code, w["cond.enc_nlf.weight"], w["cond.enc_nlf.bias"])
    e_case = run_mlp(w, "cond.case_proj", case)
    return run_mlp(w, "cond.merge", np.concatenate([e_case, e_shape, e_code], axis=-1))


def _encode(w, pf, s, eta, n_eta, n_s):
    out = []
    for div in (1, 2):
        ne, ns = n_eta // div, n_s // div
        ec = np.clip(eta, 0, 1 - 1e-6)
        fe = np.clip(np.floor(ec * ne).astype(np.int64), 0, ne - 1)
        fs = np.clip(np.floor((s % 1.0) * ns).astype(np.int64), 0, ns - 1)
        rel = np.stack([ec * ne - fe, (s % 1.0) * ns - fs], axis=-1)
        h = np.concatenate([pf, rel], axis=-1)
        val = run_mlp(w, "encoder.value", h)
        lg = run_mlp(w, "encoder.logit", h)[:, 0]
        pooled = scatter_mean(val, np.exp(np.clip(lg, -8.0, 8.0)), fe * ns + fs, ne * ns)
        grid = pooled.reshape(ne, ns, -1)
        if div != 1:
            grid = bilinear_upsample(grid, n_eta, n_s)
        out.append(grid.reshape(n_eta * n_s, -1))
    return run_mlp(w, "encoder.fuse", np.concatenate(out, axis=-1)) + w["encoder.base"]


def _attention(w, prefix, x, n_heads):
    """``nn.MultiheadAttention(batch_first=True)`` with packed q/k/v projections."""
    dim = x.shape[-1]
    qkv = linear(x, w[f"{prefix}.attn.in_proj_weight"], w[f"{prefix}.attn.in_proj_bias"])
    q, k, v = np.split(qkv, 3, axis=-1)
    hd = dim // n_heads
    shape = lambda t: t.reshape(-1, n_heads, hd).transpose(1, 0, 2)
    q, k, v = shape(q), shape(k), shape(v)
    attn = softmax(q @ k.transpose(0, 2, 1) / math.sqrt(hd), axis=-1)
    ctx = (attn @ v).transpose(1, 0, 2).reshape(-1, dim)
    return linear(ctx, w[f"{prefix}.attn.out_proj.weight"], w[f"{prefix}.attn.out_proj.bias"])


def _block(w, prefix, x, c, n_heads):
    mod = linear(c, w[f"{prefix}.ada.weight"], w[f"{prefix}.ada.bias"])
    sa, ba, ga, sm, bm, gm = np.split(mod, 6, axis=-1)
    h = layer_norm(x) * (1 + sa) + ba
    x = x + ga * _attention(w, prefix, h, n_heads)
    h = layer_norm(x) * (1 + sm) + bm
    return x + gm * run_mlp(w, f"{prefix}.mlp", h)


def _decode(w, latent, pf, s, eta, n_eta, n_s):
    u = (s % 1.0) * n_s - 0.5
    v = np.clip(eta, 0, 1 - 1e-6) * n_eta - 0.5
    iu, iv = np.floor(u), np.floor(v)

    # The logit MLP sees [pf, rel] and only `rel` changes across the nine stencil taps,
    # so the first layer splits: the pf half is computed once instead of nine times.
    # Algebraically identical, ~40% off the NumPy runtime.
    w0, b0 = w["decoder.logit.0.weight"], w["decoder.logit.0.bias"]
    w1, b1 = w["decoder.logit.2.weight"], w["decoder.logit.2.bias"]
    base = pf @ w0[:, : pf.shape[1]].T + b0
    w_rel = w0[:, pf.shape[1] :].T

    vals, logits = [], []
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            cu = (((iu + du) % n_s)).astype(np.int64)
            cv = np.clip(iv + dv, 0, n_eta - 1).astype(np.int64)
            vals.append(latent[cv * n_s + cu])
            rel = np.stack([u - (iu + du), v - (iv + dv)], axis=-1)
            logits.append(linear(gelu(base + rel @ w_rel), w1, b1))
    weight = softmax(np.concatenate(logits, axis=-1), axis=-1)
    agg = (np.stack(vals, axis=1) * weight[..., None]).sum(1)
    return run_mlp(w, "decoder.out", np.concatenate([agg, pf], axis=-1))


def numpy_forward(w, cfg, coords, bf, case, code, surf):
    """Mirror of :meth:`gaot.model.GAOT.forward` for a single case; returns (1, N, 4)."""
    w = {k: v.astype(np.float32) for k, v in w.items()}
    n_eta, n_s, patch, n_heads = cfg["n_eta"], cfg["n_s"], cfg["patch"], cfg["n_heads"]

    xy0, bf0 = coords[0].astype(np.float32), bf[0].astype(np.float32)
    eta, s = bf0[:, 0], bf0[:, 1]
    xy = np.sign(xy0) * np.log1p(np.abs(xy0))
    two_pi_s = 2 * math.pi * s
    normal = np.stack([np.cos(two_pi_s), np.sin(two_pi_s)], axis=-1)
    raw = np.concatenate([bf0, xy, normal], axis=-1)
    pf = run_mlp(w, "point_embed", np.concatenate([raw, _fourier(w, s, eta)], axis=-1))

    c = _condition(w, case.astype(np.float32), code.astype(np.float32), surf)
    latent = _encode(w, pf, s, eta, n_eta, n_s)

    dim = latent.shape[-1]
    he, hs = n_eta // patch, n_s // patch
    x = latent.reshape(he, patch, hs, patch, dim).transpose(0, 2, 1, 3, 4).reshape(he * hs, -1)
    x = linear(x, w["patch_embed.weight"], w["patch_embed.bias"]) + w["pos"][0]
    for i in range(cfg["n_blocks"]):
        x = _block(w, f"blocks.{i}", x, c, n_heads)
    x = linear(layer_norm(x, w["norm.weight"], w["norm.bias"]), w["unpatch.weight"], w["unpatch.bias"])
    latent = x.reshape(he, hs, patch, patch, dim).transpose(0, 2, 1, 3, 4).reshape(n_eta * n_s, dim)

    h = _decode(w, latent, pf, s, eta, n_eta, n_s)
    raw_out = run_mlp(w, "head", h)

    m_inf = float(case[0, 2])
    mach = np.maximum(m_inf * (1.0 + raw_out[:, 0]), 0.0)
    cp = raw_out[:, 1]
    pressure = 1.0 + 0.5 * GAMMA * m_inf**2 * cp
    t_total = 1.0 + 0.5 * (GAMMA - 1.0) * m_inf**2
    temperature = t_total / (1.0 + 0.5 * (GAMMA - 1.0) * mach**2) * (1.0 + raw_out[:, 2])
    return np.stack([mach, cp, pressure, temperature], axis=-1)[None]
