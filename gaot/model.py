"""GAOT: a geometry-aware operator transformer for the airfoil field surrogate.

Follows the GAOT template - MAGNO encoder -> vision-transformer processor -> MAGNO
decoder - with one adaptation the domain forces.  The mesh spans +-85 chords while all
the physics lives within about two chords of the airfoil, so a Cartesian latent grid
would spend essentially all of its resolution on empty far field.  Instead the latent
grid is laid out in **body-fitted coordinates** ``(s, eta)``: wrap position around the
surface, and normalised log wall distance.  The UniFoil O-grid is uniform in
``log10(d)`` at 0.0997 decades/ring, so that latent grid is a clean coarsening of the
CFD mesh itself.

The heads exploit two exact/near-exact relations measured in the data, which turn four
scored fields into three predictions:

* ``Cp = (P - 1) / (0.5 * gamma * M_inf^2)`` holds to machine precision, so pressure and
  Cp are one head.  Tying them also guarantees the two predictions stay consistent.
* Total temperature is conserved, so ``T = T_t / (1 + (gamma-1)/2 * M^2)`` is already
  good to ~1% and only needs a small learned correction.

At initialisation every head outputs zero, which makes the untrained model exactly the
freestream-constant predictor - a sane starting point rather than noise.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

GAMMA = 1.4


# ---------------------------------------------------------------------------------
# small pieces
# ---------------------------------------------------------------------------------
def mlp(*dims: int, act=nn.GELU) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


class FourierFeatures(nn.Module):
    """Fixed sin/cos bank; periodic in ``s`` so the wrap direction closes seamlessly.

    Handoff 7.1: raw coordinates alone leave the network spectrally biased and blur the
    shock, so the positional input carries explicit high frequencies.
    """

    def __init__(self, n_periodic: int = 8, n_radial: int = 6):
        super().__init__()
        self.register_buffer("ks", torch.arange(1, n_periodic + 1).float())
        self.register_buffer("kr", 2.0 ** torch.arange(n_radial).float())
        self.out_dim = 2 * n_periodic + 2 * n_radial

    def forward(self, s: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        a = 2 * math.pi * s[..., None] * self.ks
        b = math.pi * eta[..., None] * self.kr
        return torch.cat([a.sin(), a.cos(), b.sin(), b.cos()], dim=-1)


class AdaLNBlock(nn.Module):
    """Pre-norm transformer block with adaLN-Zero conditioning (DiT style).

    The flight condition and the shape code enter here rather than as extra tokens, so
    every latent token is modulated by the case without spending attention on it.
    """

    def __init__(self, dim: int, heads: int, d_cond: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = mlp(dim, int(dim * mlp_ratio), dim)
        self.ada = nn.Linear(d_cond, 6 * dim)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        sa, ba, ga, sm, bm, gm = self.ada(c)[:, None, :].chunk(6, dim=-1)
        h = self.norm1(x) * (1 + sa) + ba
        x = x + ga * self.attn(h, h, h, need_weights=False)[0]
        h = self.norm2(x) * (1 + sm) + bm
        return x + gm * self.mlp(h)


# ---------------------------------------------------------------------------------
# conditioning
# ---------------------------------------------------------------------------------
class ConditionEncoder(nn.Module):
    """Flight condition + geometry -> one conditioning vector.

    Geometry reaches the model through **two** channels.  The primary one is the surface
    polyline recovered from ``coords``, encoded by a periodic 1-D CNN: it is exact and
    means the same thing for both regimes.  The 30-d modal code is auxiliary, and goes
    through the handoff's per-regime adapters because slot *i* denotes different modes
    for FT (14 coefficients) and NLF (30).  The code embedding is dropped at random
    during training so the model never depends on it - which is what makes mirror
    augmentation legal, since a mirrored airfoil has no computable modal code.
    """

    def __init__(self, d_cond: int = 256, code_dropout: float = 0.25):
        super().__init__()
        self.code_dropout = code_dropout
        ch = 64
        self.shape_cnn = nn.Sequential(
            nn.Conv1d(2, ch, 5, padding=2, padding_mode="circular"),
            nn.GELU(),
            nn.Conv1d(ch, ch, 5, stride=2, padding=2, padding_mode="circular"),
            nn.GELU(),
            nn.Conv1d(ch, ch, 5, stride=2, padding=2, padding_mode="circular"),
            nn.GELU(),
            nn.Conv1d(ch, ch, 5, stride=2, padding=2, padding_mode="circular"),
        )
        self.shape_proj = mlp(2 * ch, d_cond, d_cond)
        self.enc_ft = nn.Linear(14, d_cond)
        self.enc_nlf = nn.Linear(30, d_cond)
        self.case_proj = mlp(8, d_cond, d_cond)
        self.merge = mlp(3 * d_cond, d_cond, d_cond)

    def forward(
        self,
        case: torch.Tensor,
        code: torch.Tensor,
        surf: torch.Tensor,
        code_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``case`` (B, 8), ``code`` (B, 30) standardised, ``surf`` (B, 256, 2).

        ``code_mask`` (B, 1) marks samples that *have* a modal code.  Geometries pulled
        from the wider UniFoil release have none published, and feeding them a zero vector
        would not mean "no code" - it would mean "the mean airfoil", a specific and wrong
        claim.  Zeroing the embedding is the same operation dropout already performs, so
        those samples are in-distribution rather than misleading.
        """
        h = self.shape_cnn(surf.transpose(1, 2))
        e_shape = self.shape_proj(torch.cat([h.mean(-1), h.amax(-1)], dim=-1))

        is_ft = case[:, :1]
        e_code = is_ft * self.enc_ft(code[:, :14]) + (1 - is_ft) * self.enc_nlf(code)
        if code_mask is not None:
            e_code = e_code * code_mask.to(e_code.dtype)
        if self.training and self.code_dropout > 0:
            keep = (torch.rand_like(is_ft) > self.code_dropout).float()
            e_code = e_code * keep

        return self.merge(torch.cat([self.case_proj(case), e_shape, e_code], dim=-1))


# ---------------------------------------------------------------------------------
# MAGNO encode / decode against a body-fitted latent grid
# ---------------------------------------------------------------------------------
class MagnoEncoder(nn.Module):
    """Attentional, multiscale point -> latent-grid aggregation.

    Each latent cell softmax-pools the points that fall inside it, with the logit driven
    by where the point sits within the cell (GAOT's attentional GNO plus its geometry
    embeddings).  Pooling is repeated on a half-resolution grid and upsampled back, which
    is the multiscale part: it gives cells that would otherwise be empty - far out in the
    wake, where the mesh is sparse - something to see.
    """

    def __init__(self, d_in: int, dim: int, n_eta: int, n_s: int):
        super().__init__()
        self.n_eta, self.n_s = n_eta, n_s
        self.value = mlp(d_in + 2, dim, dim)
        self.logit = mlp(d_in + 2, dim // 2, 1)
        self.base = nn.Parameter(torch.zeros(n_eta * n_s, dim))
        nn.init.trunc_normal_(self.base, std=0.02)
        self.fuse = mlp(2 * dim, dim, dim)

    def _pool(self, feat, logit, cell, n_cells, B):
        """Softmax-weighted scatter of ``feat`` into ``n_cells`` bins."""
        # accumulate in fp32: a latent cell can pool hundreds of points, and bf16 sums
        # lose the tail of that distribution
        w = logit.clamp(-8.0, 8.0).exp().float()
        feat = feat.float()
        idx = (torch.arange(B, device=cell.device)[:, None] * n_cells + cell).reshape(-1)
        num = torch.zeros(B * n_cells, feat.shape[-1], dtype=feat.dtype, device=feat.device)
        den = torch.zeros(B * n_cells, 1, dtype=feat.dtype, device=feat.device)
        num.index_add_(0, idx, (feat * w).reshape(-1, feat.shape[-1]))
        den.index_add_(0, idx, w.reshape(-1, 1))
        return (num / den.clamp_min(1e-6)).view(B, n_cells, -1)

    def forward(self, pf: torch.Tensor, s: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        B = pf.shape[0]
        out = []
        for div in (1, 2):  # multiscale: full and half resolution
            ne, ns = self.n_eta // div, self.n_s // div
            fe = (eta.clamp(0, 1 - 1e-6) * ne).floor().long().clamp(0, ne - 1)
            fs = (s % 1.0 * ns).floor().long().clamp(0, ns - 1)
            # position within the cell - the "where am I inside this bin" edge feature
            rel = torch.stack(
                [eta.clamp(0, 1 - 1e-6) * ne - fe, (s % 1.0) * ns - fs], dim=-1
            )
            h = torch.cat([pf, rel], dim=-1)
            pooled = self._pool(self.value(h), self.logit(h), fe * ns + fs, ne * ns, B)
            grid = pooled.view(B, ne, ns, -1).permute(0, 3, 1, 2)
            if div != 1:
                grid = F.interpolate(grid, size=(self.n_eta, self.n_s), mode="bilinear")
            out.append(grid.permute(0, 2, 3, 1).reshape(B, self.n_eta * self.n_s, -1))
        return self.fuse(torch.cat(out, dim=-1)) + self.base


class MagnoDecoder(nn.Module):
    """Latent grid -> query points by attention over a local 3x3 stencil.

    Local by construction (handoff 7.4): a query never sees the whole latent grid, so a
    single global bottleneck cannot smear the shock across the domain.  The wrap axis
    wraps and the radial axis clamps, matching the O-grid topology.
    """

    def __init__(self, d_point: int, dim: int, n_eta: int, n_s: int):
        super().__init__()
        self.n_eta, self.n_s = n_eta, n_s
        self.logit = mlp(d_point + 2, dim // 2, 1)
        self.out = mlp(dim + d_point, dim, dim)

    def forward(self, latent, pf, s, eta):
        B, N = pf.shape[0], pf.shape[1]
        grid = latent.view(B, self.n_eta, self.n_s, -1)
        u = (s % 1.0) * self.n_s - 0.5
        v = eta.clamp(0, 1 - 1e-6) * self.n_eta - 0.5
        iu, iv = u.floor(), v.floor()

        vals, logits = [], []
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                cu = ((iu + du) % self.n_s).long()
                cv = (iv + dv).clamp(0, self.n_eta - 1).long()
                idx = (cv * self.n_s + cu).reshape(B, N, 1).expand(-1, -1, grid.shape[-1])
                vals.append(torch.gather(latent, 1, idx))
                rel = torch.stack([u - (iu + du), v - (iv + dv)], dim=-1)
                logits.append(self.logit(torch.cat([pf, rel], dim=-1)))
        w = torch.softmax(torch.cat(logits, dim=-1), dim=-1)  # (B, N, 9)
        agg = (torch.stack(vals, dim=-2) * w[..., None]).sum(-2)
        return self.out(torch.cat([agg, pf], dim=-1))


# ---------------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------------
class GAOT(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        n_blocks: int = 8,
        n_heads: int = 8,
        n_eta: int = 24,
        n_s: int = 96,
        patch: int = 2,
        d_cond: int = 256,
        code_dropout: float = 0.25,
    ):
        super().__init__()
        self.n_eta, self.n_s, self.patch = n_eta, n_s, patch
        assert n_eta % patch == 0 and n_s % patch == 0

        self.fourier = FourierFeatures()
        # eta, s, s_arc, log1p(curv), squashed x/y, normal x/y  + Fourier bank
        d_point_in = 8 + self.fourier.out_dim
        self.point_embed = mlp(d_point_in, dim, dim)

        self.cond = ConditionEncoder(d_cond, code_dropout)
        self.encoder = MagnoEncoder(dim, dim, n_eta, n_s)

        self.patch_embed = nn.Linear(dim * patch * patch, dim)
        self.pos = nn.Parameter(torch.zeros(1, (n_eta // patch) * (n_s // patch), dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(AdaLNBlock(dim, n_heads, d_cond) for _ in range(n_blocks))
        self.norm = nn.LayerNorm(dim)
        self.unpatch = nn.Linear(dim, dim * patch * patch)

        self.decoder = MagnoDecoder(dim, dim, n_eta, n_s)
        self.head = mlp(dim, dim, 3)
        nn.init.zeros_(self.head[-1].weight)  # start as the freestream predictor
        nn.init.zeros_(self.head[-1].bias)

    # -- feature assembly ---------------------------------------------------------
    def point_features(self, coords: torch.Tensor, bf: torch.Tensor) -> torch.Tensor:
        """``coords`` (B, N, 2), ``bf`` (B, N, 4) = eta, s, s_arc, log1p(curvature)."""
        eta, s = bf[..., 0], bf[..., 1]
        # the domain reaches +-85 chords; squash so the far field does not dominate scale
        xy = torch.sign(coords) * torch.log1p(coords.abs())
        two_pi_s = 2 * math.pi * s
        normal = torch.stack([two_pi_s.cos(), two_pi_s.sin()], dim=-1)  # cheap wrap frame
        raw = torch.cat([bf, xy, normal], dim=-1)
        return self.point_embed(torch.cat([raw, self.fourier(s, eta)], dim=-1))

    def forward(self, coords, bf, case, code, surf, code_mask=None):
        """Returns ``(B, N, 4)`` = Mach, Cp, Pressure, Temperature."""
        eta, s = bf[..., 0], bf[..., 1]
        pf = self.point_features(coords, bf)
        c = self.cond(case, code, surf, code_mask)

        latent = self.encoder(pf, s, eta)

        # patchify -> transformer -> unpatchify
        B, dim = latent.shape[0], latent.shape[-1]
        p, he, hs = self.patch, self.n_eta // self.patch, self.n_s // self.patch
        x = latent.view(B, he, p, hs, p, dim).permute(0, 1, 3, 2, 4, 5).reshape(B, he * hs, -1)
        x = self.patch_embed(x) + self.pos
        for blk in self.blocks:
            x = blk(x, c)
        x = self.unpatch(self.norm(x))
        latent = (
            x.view(B, he, hs, p, p, dim)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(B, self.n_eta * self.n_s, dim)
        )

        h = self.decoder(latent, pf, s, eta)
        return self.assemble(self.head(h), case)

    @staticmethod
    def assemble(raw: torch.Tensor, case: torch.Tensor) -> torch.Tensor:
        """Physics-tied output: 3 predictions -> the 4 scored fields.

        ``case[:, 2]`` is the *raw* freestream Mach (the standardised copy lives in
        ``case[:, 3]``); see :func:`gaot.data.case_features`.
        """
        m_inf = case[:, 2:3]
        mach = (m_inf * (1.0 + raw[..., 0])).clamp_min(0.0)
        cp = raw[..., 1]
        pressure = 1.0 + 0.5 * GAMMA * m_inf**2 * cp
        t_total = 1.0 + 0.5 * (GAMMA - 1.0) * m_inf**2
        temperature = t_total / (1.0 + 0.5 * (GAMMA - 1.0) * mach**2) * (1.0 + raw[..., 2])
        return torch.stack([mach, cp, pressure, temperature], dim=-1)
