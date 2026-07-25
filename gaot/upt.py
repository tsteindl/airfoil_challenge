"""UPT: Universal Physics Transformer variant of the surrogate.

Same encode -> process -> decode template as :mod:`gaot.model`, and deliberately the same
conditioning, featurisation and physics-tied heads, so a run of this against GAOT isolates
*one* variable: what the latent representation is.

============  ==========================================  =====================================
              GAOT                                        UPT
============  ==========================================  =====================================
latent        a regular grid in body-fitted ``(s, eta)``   an **unordered set** of N tokens
encode        multiscale scatter-pool into grid cells      perceiver cross-attention from
                                                           learned queries to the point cloud
process       ViT over the grid (spatially structured)     plain transformer over the token set
decode        local 3x3 stencil around the query           **global** cross-attention to all
                                                           latent tokens
============  ==========================================  =====================================

The trade is locality against freedom.  GAOT's latent is pinned to physical space, so a
query only ever reads its own neighbourhood - good for keeping a shock sharp, but the
resolution is fixed by the grid.  UPT's latent is unanchored and every query sees all of
it, which lets the model allocate capacity wherever the physics is hard rather than where
the grid happens to be fine, at the risk of smearing fronts through a global bottleneck.

**Supernodes are deliberately omitted.**  UPT's hierarchical supernode pooling exists to
make encoding tractable at 10^6-10^8 mesh points; at ~25 k points the perceiver can attend
to the cloud directly, and inserting a supernode stage would add approximation error to buy
compute we do not need.  This is the same reasoning the handoff applied to AB-UPT's
scaling machinery (section 5): do not invoke it when it is dormant at our size.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from gaot.model import GAMMA, AdaLNBlock, ConditionEncoder, FourierFeatures, GAOT, mlp


class PerceiverPool(nn.Module):
    """Encode a point cloud into a fixed-size set of latent tokens.

    A learned query set cross-attends to the points, so the latent size is decoupled from
    the input resolution entirely - the defining property of the UPT family.  Softmax
    normalisation makes the pooled value an average rather than a sum, so a run that
    trains on subsampled points and infers on the full field stays consistent.
    """

    def __init__(self, dim: int, heads: int, n_latent: int):
        super().__init__()
        self.tokens = nn.Parameter(torch.zeros(1, n_latent, dim))
        nn.init.trunc_normal_(self.tokens, std=0.02)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = mlp(dim, 4 * dim, dim)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        q = self.tokens.expand(points.shape[0], -1, -1)
        kv = self.norm_kv(points)
        x = q + self.attn(self.norm_q(q), kv, kv, need_weights=False)[0]
        return x + self.mlp(self.norm_mlp(x))


class PerceiverDecode(nn.Module):
    """Read the latent set back out at arbitrary query points.

    Every query attends to every latent token.  Unlike GAOT's local stencil this imposes
    no locality at all, which is the property under test.
    """

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = mlp(dim, 4 * dim, dim)

    def forward(self, queries: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        kv = self.norm_kv(latent)
        x = queries + self.attn(self.norm_q(queries), kv, kv, need_weights=False)[0]
        return x + self.mlp(self.norm_mlp(x))


class UPT(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        n_blocks: int = 10,
        n_heads: int = 8,
        n_latent: int = 256,
        d_cond: int = 256,
        code_dropout: float = 0.25,
    ):
        super().__init__()
        self.fourier = FourierFeatures()
        # eta, s, s_arc, log1p(curv), squashed x/y, wrap frame + Fourier bank.
        # Duplicated from GAOT rather than factored into a shared module: refactoring
        # model.py would rename its state_dict keys and orphan the trained checkpoint.
        self.point_embed = mlp(8 + self.fourier.out_dim, dim, dim)

        self.cond = ConditionEncoder(d_cond, code_dropout)
        self.encoder = PerceiverPool(dim, n_heads, n_latent)
        self.pos = nn.Parameter(torch.zeros(1, n_latent, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

        self.blocks = nn.ModuleList(AdaLNBlock(dim, n_heads, d_cond) for _ in range(n_blocks))
        self.norm = nn.LayerNorm(dim)

        self.cond_to_query = nn.Linear(d_cond, dim)
        self.decoder = PerceiverDecode(dim, n_heads)
        self.head = mlp(dim, dim, 3)
        nn.init.zeros_(self.head[-1].weight)  # start as the freestream predictor
        nn.init.zeros_(self.head[-1].bias)

    def point_features(self, coords: torch.Tensor, bf: torch.Tensor) -> torch.Tensor:
        eta, s = bf[..., 0], bf[..., 1]
        xy = torch.sign(coords) * torch.log1p(coords.abs())
        two_pi_s = 2 * math.pi * s
        frame = torch.stack([two_pi_s.cos(), two_pi_s.sin()], dim=-1)
        raw = torch.cat([bf, xy, frame], dim=-1)
        return self.point_embed(torch.cat([raw, self.fourier(s, eta)], dim=-1))

    def forward(self, coords, bf, case, code, surf, code_mask=None):
        """Returns ``(B, N, 4)`` = Mach, Cp, Pressure, Temperature."""
        pf = self.point_features(coords, bf)
        c = self.cond(case, code, surf, code_mask)

        z = self.encoder(pf) + self.pos
        for blk in self.blocks:
            z = blk(z, c)
        z = self.norm(z)

        # the queries carry the condition too, so the decoder is not relying on the
        # latent set alone to have preserved it
        q = pf + self.cond_to_query(c)[:, None, :]
        h = self.decoder(q, z)
        return GAOT.assemble(self.head(h), case)
