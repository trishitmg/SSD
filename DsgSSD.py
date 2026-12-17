import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _pad(t: torch.Tensor, R: int) -> torch.Tensor:
    return F.pad(t, (R, R, R, R), mode="circular")


def _window(t: torch.Tensor, dx: int, dy: int, R: int, H: int, W: int) -> torch.Tensor:
    return t[..., R + dx: R + dx + H, R + dy: R + dy + W]


class ResBlock(nn.Module):

    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.act(self.conv1(x)))


class FeatureExtractor(nn.Module):
    """Bias-free U-Net with additive skips. The noise-level map is concatenated
    to the input; inputs of any size are reflect-padded to a multiple of
    2 ** (len(nc) - 1) and the output is cropped back."""

    def __init__(self, in_ch: int, feat_ch: int, nc: Sequence[int], nb: int):
        super().__init__()
        n_scales = len(nc) - 1
        self.size_divisor = 2 ** n_scales

        self.head = nn.Conv2d(in_ch + 1, nc[0], kernel_size=3, padding=1, bias=False)
        self.enc_blocks = nn.ModuleList([
            nn.Sequential(*[ResBlock(nc[i]) for _ in range(nb)])
            for i in range(n_scales)
        ])
        self.downs = nn.ModuleList([
            nn.Conv2d(nc[i], nc[i + 1], kernel_size=2, stride=2, bias=False)
            for i in range(n_scales)
        ])
        self.bottleneck = nn.Sequential(*[ResBlock(nc[-1]) for _ in range(nb)])
        self.ups = nn.ModuleList([
            nn.ConvTranspose2d(nc[i + 1], nc[i], kernel_size=2, stride=2, bias=False)
            for i in reversed(range(n_scales))
        ])
        self.dec_blocks = nn.ModuleList([
            nn.Sequential(*[ResBlock(nc[i]) for _ in range(nb)])
            for i in reversed(range(n_scales))
        ])
        self.tail = nn.Conv2d(nc[0], feat_ch, kernel_size=3, padding=1, bias=False)

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        x = torch.cat([x, sigma.expand(B, 1, H, W)], dim=1)
        d = self.size_divisor
        x = F.pad(x, (0, (-W) % d, 0, (-H) % d), mode="reflect")

        h = self.head(x)
        skips: List[torch.Tensor] = []
        for enc, down in zip(self.enc_blocks, self.downs):
            h = enc(h)
            skips.append(h)
            h = down(h)
        h = self.bottleneck(h)
        for up, dec, skip in zip(self.ups, self.dec_blocks, reversed(skips)):
            h = dec(up(h) + skip)
        return self.tail(h)[..., :H, :W]


class AttentionHead(nn.Module):
    """Multi-head windowed attention over the half-plane of shifts.

    Scores are QK-normalised dot products; a single softmax is taken jointly
    over all half-plane shifts, independently per head and pixel.
    """

    def __init__(self, feat_ch: int, qk_ch: int, n_heads: int):
        super().__init__()
        self.qk_ch = qk_ch
        self.n_heads = n_heads
        self.q_proj = nn.Conv2d(feat_ch, qk_ch * n_heads, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(feat_ch, qk_ch * n_heads, kernel_size=1, bias=False)
        self.q_norm = nn.LayerNorm(qk_ch)
        self.k_norm = nn.LayerNorm(qk_ch)
        self.qk_scale = 1.0 / math.sqrt(qk_ch)

    def _project(self, feat: torch.Tensor, proj: nn.Module, norm: nn.Module) -> torch.Tensor:
        B, _, H, W = feat.shape
        t = proj(feat).view(B, self.n_heads, self.qk_ch, H, W)
        return norm(t.movedim(2, -1)).movedim(-1, 2)

    def forward(
        self,
        phi: torch.Tensor,
        padded_phi: torch.Tensor,
        shifts: Sequence[Tuple[int, int, bool]],
        R: int,
    ) -> torch.Tensor:
        """Returns softmax weights of shape (B, S, n_heads, H, W)."""
        H, W = phi.shape[-2:]
        q = self._project(phi, self.q_proj, self.q_norm)
        k = self._project(padded_phi, self.k_proj, self.k_norm)
        logits = torch.stack([
            (q * _window(k, dx, dy, R, H, W)).sum(dim=2) * self.qk_scale
            for (dx, dy, _) in shifts
        ], dim=1)
        return F.softmax(logits, dim=1)


class DsgCache:
    """Guide-only part of the DSG-NLM operator for a fixed guide: forward edges
    of S = D^{-1/2} K D^{-1/2}, r = S e and alpha = max r."""

    __slots__ = ("s_fwd", "box", "r", "alpha")

    def __init__(self, s_fwd, box, r, alpha):
        self.s_fwd, self.box, self.r, self.alpha = s_fwd, box, r, alpha


class DsgSSD(nn.Module):
    """Doubly stochastic learned kernel denoiser with DSG normalisation.

    For a guide z, attention weights w_d(i) >= 0 are predicted only for a
    half-plane of shifts d; the reverse edge i+d -> i reuses the same weight, so
    the raw kernel K is symmetric. With D = K e, S = D^{-1/2} K D^{-1/2},
    r = S e and alpha = max r (per image and channel),

        W x = (S x + (alpha - r) * x) / alpha

    is symmetric, non-negative and satisfies W e = e, hence ||W||_2 = 1.
    Edges leaving the image are removed (no periodic wrap-around).

    forward(x, guide, sig) -> (W x, D if return_D else None).
    For a fixed guide, build_cache runs the network once and
    forward_cached(x, cache) applies the same W with shift-and-add only.
    """

    def __init__(
        self,
        in_channels: int = 3,
        window_rad: int = 5,
        feat_ch: int = 192,
        drunet_nc: Sequence[int] = (64, 128, 256, 384),
        drunet_nb: int = 2,
        qk_ch: int = 96,
        n_heads: int = 8,
    ):
        super().__init__()
        self.window_rad = window_rad
        R = window_rad
        self.shifts: List[Tuple[int, int, bool]] = (
            [(dx, dy, True) for dx in range(-R, R + 1) for dy in range(1, R + 1)]
            + [(dx, 0, dx != 0) for dx in range(0, R + 1)]
        )

        self.feature_extractor = FeatureExtractor(in_channels, feat_ch, drunet_nc, drunet_nb)
        self.layer_norm = nn.LayerNorm(feat_ch)
        self.attn_head = AttentionHead(feat_ch, qk_ch, n_heads)
        # Non-negative (softplus) head-to-channel mixing, initialised to 1/n_heads.
        self.raw_head_mix = nn.Parameter(
            torch.full((in_channels, n_heads), math.log(math.expm1(1.0 / n_heads))))

    @staticmethod
    def _sigma_map(sig, ref: torch.Tensor) -> torch.Tensor:
        if sig is None:
            raise ValueError("The model is noise-level conditioned; sig must be provided.")
        if not torch.is_tensor(sig):
            return ref.new_full((ref.size(0), 1, 1, 1), float(sig))
        return sig.to(ref).reshape(-1, 1, 1, 1).expand(ref.size(0), 1, 1, 1)

    def _forward_edges(self, guide: torch.Tensor, sig):
        """Head-mixed half-plane edges w_d (edges leaving the image zeroed) and
        the zero-padded validity box."""
        _, C, H, W = guide.shape
        R = self.window_rad
        sig = self._sigma_map(sig, guide)
        phi = self.feature_extractor(guide, sig)
        phi = self.layer_norm(phi.movedim(1, -1)).movedim(-1, 1)
        attn = self.attn_head(phi, _pad(phi, R), self.shifts, R)
        head_mix = F.softplus(self.raw_head_mix)
        box = F.pad(torch.ones_like(guide), (R, R, R, R))
        w_fwd = [torch.einsum("ch,bhij->bcij", head_mix, attn[:, i]).contiguous()
                 * _window(box, dx, dy, R, H, W)
                 for i, (dx, dy, _) in enumerate(self.shifts)]
        return w_fwd, box

    def _accumulate(self, x: Optional[torch.Tensor], w_fwd, box, scale=None):
        """(K x, K e) for the symmetric kernel with forward edges w_fwd; x=None
        returns (None, K e). The reverse edge is the forward one shifted back,
        and [w, w * x] is shifted once for both. With scale=a every edge is
        rescaled to a_i w_d(i) a_{i+d} on the fly, giving (S x, S e) for
        S = Diag(a) K Diag(a) in the same pass."""
        R = self.window_rad
        C, H, W = box.size(1), box.size(2) - 2 * R, box.size(3) - 2 * R
        padded_x = None if x is None else _pad(x, R)
        Kx = None if x is None else torch.zeros_like(x)
        degree = torch.zeros_like(w_fwd[0])
        padded_scale = None if scale is None else _pad(scale, R)
        for w, (dx, dy, has_inv) in zip(w_fwd, self.shifts):
            if scale is not None:
                w = (w * scale) * _window(padded_scale, dx, dy, R, H, W)
            if x is not None:
                Kx = Kx + w * _window(padded_x, dx, dy, R, H, W)
            degree = degree + w
            if not has_inv:
                continue
            mask = _window(box, -dx, -dy, R, H, W)
            pair = w if x is None else torch.cat((w, w * x), dim=1)
            pair = _window(_pad(pair, R), -dx, -dy, R, H, W)
            if x is not None:
                Kx = Kx + pair[:, C:] * mask
            degree = degree + pair[:, :C] * mask
        return Kx, degree

    @staticmethod
    def _inv_sqrt(D: torch.Tensor) -> torch.Tensor:
        return D.clamp_min(torch.finfo(D.dtype).tiny).rsqrt()

    def forward(self, x, guide=None, sig=None, return_D: bool = False):
        guide = x if guide is None else guide
        if guide.shape != x.shape:
            raise ValueError(
                f"guide shape {tuple(guide.shape)} must match x shape {tuple(x.shape)}.")
        w_fwd, box = self._forward_edges(guide, sig)
        _, D = self._accumulate(None, w_fwd, box)
        Sx, r = self._accumulate(x, w_fwd, box, scale=self._inv_sqrt(D))
        alpha = torch.amax(r, dim=[2, 3], keepdim=True)
        return (Sx + (alpha - r) * x) / alpha, (D if return_D else None)

    def build_cache(self, guide, sig) -> DsgCache:
        R = self.window_rad
        H, W = guide.shape[-2:]
        w_fwd, box = self._forward_edges(guide, sig)
        _, D = self._accumulate(None, w_fwd, box)
        a = self._inv_sqrt(D)
        padded_a = _pad(a, R)
        s_fwd = [(w * a) * _window(padded_a, dx, dy, R, H, W)
                 for w, (dx, dy, _) in zip(w_fwd, self.shifts)]
        _, r = self._accumulate(None, s_fwd, box)
        return DsgCache(s_fwd, box, r, torch.amax(r, dim=[2, 3], keepdim=True))

    def forward_cached(self, x, cache: DsgCache) -> torch.Tensor:
        Sx, _ = self._accumulate(x, cache.s_fwd, cache.box)
        return (Sx + (cache.alpha - cache.r) * x) / cache.alpha
