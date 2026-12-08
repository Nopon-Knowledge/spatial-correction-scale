"""Alternative E7 teachers with an explicit same-pass preliminary/final interface."""

import torch
from torch import nn
from torch.nn import functional as F

from .model import Photometric, Restoration, conv, resize


class ChannelAttentionBlock(nn.Module):
    """Restormer-style transposed channel attention and gated depthwise feed-forward."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv = nn.Sequential(
            conv(width, 3 * width, 1), conv(3 * width, 3 * width, groups=3 * width)
        )
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.merge = conv(width, width, 1)
        expanded = int(2.66 * width)
        self.expand = nn.Sequential(
            conv(width, 2 * expanded, 1),
            conv(2 * expanded, 2 * expanded, groups=2 * expanded),
        )
        self.reduce = conv(expanded, width, 1)

    @staticmethod
    def norm(x, layer):
        return layer(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = (
            self.qkv(self.norm(x, self.norm1))
            .reshape(b, 3, self.heads, c // self.heads, h * w)
            .unbind(1)
        )
        attention = (
            F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-1, -2)
        ) * self.temperature
        x = x + self.merge((attention.softmax(-1) @ v).reshape(b, c, h, w))
        gate, features = self.expand(self.norm(x, self.norm2)).chunk(2, dim=1)
        return x + self.reduce(F.gelu(gate) * features)


class Prompt(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.select = nn.Linear(width, 5)
        self.bank = nn.Parameter(torch.randn(5, width, 8, 8) * 0.02)
        self.merge = conv(2 * width, width)

    def forward(self, x):
        weights = self.select(x.mean((2, 3))).softmax(1)
        prompt = torch.einsum("bk,kchw->bchw", weights, self.bank)
        return self.merge(torch.cat((x, resize(prompt, x.shape[-2:])), 1))


class TransformerTeacher(nn.Module):
    def __init__(self, variant, width=32, blocks=2):
        super().__init__()
        widths = [width * 2**i for i in range(4)]
        self.stem = conv(3, width)

        def level(i):
            return nn.Sequential(
                *(ChannelAttentionBlock(widths[i], 2**i) for _ in range(blocks))
            )

        self.enc = nn.ModuleList(level(i) for i in range(4))
        self.dec = nn.ModuleList(level(i) for i in range(3))
        self.down = nn.ModuleList(
            conv(widths[i], widths[i + 1], stride=2) for i in range(3)
        )
        self.merge = nn.ModuleList(
            conv(widths[i + 1] + widths[i], widths[i], 1) for i in range(3)
        )
        self.prompts = nn.ModuleList(
            Prompt(w) if variant == "PromptIR" else nn.Identity() for w in widths[:-1]
        )
        self.tail = conv(width, 3)
        self.correction = Photometric()

    def preliminary(self, x):
        features = []
        h = self.stem(x)
        for i, level in enumerate(self.enc):
            h = level(h)
            if i < 3:
                features.append(h)
                h = self.down[i](h)
        for i in (2, 1, 0):
            skip = features[i]
            h = self.merge[i](torch.cat((resize(h, skip.shape[-2:]), skip), 1))
            h = self.dec[i](self.prompts[i](h))
        return x + self.tail(h), h

    def forward(self, x):
        y0, feat = self.preliminary(x)
        return y0, self.correction(x, y0), feat


class LocalLUT(nn.Module):
    """4x4 spatial lattice of 4^3 RGB tables, interpolated in position and color."""

    def __init__(self):
        super().__init__()
        self.predict = nn.Sequential(
            conv(6, 32), nn.LeakyReLU(0.1), conv(32, 3 * 64, 1)
        )
        nn.init.zeros_(self.predict[-1].weight)
        nn.init.zeros_(self.predict[-1].bias)

    def forward(self, x, y0):
        features = F.adaptive_avg_pool2d(torch.cat((x, y0), 1), (4, 4))
        table = self.predict(features)
        # Gather eight color corners at each of four spatial neighbors. This
        # avoids materializing a 192-channel, full-resolution table per image.
        b, _, h, w = x.shape
        table = table.reshape(b, 3, 64, 16).flatten(2)
        sx = torch.linspace(0, 3, w, device=x.device, dtype=x.dtype)[None, :].expand(
            h, w
        )
        sy = torch.linspace(0, 3, h, device=x.device, dtype=x.dtype)[:, None].expand(
            h, w
        )
        ix, iy = sx.long().clamp_max(2), sy.long().clamp_max(2)
        ux, uy = sx - ix, sy - iy
        pos = y0 * 3
        lo = pos.floor().long().clamp(0, 2)
        frac = pos - lo
        out = torch.zeros_like(y0)
        for dr in (0, 1):
            for dg in (0, 1):
                for db in (0, 1):
                    offsets = lo.new_tensor((dr, dg, db)).view(1, 3, 1, 1)
                    r, g, blue = (lo + offsets).unbind(1)
                    cell = (16 * r + 4 * g + blue) * 16
                    weight = torch.where(offsets.bool(), frac, 1 - frac).prod(1)
                    for dy, wy in ((0, 1 - uy), (1, uy)):
                        for dx, wx in ((0, 1 - ux), (1, ux)):
                            idx = (
                                (cell + 4 * (iy + dy) + ix + dx)
                                .reshape(b, 1, -1)
                                .expand(-1, 3, -1)
                            )
                            out = (
                                out
                                + table.gather(2, idx).reshape_as(y0)
                                * (weight * wy * wx)[:, None]
                            )
        return y0 + out


def make_teacher(spec):
    variant = spec["variant"]
    if variant in ("Restormer", "PromptIR"):
        return TransformerTeacher(**spec)
    if variant == "LocalLUT":
        model = Restoration(**{**spec, "variant": "B2"})
        model.correction = LocalLUT()
        return model
    return Restoration(**spec)
