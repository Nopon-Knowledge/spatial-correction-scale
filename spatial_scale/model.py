"""AirNet-style CBDE/DGRN and the residual-state and photometric modules."""

from copy import deepcopy
from math import ceil

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import deform_conv2d


def conv(a, b, size=3, **kwargs):
    return nn.Conv2d(a, b, size, padding=size // 2, **kwargs)


def act():
    return nn.LeakyReLU(0.1)


def resize(x, shape):
    return F.interpolate(x, size=shape, mode="bilinear", align_corners=False)


class EncoderBlock(nn.Module):
    def __init__(self, a, b, stride):
        super().__init__()
        self.main = nn.Sequential(
            conv(a, b, stride=stride, bias=False),
            nn.BatchNorm2d(b),
            act(),
            conv(b, b, bias=False),
            nn.BatchNorm2d(b),
        )
        self.skip = nn.Sequential(
            conv(a, b, 1, stride=stride, bias=False), nn.BatchNorm2d(b)
        )

    def forward(self, x):
        return F.leaky_relu(self.main(x) + self.skip(x), 0.1)


class Encoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.spatial = EncoderBlock(3, width, 1)
        self.global_path = nn.Sequential(
            EncoderBlock(width, 2 * width, 2),
            EncoderBlock(2 * width, 256, 2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.project = nn.Sequential(nn.Linear(256, 256), act(), nn.Linear(256, 256))

    def forward(self, x):
        feat = self.spatial(x)
        z = self.global_path(feat).flatten(1)
        return z, feat


class StateGuidance(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(256, 256), act(), nn.LayerNorm(256))
        self.gates = nn.Linear(256, width)
        self.severity = nn.Linear(256, 1)
        self.maps = nn.ModuleList(
            nn.Sequential(conv(width, 32), act(), conv(32, 1, 1), nn.Sigmoid())
            for _ in (1, 2, 4)
        )
        self.fuse = nn.Sequential(conv(3, width), act(), conv(width, width))
        self.strength = nn.Parameter(torch.zeros(2))

    def forward(self, z, features):
        state = self.state(z)
        gate = self.gates(state).sigmoid()[:, :, None, None]
        h, w = features.shape[-2:]
        local = [
            layer(F.adaptive_avg_pool2d(features, (max(h // s, 1), max(w // s, 1))))
            for s, layer in zip((1, 2, 4), self.maps)
        ]
        fused = self.fuse(torch.cat([resize(m, (h, w)) for m in local], 1))
        a, b = self.strength.tanh()
        return (
            features + a * gate * features + b * fused,
            self.severity(state).sigmoid(),
            local,
        )


class GuidedModulation(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.offset_mask = conv(2 * width, 27)
        nn.init.zeros_(self.offset_mask.weight)
        nn.init.zeros_(self.offset_mask.bias)
        self.kernel = conv(width, width, bias=False)
        self.gamma, self.beta = (
            nn.Sequential(
                conv(width, width, 1, bias=False),
                act(),
                conv(width, width, 1, bias=False),
            )
            for _ in range(2)
        )

    def forward(self, x, guidance):
        offset, mask = self.offset_mask(torch.cat((x, guidance), 1)).split(
            (18, 9), dim=1
        )
        warped = deform_conv2d(
            x, offset, self.kernel.weight, padding=(1, 1), mask=mask.sigmoid()
        )
        return x + warped + x * self.gamma(guidance) + self.beta(guidance)


class GuidedBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first, self.second = GuidedModulation(width), GuidedModulation(width)
        self.conv1, self.conv2 = conv(width, width), conv(width, width)

    def forward(self, x, g):
        h = F.leaky_relu(self.first(x, g), 0.1)
        h = F.leaky_relu(self.conv1(h), 0.1)
        return x + self.conv2(F.leaky_relu(self.second(h, g), 0.1))


class Reconstruction(nn.Module):
    def __init__(self, width, groups, blocks):
        super().__init__()
        self.stem = conv(3, width)
        self.groups = nn.ModuleList(
            nn.ModuleList(GuidedBlock(width) for _ in range(blocks))
            for _ in range(groups)
        )
        self.tails = nn.ModuleList(conv(width, width) for _ in range(groups))
        self.merge = conv(width, width)
        self.output = conv(width, 3)

    def forward(self, image, g):
        stem = self.stem(image)
        h = stem
        for blocks, tail in zip(self.groups, self.tails):
            shortcut = h
            for block in blocks:
                h = block(h, g)
            h = shortcut + tail(h)
        h = stem + self.merge(h)
        # Pool channels deterministically at the 32-channel deployment interface.
        if h.size(1) % 32 == 0:
            features = h.reshape(h.size(0), 32, -1, *h.shape[-2:]).mean(2)
        else:
            flattened = h.flatten(2).transpose(1, 2)
            pooled = F.adaptive_avg_pool1d(flattened, 32).transpose(1, 2)
            features = pooled.reshape(h.size(0), 32, *h.shape[-2:])
        return self.output(h), features


class Photometric(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(conv(6, 16), act(), conv(16, 16), act())
        self.gain = conv(16, 3, 1)
        self.bias = conv(16, 3, 1)
        for layer in (self.gain, self.bias):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def fields(self, x, y0):
        h, w = x.shape[-2:]
        feat = self.features(
            F.adaptive_avg_pool2d(torch.cat((x, y0), 1), (ceil(h / 16), ceil(w / 16)))
        )
        return resize(0.4 * self.gain(feat).tanh(), (h, w)).exp(), resize(
            0.1 * self.bias(feat).tanh(), (h, w)
        )

    def forward(self, x, y0):
        g, b = self.fields(x, y0)
        return g * y0 + b


class Restoration(nn.Module):
    def __init__(self, variant="B2", width=64, groups=5, blocks=5):
        super().__init__()
        self.encoder = Encoder(width)
        self.states = StateGuidance(width)
        self.reconstruct = Reconstruction(width, groups, blocks)
        self.correction = Photometric() if variant == "B2" else None

    def preliminary(self, x):
        z, f = self.encoder(x)
        g, _, _ = self.states(z, f)
        return self.reconstruct(x, g)

    def forward(self, x):
        y0, feat = self.preliminary(x)
        return y0, self.correction(x, y0) if self.correction else y0, feat


class ContrastiveQueue(nn.Module):
    def __init__(self, encoder, batch):
        super().__init__()
        self.key = deepcopy(encoder).requires_grad_(False)
        self.register_buffer("bank", F.normalize(torch.randn(256, batch * 256), dim=0))
        self.register_buffer("cursor", torch.zeros((), dtype=torch.long))

    def forward(self, encoder, z, key_image):
        q = F.normalize(encoder.project(z), dim=1)
        with torch.no_grad():
            for key, query in zip(self.key.parameters(), encoder.parameters()):
                key.lerp_(query, 0.001)
            key_z, _ = self.key(key_image)
            k = F.normalize(self.key.project(key_z), dim=1)
        logits = (
            torch.cat(((q * k).sum(1, keepdim=True), q @ self.bank.detach().clone()), 1)
            / 0.07
        )
        with torch.no_grad():
            index = (
                self.cursor + torch.arange(len(k), device=k.device)
            ) % self.bank.shape[1]
            self.bank[:, index] = k.T
            self.cursor.add_(len(k)).remainder_(self.bank.shape[1])
        return F.cross_entropy(
            logits, torch.zeros(len(q), dtype=torch.long, device=q.device)
        )
