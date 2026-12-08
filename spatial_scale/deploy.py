import torch
from torch import nn
from torch.nn import functional as F

from .model import act, conv, resize

ACTIONS = ("skip", "G", "D4", "D16", "D32")


def luma(x):
    w = x.new_tensor([65.481, 128.553, 24.966]).reshape(1, 3, 1, 1)
    return (16 + (x.clamp(0, 1) * w).sum(1, keepdim=True)) / 255


def view_psnr(pred, clean):
    errors = (luma(pred).float() - luma(clean).float()).square().flatten(1).mean(1)
    return -10 * errors.log10()


def head_loss(pred, clean):
    a, b = luma(pred), luma(clean)
    axis = torch.arange(-5, 6, device=a.device, dtype=a.dtype)
    gaussian = torch.softmax(-axis.square() / (2 * 1.5**2), 0)
    kernel = (gaussian[:, None] * gaussian).reshape(1, 1, 11, 11)

    def avg(x):
        return F.conv2d(x, kernel)

    ma, mb = avg(a), avg(b)
    ssim = (
        (2 * ma * mb + 0.01**2)
        * (2 * (avg(a * b) - ma * mb) + 0.03**2)
        / (
            (ma.square() + mb.square() + 0.01**2)
            * (avg(a * a + b * b) - ma.square() - mb.square() + 0.03**2)
        )
    )
    return ((pred - clean).square() + 1e-6).sqrt().mean() + 0.1 * (1 - ssim.mean())


class CorrectionHead(nn.Module):
    def __init__(self, action):
        super().__init__()
        if action not in ACTIONS[1:]:
            raise ValueError(action)
        self.size = None if action == "G" else int(action[1:])
        self.adapter = nn.Sequential(conv(32, 32), act(), conv(32, 32), act())
        self.curve = nn.Sequential(nn.Linear(32, 160), act(), nn.Linear(160, 51))
        self.field = conv(32, 6, 1) if self.size else None
        for layer in (self.curve[-1], self.field):
            if layer is not None:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, initial, feat):
        feat = self.adapter(feat)
        raw = self.curve(feat.mean((2, 3))).reshape(-1, 3, 17)
        increments = F.softplus(raw[:, :, 1:]) / (16 * 0.6931471805599453)
        knots = torch.cat((raw[:, :, :1], increments), 2).cumsum(2)
        p = initial.flatten(2) * 16
        left = p.floor().long().clamp(0, 15)
        out = torch.lerp(
            knots.gather(2, left), knots.gather(2, left + 1), p - left
        ).reshape_as(initial)
        if self.field is not None:
            field = self.field(
                F.adaptive_avg_pool2d(feat, (self.size, self.size))
            ).tanh()
            field = resize(field, initial.shape[-2:])
            field = field - field.mean((2, 3), keepdim=True)
            field = field / field.abs().amax((2, 3), keepdim=True).clamp_min(1)
            gain, bias = field.chunk(2, dim=1)
            out = out + 0.15 * gain * initial + 0.06 * bias
        return out


def selector_input(x, initial):
    stats = []
    for image in (x, initial):
        y = luma(image)
        dy = F.pad(y[:, :, 1:, :] - y[:, :, :-1, :], (0, 0, 0, 1))
        dx = F.pad(y[:, :, :, 1:] - y[:, :, :, :-1], (0, 1, 0, 0))
        grad = (dx.square() + dy.square()).sqrt()
        stats.extend(
            [
                y.mean((2, 3)),
                y.std((2, 3), unbiased=False),
                grad.mean((2, 3)),
                grad.std((2, 3), unbiased=False),
            ]
        )
    return F.adaptive_avg_pool2d(torch.cat((x, initial), 1), (64, 64)), torch.cat(
        stats, 1
    )


class Selector(nn.Module):
    def __init__(self, outputs=5):
        super().__init__()
        self.extract = nn.Sequential(
            conv(6, 16, stride=2),
            act(),
            conv(16, 24, stride=2),
            act(),
            conv(24, 32, stride=2),
            act(),
        )
        self.readout = nn.Sequential(nn.Linear(40, 128), act(), nn.Linear(128, outputs))

    def forward(self, thumb, stats):
        return self.readout(torch.cat((self.extract(thumb).mean((2, 3)), stats), 1))


def choose(gains, threshold=0.010, tie=0.005):
    best = gains[:, 1:].amax(1)
    cheap = (gains[:, 1:] >= best[:, None] - tie).int().argmax(1) + 1
    return torch.where(best <= threshold, 0, cheap)


def route(model, heads, selector, x, threshold=0.010, tie=0.005):
    y0, feat = model.preliminary(x)
    choice = choose(selector(*selector_input(x, y0)), threshold, tie)
    out = y0.clone()
    for idx in choice.unique().tolist():
        if idx:
            mask = choice == idx
            out[mask] = heads[ACTIONS[idx]](y0[mask], feat[mask])
    return out, choice
