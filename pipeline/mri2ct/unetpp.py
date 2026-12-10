"""UNet++ with a ResNet-34 encoder, pure PyTorch (no extra packages, no pretrained weights).
Re-implementation of the architecture family used by the SynthRAD2025 Task 1 3rd-place team (BreizhCT: 2.5D U-Net++/ResNet-34, 5 input slices);
NOT their code or weights. Input (B, C, H, W) with C = model.in_slices; output (B, 1, H, W) in [-1, 1] (Tanh, like our other generators).
H, W should be multiples of 32 (our pipeline pads to a multiple of 32/256; skips are also resized defensively)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _Basic(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(cout)
        self.down = None if (stride == 1 and cin == cout) else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)), inplace=True)
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.down is None else self.down(x)), inplace=True)


def _layer(cin, cout, n, stride):
    return nn.Sequential(_Basic(cin, cout, stride), *[_Basic(cout, cout, 1) for _ in range(n - 1)])


class ResNet34Encoder(nn.Module):
    """Returns features at strides 2, 4, 8, 16, 32 with 64, 64, 128, 256, 512 channels (torchvision ResNet-34 layout)."""
    chans = (64, 64, 128, 256, 512)

    def __init__(self, in_channels):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_channels, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.pool = nn.MaxPool2d(3, 2, 1)
        self.l1, self.l2, self.l3, self.l4 = _layer(64, 64, 3, 1), _layer(64, 128, 4, 2), _layer(128, 256, 6, 2), _layer(256, 512, 3, 2)

    def forward(self, x):
        f1 = self.stem(x)
        f2 = self.l1(self.pool(f1))
        f3 = self.l2(f2)
        f4 = self.l3(f3)
        f5 = self.l4(f4)
        return [f1, f2, f3, f4, f5]


def _cbr(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNetPPResNet34(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, node_ch=(32, 64, 128, 256), head_ch=16):
        super().__init__()
        self.enc = ResNet34Encoder(in_channels)
        ec = ResNet34Encoder.chans                      # encoder channels, level 0 (finest, stride 2) .. 4 (bottleneck)
        self.depth = len(ec) - 1                        # 4 nested columns
        self.nodes = nn.ModuleDict()
        for j in range(1, self.depth + 1):              # column j
            for i in range(self.depth - j + 1):         # level i
                cin = sum(ec[i] if k == 0 else node_ch[i] for k in range(j)) + (ec[i + 1] if j == 1 else node_ch[i + 1])
                self.nodes[f"{i}_{j}"] = nn.Sequential(_cbr(cin, node_ch[i]), _cbr(node_ch[i], node_ch[i]))
        self.head = nn.Sequential(_cbr(node_ch[0], head_ch), _cbr(head_ch, head_ch), nn.Conv2d(head_ch, out_channels, 1))

    def forward(self, x):
        f = self.enc(x)
        X = {(i, 0): f[i] for i in range(len(f))}
        for j in range(1, self.depth + 1):
            for i in range(self.depth - j + 1):
                up = F.interpolate(X[(i + 1, j - 1)], size=X[(i, 0)].shape[-2:], mode="nearest")
                X[(i, j)] = self.nodes[f"{i}_{j}"](torch.cat([X[(i, k)] for k in range(j)] + [up], dim=1))
        y = F.interpolate(X[(0, self.depth)], size=x.shape[-2:], mode="nearest")
        return torch.tanh(self.head(y))
