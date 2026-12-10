"""Networks for MRI->CT synthesis.

Both models share the SAME generator; only the loss differs (spec §5):
  A. U-Net baseline  = UNetGenerator trained with L1 only
  B. Pix2Pix         = UNetGenerator + PatchGANDiscriminator, loss = adv + 100 * L1

Layer layout is ported 1:1 from upstream arco-group/MRI_TO_CT
(src/model/Pix2Pix/generator_model.py, discriminator_model.py @ 150f042), which follows
Isola et al. 2017 ("U-Net-256" generator, 70x70 PatchGAN). One change vs upstream:
the generator's final activation is Tanh (outputs in [-1, 1], matching our CT scaling)
instead of Sigmoid ([0, 1]). Recorded in docs/CHANGES_FROM_UPSTREAM.md.

Generator, input 1x256x256 (MRI in [-1,1]) -> output 1x256x256 (CT in [-1,1]):
  encoder  C64(no BN) - C128 - C256 - C512 - C512 - C512 - C512 - bottleneck C512 (1x1)
  decoder  CD512 - CD512 - CD512 - C512 - C256 - C128 - C64 - ConvT -> Tanh
  (C = 4x4 conv stride 2 + BatchNorm + (Leaky)ReLU; D = dropout 0.5; skips by concatenation)
Discriminator, input concat(MRI, CT) 2x256x256 -> 1x30x30 patch logits
  C64(no BN, s2) - C128(s2) - C256(s2) - C512(s1) - conv1(s1); receptive field 70x70.
"""
import torch
import torch.nn as nn


class Block(nn.Module):
    """4x4 conv (down) or transposed conv (up), stride 2, BatchNorm, activation, optional dropout."""

    def __init__(self, in_ch, out_ch, down=True, act="relu", use_dropout=False):
        super().__init__()
        conv = (nn.Conv2d(in_ch, out_ch, 4, 2, 1, bias=False, padding_mode="reflect") if down
                else nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1, bias=False))
        self.conv = nn.Sequential(conv, nn.BatchNorm2d(out_ch),
                                  nn.ReLU() if act == "relu" else nn.LeakyReLU(0.2))
        self.dropout = nn.Dropout(0.5) if use_dropout else nn.Identity()

    def forward(self, x):
        return self.dropout(self.conv(x))


class UNetGenerator(nn.Module):
    """8-level U-Net generator (Isola et al. 2017), requires H = W = 256 (or any multiple of 256)."""

    def __init__(self, in_channels=1, out_channels=1, features=64):
        super().__init__()
        f = features
        self.initial_down = nn.Sequential(
            nn.Conv2d(in_channels, f, 4, 2, 1, padding_mode="reflect"), nn.LeakyReLU(0.2))  # 128
        self.down1 = Block(f, f * 2, True, "leaky")          # 64
        self.down2 = Block(f * 2, f * 4, True, "leaky")      # 32
        self.down3 = Block(f * 4, f * 8, True, "leaky")      # 16
        self.down4 = Block(f * 8, f * 8, True, "leaky")      # 8
        self.down5 = Block(f * 8, f * 8, True, "leaky")      # 4
        self.down6 = Block(f * 8, f * 8, True, "leaky")      # 2
        self.bottleneck = nn.Sequential(nn.Conv2d(f * 8, f * 8, 4, 2, 1), nn.ReLU())  # 1
        self.up1 = Block(f * 8, f * 8, False, "relu", True)
        self.up2 = Block(f * 16, f * 8, False, "relu", True)
        self.up3 = Block(f * 16, f * 8, False, "relu", True)
        self.up4 = Block(f * 16, f * 8, False, "relu")
        self.up5 = Block(f * 16, f * 4, False, "relu")
        self.up6 = Block(f * 8, f * 2, False, "relu")
        self.up7 = Block(f * 4, f, False, "relu")
        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(f * 2, out_channels, 4, 2, 1),
            nn.Tanh(),  # CHANGED from upstream Sigmoid: CT is scaled to [-1, 1]
        )

    def forward(self, x):
        d1 = self.initial_down(x)
        d2 = self.down1(d1)
        d3 = self.down2(d2)
        d4 = self.down3(d3)
        d5 = self.down4(d4)
        d6 = self.down5(d5)
        d7 = self.down6(d6)
        b = self.bottleneck(d7)
        u1 = self.up1(b)
        u2 = self.up2(torch.cat([u1, d7], 1))
        u3 = self.up3(torch.cat([u2, d6], 1))
        u4 = self.up4(torch.cat([u3, d5], 1))
        u5 = self.up5(torch.cat([u4, d4], 1))
        u6 = self.up6(torch.cat([u5, d3], 1))
        u7 = self.up7(torch.cat([u6, d2], 1))
        return self.final_up(torch.cat([u7, d1], 1))


class CNNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 4, stride, 1, bias=False, padding_mode="reflect"),
            nn.BatchNorm2d(out_ch), nn.LeakyReLU(0.2))

    def forward(self, x):
        return self.conv(x)


class PatchGANDiscriminator(nn.Module):
    """Conditional 70x70 PatchGAN. forward(mri, ct) -> patch logits (use BCEWithLogitsLoss)."""

    def __init__(self, in_channels=1, features=(64, 128, 256, 512)):
        super().__init__()
        self.initial = nn.Sequential(
            nn.Conv2d(in_channels * 2, features[0], 4, 2, 1, padding_mode="reflect"),
            nn.LeakyReLU(0.2))
        layers, ch = [], features[0]
        for feat in features[1:]:
            layers.append(CNNBlock(ch, feat, stride=1 if feat == features[-1] else 2))
            ch = feat
        layers.append(nn.Conv2d(ch, 1, 4, 1, 1, padding_mode="reflect"))
        self.model = nn.Sequential(*layers)

    def forward(self, x, y):
        return self.model(self.initial(torch.cat([x, y], 1)))


def init_weights(m, std=0.02):
    """N(0, 0.02) init as in Isola et al. 2017."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, std)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, std)
        nn.init.zeros_(m.bias)


def receptive_field(features=(64, 128, 256, 512)):
    """Receptive field of the PatchGAN (k=4; strides 2,2,2,1,1) — should be 70."""
    strides = [2] + [1 if f == features[-1] else 2 for f in features[1:]] + [1]
    rf = 1
    for s in reversed(strides):
        rf = (rf - 1) * s + 4
    return rf


def count_params(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    # Architecture check: shapes, value range, parameter counts, receptive field.
    torch.manual_seed(42)
    g, d = UNetGenerator(), PatchGANDiscriminator()
    g.apply(init_weights)
    d.apply(init_weights)
    x = torch.randn(2, 1, 256, 256)
    with torch.no_grad():
        y = g(x)
        p = d(x, y)
    print(f"generator     in {tuple(x.shape)} -> out {tuple(y.shape)}  range [{y.min():.3f}, {y.max():.3f}]  "
          f"params {count_params(g):,}")
    print(f"discriminator in 2x{tuple(x.shape[1:])} -> out {tuple(p.shape)}  params {count_params(d):,}")
    print(f"PatchGAN receptive field: {receptive_field()}x{receptive_field()}")
    assert y.shape == x.shape and y.abs().max() <= 1.0
    assert p.shape == (2, 1, 30, 30) and receptive_field() == 70
    print("ARCHITECTURE OK")
