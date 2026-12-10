"""Generator factory. cfg["model"]["gen_arch"]: "unet8" (default = historical 54.4M U-Net, unchanged) | "small_unet4" | "kaamchor_unet".

small_unet4 = the generator of github.com/Sudhanshu1304/MRI2CT-Pix2Pix (Models/unet.py), re-implemented here:
  4 x [3x3 conv + BN + ReLU] with 2x2 max-pool (32-64-128-256 ch), 512-ch bottleneck, 4 x [ConvT 4x4 s2 + concat skip + conv-BN-ReLU].
Deviations from the original (needed to run in OUR pipeline; every one is listed in docs/EXP_sunet4.md):
  * same-padding convs (original: valid 3x3 neck + center-crop + final interpolate) -> exact 2x up/down, any H,W multiple of 16
  * last activation Tanh (our CT scaling is [-1,1]); original Sigmoid for [0,1]
  * N(0,0.02) init from mri2ct/models.py:init_weights (original: its own init_weights, same family)
  * ours: L1 only, lr 2e-4, batch 16, Adam(0.5,0.999) (original notebook: RAdam lr 1e-4, batch 5, 128x128 pelvis data)
"""
import torch
import torch.nn as nn
from models import UNetGenerator
from slab import in_slices_of


def _cb(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class SmallUNet4(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, f=32):
        super().__init__()
        self.e1, self.e2, self.e3, self.e4 = _cb(in_channels, f), _cb(f, 2 * f), _cb(2 * f, 4 * f), _cb(4 * f, 8 * f)
        self.pool = nn.MaxPool2d(2, 2)
        self.neck = _cb(8 * f, 16 * f)
        self.u4, self.d4 = nn.ConvTranspose2d(16 * f, 8 * f, 4, 2, 1), _cb(16 * f, 8 * f)
        self.u3, self.d3 = nn.ConvTranspose2d(8 * f, 4 * f, 4, 2, 1), _cb(8 * f, 4 * f)
        self.u2, self.d2 = nn.ConvTranspose2d(4 * f, 2 * f, 4, 2, 1), _cb(4 * f, 2 * f)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * f, f, 4, 2, 1), _cb(2 * f, f)
        self.out = nn.Conv2d(f, out_channels, 1)

    def forward(self, x):
        c1 = self.e1(x); c2 = self.e2(self.pool(c1)); c3 = self.e3(self.pool(c2)); c4 = self.e4(self.pool(c3))
        n = self.neck(self.pool(c4))
        y = self.d4(torch.cat([self.u4(n), c4], 1))
        y = self.d3(torch.cat([self.u3(y), c3], 1))
        y = self.d2(torch.cat([self.u2(y), c2], 1))
        y = self.d1(torch.cat([self.u1(y), c1], 1))
        return torch.tanh(self.out(y))


# ---------------------------------------------------------------------------------------------
# kaamchor_unet: the U-Net of the other server run (kaamchor07, src/model_unet.py), 10,954,113 params.
#   4 x [3x3 conv-BN-LeakyReLU(0.2) + maxpool] (64-128-256-512), 512-ch bottleneck conv,
#   4 x [bilinear x2 (align_corners=True) + concat skip + conv-BN-ReLU] (512-256-128-64), 1x1 conv + Tanh.
# Copied unchanged (only renamed); H, W must be multiples of 16 (our pipeline guarantees this).
class _CBL(nn.Module):
    def __init__(s, i, o):
        super().__init__(); s.block = nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.2, inplace=True))
    def forward(s, x): return s.block(x)

class _CBR(nn.Module):
    def __init__(s, i, o):
        super().__init__(); s.block = nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
    def forward(s, x): return s.block(x)

class _KEnc(nn.Module):
    def __init__(s, i, o):
        super().__init__(); s.conv = _CBL(i, o); s.pool = nn.MaxPool2d(2, 2)
    def forward(s, x):
        k = s.conv(x); return k, s.pool(k)

class _KDec(nn.Module):
    def __init__(s, i, sk, o):
        super().__init__(); s.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True); s.conv = _CBR(i + sk, o)
    def forward(s, x, skip): return s.conv(torch.cat([s.upsample(x), skip], dim=1))

class KaamchorUNet(nn.Module):
    def __init__(s, in_channels=1, out_channels=1):
        super().__init__()
        s.enc1 = _KEnc(in_channels, 64); s.enc2 = _KEnc(64, 128); s.enc3 = _KEnc(128, 256); s.enc4 = _KEnc(256, 512)
        s.bottleneck = _CBL(512, 512)
        s.dec4 = _KDec(512, 512, 512); s.dec3 = _KDec(512, 256, 256); s.dec2 = _KDec(256, 128, 128); s.dec1 = _KDec(128, 64, 64)
        s.head = nn.Sequential(nn.Conv2d(64, out_channels, 1), nn.Tanh())
    def forward(s, x):
        s1, x = s.enc1(x); s2, x = s.enc2(x); s3, x = s.enc3(x); s4, x = s.enc4(x)
        x = s.bottleneck(x)
        x = s.dec4(x, s4); x = s.dec3(x, s3); x = s.dec2(x, s2); x = s.dec1(x, s1)
        return s.head(x)


def build_generator(cfg):
    """cfg["model"]["in_slices"] (odd, default 1): number of adjacent axial slices fed as input channels (2.5D, see slab.py).
    Only the first convolution changes (1 -> in_slices input channels); the output is always the single centre slice."""
    arch = (cfg.get("model") or {}).get("gen_arch", "unet8")
    c = in_slices_of(cfg)
    if arch == "unet8":
        return UNetGenerator(in_channels=c)
    if arch == "small_unet4":
        return SmallUNet4(in_channels=c)
    if arch == "kaamchor_unet":
        return KaamchorUNet(in_channels=c)
    if arch == "unetpp_r34":   # UNet++ / ResNet-34 (BreizhCT-style), pure PyTorch, see unetpp.py
        from unetpp import UNetPPResNet34
        return UNetPPResNet34(in_channels=c)
    raise SystemExit(f"unknown model.gen_arch {arch!r}")
