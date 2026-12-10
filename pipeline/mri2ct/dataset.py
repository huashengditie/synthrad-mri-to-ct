"""Slice dataset over preprocessed data/slices/<case>.npz files."""
import math
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

from common import CROP_SIZE, PAD_MULT, load_json, preprocess_signature, crop_with_pad
from slab import neighbour_z, offsets
from split import assert_no_leakage


class SliceDataset(Dataset):
    """Returns (mr, ct, mask, case_index, slice_index); mr/ct in [-1, 1].

    spatial_mode='resize256' (default, unchanged baseline): tensors are 1x256x256 slices of the resized cache.
    spatial_mode='native_crop': the cache holds slices on the original 1 mm grid (variable size).
      native_view='crop' (default when augment=True, i.e. training): random 256x256 crop, centre drawn
          uniformly inside the slice's body-mask bounding box, same box for MRI / CT / mask, outside = background.
      native_view='full' (default otherwise): the whole slice padded (bottom/right, -1; mask 0) to a multiple
          of 256, so shapes vary between cases -> batch with ShapeBatchSampler. Crop back with common.crop_back.
    in_slices=N (odd, native_crop only, default 1): 2.5D input. `mr` becomes (N, H, W): the N adjacent axial slices
      [z-h .. z+h] of the same case (see slab.py for the rule at the ends / gaps); `ct`, `mask`, the crop window and the
      augmentation are those of the centre slice and every input channel gets the identical crop + transform.
      in_slices=1 returns exactly what it returned before this option existed.
    """

    def __init__(self, data_dir, split_csv, split, augment=False, max_cases=None,
                 forbidden_cases=None, spatial_mode="resize256", native_view=None, crop_size=CROP_SIZE,
                 in_slices=1):
        sp = pd.read_csv(split_csv)
        assert_no_leakage(sp)
        cases = sorted(sp.loc[sp.split == split, "patient_id"])
        if max_cases:
            cases = cases[:max_cases]
        if forbidden_cases is not None:  # hard guard: test patients must never be loaded here
            bad = set(cases) & set(forbidden_cases)
            assert not bad, f"LEAKAGE: {split} dataset contains forbidden cases {sorted(bad)}"
        self.cases, self.augment = cases, augment
        self.spatial_mode = spatial_mode
        self.in_slices = int(in_slices)
        assert self.in_slices >= 1 and self.in_slices % 2 == 1, f"in_slices must be odd, got {in_slices}"
        if spatial_mode == "native_crop":
            self.native_view = native_view or ("crop" if augment else "full")
            assert self.native_view in ("crop", "full")
            self.crop_size = crop_size
            self._init_native(data_dir, split_csv, cases)
            return
        assert spatial_mode == "resize256", spatial_mode
        assert self.in_slices == 1, "in_slices > 1 (2.5D) is only implemented for spatial_mode='native_crop'"
        mr, ct, mk, index = [], [], [], []
        for ci, c in enumerate(cases):
            z = np.load(os.path.join(data_dir, "slices", f"{c}.npz"))
            mr.append(z["mr"]); ct.append(z["ct"]); mk.append(z["mask"])
            index += [(ci, int(s)) for s in z["slice_idx"]]
        self.mr = np.concatenate(mr)
        self.ct = np.concatenate(ct)
        self.mask = np.concatenate(mk)
        self.index = index

    # ------------------------------------------------------------------ native_crop
    def _init_native(self, data_dir, split_csv, cases):
        info_path = os.path.join(data_dir, "CACHE_INFO.json")
        assert os.path.exists(info_path), (f"{data_dir} has no CACHE_INFO.json: not a native_crop cache "
                                           "(run preprocess.py --spatial_mode native_crop --out <new dir>)")
        info = load_json(info_path)
        want = preprocess_signature("native_crop", split_csv)
        assert info.get("spatial_mode") == "native_crop" and info.get("preprocess_signature") == want, (
            f"{data_dir} was built with a different spatial_mode / preprocessing / split "
            f"({info.get('spatial_mode')}, {info.get('preprocess_signature')} vs native_crop, {want}); rebuild it.")
        self.mr, self.ct, self.mask, self.bbox, self.index = [], [], [], [], []
        self.nbr, self.n_subst = [], 0      # 2.5D only: per sample, positions (in self.mr) of its input slices
        for ci, c in enumerate(cases):
            z = np.load(os.path.join(data_dir, "slices", f"{c}.npz"))
            mr, ct, mk, sidx = z["mr"], z["ct"], z["mask"], z["slice_idx"]
            base = len(self.mr)
            pos = {int(s): base + k for k, s in enumerate(sidx)}     # slice z index -> position in the lists
            avail = set(pos)
            for k in range(len(sidx)):
                m = mk[k] > 0
                rows, cols = np.where(m.any(1))[0], np.where(m.any(0))[0]
                if len(rows) == 0:  # empty mask: use the whole slice (cannot happen for kept train/val slices)
                    rows, cols = np.array([0, m.shape[0] - 1]), np.array([0, m.shape[1] - 1])
                self.mr.append(mr[k]); self.ct.append(ct[k]); self.mask.append(mk[k])
                self.bbox.append((int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])))
                self.index.append((ci, int(sidx[k])))
                if self.in_slices > 1:
                    zc = int(sidx[k])
                    zs = neighbour_z(avail, zc, self.in_slices)
                    self.nbr.append([pos[t] for t in zs])
                    self.n_subst += sum(t != zc + d for t, d in zip(zs, offsets(self.in_slices)))

    def substitution_rate(self):
        """2.5D: fraction of the non-centre input slices that were substituted (missing neighbour, see slab.py)."""
        if self.in_slices == 1 or not self.index:
            return 0.0
        return self.n_subst / (len(self.index) * (self.in_slices - 1))

    def padded_shape(self, i):
        h, w = self.mr[i].shape
        return (-(-h // PAD_MULT) * PAD_MULT, -(-w // PAD_MULT) * PAD_MULT)

    def _crop_window(self, i, rng=None):
        y0b, y1b, x0b, x1b = self.bbox[i]
        cy = int(rng.integers(y0b, y1b + 1)) if rng is not None else random.randint(y0b, y1b)
        cx = int(rng.integers(x0b, x1b + 1)) if rng is not None else random.randint(x0b, x1b)
        return cy - self.crop_size // 2, cx - self.crop_size // 2

    def body_fraction(self, seed=0):
        """Mean fraction of body-mask pixels per sample (native crop: one fixed-seed crop per slice;
        resize256: the 256x256 slice). Uses its own RNG, so it does not disturb training randomness."""
        if self.spatial_mode == "native_crop":
            rng = np.random.default_rng(seed)
            fr = []
            for i in range(len(self.index)):
                if self.native_view == "crop":
                    y0, x0 = self._crop_window(i, rng)
                    fr.append(float(crop_with_pad(self.mask[i], y0, x0, self.crop_size, 0).mean()))
                else:
                    fr.append(float(self.mask[i].mean()))
            return float(np.mean(fr))
        return float(self.mask.reshape(len(self.mask), -1).mean(1).mean())

    def _getitem_native(self, i):
        ids = self.nbr[i] if self.in_slices > 1 else [i]       # input slices (centre = ids[len(ids) // 2] == i)
        if self.native_view == "crop":
            y0, x0 = self._crop_window(i)                      # one window, drawn from the CENTRE slice's body bbox
            mr = np.stack([crop_with_pad(self.mr[j], y0, x0, self.crop_size, -1.0) for j in ids])
            ct = crop_with_pad(self.ct[i], y0, x0, self.crop_size, -1.0)
            mk = crop_with_pad(self.mask[i], y0, x0, self.crop_size, 0)
        else:
            hp, wp = self.padded_shape(i)
            h, w = self.mr[i].shape
            mr = np.full((len(ids), hp, wp), -1.0, dtype=np.float16)
            for c, j in enumerate(ids):
                mr[c, :h, :w] = self.mr[j]
            ct = np.full((hp, wp), -1.0, dtype=np.float16); ct[:h, :w] = self.ct[i]
            mk = np.zeros((hp, wp), dtype=np.uint8); mk[:h, :w] = self.mask[i]
        mr = torch.from_numpy(mr.astype(np.float32))           # (in_slices, H, W)
        ct = torch.from_numpy(ct.astype(np.float32))[None]
        mask = torch.from_numpy(mk.astype(np.float32))[None]
        if self.augment:
            mr, ct, mask = self._augment(mr, ct, mask)
        ci, si = self.index[i]
        return mr, ct, mask, ci, si

    def __len__(self):
        if self.spatial_mode == "native_crop":
            return len(self.index)
        return len(self.mr)

    @staticmethod
    def _augment(mr, ct, mask):
        """Same random rotation (+-10 deg), scale (0.9-1.1) and h-flip for MRI, CT, mask."""
        ang = math.radians(random.uniform(-10, 10))
        sc = random.uniform(0.9, 1.1)
        flip = -1.0 if random.random() < 0.5 else 1.0
        cos, sin = math.cos(ang) / sc, math.sin(ang) / sc
        theta = torch.tensor([[cos * flip, -sin, 0.0], [sin * flip, cos, 0.0]], dtype=torch.float32)[None]
        grid = F.affine_grid(theta, (1, 1) + mr.shape[-2:], align_corners=False)
        # pad value: images -1 (background), mask 0 -> shift to 0-padding and back
        mr = F.grid_sample(mr[None] + 1, grid, "bilinear", "zeros", align_corners=False)[0] - 1
        ct = F.grid_sample(ct[None] + 1, grid, "bilinear", "zeros", align_corners=False)[0] - 1
        mask = F.grid_sample(mask[None], grid, "nearest", "zeros", align_corners=False)[0]
        return mr, ct, mask

    def __getitem__(self, i):
        if self.spatial_mode == "native_crop":
            return self._getitem_native(i)
        mr = torch.from_numpy(self.mr[i].astype(np.float32))[None]
        ct = torch.from_numpy(self.ct[i].astype(np.float32))[None]
        mask = torch.from_numpy(self.mask[i].astype(np.float32))[None]
        if self.augment:
            mr, ct, mask = self._augment(mr, ct, mask)
        ci, si = self.index[i]
        return mr, ct, mask, ci, si


class ShapeBatchSampler(Sampler):
    """Batches of dataset indices that share the same (padded) slice shape, in dataset order.
    Needed for native_crop validation, where whole padded slices have case-dependent sizes."""

    def __init__(self, dataset, batch_size):
        groups = {}
        for i in range(len(dataset)):
            groups.setdefault(dataset.padded_shape(i), []).append(i)
        self.batches = []
        for shape in sorted(groups):
            idx = groups[shape]
            self.batches += [idx[k:k + batch_size] for k in range(0, len(idx), batch_size)]

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)
