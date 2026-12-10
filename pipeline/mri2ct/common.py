"""Shared helpers: seeding, device, intensity mapping, pad/resize geometry, case IO.

NIfTI adaptation of the v4 pipeline . What differs from the v4 original (.mha + body-mask files):
  * IO: the dataset is <id>_MRI.nii.gz / <id>_CT.nii.gz (z-scored MRI, no mask files). Arrays are returned as
        (Z, Y, X) = nibabel array transposed (2, 1, 0), so the LAST axis is the left-right axis (576 px): the flip
        augmentation and the flip-TTA of v4 stay left-right flips.
  * body mask: derived from the MRI, mask = MRI > -2.999 (the dataset sets every background voxel to exactly -3);
        this is the SAME region the reference notebook (04) uses for training masks and for scoring.
  * constants overridable by environment variables (defaults = v4 values, except MIN_MASK_FRAC, see below):
        MRI2CT_HU_MAX        CT window top, default 2000 (v4). The reference notebook uses 3000.
        MRI2CT_MIN_MASK_FRAC slice-keep threshold, default 0.01 (notebook 04 rule; v4 used 0.05: on the 576x352 grid
                             5% drops up to ~2% of the body (1.8% of the bone) voxels of one inspected patient from training)
"""
import json
import os
import random
import re
from functools import lru_cache

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

SEED = 42
HU_MIN, HU_MAX = -1024.0, float(os.environ.get("MRI2CT_HU_MAX", 2000.0))   # CT clip window (spec §5)
HU_RANGE = HU_MAX - HU_MIN                # 3024 (v4) = PSNR data range
MR_PCT = (0.5, 99.5)                      # MRI percentile clip inside body mask
MIN_MASK_FRAC = float(os.environ.get("MRI2CT_MIN_MASK_FRAC", 0.01))   # drop training slices whose mask covers < 1%
IMG_SIZE = 256
MRI_BACKGROUND = -3.0                     # dataset: every voxel outside the body is exactly -3 (z-scored, clipped to [-3, 3])
BODY_THR = MRI_BACKGROUND + 1e-3          # body mask = MRI > BODY_THR   (identical to notebook 04)


# ---------------------------------------------------------------- reproducibility
def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def seed_worker(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------- intensity mapping
def ct_to_norm(hu):
    """HU -> [-1, 1] after clipping to [HU_MIN, HU_MAX]."""
    hu = np.clip(hu.astype(np.float32), HU_MIN, HU_MAX)
    return (hu - HU_MIN) / HU_RANGE * 2.0 - 1.0


def norm_to_ct(x):
    """Exact inverse of ct_to_norm on the clipped range. Works on numpy arrays and torch tensors."""
    return (x + 1.0) / 2.0 * HU_RANGE + HU_MIN


def mr_to_norm(mr, mask):
    """Per-volume: clip to 0.5-99.5 percentile of voxels inside the body mask, map to [-1, 1]."""
    mr = mr.astype(np.float32)
    vals = mr[mask > 0] if np.any(mask > 0) else mr.ravel()
    lo, hi = np.percentile(vals, MR_PCT)
    if hi <= lo:
        hi = lo + 1.0
    out = (np.clip(mr, lo, hi) - lo) / (hi - lo) * 2.0 - 1.0
    return out.astype(np.float32), (float(lo), float(hi))


# ---------------------------------------------------------------- geometry (pad to square + resize)
def pad_params(h, w):
    """Symmetric padding that makes an (h, w) slice square. Returns (top, bottom, left, right)."""
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    return top, s - h - top, left, s - w - left


def to_model_grid(vol, mode, pad_value, size=IMG_SIZE):
    """(Z, H, W) -> (Z, size, size): pad each slice to square with pad_value, then resize.
    mode: 'bilinear' for images, 'nearest' for masks."""
    z, h, w = vol.shape
    t, b, l, r = pad_params(h, w)
    x = torch.from_numpy(np.ascontiguousarray(vol, dtype=np.float32))[:, None]
    x = F.pad(x, (l, r, t, b), mode="constant", value=pad_value)
    kw = {"align_corners": False} if mode == "bilinear" else {}
    x = F.interpolate(x, size=(size, size), mode=mode, **kw)
    return x[:, 0].numpy()


def from_model_grid(vol, orig_hw):
    """(Z, size, size) -> (Z, H, W): resize back to the padded square, then crop the padding."""
    h, w = orig_hw
    s = max(h, w)
    t, b, l, r = pad_params(h, w)
    x = torch.from_numpy(np.ascontiguousarray(vol, dtype=np.float32))[:, None]
    x = F.interpolate(x, size=(s, s), mode="bilinear", align_corners=False)
    return x[:, 0, t:t + h, l:l + w].numpy()


# ---------------------------------------------------------------- IO (NIfTI)
_PAIR_RE = re.compile(r"^(1HN[ACD]\d+)_(MRI|CT)\.nii\.gz$", re.I)   # same pattern as notebook 04


@lru_cache(maxsize=4)
def discover(data_dir):
    """{patient_id: {"MRI": path, "CT": path}} for every <id>_MRI.nii.gz / <id>_CT.nii.gz below data_dir (recursive)."""
    recs = {}
    for root, _, files in os.walk(data_dir):
        for f in files:
            m = _PAIR_RE.fullmatch(f)
            if not m:
                continue
            pid, mod = m.group(1).upper(), m.group(2).upper()
            if mod in recs.setdefault(pid, {}):
                raise ValueError(f"duplicate {pid} {mod}: {os.path.join(root, f)}")
            recs[pid][mod] = os.path.join(root, f)
    bad = {k: sorted({"MRI", "CT"} - set(v)) for k, v in recs.items() if set(v) != {"MRI", "CT"}}
    if bad:
        raise ValueError(f"incomplete pairs: {bad}")
    if not recs:
        raise FileNotFoundError(f"no <id>_MRI.nii.gz / <id>_CT.nii.gz pairs below {data_dir}")
    return recs


def case_paths(data_dir, case_id):
    r = discover(data_dir)[case_id]
    return {"mr": r["MRI"], "ct": r["CT"]}


def to_zyx(a):
    """nibabel array (X, Y, Z) -> (Z, Y, X) contiguous: slices first, left-right axis LAST."""
    return np.ascontiguousarray(np.transpose(a, (2, 1, 0)))


def from_zyx(a):
    return np.ascontiguousarray(np.transpose(a, (2, 1, 0)))


def check_orientation(img, case_id=""):
    """The flip augmentation / TTA assume axis 0 = left-right. Fail loudly otherwise instead of flipping the wrong axis."""
    ax = nib.aff2axcodes(img.affine)
    if ax[0] not in ("L", "R") or ax[1] not in ("A", "P") or ax[2] not in ("S", "I"):
        raise ValueError(f"{case_id}: unexpected orientation {ax}; expected axes (L|R, A|P, S|I)")


def read_case(data_dir, case_id):
    """Returns dict of numpy arrays (Z, Y, X) plus the CT nibabel image (for geometry).
    mr: z-scored MRI as provided; ct: HU as stored; mask: MRI > BODY_THR (uint8)."""
    p = case_paths(data_dir, case_id)
    ct_img, mr_img = nib.load(p["ct"]), nib.load(p["mr"])
    if ct_img.shape != mr_img.shape or not np.allclose(ct_img.affine, mr_img.affine, rtol=0, atol=1e-4):
        raise ValueError(f"{case_id}: MRI and CT differ in shape or affine")
    check_orientation(ct_img, case_id)
    mr = to_zyx(mr_img.get_fdata(dtype=np.float32))
    ct = to_zyx(ct_img.get_fdata(dtype=np.float32))
    if not (np.isfinite(mr).all() and np.isfinite(ct).all()):
        raise ValueError(f"{case_id}: non-finite voxels")
    return {"ct_img": ct_img, "ct": ct, "mr": mr, "mask": (mr > BODY_THR).astype(np.uint8)}


def write_like(arr, ref_img, path):
    """Write a (Z, Y, X) int16 array as NIfTI with the affine of the reference CT image."""
    img = nib.Nifti1Image(from_zyx(np.asarray(arr)).astype(np.int16), ref_img.affine)
    img.set_data_dtype(np.int16)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    nib.save(img, path)


def read_volume(path):
    """A prediction written by write_like -> (Z, Y, X) float32."""
    return to_zyx(nib.load(path).get_fdata(dtype=np.float32))


def load_json(p):
    with open(p) as f:
        return json.load(f)


def save_json(obj, p):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    with open(p, "w") as f:
        json.dump(obj, f, indent=1)


# ---------------------------------------------------------------- spatial_mode = native_crop (added for exp/native_crop256)
# resize256 (default) = everything above, unchanged.  native_crop = no pad-to-square, no resize:
# train on random 256x256 crops of the original 1 mm grid; validate / infer on the whole slice
# padded (bottom/right, value -1) to a multiple of 256 and cropped back exactly.
SPATIAL_MODES = ("resize256", "native_crop")
CROP_SIZE = 256
PAD_MULT = 256


def get_spatial_mode(cfg):
    mode = cfg.get("spatial_mode", "resize256")
    assert mode in SPATIAL_MODES, f"unknown spatial_mode {mode!r}; choose from {SPATIAL_MODES}"
    return mode


def file_sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def preprocess_signature(spatial_mode, split_csv):
    """Hash of everything that determines the cached slices. A cache is only reused when it matches."""
    import hashlib
    payload = json.dumps({"spatial_mode": spatial_mode, "hu": [HU_MIN, HU_MAX], "mr_pct": list(MR_PCT),
                          "min_mask_frac": MIN_MASK_FRAC, "body_thr": BODY_THR, "layout": "zyx_nifti", "img_size": IMG_SIZE if spatial_mode == "resize256" else None,
                          "split_sha256": file_sha256(split_csv), "storage": "float16"}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def pad_to_multiple(vol, mult=PAD_MULT, value=-1.0):
    """(..., H, W) -> (..., Hp, Wp) with Hp, Wp the next multiples of `mult`; padding is added
    at the bottom/right so cropping [:H, :W] restores the input exactly. Returns (padded, (H, W))."""
    h, w = vol.shape[-2:]
    hp, wp = -(-h // mult) * mult, -(-w // mult) * mult
    pad = [(0, 0)] * (vol.ndim - 2) + [(0, hp - h), (0, wp - w)]
    return np.pad(vol, pad, mode="constant", constant_values=value), (h, w)


def crop_back(vol, hw):
    h, w = hw
    return vol[..., :h, :w]


def crop_with_pad(arr, y0, x0, size=CROP_SIZE, value=-1.0):
    """2-D crop arr[y0:y0+size, x0:x0+size]; the window may stick out of the slice, the outside is `value`."""
    h, w = arr.shape
    out = np.full((size, size), value, dtype=arr.dtype)
    ys, xs = max(y0, 0), max(x0, 0)
    ye, xe = min(y0 + size, h), min(x0 + size, w)
    if ye > ys and xe > xs:
        out[ys - y0:ye - y0, xs - x0:xe - x0] = arr[ys:ye, xs:xe]
    return out
