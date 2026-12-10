"""2.5D helpers (pure numpy, no torch).  Config key  model.in_slices = N  (odd; default 1 = the usual 2-D model).

With N > 1 the generator input is N ADJACENT axial slices stacked as channels, in z order
    [z-h, ..., z-1, z, z+1, ..., z+h]   (h = N // 2),
and the model still predicts ONE slice: the centre slice z.  Target CT, body mask, 256x256 crop window and the
random augmentation are those of the centre slice; every input channel gets exactly the same crop and the same
rotation / scale / flip (dataset.py).  Evaluation is untouched (evaluate.py compares predicted volumes).

Which slice is used when a neighbour does not exist ("substitution rule", identical in training and inference):
  The training / validation cache only holds slices whose body mask covers >= MIN_MASK_FRAC (5 %) of the slice.  A
  neighbour z+d that is not available is replaced by the nearest available slice between it and the centre
  (walk from z+d back towards z; the centre itself is always available).  For the usual case, a contiguous block of
  kept slices, this is plain edge replication at both ends of the block.
  Inference reads the whole volume, so it recomputes the same "available" set from the mask
  (frac >= MIN_MASK_FRAC, exactly as preprocess.py does) and applies the same rule.  Train and test inputs are
  therefore built identically; the only information not used at test time is the (almost empty) dropped end slices.
"""
import numpy as np


def in_slices_of(cfg):
    """model.in_slices from a config dict (default 1). Must be odd."""
    n = int((cfg.get("model") or {}).get("in_slices", 1))
    if n < 1 or n % 2 == 0:
        raise SystemExit(f"model.in_slices must be an odd positive integer (1, 3, 5, ...), got {n}")
    return n


def offsets(n_in):
    h = n_in // 2
    return list(range(-h, h + 1))


def neighbour_z(avail, z, n_in):
    """z indices of the n_in input slices for centre slice z. `avail`: set of z indices that exist."""
    out = []
    for d in offsets(n_in):
        t = z + d
        while t != z and t not in avail:
            t += -1 if t > z else 1
        out.append(t)
    return out


def kept_from_mask(mask_vol, min_frac):
    """Slice indices a train/val cache would keep for this volume (same rule as preprocess.py)."""
    frac = mask_vol.reshape(len(mask_vol), -1).mean(1)
    return np.where(frac >= min_frac)[0]


def slab_table(mask_vol, n_in, min_frac):
    """(Z, n_in) int table: row z = z indices of the input channels for centre slice z (every slice of the volume)."""
    avail = {int(k) for k in kept_from_mask(mask_vol, min_frac)}
    return np.array([neighbour_z(avail, z, n_in) for z in range(len(mask_vol))], dtype=np.int64)
