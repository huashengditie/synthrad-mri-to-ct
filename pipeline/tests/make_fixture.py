"""Build a tiny stand-in for the dataset from the 3 probe patients (real NIfTI, full 576x352 in-plane, only a few axial slices)
so the whole queue can be exercised on a laptop CPU.  usage: make_fixture.py <probe_dir> <out_dir> [n_slices=8]
Creates <out_dir>/SynthRAD2025/<id>_{MRI,CT}.nii.gz (9 patients: 3 per centre, clones of the probes, left-right flipped for variety),
<out_dir>/work_04/preprocessed_2d/patient_splits.csv (notebook format) and <out_dir>/work_04/runs/nb_fake/eval_test.csv."""
import os
import sys

import nibabel as nib
import numpy as np
import pandas as pd

probe, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 8
src = {"A": "1HNA006", "C": "1HNC020", "D": "1HND076"}
os.makedirs(f"{out}/SynthRAD2025", exist_ok=True)
rows = []
split_of = {"A901": "train", "A902": "train", "A903": "test", "C901": "train", "C902": "val", "C903": "test",
            "D901": "train", "D902": "val", "D903": "test"}
for pid, split in split_of.items():
    c, k = pid[0], int(pid[1:]) - 900
    mri, ct = (nib.load(f"{probe}/{src[c]}_{m}.nii.gz") for m in ("MRI", "CT"))
    a, b = mri.get_fdata(dtype=np.float32), ct.get_fdata(dtype=np.float32)
    body = (a > -2.999).mean(axis=(0, 1))
    z0 = int(np.argmax(np.convolve(body, np.ones(n), "valid"))) + (k - 1)          # n adjacent slices with the most body; shifted per clone
    z0 = min(z0, a.shape[2] - n)
    a, b = a[:, :, z0:z0 + n], b[:, :, z0:z0 + n]
    if k % 2 == 0:                                                                  # clone variety: flip left-right
        a, b = a[::-1], b[::-1]
    new_id = f"1HN{pid}"
    for arr, tag, dt in ((a, "MRI", np.float32), (b, "CT", np.int16)):
        img = nib.Nifti1Image(np.ascontiguousarray(arr).astype(dt), mri.affine); img.set_data_dtype(dt)
        nib.save(img, f"{out}/SynthRAD2025/{new_id}_{tag}.nii.gz")
    rows.append(dict(patient_id=new_id, group=f"1HN{c}", split=split))
os.makedirs(f"{out}/work_04/preprocessed_2d", exist_ok=True)
pd.DataFrame(rows).to_csv(f"{out}/work_04/preprocessed_2d/patient_splits.csv", index=False)
rng = np.random.default_rng(0)
fake = pd.DataFrame([dict(patient_id=r["patient_id"], group=r["group"], inference_s=1.0, mae_hu=90 + rng.normal(0, 8), me_hu=rng.normal(0, 5),
                          rmse_hu=190 + rng.normal(0, 10), psnr_db=27 + rng.normal(0, 1), ssim=0.75 + rng.normal(0, .02),
                          mae_air_hu=116 + rng.normal(0, 8), mae_soft_hu=50 + rng.normal(0, 5), mae_bone_hu=230 + rng.normal(0, 20))
                     for r in rows if r["split"] == "test"])
os.makedirs(f"{out}/work_04/runs/nb_fake", exist_ok=True)
fake.to_csv(f"{out}/work_04/runs/nb_fake/eval_test.csv", index=False)
print("fixture:", len(rows), "patients,", n, "slices each ->", out)
