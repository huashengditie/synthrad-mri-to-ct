"""Write the run configs of the five v4 members for one output root (the shipped templates keep the v4 recipe untouched).

  python mri2ct/make_configs.py --templates configs/templates --out <OUT>/configs --data_dir <SynthRAD2025> \
         --split <OUT>/split.csv --cache <OUT>/cache --epochs 80

Only these keys change versus the v4 templates: paths.* (raw_data, split, data, logs, predictions, metrics) and, if asked,
train.epochs. Model, optimiser, loss, schedule, EMA, seeds and the bone weight are the v4 values.
"""
import argparse
import glob
import os

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--epochs", type=int, default=None, help="default: keep the template's 80")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(a.templates, "*.yaml"))):
        tag = os.path.splitext(os.path.basename(f))[0]
        c = yaml.safe_load(open(f))
        c["paths"].update({"raw_data": os.path.abspath(a.data_dir), "split": os.path.abspath(a.split),
                           "data": os.path.abspath(a.cache), "checkpoints": f"checkpoints/{tag}", "logs": f"logs/{tag}",
                           "predictions": f"results/predictions/{tag}", "metrics": f"results/{tag}"})
        if a.epochs:
            c["train"]["epochs"] = int(a.epochs)
        yaml.safe_dump(c, open(os.path.join(a.out, f"{tag}.yaml"), "w"), sort_keys=False)
        print("wrote", os.path.join(a.out, f"{tag}.yaml"), "| seed", c["seed"], "| in_slices", (c.get("model") or {}).get("in_slices", 1),
              "| epochs", c["train"]["epochs"], "| bone_weight", c["train"].get("bone_weight", 1.0))


if __name__ == "__main__":
    main()
