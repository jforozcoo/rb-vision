"""Build the training set used for fine-tuning and knowledge distillation.

Uses COCO val2017 (5,000 images, about 1 GB): it shares no images with
COCO128, which comes from train2017 and is the source of the validation and
calibration sets, so evaluation images are never trained on.

The images are split into a training part and a small hold-out part used by
Ultralytics to pick the best epoch. No files are copied: the split is two
lists of image paths, and the result is data/train.yaml.

Example (run from the repository root):
    python src/make_trainset.py
    yolo train model=models/yolo11n.pt data=data/train.yaml imgsz=320 ...
"""

import argparse
import random
from pathlib import Path

from ultralytics.data.utils import check_det_dataset
from ultralytics.utils import ASSETS_URL, SETTINGS
from ultralytics.utils.downloads import download


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--holdout", type=int, default=500, help="images kept out of training to select the best epoch")
    p.add_argument("--seed", type=int, default=0, help="random seed, for a reproducible split")
    args = p.parse_args()

    datasets = Path(SETTINGS["datasets_dir"])
    root = datasets / "coco"
    images = root / "images" / "val2017"

    # Box labels for all of COCO (small) and the val2017 images, laid out as
    # coco/labels/val2017 and coco/images/val2017 like Ultralytics' coco.yaml.
    if not (root / "labels" / "val2017").exists():
        download([ASSETS_URL + "/coco2017labels.zip"], dir=datasets)
    if not any(images.glob("*.jpg")):  # the labels zip creates this folder empty
        download(["http://images.cocodataset.org/zips/val2017.zip"], dir=root / "images")

    # Only images with at least one object; the rest teach nothing here.
    files = sorted(f for f in images.glob("*.jpg") if (root / "labels" / "val2017" / f"{f.stem}.txt").exists())

    # Safety check: no image may also be in the evaluation or calibration set.
    excluded = {f.name for name in ("rbv-val", "rbv-calib") for f in (datasets / name / "images").glob("*")}
    overlap = [f for f in files if f.name in excluded]
    if overlap:
        raise SystemExit(f"{len(overlap)} training images are also in rbv-val or rbv-calib, e.g. {overlap[0].name}")

    random.Random(args.seed).shuffle(files)
    holdout, train = files[: args.holdout], files[args.holdout :]
    for name, split in (("rbv-train.txt", train), ("rbv-holdout.txt", holdout)):
        (root / name).write_text("".join(f"./images/val2017/{f.name}\n" for f in sorted(split)))

    names = check_det_dataset("coco8.yaml")["names"]  # the 80 COCO classes, same ids as the model
    yaml = Path("data") / "train.yaml"
    yaml.parent.mkdir(exist_ok=True)
    yaml.write_text(
        "path: coco\ntrain: rbv-train.txt\nval: rbv-holdout.txt\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in names.items())
    )
    print(f"training: {len(train)} images | hold-out: {len(holdout)} images -> {yaml}")


if __name__ == "__main__":
    main()
