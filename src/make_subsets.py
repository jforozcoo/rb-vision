"""Build the two image sets used in the quantization experiments.

  validation   5-10 images per chosen class, for accuracy (mAP) of every model
  calibration  other images, never in the validation set, for static INT8

Both are taken from a YOLO-format dataset (COCO128 by default, downloaded by
Ultralytics on first use) and written as data/val.yaml and data/calib.yaml.

Examples (run from the repository root):
    python src/make_subsets.py --list                   # images per class in the source
    python src/make_subsets.py --classes person cup bottle chair book
"""

import argparse
import random
import shutil
from collections import Counter
from pathlib import Path

from ultralytics.data.utils import check_det_dataset, img2label_paths
from ultralytics.utils import SETTINGS

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def read_labels(label_file):
    """Label rows as lists of strings; the first field is the class id."""
    if not label_file.exists():
        return []
    return [line.split() for line in label_file.read_text().splitlines() if line.strip()]


def write_split(name, items, keep_classes, names, data_dir):
    """Copy images and labels into datasets/<name>/ and write data/<name>.yaml.

    If keep_classes is given, only labels of those classes are kept, so the
    metric covers exactly the chosen classes.
    """
    root = Path(SETTINGS["datasets_dir"]) / name
    shutil.rmtree(root, ignore_errors=True)
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    for img, rows in items:
        shutil.copy2(img, root / "images" / img.name)
        if keep_classes is not None:
            rows = [r for r in rows if int(r[0]) in keep_classes]
        (root / "labels" / f"{img.stem}.txt").write_text("".join(" ".join(r) + "\n" for r in rows))

    # Relative path: Ultralytics resolves it against its datasets_dir setting,
    # so the same YAML works on the PC and on the Pi. Ultralytics requires a
    # train key even for evaluation; it points to the same images and is
    # never used. All class names are kept so ids match the model's.
    yaml = data_dir / f"{name.removeprefix('rbv-')}.yaml"
    yaml.write_text(
        f"path: {name}\ntrain: images\nval: images\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in names.items())
    )
    return root, yaml


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="coco128.yaml", help="YOLO dataset YAML to take images from")
    p.add_argument("--classes", nargs="+", help="class names for validation, e.g. person cup bottle")
    p.add_argument("--per-class", type=int, default=10, help="target images per class in validation")
    p.add_argument("--calib", type=int, default=64, help="number of calibration images")
    p.add_argument("--seed", type=int, default=0, help="random seed, for a reproducible split")
    p.add_argument("--list", action="store_true", help="only print images per class in the source")
    args = p.parse_args()

    data = check_det_dataset(args.source)  # downloads the dataset if needed
    names = data["names"]
    split = data.get("train") or data["val"]
    image_dir = Path(split[0] if isinstance(split, list) else split)
    images = sorted(f for f in image_dir.rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES)
    labels = {img: read_labels(Path(lbl)) for img, lbl in zip(images, img2label_paths([str(i) for i in images]))}
    classes_in = {img: {int(r[0]) for r in rows} for img, rows in labels.items()}

    per_class = Counter(c for cs in classes_in.values() for c in cs)
    if args.list or not args.classes:
        print(f"{len(images)} images in {image_dir}\nimages per class:")
        for c, k in per_class.most_common():
            print(f"  {k:4d}  {names[c]}")
        if not args.list:
            print("\nChoose classes with --classes (at least 5 images each).")
        return

    ids = {v: k for k, v in names.items()}
    unknown = [c for c in args.classes if c not in ids]
    if unknown:
        raise SystemExit(f"Unknown class names: {unknown}")
    chosen = [ids[c] for c in args.classes]

    rng = random.Random(args.seed)
    pool = list(images)
    rng.shuffle(pool)

    # Fill the rarest classes first, so common ones (person) do not use up
    # images that the rare ones need.
    val, count = [], Counter()
    for c in sorted(chosen, key=lambda c: per_class[c]):
        for img in pool:
            if count[c] >= args.per_class:
                break
            if c in classes_in[img] and img not in val:
                val.append(img)
                count.update(classes_in[img] & set(chosen))

    rest = [img for img in pool if img not in val]
    calib = rest[: args.calib]

    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    val_root, val_yaml = write_split("rbv-val", [(i, labels[i]) for i in val], set(chosen), names, data_dir)
    cal_root, cal_yaml = write_split("rbv-calib", [(i, labels[i]) for i in calib], None, names, data_dir)

    print(f"validation: {len(val)} images -> {val_root} ({val_yaml})")
    for c in chosen:
        flag = "" if count[c] >= 5 else "  <-- fewer than 5, pick another class or source"
        print(f"  {count[c]:3d} images with {names[c]}{flag}")
    print(f"calibration: {len(calib)} images, none in validation -> {cal_root} ({cal_yaml})")


if __name__ == "__main__":
    main()
