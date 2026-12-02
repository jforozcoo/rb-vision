"""Build the data for a cell-phone-only detector (fine-tuning and distillation).

Run src/make_trainset.py first: it downloads the COCO labels and val2017.

Images with a cell phone come from COCO train2017. Only those images are
downloaded, one by one, instead of the 19 GB archive. COCO128 (the first
images of train2017, source of rbv-val and rbv-calib) is excluded. Images
without a phone come from val2017 and act as negatives, so the model also
learns when not to fire.

Splits (all disjoint):
    train     train2017 phone images + val2017 negatives
    holdout   train2017 phone images + val2017 negatives, picks the best epoch
    test      every val2017 image with a phone + val2017 negatives, final metric
    calib     phone images from the training split, for static INT8

Outputs data/phone.yaml (train + holdout), data/phone-test.yaml and
data/phone-calib.yaml. Train with classes=67 so only phone labels are used.

Example (run from the repository root):
    python src/make_phoneset.py
"""

import argparse
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ultralytics.data.utils import check_det_dataset
from ultralytics.utils import ASSETS_URL, SETTINGS
from ultralytics.utils.downloads import download

PHONE = 67  # COCO class id of "cell phone"


def has_phone(label_file):
    return label_file.exists() and any(r.split()[0] == str(PHONE) for r in label_file.read_text().splitlines() if r)


def fetch(img):
    """Download one train2017 image unless it is already there."""
    if img.exists():
        return
    tmp = img.with_suffix(".part")
    for attempt in range(5):
        try:
            # A timeout, or one stalled connection blocks its thread forever.
            with urllib.request.urlopen(f"http://images.cocodataset.org/train2017/{img.name}", timeout=30) as r:
                tmp.write_bytes(r.read())
            tmp.rename(img)
            return
        except OSError:
            if attempt == 4:
                raise


def write_list(root, name, images):
    (root / name).write_text("".join(f"./images/{p.parent.name}/{p.name}\n" for p in sorted(images)))


def write_yaml(path, train, val, names):
    path.write_text(
        f"path: coco\ntrain: {train}\nval: {val}\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in names.items())
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--holdout", type=int, default=300, help="phone images kept out of training to pick the best epoch")
    p.add_argument("--negatives", type=int, default=2000, help="val2017 images without a phone added to training")
    p.add_argument("--test-negatives", type=int, default=300, help="val2017 images without a phone in the test set")
    p.add_argument("--calib", type=int, default=100, help="training images used for static INT8 calibration")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    datasets = Path(SETTINGS["datasets_dir"])
    root = datasets / "coco"
    labels = root / "labels"
    if not (labels / "train2017").exists():
        download([ASSETS_URL + "/coco2017labels.zip"], dir=datasets)
    rng = random.Random(args.seed)

    # Images that must never be trained on: COCO128 and everything built from it.
    excluded = {f.name for d in ("coco128", "rbv-val", "rbv-calib") for f in (datasets / d).rglob("*.jpg")}

    train_dir = root / "images" / "train2017"
    phones = [
        train_dir / f"{lbl.stem}.jpg"
        for lbl in sorted((labels / "train2017").glob("*.txt"))
        if has_phone(lbl) and f"{lbl.stem}.jpg" not in excluded
    ]
    train_dir.mkdir(parents=True, exist_ok=True)
    print(f"downloading {sum(not f.exists() for f in phones)} of {len(phones)} train2017 images with a phone...")
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(fetch, phones))

    val_dir = root / "images" / "val2017"
    val_imgs = sorted(val_dir.glob("*.jpg"))
    val_phone = [f for f in val_imgs if has_phone(labels / "val2017" / f"{f.stem}.txt")]
    val_neg = [f for f in val_imgs if f not in set(val_phone)]
    rng.shuffle(phones)
    rng.shuffle(val_neg)

    holdout_neg = args.holdout * 2 // 3
    train = phones[args.holdout :] + val_neg[: args.negatives]
    holdout = phones[: args.holdout] + val_neg[args.negatives : args.negatives + holdout_neg]
    test = val_phone + val_neg[args.negatives + holdout_neg : args.negatives + holdout_neg + args.test_negatives]
    calib = phones[args.holdout : args.holdout + args.calib]

    for name, split in (("phone-train", train), ("phone-holdout", holdout), ("phone-test", test), ("phone-calib", calib)):
        write_list(root, f"rbv-{name}.txt", split)

    names = check_det_dataset("coco8.yaml")["names"]  # all 80 classes, same ids as the model
    data = Path("data")
    write_yaml(data / "phone.yaml", "rbv-phone-train.txt", "rbv-phone-holdout.txt", names)
    write_yaml(data / "phone-test.yaml", "rbv-phone-train.txt", "rbv-phone-test.txt", names)
    write_yaml(data / "phone-calib.yaml", "rbv-phone-calib.txt", "rbv-phone-calib.txt", names)
    print(
        f"train {len(train)} ({len(phones) - args.holdout} with phone) | holdout {len(holdout)} | "
        f"test {len(test)} ({len(val_phone)} with phone) | calib {len(calib)}"
    )


if __name__ == "__main__":
    main()
