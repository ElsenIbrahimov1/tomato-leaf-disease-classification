"""Split a folder of class sub-folders into train/val/test (70/15/15)."""
import argparse
import os
import random
import shutil

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def split_dataset(source, dest="datasets/tomato", train=0.70, val=0.15, seed=42):
    if os.path.isdir(dest) and os.listdir(dest):
        raise SystemExit(f"{dest} is not empty. Remove it first to avoid mixing splits.")

    rng = random.Random(seed)
    classes = sorted(d for d in os.listdir(source) if os.path.isdir(os.path.join(source, d)))

    for cname in classes:
        folder = os.path.join(source, cname)
        images = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTS))
        rng.shuffle(images)

        n_train = int(len(images) * train)
        n_val = int(len(images) * val)
        splits = {
            "train": images[:n_train],
            "val": images[n_train:n_train + n_val],
            "test": images[n_train + n_val:],
        }

        for split, files in splits.items():
            out = os.path.join(dest, split, cname)
            os.makedirs(out, exist_ok=True)
            for f in files:
                shutil.copy2(os.path.join(folder, f), os.path.join(out, f))

        print(f"{cname}: " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="folder containing one sub-folder per class")
    parser.add_argument("--dest", default="datasets/tomato")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    split_dataset(args.source, args.dest, seed=args.seed)
