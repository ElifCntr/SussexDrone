"""
sanity_check_dataset.py
Validates the YOLO detection subset BEFORE training, so a broken export or a
labelling surprise does not masquerade as a bad model later.

    python sanity_check_dataset.py --data /path/to/data.yaml

What it checks:
  1. data.yaml parses and points at existing train/val/test image folders.
  2. Every image has a matching label file (and flags orphans both ways).
  3. Class counts per split (should be two classes: drone=0, bird=1).
  4. Label sanity: class ids in range, coords normalised to [0, 1].
  5. Object size distribution in PIXELS, per class. This is the key one:
     it cross-checks your stated median (~38px drone, ~40px bird) and tells us
     how badly the default imgsz=640 would shrink these targets.

Depends only on: pyyaml, pillow, numpy (all present in a normal ultralytics env).
"""

import argparse
import os
from collections import defaultdict

import numpy as np
import yaml
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def resolve(base, entry):
    """data.yaml paths may be absolute or relative to the yaml's 'path' root."""
    if os.path.isabs(entry):
        return entry
    return os.path.normpath(os.path.join(base, entry))


def list_images(folder):
    if not os.path.isdir(folder):
        return []
    return [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if os.path.splitext(f)[1].lower() in IMG_EXTS
    ]


def label_path_for(img_path):
    """YOLO convention: .../images/xxx.jpg -> .../labels/xxx.txt"""
    d, fname = os.path.split(img_path)
    stem = os.path.splitext(fname)[0]
    label_dir = d.replace(os.sep + "images", os.sep + "labels")
    return os.path.join(label_dir, stem + ".txt")


def check_split(split_name, img_folder, names):
    print(f"\n=== {split_name} ===")
    images = list_images(img_folder)
    print(f"images folder : {img_folder}")
    print(f"image count   : {len(images)}")
    if not images:
        print("  WARNING: no images found; check the path and extract_yolo output.")
        return

    missing_labels = 0
    empty_labels = 0
    bad_lines = 0
    class_counts = defaultdict(int)
    # pixel sizes: sizes_px[class_id] = list of sqrt(w_px * h_px)
    sizes_px = defaultdict(list)

    # Cache image dimensions to avoid opening the same size twice is not trivial
    # per file, so we just open each once. Fine for a one-off check.
    for img_path in images:
        lbl = label_path_for(img_path)
        if not os.path.exists(lbl):
            missing_labels += 1
            continue

        with open(lbl, "r") as fh:
            lines = [ln.strip() for ln in fh if ln.strip()]
        if not lines:
            empty_labels += 1
            continue

        try:
            with Image.open(img_path) as im:
                W, H = im.size
        except Exception:
            print(f"  WARNING: could not open image {img_path}")
            continue

        for ln in lines:
            parts = ln.split()
            if len(parts) != 5:
                bad_lines += 1
                continue
            try:
                c = int(parts[0])
                x, y, w, h = (float(v) for v in parts[1:])
            except ValueError:
                bad_lines += 1
                continue
            if c < 0 or c >= len(names):
                bad_lines += 1
                continue
            if not all(0.0 <= v <= 1.0 for v in (x, y, w, h)):
                bad_lines += 1
                continue
            class_counts[c] += 1
            sizes_px[c].append(float(np.sqrt((w * W) * (h * H))))

    # Orphan labels (a label file with no matching image)
    orphan_labels = 0
    label_dir = img_folder.replace(os.sep + "images", os.sep + "labels")
    if os.path.isdir(label_dir):
        img_stems = {os.path.splitext(os.path.basename(p))[0] for p in images}
        for f in os.listdir(label_dir):
            if f.endswith(".txt") and os.path.splitext(f)[0] not in img_stems:
                orphan_labels += 1

    print(f"missing labels: {missing_labels}")
    print(f"empty labels  : {empty_labels}  (frames with no objects; may be valid)")
    print(f"orphan labels : {orphan_labels}")
    print(f"malformed lines: {bad_lines}")
    print("class counts (objects):")
    for c in sorted(names):
        cname = names[c] if isinstance(names, dict) else names[c]
        print(f"  {c} {cname:8s}: {class_counts.get(c, 0)}")

    print("object size, sqrt(w*h) in pixels:")
    for c in sorted(sizes_px):
        arr = np.array(sizes_px[c])
        cname = names[c] if isinstance(names, dict) else names[c]
        print(
            f"  {c} {cname:8s}: median {np.median(arr):6.1f}  "
            f"p10 {np.percentile(arr, 10):6.1f}  p90 {np.percentile(arr, 90):6.1f}  "
            f"min {arr.min():5.1f}  max {arr.max():6.1f}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to data.yaml")
    args = ap.parse_args()

    with open(args.data, "r") as fh:
        cfg = yaml.safe_load(fh)

    root = cfg.get("path", os.path.dirname(os.path.abspath(args.data)))
    names = cfg.get("names")
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}
    print("data.yaml root:", root)
    print("classes       :", names)

    for split in ("train", "val", "test"):
        entry = cfg.get(split)
        if entry is None:
            print(f"\n=== {split} ===\n  not defined in data.yaml")
            continue
        folder = resolve(root, entry)
        # data.yaml often points at the images folder directly, or a txt list.
        if folder.endswith(".txt"):
            print(f"\n=== {split} ===\n  list file, not a folder: {folder}")
            print("  (this script expects an images/ folder; adapt if you use list files)")
            continue
        check_split(split, folder, names)


if __name__ == "__main__":
    main()