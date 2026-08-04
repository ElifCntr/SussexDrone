"""Precondition 1: count same-frame drone-bird co-occurrence videos per split."""
import os, argparse
from collections import defaultdict

def video_cooccurs(ann_path):
    """True if any frame has at least one drone AND one bird box."""
    with open(ann_path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                n = int(parts[1])
            except ValueError:
                continue
            classes = set()
            # each object is 5 fields: x y w h class
            for i in range(n):
                base = 2 + i * 5
                if base + 4 < len(parts):
                    classes.add(parts[base + 4].lower())
            if "drone" in classes and "bird" in classes:
                return True
    return False

def load_split(splits_dir, name):
    p = os.path.join(splits_dir, name)
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return [ln.strip() for ln in fh if ln.strip()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="path to SussexDrone_build")
    args = ap.parse_args()
    ann_dir = os.path.join(args.dataset, "annotations")
    splits_dir = os.path.join(args.dataset, "splits")

    # which videos co-occur, over the entire dataset
    co = set()
    for f in sorted(os.listdir(ann_dir)):
        if not f.endswith(".txt"):
            continue
        stem = os.path.splitext(f)[0]
        if video_cooccurs(os.path.join(ann_dir, f)):
            co.add(stem)

    print(f"TOTAL co-occurrence videos in dataset: {len(co)}")
    for v in sorted(co):
        print(f"  {v}")

    for subset in ("detection", "trajectory"):
        print(f"\n=== {subset} subset ===")
        assigned = set()
        for split in ("train", "val", "test"):
            vids = load_split(splits_dir, f"{subset}_{split}.txt")
            if vids is None:
                print(f"  {split}: split file not found")
                continue
            stems = {os.path.splitext(os.path.basename(v))[0] for v in vids}
            assigned |= stems
            hits = sorted(co & stems)
            print(f"  {split:5s}: {len(hits)} co-occurrence videos of {len(stems)} total")
            for h in hits:
                print(f"         {h}")
        missed = co - assigned
        if missed:
            print(f"  (co-occurrence videos not in this subset: {len(missed)})")

if __name__ == "__main__":
    main()