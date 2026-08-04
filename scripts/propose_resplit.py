"""Precondition 1 follow-up: per-session stats and a candidate re-split."""
import os, csv, argparse
from collections import defaultdict

def count_boxes(ann_path):
    drone = bird = 0
    co = False
    with open(ann_path) as fh:
        for line in fh:
            p = line.split()
            if len(p) < 2:
                continue
            try:
                n = int(p[1])
            except ValueError:
                continue
            frame = {"drone": 0, "bird": 0}
            for i in range(n):
                b = 2 + i * 5
                if b + 4 < len(p):
                    c = p[b + 4].lower()
                    if c in frame:
                        frame[c] += 1
            drone += frame["drone"]; bird += frame["bird"]
            if frame["drone"] and frame["bird"]:
                co = True
    return drone, bird, co

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args()
    ann_dir = os.path.join(args.dataset, "annotations")

    stats = {}   # stem -> (drone, bird, co)
    for f in sorted(os.listdir(ann_dir)):
        if f.endswith(".txt"):
            stem = os.path.splitext(f)[0]
            stats[stem] = count_boxes(os.path.join(ann_dir, f))

    rows = []
    with open(os.path.join(args.dataset, "manifest.csv")) as fh:
        for r in csv.DictReader(fh):
            stem = os.path.splitext(r["new_filename"])[0]
            if r["detection_split"]:
                d, b, co = stats.get(stem, (0, 0, False))
                rows.append(dict(stem=stem, session=r["session"],
                                 split=r["detection_split"], drone=d, bird=b, co=co))

    def totals(rs):
        t = defaultdict(lambda: [0, 0, 0, 0])  # split -> vids, drone, bird, co-vids
        for r in rs:
            t[r["split"]][0] += 1; t[r["split"]][1] += r["drone"]
            t[r["split"]][2] += r["bird"]; t[r["split"]][3] += r["co"]
        return t

    def show(title, t):
        print(f"\n{title}")
        print(f"{'split':6s} {'videos':>6s} {'drone':>8s} {'bird':>7s} {'co-vids':>7s}")
        for s in ("train", "val", "test"):
            v = t[s]
            print(f"{s:6s} {v[0]:6d} {v[1]:8d} {v[2]:7d} {v[3]:7d}")

    show("CURRENT detection split:", totals(rows))

    co_sessions = {r["session"] for r in rows if r["co"]}
    print(f"\nSessions containing co-occurrence videos: {len(co_sessions)}")
    for s in sorted(co_sessions):
        members = [r for r in rows if r["session"] == s]
        print(f"  session {s}: "
              + ", ".join(f"{m['stem']}({m['split']},d{m['drone']},b{m['bird']}"
                          + (",CO" if m["co"] else "") + ")" for m in members))

    # Scenario A: every co-occurrence session wholly into test
    moved = []
    for r in rows:
        r2 = dict(r)
        if r["session"] in co_sessions and r["split"] != "test":
            r2["split"] = "test"; moved.append(r["stem"])
        r2.setdefault("split", r["split"])
        r2["stem"] = r["stem"]
        r2["drone"], r2["bird"], r2["co"] = r["drone"], r["bird"], r["co"]
        r2["session"] = r["session"]
        moved_rows = r2
    scenario = [dict(r, split=("test" if r["session"] in co_sessions else r["split"]))
                for r in rows]
    show("SCENARIO A (all co-occurrence sessions -> test):", totals(scenario))
    print(f"\nVideos moved to test: {sum(1 for r in rows if r['session'] in co_sessions and r['split'] != 'test')}")

if __name__ == "__main__":
    main()