"""Bird-attributed drone-FP rate: whole test, bird-containing videos, co-occurrence videos."""
import argparse, csv, json, os
import numpy as np

def iou(a, b):
    ix1 = np.maximum(a[0], b[:, 0]); iy1 = np.maximum(a[1], b[:, 1])
    ix2 = np.minimum(a[2], b[:, 2]); iy2 = np.minimum(a[3], b[:, 3])
    inter = np.maximum(ix2 - ix1, 0) * np.maximum(iy2 - iy1, 0)
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[:,2]-b[:,0])*(b[:,3]-b[:,1]) - inter
    return inter / np.maximum(ua, 1e-9)

CO_TEST = {"fuji_mixed_001", "fuji_grass_026", "fuji_grass_027",
           "fuji_grass_041", "gopro_grass_005", "gopro_grass_006"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    res = {r["new_filename"].rsplit(".", 1)[0]: tuple(map(int, r["resolution"].split("x")))
           for r in csv.DictReader(open(args.manifest))}

    stats = {}  # vid -> (has_bird, total_fp, bird_fp)
    for f in sorted(os.listdir(args.preds)):
        if not f.endswith("_preds.json"): continue
        d = json.load(open(os.path.join(args.preds, f)))
        vid = d["video"]; W, H = res[vid]
        has_bird = False; tot = bird = 0
        for fr in d["frames"]:
            lbl = os.path.join(args.labels, f"{vid}_f{fr['frame_idx']:06d}.txt")
            gd, gb = [], []
            if os.path.exists(lbl):
                for ln in open(lbl):
                    p = ln.split()
                    if len(p) != 5: continue
                    c = int(p[0]); x, y, w_, h_ = map(float, p[1:])
                    bw, bh = w_ * W, h_ * H
                    box = [x*W - bw/2, y*H - bh/2, x*W + bw/2, y*H + bh/2]
                    (gd if c == 0 else gb).append(box)
            if gb: has_bird = True
            gd_a = np.array(gd, float).reshape(-1, 4)
            gb_a = np.array(gb, float).reshape(-1, 4)
            used = set()
            for dd in sorted([x for x in fr["detections"]
                              if x["cls"] == 0 and x["conf"] >= args.conf],
                             key=lambda x: -x["conf"]):
                box = np.array(dd["box_xyxy"], float)
                matched = False
                if len(gd_a):
                    ious = iou(box, gd_a)
                    for i in np.argsort(-ious):
                        if ious[i] >= 0.5 and i not in used:
                            used.add(int(i)); matched = True; break
                if not matched:
                    tot += 1
                    if len(gb_a) and iou(box, gb_a).max() >= 0.1: bird += 1
        stats[vid] = (has_bird, tot, bird)

    def report(name, vids):
        t = sum(stats[v][1] for v in vids); b = sum(stats[v][2] for v in vids)
        print(f"{name:28s} videos={len(vids):2d}  drone FPs={t:6d}  "
              f"bird-overlap={b:4d}  rate={100*b/max(t,1):.2f}%")

    allv = sorted(stats)
    report("whole test", allv)
    report("bird-containing videos", [v for v in allv if stats[v][0]])
    report("co-occurrence videos", [v for v in allv if v in CO_TEST])

if __name__ == "__main__":
    main()