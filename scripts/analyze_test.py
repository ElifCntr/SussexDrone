"""Frozen-protocol analysis: per-bin AP, per-session AP, bird-attributed FPs.
Reads the 0.001-conf prediction JSONs + YOLO labels. IoU 0.5, 101-pt AP."""
import argparse, csv, json, os
import numpy as np
from collections import defaultdict

BIN_EDGES = [16, 32, 48, 64, 80, 96]
BIN_NAMES = ["<16", "16-32", "32-48", "48-64", "64-80", "80-96", ">96"]

def bin_of(s):
    for i, e in enumerate(BIN_EDGES):
        if s < e: return i
    return len(BIN_EDGES)

def iou(a, b):
    ix1 = np.maximum(a[0], b[:, 0]); iy1 = np.maximum(a[1], b[:, 1])
    ix2 = np.minimum(a[2], b[:, 2]); iy2 = np.minimum(a[3], b[:, 3])
    iw = np.maximum(ix2 - ix1, 0); ih = np.maximum(iy2 - iy1, 0)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[:,2]-b[:,0])*(b[:,3]-b[:,1]) - inter
    return inter / np.maximum(ua, 1e-9)

def ap_101(tp, conf, n_gt):
    if n_gt == 0: return float("nan")
    if len(conf) == 0: return 0.0
    o = np.argsort(-np.array(conf)); t = np.array(tp, float)[o]
    tc, fc = np.cumsum(t), np.cumsum(1 - t)
    rec = tc / n_gt; prec = tc / np.maximum(tc + fc, 1e-9)
    ap = 0.0
    for x in np.linspace(0, 1, 101):
        m = prec[rec >= x]
        ap += (m.max() if m.size else 0.0) / 101
    return ap

def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--preds", required=True)
    ap_.add_argument("--labels", required=True, help="labels/test folder")
    ap_.add_argument("--manifest", required=True)
    ap_.add_argument("--fp_conf", type=float, default=0.25)
    ap_.add_argument("--out", default="analysis_test_v2")
    args = ap_.parse_args()

    res, sess = {}, {}
    for r in csv.DictReader(open(args.manifest)):
        stem = r["new_filename"].rsplit(".", 1)[0]
        w, h = r["resolution"].split("x"); res[stem] = (int(w), int(h))
        sess[stem] = r["session"]

    # data[video] = {frame: {"gt": [(cls,x1,y1,x2,y2,bin)], "det": [(cls,conf,x1..y2)]}}
    data = {}
    for f in sorted(os.listdir(args.preds)):
        if not f.endswith("_preds.json"): continue
        d = json.load(open(os.path.join(args.preds, f)))
        vid = d["video"]; W, H = res[vid]
        frames = {}
        for fr in d["frames"]:
            idx = fr["frame_idx"]
            lbl = os.path.join(args.labels, f"{vid}_f{idx:06d}.txt")
            gt = []
            if os.path.exists(lbl):
                for ln in open(lbl):
                    p = ln.split()
                    if len(p) != 5: continue
                    c = int(p[0]); x, y, w_, h_ = map(float, p[1:])
                    bw, bh = w_ * W, h_ * H
                    gt.append((c, (x*W - bw/2), (y*H - bh/2),
                               (x*W + bw/2), (y*H + bh/2), bin_of(np.sqrt(bw*bh))))
            det = [(dd["cls"], dd["conf"], *dd["box_xyxy"]) for dd in fr["detections"]]
            frames[idx] = {"gt": gt, "det": det}
        data[vid] = frames

    def evaluate(videos, cls, bin_id=None):
        tp, conf, n_gt = [], [], 0
        for v in videos:
            for fr in data[v].values():
                g = [x for x in fr["gt"] if x[0] == cls]
                keep = [i for i, x in enumerate(g) if bin_id is None or x[5] == bin_id]
                n_gt += len(keep)
                boxes = np.array([x[1:5] for x in g], float).reshape(-1, 4)
                used = set()
                for d in sorted([d for d in fr["det"] if d[0] == cls],
                                key=lambda d: -d[1]):
                    if len(g) == 0: tp.append(0); conf.append(d[1]); continue
                    ious = iou(np.array(d[2:6], float), boxes)
                    best = -1; bi = -1
                    for i in range(len(g)):
                        if i not in used and ious[i] > best: best, bi = ious[i], i
                    if best >= 0.5:
                        used.add(bi)
                        if bin_id is None or g[bi][5] == bin_id:
                            tp.append(1); conf.append(d[1])
                        # matched an out-of-bin GT: det ignored for this bin
                    else:
                        tp.append(0); conf.append(d[1])
        return ap_101(tp, conf, n_gt), n_gt

    vids = sorted(data)
    out = {"protocol": "IoU 0.5, 101-pt AP, challenge bins sqrt(area) px",
           "overall": {}, "bins": {}, "sessions": {}, "bird_attributed_fp": {}}

    for cls, name in ((0, "drone"), (1, "bird")):
        a, n = evaluate(vids, cls)
        out["overall"][name] = {"ap50": round(a, 4), "n_gt": n}
        print(f"{name} AP@0.5 = {a:.4f} (n={n})")

    print(f"\n{'bin':7s} {'drone AP':>9s} {'n':>7s}   {'bird AP':>8s} {'n':>6s}")
    for b, bn in enumerate(BIN_NAMES):
        da, dn = evaluate(vids, 0, b); ba, bn_ = evaluate(vids, 1, b)
        out["bins"][bn] = {"drone_ap50": None if np.isnan(da) else round(da, 4),
                           "drone_n": dn,
                           "bird_ap50": None if np.isnan(ba) else round(ba, 4),
                           "bird_n": bn_}
        print(f"{bn:7s} {da:9.4f} {dn:7d}   {ba:8.4f} {bn_:6d}")

    print(f"\nper-session drone AP@0.5:")
    by_sess = defaultdict(list)
    for v in vids: by_sess[sess[v]].append(v)
    for s, vv in sorted(by_sess.items()):
        a, n = evaluate(vv, 0)
        out["sessions"][s] = {"videos": len(vv), "drone_ap50": None if np.isnan(a) else round(a, 4), "n_gt": n}
        print(f"  {s:28s} {len(vv):2d} vids  AP {a if not np.isnan(a) else float('nan'):.4f}  n={n}")

    # bird-attributed drone FPs at operating threshold
    tot_fp = bird_fp = 0
    for v in vids:
        for fr in data[v].values():
            g_d = np.array([x[1:5] for x in fr["gt"] if x[0] == 0], float).reshape(-1, 4)
            g_b = np.array([x[1:5] for x in fr["gt"] if x[0] == 1], float).reshape(-1, 4)
            used = set()
            for d in sorted([d for d in fr["det"] if d[0] == 0 and d[1] >= args.fp_conf],
                            key=lambda d: -d[1]):
                box = np.array(d[2:6], float)
                matched = False
                if len(g_d):
                    ious = iou(box, g_d)
                    for i in np.argsort(-ious):
                        if ious[i] >= 0.5 and i not in used:
                            used.add(int(i)); matched = True; break
                if not matched:
                    tot_fp += 1
                    if len(g_b) and iou(box, g_b).max() >= 0.1: bird_fp += 1
    out["bird_attributed_fp"] = {"conf_threshold": args.fp_conf,
        "total_drone_fp": tot_fp, "bird_overlap_fp": bird_fp,
        "rate": round(bird_fp / tot_fp, 4) if tot_fp else None}
    print(f"\ndrone FPs @conf>={args.fp_conf}: {tot_fp}, bird-overlap: {bird_fp} "
          f"({100*bird_fp/max(tot_fp,1):.2f}%)")

    json.dump(out, open(args.out + ".json", "w"), indent=2)
    with open(args.out + "_bins.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["bin", "drone_ap50", "drone_n", "bird_ap50", "bird_n"])
        for bn in BIN_NAMES:
            r = out["bins"][bn]; w.writerow([bn, r["drone_ap50"], r["drone_n"], r["bird_ap50"], r["bird_n"]])
    print(f"\nraw dumps: {args.out}.json, {args.out}_bins.csv")

if __name__ == "__main__":
    main()