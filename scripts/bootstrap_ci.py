"""Bootstrap-over-videos CIs for baseline test metrics, from the 0.001 archive.
B resamples of the 38 test videos with replacement; percentile method."""
import argparse, csv, json, os
import numpy as np

BIN_EDGES = [16, 32, 48, 64, 80, 96]
BIN_NAMES = ["<16", "16-32", "32-48", "48-64", "64-80", "80-96", ">96"]

def bin_of(s):
    for i, e in enumerate(BIN_EDGES):
        if s < e: return i
    return len(BIN_EDGES)

def iou(a, b):
    ix1 = np.maximum(a[0], b[:, 0]); iy1 = np.maximum(a[1], b[:, 1])
    ix2 = np.minimum(a[2], b[:, 2]); iy2 = np.minimum(a[3], b[:, 3])
    inter = np.maximum(ix2 - ix1, 0) * np.maximum(iy2 - iy1, 0)
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[:,2]-b[:,0])*(b[:,3]-b[:,1]) - inter
    return inter / np.maximum(ua, 1e-9)

def ap_101(conf, tp, n_gt):
    if n_gt == 0: return np.nan
    if len(conf) == 0: return 0.0
    o = np.argsort(-conf); t = tp[o]
    tc, fc = np.cumsum(t), np.cumsum(1 - t)
    rec = tc / n_gt; prec = tc / np.maximum(tc + fc, 1e-9)
    ap = 0.0
    for x in np.linspace(0, 1, 101):
        m = prec[rec >= x]
        ap += (m.max() if m.size else 0.0) / 101
    return ap

def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--preds", required=True)
    pa.add_argument("--labels", required=True)
    pa.add_argument("--manifest", required=True)
    pa.add_argument("--B", type=int, default=1000)
    pa.add_argument("--seed", type=int, default=0)
    pa.add_argument("--out", default="runs/bootstrap_ci_v2")
    args = pa.parse_args()

    res = {r["new_filename"].rsplit(".", 1)[0]: tuple(map(int, r["resolution"].split("x")))
           for r in csv.DictReader(open(args.manifest))}

    # per video, per class: conf array, matched-bin array (-1 = FP), n_gt overall, n_gt per bin
    rec = {}
    for f in sorted(os.listdir(args.preds)):
        if not f.endswith("_preds.json"): continue
        d = json.load(open(os.path.join(args.preds, f)))
        vid = d["video"]; W, H = res[vid]
        per_cls = {c: {"conf": [], "mbin": [], "ngt": 0,
                       "ngt_bin": np.zeros(7, int)} for c in (0, 1)}
        for fr in d["frames"]:
            lbl = os.path.join(args.labels, f"{vid}_f{fr['frame_idx']:06d}.txt")
            gts = {0: [], 1: []}
            if os.path.exists(lbl):
                for ln in open(lbl):
                    p = ln.split()
                    if len(p) != 5: continue
                    c = int(p[0]); x, y, w_, h_ = map(float, p[1:])
                    bw, bh = w_ * W, h_ * H
                    gts[c].append(([x*W - bw/2, y*H - bh/2, x*W + bw/2, y*H + bh/2],
                                   bin_of(np.sqrt(bw * bh))))
            for c in (0, 1):
                g = gts[c]
                per_cls[c]["ngt"] += len(g)
                for _, b in g: per_cls[c]["ngt_bin"][b] += 1
                boxes = np.array([x[0] for x in g], float).reshape(-1, 4)
                used = set()
                for dd in sorted([x for x in fr["detections"] if x["cls"] == c],
                                 key=lambda x: -x["conf"]):
                    mb = -1
                    if len(g):
                        ious = iou(np.array(dd["box_xyxy"], float), boxes)
                        best, bi = -1.0, -1
                        for i in range(len(g)):
                            if i not in used and ious[i] > best: best, bi = ious[i], i
                        if best >= 0.5: used.add(bi); mb = g[bi][1]
                    per_cls[c]["conf"].append(dd["conf"])
                    per_cls[c]["mbin"].append(mb)
        for c in (0, 1):
            per_cls[c]["conf"] = np.array(per_cls[c]["conf"])
            per_cls[c]["mbin"] = np.array(per_cls[c]["mbin"], int)
        rec[vid] = per_cls
    vids = sorted(rec)
    print(f"loaded {len(vids)} videos; bootstrapping B={args.B}, seed={args.seed}")

    def metrics(sample):
        out = {}
        for c, nm in ((0, "drone"), (1, "bird")):
            conf = np.concatenate([rec[v][c]["conf"] for v in sample])
            mbin = np.concatenate([rec[v][c]["mbin"] for v in sample])
            ngt = sum(rec[v][c]["ngt"] for v in sample)
            out[nm] = ap_101(conf, (mbin >= 0).astype(float), ngt)
        out["mAP50"] = np.nanmean([out["drone"], out["bird"]])
        for b, bn in enumerate(BIN_NAMES):
            conf = np.concatenate([rec[v][0]["conf"] for v in sample])
            mbin = np.concatenate([rec[v][0]["mbin"] for v in sample])
            ngt = sum(int(rec[v][0]["ngt_bin"][b]) for v in sample)
            keep = (mbin == b) | (mbin == -1)   # in-bin TPs + FPs; other-bin matches ignored
            out[f"drone_{bn}"] = ap_101(conf[keep], (mbin[keep] == b).astype(float), ngt)
        return out

    point = metrics(vids)
    rng = np.random.default_rng(args.seed)
    boots = []
    for _ in range(args.B):
        boots.append(metrics([vids[i] for i in rng.integers(0, len(vids), len(vids))]))
    keys = list(point.keys())
    print(f"\n{'metric':14s} {'point':>7s} {'lo95':>7s} {'hi95':>7s} {'undef%':>7s}")
    summary = {}
    for k in keys:
        arr = np.array([b[k] for b in boots], float)
        und = 100 * np.mean(np.isnan(arr))
        lo, hi = np.nanpercentile(arr, [2.5, 97.5])
        summary[k] = {"point": None if np.isnan(point[k]) else round(float(point[k]), 4),
                      "lo95": round(float(lo), 4), "hi95": round(float(hi), 4),
                      "undefined_pct": round(float(und), 2)}
        print(f"{k:14s} {point[k]:7.4f} {lo:7.4f} {hi:7.4f} {und:7.2f}")
    json.dump({"B": args.B, "seed": args.seed, "method": "percentile 2.5/97.5",
               "unit": "video (38 test videos, resampled with replacement)",
               "metrics": summary}, open(args.out + ".json", "w"), indent=2)
    print(f"\nsaved {args.out}.json")

if __name__ == "__main__":
    main()