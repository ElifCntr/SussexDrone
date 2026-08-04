"""Save raw per-frame predictions at low confidence, one JSON per video."""
import argparse, csv, json, os
from collections import defaultdict
from ultralytics import YOLO

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True, help="images/test folder")
    ap.add_argument("--manifest", required=True, help="manifest_v2.csv (for fps)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--video", default=None, help="limit to one video (sample mode)")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    fps = {}
    with open(args.manifest) as fh:
        for r in csv.DictReader(fh):
            fps[r["new_filename"].rsplit(".", 1)[0]] = float(r["fps"])

    groups = defaultdict(list)
    for f in sorted(os.listdir(args.images)):
        stem, ext = os.path.splitext(f)
        if ext.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        vid, _, idx = stem.rpartition("_")
        idx = idx.lstrip("f")
        if not vid or not idx.isdigit():
            print(f"cannot parse frame name: {f}"); return
        groups[vid].append((int(idx), os.path.join(args.images, f)))

    if args.video:
        if args.video not in groups:
            print(f"{args.video} not found; e.g.: {sorted(groups)[:5]}"); return
        groups = {args.video: groups[args.video]}

    os.makedirs(args.out, exist_ok=True)
    model = YOLO(args.weights)
    for vid, frames in sorted(groups.items()):
        frames.sort()
        out = {"video": vid, "fps": fps.get(vid), "weights": args.weights,
               "imgsz": args.imgsz, "conf_threshold": args.conf, "frames": []}
        for idx, path in frames:
            r = model.predict(path, imgsz=args.imgsz, conf=args.conf,
                              device=args.device, verbose=False)[0]
            dets = [{"box_xyxy": [round(v, 2) for v in b.xyxy[0].tolist()],
                     "cls": int(b.cls), "conf": round(float(b.conf), 6)}
                    for b in r.boxes]
            out["frames"].append({"frame_idx": idx, "detections": dets})
        p = os.path.join(args.out, vid + "_preds.json")
        json.dump(out, open(p, "w"))
        n = sum(len(fr["detections"]) for fr in out["frames"])
        print(f"{vid}: {len(out['frames'])} frames, {n} detections -> {p}")

if __name__ == "__main__":
    main()