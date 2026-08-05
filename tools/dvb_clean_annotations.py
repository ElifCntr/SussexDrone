"""Clip DvB annotations to frame bounds. Pre-processing pass only:
extract_yolo.py is untouched, so the SussexDrone path is unchanged.
Unmodified lines are emitted verbatim (clean input => byte-identical output)."""
import argparse, os, cv2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tot = clipped = dropped = 0
    changed_files = 0
    for f in sorted(os.listdir(args.annotations)):
        if not f.endswith(".txt"):
            continue
        stem = f[:-4]
        vid = next((os.path.join(args.videos, stem + e)
                    for e in (".mp4", ".MP4", ".avi", ".mov", ".MOV", ".mpg")
                    if os.path.exists(os.path.join(args.videos, stem + e))), None)
        if vid is None:
            print(f"WARNING: no video for {stem}, file copied unmodified")
            open(os.path.join(args.out, f), "w").write(
                open(os.path.join(args.annotations, f)).read())
            continue
        cap = cv2.VideoCapture(vid)
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        out_lines, file_changed = [], False
        for raw in open(os.path.join(args.annotations, f)):
            line = raw.rstrip("\n")
            p = line.split()
            ok = len(p) >= 2
            try:
                fi, n = (int(p[0]), int(p[1])) if ok else (None, None)
            except ValueError:
                ok = False
            if not ok or len(p) < 2 + 5 * n:
                out_lines.append(line); continue
            kept, line_changed = [], False
            for i in range(n):
                b = 2 + i * 5
                x, y, w, h = (float(v) for v in p[b:b + 4]); cls = p[b + 4]
                tot += 1
                x1, y1 = max(x, 0.0), max(y, 0.0)
                x2, y2 = min(x + w, W), min(y + h, H)
                nw, nh = x2 - x1, y2 - y1
                if nw <= 0 or nh <= 0:
                    dropped += 1; line_changed = True; continue
                if (x1, y1, nw, nh) != (x, y, w, h):
                    clipped += 1; line_changed = True
                    kept.append(f"{int(x1)} {int(y1)} {int(nw)} {int(nh)} {cls}")
                else:
                    kept.append(" ".join(p[b:b + 5]))
            if line_changed:
                file_changed = True
                out_lines.append(" ".join([str(fi), str(len(kept))] + kept))
            else:
                out_lines.append(line)
        if file_changed:
            changed_files += 1
            print(f"  modified: {f}")
            open(os.path.join(args.out, f), "w").write("\n".join(out_lines) + "\n")
        else:
            open(os.path.join(args.out, f), "wb").write(
                open(os.path.join(args.annotations, f), "rb").read())
    print(f"\nboxes total {tot}, clipped {clipped}, dropped(zero-area) {dropped}, "
          f"files modified {changed_files}")

if __name__ == "__main__":
    main()