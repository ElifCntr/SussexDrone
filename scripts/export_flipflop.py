"""Flip-flop figure: consecutive dji_sky_007 crops with alternating class."""
import argparse, json, os
from PIL import Image, ImageDraw, ImageFont

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="runs/predictions_test_v2/dji_sky_007_preds.json")
    ap.add_argument("--images", required=True, help="images/test folder")
    ap.add_argument("--frames", default="16,18,19,20")
    ap.add_argument("--win", type=int, default=140, help="crop half-size px")
    ap.add_argument("--out", default="runs/fig_flipflop_dji_sky_007.png")
    args = ap.parse_args()

    d = json.load(open(args.preds))
    byidx = {f["frame_idx"]: f for f in d["frames"]}
    names = {0: "drone", 1: "bird"}
    frames = [int(x) for x in args.frames.split(",")]
    tiles = []
    for fi in frames:
        fr = byidx[fi]
        det = max([x for x in fr["detections"] if x["conf"] >= 0.25],
                  key=lambda x: x["conf"], default=None)
        img = Image.open(os.path.join(args.images, f"{d['video']}_f{fi:06d}.jpg"))
        if det is None:
            print(f"frame {fi}: no det >=0.25, skipped"); continue
        x1, y1, x2, y2 = det["box_xyxy"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w = args.win
        crop = img.crop((max(cx-w, 0), max(cy-w, 0), cx+w, cy+w)).resize((420, 420), Image.LANCZOS)
        dr = ImageDraw.Draw(crop)
        sc = 420 / (2 * w)
        bx = [(x1-(cx-w))*sc, (y1-(cy-w))*sc, (x2-(cx-w))*sc, (y2-(cy-w))*sc]
        dr.rectangle(bx, outline="yellow", width=3)
        label = f"frame {fi}: {names[det['cls']]} {det['conf']:.2f}"
        dr.rectangle([0, 0, 420, 34], fill=(0, 0, 0, 180))
        try: font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        except Exception: font = ImageFont.load_default()
        dr.text((8, 6), label, fill="white", font=font)
        tiles.append(crop)
        print(label)
    canvas = Image.new("RGB", (len(tiles) * 424 - 4, 420), "white")
    for i, t in enumerate(tiles): canvas.paste(t, (i * 424, 0))
    canvas.save(args.out)
    print("saved:", args.out)

if __name__ == "__main__":
    main()