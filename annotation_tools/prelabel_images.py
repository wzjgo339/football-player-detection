# -*- coding: utf-8 -*-
"""Pre-label new images using trained model, export YOLO format labels"""
import sys, io, argparse
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from pathlib import Path
from ultralytics import YOLO

def parse_args():
    p = argparse.ArgumentParser(description="Pre-label new images")
    p.add_argument("--model", default="D:/CV_deepLearning/footballPlayer detetation/runs/detect/runs/detect/football_v4/weights/best.pt")
    p.add_argument("--source", required=True, help="image folder")
    p.add_argument("--output", default="prelabeled", help="output dir")
    p.add_argument("--conf", type=float, default=0.3, help="confidence threshold")
    return p.parse_args()

def main():
    args = parse_args()
    model = YOLO(args.model)
    src, out = Path(args.source), Path(args.output) / "train"
    img_out, lbl_out = out / "images", out / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    images = []
    for ext in ["*.jpg","*.jpeg","*.png"]:
        images.extend(src.glob(ext))
    print(f"Images to label: {len(images)}")
    print(f"Output: {out}/")

    for i, img_path in enumerate(images):
        print(f"[{i+1}/{len(images)}] {img_path.name}")
        results = model(img_path, conf=args.conf, verbose=False)[0]
        import shutil
        shutil.copy2(img_path, img_out / img_path.name)
        height, width = results.orig_shape
        label_path = lbl_out / img_path.with_suffix(".txt").name
        with open(label_path, "w") as f:
            if results.boxes:
                for box in results.boxes:
                    cls_id = int(box.cls[0])
                    x1,y1,x2,y2 = box.xyxy[0].tolist()
                    xc = ((x1+x2)/2)/width
                    yc = ((y1+y2)/2)/height
                    bw = (x2-x1)/width
                    bh = (y2-y1)/height
                    f.write(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
        if results.boxes:
            cls_counts = {}
            for box in results.boxes:
                name = model.names[int(box.cls[0])]
                cls_counts[name] = cls_counts.get(name, 0) + 1
            print(f"  detected: {cls_counts}")

    print(f"\n[Done] Labels saved to {lbl_out}/")
    print("Use LabelImg to correct labels, then merge_corrections.py")

if __name__ == "__main__":
    main()
