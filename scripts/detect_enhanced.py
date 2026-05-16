# -*- coding: utf-8 -*-
"""Enhanced football detection with high-res and tiled inference"""
import argparse, os
from pathlib import Path
import cv2, numpy as np, torch
from ultralytics import YOLO

CLASS_NAMES = ["ball", "goalkeeper", "player", "referee"]
CLASS_COLORS = [(255, 255, 0), (0, 255, 0), (255, 0, 0), (0, 255, 255)]

def parse_args():
    p = argparse.ArgumentParser(description="Enhanced football detection")
    p.add_argument("--model", default="runs/detect/runs/detect/football_v4/weights/best.pt")
    p.add_argument("--source", required=True)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--conf", type=float, default=0.40)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--tile", action="store_true", help="enable tiled inference")
    p.add_argument("--tile-size", type=int, default=640)
    p.add_argument("--tile-overlap", type=float, default=0.25)
    return p.parse_args()

def nms(boxes, scores, iou_thresh=0.5):
    if len(boxes) == 0: return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        ovr = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        ovr /= areas[i] + areas[order[1:]] - ovr
        order = order[np.where(ovr <= iou_thresh)[0] + 1]
    return keep

def tiled_inference(model, img, tile_size, overlap, conf, iou, imgsz):
    h, w = img.shape[:2]
    stride = int(tile_size * (1 - overlap))
    all_boxes, all_scores, all_cls = [], [], []
    tiles = [(x, y, min(x+tile_size,w), min(y+tile_size,h))
             for y in range(0, h, stride) for x in range(0, w, stride)]
    for x1, y1, x2, y2 in tiles:
        tile = img[y1:y2, x1:x2]
        if tile.shape[0] < 32 or tile.shape[1] < 32: continue
        results = model(tile, imgsz=imgsz, conf=conf, iou=iou, verbose=False, agnostic_nms=True)[0]
        if results.boxes is None: continue
        for box in results.boxes:
            bx1, by1, bx2, by2 = map(float, box.xyxy[0])
            all_boxes.append([bx1+x1, by1+y1, bx2+x1, by2+y1])
            all_scores.append(float(box.conf[0]))
            all_cls.append(int(box.cls[0]))
    if not all_boxes: return [], [], []
    all_boxes, all_scores, all_cls = map(np.array, [all_boxes, all_scores, all_cls])
    final = []
    for c in set(all_cls):
        mask = all_cls == c
        keep = nms(all_boxes[mask], all_scores[mask], iou)
        for k in keep:
            final.append((all_boxes[mask][k], all_scores[mask][k], c))
    return ([f[0] for f in final], [f[1] for f in final], [f[2] for f in final]) if final else ([],[],[])

def main():
    args = parse_args()
    model = YOLO(args.model)
    source = Path(args.source)
    files = [source] if source.is_file() else list(source.glob("*.jpg")) + list(source.glob("*.jpeg")) + list(source.glob("*.png"))
    for img_path in files:
        img = cv2.imread(str(img_path))
        if img is None: continue
        if args.tile:
            boxes, scores, cls_ids = tiled_inference(model, img, args.tile_size, args.tile_overlap, args.conf, args.iou, args.imgsz)
        else:
            results = model(img, imgsz=args.imgsz, conf=args.conf, iou=args.iou, verbose=False, agnostic_nms=True)[0]
            boxes = [b.xyxy[0].tolist() for b in results.boxes] if results.boxes else []
            scores = [float(b.conf[0]) for b in results.boxes] if results.boxes else []
            cls_ids = [int(b.cls[0]) for b in results.boxes] if results.boxes else []
        img_out = img.copy()
        stats = {c: 0 for c in CLASS_NAMES}
        for box, score, cls_id in zip(boxes, scores, cls_ids):
            if cls_id >= len(CLASS_NAMES): continue
            stats[CLASS_NAMES[cls_id]] += 1
            x1, y1, x2, y2 = map(int, box)
            color = CLASS_COLORS[cls_id]
            cv2.rectangle(img_out, (x1, y1), (x2, y2), color, 2)
            label = f"{CLASS_NAMES[cls_id]}:{score:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(img_out, (x1, y1-th-10), (x1+tw, y1), color, -1)
            cv2.putText(img_out, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
        out_dir = Path("runs/detect/enhanced"); out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / img_path.name
        cv2.imwrite(str(out_path), img_out)
        info = f"ball:{stats['ball']} gk:{stats['goalkeeper']} player:{stats['player']} ref:{stats['referee']}"
        print(f"[{img_path.name}] {info}")
    print("\n[Done]")

if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
