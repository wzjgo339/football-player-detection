# -*- coding: utf-8 -*-
"""Detect football objects in GIF using enhanced inference (high-res + tiled)"""
import argparse, os, tempfile, math
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from ultralytics import YOLO

CLASS_NAMES = ["ball", "goalkeeper", "player", "referee"]
CLASS_COLORS = [(255, 255, 0), (0, 255, 0), (255, 0, 0), (0, 255, 255)]

def parse_args():
    p = argparse.ArgumentParser(description="Detect objects in GIF (enhanced)")
    p.add_argument("--model", default="runs/detect/runs/detect/football_v4/weights/best.pt")
    p.add_argument("--source", required=True, help="input GIF path")
    p.add_argument("--conf", type=float, default=0.40)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--tile", action="store_true", help="enable tiled inference")
    p.add_argument("--tile-size", type=int, default=640)
    p.add_argument("--tile-overlap", type=float, default=0.25)
    p.add_argument("--output", default=None, help="output GIF path")
    p.add_argument("--fps-scale", type=float, default=1.0)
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

def infer_enhanced(model, np_img, imgsz, conf, iou, tile, tile_size, tile_overlap):
    """Same inference logic as detect_enhanced.py"""
    h, w = np_img.shape[:2]
    if tile:
        stride = int(tile_size * (1 - tile_overlap))
        all_boxes, all_scores, all_cls = [], [], []
        tiles = [(x, y, min(x+tile_size,w), min(y+tile_size,h))
                 for y in range(0, h, stride) for x in range(0, w, stride)]
        for x1, y1, x2, y2 in tiles:
            tile_img = np_img[y1:y2, x1:x2]
            if tile_img.shape[0] < 32 or tile_img.shape[1] < 32: continue
            results = model(tile_img, imgsz=imgsz, conf=conf, iou=iou, verbose=False, agnostic_nms=True)[0]
            if results.boxes is None: continue
            for box in results.boxes:
                bx1, by1, bx2, by2 = map(float, box.xyxy[0])
                all_boxes.append([bx1+x1, by1+y1, bx2+x1, by2+y1])
                all_scores.append(float(box.conf[0]))
                all_cls.append(int(box.cls[0]))
        if not all_boxes: return [], [], []
        all_boxes, all_scores, all_cls = map(np.array, [all_boxes, all_scores, all_cls])
        final_boxes, final_scores, final_cls = [], [], []
        for c in set(all_cls):
            mask = all_cls == c
            keep = nms(all_boxes[mask], all_scores[mask], iou)
            final_boxes.extend(all_boxes[mask][keep])
            final_scores.extend(all_scores[mask][keep])
            final_cls.extend([c] * len(keep))
        return final_boxes, final_scores, final_cls
    else:
        results = model(np_img, imgsz=imgsz, conf=conf, iou=iou, verbose=False, agnostic_nms=True)[0]
        if results.boxes is None: return [], [], []
        boxes = [b.xyxy[0].tolist() for b in results.boxes]
        scores = [float(b.conf[0]) for b in results.boxes]
        cls_ids = [int(b.cls[0]) for b in results.boxes]
        return boxes, scores, cls_ids

def draw_on_pil(pil_img, boxes, scores, cls_ids):
    """Draw detections on PIL image, return PIL image"""
    img = pil_img.convert("RGB")
    from PIL import ImageDraw
    draw = ImageDraw.Draw(img)

    for box, score, cls_id in zip(boxes, scores, cls_ids):
        if cls_id >= len(CLASS_NAMES): continue
        x1, y1, x2, y2 = map(int, box)
        color = CLASS_COLORS[cls_id]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = f"{CLASS_NAMES[cls_id]}:{score:.2f}"
        bbox = draw.textbbox((0, 0), label)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.rectangle([x1, y1-th-8, x1+tw, y1], fill=color)
        draw.text((x1, y1-th-6), label, fill=(255, 255, 255))

    return img

def main():
    args = parse_args()
    model = YOLO(args.model)
    gif_path = Path(args.source)
    output_path = args.output or str(gif_path.with_stem(gif_path.stem + "_detected"))

    # Read GIF frames
    pil_gif = Image.open(gif_path)
    frames, durations = [], []
    try:
        while True:
            frames.append(pil_gif.copy().convert("RGBA"))
            durations.append(pil_gif.info.get("duration", 100))
            pil_gif.seek(pil_gif.tell() + 1)
    except EOFError:
        pass

    print(f"GIF: {len(frames)} frames, {gif_path.name}")

    result_frames = []
    for i, frame in enumerate(frames):
        # PIL -> numpy (RGB -> BGR for OpenCV compatibility)
        np_frame = cv2.cvtColor(np.array(frame.convert("RGB")), cv2.COLOR_RGB2BGR)

        boxes, scores, cls_ids = infer_enhanced(
            model, np_frame, args.imgsz, args.conf, args.iou,
            args.tile, args.tile_size, args.tile_overlap
        )

        drawn = draw_on_pil(frame, boxes, scores, cls_ids)
        result_frames.append(drawn)

        if (i + 1) % 10 == 0 or i == len(frames) - 1:
            print(f"  [{i+1}/{len(frames)}] detections: {len(boxes)}")

    # Save output GIF
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_durations = [max(20, int(d / args.fps_scale)) for d in durations]

    if len(result_frames) == 1:
        result_frames[0].save(output_path)
    else:
        result_frames[0].save(
            output_path, save_all=True,
            append_images=result_frames[1:],
            duration=out_durations, loop=0,
        )

    print(f"\n[Done] Saved to: {output_path}")
    print(f"       Frames: {len(result_frames)}, Duration: {sum(out_durations)/1000:.1f}s")

if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
