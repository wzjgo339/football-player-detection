# -*- coding: utf-8 -*-
"""Detect football objects in video using enhanced inference (high-res + tiled)"""
import argparse, os, time
from pathlib import Path
import numpy as np
import cv2
from ultralytics import YOLO

CLASS_NAMES = ["ball", "goalkeeper", "player", "referee"]
CLASS_COLORS = [(255, 255, 0), (0, 255, 0), (255, 0, 0), (0, 255, 255)]

def parse_args():
    p = argparse.ArgumentParser(description="Detect objects in video (enhanced)")
    p.add_argument("--model", default="runs/detect/runs/detect/football_v4/weights/best.pt")
    p.add_argument("--source", required=True, help="input video path")
    p.add_argument("--conf", type=float, default=0.40)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--tile", action="store_true", help="enable tiled inference (slower but better for small objects)")
    p.add_argument("--tile-size", type=int, default=640)
    p.add_argument("--tile-overlap", type=float, default=0.25)
    p.add_argument("--output", default=None, help="output video path")
    p.add_argument("--skip", type=int, default=1, help="process every Nth frame (1=all)")
    p.add_argument("--max-frames", type=int, default=0, help="max frames to process (0=all)")
    p.add_argument("--show", action="store_true", help="show preview window")
    return p.parse_args()

def nms(boxes, scores, iou_thresh=0.5):
    if len(boxes) == 0: return []
    x1, y1, x2, y2 = boxes[:,0], boxes[:,1], boxes[:,2], boxes[:,3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        ovr = np.maximum(0, xx2-xx1) * np.maximum(0, yy2-yy1)
        ovr /= areas[i] + areas[order[1:]] - ovr
        order = order[np.where(ovr <= iou_thresh)[0] + 1]
    return keep

def infer_frame(model, np_img, imgsz, conf, iou, tile, tile_size, tile_overlap):
    """Same enhanced inference logic as detect_enhanced.py"""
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
        fb, fs, fc = [], [], []
        for c in set(all_cls):
            mask = all_cls == c
            keep = nms(all_boxes[mask], all_scores[mask], iou)
            fb.extend(all_boxes[mask][keep]); fs.extend(all_scores[mask][keep]); fc.extend([c]*len(keep))
        return fb, fs, fc
    else:
        results = model(np_img, imgsz=imgsz, conf=conf, iou=iou, verbose=False, agnostic_nms=True)[0]
        if results.boxes is None: return [], [], []
        return ([b.xyxy[0].tolist() for b in results.boxes],
                [float(b.conf[0]) for b in results.boxes],
                [int(b.cls[0]) for b in results.boxes])

def draw_on_frame(img, boxes, scores, cls_ids):
    """Draw detections on OpenCV frame (in-place)"""
    for box, score, cls_id in zip(boxes, scores, cls_ids):
        if cls_id >= len(CLASS_NAMES): continue
        x1, y1, x2, y2 = map(int, box)
        color = CLASS_COLORS[cls_id]
        # Box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        # Label
        label = f"{CLASS_NAMES[cls_id]}:{score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(img, (x1, y1-th-10), (x1+tw, y1), color, -1)
        cv2.putText(img, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

def main():
    args = parse_args()
    model = YOLO(args.model)
    src_path = Path(args.source)

    # Open video
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        print(f"[Error] Cannot open video: {src_path}"); return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Video: {src_path.name}")
    print(f"       Resolution: {w}x{h}, FPS: {fps:.1f}, Total frames: {total_frames}")
    print(f"       Processing every {args.skip} frame(s)")

    # Setup output video
    out_path = args.output or str(src_path.with_stem(src_path.stem + "_detected").with_suffix(".mp4"))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_fps = fps / args.skip

    # Try codecs: avc1 (H.264) preferred, fallback to mp4v, then XVID/AVI
    writer = None
    for codec, ext in [("avc1", ".mp4"), ("H264", ".mp4"), ("mp4v", ".mp4"), ("XVID", ".avi")]:
        out_path = out_path.with_suffix(ext)
        fourcc = cv2.VideoWriter_fourcc(*codec)
        test = cv2.VideoWriter(str(out_path), fourcc, out_fps, (w, h))
        if test.isOpened():
            writer = test
            print(f"       Codec: {codec} -> {out_path.name}")
            break
        else:
            test.release()

    max_frames = args.max_frames if args.max_frames > 0 else total_frames
    frame_idx = 0
    processed = 0
    total_time = 0

    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret: break

        if frame_idx % args.skip == 0:
            t0 = time.time()
            boxes, scores, cls_ids = infer_frame(
                model, frame, args.imgsz, args.conf, args.iou,
                args.tile, args.tile_size, args.tile_overlap
            )
            elapsed = time.time() - t0
            total_time += elapsed

            draw_on_frame(frame, boxes, scores, cls_ids)

            # Show FPS overlay
            cv2.putText(frame, f"Frame {frame_idx}/{total_frames}  FPS: {1/elapsed:.1f}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

            writer.write(frame)
            processed += 1

            if args.show:
                cv2.imshow("Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"): break

        frame_idx += 1
        if processed % 30 == 0:
            avg_fps = processed / total_time
            remain = (total_frames - frame_idx) / args.skip / avg_fps
            print(f"  [{frame_idx}/{total_frames}] processed: {processed}, "
                  f"avg FPS: {avg_fps:.1f}, ETA: {remain:.0f}s", end="\r")

    cap.release()
    writer.release()
    if args.show: cv2.destroyAllWindows()

    avg_fps = processed / total_time if total_time > 0 else 0
    print(f"\n[Done] Saved to: {out_path}")
    print(f"       Processed: {processed}/{frame_idx} frames, Avg FPS: {avg_fps:.1f}")
    print(f"       Duration: {total_time:.1f}s  |  Video length: {processed/out_fps:.1f}s")

if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
