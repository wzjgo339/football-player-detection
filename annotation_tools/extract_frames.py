# -*- coding: utf-8 -*-
"""
从视频中抽帧，用于后续标注
用法: python extract_frames.py --video match.mp4 --output frames_output --interval 30
"""
import argparse
import cv2
import os
from pathlib import Path

def parse_args():
    p = argparse.ArgumentParser(description="从视频抽帧")
    p.add_argument("--video", required=True, help="视频文件路径")
    p.add_argument("--output", default="raw_frames")
    p.add_argument("--interval", type=int, default=30, help="每 N 帧取一帧")
    return p.parse_args()

def main():
    args = parse_args()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / fps / 60
    print(f"视频: {args.video}")
    print(f"时长: {duration:.1f} 分钟, 总帧数: {total}, 抽帧间隔: {args.interval}")

    count = saved = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if count % args.interval == 0:
            out_path = out_dir / f"frame_{saved:06d}.jpg"
            cv2.imwrite(str(out_path), frame)
            saved += 1
            if saved % 50 == 0:
                print(f"  已保存 {saved} 帧...")
        count += 1

    cap.release()
    print(f"完成! 共保存 {saved} 帧到 {out_dir}/")

if __name__ == "__main__":
    main()
