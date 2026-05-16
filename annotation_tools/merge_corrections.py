# -*- coding: utf-8 -*-
"""
将人工修正的标注合并到一个统一目录，供后续划分
用法:
  python merge_corrections.py --source prelabeled/train --batch-id b1
  python merge_corrections.py --source prelabeled_batch2/train --batch-id b2
"""
import sys, io, argparse, shutil, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from pathlib import Path

def parse_args():
    p = argparse.ArgumentParser(description="合并到统一目录")
    p.add_argument("--source", required=True, help="标注目录 (含images/和labels/)")
    p.add_argument("--dest", default="D:/CV_deepLearning/footballPlayer detetation/unified_dataset", help="统一数据目录")
    p.add_argument("--batch-id", default="", help="批次标识")
    return p.parse_args()

def main():
    args = parse_args()
    src = Path(args.source)
    dest = Path(args.dest)
    img_dst = dest / "images"
    lbl_dst = dest / "labels"
    img_dst.mkdir(parents=True, exist_ok=True)
    lbl_dst.mkdir(parents=True, exist_ok=True)

    batch_tag = args.batch_id if args.batch_id else time.strftime("%m%d_%H%M%S")
    prefix = f"user_{batch_tag}_"

    count = 0
    for img_file in (src / "images").glob("*"):
        if img_file.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue
        new_name = f"{prefix}{img_file.name}"
        if (img_dst / new_name).exists():
            continue
        shutil.copy2(img_file, img_dst / new_name)
        lbl_file = src / "labels" / img_file.with_suffix(".txt").name
        if lbl_file.exists():
            shutil.copy2(lbl_file, lbl_dst / f"{prefix}{img_file.stem}.txt")
            count += 1
    print(f"完成! 新增 {count} 张到 {dest}/")

if __name__ == "__main__":
    main()
