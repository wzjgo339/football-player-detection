# -*- coding: utf-8 -*-
"""
训练前将 unified_dataset 自动划分为 train/val/test
用法:
  python split_dataset.py --source ../unified_dataset --train-ratio 0.8 --val-ratio 0.15
"""
import sys, io, argparse, shutil, random
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from pathlib import Path

def parse_args():
    p = argparse.ArgumentParser(description="划分数据集")
    p.add_argument("--source", default="D:/CV_deepLearning/footballPlayer detetation/unified_dataset", help="统一数据目录")
    p.add_argument("--dest", default="D:/CV_deepLearning/footballPlayer detetation/football-players-detection-1", help="输出数据集目录")
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--val-ratio", type=float, default=0.15)
    # test = 1 - train - val
    return p.parse_args()

def main():
    args = parse_args()
    src = Path(args.source)
    dest = Path(args.dest)

    images = sorted((src / "images").glob("*"))
    random.seed(42)
    random.shuffle(images)

    n = len(images)
    n_train = int(n * args.train_ratio)
    n_val = int(n * args.val_ratio)
    # 剩余给 test

    splits = {
        "train": images[:n_train],
        "valid": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:],
    }

    print(f"总图片: {n}")
    print(f"划分: train={len(splits['train'])}, val={len(splits['valid'])}, test={len(splits['test'])}")

    for split_name, img_list in splits.items():
        img_dst = dest / split_name / "images"
        lbl_dst = dest / split_name / "labels"
        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)

        count = 0
        for img_file in img_list:
            dst_img = img_dst / img_file.name
            if not dst_img.exists():
                shutil.copy2(img_file, dst_img)
            lbl_file = src / "labels" / img_file.with_suffix(".txt").name
            if lbl_file.exists():
                dst_lbl = lbl_dst / img_file.with_suffix(".txt").name
                if not dst_lbl.exists():
                    shutil.copy2(lbl_file, dst_lbl)
            count += 1
        print(f"  {split_name}: {count} 张")

    # 删除缓存
    for cache in dest.rglob("*.cache"):
        cache.unlink()

    print("\n划分完成! 现在可以训练:")
    print("python scripts/train_football_v2.py --save-name football_v3")

if __name__ == "__main__":
    main()
