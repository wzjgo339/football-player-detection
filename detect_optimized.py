"""
足球检测 - 优化版推理脚本
针对 referee 与 player 混淆问题的优化
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict

import cv2
import torch
import numpy as np
from ultralytics import YOLO


CLASS_NAMES = ["ball", "goalkeeper", "player", "referee"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="优化版足球检测推理")
    parser.add_argument("--model", type=str, default="runs/detect/runs/detect/football_v1/weights/best.pt")
    parser.add_argument("--source", type=str, required=True)
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--conf", type=float, default=0.35, help="通用置信度阈值")
    parser.add_argument("--player-conf", type=float, default=0.45, help="球员置信度阈值（稍高）")
    parser.add_argument("--referee-conf", type=float, default=0.50, help="裁判置信度阈值（更高）")
    parser.add_argument("--device", type=str, default="0" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def get_color_for_class(cls_id: int) -> tuple:
    """为每个类别分配固定颜色"""
    colors = {
        0: (255, 255, 0),    # ball - 黄色
        1: (0, 255, 0),      # goalkeeper - 绿色
        2: (255, 0, 0),      # player - 红色
        3: (255, 0, 255),    # referee - 粉色（更醒目）
    }
    return colors.get(cls_id, (128, 128, 128))


def draw_detections(image: np.ndarray, results, conf: float, player_conf: float, referee_conf: float) -> np.ndarray:
    """绘制检测框，根据类别使用不同阈值"""
    img = image.copy()

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            cls_id = int(box.cls.item())
            conf_score = float(box.conf.item())

            # 根据类别应用不同置信度阈值
            if cls_id == 3:  # referee
                min_conf = referee_conf
            elif cls_id == 2:  # player
                min_conf = player_conf
            else:
                min_conf = conf

            if conf_score < min_conf:
                continue

            # 获取边界框坐标
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            # 绘制框
            color = get_color_for_class(cls_id)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            # 绘制标签
            label = f"{CLASS_NAMES[cls_id]}: {conf_score:.2f}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(img, (x1, y1 - h - 10), (x1 + w, y1), color, -1)
            cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    return img


def main():
    args = parse_args()

    # 检查模型
    if not Path(args.model).exists():
        print(f"[Error] 模型不存在: {args.model}")
        sys.exit(1)

    # 加载模型
    print(f"[Model] 加载: {args.model}")
    model = YOLO(args.model)

    # 检查输入
    source = Path(args.source)
    if not source.exists():
        print(f"[Error] 输入不存在: {args.source}")
        sys.exit(1)

    # 如果是文件夹，遍历处理
    if source.is_dir():
        image_files = []
        for ext in ["*.jpg", "*.jpeg", "*.png"]:
            image_files.extend(source.glob(ext))
            image_files.extend(source.glob(ext.upper()))
    else:
        image_files = [source]

    print(f"[Detect] 处理 {len(image_files)} 张图片")
    print(f"[Config] 通用阈值: {args.conf}, Player: {args.player_conf}, Referee: {args.referee_conf}")
    print()

    total_stats = {cls: 0 for cls in CLASS_NAMES}

    for img_path in image_files:
        # 读取图片
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # 检测
        results = model.predict(
            source=str(img_path),
            imgsz=args.imgsz,
            conf=args.conf,
            device=args.device,
            verbose=False,
        )

        # 统计
        stats = {cls: 0 for cls in CLASS_NAMES}
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    cls_id = int(box.cls.item())
                    conf_score = float(box.conf.item())

                    # 应用类别特定阈值
                    if cls_id == 3 and conf_score < args.referee_conf:
                        continue
                    if cls_id == 2 and conf_score < args.player_conf:
                        continue

                    if cls_id < len(CLASS_NAMES):
                        stats[CLASS_NAMES[cls_id]] += 1
                        total_stats[CLASS_NAMES[cls_id]] += 1

        # 绘制并保存
        result_img = draw_detections(img, results, args.conf, args.player_conf, args.referee_conf)
        output_path = Path("runs/detect/optimized") / img_path.name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), result_img)

        # 打印结果
        print(f"[{img_path.name}] {stats}")

    # 汇总统计
    print("\n" + "=" * 40)
    print("检测统计汇总:")
    print("=" * 40)
    for cls, count in total_stats.items():
        print(f"  {cls:12s}: {count}")
    print(f"  {'总计':12s}: {sum(total_stats.values())}")
    print(f"\n[Output] 结果保存在: runs/detect/optimized/")


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
