"""
足球运动员检测 - 模型应用脚本
使用训练好的 YOLO11 模型对图片进行目标检测
"""

import argparse
import os
import sys
from pathlib import Path

import torch
from ultralytics import YOLO


# 默认配置
DEFAULT_MODEL_PATH = "runs/detect/runs/detect/football_v1/weights/best.pt"
DEFAULT_IMGSZ = 768
DEFAULT_CONFIDENCE = 0.25
CLASS_NAMES = ["ball", "goalkeeper", "player", "referee"]
CLASS_COLORS = {
    "ball": (255, 255, 0),        # 黄色
    "goalkeeper": (0, 255, 0),     # 绿色
    "player": (0, 0, 255),         # 蓝色
    "referee": (255, 0, 0),        # 红色
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用 YOLO11 模型对足球比赛图片进行目标检测"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help=f"模型权重路径 (默认: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="输入图片路径或包含图片的文件夹路径",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMGSZ,
        help=f"推理图像尺寸 (默认: {DEFAULT_IMGSZ})",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help=f"置信度阈值 (默认: {DEFAULT_CONFIDENCE})",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="NMS IoU 阈值 (默认: 0.45)",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        default=True,
        help="保存检测结果图片",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="不保存检测结果图片",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="显示检测结果图片窗口",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0" if torch.cuda.is_available() else "cpu",
        help="推理设备 (默认: 0=GPU, cpu=CPU)",
    )
    parser.add_argument(
        "--save-txt",
        action="store_true",
        help="保存 YOLO 格式的标注文件",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="runs/detect",
        help="输出项目目录",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="predict",
        help="输出子目录名",
    )
    return parser.parse_args()


def check_model_exists(model_path: str) -> bool:
    """检查模型文件是否存在"""
    if not Path(model_path).exists():
        print(f"[Error] 模型文件不存在: {model_path}")
        print("请检查模型路径，或使用 --model 参数指定正确的模型文件")
        return False
    return True


def print_detection_summary(results, verbose: bool = True) -> dict:
    """打印检测结果摘要"""
    summary = {cls: 0 for cls in CLASS_NAMES}
    total_count = 0

    for result in results:
        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls.item())
                conf = float(box.conf.item())
                if cls_id < len(CLASS_NAMES):
                    cls_name = CLASS_NAMES[cls_id]
                    summary[cls_name] += 1
                    total_count += 1
                    if verbose:
                        print(f"  [{cls_name}] 置信度: {conf:.2f}")

    if verbose:
        print("\n检测统计:")
        print("-" * 30)
        for cls_name, count in summary.items():
            print(f"  {cls_name:12s}: {count}")
        print("-" * 30)
        print(f"  {'总计':12s}: {total_count}")
        print()

    return summary


def detect_image(
    model_path: str,
    source: str,
    imgsz: int,
    conf: float,
    iou: float,
    save: bool,
    show: bool,
    device: str,
    save_txt: bool,
    project: str,
    name: str,
) -> None:
    """对单张图片或图片文件夹进行检测"""

    # 检查模型
    if not check_model_exists(model_path):
        sys.exit(1)

    # 检查输入源
    source_path = Path(source)
    if not source_path.exists():
        print(f"[Error] 输入路径不存在: {source}")
        sys.exit(1)

    # 加载模型
    print(f"[Model] 加载模型: {model_path}")
    model = YOLO(model_path)

    # GPU 信息
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[GPU] 使用设备: {gpu_name}")
    else:
        print("[CPU] 使用 CPU 进行推理（速度较慢）")

    # 执行检测
    print(f"[Detect] 输入源: {source}")
    print(f"[Detect] 图像尺寸: {imgsz}")
    print(f"[Detect] 置信度阈值: {conf}")
    print(f"[Detect] 保存结果: {save}")
    print()

    results = model.predict(
        source=source,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        save=save,
        show=show,
        device=device,
        save_txt=save_txt,
        project=project,
        name=name,
        verbose=True,
    )

    # 打印检测结果
    print_detection_summary(results)

    # 输出结果路径
    if save:
        save_dir = Path(project) / name
        print(f"[Output] 结果保存至: {save_dir.resolve()}")
        if source_path.is_dir():
            print(f"[Output] 图片结果目录: {save_dir / 'images'}")
        if save_txt:
            print(f"[Output] 标注文件目录: {save_dir / 'labels'}")


def main() -> None:
    args = parse_args()

    # 确保保存行为正确
    save_result = not args.no_save

    detect_image(
        model_path=args.model,
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        save=save_result,
        show=args.show,
        device=args.device,
        save_txt=args.save_txt,
        project=args.project,
        name=args.name,
    )

    print("\n[Done] 检测完成!")


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
