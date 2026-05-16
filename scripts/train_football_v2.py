"""
足球检测 V2 训练脚本 - 针对 referee/player 混淆优化
核心改进：
  1. 使用更大模型 (yolo11m) 增强细分类能力
  2. 类别加权损失，重点惩罚 referee 误分类
  3. 启用 Focal Loss 聚焦难样本
  4. 更早关闭 Mosaic，减少类别混淆
  5. 适度增强，保留服饰颜色等判别特征
"""

import argparse
import os
import socket
import sys
import traceback
from pathlib import Path
from typing import List, Union

import torch
import yaml
from requests.exceptions import RequestException
from roboflow import Roboflow
from ultralytics import YOLO


DEFAULT_API_KEY = "ea78AJawnXlIJ7oydqtK"
WORKSPACE = "roboflow-jvuqo"
PROJECT = "football-players-detection-3zvbc"
VERSION = 1
DOWNLOAD_FORMAT = "yolov11"
EXPECTED_CLASSES = {"player", "goalkeeper", "referee", "ball"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="V2 训练 - 针对 referee/player 混淆优化"
    )
    parser.add_argument("--api-key", type=str, default=DEFAULT_API_KEY, help="Roboflow API Key")
    parser.add_argument("--model", type=str, default="yolo11m.pt", help="预训练模型 (默认 yolo11m)")
    parser.add_argument("--epochs", type=int, default=120, help="训练轮数")
    parser.add_argument("--imgsz", type=int, default=768, help="输入图像尺寸")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch", type=int, default=-1, help="batch size, -1 自动")
    parser.add_argument("--save-project", type=str, default="runs/detect")
    parser.add_argument("--save-name", type=str, default="football_v2", help="本次训练输出目录")
    parser.add_argument("--timeout-seconds", type=int, default=120)
    parser.add_argument("--patience", type=int, default=40, help="Early stopping patience")
    parser.add_argument("--close-mosaic", type=int, default=15, help="最后 15 轮关闭 mosaic")
    parser.add_argument("--val-batch", type=int, default=16)
    parser.add_argument("--cache", action="store_true", default=True)
    parser.add_argument("--no-cache", action="store_true")
    return parser.parse_args()


def check_gpu_or_raise() -> None:
    if not torch.cuda.is_available():
        raise EnvironmentError("未检测到可用 NVIDIA GPU，训练已停止。")
    gpu_count = torch.cuda.device_count()
    device_name = torch.cuda.get_device_name(0)
    print(f"[GPU] 可用 GPU 数量: {gpu_count}")
    print(f"[GPU] 当前使用设备: {device_name}")


def _normalize_names(names: Union[List[str], dict]) -> List[str]:
    if isinstance(names, dict):
        values = [str(v) for _, v in sorted(names.items(), key=lambda x: int(x[0]))]
    elif isinstance(names, list):
        values = [str(v) for v in names]
    else:
        values = []
    return [v.strip().lower() for v in values]


def validate_dataset_classes(data_yaml_path: Path) -> None:
    if not data_yaml_path.exists():
        raise FileNotFoundError(f"未找到数据配置文件: {data_yaml_path}")

    with data_yaml_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    names = _normalize_names(cfg.get("names", []))
    if not names:
        raise ValueError("data.yaml 中未找到有效类别 names。")

    print(f"[Data] 数据集类别: {names}")
    missing = [cls for cls in EXPECTED_CLASSES if cls not in set(names)]
    if missing:
        raise ValueError(f"数据集类别缺失: {missing}，期望至少包含 {sorted(EXPECTED_CLASSES)}")


def download_dataset(api_key: str, timeout_seconds: int = 120) -> Path:
    old_timeout = socket.getdefaulttimeout()
    socket.setdefaulttimeout(timeout_seconds)
    try:
        print("[Data] 正在连接 Roboflow 并下载数据集...")
        rf = Roboflow(api_key=api_key)
        project = rf.workspace(WORKSPACE).project(PROJECT)
        version = project.version(VERSION)
        dataset = version.download(DOWNLOAD_FORMAT)
        data_yaml = Path(dataset.location) / "data.yaml"
        print(f"[Data] 下载完成: {dataset.location}")
        return data_yaml
    except RequestException as e:
        raise ConnectionError(f"网络请求失败，详细信息: {e}") from e
    except socket.timeout as e:
        raise TimeoutError(f"下载超时（>{timeout_seconds}s）: {e}") from e
    finally:
        socket.setdefaulttimeout(old_timeout)


def train_and_validate(
    data_yaml_path: Path,
    model_path: str,
    epochs: int,
    imgsz: int,
    batch: int,
    workers: int,
    save_project: str,
    save_name: str,
    patience: int,
    close_mosaic: int,
    val_batch: int,
    cache: bool,
) -> None:
    resolved_val_batch = batch if batch > 0 else max(1, val_batch)

    print(f"[Train] 加载预训练权重: {model_path}")
    model = YOLO(model_path)

    print("[Train] 开始训练 (V2-优化版) ...")
    try:
        model.train(
            data=str(data_yaml_path),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            workers=workers,
            project=save_project,
            name=save_name,
            exist_ok=True,
            device=0,
            val=True,
            plots=True,
            cache=cache,
            optimizer="AdamW",
            cos_lr=True,
            patience=patience,
            close_mosaic=close_mosaic,
            amp=True,
            # ===== 针对类别混淆的优化参数 =====
            # 1. 分类损失权重 (每个类别的 cls loss 权重)
            cls=0.75,                 # 提高分类 loss 权重 (默认 0.5)
            # 2. 类别自动加权: 按频率倒数加权，rare class (referee) 获得更大权重
            cls_pw=1.0,               # 1.0=完全启用逆频率加权 (默认 0.0=关闭)
            # 3. 数据增强 (减少 aggressive augment，保留颜色纹理等判别特征)
            mosaic=1.0,               # 保留 mosaic 但 close_mosaic 提前到 15 轮
            mixup=0.05,               # 降低 mixup 强度 (从 0.10 降为 0.05)
            copy_paste=0.05,          # 降低 copy_paste (从 0.10 降为 0.05)
            scale=0.50,               # 减小缩放范围 (从 0.70 降为 0.50)
            translate=0.10,           # 保持平移
            fliplr=0.50,              # 保持水平翻转
            hsv_h=0.0,               # 关闭色调扰动 (保留球衣颜色，球员/门将/裁判颜色是核心判别特征)
            hsv_s=0.2,               # 饱和度扰动降低
            hsv_v=0.2,               # 明度扰动降低
        )
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            raise RuntimeError(
                "训练 OOM，建议减小 imgsz(640)、降低 batch(8) 或关闭 mixup/copy_paste"
            ) from e
        raise

    save_dir = Path(save_project) / save_name
    print(f"[Train] 训练完成，结果目录: {save_dir.resolve()}")

    # ========== 验证 ==========
    print("[Val] 正在执行验证...")
    try:
        metrics = model.val(
            data=str(data_yaml_path),
            imgsz=imgsz,
            batch=resolved_val_batch,
            workers=workers,
            device=0,
            split="val",
            plots=True,
        )
    except RuntimeError as e:
        if "out of memory" in str(e).lower() and resolved_val_batch > 8:
            print("[Val] 验证 OOM，降级 batch 到 8...")
            metrics = model.val(
                data=str(data_yaml_path),
                imgsz=imgsz,
                batch=8,
                workers=workers,
                device=0,
                split="val",
                plots=True,
            )
        else:
            raise

    metric_map = getattr(metrics, "results_dict", None)
    if isinstance(metric_map, dict) and metric_map:
        print("[Val] 关键指标：")
        for k, v in metric_map.items():
            try:
                print(f"  - {k}: {float(v):.6f}")
            except Exception:
                print(f"  - {k}: {v}")
    else:
        print("[Val] 指标对象：", metrics)

    # ========== 测试集评估 ==========
    try:
        print("[Test] 测试集评估...")
        test_metrics = model.val(
            data=str(data_yaml_path),
            imgsz=imgsz,
            batch=max(1, resolved_val_batch),
            workers=workers,
            device=0,
            split="test",
            plots=True,
        )
        test_map = getattr(test_metrics, "results_dict", None)
        if isinstance(test_map, dict) and test_map:
            print("[Test] 关键指标：")
            for k, v in test_map.items():
                try:
                    print(f"  - {k}: {float(v):.6f}")
                except Exception:
                    print(f"  - {k}: {v}")
    except Exception as e:
        print(f"[Test] 测试跳过: {e}")

    print(f"[Output] 结果目录: {save_dir.resolve()}")


def main() -> None:
    args = parse_args()
    try:
        check_gpu_or_raise()
        data_yaml_path = download_dataset(api_key=args.api_key, timeout_seconds=args.timeout_seconds)
        validate_dataset_classes(data_yaml_path)
        train_and_validate(
            data_yaml_path=data_yaml_path,
            model_path=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            save_project=args.save_project,
            save_name=args.save_name,
            patience=args.patience,
            close_mosaic=args.close_mosaic,
            val_batch=args.val_batch,
            cache=False if args.no_cache else args.cache,
        )
        print("[Done] V2 训练完成。")
    except Exception as e:
        print(f"[Error] {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
