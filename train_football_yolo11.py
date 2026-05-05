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
        description="从 Roboflow 下载数据并使用 YOLO11 在本地 GPU 训练。"
    )
    parser.add_argument("--api-key", type=str, default=DEFAULT_API_KEY, help="Roboflow API Key")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="预训练模型权重路径")
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数（改进版默认更长）")
    parser.add_argument("--imgsz", type=int, default=768, help="输入图像尺寸（小目标更友好）")
    parser.add_argument("--workers", type=int, default=8, help="数据加载线程数")
    parser.add_argument("--batch", type=int, default=-1, help="batch size，-1 表示自动")
    parser.add_argument(
        "--save-project",
        type=str,
        default="runs/detect",
        help="Ultralytics 输出根目录",
    )
    parser.add_argument(
        "--save-name",
        type=str,
        default="football_v1",
        help="本次训练输出目录名",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=120,
        help="下载数据时的 socket 超时时间（秒）",
    )
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience")
    parser.add_argument("--close-mosaic", type=int, default=10, help="最后若干轮关闭 mosaic")
    parser.add_argument("--val-batch", type=int, default=16, help="验证 batch（必须为正整数）")
    parser.add_argument("--cache", action="store_true", help="启用数据缓存加速训练")
    parser.add_argument("--no-cache", action="store_true", help="关闭数据缓存")
    return parser.parse_args()


def check_gpu_or_raise() -> None:
    if not torch.cuda.is_available():
        raise EnvironmentError(
            "未检测到可用 NVIDIA GPU（torch.cuda.is_available() = False），训练已停止。"
        )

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
        raise ValueError(
            f"数据集类别缺失: {missing}。"
            f"期望至少包含 {sorted(EXPECTED_CLASSES)}，请检查 Roboflow 标注类别。"
        )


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
        raise ConnectionError(f"网络请求失败，请检查网络或 API Key。详细信息: {e}") from e
    except socket.timeout as e:
        raise TimeoutError(f"下载超时（>{timeout_seconds}s）。详细信息: {e}") from e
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
    # Ultralytics 的 train 支持 batch=-1（自动），但 val 不支持负数 batch。
    # 这里为验证阶段设置一个安全的正整数，避免验证报错。
    resolved_val_batch = batch if batch > 0 else max(1, val_batch)

    print(f"[Train] 正在加载预训练权重: {model_path}")
    model = YOLO(model_path)

    print("[Train] 开始训练...")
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
            # 适度增强，兼顾整体与小目标（ball）召回
            mosaic=1.0,
            mixup=0.10,
            copy_paste=0.10,
            scale=0.70,
            translate=0.10,
            fliplr=0.50,
        )
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            raise RuntimeError(
                "训练过程中发生 CUDA 显存溢出（OOM）。"
                "建议减小 imgsz（如 640）、降低 batch（如 8）或关闭 mixup/copy_paste。"
            ) from e
        raise

    save_dir = Path(save_project) / save_name
    print(f"[Train] 训练完成，结果目录: {save_dir.resolve()}")

    print("[Val] 正在执行验证并输出指标...")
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
            print("[Val] 验证显存不足，自动降级 batch 到 8 并重试...")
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

    # 常见检测指标（不同 ultralytics 版本字段可能有差异，这里做兜底）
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

    # 额外评估 test split，观察泛化能力
    try:
        print("[Test] 正在执行测试集评估...")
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
        print(f"[Test] 测试集评估跳过或失败: {e}")

    print("[Output] 可视化文件（训练曲线、PR/F1/P/R 曲线等）通常在以下目录：")
    print(f"  - {save_dir.resolve()}")
    print("  - 常见文件: results.png, confusion_matrix.png, PR_curve.png, F1_curve.png, P_curve.png, R_curve.png")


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
        print("[Done] 全流程执行完成。")
    except Exception as e:
        print(f"[Error] {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    # 防止部分环境下 MKL 重复加载报错（无副作用）
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    main()
