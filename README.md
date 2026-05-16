# 足球运动员目标检测 (Football Player Detection)

基于 YOLO11 的足球比赛目标检测，可识别 **球员(player)**、**守门员(goalkeeper)**、**裁判(referee)** 和 **足球(ball)**。

## 项目特点

- **YOLO11m** 模型（20M 参数），在扩充数据集上训练
- 支持 **图片/视频/GIF** 三种输入格式
- 高分辨率推理 + 分块检测（提升小目标识别）
- 关闭色调增强，保留球衣颜色作为类别判别特征
- 数据集从 612 张扩充至 1000+ 张（含人工标注）
- 附带完整的人工标注流程工具

## 快速开始

### 环境要求

- Python 3.9+
- PyTorch 2.0+ (CUDA 推荐)
- Ultralytics YOLO v8.4+

### 安装依赖

```bash
pip install ultralytics opencv-python pillow numpy
```

如果使用 GPU（推荐）：

```bash
# 确认 CUDA 可用
python -c "import torch; print(torch.cuda.is_available())"
```

## 使用方式

### 图片检测

```bash
python scripts/detect_enhanced.py --source my_images/ --imgsz 1280
```

参数说明：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--model` | 模型权重路径 | football_v4/best.pt |
| `--source` | 图片路径或文件夹 | 必填 |
| `--imgsz` | 推理分辨率 | 1280 |
| `--conf` | 置信度阈值 | 0.40 |
| `--iou` | NMS IoU 阈值 | 0.45 |
| `--tile` | 启用分块检测（小目标优化） | False |

### 视频检测

```bash
# 基础检测（逐帧）
python scripts/detect_video.py --source match.mp4

# 跳帧处理（每5帧处理1帧，速度提升5x）
python scripts/detect_video.py --source match.mp4 --skip 5

# 分块模式（小目标更多时用）
python scripts/detect_video.py --source match.mp4 --tile

# 预览窗口
python scripts/detect_video.py --source match.mp4 --show
```

### GIF 动图检测

```bash
python scripts/detect_gif.py --source animation.gif

# 分块模式
python scripts/detect_gif.py --source animation.gif --tile

# 加快播放速度（2倍速）
python scripts/detect_gif.py --source animation.gif --fps-scale 2.0
```

### 训练模型

使用扩充后的数据集训练：

```bash
python scripts/train_football_v2.py --save-name football_v5
```

关键训练参数：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--model` | 预训练权重 | yolo11m.pt |
| `--epochs` | 训练轮数 | 120 |
| `--imgsz` | 输入图像尺寸 | 768 |
| `--batch` | 批大小 | -1 (自动) |
| `--save-name` | 输出目录名 | football_v2 |

训练优化说明：

- `cls_pw=1.0` — 自动逆频率加权，缓解类别不平衡
- `hsv_h=0.0` — **关闭色调扰动**，保留球衣颜色作为判别特征
- `mixup=0.05, copy_paste=0.05` — 降低破坏性增强强度
- `close_mosaic=15` — 最后 15 轮关闭 mosaic

## 项目结构

```
footballPlayer detetation/
├── scripts/                        # 训练 & 推理脚本
│   ├── train_football_v2.py        # 增强训练（颜色优化版）
│   ├── train_football_yolo11.py    # 原始训练脚本
│   ├── detect_enhanced.py          # 图片/文件夹检测
│   ├── detect_video.py             # 视频检测
│   └── detect_gif.py               # GIF 动图检测
├── annotation_tools/               # 人工标注工具
│   ├── extract_frames.py           # 视频抽帧
│   ├── prelabel_images.py          # 预标注（模型先标，人工修正）
│   ├── merge_corrections.py        # 合并修正后的标注
│   ├── split_dataset.py            # 训练前自动划分 train/val/test
│   └── annotation_workflow.md      # 标注流程文档
├── football-players-detection-1/   # 数据集（已被 gitignore）
├── unified_dataset/                # 统一数据目录（已被 gitignore）
└── runs/                           # 训练输出（已被 gitignore）
```

## 数据标注流程

如需扩充数据集，流程如下：

```bash
# 1. 从视频抽帧
cd annotation_tools
python extract_frames.py --video match.mp4 --output raw_frames --interval 30

# 2. 用当前模型预标注
python prelabel_images.py --source raw_frames/

# 3. 用 LabelImg 修正标注
labelImg prelabeled/train/images/ prelabeled/train/labels/classes.txt prelabeled/train/labels/

# 4. 合并到统一目录
python merge_corrections.py --source prelabeled/train/ --batch-id batch3

# 5. 回到根目录，划分数据集并训练
cd ..
python annotation_tools/split_dataset.py
python scripts/train_football_v2.py --save-name football_v5
```

## 数据集说明

| 分片 | 图片数 | 说明 |
|:----:|:------:|------|
| Training | 1000+ | 原始 612 张 + HuggingFace 298 张 + 人工标注 |
| Validation | 243 | 按住 80/15/5 自动划分 |
| Test | 69 | 按住 80/15/5 自动划分 |

类别分布：

| 类别 | 训练实例数 |
|:----:|:----------:|
| player | 18,000+ |
| referee | 2,000+ |
| ball | 800+ |
| goalkeeper | 700+ |

原始数据来源：

- [Roboflow: football-players-detection-3zvbc](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc/dataset/1)
- [HuggingFace: martinjolif/football-player-detection](https://huggingface.co/datasets/martinjolif/football-player-detection)
- 用户自行标注的扩展数据

## 模型效果

当前最佳模型（football_v4）在测试集上的指标：

| 类别 | Precision | Recall | mAP50 | mAP50-95 |
|:----:|:---------:|:------:|:-----:|:--------:|
| ball | 0.909 | 0.664 | 0.687 | 0.348 |
| goalkeeper | 0.989 | 0.983 | 0.991 | 0.835 |
| player | 0.984 | 0.992 | 0.995 | 0.858 |
| referee | 0.975 | 0.980 | 0.988 | 0.782 |
| **Overall** | **0.964** | **0.905** | **0.915** | **0.706** |

## 训练迭代历史

| 版本 | 模型 | 数据量 | 关键改进 |
|:----:|:----:|:------:|----------|
| V1 | yolo11n | 612 | 初始版本 |
| V2 | yolo11m | 612 | 升级模型，类别加权 |
| V2 Merged | yolo11m | 910 | +HuggingFace 数据 |
| V3 | yolo11m | 1000+ | +人工标注 |
| **V4** | yolo11m | 1000+ | **关闭色调增强，保留颜色特征** |

## 许可证

本项目采用 CC BY 4.0 许可证。数据集来自 Roboflow Universe，遵循其原始许可证。
