# 足球运动员检测项目 - 改进总结

## 项目概览

基于 YOLO11 的足球比赛目标检测，检测类别：ball, goalkeeper, player, referee。

---

## 一、训练优化 (V2 → V3 → V4)

### 1.1 模型升级

| 版本 | 模型 | 参数 | 大小 |
|:----:|:----:|:----:|:----:|
| V1 | yolo11n | 2.6M | 5.3MB |
| V2+ | **yolo11m** | **20.1M** | **40.5MB** |

### 1.2 类别平衡优化

- 启用 `cls_pw=1.0` — 自动逆频率加权，referee (稀有类) 获得更大损失权重
- 提高 `cls=0.75` — 增强分类损失占比

### 1.3 数据增强优化 (V4 关键改进)

关闭色调扰动，保留球衣颜色作为核心判别特征：

| 参数 | V2/V3 | V4 |
|:----:|:-----:|:--:|
| hsv_h (色调) | 0.015 | **0.0** |
| hsv_s (饱和度) | 0.4 | **0.2** |
| hsv_v (明度) | 0.7 | **0.2** |

### 1.4 减少破坏性增强

- mixup: 0.10 → 0.05
- copy_paste: 0.10 → 0.05
- scale: 0.70 → 0.50
- close_mosaic: 10 → 15 (更早关闭)

---

## 二、数据集扩充

### 2.1 HuggingFace 数据源

从 `martinjolif/football-player-detection` 下载 372 张新图片（298训练 + 49验证）。

### 2.2 人工标注流程

```
视频 → 抽帧 → 预标注 → LabelImg修正 → 合并到统一目录 → 自动划分
```

配套脚本：
- `extract_frames.py` — 视频抽帧
- `prelabel_images.py` — 用模型预标注
- `merge_corrections.py` — 合并修正后的标注到统一目录
- `split_dataset.py` — 训练前自动划分 train/val/test

### 2.3 数据量变化

| 分片 | 原始 | V3 (扩充后) |
|:----:|:----:|:-----------:|
| Train | 612 | **1040** (+70%) |
| Val | 38 | **243** |
| Test | 13 | **69** |
| referee 实例 | 1,401 | **2,091** (+49%) |
| ball 实例 | 519 | **777** (+50%) |

---

## 三、推理优化

### 3.1 默认参数

- conf: 0.25 → **0.40** (减少误检)
- iou: 0.7 → **0.45** (更严格 NMS)
- imgsz: 768 → **1280** (推荐，提高小目标检测)
- **agnostic_nms=True** — 跨类别 NMS，同位置只保留最高置信度框

### 3.2 分块推理 (Tiled Inference)

`detect_enhanced.py` 支持 `--tile` 参数，将大图切块分别检测后合并，显著提升小目标（ball）检测。

---

## 四、模型效果对比 (测试集)

| 指标 | V2 Merged | V3 | **V4 (当前最佳)** |
|:----:|:---------:|:--:|:-----------------:|
| 测试集大小 | 13张 | 69张 | **243张** |
| **ball mAP50** | 0.379 | 0.643 | **0.687** |
| **referee mAP50** | 0.951 | 0.992 | **0.988** |
| **referee recall** | 0.931 | 0.992 | **0.98** |
| **整体 mAP50** | 0.814 | 0.902 | **0.915** |
| **整体 precision** | 0.882 | 0.936 | **0.964** |

---

## 五、项目结构

```
footballPlayer detetation/
├── scripts/                  # 训练 & 推理
│   ├── train_football_v2.py  # V2 训练 (含颜色优化参数)
│   ├── train_football_yolo11.py  # 原版训练
│   └── detect_enhanced.py    # 增强推理 (高分辨率+分块)
├── annotation_tools/         # 标注工具
│   ├── extract_frames.py     # 视频抽帧
│   ├── prelabel_images.py    # 预标注
│   ├── merge_corrections.py  # 合并标注
│   ├── split_dataset.py      # 数据集划分
│   └── annotation_workflow.md
├── football-players-detection-1/  # 数据集
├── unified_dataset/          # 统一数据目录
└── runs/detect/runs/detect/
    ├── football_v1/          # yolo11n
    ├── football_v2/          # yolo11m
    ├── football_v2_merged/   # +HF数据
    └── football_v3/          # +人工标注
    └── football_v4/          # +颜色优化 (当前最佳)
```

## 六、使用方式

```bash
# 推理
python scripts/detect_enhanced.py --source my_images/ --imgsz 1280

# 训练
python scripts/train_football_v2.py --save-name football_v5

# 标注新数据
cd annotation_tools
python extract_frames.py --video match.mp4 --output raw_frames
python prelabel_images.py --source raw_frames/
# LabelImg 修正后:
python merge_corrections.py --source prelabeled/train/ --batch-id b5
python split_dataset.py
```
