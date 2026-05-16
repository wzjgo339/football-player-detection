# 足球数据集标注流程

## 方式一：RoBoflow 标注（推荐，最省力）

### 步骤

1. 打开 https://roboflow.com/annotate
2. 创建新项目 → 上传你的图片（raw_frames/目录的）
3. 使用 Roboflow 的 Smart Polygon / Auto-Annotate 功能
   - 选择 "Object Detection"
   - 类别: ball, goalkeeper, player, referee
4. 先用"预标注"功能（用你已有的模型辅助标注）
5. 人工检查修正（重点检查 referee 和 ball）
6. 导出为 YOLO v11 格式
7. 下载后直接合并到 football-players-detection-1/

### 优点
- 浏览器操作，无需安装
- 有 AI 辅助标注
- 可以直接用已有模型预标注
- 免费版 1000 张图片

---

## 方式二：LabelImg 本地标注（免费离线）

### 安装

```bash
pip install labelimg
labelimg
```

### 步骤

1. 打开 LabelImg
2. Open Dir → 选择 raw_frames/
3. 自动保存格式改为 YOLO
4. 逐张框选并标注类别
5. 标注完将图片和 txt 文件拷贝到对应分片

### 快捷键
- `W`: 画框
- `D`: 下一张
- `A`: 上一张
- `Ctrl+S`: 保存
- `Space`: 标注确认

---

## 方式三：CVAT（推荐团队协作）

1. 安装 Docker，运行 CVAT
2. 创建项目，上传图片
3. 使用 Auto Annotation 功能 + 你的模型
4. 人工审核修正
5. 导出数据集

---

## 预标注辅助脚本

先用当前模型对图片预标注，你只需修正错误的：

```bash
python prelabel_images.py --source raw_frames/ --output prelabeled/
```

修正后的图片和标签合并到训练集：

```bash
python merge_corrections.py
```
