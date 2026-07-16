# YOLO Mask Detection

基于 Ultralytics YOLO11 的口罩佩戴状态目标检测项目。

本项目使用 YOLO11n 预训练模型进行迁移学习，可以检测以下三种状态：

- `with_mask`：正确佩戴口罩
- `without_mask`：未佩戴口罩
- `mask_weared_incorrect`：未正确佩戴口罩

## Dataset

数据集来源：

[Face Mask Detection - Kaggle](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection)

原始数据集包含 853 张图片，使用 Pascal VOC XML 标注格式。
`prepare_dataset.py` 会将 XML 标注转换为 YOLO 格式，并使用固定随机种子划分数据集。

| Split      | Images |
| ---------- | -----: |
| Train      |    682 |
| Validation |     85 |
| Test       |     86 |
| Total      |    853 |

数据集本身不包含在本仓库中。使用数据前请确认并遵守原始数据集的许可条款。

## Model

- Model: YOLO11n
- Framework: Ultralytics
- Input size: 640 x 640
- Epochs: 50
- Batch size: 8
- Pretrained weights: `yolo11n.pt`
- Device: NVIDIA GPU

## Test Results

使用训练过程中保存的 `best.pt` 在测试集上评估：

| Class                 | Precision | Recall | mAP50 | mAP50-95 |
| --------------------- | --------: | -----: | ----: | -------: |
| All                   |     0.955 |  0.834 | 0.910 |    0.642 |
| with_mask             |     0.978 |  0.850 | 0.955 |    0.655 |
| without_mask          |     0.888 |  0.833 | 0.891 |    0.593 |
| mask_weared_incorrect |     0.997 |  0.818 | 0.884 |    0.679 |

`mask_weared_incorrect` 在测试集中只有 11 个实例，因此该类别的指标波动较大。

## Project Structure

```text
YOLO_Mask/
|-- prepare_dataset.py   # XML 转 YOLO，并划分数据集
|-- check_dataset.py     # 可视化检查 YOLO 标签
|-- train.py             # 训练 YOLO11n
|-- test.py              # 在测试集上评估 best.pt
|-- predict.py           # 自定义图片推理
|-- data.yaml            # 数据集配置
|-- README.md
|-- .gitignore
|-- figures/             # README 使用的结果图片
|-- raw_data/            # 原始数据，不上传
|-- dataset/             # 转换后的数据集，不上传
|-- input_images/        # 自定义测试图片，不上传
`-- runs/                # 训练、评估和预测结果，不上传
```

## Environment

本项目测试环境：

| Dependency  | Version                               |
| ----------- | ------------------------------------- |
| Python      | 3.10.20                               |
| PyTorch     | 2.5.1+cu121                           |
| CUDA        | 12.1                                  |
| Ultralytics | 8.4.95                                |
| GPU         | NVIDIA GeForce RTX 3050 Ti Laptop GPU |

## Installation

建议先根据自己的 CPU 或 CUDA 环境安装
[PyTorch](https://pytorch.org/get-started/locally/)，再安装 Ultralytics：

```bash
python -m pip install ultralytics
```

检查环境：

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
python -c "import ultralytics; print(ultralytics.__version__)"
```

## Data Preparation

下载并解压数据集，将原始文件整理为：

```text
raw_data/
|-- annotations/
|   `-- *.xml
`-- images/
    `-- *.png
```

创建以下输出目录：

```text
dataset/
|-- images/
|   |-- train/
|   |-- val/
|   `-- test/
`-- labels/
    |-- train/
    |-- val/
    `-- test/
```

运行数据转换和划分脚本：

```bash
python prepare_dataset.py
```

转换完成后，可视化检查标签：

```bash
python check_dataset.py
```

## Dataset Configuration

`data.yaml`：

```yaml
train: dataset/images/train
val: dataset/images/val
test: dataset/images/test

names:
  0: with_mask
  1: without_mask
  2: mask_weared_incorrect
```

## Training

运行：

```bash
python train.py
```

训练结果默认保存在：

```text
runs/detect/mask_yolo11n_baseline/
```

重要权重：

```text
weights/best.pt
weights/last.pt
```

- `best.pt`：验证指标最好的模型，用于测试和推理。
- `last.pt`：最后一个 epoch 保存的模型。

## Evaluation

使用 `best.pt` 在测试集上评估：

```bash
python test.py
```

评估结果默认保存在：

```text
runs/detect/mask_test/
```

其中包括混淆矩阵、PR 曲线和其他评估图表。

## Prediction

将自定义图片放入：

```text
input_images/
```

在 `predict.py` 中设置图片路径，然后运行：

```bash
python predict.py
```

预测结果默认保存在：

```text
runs/predict/single_img_custom/
```

终端还会输出每个检测目标的类别、置信度和边界框坐标。

## Result Examples

### Training Curves

![Training curves](figures/results.png)

### Normalized Confusion Matrix

![Normalized confusion matrix](figures/confusion_matrix_normalized.png)

### Prediction Example

![Prediction example](figures/prediction_example.jpg)

## Limitations

- 三个类别的数据量不均衡。
- `mask_weared_incorrect` 样本数量较少。
- 当前数据集没有足够的纯背景图片。
- 模型在小尺寸、遮挡或复杂场景下仍可能漏检。
- 当前结果仅代表该数据集划分下的基线表现。

后续可以通过扩充和平衡数据集、增加背景图片、改善标注质量以及测试更大的 YOLO 模型进一步提升效果。
