# YOLOv8-CBAM 项目

## 项目简介

本项目将 CBAM (Convolutional Block Attention Module) 注意力机制集成到 YOLOv8 目标检测模型中，以提升模型的检测性能。

## 文件结构

```
.
├── cbam_module.py              # CBAM 模块的核心实现
├── patch_ultralytics.py        # Ultralytics 框架补丁（无需修改源码即可使用 CBAM）
├── ultralytics_custom_modules.py  # 自定义模块包装器
├── yolov8n-cbam.yaml          # YOLOv8n-CBAM 模型配置文件
├── train_yolov8_cbam.py       # 训练脚本
├── compare_experiments.py     # 对比实验脚本
├── modify_ultralytics_guide.md # Ultralytics 源码修改指南
└── README.md                   # 本文件
```

## 环境要求

```bash
# 安装必要的依赖
pip install ultralytics torch torchvision
pip install thop  
# 用于计算 FLOPs
pip install pandas tabulate  
# 用于结果展示
```

## 快速开始

### 1. 使用补丁方法（推荐，最简单）

补丁方法无需修改 Ultralytics 源码，适合快速实验：

```python
# 在训练脚本开头添加
from patch_ultralytics import patch_ultralytics
patch_ultralytics()
```

### 2. 训练模型

```bash
python train_yolov8_cbam.py
```

训练脚本会：
- 自动应用补丁以支持 CBAM 模块
- 加载 `yolov8n-cbam.yaml` 配置文件
- 在指定数据集上训练模型
- 保存训练好的模型权重

### 3. 运行对比实验

```bash
python compare_experiments.py
```

对比实验会：
- 评估原始 YOLOv8n 模型的性能
- 评估 YOLOv8n-CBAM 模型的性能
- 计算各项指标的改进百分比
- 生成对比结果表格并保存为 CSV 文件

## CBAM 模块原理

### 通道注意力 (Channel Attention)

**原理**：
- 通过全局平均池化和最大池化压缩空间维度
- 使用共享的 MLP 网络提取通道间的关系
- 通过 Sigmoid 激活生成通道权重，突出重要特征通道

**作用**：帮助模型关注对目标检测有用的特征通道，抑制无关通道。

### 空间注意力 (Spatial Attention)

**原理**：
- 在通道维度上进行平均池化和最大池化
- 将结果拼接后通过卷积层学习空间权重
- 通过 Sigmoid 激活生成空间权重，突出重要空间位置

**作用**：帮助模型聚焦目标所在的关键区域，抑制背景干扰。

### 为什么能提升检测性能

1. **特征筛选**：通道注意力能够突出对目标检测有用的特征通道，抑制无关通道
2. **空间聚焦**：空间注意力能够聚焦目标所在的关键区域，抑制背景干扰
3. **多维度优化**：两种注意力机制的串联使用，能够同时考虑"什么特征"和"在哪里"两个维度
4. **小目标检测**：对于小目标和复杂背景场景，注意力机制能够帮助模型更好地定位和识别目标
5. **特征融合优化**：在 Neck 部分的特征融合节点添加 CBAM，能够在多尺度特征融合时更好地保留重要信息

## 模型配置说明

在 `yolov8n-cbam.yaml` 配置文件中，CBAM 模块被插入到 Neck 部分的以下位置：

1. **第一个特征融合节点后**（P4 层级）
2. **第二个特征融合节点后**（P3 层级）
3. **第三个特征融合节点后**（P4 层级）
4. **最后一个特征融合节点后**（P5 层级）

**插入位置选择的原因**：
- 特征融合节点是多尺度特征汇聚的地方，在这里添加注意力机制能够帮助模型更好地聚焦重要特征
- 在不同尺度上都添加 CBAM，能够提升模型对不同大小目标的检测能力

**CBAM 参数说明**：
```yaml
- [-1, 1, CBAM, [512, 512, 16, 7]]
```
- 第一个参数（512）：输入通道数
- 第二个参数（512）：输出通道数（CBAM 不改变通道数）
- 第三个参数（16）：reduction，通道压缩比例
- 第四个参数（7）：kernel_size，空间注意力的卷积核大小

## 集成到 Ultralytics 框架的方法

### 方法一：使用补丁（推荐）

最简单的方法，无需修改源码：

```python
from patch_ultralytics import patch_ultralytics
patch_ultralytics()
```

### 方法二：修改源码

详细步骤请参考 `modify_ultralytics_guide.md` 文件。

## 训练参数配置

在 `train_yolov8_cbam.py` 中修改以下参数：

```python
train_yolov8_cbam(
    data='your_dataset.yaml',  # 你的数据集配置文件
    epochs=300,                # 训练轮数
    imgsz=640,                 # 图像尺寸
    batch=32,                  # 批次大小（根据 GPU 显存调整）
    device='cuda',             # 训练设备
    project='runs/detect',     # 项目目录
    name='yolov8n-cbam',       # 实验名称
    pretrained=True,           # 是否使用预训练权重
    cfg='yolov8n-cbam.yaml'    # 模型配置文件
)
```

## 实验结果分析

运行 `compare_experiments.py` 后会生成对比结果，包括：

- **mAP50**: IoU 阈值为 0.5 时的平均精度
- **mAP50-95**: IoU 阈值从 0.5 到 0.95 的平均精度
- **参数量**: 模型参数数量（以百万为单位）
- **GFLOPs**: 模型计算量（以十亿次浮点运算为单位）
- **FPS**: 推理速度（每秒处理帧数）

## 常见问题

### 1. 导入 CBAM 模块失败

**解决方案**：确保 `cbam_module.py` 文件在 Python 路径中，或者在训练脚本开头添加：

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
```

### 2. 配置文件无法识别 CBAM

**解决方案**：确保在加载模型前已经应用了补丁：

```python
from patch_ultralytics import patch_ultralytics
patch_ultralytics()
from ultralytics import YOLO
model = YOLO('yolov8n-cbam.yaml')
```

### 3. 训练时显存不足

**解决方案**：
- 减小 batch size
- 减小图像尺寸 (imgsz)
- 使用混合精度训练（在 train() 方法中添加 `amp=True`）

## 引用

如果本项目对你的研究有帮助，请引用：

```bibtex
@article{woo2018cbam,
  title={CBAM: Convolutional Block Attention Module},
  author={Woo, Sanghyun and Park, Jongchan and Lee, Joon-Young and Kweon, In So},
  journal={Proceedings of the European conference on computer vision (ECCV)},
  year={2018}
}
```

## 许可证

本项目仅供学习和研究使用。

## 作者

研究生期末作业项目

## 更新日志

- 2024: 初始版本，集成 CBAM 到 YOLOv8

