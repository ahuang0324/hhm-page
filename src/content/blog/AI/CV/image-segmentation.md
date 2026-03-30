---
title: "图像分割简介"
date: 2024-02-18
tags: ["AI", "计算机视觉", "深度学习"]
description: "从语义分割到实例分割，介绍图像分割的基本概念和主流方法。"
---

图像分割是计算机视觉中的核心任务之一，目标是将图像中的每个像素分配到对应的类别或实例。

## 三种分割任务

### 语义分割（Semantic Segmentation）

为每个像素打上类别标签，但不区分同类的不同个体。

```
输入：一张街景图片
输出：每个像素的类别（道路、行人、车辆、建筑……）
```

经典模型：FCN、DeepLab、SegNet

### 实例分割（Instance Segmentation）

不仅区分类别，还区分同一类的不同个体。

```
输入：包含多个行人的图片
输出：行人1的像素掩码 + 行人2的像素掩码 + ……
```

经典模型：Mask R-CNN、SOLOv2

### 全景分割（Panoptic Segmentation）

语义分割 + 实例分割的结合，同时处理"stuff"（天空、地面等无定形区域）和"things"（可数的个体）。

## 主流架构演进

```
FCN (2015)
  ↓ 引入编码器-解码器结构
U-Net (2015) ← 医学图像领域标杆
  ↓ 多尺度特征融合
DeepLab 系列 (2016–2018) ← 空洞卷积
  ↓ Transformer 进入视觉领域
SegFormer (2021)
  ↓ 大模型时代
SAM - Segment Anything Model (2023)
```

## SAM：分割一切

Meta 在 2023 年发布的 SAM（Segment Anything Model）是一个重要里程碑。

**核心特点：**
- 零样本泛化：无需针对特定任务微调
- 多种提示方式：点击、框选、文字描述
- 1B+ 参数，在 1100 万张图片上训练

```python
from segment_anything import SamPredictor, sam_model_registry

sam = sam_model_registry["vit_h"](checkpoint="sam_vit_h.pth")
predictor = SamPredictor(sam)

predictor.set_image(image)
masks, scores, _ = predictor.predict(
    point_coords=np.array([[500, 375]]),
    point_labels=np.array([1]),
)
```

## 评估指标

| 指标 | 说明 |
|------|------|
| mIoU | 平均交并比，语义分割最常用 |
| AP | 平均精度，实例分割常用 |
| PQ | 全景质量，全景分割专用 |

**IoU（交并比）** 的计算：

```
IoU = 预测区域 ∩ 真实区域 / 预测区域 ∪ 真实区域
```

## 应用场景

- **自动驾驶**：道路、行人、障碍物检测
- **医学影像**：肿瘤、器官边界标注
- **遥感图像**：土地覆盖分类
- **工业检测**：产品缺陷定位
- **图像编辑**：背景去除、物体替换

图像分割是连接感知与理解的关键一步，随着 SAM 等基础模型的出现，这个领域的应用门槛正在快速降低。
