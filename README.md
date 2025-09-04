# 联合ResShift的小目标检测方法
## 1.项目简介
ResShift+YOLOv11小目标检测算法。采用“先扩散超分，后检测”的联合策略，通过超分辨率技术增强图像，有效改善YOLO系列模型对小目标的漏检问题。

## 2.方法结构框图
![gui](asset/Struct.png)

## 3.检测效果展示
![gui](asset/result.jpg)

## 4.性能指标对比
**原始YOLOv11目标检测方法：**
| 指标	  |pedestrian| people | bicycle | car     | van     | truck | tricycle | awning-tricycle | bus | motor | all    |
|:-------:|:-------:|:-------:|:-------:|:-------:|:-------:|:-------:|:-------:|:-------:|:-------:|:-------:|:-------:|
| P     	| 0.53	  |0.42     |0.38     |0.63     |0.38     |0.32     |0.31     |0.26     |0.37     |0.43     |0.40     |
| R     	| 0.20	  |0.21     |0.02     |0.61     |0.26     |0.23     |0.15     |0.09     |0.45     |0.25     |0.25     |
| mAP50 	| 0.26	  |0.22     |0.04     |0.63     |0.25     |0.21     |0.13     |0.08     |0.40     |0.25     |0.24     |
| mAP   	| 0.11	  |0.07     |0.01     |0.38     |0.17     |0.14     |0.07     |0.05     |0.26     |0.10     |0.13     |

**ResShift联合YOLOv11的目标检测方法：**
| 指标	  |pedestrian| people | bicycle | car     | van     | truck | tricycle | awning-tricycle | bus | motor | all    |
|:-------:|:-------:|:-------:|:-------:|:-------:|:-------:|:-------:|:-------:|:-------:|:-------:|:-------:|:-------:|
| P     	| 0.59	  |0.46     |0.26     |0.71     |0.43     |0.33     |0.29     |0.27     |0.46     |0.52     |0.52     |
| R     	| 0.27	  |0.26     |0.15     |0.60     |0.30     |0.28     |0.20     |0.21     |0.44     |0.31     |0.34     |
| mAP50 	| 0.32	  |0.28     |0.18     |0.67     |0.35     |0.29     |0.21     |0.19     |0.54     |0.32     |0.39     |
| mAP   	| 0.19	  |0.15     |0.11     |0.45     |0.25     |0.27     |0.19     |0.15     |0.36     |0.19     |0.24     |

## 5.安装
- 0.基础需求(推荐)
  - 系统：`Windows 10` / `Ubuntu 18.04 LTS`	
  - NVIDIA驱动：`500.00.01` 或 更高
  - CUDA Toolkit:	`11.8` 或 `12.1`
  - Anaconda: `Anaconda3 2023.02`
  - python: `python>=3.8` 
- 1.下载
```bash
git clone https://github.com/successfulbarrier/S-Object-Det-Base-ResShift.git
cd S-Object-Det-Base-ResShift
```
- 2.安装依赖
```bash
pip install -r requirements.txt
```
- 3.模型下载
  - 下载链接：[ResShift模型下载](https://github.com/zsyOAOA/ResShift/releases)，下载`autoencoder_vq_f4.pth`和`resshift_realsrx4_s4_v3.pth`模型放到`ResShift_jc\weights`路径下即可。
- 4.推理
```bash
python ./my_predict.py
```
- 5.训练
  - 准备数据集，下载[VisDrone2019数据集](https://github.com/VisDrone/VisDrone-Dataset)。
  - 微调`ResShift`模型，使用方法可以参考[ResShift官方文档](https://github.com/zsyOAOA/ResShift)。
```bash
python ./ResShift_jc/trainer.py
```
  - 微调YOLOv11模型，使用方法可以参考[ultralytics官方文档](https://github.com/ultralytics/ultralytics)，[本人制作的视频教程可以参考](https://www.bilibili.com/video/BV1Y64y1P7DE/?spm_id_from=333.1387.collection.video_card.click&vd_source=37d2276ffc2478de4308e3858d23a277)。
```bash
python ./ultralytics/models/yolo/detect/train.py
```
## 6.参考
- [ResShift](https://github.com/zsyOAOA/ResShift)
- [ultralytics](https://github.com/ultralytics/ultralytics)
## 7.许可证
- 本项目采用`AGPL-3.0`，许可证的详细信息参考`LICENSE`文件.

## 8.贡献
- 欢迎提交 Issue 和 Pull Request！
