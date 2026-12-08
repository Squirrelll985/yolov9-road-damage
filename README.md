# YOLOv9s-Fusion 道路病害检测复现

按相同划分比较 YOLOv9s 基线、融合配置和分类指标。

## 本地运行

安装依赖后运行 `python run_all.py --help`。先按 RDD2022 的数据说明准备目录，再执行 `python src/data_prep.py --help` 查看参数。下载数据、训练和完全复现需单独准备环境。

## 教学练习

对比同一数据划分、分辨率和训练预算下的基线与融合，分别报告指标与测试硬件。

## 界面与实验图

**同段路面的检测框局部**

![同段路面的检测框局部](docs/preview-01.webp)

**实拍路面的检测框对照**

![实拍路面的检测框对照](docs/preview-02.webp)

**融合结构消融结果**

![融合结构消融结果](docs/preview-03.webp)

**逐类 AP50 与 F1**

![逐类 AP50 与 F1](docs/preview-04.webp)

**训练损失与验证集 mAP**

![训练损失与验证集 mAP](docs/preview-05.webp)

**融合模型混淆矩阵**

![融合模型混淆矩阵](docs/preview-06.webp)

### 样片来源

- [Deeksha Arya 等 / RDD2022（项目图含检测标注）](https://doi.org/10.6084/m9.figshare.21431547.v1)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）
