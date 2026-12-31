# Single-Query Alarms for Video Anomaly Detection with Audio-Visual Dual Rejection

**谢宇航、李石峰、陈振硕、杜世龙**  
渤海大学计算机科学与人工智能学院

[English](../README.md) · [数据目录](DATA.md) · [复现验收](VERIFICATION.md)

AVDR 面向离线视频异常检测的单查询报警，通过声学证据补充视觉异常分数，使用时间一致性双重拒报，并对接受的查询进行异常引导定位。报警协议分别约束普通请求和错配请求的误报率。方法示意图见 [英文首页](../README.md)。

## 实验结果（%）

| 方法 | XD AP | MSAD AUROC | UCF AUROC |
| --- | ---: | ---: | ---: |
| LaGoVAD（原论文） | 74.25 | 90.41 | **81.12** |
| LaGoVAD（复现） | 75.41 | 90.73 | 80.08 |
| AVDR | **81.12** | **91.07** | 80.28 |

全长检测按各目标测试集表现分别选择视觉权重，报警使用同一份 PreVAD 视觉权重。

在 PreVAD 上将两类误报预算分别设为 5%。选择性定位召回率（RS@1）要求首次定位命中且同一视频的三个备选查询均被拒绝。

| 数据集 | 全局双重拒报 RS@1 | AVDR RS@1 | AVDR 普通误报率 | AVDR 错配误报率 |
| --- | ---: | ---: | ---: | ---: |
| XD-Violence | 41.28 | 43.27 | 0.22 | 3.68 |
| MSAD | 9.24 | 9.24 | 0.00 | 2.24 |
| UCF-Crime | 10.00 | 12.14 | 1.78 | 8.33 |

UCF-Crime 合并误报率为 4.94%，但错配误报率 8.33% 超过源域校准预算。

## 数据与模型

- [AVDR 权重（夸克网盘）](https://pan.quark.cn/s/6660791900f9)：将 models 解压至 `../artifacts/`。
- [LaGoVAD-PreVAD](https://github.com/Kamino666/LaGoVAD-PreVAD)：官方视觉特征、标注、PreVAD 数据和视觉预处理。
- 原始视频：[XD-Violence](https://roc-ng.github.io/XD-Violence/)、[MSAD](https://msad-dataset.github.io/)、[UCF-Crime](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/)。
- 预训练模型：[OpenAI CLIP](https://github.com/openai/CLIP)、[LAION CLAP](https://huggingface.co/laion/clap-htsat-unfused)。

请按原数据集和预训练模型的使用条件获取数据。本仓库不转发第三方原始视频、音轨、视频帧、预提取的视听特征或第三方权重。

## 环境与复现

使用 Python 3.11、FFmpeg（含 FFprobe）。先安装与设备匹配的 PyTorch/torchvision；已验证环境使用 PyTorch 2.6.0、torchvision 0.21.0、CUDA 11.8。

```bash
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python -m tools.inventory ../artifacts/models --ablation
```

按 [DATA.md](DATA.md) 组织官方数据、LaGoVAD 仓库和解压后的权重。在 AVDR 根目录运行：

```bash
python prepare.py reproduce --xd-videos ../datasets/XD --msad-videos ../datasets/MSAD --ucf-videos ../datasets/UCF --device cuda:0 --ablation --detection-ci
```

自动执行音频提取、查询向量、协议生成、权重推理、15 组目标域报警预算和配对 bootstrap，不需要重新训练或读取历史逐点预测。标量增益及源域校准阈值作为冻结参数发布。若希望保持已验收设备设置（XD/MSAD 音频 GPU、UCF 音频 CPU），请使用 [分阶段命令](DATA.md#2-prepare-check-and-evaluate)。单独运行一个数据集可用 `--splits xd`；省略 `--ablation` 只评测四个主权重，省略 `--detection-ci` 则不执行检测 bootstrap。

**验收状态：** 作者 Windows（RTX 3080 Ti）环境下从本地原始视频新提取音频、重新生成协议、冻结权重推理、消融、全部15组报警预算、5000次配对 bootstrap 均通过。使用的是校验正确的本地权重及原始 CLIP/CLAP 编码器导出文件。外部重新下载权重及官方编码器重建路线尚未独立验收。详情见 [VERIFICATION.md](VERIFICATION.md)。

执行 `python make_tables.py` 可由包内参考统计格式化八张论文表格，不代表重新推理。

[论文引用](../README.md#citation) · [第三方代码与许可](../NOTICE.md)
