# Single-Query Alarms for Video Anomaly Detection with Audio-Visual Dual Rejection

**谢宇航、李石峰、陈振硕、杜世龙**  
渤海大学计算机科学与人工智能学院

[English](README.md) · [数据下载](README.md#data-preparation) · [数据目录](DATA.md) · [复现说明](VERIFICATION.md)

监控画面中发生了碰撞，用户只关注爆炸，系统应该报警吗？AVDR 每次独立判断一个查询。它用声音补充视觉异常分数，在异常活动附近寻找与查询匹配的视听证据。接受请求后，再用附近的异常分数对候选位置排序。

![AVDR 视听检测、时间匹配与源域校准](assets/framework.png)

## 单查询报警

在 PreVAD 上将普通请求和错配请求的误报预算分别设为 5%，将同一模型和阈值迁移至三个数据集。只有首次定位命中标注区间，且同一视频的三个备选查询均被拒绝，才计入选择性定位召回率。

| 数据集 | 全局双重拒报召回率 (%) | AVDR 召回率 (%) | AVDR 普通误报率 (%) | AVDR 错配误报率 (%) |
| --- | ---: | ---: | ---: | ---: |
| XD-Violence | 41.28 | 43.27 | 0.22 | 3.68 |
| MSAD | 9.24 | 9.24 | 0.00 | 2.24 |
| UCF-Crime | 10.00 | 12.14 | 1.78 | **8.33** |

两列召回率均为论文表 4 的选择性定位召回率。UCF-Crime 上，合并误报率为 43/870（4.94%），但错配误报率为 35/420（8.33%）。两种双重拒报方法在该数据集上均超出错配预算。

## 数据与模型权重

- 模型权重：[夸克网盘 models](https://pan.quark.cn/s/6660791900f9)。下载后按 [DATA.md](DATA.md) 放置及校验。
- 视觉特征及视觉预处理：[LaGoVAD-PreVAD 官方仓库](https://github.com/Kamino666/LaGoVAD-PreVAD)。
- 源域 PreVAD 训练视频：[LaGoVAD-PreVAD 官方数据入口](https://github.com/Kamino666/LaGoVAD-PreVAD)，遵守原始数据访问条件。
- 原始视频与音频来源：[XD-Violence](https://roc-ng.github.io/XD-Violence/)、[MSAD](https://msad-dataset.github.io/)、[UCF-Crime](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/)。
- 预训练模型：[CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16)、[CLAP](https://huggingface.co/laion/clap-htsat-unfused)。

本仓库不转发第三方原始视频、音轨或预提取的视听特征。请从各数据集官方入口按其使用条款获取视频，在本地提取并对齐音频特征。上述官方入口不提供本项目已对齐的音频特征包。

## 环境与复现

使用 Python 3.11。运行权重推理前，先安装与设备匹配的 PyTorch 和 torchvision。原验证环境使用 PyTorch 2.6.0、torchvision 0.21.0 和 CUDA 11.8。

```bash
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
```

只运行单元测试和生成表格时，安装 `requirements.txt` 即可，无需下载外部数据。

从上面的官方来源获取数据与模型，并按 [DATA.md](DATA.md) 在项目同级的 `artifacts/` 中准备权重、视觉特征、对齐音频特征、离线文本模型、查询向量和严格对应的评测清单。本次发布不包含从原始视频到完整输入及协议的自动转换流程，也未分发归档证据和训练缓存。准备齐全并通过检查后，在项目根目录执行以下命令。

```bash
python weights.py check ../artifacts
python weights.py run ../artifacts --device cuda:0 --report generated/forward.json
```

默认使用四份主权重，评测三个数据集的全长检测和单查询报警，无需重新训练。仅运行报警时添加 `--task alarms`。另有三份消融权重时，可在两条命令末尾添加 `--ablation`。校准、配对 bootstrap、预测回放和增益训练见[补充说明](DATA.md#additional-experiments)。

## 全长检测

| 方法 | XD AP (%) | MSAD AUROC (%) | UCF AUROC (%) |
| --- | ---: | ---: | ---: |
| LaGoVAD（原论文） | 74.25 | 90.41 | 81.12 |
| LaGoVAD（复现） | 75.41 | 90.73 | 80.08 |
| AVDR | 81.12 | 91.07 | 80.28 |

以上为论文表 1 的部分结果。全长检测按各目标测试集表现分别选择视觉权重。报警使用同一份 PreVAD 视觉权重。执行 `python make_tables.py` 可从包内参考统计生成全部八张表的数据行。

[论文引用](README.md#citation) · [第三方代码与许可](NOTICE.md)
