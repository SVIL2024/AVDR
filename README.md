# Single-Query Alarms for Video Anomaly Detection with Audio-Visual Dual Rejection

**Yuhang Xie, Shifeng Li, Zhenshuo Chen, Shilong Du**  
School of Computer Science and Artificial Intelligence, Bohai University

[中文说明](README_zh.md) · [Data preparation](DATA.md) · [Verification](VERIFICATION.md)

If a camera records a collision, should a detector raise an alarm for an explosion? **AVDR** evaluates one request at a time. It uses sound to refine visual anomaly scores, looks for audio-visual evidence of the requested event near anomalous activity, and ranks candidate locations for accepted requests.

![AVDR detection, temporal matching and source calibration](assets/framework.png)

## Single-query alarms

We calibrate two 5% false alarm limits on PreVAD and transfer the same model and thresholds to each dataset. **Selective localized recall** credits a correct first location only if the detector also rejects all three alternative queries for that recording.

| Dataset | Global dual recall (%) | AVDR recall (%) | AVDR ordinary FPR (%) | AVDR mismatch FPR (%) |
| --- | ---: | ---: | ---: | ---: |
| XD-Violence | 41.28 | 43.27 | 0.22 | 3.68 |
| MSAD | 9.24 | 9.24 | 0.00 | 2.24 |
| UCF-Crime | 10.00 | 12.14 | 1.78 | **8.33** |

Both recall columns report selective localized recall (Table 4). On UCF-Crime, pooling the two groups gives 43/870 (4.94%), masking the 35/420 (8.33%) mismatch rate. Both dual rejection rules exceed the mismatch limit on this dataset.

## Installation

Use Python 3.11. For checkpoint inference, install PyTorch and torchvision for your device first. We tested PyTorch 2.6.0 and torchvision 0.21.0 with CUDA 11.8.

```bash
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
```

For CPU tests and table generation alone, install `requirements.txt` instead. These steps need no external data.

## Data preparation

### Model weights

[Download trained AVDR checkpoints (Quark Cloud Drive)](https://pan.quark.cn/s/6660791900f9).

Extract the shared `models` folder under `../artifacts/`. See [DATA.md](DATA.md) for the required checkpoint names and checksum verification.

### Datasets and feature sources

To respect the original dataset distribution terms, this repository does not mirror third-party videos, soundtracks or pre-extracted visual/audio features. Please obtain the data from the original providers.

| Resource | Official source |
| --- | --- |
| Visual features and visual preprocessing for PreVAD, XD, MSAD and UCF | [LaGoVAD-PreVAD](https://github.com/Kamino666/LaGoVAD-PreVAD) |
| PreVAD (source training videos) | [LaGoVAD-PreVAD](https://github.com/Kamino666/LaGoVAD-PreVAD) |
| XD-Violence (original videos for audio extraction) | [XD-Violence](https://roc-ng.github.io/XD-Violence/) |
| MSAD (original videos for audio extraction) | [MSAD](https://msad-dataset.github.io/) |
| UCF-Crime (original videos for audio extraction) | [UCF-Crime](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/) |
| CLIP ViT-B/16 | [OpenAI CLIP](https://huggingface.co/openai/clip-vit-base-patch16) |
| CLAP audio encoder | [LAION CLAP](https://huggingface.co/laion/clap-htsat-unfused) |

Extract audio features locally from the original videos and align them to the visual observations using the procedure in [DATA.md](DATA.md). Follow each provider's access conditions, including any restrictions on raw PreVAD videos. The dataset links point to official sources rather than AVDR-specific prepared audio files.

The released checkpoints and this repository do not alone provide every input required for exact checkpoint evaluation. Aligned feature arrays, the offline text model, query embeddings and the exact evaluation protocol files must also be prepared locally. The raw-video preparation and protocol-export pipeline is not included in this release. The included aggregate results and the table-generation and unit-test commands can be used without downloading the datasets. Additional archived evidence and training caches are also not distributed here.

## Evaluation

After preparing and checking the required local inputs, run from the repository root. The default evaluates full-length detection and single-query alarms on all three datasets.

```bash
python weights.py check ../artifacts
python weights.py run ../artifacts --device cuda:0 --report generated/forward.json
```

Use `--task alarms` for alarms only. Add `--ablation` to both commands to include the optional correction heads. See [additional experiments](DATA.md#additional-experiments) for calibration, paired bootstrap, replay and gain training.

## Full-length detection

| Method | XD AP (%) | MSAD AUROC (%) | UCF AUROC (%) |
| --- | ---: | ---: | ---: |
| LaGoVAD (reported) | 74.25 | 90.41 | 81.12 |
| LaGoVAD (reproduced) | 75.41 | 90.73 | 80.08 |
| AVDR | 81.12 | 91.07 | 80.28 |

These rows are from Table 1. Full-length detection uses dataset-specific visual checkpoints selected by target test performance. Alarms use one shared PreVAD checkpoint. To format all eight tables from the included reference statistics, run `python make_tables.py`.

## Citation

```bibtex
@misc{xieavdr,
  title  = {Single-Query Alarms for Video Anomaly Detection with Audio-Visual Dual Rejection},
  author = {Xie, Yuhang and Li, Shifeng and Chen, Zhenshuo and Du, Shilong},
  note   = {Manuscript}
}
```

## Acknowledgements

We thank the authors of [LaGoVAD-PreVAD](https://github.com/Kamino666/LaGoVAD-PreVAD), CLIP and LAION-CLAP. See [NOTICE.md](NOTICE.md) for attribution and licensing.
