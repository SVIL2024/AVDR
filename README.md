# Single-Query Alarms for Video Anomaly Detection with Audio-Visual Dual Rejection

**Yuhang Xie, Shifeng Li, Zhenshuo Chen, Shilong Du**  
School of Computer Science and Artificial Intelligence, Bohai University

[中文说明](docs/README_zh.md) · [Data preparation](docs/DATA.md) · [Reproduction checks](docs/VERIFICATION.md)

AVDR addresses single-query alarms in offline video anomaly detection. It combines acoustic evidence with visual anomaly scores, rejects queries without temporally consistent evidence, and uses anomaly-guided localization for accepted queries. The alarm protocol evaluates ordinary and mismatched requests under separate false-alarm limits.

```mermaid
flowchart LR
    V[Visual features] --> D[Visual anomaly detector]
    A[Audio windows] --> C[CLAP acoustic contrast]
    C --> G[Learned acoustic gain]
    D --> S[Audio-visual anomaly scores]
    G --> S
    Q[Text query] --> M[Audio-visual query matching]
    V --> M
    A --> M
    S --> T[Temporal support]
    M --> T
    S --> R[Dual rejection]
    T --> R
    P[PreVAD calibrated thresholds] --> R
    R -->|Accept| L[Anomaly-guided localization]
    R -->|Reject| N[No alarm]
```

## Results

### Full-length detection (%)

| Method | XD AP | MSAD AUROC | UCF AUROC |
| --- | ---: | ---: | ---: |
| LaGoVAD (reported) | 74.25 | 90.41 | **81.12** |
| LaGoVAD (reproduced) | 75.41 | 90.73 | 80.08 |
| AVDR | **81.12** | **91.07** | 80.28 |

Full-length detection uses dataset-specific visual checkpoints selected by target test performance; alarms use one shared PreVAD checkpoint. The reported LaGoVAD row is from its publication.

### Single-query alarms (%)

Both false-alarm budgets are set to 5% on PreVAD. Selective localized recall (RS@1) requires a correct first location and rejection of all three alternative queries for the recording.

| Dataset | Global dual RS@1 | AVDR RS@1 | AVDR ordinary FPR | AVDR mismatch FPR |
| --- | ---: | ---: | ---: | ---: |
| XD-Violence | 41.28 | 43.27 | 0.22 | 3.68 |
| MSAD | 9.24 | 9.24 | 0.00 | 2.24 |
| UCF-Crime | 10.00 | 12.14 | 1.78 | 8.33 |

On UCF-Crime, the pooled false-alarm rate is 4.94%, but the mismatch rate exceeds the source budget (8.33%).

## Installation

Use Python 3.11, [FFmpeg](https://ffmpeg.org/download.html) (including FFprobe), and a device-compatible PyTorch/torchvision installation. The validated environment used PyTorch 2.6.0 and torchvision 0.21.0 with CUDA 11.8.

```bash
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
```

For CPU unit tests and reference table formatting only, use `requirements.txt` instead.

## Data preparation

### Checkpoints

[Download AVDR checkpoints (Quark Cloud Drive)](https://pan.quark.cn/s/6660791900f9). Extract the `models` folder under `../artifacts/`.

```bash
python -m tools.inventory ../artifacts/models --ablation
```

Four main checkpoints are needed for detection and alarms; three additional checkpoints support the acoustic ablation. All seven are identified by SHA-256, not just filename.

### Datasets and pretrained encoders

Obtain data from the original providers under their access and usage conditions.

| Resource | Source |
| --- | --- |
| Visual features, annotations and PreVAD | [LaGoVAD-PreVAD](https://github.com/Kamino666/LaGoVAD-PreVAD) |
| XD-Violence videos | [XD-Violence](https://roc-ng.github.io/XD-Violence/) |
| MSAD videos | [MSAD](https://msad-dataset.github.io/) |
| UCF-Crime videos | [UCF-Crime](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/) |
| CLIP ViT-B/16 | [OpenAI CLIP](https://github.com/openai/CLIP) |
| CLAP | [LAION CLAP](https://huggingface.co/laion/clap-htsat-unfused) |

No third-party videos, audio recordings, video frames, pre-extracted visual/audio feature arrays or third-party weights are distributed in this repository. Clone LaGoVAD next to AVDR and download its original features and test annotations. The audio extraction script uses the original videos locally.

## Reproduction

From the AVDR directory, follow the layout in [DATA.md](docs/DATA.md) and run:

```bash
python prepare.py reproduce --xd-videos ../datasets/XD --msad-videos ../datasets/MSAD --ucf-videos ../datasets/UCF --device cuda:0 --ablation --detection-ci
```

This prepares the audio features and query embeddings, reconstructs the alarm protocol, checks input integrity, evaluates the frozen checkpoints and runs the 15 target budget pairs and paired bootstrap. No retraining or saved target prediction caches are required. The learned gain and source-calibrated thresholds are released as frozen parameters.

For the validated device settings (XD/MSAD audio on GPU, UCF audio on CPU), use the staged commands in [DATA.md](docs/DATA.md#2-prepare-check-and-evaluate). Use `--splits xd` to evaluate a single dataset. Omit `--ablation` if you have only the four main checkpoints; omit `--detection-ci` to skip the detection bootstrap.

**Reproduction status:** On the authors' Windows system (RTX 3080 Ti), fresh audio extraction from the original local videos, protocol reconstruction, checkpoint inference, detection ablations, all 15 target budget pairs and 5,000-draw paired bootstrap checks passed for XD, MSAD and UCF. That run used verified local checkpoints and the exact archived CLIP/CLAP encoder exports. A clean external download and encoder rebuild has not yet been independently tested. See [verification details](docs/VERIFICATION.md).

To format eight manuscript tables from the included reference statistics (without inference), run `python make_tables.py`.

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
