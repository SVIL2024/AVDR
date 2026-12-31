# Data preparation and reproduction

Download addresses are listed in the [README](README.md#data-preparation). Keep external inputs outside Git. Redistribution and use of third-party weights and dataset features are subject to their original terms.

## Required inputs

Download the author-provided checkpoints from [Quark Cloud Drive](https://pan.quark.cn/s/6660791900f9) and obtain the third-party inputs from the providers listed in the [README](README.md#datasets-and-feature-sources). Prepare the following files in an `artifacts/` directory alongside the AVDR source directory. The official dataset links do not contain the complete AVDR-specific inputs. This release does not redistribute pre-extracted third-party features or provide an automated raw-video-to-protocol pipeline. The file layout and preprocessing requirements below document the inputs used in the authors' checkpoint verification.

| Relative location under artifacts/ | Contents |
| --- | --- |
| `models/target/best_{xd,msad,ucf}.ckpt` | Three target-specific visual model checkpoints |
| `models/shared/best_prevad.ckpt` | Common checkpoint for alarms |
| `models/temporal/best_{xd,msad,ucf}.ckpt` | Three optional acoustic correction checkpoints used by `--ablation` |
| `audio/audio_full_out/` | XD and MSAD `full_protocol.json`, `full_alignment.csv` and every file referenced by `output_npz` |
| `audio/ucf_audio_full_out/` | UCF files with the same layout |
| `visual/{xd,msad,ucf}/` | 800 XD, 240 MSAD and 290 UCF pre-extracted visual feature arrays in NPY format |
| `clip_text/` | Offline CLIP ViT-B/16 text model and tokenizer |
| `queries/{xd,msad,ucf}.npz` | Query names, sentences and frozen unit CLIP and CLAP query embeddings |
| `protocol/{xd,msad,ucf}.npz` | Video order, offsets, temporal annotations, classes, query roster and group identifiers |

Do not overwrite the same-named visual and correction checkpoints. Verify the seven expected files using:

```bash
python inventory.py ../artifacts/models --ablation
```

This command identifies weights by SHA-256. It does not reorganize them. Place each matched file at the output path shown by the command. The expected hashes for checkpoints, protocol files and archived evidence are in `configs/files.json`. The text model hashes are in `configs/text_snapshot.json`. Audio and visual arrays are checked for alignment, shape and validity. Query embeddings are checked against the label and text order, dimensions and unit norms. For locally generated inputs, keep the original identifiers, temporal annotations, query roster and ordering. The strict reference check requires the exact protocol file hashes listed in the repository.

### Preparing visual and audio inputs locally

- **Visual:** follow the original [LaGoVAD-PreVAD](https://github.com/Kamino666/LaGoVAD-PreVAD) instructions for the CLIP ViT-B/16 features and dataset split. Use the evaluation lists and annotations corresponding to the required video counts in the table above. Retain the center crop for UCF.
- **Audio:** obtain the original videos from [XD-Violence](https://roc-ng.github.io/XD-Violence/), [MSAD](https://msad-dataset.github.io/) and [UCF-Crime](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/). Decode the audio locally as mono at 48 kHz and preserve its timing relative to video. Use the frozen [CLAP HTS-AT unfused model](https://huggingface.co/laion/clap-htsat-unfused) with the revision listed in `configs/final_clap_prompt_bank.json`. Encode two-second windows at one-second intervals. Interpolate the normalized audio embeddings at visual observation times. Require the two interpolation anchors and the local 0.25-second interval to satisfy the -50 dBFS energy condition, with no extrapolation beyond the available audio. Do not assume that every video has usable audio.
- **Text and protocol:** obtain the [CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16) text model and tokenizer, construct frozen query embeddings from the descriptions in `configs/definitions.json`, and prepare the corresponding single-query evaluation roster. Exact matching of the authors' protocol requires the original video order, labels, offsets, request metadata and group IDs. Checkpoints and official data URLs by themselves do not regenerate these files. The repository includes the expected hashes and evaluation routines, but currently does not include the complete feature-extraction and protocol-generation utilities.

The two audio manifests must match the published CLAP model hash and -50 dBFS silence threshold. Each audio NPZ must contain `video_id`, `audio_valid`, `audio_features`, `audio_stream_count` and `frame_indices`. Both modalities use frame 4 followed by stride 8. Invalid audio rows contain zeros; fewer than five valid observations activates visual-only fallback for that video. The visual feature filename is the basename of the `feature` column in the alignment CSV. Use the center crop for UCF. Raw soundtracks alone are insufficient.

Query NPZs store `labels`, `text`, `image_text` and `audio_text` in `configs/definitions.json` order. Their unit-vector dimensions are (number of queries, 512). The detection verbalizations use seed 7; alarms use fixed sentences.

## Evaluation

Run from the repository root after installing the pinned core dependencies in `requirements-tested.txt` and selecting a compatible PyTorch/torchvision build. The authors used Windows, Python 3.11.18 and CUDA 11.8. For an initial single-video test per task and split:

```bash
python weights.py smoke ../artifacts --ablation --device cuda:0
```

For complete forward evaluation at the operating point 5/5:

```bash
python weights.py check ../artifacts --ablation
python weights.py run ../artifacts --ablation --device cuda:0 --report generated/forward.json
```

Omit `--ablation` for the main model and fixed fusion only. Other options are `--splits xd`, `--task full`, `--task alarms`, `--device cpu`, and `--audio DIR`, `--visual DIR`, `--text DIR` to override input paths. The full-length and alarm paths load the weights and compute predictions from aligned features without reading the archived predictions or saved alarm decisions. A changed file hash, mismatched annotation grid or difference from the reference results triggers an error. Different hardware and libraries can alter floating-point ties; keep the failure log for investigation rather than forcing a match.

For full-length detection, the visual checkpoints were selected separately using target test performance. For alarms, all targets use the shared PreVAD checkpoint and source-calibrated thresholds. At 5/5 the observed mismatch rate for UCF exceeds 5%. See [VERIFICATION.md](VERIFICATION.md) for validated results.

## Additional Experiments

The commands in this section document the optional experiments. Their archived evidence, prediction files and training caches are not included in the public repository as part of this source release. Run them only after preparing the matching local inputs.

### All alarm budgets and source calibration

The optional calibration input layout requires `native/{dev,xd,msad,ucf}_native_evidence.npz`. These files store the archived visual logit, acoustic contrast, visual/audio query match, valid-audio indicator and request metadata. Recalibrate AVDR's 15 operating points on the archived source evidence and test the target decisions:

```bash
python verify.py native ../artifacts --all-budgets --report generated/native.json
python paired.py ../artifacts/native --budget 5/5 --baseline loose_joint
```

To evaluate all 15 budget pairs after fresh checkpoint forward passes, `weights.py run` also supports `--all-budgets`. The reported author-side full forward verification used 5/5; the 15-pair source and target audit used archived evidence. These are separate checks.

### Replay and paired detection intervals

The optional replay input layout requires three `target/*_point_predictions.npz`, three `decisions/*.npz` and the matching protocol. The first holds archived visual, fixed-fusion and correction probabilities. The second stores triggers and zero-based locations at 5/5. Run:

```bash
python verify.py replay ../artifacts --report generated/replay.json
python detection_ci.py ../artifacts --report generated/detection_ci.json
```

Replay reconstructs the metrics and bootstrap intervals from the archived inputs. It does not perform model inference.

### Acoustic gain training

The fitted scalar and decision cutoffs are included in `configs/`. To refit the gain, the additional 68 `train/part_*.npz` shards and `native/dev_native_evidence.npz` are required. The training-cache hashes and sampling metadata are in `configs/training.json`.

```bash
python train_gain.py ../artifacts
```

The fitted parameters are written separately to `generated/refit.json`. No visual backbone retraining or complete raw-video feature extraction pipeline is included. For original visual feature extraction and training, refer to [LaGoVAD](https://github.com/Kamino666/LaGoVAD-PreVAD). The optional `shared/` archives are used only by the historical `evaluate.py shared` mode.

### Tables and false alarms

Run `python make_tables.py` to write LaTeX rows to `generated/` without running inference. Tables 1–7 and A.1 correspond to `full`, `audio`, `rank`, `alarms`, `paired`, `mechanism`, `integral` and `asym`. The first 13 rows of Table 1 are literature values in `results/published.csv`. The source column identifies the original publications (†), Zanella et al. (‡) or Liu et al. (§), using the manuscript's citation keys. The last two rows use `results/detection.csv`.

At 5/5 the forward, replay and native reports include `avdr_false_alarms_5_5` with counts, totals and percentages for ordinary, mismatched and pooled negative requests. The pooled rate divides total false alarms by total negative requests. Only the two separate rates determine budget compliance.
