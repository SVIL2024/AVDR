# Data preparation and independent checkpoint evaluation

The target pipeline uses **official data**, the released trained checkpoints and the original public pretrained encoders (or their hash-verified local exports). It does not require the authors' extracted audio, prediction files or saved test decisions. Follow each dataset's original access and use conditions; this repository does not redistribute video, audio, visual/audio feature arrays, or third-party model weights.

## 1. Download the inputs

1. Clone [LaGoVAD-PreVAD](https://github.com/Kamino666/LaGoVAD-PreVAD) alongside AVDR. Its `data/other_datasets` directory contains the official evaluation JSON lists. Download its visual features (or use its original CLIP feature extraction) for XD, MSAD and UCF. Use the original center-crop visual arrays for XD and UCF, and the MSAD arrays. Preserve the NPY filenames and the native [T,512] dimensions.
2. Obtain the original target videos from [XD-Violence](https://roc-ng.github.io/XD-Violence/), [MSAD](https://msad-dataset.github.io/) and [UCF-Crime](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/). Extract each downloaded archive to a local folder. The input search is recursive and case-insensitive; conflicting same-name files stop preparation. The actual audio stream in the original video is used; a missing video is an error, never interpreted as silence.
3. Download [the trained AVDR models](https://pan.quark.cn/s/6660791900f9) and extract the `models` folder under `../artifacts/`. Names alone are insufficient because visual and acoustic correction checkpoints may have the same basename. `prepare.py models` identifies and stages the files by SHA-256. The four main weights are the three detection checkpoints and one shared alarm checkpoint. With `--ablation`, three additional correction heads must also be available.
4. Install Python, PyTorch/torchvision and FFmpeg/FFprobe as described in the README. Preparation downloads the public original [OpenAI CLIP](https://github.com/openai/CLIP) ViT-B/16 and the [LAION CLAP](https://huggingface.co/laion/clap-htsat-unfused) full snapshot at the pinned revision in `configs/final_clap_prompt_bank.json`. The original full-weight SHA-256 values are checked. Downloads can take time and require several GB of disk space. No data or model archive is sent anywhere by the scripts.

Example local layout, with directories containing the extracted official files:

```text
workspace/
  AVDR/
  LaGoVAD-PreVAD/
    data/other_datasets/
      xd_test_anno.json
      msad_test_anno.json
      ucf_test_anno.json
      xd_features_center_crop/
      msad_features/
      ucf_features_center_crop/
  datasets/
    XD/
    MSAD/
    UCF/
  artifacts/
    models/                # extracted Quark models
```

The folder names are examples, not requirements. The `--xd-features`, `--msad-features`, `--ucf-features` and `--annotations` options override default paths. `--weights-dir` accepts a separate downloaded checkpoint folder. Use explicit paths if duplicate crops or dataset versions are installed.

## 2. Prepare, check and evaluate

Run from AVDR. To check file pairing and stage the visual arrays:

```cmd
python prepare.py plan --xd-videos ../datasets/XD --msad-videos ../datasets/MSAD --ucf-videos ../datasets/UCF
```

Prepare all required inputs, check the SHA-256 values, run frozen checkpoint inference on the three targets and evaluate the 15 source-calibrated operating points:

```cmd
python prepare.py reproduce --xd-videos ../datasets/XD --msad-videos ../datasets/MSAD --ucf-videos ../datasets/UCF --device cuda:0 --ablation --detection-ci
```

Omit `--ablation` if you only downloaded the four main checkpoints. `--detection-ci` evaluates 5,000 fresh group-paired bootstrap draws for full-length metrics; it is optional and may be slow. The alarm comparison includes 5,000 paired draws at 5/5. The default `--artifacts ../artifacts` and `--lagovad ../LaGoVAD-PreVAD` can be overridden. A single dataset can be run with `--splits xd` (or `msad` or `ucf`); only the corresponding video directory is then required. `--device cpu` works in principle but is slow and has not been independently validated for the published metrics.

The staged commands below keep the device settings of the successful author-side validation: CUDA for XD/MSAD audio extraction, CPU for UCF audio extraction, and CUDA for inference. The public encoder download/rebuild route is supported but has not yet undergone a clean external end-to-end validation. The author-side run used verified local encoder exports (see below).

```cmd
python prepare.py models --ablation
python prepare.py download
python prepare.py audio --splits xd msad --xd-videos ../datasets/XD --msad-videos ../datasets/MSAD --device cuda:0
python prepare.py audio --splits ucf --ucf-videos ../datasets/UCF --device cpu
python prepare.py protocol
python prepare.py queries --device cuda:0
python weights.py check ../artifacts --ablation
python weights.py smoke ../artifacts --ablation --device cuda:0
python weights.py run ../artifacts --ablation --all-budgets --detection-ci --device cuda:0 --report generated/forward.json
```

Run individual actions again to resume an interrupted extraction. The `audio` command checks and stages the visual arrays before extraction. The progress ledger is tied to file sizes/timestamps, model hashes, code hashes, batch size and device; cached output hashes are rechecked. A changed extraction configuration may require a new audio output directory. Do not edit the reference masks or expected results to force a match. Check the error and source files instead. The `all` action performs preparation and the input check only; `reproduce` also calls evaluation. Use `--no-download` with either action to use already downloaded encoders.

If you have the exact audio-only CLAP export used in validation, add `--clap-audio PATH` to both staged audio commands. The script verifies each file hash. The full public CLAP snapshot is still required for text-query generation. If you have the authors' exact offline CLIP text-only export, put it at `artifacts/clip_text`. Otherwise the code converts text-layer tensors directly from the verified original OpenAI ViT-B/16 checkpoint and saves a provenance manifest; the newly serialized files need not be byte-identical to the previous export. The evaluator reports which path was used. The authors' successful fresh target run used the exact local audio and detector-text exports rather than the new public-source rebuild. Keep the original source weight file in `artifacts/encoders/ViT-B-16.pt`.

## 3. Reproduction input contract

| Relative path under artifacts/ | Contents |
| --- | --- |
| `models/target/best_{xd,msad,ucf}.ckpt` | Three visual checkpoints used for full-length detection |
| `models/shared/best_prevad.ckpt` | Shared alarm checkpoint |
| `models/temporal/best_{xd,msad,ucf}.ckpt` | Optional acoustic correction checkpoints |
| `visual/{xd,msad,ucf}/` | 800, 240, and 290 provider visual arrays |
| `audio/audio_full_out/` | Local XD/MSAD alignment CSV and audio NPZs |
| `audio/ucf_audio_full_out/` | Local UCF alignment CSV and audio NPZs |
| `encoders/` | Downloaded original public encoder files |
| `clip_text/` | Original or locally rebuilt detector text tower/tokenizer |
| `queries/{xd,msad,ucf}.npz` | Frozen CLIP and CLAP text-query embeddings |
| `protocol/{xd,msad,ucf}.npz` | Reconstructed labels, video ordering, offsets, query roster and source-group identities |

**Audio.** `preparation/audio.py` preserves the original extraction functions: FFprobe display-order frame timestamps, indices 4 + 8t, FFmpeg-resampled mono PCM at 48 kHz with original audio PTS, two-second CLAP windows at one-second anchors, the original padding and interpolation, a -50 dBFS energy threshold and 0.25-second local silence window. For UCF, the original verified-prefix alignment rule is used when decoded frames are incomplete; unverified rows remain invalid. There is no extrapolation. Invalid embeddings are zero. A video with fewer than five valid observations falls back to visual-only inference. No WAV files are retained by the preparation script. Expected eligible-video counts: XD 797/800, MSAD 66/240, UCF 45/290.

**Protocol.** `configs/protocol_roster.json` is our experiment's query selection/ordering metadata and grid validation fingerprints, not copied source annotations or saved model predictions. `preparation/protocol.py` reads the original test JSON files at runtime, reconstructs temporal labels in the original float32 arithmetic, uses measured feature lengths and audio eligibility, and creates the fixed normal, matched and mismatched request queue. It checks all array contents (including dtype and shape) against the authors' reference hashes. The reconstructed arrays must match exactly; a different ZIP compression serialization is permitted only when all array hashes match. The original 2,712/836/1,010 requests are retained for XD/MSAD/UCF. Ordinary/mismatched/matched counts are 900/1359/453, 360/357/119 and 450/420/140, respectively.

**Text.** The projected original OpenAI CLIP text encoder supplies visual query matches; the detector uses its separate unprojected text tower. Frozen CLAP query vectors for XD/MSAD and the PreVAD reference are derived from the user-authored query sentences, not from dataset audio. The script reconstructs the text bank, verifies its cosine agreement against these small reference text-only parameters, and uses the original stored XD/MSAD query vectors. UCF query vectors are computed from the same full checkpoint using the original ordered batch procedure. The learned gain and the source-calibrated thresholds are distributed in `configs/` as fitted parameters.

**Validation.** Full-length detection uses dataset-specific visual checkpoints selected by target test performance; all alarm datasets use the shared PreVAD checkpoint and source-calibrated thresholds. The evaluator compares fresh scores with the reported rounded values and numerical tolerances, and alarm counts with exact reference counts. A mismatch raises an error; it does not copy values from the reference tables. See [verification](VERIFICATION.md).

## 4. Additional experiments and scope

The repository includes the learned gain and all 15 source-calibrated budget pairs; target checkpoint evaluation does not refit them. Repeating original PreVAD calibration, gain fitting, backbone training and separate historical ablations is a different task. The original source-evidence and training caches are not shipped, and a new PreVAD raw-video-to-source-calibration run has not been verified here. Source dataset access: [PreVAD](https://github.com/Kamino666/LaGoVAD-PreVAD).

The optional archived-evidence commands are documented here for research users who already have those original artifacts. No cache is needed for the target pipeline above.

```cmd
python verify.py native ../artifacts --all-budgets --report generated/native.json
python -m tools.paired ../artifacts/native --budget 5/5 --baseline loose_joint
python verify.py replay ../artifacts --report generated/replay.json
python -m tools.detection_ci ../artifacts --report generated/detection_ci.json
python train_gain.py ../artifacts
```

The first two require `native/{dev,xd,msad,ucf}_native_evidence.npz`. The replay/interval commands need the archived point logits and decisions under `target/` and `decisions/`; the gain refit requires `train/part_*.npz` and source evidence. Their checksums are in the configuration files. They are not necessary to run the released parameters on the target datasets. Use `weights.py run --detection-ci` instead for the fresh detection bootstrap and `--all-budgets` for the fresh target sweep.

Generate the eight reference table bodies without model inference:

```cmd
python make_tables.py
```

Reference table generation is not independent inference. At 5/5, UCF's separate mismatch FPR exceeds 5%; the pooled 4.94% does not establish budget compliance.

See [third-party attribution](../NOTICE.md) and [README](../README.md).
