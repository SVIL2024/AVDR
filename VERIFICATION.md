# Reproduction checks

The authors ran the checkpoint evaluation on Windows with Python 3.11.18, torch 2.6.0+cu118, torchvision 0.21.0+cu118, NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, transformers 4.43.3, lightning 2.3.3, torchmetrics 1.4.0.post0 and safetensors 0.8.0. It covered both tasks, the optional ablations and the archived evidence.

## Checkpoint inference on the authors’ system

The following values were computed on the author's machine from the verified local checkpoints and aligned pre-extracted features:

| Method (%) | XD AP | MSAD AUROC | UCF AUROC |
| --- | ---: | ---: | ---: |
| Visual only | 75.407606 | 90.726531 | 80.075863 |
| Fixed CLAP | 80.949432 | 91.064691 | 80.260231 |
| Feature-dependent correction | 81.047937 | 90.995012 | 80.236596 |
| AVDR | 81.116168 | 91.071736 | 80.282881 |

The visual checkpoints for this full-length comparison were selected separately using target test performance. The alarm task uses the shared PreVAD checkpoint.

| AVDR alarm endpoint at source limits 5/5 | XD | MSAD | UCF |
| --- | ---: | ---: | ---: |
| Normal false alarms | 2/900 | 0/360 | 8/450 |
| Mismatched false alarms | 50/1359 | 8/357 | 35/420 |
| Correct first location | 231/453 | 12/119 | 25/140 |
| Selective correct first location | 196/453 | 11/119 | 17/140 |
| Correct top-three location | 241/453 | 12/119 | 29/140 |
| Selective correct top-three location | 204/453 | 11/119 | 20/140 |

The 5,000-draw paired comparison of strict selective recall (percentage points), AVDR minus global dual rejection, reproduced the 95% intervals [0.673, 3.441], [0, 0], and [0, 4.795] respectively.

UCF-Crime has 8/450 ordinary false alarms (1.78%) and 35/420 mismatch false alarms (8.33%). A pooled rate of 43/870 (4.94%) hides the mismatch budget violation. The 5% mismatch cap would allow 21 false alarms.

## Scope

- Seven checkpoints matched the configured SHA-256 hashes. The audio/visual input grid check covered 800 XD, 240 MSAD and 290 UCF videos.
- Smoke and complete forward evaluation passed for both tasks on each target.
- The native audit checked all 15 source calibration pairs and target budget-sweep counts from **archived evidence**, not a new source-model forward or fresh training.
- The run used local project checkpoints and audio features. It did not verify the accessibility or completeness of a public cloud-drive download, rebuild the pre-extracted features from original videos, or refit all model parameters. For independent evaluation, see DATA.md for the required locally prepared inputs. The official dataset links do not supply our aligned feature arrays or exact query protocol. No verification from newly downloaded raw videos has been performed for this public release.
- The release contains ten CPU tests, including a regression test for pooling unequal negative groups. The replay commands in [DATA.md](DATA.md#replay-and-paired-detection-intervals) check prediction metrics, alarm decisions and paired intervals separately from the original GPU run.
