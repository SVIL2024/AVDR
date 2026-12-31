# Reproduction checks

## Fresh target-data evaluation

The v18.13 checkpoint and preparation implementation was validated on the authors' Windows system with an NVIDIA GeForce RTX 3080 Ti. The run used the original local videos, provider visual features and verified local model files. Audio was extracted anew (XD/MSAD on CUDA, UCF on CPU), the target query protocol was reconstructed, and both tasks were evaluated anew on CUDA. No previous target prediction or alarm-decision cache was used. All seven checkpoint SHA-256 values matched the release contract.

The validated environment was Python 3.11.18, torch 2.6.0+cu118, torchvision 0.21.0+cu118, NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, transformers 4.43.3, lightning 2.3.3, torchmetrics 1.4.0.post0, safetensors 0.8.0 and SciPy 1.14.0. FFmpeg and FFprobe were version 9.1.

### Input and protocol checks

| Check | XD | MSAD | UCF |
| --- | ---: | ---: | ---: |
| Original video–visual feature pairs | 800 | 240 | 290 |
| Videos with eligible audio | 797 | 66 | 45 |
| Reconstructed alarm requests | 2,712 | 836 | 1,010 |
| Protocol array hashes | Pass | Pass | Pass |

All ten array hashes per split matched. The SHA-256 of the compressed NPZ container can differ due to serialization; all array values, shapes and dtypes must match. The CLAP text bank passed its cosine agreement check against the reference text parameters.

### Full-length detection

| Method (%) | XD AP | MSAD AUROC | UCF AUROC |
| --- | ---: | ---: | ---: |
| Visual only | 75.407606 | 90.726531 | 80.075863 |
| Fixed CLAP | 80.949432 | 91.064691 | 80.260231 |
| Feature-dependent correction | 81.047937 | 90.995012 | 80.236596 |
| AVDR | 81.116168 | 91.071736 | 80.282881 |

The maximum absolute deviation from the reference detection metrics across these four methods and three datasets was approximately 0.0000021 percentage points. The corresponding 5,000-draw group-paired detection interval checks also passed.

The visual checkpoints for this full-length comparison were selected separately using target test performance. The alarm task uses the shared PreVAD checkpoint.

### Single-query alarm results

| AVDR alarm endpoint at source limits 5/5 | XD | MSAD | UCF |
| --- | ---: | ---: | ---: |
| Normal false alarms | 2/900 | 0/360 | 8/450 |
| Mismatched false alarms | 50/1359 | 8/357 | 35/420 |
| Correct first location | 231/453 | 12/119 | 25/140 |
| Selective correct first location | 196/453 | 11/119 | 17/140 |
| Correct top-three location | 241/453 | 12/119 | 29/140 |
| Selective correct top-three location | 204/453 | 11/119 | 20/140 |

The 5,000-draw paired comparison of strict selective recall (percentage points), AVDR minus global dual rejection, reproduced the 95% intervals [0.673, 3.441], [0, 0], and [0, 4.795], respectively. All 3,150 evaluation counts (three datasets, 15 budget pairs, 10 methods, seven metrics) matched the reference statistics, along with the budget-sweep summaries and the checked paired alarm intervals.

UCF-Crime has 8/450 ordinary false alarms (1.78%) and 35/420 mismatch false alarms (8.33%). The pooled rate of 43/870 (4.94%) does not establish compliance with the individual 5% mismatch budget.

## Verification scope

- The complete author-side fresh target evaluation passed for all three datasets, including all 16 unit tests, acoustic ablations and 5,000-draw paired comparisons. It reused official visual features, the frozen gain, acoustic prototypes and source-calibrated thresholds; it did not retrain the model, extract new visual features or redo PreVAD calibration.
- The validated run used the exact existing local audio-only CLAP and detector CLIP text exports, the verified projected CLIP and full CLAP weights, and local official test inputs. The repository supports building those exports from the original public encoders, but a clean external-download/encoder-rebuild evaluation and the accessibility/completeness of the cloud-drive share have not been independently tested. Compare downloaded checkpoints against the seven release hashes.
- `python make_tables.py` formats the included aggregate reference statistics. Historical replay/refit utilities require additional source evidence not distributed here; they are not required for fresh target inference. Third-party published comparison scores are cited reference values, not runs performed by this release.
- The small anonymized score fixtures used by the regression test have no video names, identifiers, frames, labels or feature embeddings. They are not used by the target prediction pipeline. Only the necessary score columns are included.

The evaluation fails closed on changed annotation grids, audio eligibility, query identities, metric values or alarm counts. For commands and the expected input layout, see [DATA.md](DATA.md). A passing unit test or table-formatting command alone is not a checkpoint reproduction.
