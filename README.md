# project1: small-defect anomaly detection on cast parts (HSS-IAD x Dinomaly2)

An unsupervised anomaly detector, **Dinomaly2** (frozen DINOv2 encoder + reconstruction decoder),
trained on **good images only**, finds and localizes very small surface defects on cast parts
(HSS-IAD, Casting 1-3). Every result is measured under a frozen protocol, on a fixed dev split,
with 95% bootstrap confidence intervals and **paired** comparisons between model steps. GPU work
runs on Modal, every run is tracked in MLflow, and the results tables are rebuilt from committed
files and checked byte for byte by the tests. Personal, non-commercial project.

## Examples: the clearest localizations of the final model (K2 A2m)

Selected best cases from the K2 visual check (`reports/k2b/phase_c.md`, section 4), one per class:
input | ground truth (green) | K1-based map (A0) | final map (A2m). Dev images, one colour scale
per model. They show what the model can do on its best images, **not** its average performance
(see Results).

| class 1: stamped disc | class 2: scratch | class 3: scratch |
|---|---|---|
| ![disc, class 1](https://github.com/DTaa2105ta/hss-iad-demo-media/raw/main/k2_best_class1_disc.png) | ![scratch, class 2](https://github.com/DTaa2105ta/hss-iad-demo-media/raw/main/k2_best_class2_scratch.png) | ![scratch, class 3](https://github.com/DTaa2105ta/hss-iad-demo-media/raw/main/k2_best_class3_scratch.png) |
| `Casting_class1 .../2022-02-23_14_22_04_577-1_1_3`, region 8: A0 dark, A2m a distinct spot | `Casting_class2 .../2022-02-23_15_06_02_441-2_2_1`, region 2: streak along the scratch | `Casting_class3 .../2022-02-23_14_35_30_213-1_2_1`, region 1: A0 dark, A2m a clear spot |

Images: HSS-IAD (Wang et al., arXiv:2504.12689), non-commercial research use with attribution.

## Results [M]

Dev split only: 95 images (41 good, 54 defective), pooled over the three classes, training seed 9,
`estimate [95% CI]`. Full table, I-AUROC for all three image-score aggregations and every paired
difference: [`reports/leaderboard.md`](reports/leaderboard.md) (`uv run p1 leaderboard`).

| step | what changed | I-AUROC | AU-PRO@0.30 | recall, defects < 1 patch | latency (L4) |
|---|---|---|---|---|---|
| R0-392 | baseline: ViT-S, 392 px | 0.663 [0.551, 0.785] | 0.517 [0.442, 0.598] | 0.439 [0.215, 0.610] | 20 ms |
| R0-644 | input 644 px | 0.613 [0.494, 0.735] | 0.571 [0.500, 0.647] | 0.480 [0.302, 0.635] | 45 ms |
| K1 | encoder ViT-B | 0.640 [0.525, 0.761] | 0.619 [0.544, 0.694] | 0.563 [0.366, 0.689] | 129 ms |
| K2 A0 | K1 checkpoint, shallow-layer map, no blur | 0.655 [0.533, 0.774] | 0.712 [0.659, 0.767] | 0.704 [0.617, 0.794] | 125 ms |
| K2 A2m | trained on native 518 px crops, 9 tiles | 0.665 [0.552, 0.782] | 0.798 [0.749, 0.844] | 0.863 [0.791, 0.916] | 711 ms |

I-AUROC: image-level score `top_1pct` (mean of the top 1% map pixels). AU-PRO@0.30: per-region
overlap, integrated up to a pixel false-positive rate of 30%. Recall: share of the 611 ground-truth
regions smaller than one 392 px patch whose peak is above the pixel threshold that flags 5% of the
good-image pixels.

- **Localization improved at every step.** Each paired AU-PRO@0.30 difference against the step
  before has an interval that excludes 0. Small-defect recall went from 0.44 to 0.86.
- **Image-level detection did not improve in a measurable way** (I-AUROC 0.61-0.67, paired
  intervals include 0 at `top_1pct`). Error analysis (baseline): three good class 3 images score above
  every defective one (responses at the image border and at bores), and 611 of 623 defects are smaller
  than one patch, so the image score is dominated by normal structure.
- **K2 is post-hoc on dev**: its post-processing and its arm were chosen on the same 95 images, so
  its rows are optimistic. The holdout (65 images) is still closed. A2m's gain costs 9 tiles per
  image (about 5.5x the K1 latency).

## How it works

```mermaid
flowchart LR
  S[split.json + frozen config<br/>sha256 checked by every job] --> T[train<br/>Modal GPU]
  X[configs/experiments/*.yaml] -. P1_* .-> T
  T -->|checkpoint + metadata| V[(Modal Volume)]
  V --> I[infer dev images<br/>Modal L4]
  I -->|256x256 maps, scores| V
  V -->|local mirror| E[evaluate<br/>metrics + bootstrap CIs]
  E --> C[compare<br/>paired A - B]
  E & C --> L[leaderboard.md]
  T & I & E -.-> M[(MLflow)]
  V --> P[dev-viz / demo<br/>pictures]
```

| package | role |
|---|---|
| `project1.core` | frozen config, split, data contracts, the one metric module (I-AUROC, AU-PRO, recall by size), bootstrap CIs |
| `project1.ops` | MLflow wrapper, Modal cost caps, experiment files |
| `project1.model` | thin adapter around the pinned Dinomaly2 submodule (the only torch code) |
| `project1.pipeline` | inference post-processing, scoring, paired comparison, leaderboard |
| `project1.viz`, `project1.kaizen2`, `project1.analysis` | pictures; kaizen-2 research code; data audit |
| `modal_jobs/` | the GPU jobs (train, infer, K2 group maps, K2 evaluation) |

Layers and the rules that keep them apart: [docs/architecture.md](docs/architecture.md).

## Run it

```bash
git clone --recurse-submodules <this repository> project1 && cd project1
uv sync                       # Python 3.12 from uv.lock, CPU only
uv run pytest                 # unit, integration and regression tests
uv run p1 leaderboard         # rebuild the results table from committed files
git diff --exit-code reports/ # byte-identical
```

Without uv: `docker compose run --rm app p1 leaderboard`. The full flow (data upload, training and
inference on Modal, evaluation, comparison, pictures, MLflow UI):
**[docs/runbook.md](docs/runbook.md)**.

## Experiment tracking

Every training, inference and evaluation run is an MLflow run with its config hash, split hash,
git and submodule commits, seed, GPU and cost; reruns get a new attempt number and never
overwrite. Why MLflow, and the screenshots that show the R0 -> K1 -> K2 history:
[docs/mlflow.md](docs/mlflow.md).

## Limitations

- Dev split only (95 images); wide intervals; per-class numbers are descriptive only. One training
  seed per step (A2m has three: `reports/k2b/phase_c_seeds.json`).
- Not an inspection system: no OK / REVIEW / NG threshold (dropped from the MVP, plan section 14,
  2026-11-28); image-level detection is weak.
- 1022 px was not trained in round 0 (cost and time). Latency is from one GPU type (L4, batch 1).
- Upstream Dinomaly2 is a preview release; every deviation is listed in the
  [model card](docs/model-card.md). Checkpoints are not published.

## Attribution and license

- Dataset: HSS-IAD (Wang et al., ICME 2025, arXiv:2504.12689,
  <https://github.com/Qiqigeww/HSS-IAD-Dataset>), used non-commercially with attribution. No
  dataset image is in this repository.
- Method: Dinomaly2 (Guo et al., arXiv:2510.17611, <https://github.com/guojiajeremy/Dinomaly2>);
  git submodule `third_party/Dinomaly2` pinned to `d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17`, code
  not edited; encoder: DINOv2 with registers (Meta, Apache-2.0).
- This repository's code: Apache License 2.0 ([LICENSE](LICENSE)); third-party notices:
  [NOTICE](NOTICE).
