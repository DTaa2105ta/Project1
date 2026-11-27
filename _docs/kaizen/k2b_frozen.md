# K2b: frozen post-processing for every arm (phase C)

Chosen once by the freeze rule of `_docs/kaizen/k2b.md` section 2 (Amendment 1 applies) on the
K1 sweep (`k1b644-20261126T141828Z-h100-base`, inference attempt 3, 95 dev images, pooled 3-class
AU-PRO@0.05) [M]. Report: `reports/k2b/phase_b.md`. Post-hoc on dev (k2b.md section 0).

| setting | frozen value |
|---|---|
| group fusion | **S1 only** (shallow group, layers `[0, 1, 2, 3]`, encoder target layers 2-5) |
| Gaussian sigma | **0 patch** (no blur) |
| pooling | not chosen; every arm reports top 1%, top 0.1% and max |

Rule outcome: S1 at sigma 0 has the best AU-PRO@0.05 of the 16 (fusion, sigma) cells, 0.3422
(next best: S1 at sigma 0.25, 0.3238). No tie, so no tie-break was needed (dof = 1).

Map path for A0, A1 and A2: S1 map from `cal_anomaly_maps` at the input size (bilinear,
`align_corners=True`), then bilinear to 256 (`align_corners=False`), no blur, then the frozen
aggregation rules. These values are not re-chosen per arm and not after any arm's result.
