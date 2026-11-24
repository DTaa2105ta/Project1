# Casting 1-3 data statistics (task #5, v2)

All numbers are [M] (our measurement) unless marked *estimate*. Aggregates only.

## How to reproduce

```bash
uv run python -m project1.casting_stats --data HSS-IAD --out reports/casting_stats
```

This rewrites `summary.json` and `report.md`; two runs give byte-identical `summary.json`.

## Definitions

- **Defect region**: 8-connected component of the binary mask (pixel value > 127), `scipy.ndimage.label` with a 3x3 structure.
- **Defect area %**: mask pixels / all pixels, at native 1024x1024.
- **Area in patches**: the mask is resized to R x R (PIL BILINEAR on float mask, re-binarised at >= 0.5), regions are labelled again, and the largest region's pixel count is divided by 14^2 = 196. R = 392, 644, 1022. A mask with no region left after resizing counts as 0 patches (i.e. < 1 patch).
- **Brightness**: mean of the 8-bit grayscale (`convert('L')`) of the image file, per image; class values are the mean over images.
- **Pairing**: `test/defective/X.jpg` <-> `ground_truth/defective/X_mask.png`.
- Medians: `numpy.median`. Medians of defect statistics use only images with a usable mask.

## Counts

| | class1 | class2 | class3 | pooled |
|---|---|---|---|---|
| train (good) | 440 | 1242 | 341 | 2023 |
| test good | 12 | 39 | 18 | 69 |
| test defective | 19 | 49 | 23 | 91 |
| defective with mask | 19 | 49 | 23 | 91 |
| defective without mask | 0 | 0 | 0 | 0 |
| foreground files (DISthresh) | 440 | 1242 | 95 | 1777 |

## Defect statistics

| | class1 | class2 | class3 | pooled |
|---|---|---|---|---|
| median defect area (% of image) | 0.60 | 0.35 | 0.27 | 0.36 |
| median regions / image | 14.0 | 9.0 | 6.0 | 10.0 |
| median largest region @392 (patches) | 0.44 | 0.42 | 0.58 | 0.44 |
| median largest region @644 (patches) | 1.20 | 1.16 | 1.56 | 1.20 |
| median largest region @1022 (patches) | 3.02 | 2.90 | 3.96 | 3.02 |
| share largest < 1 patch @392 (%) | 89.5 | 77.6 | 91.3 | 83.5 |
| share largest < 1 patch @644 (%) | 5.3 | 28.6 | 13.0 | 19.8 |
| share largest < 1 patch @1022 (%) | 0.0 | 2.0 | 8.7 | 3.3 |
| mean brightness, train | 33.6 | 41.4 | 33.6 | 38.4 |
| mean brightness, test good | 47.1 | 44.4 | 36.1 | 42.7 |

Per-class numbers are descriptive only (few images); pooled numbers are the meaningful ones.

## Comparison with plan 4.3

Plan values come from the v1 script. "Same" means equal after rounding to the plan's own precision. The 1022px plan row is an *estimate* in the plan; here it is measured with the definition above.

| row | column | plan 4.3 | new [M] | difference | same? |
|---|---|---|---|---|---|
| train (good) | class1 | 440 | 440 | +0 | yes |
| train (good) | class2 | 1242 | 1242 | +0 | yes |
| train (good) | class3 | 341 | 341 | +0 | yes |
| train (good) | pooled | 2023 | 2023 | +0 | yes |
| test good | class1 | 12 | 12 | +0 | yes |
| test good | class2 | 39 | 39 | +0 | yes |
| test good | class3 | 18 | 18 | +0 | yes |
| test good | pooled | 69 | 69 | +0 | yes |
| test defective | class1 | 19 | 19 | +0 | yes |
| test defective | class2 | 49 | 49 | +0 | yes |
| test defective | class3 | 23 | 23 | +0 | yes |
| test defective | pooled | 91 | 91 | +0 | yes |
| masks paired | class1 | 19 | 19 | +0 | yes |
| masks paired | class2 | 49 | 49 | +0 | yes |
| masks paired | class3 | 23 | 23 | +0 | yes |
| masks paired | pooled | 91 | 91 | +0 | yes |
| median defect area % / image | class1 | 0.61 | 0.60 | -0.01 | **NO** |
| median defect area % / image | class2 | 0.35 | 0.35 | +0.00 | yes |
| median defect area % / image | class3 | 0.27 | 0.27 | +0.00 | yes |
| median regions / image | class1 | 14 | 14 | +0 | yes |
| median regions / image | class2 | 9 | 9 | +0 | yes |
| median regions / image | class3 | 6 | 6 | +0 | yes |
| median largest region @392 (patches) | class1 | 0.44 | 0.44 | -0.00 | yes |
| median largest region @392 (patches) | class2 | 0.43 | 0.42 | -0.01 | **NO** |
| median largest region @392 (patches) | class3 | 0.58 | 0.58 | +0.00 | yes |
| share largest < 1 patch @392 (%) | class1 | 89 | 89 | +0 | yes |
| share largest < 1 patch @392 (%) | class2 | 78 | 78 | -0 | yes |
| share largest < 1 patch @392 (%) | class3 | 91 | 91 | +0 | yes |
| median largest region @644 (patches) | class1 | 1.20 | 1.20 | +0.00 | yes |
| median largest region @644 (patches) | class2 | 1.15 | 1.16 | +0.01 | **NO** |
| median largest region @644 (patches) | class3 | 1.57 | 1.56 | -0.01 | **NO** |
| est. median largest region @1022 (patches) | class1 | 3.0 | 3.02 | +0.02 | yes |
| est. median largest region @1022 (patches) | class2 | 2.9 | 2.90 | +0.00 | yes |
| est. median largest region @1022 (patches) | class3 | 3.9 | 3.96 | +0.06 | **NO** |
| brightness train | class1 | 33.4 | 33.64 | +0.24 | **NO** |
| brightness train | class2 | 42.6 | 41.36 | -1.24 | **NO** |
| brightness train | class3 | 33.4 | 33.56 | +0.16 | **NO** |
| brightness test good | class1 | 47.1 | 47.10 | +0.00 | yes |
| brightness test good | class2 | 44.4 | 44.40 | +0.00 | yes |
| brightness test good | class3 | 36.1 | 36.08 | -0.02 | yes |
| foreground files | class1/2/3 | [440, 1242, 95] | [440, 1242, 95] | [0, 0, 0] | yes |

**Differ from plan 4.3:** median defect area % / image (class1); median largest region @392 (patches) (class2); median largest region @644 (patches) (class2, class3); est. median largest region @1022 (patches) (class3); brightness train (class1, class2, class3).

**Unchanged:** train (good) (class1, class2, class3, pooled); test good (class1, class2, class3, pooled); test defective (class1, class2, class3, pooled); masks paired (class1, class2, class3, pooled); median defect area % / image (class2, class3); median regions / image (class1, class2, class3); median largest region @392 (patches) (class1, class3); share largest < 1 patch @392 (%) (class1, class2, class3); median largest region @644 (patches) (class1); est. median largest region @1022 (patches) (class1, class2); brightness test good (class1, class2, class3).

The v1 script's exact definitions (resize method, connectivity, brightness) are not recorded in the plan, so the cause of small differences is unknown [H: method differences]. No difference is interpreted here.

## Plan 4.3 claims not checked here

- Visual confirmation that defects are visible and masks outline them (human check; no number is given).
- Duplicate / near-duplicate check between train and test: #6.
- 12,075 real images vs README's 8,580, and class3 foreground 95 vs 341 train images: #7. Foreground file counts above are plain file counts, not an explanation.
- The class mapping to the paper's C1-C3 (owner decision O5, not verified from data).

## Caveats

- class1 has only 12 test-good images, so its train -> test-good brightness difference is not reliable. No conclusion is drawn from it.

## Data issues

None: all images are readable and 1024x1024, and every defective image pairs with a mask and vice versa.
