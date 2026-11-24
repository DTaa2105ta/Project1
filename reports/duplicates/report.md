# Duplicate / near-duplicate check, Casting 1-3 (task #6)

All numbers are [M], computed by `project1.duplicates` from the dataset. Aggregates and
relative image ids only.

## How to reproduce

```bash
uv run python -m project1.duplicates --data HSS-IAD --out reports/duplicates
```

Rewrites this report and `near_duplicate_groups.json` (byte-identical across runs) and the
pair montages in `pairs/` (not committed: they contain dataset images).

## Parameters

| parameter | value |
|---|---|
| thumbnail size | 32x32, grayscale, Pillow BOX |
| near threshold (inclusive, gray levels) | 1 |
| calibration sample | every 25th image by sorted id, offset 0, all splits and classes |
| calibration noise seed | 20260101 |
| hash options (imagehash) | phash8x8, phash16x16, dhash8x8, dhash16x16 |
| collision limit (% of images) | 1 |
| minimum copy recall (% of copies) | 90 |
| small Hamming distance | at most 0.05 of the hash bits (floored) |
| nearest-neighbour histogram edges | [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, inf] |
| nearest-neighbour percentiles | [0, 1, 5, 50] |
| montage pairs per side | 3 |
| modification `jpeg75` | JPEG re-encode q=75; counts as a copy |
| modification `jpeg50` | JPEG re-encode q=50; counts as a copy |
| modification `noise3` | additive Gaussian noise sigma=3; counts as a copy |
| modification `shift2` | shift 2 px; counts as a copy |
| modification `shift8` | shift 8 px; not a copy (different capture) |
| modification `bright3` | brightness +3; not a copy (different capture) |

## Method note (options considered)

| option | used? | why |
|---|---|---|
| sha256 of file bytes (`hashlib`) | yes, exact matches | finds byte-identical files only |
| phash 8x8 (`imagehash.phash`) | diagnostic only | not discriminative: 254 of 2183 images (11.6%) share their hash with a different image (limit 1%); 99.7% of simulated copies stay within 3 bits (minimum 90%) |
| phash 16x16 (`imagehash.phash`) | no (usable, but the decision rule is the thumbnail distance) | passes both rules: 2 of 2183 images (0.1%) share their hash with a different image (limit 1%); 100.0% of simulated copies stay within 12 bits (minimum 90%) |
| dhash 8x8 (`imagehash.dhash`) | diagnostic only | not discriminative: 99 of 2183 images (4.5%) share their hash with a different image (limit 1%); 95.7% of simulated copies stay within 3 bits (minimum 90%) |
| dhash 16x16 (`imagehash.dhash`) | diagnostic only | not robust to copies: 0 of 2183 images (0.0%) share their hash with a different image (limit 1%); 89.8% of simulated copies stay within 12 bits (minimum 90%) |
| thumbnail distance (32x32 BOX grayscale, mean abs difference, gray levels) | yes, near matches | decision rule by design; 98.6% of simulated copies are within 1 gray levels (minimum 90%) |

**Near-duplicate rule:** distance <= **1** gray levels (inclusive). Groups are connected
components over all images of all three classes (single linkage). Group type is `exact` if
all members have equal sha256, else `near`.

### Hash options on the real images and on simulated copies

Simulated copies: 352 (modifications marked as copies x 88 sampled
images, pooled). Matched = hash within the small-Hamming budget.

| option | images sharing a hash with a different image | % of images | copies with the same hash | copies within the Hamming budget |
|---|---|---|---|---|
| phash8x8 | 254 | 11.6 | 85.5% | 99.7% (<= 3 bits) |
| phash16x16 | 2 | 0.1 | 55.1% | 100.0% (<= 12 bits) |
| dhash8x8 | 99 | 4.5 | 60.5% | 95.7% (<= 3 bits) |
| dhash16x16 | 0 | 0.0 | 27.3% | 89.8% (<= 12 bits) |

Per modification, % of copies with the same hash / within the Hamming budget, and the
thumbnail match (distance <= 1):

| modification | thumbnail | phash8x8 | phash16x16 | dhash8x8 | dhash16x16 |
|---|---|---|---|---|---|
| JPEG re-encode q=75 | 100% | 100% / 100% | 100% / 100% | 100% / 100% | 98% / 100% |
| JPEG re-encode q=50 | 100% | 81% / 99% | 50% / 100% | 23% / 84% | 0% / 61% |
| additive Gaussian noise sigma=3 | 100% | 92% / 100% | 62% / 100% | 75% / 99% | 10% / 99% |
| shift 2 px | 94% | 69% / 100% | 8% / 100% | 44% / 100% | 1% / 99% |
| shift 8 px | 6% | 27% / 80% | 0% / 24% | 8% / 70% | 0% / 9% |
| brightness +3 | 0% | 99% / 100% | 94% / 100% | 98% / 100% | 92% / 100% |

## Threshold justification

Calibration on 88 sampled images (every 25th by sorted id), distance between the original and a modified copy (median / 95th percentile / max), measured with the same thumbnail function [M]:

| modification | counts as copy | median | p95 | max | copies <= threshold | status |
|---|---|---|---|---|---|---|
| JPEG re-encode q=75 | yes | 0.000 | 0.001 | 0.005 | 88/88 | caught |
| JPEG re-encode q=50 | yes | 0.277 | 0.350 | 0.399 | 88/88 | caught |
| additive Gaussian noise sigma=3 | yes | 0.103 | 0.120 | 0.143 | 88/88 | caught |
| shift 2 px | yes | 0.537 | 1.047 | 1.339 | 83/88 | partly caught |
| shift 8 px | no | 1.972 | 4.167 | 5.337 | 5/88 | partly caught |
| brightness +3 | no | 3.000 | 3.000 | 3.000 | 0/88 | not caught |

At threshold 1: caught: JPEG re-encode q=75, JPEG re-encode q=50, additive Gaussian noise sigma=3; partly caught: shift 2 px, shift 8 px; not caught: brightness +3.
Modifications marked as copies that are not fully caught: shift 2 px. Modifications marked as different captures that are partly or fully caught: shift 8 px.

Nearest-neighbour distance (each image to its closest other image, any split/class):

- percentiles 0 / 1 / 5 / 50: 0.683 / 1.432 / 2.140 / 6.053

| distance bin | all images | test -> nearest train |
|---|---|---|
| [0, 0.5) | 0 | 0 |
| [0.5, 1) | 4 | 0 |
| [1, 1.5) | 26 | 0 |
| [1.5, 2) | 53 | 0 |
| [2, 3) | 219 | 0 |
| [3, 5) | 533 | 0 |
| [5, 10) | 875 | 12 |
| [10, 20) | 425 | 98 |
| >= 20 | 48 | 50 |

The smallest nearest-neighbour distance is 0.683. The threshold 1 is below the 1st percentile of nearest-neighbour distances (1.432).
No histogram bin is empty between the first and last non-empty bin: there is no gap in the distribution, so the threshold is a convention anchored on the calibration above, not a natural cut.

Pairs just below / above the threshold (montages in `pairs/`, left = first id, right = second id):

| file | side of threshold | distance | a | b |
|---|---|---|---|---|
| below_1.png | below | 0.727 | Casting_class2/train/good/2022-02-18_13_15_25_223_1_2.jpg | Casting_class2/train/good/2022-02-18_13_19_23_144_1_2.jpg |
| below_2.png | below | 0.683 | Casting_class2/train/good/2022-02-18_13_15_25_223_1_1.jpg | Casting_class2/train/good/2022-02-18_13_19_23_144_1_1.jpg |
| above_1.png | above | 1.006 | Casting_class2/train/good/2022-02-18_13_15_25_223_2_1.jpg | Casting_class2/train/good/2022-02-18_13_19_23_144_2_1.jpg |
| above_2.png | above | 1.022 | Casting_class2/train/good/2022-02-16_16_13_30_883_1_3.jpg | Casting_class2/train/good/2022-02-16_16_18_43_359_1_3.jpg |
| above_3.png | above | 1.073 | Casting_class2/train/good/2022-02-17_10_59_35_030_1_1.jpg | Casting_class2/train/good/2022-02-17_11_00_34_580_1_1.jpg |

## Files scanned

| class | train | test good | test defective |
|---|---|---|---|
| class1 | 440 | 12 | 19 |
| class2 | 1242 | 39 | 49 |
| class3 | 341 | 18 | 23 |

## Exact duplicates (sha256)

None: all 2183 files have distinct sha256 (within and across splits and classes).

## Near duplicates

Threshold 1. Image pairs with distance <= threshold, counted separately:

| kind | class1 | class2 | class3 | cross-class |
|---|---|---|---|---|
| train-test | 0 | 0 | 0 | 0 |
| test-test | 0 | 0 | 0 | 0 |
| train-train | 0 | 2 | 0 | 0 |

Groups: **2** (0 exact).
- g001 (near): Casting_class2/train/good/2022-02-18_13_15_25_223_1_1.jpg [train], Casting_class2/train/good/2022-02-18_13_19_23_144_1_1.jpg [train]
- g002 (near): Casting_class2/train/good/2022-02-18_13_15_25_223_1_2.jpg [train], Casting_class2/train/good/2022-02-18_13_19_23_144_1_2.jpg [train]

## Leakage summary

| class / test label | test images | with train duplicate | with another test duplicate |
|---|---|---|---|
| class1/test_good | 12 | 0 | 0 |
| class1/test_defective | 19 | 0 | 0 |
| class2/test_good | 39 | 0 | 0 |
| class2/test_defective | 49 | 0 | 0 |
| class3/test_good | 18 | 0 | 0 |
| class3/test_defective | 23 | 0 | 0 |

**0** test images have a train duplicate/near-duplicate; **0** test-test pairs exist.

Closest test -> train distance over all test images: **5.77** gray levels [M].
Closest test -> other test distance over all test images: **5.16** gray levels [M].

What this means for dev/holdout validity: the split (#8) must keep every group on one side
(plan 7.2, O2); groups are exported for that. Any train-test duplicate would make test
scores optimistic; with the numbers above:

- No test image has a train or test duplicate at threshold 1; the closest test-train pair is 5.77 and the closest test-test pair is 5.16 gray levels apart, so this conclusion holds for any threshold below 5.16.
- The 2 group(s) are all train-train, so they cannot leak across dev/holdout; they matter only if #8 splits train data, and are exported anyway.
- Nothing is removed here (out of scope; needs the owner and a plan 14 entry).

## Output file format

`near_duplicate_groups.json` (format_version 1). Only images in a group appear. Example:

```json
{
  "format_version": 1,
  "near_threshold": 1.0,
  "groups": [
    {
      "group_id": "g001",
      "type": "near",
      "members": [
        {
          "id": "Casting_class2/test/good/a.jpg",
          "class": "class2",
          "split": "test_good"
        },
        {
          "id": "Casting_class2/train/good/b.jpg",
          "class": "class2",
          "split": "train"
        }
      ]
    }
  ]
}
```

`split` is one of `train`, `test_good`, `test_defective`. Ids are relative to the dataset root.

## Unreadable images

None: every image decoded.
