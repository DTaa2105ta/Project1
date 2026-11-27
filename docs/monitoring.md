# Monitoring (deployment watch list)

Nothing is deployed: this is the watch list a deployment of the chosen configuration would need.
It uses no holdout image and sets no quantitative target for the model (plan section 9.1: targets
come only after calibration). Thresholds below marked [A] are common rules of thumb, not measured.

| signal | how | reference | why |
|---|---|---|---|
| **Image-score drift** | PSI of the deployed image scores of a window (e.g. one shift) against the **dev good** image scores of the deployed run-id and aggregation: `project1.pipeline.monitor.score_drift(ref, new)` (10 bins at the deciles of the reference, ties to the lower bin, proportions clipped at 1e-4) | dev good scores from `scores.json` of the deployed run (41 images) | a shift in lighting, camera, part type or process moves the score distribution before any label is known. [A] PSI < 0.1 stable, 0.1-0.25 watch, > 0.25 investigate. With 41 reference images the deciles are coarse; a larger reference set of good production images should replace it once available. |
| **Review rate** | share of images whose score falls in the REVIEW band `[t_review, t_ng)`, and share in NG, per window | the rates on dev good images at the calibrated thresholds (#45) | the three-state decision only works if REVIEW stays within `review_rate_cap` (plan section 14). **Not computable yet**: no threshold pair has been calibrated (#27, #45). |
| **Latency** | median and p90 per image of the scoring call (same definition as the model card: batch 1, warm, post-processing included, file reading excluded), per window | the L4 dev measurement of the deployed run (model card; `reports/leaderboard.md`) | a slower path (other GPU, CPU fallback, cold start) changes throughput; latency on other hardware is not comparable with the L4 number. |

Also worth logging per window, without a target: number of images, share of images rejected by
input checks (size, channels), endpoint errors and cold starts. Uploaded images are never stored
or logged (plan 11.2); only scores and counts are.

Why PSI and not a mean shift: the image score of this model is a max/top-k statistic with a long
upper tail; PSI compares the whole binned distribution and is symmetric in the two directions of
shift. It does not say whether detection quality changed; only labelled samples can.
