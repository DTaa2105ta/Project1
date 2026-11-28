# K2b phase C spec (binds the phase C /goal as if written in it)

Branch k2b. Post-hoc on dev. No holdout file is opened in this phase.

## Owner conclusions from earlier phases (do not re-decide them)

- Phase A: 1 unexplained difference (image resize, ignore). Dev GT has 625 native regions (623 on the 256 grid), median width 11.3 px, 255 stamped 11x11 discs and 117 scratch-like regions. DISthresh files are saliency masks, train only, class3 has 95 of 341, so no arm uses them (Amendment 1, commit bc770c6). Pre-registration k2b.md: c1ee7e4.
- Phase B: parity max |diff| 0.0 against K1 attempts 1 and 2. Frozen fusion = S1 only, sigma = 0 patch (_docs/kaizen/k2b_frozen.md, commit 9659b07). On K1 dev the winner against the K1 default gives AU-PRO@0.05 0.3422 vs 0.2484 (post-hoc, chosen on the same dev images). FNR@FPR5% stays at 0.98-1.00 in every cell.
- Read _docs/kaizen/k2b.md with Amendment 1 and _docs/kaizen/k2b_frozen.md on branch k2b and use them unchanged. If either is missing, stop with "BLOCKED:".

## Items

(1) Training, one model per Casting class, recipe identical to K1 (10,000 steps, same lr schedule, same bottleneck noise, same seed) except the named change, every adapter change behind a config flag that defaults off:
- A0: per class at 644 full frame.
- A2: native 518 px crops (no resizing, 37x37 tokens), sampled UNIFORMLY for all classes, inference with overlapping tiles at stride 259, S1 maps stitched by the mean over covering tiles as stated in k2b.md.
- A1: full frame 1022 with torch scaled_dot_product_attention in the encoder attention (no new dependency; if memory still fails, lower the batch and use gradient accumulation to keep the effective batch, and record it).
Run in the order A0, A2, A1. Launch independent trainings as parallel Modal containers when modal_jobs/train.py allows it without changing its numerics; otherwise run sequentially and print a short status after each arm. Drop an arm with a printed reason only if it cannot run at all. Print the projected cost and step time before launching each arm, and the actual cost and wall-clock after. After training, re-run the K1 parity check with all flags off to prove the default path is unchanged.

(2) Dev evaluation of every arm and class with the frozen S1 sigma 0 maps (arms with a different token grid use the same up-sampling path as the offline reproduction of phase B), through the existing metric code: one table, pooled first, four co-primary metrics with CIs, P-AP, recall by size, by width bucket and by region type (stamped discs, scratch-like, other). Paired bootstrap of each arm against A0 on pooled dev; the selection rule of k2b.md applied verbatim; every arm reported including the losers; three seeds for the winner only, with the seed spread printed. Add two reference rows that are NOT arms and take no part in selection: K1 multi-class with S1 sigma 0 (phase B attempt 3) and K1 default.

(3) Side-by-side panels (input, GT outline, A0 S1 map, best-arm S1 map, one fixed colour scale per arm) for the six most elongated GT scratches and for three stamped discs, with your visual check of each, plus one false-alarm image per class from the best arm.

(4) MLflow runs tagged with experiment k2b, backbone, class and arm. README and docs/model-card.md updated so every printed metric sits next to its CSV value, with the round labelled post-hoc on dev and the S1-only choice labelled as made on the same dev images. One row appended to plan section 14 in Vietnamese (training and post-processing changed, config hash changes). Commit locally on branch k2b; one full uv run pytest at the end.

## Report

Write reports/k2b/phase_c.md (text and tables; no images, masks, maps or checkpoints committed). End with one line starting "PHASE COMPLETE:" holding: total cost and wall-clock, the pooled AU-PRO@0.05 and recall by size of A0 versus each arm with paired CIs, the keep-or-drop verdict of the selection rule, and the per-class numbers of the best arm. Do not run the holdout; name the configuration you would send to the single holdout run (the best arm if the rule selected one, otherwise K1 with S1 sigma 0) and say why. Then stop.

## Rules

Work yourself, no subagents; ignore _docs/team/run.md. Run only tests for modules you changed plus ruff on changed files while working.

The denominator never shrinks: all 54 defective dev images and 623 GT regions stay in every metric; a region outside a predicted foreground or outside every tile is a MISS, never an excluded sample, and a test asserts it. Train on good images only: no synthetic anomalies, no defective image, no dev or holdout image in any fitting step; assert_dev_only on every id. DISthresh is not used by any arm. No comparison with paper numbers. Never edit configs/round0.yaml, configs/round0.sha256, split.json or an existing plan section 14 row. No new dependency. Commit no image, mask, map or checkpoint; stage files by name. No push, no pull request, no CI. Windows: PYTHONUTF8=1, MSYS_NO_PATHCONV=1 for modal volume get.
