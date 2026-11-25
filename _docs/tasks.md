# Backlog — HSS-IAD × Dinomaly2

General context: see [plan.md](plan.md) (v0.7). Each task below is small enough for a single working session and stands on its own; wherever a task needs input from elsewhere, its description says what that input is. The numbering is only a suggested order, except that task 1 must come first and task 47 (data contracts; task 48 is merged into it, plan section 14, 2026-11-25) must come before task 21 (task 9 is already done). Since backlog grooming, the GitHub issues (numbered 1:1 with these tasks) are the source of truth for acceptance criteria; this file is an index.

---

## 1. Set up an empty project with one passing test
Goal: An empty Python project whose test command passes.

Description: Create a Python 3.12 project managed with `uv` (with a lockfile), a minimal directory layout, and pytest with one simple test (for example, checking that the package imports) that passes. Add a `.gitignore` so the `HSS-IAD/` data directory, checkpoints and temporary files stay out of git, and document how to run the tests in a short README. Create the venv with `uv` and name it `project1`. Do not install PyTorch or any deep-learning library at this step.

## 2. Add quality checks and CPU-only CI
Goal: Every commit and every pull request automatically runs ruff and pytest.

Description: On a Python project that uses `uv` and already has pytest, configure ruff (lint and format), pre-commit, and a GitHub Actions workflow that runs ruff and pytest on a CPU machine. No step may use a GPU or require the HSS-IAD data. The workflow must be green on the main branch.

## 3. Write the config-loading and config-hashing module
Goal: All frozen protocol parameters are read from a type-checked YAML file, and a function returns a stable hash of the configuration.

Description: Use pydantic to define a schema containing: the list of resolutions (392/644/1022), the pixel-score aggregation methods (top 1%, top 0.1%, max), `fpr_targets` (default `[0.05]`), the dev/holdout split ratio (60/40), `split.seed` (used only for the split; training seeds are separate config values), the `selection.*` group (`metrics`, `weights`, `tie_handling`, `close_gap` = 0.5, `cost_tiebreak`, `close_set_rule`, `final_tiebreak`), and `recall_by_size.pixel_fpr_targets` (default `[0.05, 0.01]`). Write a function that computes the sha256 of the normalized configuration (same content gives the same hash, regardless of key order, and line endings are normalized so CRLF and LF give the same hash), with unit tests for loading valid input, rejecting invalid values, and hash stability.

## 4. Freeze the round-0 config file
Goal: A config file is committed together with its hash, recorded as the frozen state before training.

Description: Fill the YAML file with exactly the values plan.md fixed in sections 7.1, 7.2, 7.6, 8 and O7 (including `split.seed: 42`, `selection.close_set_rule`, `selection.final_tiebreak` and `recall_by_size.pixel_fpr_targets: [0.05, 0.01]`), compute its sha256, and store the hash in a separate file next to the config. Add a test that fails when the config content no longer matches the recorded hash, so any later change has to go through the decision log (section 14 of the plan); the test must not depend on Windows/Linux line endings. If the config schema does not exist yet, only create the YAML file and a test that compares a raw sha256 of the content after normalizing CRLF/LF.

## 5. Re-run the Casting data analysis (v2)
Goal: A reproducible statistics report for the Casting 1–3 data, replacing table 4.3 of the plan, which came from the v1 script.

Description: Write a local script (CPU only) that walks `HSS-IAD/Casting_class1..3`, counts train / test-good / test-defective images, pairs masks with defective images, and computes the median defect area, the median number of defect regions, the largest defect region expressed in 14px patches at 392/644/1022px, and the mean brightness of train versus test-good images. Write the results to `summary.json` and `report.md`, stating clearly which numbers differ from table 4.3 in the plan.

## 6. Check for duplicate and near-duplicate images between train and test
Goal: Know exactly which test images are duplicates or near-duplicates of train images or of other test images.

Description: For the three Casting classes, compute the sha256 of every file and compare downscaled images (for example perceptual hashes or thumbnail distance) to find exact and near duplicates, in both train–test and test–test. Before implementing, brainstorm the method clearly or use product-grade standard libraries and frameworks. Export the near-duplicate groups to a file that the dev/holdout split step can reuse, and summarize the degree of leakage in the report.

## 7. Investigate two unexplained count discrepancies
Goal: Explain (or record as unexplained) why the dataset has 12,075 real images while the README says 8,580, and why class3 has only 95 foreground images for 341 train images.

Description: Count images per subdirectory and file type (real image, mask, foreground), compare against the HSS-IAD README, and check whether the class3 images missing a foreground share anything in common (file name, capture date, related mask). Give a short conclusion with evidence; if it cannot be explained, say so and state the impact on training, if any.

## 8. Create and freeze the dev/holdout split file
Goal: A stratified, reproducible `split.json` with its hash. A standard library may be needed.

Description: From the official test images of Casting 1–3, split 60% dev / 40% holdout stratified by class × (good/defective) with the seed `split.seed` read from the config, put near-duplicate groups (if a group-list file is available) on the same side, and write `split.json` together with its sha256. Write tests checking the proportion of each stratum, no overlap, that the union covers the whole test set, and that re-running with the same seed gives the same hash. This task owns the exact image-id string (relative path, forward slashes) and the names `dev`, `holdout`, `Casting_class1..3`, which task 48 records.

## 9. Write the image-level metrics module: I-AUROC and FNR at fixed FPR
Goal: Two image-level metric functions with unit tests, shared by every model. A standard library may be needed.

Description: From an array of image-level anomaly scores and binary labels (1 = defective), compute I-AUROC and the FNR at each FPR value in `fpr_targets`, handling tied scores and the case where the target FPR cannot be hit exactly (state the threshold convention in the docstring). Write tests with known answers: perfect separation, reversed, random guessing, and a few small hand-computed cases. Follows the shared conventions written in task 48 (score direction, labels).

## 10. Write the AU-PRO module at thresholds 0.05 and 0.30
Goal: A verified AU-PRO function (pixel-level FPR-limited) at @0.05 and @0.30. A standard library may be needed.

Description: From anomaly maps and binary masks, compute PRO (fraction of each defect region covered, averaged over connected regions) against pixel FPR and take the area under the curve up to 0.05 and 0.30, normalized to [0,1]. Cross-check once against public reference code (for example the implementation in the MVTec/Dinomaly repos) on small synthetic data and record the difference in the test.

## 11. Write the secondary metrics module: P-AP and recall by defect size
Goal: A P-AP function and a function that computes recall by defect-size group (in patches), both tested. A standard library may be needed.

Description: P-AP is the average precision over all pixels of all images; recall by size assigns each connected defect region to a group by its number of 14px patches (for example <1, 1–2, 2–4, ≥4) and reports the fraction of regions detected at a given threshold. A region counts as detected iff the maximum anomaly score inside the region is >= the pixel threshold. The primary pixel threshold is the one giving 5% pixel-FPR, computed on the dev GOOD images only (stated in the docstring as pixel-level FPR, not the image-level FPR of O7); a stricter variant at 1% pixel-FPR is reported next to it. The levels come from `recall_by_size.pixel_fpr_targets: [0.05, 0.01]` in the config (first = primary), frozen before round-0 scoring. This stays a secondary/diagnostic metric, never used for selection. The function takes the image size and patch size as parameters so it works at every resolution.

## 12. Write the bootstrap and paired-comparison module
Goal: A function that gives the 95% confidence interval of a metric and of the paired difference between two configurations on the same image set. A standard library may be needed.

Description: Take the scores of two configurations on the same list of images and a metric function, resample by image (stratified by good/defective label, fixed seed), and return percentile confidence intervals for each configuration and for their difference. Test with synthetic data with a known difference, checking that the interval contains/excludes 0 as expected and that results still come out when there are very few images.

## 13. Write the mean-rank configuration selection module
Goal: From the metrics table of the 9 combinations, a function returns the selected configuration exactly as the frozen rule in plan 7.6 prescribes.

Description: Rank the combinations on each metric in `selection.metrics`, resolve ties with the average rank, take the weighted mean rank, and form the close set (`selection.close_set_rule: within_gap_of_best`): every combination whose weighted mean rank is within `close_gap` of the BEST combination (anchored to the best, no chaining). Within the close set choose the cheapest by latency, then VRAM. Cost depends only on resolution, so the three aggregations at one resolution cost the same; a final deterministic tiebreak (`selection.final_tiebreak: [mean_rank, aggregation_order]`) applies: (1) lowest raw weighted mean rank, then (2) fixed aggregation order top 1% > top 0.1% > max, taken from the order of the `aggregations` list in the config. Add a mode that bootstraps the ranking over dev samples to report how often each combination is selected; test with a small hand-computed table that includes a tie case, a close-call case, and a case where the cost tiebreak is itself tied.

## 14. Prepare the Modal account and put the data on a Volume
Goal: The Casting 1–3 data sits on a Modal Volume and a small GPU job runs.

Description: Set up Modal (login, workspace), create a Volume, upload `Casting_class1..3` and `split.json` to it (the data does not go into git), then write a "hello GPU" job that prints the GPU name and lists the number of files in the Volume to confirm. Document the steps in a short guide so they can be repeated, and estimate the GPU-hour cost of this job.

## 15. Build the Modal image for Dinomaly2 with a pinned submodule
Goal: Importing Dinomaly2 works inside a Modal container with a GPU, with a verified torch/CUDA version.

Description: Add `guojiajeremy/Dinomaly2` as a git submodule pinned to a specific commit, determine the torch/CUDA versions the repo requires (the plan notes this is still unverified), and build the Modal image from the `uv` lockfile. The check job must import the Dinomaly2 code and download the DINOv2-with-registers weights, and record the places where the repo README warns of mismatches with the paper.

## 16. Write the Casting data-loading class driven by split.json
Goal: A PyTorch dataset that returns image, mask, label and image id for the train, dev and holdout sets at a configurable resolution.

Description: Read Casting images and their masks, resize both image and mask to the requested resolution (392/644/1022), and filter by the split in `split.json` (train is all good images of the train set; dev/holdout are parts of the test set). Test with small synthetic images on CPU: correct count per set, all-zero masks for good images, and masks of defective images still having positive pixels after downscaling. Follows task 48 for image-id and class/subset names; this loader is the only place that opens holdout images (explicit flag, access log), while the task 47 dev-only check covers per-image result files.

## 17. Baseline smoke test at 392px: short training, measure VRAM and speed
Goal: Confirm that Dinomaly2 trains and runs inference at 392px on Modal, and know the VRAM and speed.

Description: On Modal, run one very short training (a few hundred steps) on the Casting data and one inference pass on a few test images, recording peak VRAM, time per step, inference time per image and GPU cost. The result is a short report with a proposed GPU and backbone choice (O4), stating clearly where the run differs from the repo README.

## 18. Feasibility smoke test at 644px and 1022px
Goal: Know whether 644 and 1022 run at all, and if so how much VRAM and time they take.

Description: With the same smoke-test configuration as at 392px, run a few training steps and inference at 644 and 1022, checking that the positional encoding (RoPE or interpolation) works and the output is not NaN. Record a VRAM/speed table per resolution; if 1022 is not feasible, state the reason and write a proposal for a substitute level as a draft entry for section 14 of the plan, without silently changing anything.

## 19. Log experiments with MLflow on a Modal Volume
Goal: Every run logs its parameters, metrics, config/split hashes and cost to MLflow, and syncs back to the local machine.

Description: Write a wrapper that logs MLflow into a directory on the Modal Volume, with each run storing the full config, the sha256 of the config and of `split.json`, the submodule commit, the seed, GPU-hours and estimated cost. Add instructions for using `modal volume get` to pull the data down and open it with a local `mlflow ui`; test the non-Modal parts using a temporary directory.

## 20. Train the 392px baseline and save a checkpoint
Goal: A multi-class Dinomaly2 model fully trained on the Casting 1–3 train images at 392px, with the checkpoint stored on the Volume.

Description: Run the training job on Modal with the frozen config, log the run to MLflow, and save the checkpoint together with its run-id. Record every difference from the paper and the repo README (configurations that are not exactly as published, and so on) in the run report.

## 21. Inference that saves scores and heatmaps for one checkpoint
Goal: From one checkpoint and one resolution, produce the image-score file and heatmaps for every dev image, for all three score-aggregation methods.

Description: Run inference once on dev images only (never touch the holdout), save the raw heatmaps and the image-level scores under top 1%, top 0.1% and max, plus latency and VRAM, all through the file formats and writers of task 47 (no format is chosen here). Because score aggregation is applied after inference, the three methods share one heatmap; write a small test confirming that AU-PRO does not change with the aggregation method, an assumption the plan needs verified.

## 22. Score and report one cell of the 9-combination table
Goal: One command takes the score file of one (resolution, aggregation) pair and produces the metric set with confidence intervals.

Description: Read the score and heatmap files through the task 47 readers, and use the metric and bootstrap modules to compute I-AUROC, AU-PRO@0.05/@0.30, FNR@FPR, plus P-AP and recall by size on dev, pooled over the 3 classes and per class, with 95% confidence intervals. Recall by size uses the task 11 definition and both pixel-FPR thresholds from `recall_by_size.pixel_fpr_targets` (5% primary, 1% stricter). Log the results to MLflow and export a one-row-per-metric table so the aggregation step can stitch them together.

## 23. Train the round-0 models at 644px and 1022px
Goal: Checkpoints and dev score files for the other two round-0 resolutions.

Description: Using the frozen config and the resolutions that passed the smoke test, train two multi-class models on Modal (at 1022 or the substitute level that was recorded), then run inference and save the dev scores for all three aggregation methods. Log GPU-hours and cost per run to MLflow.

## 24. Assemble the 9-combination table and choose the starting configuration
Goal: A round-0 report with all 9 combinations and the configuration chosen by the registered rule.

Description: Combine the metrics of the 9 combinations (3 resolutions × 3 aggregation methods) into one table with confidence intervals, apply the mean-rank selection rule, and state the stability of the choice through bootstrapped ranks. The report must not only name the winning combination; its discussion answers RQ1 and RQ4, even when the result is negative or shows no evidence.

## 25. Draft the kaizen-round registration template and register
Goal: A form and a place to store it so every kaizen round is registered before it runs.

Description: Create a template containing the hypothesis, the success criteria (naming the target metric and how multiple comparisons are handled), the evaluation method, the leakage / selection-bias risks and how to mitigate them; add a register with timestamps and the rule "do not change criteria after seeing results". Fill in one example for a hypothesis in gap A or B to show that the template is usable.

## 26. Carry out one kaizen round from registration to conclusion
Goal: One registered kaizen round has been run and has a keep-or-drop conclusion with reasons.

Description: Take a complete registration (hypothesis, criteria, evaluation method), run the corresponding change on dev, compare paired against the baseline with the bootstrap module, and state the confidence interval on the target metric and whether any other primary metric got worse. This task repeats for at most 4 rounds, each round assigned separately.

## 27. Calibrate the three-state thresholds OK / REVIEW / NG (the calibration function)
Goal: A function that chooses two shared thresholds for the 3 classes from image-level dev scores, plus the data for the miss-rate versus REVIEW-rate curve and a resampling mode that shows the distribution of the thresholds.

Description: Inputs are image-level dev scores, labels and three explicit targets, set by the owner only after the baseline is scored on dev and logged in plan §14 before calibration runs: `ng_miss_rate_target`, `good_ng_rate_cap` and `review_rate_cap`. A **miss** is a defective image decided OK (score < `t_review`); a defective image decided REVIEW is not a miss. `review_rate_cap` is measured on GOOD dev images only (the all-images and defective-only rates are reported as information). Pair construction: `t_review` = the highest threshold with miss rate <= `ng_miss_rate_target`; `t_ng` = the lowest threshold with good-NG rate <= `good_ng_rate_cap`; if the two thresholds cross, the REVIEW band is empty and `t_ng = t_review`; the review cap is checked afterwards and, if it fails, the result is `infeasible` and says which constraint failed. The resampling mode is a stratified bootstrap inside dev with its own seed (never `split.seed`, never a re-split, never the holdout); resampled thresholds are scored on full dev and labelled optimistic. The thresholds file carries the provenance block and the +infinity encoding defined in task 47, and the dev-only check comes from task 47. Running this on real scores is task 45.

## 28. Genba tool: comparison image grid for the wrong cases
Goal: One command generates an image page for each missed and false-alarm case, with a place to attach a cause label.

Description: From the score file (read through the task 47 readers) and the chosen thresholds, list the missed and false-alarm cases on dev, and for each case output the original image, label mask, heatmap and score side by side, plus a label file (CSV or JSON) for filling in a 5-Why cause. Add a command that computes the share of cases that have a cause label and a comparison image (goal O3 of the plan).

## 29. Export MLflow results to JSON/CSV for the public page
Goal: A script turns the runs in MLflow into static JSON/CSV files without running an MLflow server.

Description: Read the MLflow directory synced to the local machine and export the 9-combination table, the kaizen rounds, and the per-run information (config, hashes, cost) into static data files with a clear structure, spelling run-id, resolution, aggregation and the config/split hashes exactly as in the task 47 provenance block. Include a test that reads these files back from a small sample MLflow directory and checks that all fields are present.

## 30. Build the Streamlit app in precomputed-results mode
Goal: An app that runs locally and lets users view real images, heatmaps, scores and decisions.

Description: A page that selects a dev image (or a holdout image once it is permitted) and shows the original image, label mask, heatmap from the precomputed file, the score, and the OK / REVIEW / NG decision from the calibrated thresholds, together with the dataset attribution. The input is the heatmap, score, run-metadata and thresholds files defined by the task 47 contract (the app defines no second format; fake data written with the task 47 writers can be used to build it first); neither Modal nor a GPU is needed.

## 31. Add a threshold slider and a production-line simulation to the app
Goal: Viewers drag the thresholds and see decisions and miss/false-alarm rates recompute instantly; there is a mode that plays images in a seeded order.

Description: On the precomputed-mode Streamlit app, add a slider for the two thresholds that recomputes from the existing scores, and a production-line simulation page that plays test images in a seeded order with running OK / REVIEW / NG counts. Only precomputed data is needed; no real conveyor belt. Reads thresholds and scores through the task 47 readers and defines no second format; also blocked by task 47.

## 32. Build the static results page in the app
Goal: The app has a page showing the 9-combination table, the kaizen rounds and the run information from static JSON/CSV files.

Description: Read the JSON/CSV files exported from MLflow and display the 9-combination table with confidence intervals, each kaizen round (hypothesis, conclusion, before/after on the hard cases), and the GPU cost. Sample data can be used to build it before real results exist.

## 33. Build the live-inference endpoint on Modal
Goal: A Modal endpoint that takes an image and returns the heatmap, score and decision from a checkpoint pinned to a run-id.

Description: Write a Modal service that loads a trained checkpoint (pinned run-id and calibrated resolution), accepts an uploaded image, and returns the heatmap, image-level score and decision; it checks that the thresholds file and run metadata (task 47 provenance block) match the checkpoint; it scales to zero when idle, limits upload size and image dimensions and concurrency, and neither stores images nor writes them to logs. Measure and record cold and warm latency (RQ4).

## 34. Integrate live mode into the app with fallback and warnings
Goal: The app calls the endpoint when it is ready and keeps working normally when the endpoint is down.

Description: Add an upload mode that calls the Modal endpoint, with clear messages and a fall back to precomputed mode when the endpoint is off, out of credit or cold-starting, plus per-user rate limiting. The interface must warn that results on images outside the casting dataset's distribution are meaningless, and show the run-id and resolution in use.

## 35. Deploy the app to Hugging Face Spaces
Goal: The app has a public link that opens immediately.

Description: Package the Streamlit app with the precomputed data, sample images and dataset attribution, push it to an HF Space and check that the pages load. Document how to configure secrets (the Modal endpoint token) and the procedure for hiding the image collection if the dataset authors object.

## 36. Generate GIFs for the README
Goal: A script that generates illustrative GIFs from precomputed results.

Description: Use Pillow/imageio and gifsicle to assemble frames of the original image, heatmap and decision for a few representative cases (and before/after kaizen if available) into lightweight GIFs. The script can be re-run from the precomputed files and places the GIFs in the README.

## 37. Open the holdout once and score the whole test set for comparison with the paper
Goal: The final holdout result, reported with the right statistical caveats, and a reference comparison table against the paper.

Description: With the final frozen configuration, run inference on the holdout exactly once (record and count the number of times it is opened), and report the metrics with wide confidence intervals and the 95% upper bound of the miss rate per 7.3. Then score the entire official test set once to compare with the paper's numbers, stating clearly that these are reference numbers and not used for selection. The thresholds file comes from task 45/46 and is read through the task 47 readers; holdout result files carry the task 47 provenance block and a visible `holdout` flag; also blocked by task 47.

## 38. Write the architecture, methodology and results documentation
Goal: A set of documents sufficient for an outsider to understand and reproduce the results.

Description: Write the architecture document (module structure, the data contracts between training, evaluation and demo, and the production MLflow model, described but not built), the methodology, the trade-offs, the results including negative ones, and the generalization-to-factory section per section 15 of the plan. Update sections 11 and 14 of plan.md to reflect the real architecture decisions.

## 39. Reproduction check by an outsider
Goal: Someone who did not take part in the project can reproduce the main results from the documentation alone.

Description: Give the documentation to a person (or a clean session without context) and have them install, run the tests, and rebuild at least one cell of the round-0 table from the score files or a checkpoint. Record every place they got stuck and fix the documentation until it runs smoothly.

## 40. Train-per-class experiment (gap D, optional)
Goal: An optional, independent experiment (plan gap D) that answers: does training one model per class (3 models) beat the shared multi-class model on the dev set, at the starting configuration chosen in #24?

Description: See issue #40; the groomed GitHub issue is the source of truth for the acceptance criteria.

## 41. Carry out kaizen round 2
Goal: A second pre-registered kaizen round has been run, with a keep-or-drop conclusion backed by a paired CI.

Description: See issue #41; the groomed GitHub issue is the source of truth for the acceptance criteria.

## 42. Carry out kaizen round 3
Goal: A third pre-registered kaizen round has been run, with a keep-or-drop conclusion backed by a paired CI.

Description: See issue #42; the groomed GitHub issue is the source of truth for the acceptance criteria.

## 43. Carry out kaizen round 4 (cut first if late)
Goal: A fourth and last pre-registered kaizen round has been run (only if schedule allows), with a keep-or-drop conclusion backed by a paired CI.

Description: See issue #43; the groomed GitHub issue is the source of truth for the acceptance criteria.

## 44. Label missed and false-alarm cases with 5-Why causes (genba walk)
Goal: Every missed and false-alarm case on dev has been looked at (genba) and carries a 5-Why cause label, so plan goal O3 and Definition of Done item 5 are met.

Description: See issue #44; the groomed GitHub issue is the source of truth for the acceptance criteria.

## 45. Run threshold calibration on the round-0 dev scores
Goal: The calibration of task 27 is run on the dev scores of the configuration chosen in round 0, with the curve, the threshold distribution and a plain statement that the confidence interval is wide because there are only about 41 good dev images.

Description: CPU only (GPU budget 0). Blocked by task 27, by the round-0 selection (task 24) and by the owner logging all three targets (`ng_miss_rate_target`, `good_ng_rate_cap`, `review_rate_cap`) in plan §14; it must stop and comment if any is missing. Reads the dev scores through the task 47 readers. Produces the thresholds file (task 27 schema with the task 47 provenance block) bound to the run-id and resolution, the curve (miss rate versus REVIEW rate on good dev images), and the resampled distribution of both thresholds. The thresholds for the endpoint (task 33) and the holdout run (task 37) come from here.

## 46. Re-run threshold calibration if a kaizen round changes the configuration
Goal: The thresholds belong to the final configuration that the app, the endpoint and the holdout run use.

Description: CPU only. Blocked by task 45 and the last kaizen round run. Same stop condition and procedure as task 45; compares the new thresholds with the round-0 ones and marks the older file superseded. Uses the same file formats as task 45 (scores read through the task 47 readers, thresholds file with the task 47 provenance block); the superseded file keeps its content and is only marked; also blocked by task 47.

## 47. Define data contracts for files shared between tasks
Goal: One document and a small tested module fix the files that cross task boundaries, so the tasks that write and read them agree without guessing.

Description: Create `_docs/data-contracts.md` with the shared conventions (moved from task 48, see below) and with the provenance block (`schema_version`, `run_id`, `resolution`, `aggregation`, `config_hash`, `split_hash`), the anomaly maps, the score file and the run metadata (all written by task 21), the provenance and +infinity encoding of the thresholds file (schema owned by task 27), an index of contracts owned by other tasks, the storage layout on the Modal Volume and the local mirror, and the versioning rule. Add `src/project1/contracts.py` with pydantic models, writers and readers that fail with the file and field named, and a shared `assert_dev_only` check so no task re-implements the holdout refusal. Tests are CPU-only on synthetic data. No longer blocked by task 48 (merged into this task); blocks tasks 21, 22, 27, 28, 30, 33 and 45. Role: engineer. This is the exception to "document contracts as they appear" in `CLAUDE.md`.

## 48. Write the shared conventions section of the data contracts (MERGED INTO TASK 47)
**Merged into task 47 on 2026-11-25 (plan section 14): the document, module and tests ship as one change. The numbering is unchanged; GitHub issue #48 stays open for the owner to close and has no PR of its own. The text below is kept for reference.**

Goal: The conventions every score-handling task must follow are written down once, so metric code and everything after it agree.

Description: Create `_docs/data-contracts.md` with a "Shared conventions" section: score direction (higher = more anomalous), labels (1 = defective), `score >= threshold` decisions, image id (the `split.json` relative path, owned by task 8), exact class, subset and aggregation names, `run_id` meaning, the provenance field names, and the dev-only rule. Document only, no code; list any conflict with tasks 8, 9, 16 and 27 instead of resolving it silently. Blocked task 9 and task 47 (now: task 47 carries this content). Role: engineer.

## Retest of 1022 px (no task number; GitHub issue #77)
Goal: One L40S smoke run at the largest frozen resolution with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, judged by the gate in the plan section 14 row of 2026-11-25. Cap 1.00 USD, one launch; its PASS is a precondition of #20 and #23. Role: ml.
