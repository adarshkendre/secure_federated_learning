# Interpreting an offline run

## Phase 6 studies and schema v6

See the [study commands](../README.md#phase-6-paired-studies) and [observed results](phase6_report.md). Fashion-MNIST retains schema v5. New image manifests record repository, revision, SHA-256 per split and final test size. The exact source paths and checksums are in [vision.py](../src/fededge/vision.py). Use the pinned files with the cache names below or opt in to retrieval with `--download`. Corrupt files stop preparation.

- [Flower FEMNIST](https://huggingface.co/datasets/flwrlabs/femnist/blob/main/README.md) lists BSD-2-Clause and NIST SD19 provenance. Revision `df739a2b09df2b5cc1ec93107659b9a9a8566487` supplies `data/train-00000-of-00001.parquet`. Cache it as `data/femnist/train.parquet`. We counted 814,277 examples from 3,597 writers. Seed domain 8 permutes writers, reserves the first client-count identities for training and divides the remainder into disjoint validation and test pools. After one random example per training writer, draw remaining training rows without replacement across those writers. Each held-out pool supplies public_size rows without replacement. Insufficient capacity stops the study. This custom split differs from LEAF benchmarks.
- [CIFAR-10 Parquet](https://huggingface.co/datasets/uoft-cs/cifar10) revision `0b2714987fa478483af9968de7c934580d0bb9a2` supplies `plain_text/{train,test}-00000-of-00001.parquet`. Cache as `data/cifar10/train.parquet` and `data/cifar10/test.parquet`. Shuffle the 50,000 training rows, reserve validation and use IID or Dirichlet training shards. Evaluate once on the 10,000 test images after training. See the [original CIFAR description](https://www.cs.toronto.edu/~kriz/cifar.html). The mirror's licensing is unclear. No redistribution rights are assumed for cached files.

### Pairing and interpretation

Study YAML resolves `base` relative to the study file. Supply two or more unique seeds and distinct named arms, including an unchanged `reference: {}`. The engine validates all resulting configurations before training. Each arm has its own directory, manifest, attempt log and summary per seed. The random draws for client availability and each failure stage depend on seed, attempt and client. Changing selection or thresholds can change realized participation. Simulated private randomness stays independent of public seeds.

For each metric, `n` counts available runs. `sd` uses the sample denominator n − 1. `pairs` counts seeds with both scores, and `paired_mean` and `paired_sd` summarize within-seed differences from reference. Missing results and undefined deviations stay blank in CSV and null in JSON. Zero applied attempts contribute to abort and target counts without inventing an accuracy. The mean of target_reached is the fraction attaining validation target. Unreached runs are right-censored. Use individual first_target entries for observed costs. No averaging over successful runs alone estimates unconditional time to target.

Coverage measures distinct clients included in applied rounds divided by population. Uplink bytes exclude separately logged control traffic. Latency and energy sum modeled costs across all attempts. Abort rates, directional control traffic, host timings and class counts remain available in each summary. Seed variation combines data, initialization and device traces. Three seeds support descriptive comparisons only.

## Phase 5 Fashion-MNIST and schema v5

Run the [README commands](../README.md#phase-5-fashion-mnist-and-dashboard) from the project root. Use an unused output path. An interrupted study leaves the individual run artifacts available. The CLI creates study-level CSV and JSON files after all jobs finish.

### Dataset and protocol

The [official Fashion-MNIST repository](https://github.com/zalandoresearch/fashion-mnist#usage) provides the four gzip files and reference checksums. For offline setup, copy the original files into `data/FashionMNIST/raw/` without extracting them. Image and label magic numbers, split lengths, shape and the label range are validated. A checksum failure stops the run without replacing the file.

The shipped CPU pilot shuffles the 60,000 training rows for each seed and selects 1,200 for training plus a disjoint 400 for validation. The remaining training rows are unused. The per-round `accuracy` and `loss` refer to validation. Each final model with an applied update is evaluated once on all 10,000 official test images, in batches of at most 256. Read `summary.test.accuracy` and `summary.test.loss` separately. Runs with no applied update have no test result. A failed final evaluation leaves a failed summary. Do not tune on the reported test scores.

For a larger run, copy `configs/fashion.yaml` and change the train and validation counts, clients, cohort, device profiles and thresholds consistently. For a single non-IID run set `partition: dirichlet` and specify `alpha: 0.5`. Omit alpha for IID. Smaller alpha generally produces stronger label concentration. Per-client counts vary. Partition identifiers remain local. See [decisions](decisions.md) for the empty-shard repair.

### Comparisons

The study YAML resolves its base experiment relative to the YAML file. Every seed runs IID and each requested concentration crossed with the scheduling policies and two coordinate budgets. Other settings come from the same base file. Dense uses all coordinates with the same projection, clipping and uniform fixed denominator as sparse. It is distinct from the sample-weighted baseline. The low, medium and high device classes, attempt budget, optimizer, validation target, partition draws and potential dropout events match within each pair. Changes in eligibility and realized activity can still alter the number of applied rounds.

The configured target is validation accuracy of 0.50. `first_target` records the first qualifying attempt, elapsed host seconds and available cumulative modeled traffic, latency and energy, including prior aborts. A missed target yields `target_reached: false` with no attainment time. Treat this as right-censored at the last attempt.

The study CSV gives observation count, mean and sample standard deviation for each metric by method. Missing scores are excluded from score statistics. Abort counts and the target attainment proportion still include those runs. The study JSON includes per-run aggregate values. Summaries report fractions for accuracy and coverage, seconds for time, joules for energy and bytes for traffic. Resource costs come from the simulator. Host runtime includes final evaluation, and the first run may include data loading and optimizer startup. Avoid inferring device throughput from host timings.

### Dashboard checks

Launch `python -m streamlit run src/fededge/dashboard.py` from the project root. Select the dataset, primary run and optional comparison runs. Learning curves show evaluated attempts along attempt number or cumulative attempt seconds. The resource and round tabs show the primary run only. The comparison tab can display a whole study or export individual sanitized selections. It groups the runs under a study folder by partition, scheduler and coordinate budget. Keep unrelated runs outside that folder.

The viewer reads `manifest.json`, `rounds.jsonl` and `summary.json` under `runs/` on refresh. It skips incomplete or inconsistent sets. Only numeric aggregate fields and recognized categories are passed to the interface. The study view requires a completed comparison CSV as a marker and computes the displayed means from the sanitized summaries. No raw images, per-client deltas, residuals, individual identifiers or seeds are exported.

## Phase 4 threshold oracle and schema v4

Simulated runs label confidentiality false. Upload and recovery counts remain separate. For noisy float runs the assumed hidden count is accepted uploads minus maximum colluding clients. Validation requires the minimum uploads to cover both colluders and required hidden shares. Unit tests also force an insufficient hidden count directly at the oracle boundary. All three gates must pass before returning a noisy mean.

### Fixed-point experiment

Nearest-even rounding maps each clipped coordinate x to round(Sx) modulo q. Each addition is reduced in int64 with q at most 2³². Decode residues above floor(q/2) by subtracting q. Reject the ambiguous midpoint for even q. Divide by S times the public invitation count M and cast to float32. The full-cohort safety check requires M ceil(SC) ≤ floor((q−1)/2). Signed headroom is the difference between the right and left sides. Each release starts from zero, so sums never accumulate across attempts.

The maximum coordinate rounding error before the final float cast is m/(2SM) ≤ 1/(2S) for m accepted clients. The modeled uplink charges the minimum whole bytes per residue and keeps control bytes separate. Encoding happens inside the local simulator. No wire serialization, network traffic or cryptographic overhead is measured.

The reproducible `test_precision_sweep` fixture generates six synthetic 128-coordinate vectors using PyTorch seed 42 and compares their decoded mean to a float64 reference at q = 65,536 and C = 0.25.

| Scale | Signed headroom | Maximum observed absolute coordinate error |
|---:|---:|---:|
| 64 | 32,671 | 0.00501214 |
| 1,000 | 31,267 | 0.00026853 |
| 10,000 | 17,767 | 0.00002680 |

Compare the integer demo with the Phase 3 noise-free sparse path when studying rounding. The float oracle demo also changes the noise and clipping policy, so its accuracy cannot isolate encoding effects.

## Phase 3 sparse experiments and schema v3

Use the Phase 3 commands in the README. The sparse configuration uses fixed clipping. The Gaussian simulation also enables adaptive clipping. To isolate noise, remove the optional adaptive block in a copy of the noisy YAML. For a no-feedback comparison set gamma to zero. For a dense equivalence check choose K equal to dimension, no noise and a nonbinding clipping radius. The automated check compares every global parameter across three rounds.

The modeled download remains 4d bytes. Uplink payload is 4K bytes plus four for the optional noisy indicator. Both directions use separate control counts. Public support is regenerated from configuration and attempt, so no coordinate list is transmitted. Control cost is a fixed proxy. CPU compression overhead, actual serialization and residual memory are outside the resource model. Coordinate coverage counts the union of released supports divided by d. An abort leaves coverage unchanged.

### Ideal aggregate calculation

The simulation uses a replacement sensitivity of 2C for the clipped sum. Given a target sum standard deviation tau and minimum hidden count h, each client draws independent centered Gaussian entries with standard deviation tau/sqrt(h). With H hypothetical hidden contributors and denominator B, the ideal normalized variance is H tau²/(h B²). The upload, recovery and assumed hidden counts are checked separately. No sampling amplification applies.

For each release, add (2C/tau)²/2 to the model coefficient. Adaptive clipping adds 1/(2 indicator_std²) to the indicator coefficient for an independently noised sensitivity-one sum. The recorded RDP per order fields are these cumulative coefficients. Multiply their sum by order alpha for the ideal RDP value. Add log(1/delta)/(alpha−1) and minimize over the fixed orders in `src/fededge/privacy.py`. The resulting `illustrative_epsilon` concerns only the hypothetical channel described in the [threat model](threat_model.md).

The optional adaptive rule multiplies C by exp(rate × (target − fraction)) and clamps to the configured interval. Fraction is the noisy count divided by B and clamped to [0,1]. The ledger uses the radius before adaptation. Charges are keyed by release ID, including a release followed by application failure. Pre-release aborts add no ideal aggregate charge. No numerical epsilon appears without an accounted release.

Budget preview occurs before admission. A refused preview ends the run with `illustrative_budget_stop` without starting an attempt or spending modeled resources. The limit is an experiment parameter. The stored value is a conditional diagnostic, with no transcript-level guarantee. Compare multiple seeds and repeated noise draws before interpreting changes in utility.

Run the two README commands using separate output directories. Compare the same attempted rounds, seed, cohort size, initialization and optimizer settings. The sole configuration difference is weighting. Synthetic linear classification tests integration. It cannot establish utility on edge datasets or a benefit from resource scheduling.

## Phase 2 resource experiments and schema v2

Use the paired resource commands in the README. For additional pairs, change only the top-level seed in copies of both YAML files. Match thresholds, devices, training settings and attempts. The public data, initialization and failure draws match within a pair. Different invitations can lead to different battery depletion and eligibility.

The manifest contains the complete scenario. Profile values are illustrative assumptions without device calibration. Each terminal record adds counts by class, accepted uploads, recovery responders, phase dropouts and a `modeled` object. A skipped recovery has zero responders and zero recovery dropouts. Aborts carry a failure phase without an evaluation. The summary retains the last successful evaluation and its version. An entirely aborted experiment reports `all_aborted` with no accuracy or loss.

### Cost model

- Dense payload P is four bytes per float32 parameter, 156 bytes in the examples. Each invitation receives P plus the configured control size C. Each trained client transmits P even on upload loss. Each responding client sends C control bytes. Count model and control bytes separately by direction. No retransmissions, packet headers, network contention or crypto processing are modeled.
- Download takes 8(P+C) divided by downlink bits/s. Training takes epochs times class seconds per epoch. Upload takes 8P divided by uplink bits/s. Each full path must fit the deadline including a common recovery window, and C must fit in that window at the configured uplink rate.
- Early dropout occurs after download. Upload dropout occurs after transmission. Parallel latency equals the maximum reached download-plus-training-plus-upload path, plus the recovery window if opened. Individual phase maxima can come from different clients. Summary latency sums attempt costs. Host `elapsed_s` is measured separately.
- Energy in joules sums radio watts times active transfer and accepted recovery seconds, plus training watts times training seconds. Nonresponding accepted clients also consume the open recovery window. Idle waiting and server energy are excluded. Peak client memory uses the configured training requirement as a proxy when training occurs.
- Summary counts include every attempt. Selection and inclusion rates use class population times attempts as denominator. Inclusion counts accepted contributions in released rounds. Coverage is the fraction of distinct clients ever included. Upload loss includes early exits and failed uploads per invitation, or null without invitations.

## Phase 1 artifact schema v1

- `manifest.json` records run identity, normalized settings including the public seed, split and schema, selection and denominator, runtime versions, CPU mode and privacy status.
- `rounds.jsonl` contains one terminal record per attempted round. Attempt indices start at one and model versions start at zero. An applied round increments the version once. Accuracy is the fraction of correct public argmax predictions. Loss is mean cross-entropy in natural log units. Failed attempts may omit metrics. An aborted attempt has no release. A released update can fail application. Evaluation failure leaves an applied version in place.
- `summary.json` reports attempted, aborted, released and applied counts. Released includes applied. A completed run reports the final public metrics. A handled round error stops the run with failed status and a nonzero CLI exit. Process interruption or filesystem failure can leave incomplete files.

Elapsed seconds use the monotonic performance counter. Round time covers selection through evaluation before logging. Total time includes data generation, setup, manifest and round writes, excluding interpreter startup and final summary write. The first training call may include optimizer initialization overhead. These are sequential host timings. Network traffic, device latency and energy are unavailable.

Repeatability checks compare metrics within the same software and hardware environment. Ignore UUIDs and timings. Future studies need multiple paired seeds, separate test data, uncertainty estimates, paired failure traces, censored target attainment, participation and explicitly measured or modeled resource costs.
