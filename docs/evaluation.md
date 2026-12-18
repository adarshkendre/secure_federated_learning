# Interpreting an offline run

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
