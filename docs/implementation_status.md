# FedEdge-PR implementation status

## Phase 6 implemented and verified on CPU

The [research report](phase6_report.md) covers 66 real executions across five study configurations. CLI `ablate` supports paired variants, censored targets, CSV and JSON statistics. FEMNIST and CIFAR-10 use verified local Parquet files. The dashboard shows writer and RGB runs and paired charts. No physical-device, cryptographic or certified privacy results are claimed.

- `uv pip install --offline -e ".[dev]" -c constraints-windows-py311.txt` rebuilt the editable installation. `uv pip check` found all 55 packages compatible.
- `python -m pytest -q tests/unit/test_phase6.py tests/integration/test_phase6_runs.py` passed 17 tests. `python -m pytest -q` passed all 131 tests.
- Ruff fixed five lint findings and formatted eleven files. `ruff check .` and `ruff format --check .` passed across 36 files.
- Independent pandas/NumPy checks reconstructed arm configurations and verified 211 populated metric rows from 66 summaries. Round counts, abort counts and accumulated modeled uplink, latency and energy matched the attempt logs. Data and raw studies remain ignored by Git.

## Phase 5 implemented and verified

The CPU CNN, Fashion-MNIST loader, IID and Dirichlet partitioning, paired comparison CLI and read-only dashboard are operational. Streamlit 1.52.2, Plotly 6.5.0 and pandas 2.3.3 were installed into the isolated Python 3.11 environment. All four official gzip files were explicitly downloaded using the dataset preparation function and matched the published checksums.

### Commands and outcomes

- `python -m fededge.cli run --config configs/fashion.yaml --output runs/fashion-example` completed five updates in ten attempts. It reached 46% validation and 47.31% final test accuracy.
- `python -m fededge.cli compare --config configs/benchmark.yaml --output runs/fashion-study` completed 24 runs.
- `python -m fededge.cli compare --config configs/benchmark_full.yaml --output runs/fashion-full` completed 48 runs. All eight overlapping method summaries matched the smaller study. These repetitions are not independent seeds.
- `python -m pytest -q tests/unit/test_fashion.py tests/integration/test_fashion_runs.py` passed 19 cases in 8.62 seconds. The fixtures exercise malformed files, implicit download refusal, partition coverage, CNN schema, final evaluation timing and failure, comparison output, sanitization, empty and aborted runs and interactive controls.
- `python -m pytest -q` passed 114 offline cases in 13.29 seconds. `ruff check .` passed. `ruff format --check .` confirmed 32 formatted files. `uv pip check` confirmed 55 compatible packages.
- `python -m streamlit run src/fededge/dashboard.py --server.headless true --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false` served the local dashboard. The health endpoint returned ok. Browser inspection confirmed the learning and resource views.

### Final test accuracy across the 48-run pilot

Values are percentages, mean ± sample standard deviation over seeds 42, 43 and 44. Each run used 1,200 training images, 400 validation images and the full 10,000-image official test split. Dense and sparse refer to 9,098 and 2,275 selected parameters respectively.

| Partition | Uniform dense | Uniform sparse | Fair dense | Fair sparse |
|---|---:|---:|---:|---:|
| IID | 53.80 ± 8.79 | 35.54 ± 2.18 | 55.07 ± 0.50 | 40.73 ± 6.84 |
| Dirichlet α = 0.1 | 33.46 ± 8.34 | 19.46 ± 1.31 | 35.64 ± 14.26 | 25.62 ± 8.15 |
| Dirichlet α = 0.5 | 45.71 ± 5.01 | 29.88 ± 6.57 | 47.43 ± 3.36 | 38.10 ± 5.61 |
| Dirichlet α = 1.0 | 50.85 ± 9.94 | 38.55 ± 5.07 | 53.16 ± 8.71 | 39.02 ± 8.25 |

Across 480 attempts, 248 updates were applied and 232 attempts aborted. Twelve runs reached 50% validation accuracy. Mean modeled uplink payload per fair-scheduled run fell from 1,977,299 bytes to 494,433 bytes with sparsification. The sparse arm had lower mean test accuracy in every paired condition. These limited training budgets and three seeds do not establish a general method ranking. Costs are modeled, and the study used plain aggregation without privacy protection.

The [evaluation guide](evaluation.md) documents sampling, units and censoring. The generated files remain in ignored run directories. Full-dataset training, secure aggregation and formal DP validation are outside this pilot.

## Phase 4 implemented and verified

The threshold oracle, in-memory release reconciliation and signed fixed-point experiment are operational. The [backend review](secure_backend_review.md) covers Flower SecAgg+, TensorFlow Federated secure sum and the distributed discrete Gaussian research direction. No external backend was installed or certified.

- `python -m pytest -q tests/unit/test_oracle.py tests/integration/test_oracle_runs.py` passed 18 tests in 17.23 seconds. Cases cover distinct gates, stale and duplicate messages, freeze semantics, denominator preservation, interrupted application, lost acknowledgment, modular boundaries, three precision scales, artifact labels and secure-mode refusal.
- `python -m pytest -q` passed 95 tests in 25.77 seconds.
- `ruff check .` passed. `ruff format --check .` confirmed 26 formatted files. `uv pip check` found 23 compatible packages.

```bash
python -m fededge.cli run --config configs/oracle.yaml --output runs/phase4-oracle
python -m fededge.cli run --config configs/fixed_point.yaml --output runs/phase4-fixed
```

| Seed 42 example | Applied / attempted | Final accuracy | Loss | Modeled payload uplink |
|---|---:|---:|---:|---:|
| Float oracle with simulated noise | 5 / 10 | 55% | 0.886208 | 2,508 bytes |
| Noise-free fixed point | 5 / 10 | 59% | 0.883654 | 1,140 bytes |

Each run aborted four times at upload and once at recovery. Round IDs, version preservation, threshold counts, final accuracy and payload totals were checked against saved artifacts. The float path recorded five illustrative charges. The integer path has no epsilon. Noise draws vary across runs. These are synthetic checks with different noise settings.

## Phase 3 implemented and verified

The dense path now has an optional shared projection, bounded client feedback, projected L2 clipping and sparse scatter. The Gaussian simulation adds independent client noise, optional noisy adaptive clipping, a hidden-count feasibility check and an illustrative ideal aggregate ledger. Aggregation remains plain. No new dependencies were required.

- `python -m pytest -q tests/unit/test_compression.py tests/integration/test_sparse_runs.py` passed 26 cases in 2.46 seconds.
- `python -m pytest -q` passed all 77 cases in 3.81 seconds. Tests cover full-support equivalence, bounds, shared coordinates, omitted entries, transaction rollback, variance, release idempotence, adaptive costs, budget stops and failure after release.
- `ruff check .` passed, `ruff format --check .` confirmed 22 formatted files and `uv pip check` found 23 compatible packages.

The final verification commands used seed 42 with the same device settings as Phase 2.

```bash
python -m fededge.cli run --config configs/sparse.yaml --output runs/phase3-sparse
python -m fededge.cli run --config configs/noise_simulation.yaml --output runs/phase3-noise
```

| Run | Applied / attempted | Accuracy | Loss | Modeled upload payload total |
|---|---:|---:|---:|---:|
| Sparse, fixed clipping | 5 / 10 | 59% | 0.883653 | 2,280 bytes |
| Sparse, simulated noise and adaptive clipping | 5 / 10 | 56% | 0.965195 | 2,508 bytes |

Both covered 34 of 39 coordinates across releases. Each aborted four times at upload and once at recovery. Summary metrics, upload totals, unchanged aborted versions and cumulative model and auxiliary charges were checked against the round files. The noisy run used fresh random draws. These individual outputs do not isolate the effect of noise or establish real privacy. Earlier exploratory outputs under `runs/sparse` and `runs/noise-simulation` predate the float32 clipping boundary adjustment.

## Phase 2 implemented and verified

The CPU simulator now supports synthetic device classes, battery depletion, feasibility filtering, uniform, cost and invitation-aware scheduling, phase dropouts and aggregate resource metrics. No new dependencies were needed.

- `python -m pytest -q tests/unit/test_resources.py tests/integration/test_resource_runs.py` passed 18 cases.
- `python -m pytest -q` passed all 51 cases in 3.13 seconds. Tests include deterministic ties, eligibility boundaries, separate recovery and upload gates, missing contributions with fixed B, unchanged weights after abort, battery exhaustion, full abort runs, reproducibility and aggregate totals.
- `ruff check .` passed, `ruff format --check .` confirmed 18 formatted files and `uv pip check` found 23 compatible packages.

The two CLI runs used `python -m fededge.cli run --config configs/resource_aware.yaml --output runs/resource-aware` and `python -m fededge.cli run --config configs/uniform_eligible.yaml --output runs/uniform-eligible`. With seed 42, each applied five of ten attempts, aborted four at upload and one at recovery. Earlier exploratory runs under `phase2-fair` and `phase2-uniform` used minima of four uploads and three responders. The shipped demos use five and four to demonstrate both failure paths.

Additional Python API runs changed only the seed to 43 and 44, using one PyTorch thread. Outputs use the config stem followed by a hyphen and seed under `runs/`. Values below are means ± sample standard deviations across seeds 42, 43 and 44, including aborted costs.

| Metric | Fair | Uniform eligible |
|---|---:|---:|
| Applied out of ten | 5.67 ± 1.15 | 4.67 ± 0.58 |
| Final public accuracy (%) | 88.83 ± 1.26 | 86.50 ± 2.18 |
| Modeled latency (s) | 18.28 ± 1.22 | 19.97 ± 1.13 |
| Modeled energy (J) | 124.53 ± 7.84 | 119.44 ± 3.28 |
| Distinct inclusion coverage (%) | 88.89 ± 12.73 | 97.22 ± 4.81 |

These synthetic scenarios exercise the implementation. They do not establish hardware performance or a general ranking of schedulers. The fair policy prioritizes invitation opportunities. Its lower observed inclusion coverage illustrates why releases must be tracked separately.

## Phase 1 implemented and verified

Windows AMD64, CPython 3.11.16, PyTorch 2.9.1 CPU execution. The local uv environment uses a project-local interpreter and cache. Keep the interpreter directory while using this environment. A separate system Anaconda 3.12 check failed with duplicate OpenMP runtime error 15. No runtime safety checks were disabled. Use the isolated installation.

| Command | Observed result |
|---|---|
| `uv venv --python 3.11 .venv` | Created a clean environment |
| `uv pip install -e ".[dev]"` | Installed 23 packages including the editable project |
| `uv pip check` | All 23 compatible |
| `python -m fededge.cli --help` | Displayed the run command |
| `python -m pytest -q tests/unit` | 28 passed |
| `python -m pytest -q` | 33 passed, including five integration cases |
| `ruff check .` | All checks passed after automatic fixes |
| `ruff format --check .` | 13 files already formatted |

Both README training commands completed with seed 42, three applied attempts and zero aborts. Each wrote a manifest, round log and summary. These are individual synthetic integration runs.

| Output | Weighting | Final accuracy | Final cross-entropy | Elapsed host seconds |
|---|---|---:|---:|---:|
| `runs/smoke` | Uniform, B = 3 | 0.875 | 0.509816 | 1.7485 |
| `runs/fedavg` | Sample-weighted | 0.875 | 0.509899 | 1.8669 |

Tests cover invalid settings and unsupported modes, disjoint IID coverage, seeded selection and metric replay, local SGD direction and isolation, vector validation, both means, duplicate and stale rejection, single application, output protection and aggregate logs. Injected training, application and evaluation failures check the release boundary. The coordinator has no persistent resume support.

## Planned and blocked

1. Increase training horizons and seed counts under a frozen evaluation plan, then calibrate modeled resource profiles on authorized physical edge devices.
2. Real confidentiality and formal DP remain blocked on reviewed backend integration, transcript analysis and validated finite-precision accounting. In-memory recovery does not cover crashes.
