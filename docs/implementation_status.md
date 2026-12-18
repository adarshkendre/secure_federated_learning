# FedEdge-PR implementation status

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

1. Phase 3 starts with shared projection and a full-support equivalence test against this dense path. Add bounded residual commit, clipping and illustrative noise and accounting.
2. Phase 4 adds a threshold aggregation oracle and investigates reviewed secure backends. Real confidentiality and formal DP remain blocked on protocol, transcript and finite-precision validation.
3. Phases 5 and 6 cover benchmark data, non-IID partitions, multi-seed comparisons, a read-only dashboard, optional hardware trials and reporting.
