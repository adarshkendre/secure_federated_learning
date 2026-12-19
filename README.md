# FedEdge-PR

### Privacy-Preserving and Resource-Aware Federated Learning for Heterogeneous Edge Devices

A BE Computer Engineering research project exploring federated learning on heterogeneous edge devices with resource-aware client admission, shared sparse updates, bounded error feedback, client-level differential privacy and secure aggregation.

> **Phases 1–6** support CPU-based federated CNN training on Fashion-MNIST, FEMNIST and CIFAR-10, paired experiments and a read-only dashboard. Network and energy costs are simulated. The local runner can see individual uploads. No privacy or encryption is provided. See the [Phase 6 report](docs/phase6_report.md) for measured outcomes and limitations.

## Problem statement

Federated learning avoids pooling raw client data but does not automatically protect model updates. Limited bandwidth, memory, battery and processing power can also make edge devices slow or unreliable. This project studies how scheduling, compression, privacy noise and aggregation thresholds interact to improve the practicality of FL without overlooking utility or participation fairness.

## Research scope

- Synchronous federated learning and dense FedAvg baseline.
- IID/non-IID data partitions and heterogeneous device simulation.
- Deadline-aware, resource-aware and fairness-aware client admission.
- Shared-coordinate sparsification, bounded error feedback and clipping.
- Distributed noise and privacy accounting under documented assumptions.
- Threshold-aware aggregation, failure injection and explicit round aborts.
- Experiment tracking and dashboard for accuracy, time, bytes, energy and participation.
- Reproducible comparisons and ablation studies.

## Target system architecture

```mermaid
flowchart LR
  A[Global model] --> B[Resource-aware admission]
  B --> C[Local client training]
  C --> D[Shared sparse projection and clipping]
  D --> E[Noise / encoding / masking]
  E --> F{Aggregation gates}
  F -->|Release| A
  F -->|Abort| G[Round status]
  F --> H[Aggregate metrics and dashboard]
```

Raw training data remains in each client partition. The plain baseline and aggregation simulator are not cryptographically secure. A real secure backend and a matching finite-precision DP accountant are separate validation milestones.

## Stack

Python 3.11, PyTorch, NumPy, Pydantic, PyYAML, PyArrow, Pillow, Streamlit, pandas and Plotly. Development extras include pytest and Ruff. See [pyproject.toml](pyproject.toml) for pins.

## Documentation

| File | Contents |
|---|---|
| [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) | Requirements, algorithm, privacy assumptions, architecture, evaluation and roadmap |
| [AGENTS.md](AGENTS.md) | Repository-wide coding instructions and safety/correctness rules |
| [CODEX_PROMPT.md](CODEX_PROMPT.md) | Initial build task for Codex |

## Repository layout

```text
configs/             Experiment YAML configurations
src/fededge/         CLI, configuration, data, model, clients, coordinator, aggregation and artifacts
tests/               Unit and integration tests
docs/                Decisions, threat model and evaluation notes
data/                Local datasets (gitignored)
runs/                Generated experiment artifacts (gitignored)
```

## Getting started

Start in the project root with Python 3.11. Installation needs access to packages or a populated cache. With uv, run `uv venv --python 3.11 .venv` and `uv pip install -e ".[dev]"`. Alternatively, use standard Python and pip.

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell alternative: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

For the tested Windows Python 3.11 dependency set, append `-c constraints-windows-py311.txt` to the editable install command. Activate the installed environment. In PowerShell you can also invoke `.\.venv\Scripts\python.exe` directly in place of `python`. Training and tests run offline on CPU. Choose a fresh output path each time. Existing directories are refused, even when empty.

```bash
python -m fededge.cli --help
python -m fededge.cli run --config configs/smoke.yaml --output runs/smoke
python -m fededge.cli run --config configs/fedavg.yaml --output runs/fedavg
python -m pytest -q
ruff check .
ruff format --check .
```

Each run selects three of six clients per round for three rounds. The smoke run divides the sum of deltas by three. The FedAvg run weights each delta by its client's share of selected training examples. Read [evaluation](docs/evaluation.md) for artifact fields and [decisions](docs/decisions.md) for reproducibility assumptions.

## Phase 2 device simulation

Run the paired configurations from an activated environment. Use new output names for repeated runs.

```bash
python -m fededge.cli run --config configs/resource_aware.yaml --output runs/demo-fair
python -m fededge.cli run --config configs/uniform_eligible.yaml --output runs/demo-uniform
```

Both simulate 12 clients over 10 attempts. They filter by availability, memory, battery and deadline before inviting six clients. The `fair` policy favors fewer previous invitations, then faster devices. The `uniform` policy samples feasible devices uniformly. Set `resources.policy` to `cost` in a copy for fastest-first admission.

An attempt needs six feasible devices, five accepted uploads and four recovery responses. Check `failure_phase` in aborted rows and `by_class` in the summary. Modeled resource totals include aborted work. Host runtime appears separately as `elapsed_s`. See [evaluation](docs/evaluation.md) for formulas and [decisions](docs/decisions.md) for assumptions.

## Phase 3 sparse training and illustrative accounting

Use new output directories for each run.

```bash
python -m fededge.cli run --config configs/sparse.yaml --output runs/demo-sparse
python -m fededge.cli run --config configs/noise_simulation.yaml --output runs/demo-noise
```

Both demos retain Phase 2 device settings. Every client in an attempt uses the same 10 of 39 model coordinates. Clients carry bounded errors on omitted coordinates and clip the projected update. The second demo adds fresh Gaussian draws and adapts the next clipping radius from a noisy aggregate. Its public seed reproduces the schedule and support, while the noise and learning outcomes vary.

Inspect `coordinate_coverage`, `upload_payload_bytes` and `modeled.uplink_bytes` in the summary. The optional `accounting` section describes an ideal aggregate under hypothetical assumptions. **No differential privacy guarantee applies to this plain simulator.** Read the [threat model](docs/threat_model.md) and [accounting formulas](docs/evaluation.md) before interpreting the numbers.

## Phase 4 threshold aggregation simulator

Run the float and fixed-point examples from the activated environment. Choose fresh directories on subsequent runs.

```bash
python -m fededge.cli run --config configs/oracle.yaml --output runs/demo-oracle
python -m fededge.cli run --config configs/fixed_point.yaml --output runs/demo-fixed
python -m pytest -q tests/unit/test_oracle.py tests/integration/test_oracle_runs.py
```

Both demos use `aggregation: simulated` and freeze the accepted uploads before recovery. The float example adds simulated noise and requires enough assumed hidden shares. The fixed-point example uses clipped, noise-free updates and signed modular sums. It has no privacy accountant. Check `aborts_by_phase`, `encoding` and `modeled.uplink_bytes` in each summary. The integer summary also gives the signed headroom and rounding bound.

The runner provides no cryptographic confidentiality. Requests for `secure` fail before training. See the [backend review](docs/secure_backend_review.md) for candidate integrations and unresolved checks.

## Phase 5 Fashion-MNIST and dashboard

Run these commands from the repository root with the environment activated. Reinstall the updated project with `uv pip install -e ".[dev]"` if upgrading from Phase 4.

```bash
python -m fededge.cli run --config configs/fashion.yaml --output runs/demo-fashion --download
python -m fededge.cli compare --config configs/benchmark.yaml --output runs/demo-study
python -m streamlit run src/fededge/dashboard.py
```

The first command permits downloading missing gzip files from [Zalando's Fashion-MNIST repository](https://github.com/zalandoresearch/fashion-mnist). Omit `--download` when the four original files already exist in `data/FashionMNIST/raw/`. Both CLI commands check the published checksums and refuse to replace a mismatched file. Default tests use offline fixtures.

The example trains a 9,098-parameter CNN on 1,200 training images distributed across 12 clients. It validates on 400 held-out images and evaluates the final model once on the official 10,000-image test set. Increase the training and validation sizes in a separate YAML file for a larger experiment. Together they must fit the official training split.

`benchmark.yaml` runs 24 combinations across three seeds, IID and Dirichlet α = 0.5, uniform and fair scheduling, and dense and sparse uploads. To include α = 0.1 and 1.0 as well, use the 48-run matrix below.

```bash
python -m fededge.cli compare --config configs/benchmark_full.yaml --output runs/demo-full
```

Each study writes individual run directories plus `comparison.csv` and `comparison.json`. Open the [local dashboard](http://127.0.0.1:8501) and select a dataset and run in the sidebar. Use **Compare & export** to explore study averages, compare individual runs or download aggregate CSVs. **Refresh artifacts** rescans completed files, including nested benchmark directories. Stop the server with Ctrl+C when running it from your terminal.

## Phase 6 paired studies

Use a fresh output directory per invocation. After installing the project, run any study from the repository root. Only include `--download` to acquire missing datasets. The flag is unnecessary with the verified local cache. Default tests use in-memory fixtures.

```bash
python -m fededge.cli ablate --config configs/ablations.yaml --output runs/demo-extended --download
python -m fededge.cli ablate --config configs/skew_study.yaml --output runs/demo-skew
python -m fededge.cli ablate --config configs/femnist_study.yaml --output runs/demo-writers --download
python -m fededge.cli ablate --config configs/cifar10_study.yaml --output runs/demo-rgb --download
python -m fededge.cli ablate --config configs/noise_ablations.yaml --output runs/demo-noise-study
python -m streamlit run src/fededge/dashboard.py
```

For one training run use `python -m fededge.cli run --config configs/femnist.yaml --output runs/demo-writer-single` or substitute `configs/cifar10.yaml`. Open **Compare & export** on any study run to explore paired differences by metric. Each study saves `ablation.csv` and `ablation.json` alongside the individual runs. See [evaluation](docs/evaluation.md) for cache paths, splits and statistics.

## Experiments

The research plan starts with 100 logical clients and 10 invitations per round; the smoke test is smaller. Compare dense FedAvg, dense aggregation/privacy variants and sparse variants with uniform versus resource-aware scheduling. Record accuracy/loss, latency, uplink/downlink/control bytes, round failures, resource consumption, participation coverage and privacy assumptions. Separate simulated and measured hardware costs. Compare at matched conditions and report uncertainty across seeds.

Each output directory contains `manifest.json`, `rounds.jsonl` and `summary.json`. Keep run directories under the ignored `runs/` path. Smoke metrics only check the training pipeline. See the [threat model](docs/threat_model.md) before extending the baseline.

## Roadmap

- [x] Phase 1: CPU-first dense FL simulator and offline smoke test
- [x] Phase 2: Resource-aware scheduling and failure handling
- [x] Phase 3: Compression, residuals, clipping and illustrative noise/accounting
- [x] Phase 4: Threshold aggregation simulation, fixed-point experiments and backend investigation
- [x] Phase 5: Fashion-MNIST benchmark experiments and monitoring dashboard
- [x] Phase 6: Extended CPU experiments, ablations and research report. Optional physical edge trials remain open.

## Privacy and limitations

Research prototype, not a production security product. Secure aggregation and DP address different threats. Continuous Gaussian calculations alone do not certify integer secure aggregation. Privacy amplification is not assumed for resource-ranked client selection. An unvalidated accountant must be labeled illustrative or unavailable; a simulator must never be represented as real encryption. See the project specification for adjacency, hidden-share threshold and recovery constraints.

## Academic team

PDEA's College of Engineering, Manjari, Pune — Department of Computer Engineering.

Adarsh Kendre · Tejasvi Shete · Pratik Panchal · Amruta Lagad  
Project guide: Dr. R. V. Patil.

## License and citation

License not yet selected; do not assume redistribution permission. The academic design is described in the team's manuscript, *Privacy-Preserving and Resource-Aware Federated Learning for Heterogeneous Edge Devices: A System Design Proposal*. Publication status is unverified. Add a confirmed citation and license before public release.
