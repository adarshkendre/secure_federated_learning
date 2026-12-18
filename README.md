# FedEdge-PR

### Privacy-Preserving and Resource-Aware Federated Learning for Heterogeneous Edge Devices

A BE Computer Engineering research project exploring federated learning on heterogeneous edge devices with resource-aware client admission, shared sparse updates, bounded error feedback, client-level differential privacy and secure aggregation.

> **Phases 1–3** support dense and sparse CPU training, heterogeneous devices, dropouts and optional Gaussian noise simulation. The runner sees individual uploads. No privacy or encryption is provided. See [implementation status](docs/implementation_status.md) for verified results.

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

## Proposed stack

Phase 1 uses Python 3.11, PyTorch, NumPy, Pydantic and PyYAML. Development extras include pytest and Ruff. See [pyproject.toml](pyproject.toml) for pins. Benchmark and dashboard dependencies are deferred.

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

## Experiments

The research plan starts with 100 logical clients and 10 invitations per round; the smoke test is smaller. Compare dense FedAvg, dense aggregation/privacy variants and sparse variants with uniform versus resource-aware scheduling. Record accuracy/loss, latency, uplink/downlink/control bytes, round failures, resource consumption, participation coverage and privacy assumptions. Separate simulated and measured hardware costs. Compare at matched conditions and report uncertainty across seeds.

Each output directory contains `manifest.json`, `rounds.jsonl` and `summary.json`. Keep run directories under the ignored `runs/` path. Smoke metrics only check the training pipeline. See the [threat model](docs/threat_model.md) before extending the baseline.

## Roadmap

- [x] Phase 1: CPU-first dense FL simulator and offline smoke test
- [x] Phase 2: Resource-aware scheduling and failure handling
- [x] Phase 3: Compression, residuals, clipping and illustrative noise/accounting
- [ ] Phase 4: Threshold aggregation simulation and vetted secure backend investigation
- [ ] Phase 5: Real benchmark experiments and monitoring dashboard
- [ ] Phase 6: Extended experiments, optional hardware tests and final report

## Privacy and limitations

Research prototype, not a production security product. Secure aggregation and DP address different threats. Continuous Gaussian calculations alone do not certify integer secure aggregation. Privacy amplification is not assumed for resource-ranked client selection. An unvalidated accountant must be labeled illustrative or unavailable; a simulator must never be represented as real encryption. See the project specification for adjacency, hidden-share threshold and recovery constraints.

## Academic team

PDEA's College of Engineering, Manjari, Pune — Department of Computer Engineering.

Adarsh Kendre · Tejasvi Shete · Pratik Panchal · Amruta Lagad  
Project guide: Dr. R. V. Patil.

## License and citation

License not yet selected; do not assume redistribution permission. The academic design is described in the team's manuscript, *Privacy-Preserving and Resource-Aware Federated Learning for Heterogeneous Edge Devices: A System Design Proposal*. Publication status is unverified. Add a confirmed citation and license before public release.
