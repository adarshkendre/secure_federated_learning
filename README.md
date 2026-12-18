# FedEdge-PR

### Privacy-Preserving and Resource-Aware Federated Learning for Heterogeneous Edge Devices

A BE Computer Engineering research project exploring federated learning on heterogeneous edge devices with resource-aware client admission, shared sparse updates, bounded error feedback, client-level differential privacy and secure aggregation.

> **Status:** Development planned. This starter README describes the intended system and command interface. The repository has not yet been built or benchmarked. Privacy, security and performance claims require implementation and validation.

## Problem statement

Federated learning avoids pooling raw client data but does not automatically protect model updates. Limited bandwidth, memory, battery and processing power can also make edge devices slow or unreliable. This project studies how scheduling, compression, privacy noise and aggregation thresholds interact to improve the practicality of FL without overlooking utility or participation fairness.

## Planned features

- Synchronous federated learning and dense FedAvg baseline.
- IID/non-IID data partitions and heterogeneous device simulation.
- Deadline-aware, resource-aware and fairness-aware client admission.
- Shared-coordinate sparsification, bounded error feedback and clipping.
- Distributed noise and privacy accounting under documented assumptions.
- Threshold-aware aggregation, failure injection and explicit round aborts.
- Experiment tracking and dashboard for accuracy, time, bytes, energy and participation.
- Reproducible comparisons and ablation studies.

## System architecture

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

Python 3.11, PyTorch, torchvision, NumPy, scikit-learn, Pydantic, PyYAML, pytest, Ruff, Streamlit and Plotly. CPU-first; optional containers and physical edge devices. Versions will be pinned after compatibility testing.

## Documentation

| File | Contents |
|---|---|
| [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) | Requirements, algorithm, privacy assumptions, architecture, evaluation and roadmap |
| [AGENTS.md](AGENTS.md) | Repository-wide coding instructions and safety/correctness rules |
| [CODEX_PROMPT.md](CODEX_PROMPT.md) | Initial build task for Codex |

## Repository layout (planned)

```text
configs/             Experiment YAML configurations
src/fededge/         FL runtime, scheduler, privacy and aggregation
tests/               Unit and integration tests
docs/                Decisions, threat model and evaluation notes
data/                Local datasets (gitignored)
runs/                Generated experiment artifacts (gitignored)
```

## Getting started

Place the four Markdown files in the repository root and start Codex using `CODEX_PROMPT.md`. The commands below are the intended interface **after Phase 1 has been implemented**; they are not yet verified.

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell alternative: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m fededge.cli run --config configs/smoke.yaml --output runs/smoke
python -m pytest -q
```

Offline smoke mode will use synthetic data and require no dataset download or GPU. Later benchmark configurations will support Fashion-MNIST, FEMNIST and CIFAR-10. Dataset downloads must be explicit and documented. Dashboard launch, after implementation:

```bash
streamlit run src/fededge/dashboard.py
```

## Experiments

The research plan starts with 100 logical clients and 10 invitations per round; the smoke test is smaller. Compare dense FedAvg, dense aggregation/privacy variants and sparse variants with uniform versus resource-aware scheduling. Record accuracy/loss, latency, uplink/downlink/control bytes, round failures, resource consumption, participation coverage and privacy assumptions. Separate simulated and measured hardware costs. Compare at matched conditions and report uncertainty across seeds.

Planned run artifacts: `manifest.json`, `rounds.jsonl`, `summary.json`, optional CSVs/plots/checkpoints. Results will be added only after genuine runs. No baseline scores or claimed improvements are available yet.

## Roadmap

- [ ] Phase 1: CPU-first dense FL simulator and offline smoke test
- [ ] Phase 2: Resource-aware scheduling and failure handling
- [ ] Phase 3: Compression, residuals, clipping and illustrative noise/accounting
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
