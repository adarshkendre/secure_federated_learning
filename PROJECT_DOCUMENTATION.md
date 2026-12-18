# Project documentation — FedEdge-PR

**Academic title:** Privacy-Preserving and Resource-Aware Federated Learning for Heterogeneous Edge Devices  
**Status:** Design specification; implementation and experiments are not yet verified.  
**Source basis:** `BE project ppt .pptx`, `IARJSET_Federated_Learning_Paper.docx`, and `IEEE_Federated_Learning_Review.tex` (existing academic design materials). This document translates the design into a build plan. If a source contradicts a proposed engineering default, the research protocol takes precedence and the discrepancy must be documented.

## 1. Problem and scope

Centralized ML requires collecting training data. FL keeps data on clients, but individual updates can leak information. Edge clients also differ in bandwidth, memory, compute, energy and availability. Dense updates and slow participants raise communication cost and round latency; dropouts may prevent recovery and reduce the number of hidden noise contributions. The project studies these interacting constraints rather than treating them as independent features.

Goals: train a useful shared classifier without centralizing private training samples; select feasible clients without systematically excluding weaker devices; reduce uplink payload; study client-level differential privacy (DP) and secure aggregation (SecAgg); handle failures explicitly; and report reproducible utility, latency, energy, communication and participation comparisons.

Users: research team/experiment operator, reviewer/guide, and simulated edge client runtime. In scope: local CPU simulation, optional container/physical edge trials, experiment dashboard, and research prototype. Out of scope: commercial deployment, Byzantine-resilient protocols, malicious-client defense, real private data, and formal production certification. No claim of privacy, security, or efficiency before evidence supports it.

## 2. Proposed technology stack

These are engineering choices, not confirmed manuscript requirements. Start with Python 3.11, PyTorch/torchvision, NumPy, scikit-learn, Pydantic, PyYAML, pytest, Ruff, and Matplotlib. Use a custom synchronous simulator initially to control round semantics. Consider a Flower adapter later only if it preserves the protocol and is compatible with tested versions. Use Streamlit + Plotly for an offline/read-only dashboard, CSV/JSONL for run artifacts, and optional SQLite if needed. Add FastAPI only if actual multi-process or remote-client integration warrants it. Optional Docker for reproducibility. No cloud account, GPU, paid API, or database server required for MVP. Select mutually compatible package versions by testing and record exact resolved versions. Do not invent a dependency version or API.

## 3. Architecture

```mermaid
flowchart TD
  A[Experiment configuration and public evaluation set] --> B[Coordinator / global model]
  T[Restricted capability telemetry] --> S[Deadline-aware scheduler]
  B --> S
  S --> C[Selected clients: local data and training]
  B --> C
  C --> P[Local shared projection and bounded residual]
  P --> D[Clip and optionally noise / encode]
  D --> M[Mask and submit through aggregation interface]
  M --> R{Upload, hidden-share and recovery gates}
  R -->|Release| U[Aggregate and update once]
  R -->|Abort| F[No model update; record terminal status]
  U --> B
  U --> E[Privacy ledger and public evaluation]
  F --> E
  E --> G[Aggregate run artifacts and dashboard]
```

Coordinator owns global weights, config, scheduler, accountant, round state and public evaluation. Client owns dataset partition, optimizer, model copy, residual and private randomness. Aggregation service receives only the appropriate payload for the selected backend. For plain baseline/simulation, trusted local runner may see updates; this is not SecAgg. A SecAgg implementation must expose only permitted aggregate/transcript. Dashboard consumes aggregate, sanitized artifacts asynchronously or after runs, never raw client data, deltas, residuals, secret masks, seeds or individual private clipping indicators.

### Suggested repository layout

```text
.
├── README.md
├── PROJECT_DOCUMENTATION.md
├── AGENTS.md
├── CODEX_PROMPT.md
├── pyproject.toml
├── configs/
│   ├── smoke.yaml
│   ├── fedavg.yaml
│   └── proposed.yaml
├── src/fededge/
│   ├── __init__.py
│   ├── cli.py
│   ├── config.py
│   ├── data.py
│   ├── models.py
│   ├── client.py
│   ├── coordinator.py
│   ├── scheduler.py
│   ├── resources.py
│   ├── compression.py
│   ├── privacy.py
│   ├── aggregation.py
│   ├── protocol.py
│   ├── metrics.py
│   ├── experiments.py
│   └── dashboard.py
├── tests/
│   ├── unit/
│   └── integration/
├── docs/
│   ├── decisions.md
│   ├── threat_model.md
│   ├── implementation_status.md
│   └── evaluation.md
├── data/                 # ignored downloads
└── runs/                 # ignored generated artifacts
```

## 4. Workloads and data contract

- Offline smoke: generated labeled synthetic vectors, small linear model, 6 logical clients, 3 attempted rounds; no external downloads. It tests integration, not scientific utility.
- Main study: Fashion-MNIST and FEMNIST with compact CNN; CIFAR-10 with larger model (e.g. ResNet-18 with group normalization) after MVP. Confirm licenses and download sources. Retain FEMNIST native writer partitions for one experiment; simulate Dirichlet label partitioning for suitable benchmarks at alpha 0.1, 0.5, 1.0 and IID controls.
- Fit only on train partitions; hold out public validation and untouched test sets. Partition manifests track seed, sample IDs and source split without exposing private data in dashboard. Partition coverage/disjointness must be tested. Use public test data for server evaluation; do not centralize client training data.
- Paper's initial scale: 100 logical clients, 10 invitations/round. Distinguish logical clients from physical devices. Physical trials optional; list actual inventory and measurement method.
- Common model and stable parameter schema across clients. Flatten trainable parameters in documented name/order/dtype; restore shapes with checked lengths. Do not silently mix buffers or heterogeneous parameter layouts. Train from the broadcast state using a fresh local optimizer in MVP. Define update as local weights minus broadcast weights. Server adds average delta, not subtracts it.

## 5. Resource-aware selection

Simulated profiles: low, medium, high compute; configurable down/up bandwidth (bits/s), memory (bytes), available energy (joules or explicitly labeled proxy), train time and phase-dependent dropout probabilities. Keep capability observations separate from private loss/sample counts. Estimate per-client cost from downlink + training + crypto preparation + upload + recovery overhead (critical path when concurrent). Use consistent units. Filter by availability, memory/energy floors and estimated deadline. Rank feasible clients by cost or configurable fairness-aware score; reserve opportunities or rotate within classes. Tie-break reproducibly. Never silently admit infeasible clients to reach cohort size; abort if policy requirements cannot be met. Uniform random eligible selection is baseline. Log cohort counts and class-level selection/inclusion rates; avoid public unique-device traces. Do not claim random-sampling privacy amplification for deterministic resource ranking.

For simulation, sample failure traces independently of private data and reuse paired traces across comparable methods. Model early, upload, and recovery failures separately. Distinguish simulated latency from actual runtime and modeled energy from measured joules. Example energy model: sum of phase duration times configured phase power, with clear provenance; no hardware measurement claim.

## 6. Core round protocol

Definitions: model dimension d; public support I_t of size K; target invitations M; minimum accepted uploads m_min; separate recovery threshold r_min; maximum colluding accepted clients c; minimum hidden shares h_min; clip radius C; residual bound E; decay gamma in [0,1]; fixed public denominator B (default M); actual accepted contributions m. Validate 1 <= K <= d, positive B/C, 0 <= c < m_min <= M, 1 <= h_min <= m_min-c, and protocol-specific recovery feasibility. A positive count is only a candidate bound; no security guarantee without protocol assumptions.

1. Allocate unique run/round ID, attempt number and model/schema version. Freeze configuration, support seed, clip radius, denominator, encoding and release thresholds before training. Check available privacy budget for any planned private releases; if account not validated, label the mode as simulation only.
2. Admit feasible clients. Broadcast common model and round configuration. Select shared public layer-stratified random coordinates, deterministic from public seed; K=d is dense identity. Later support may use previous privatized aggregates plus exploration. Never publish client-specific top-k indices.
3. Client trains locally: `delta = w_local - w_global`. Form `u = delta + gamma * residual`. Compute `p = project(u, I_t)`. Candidate next residual is `clip_L2(u - scatter(p, I_t), E)`, so omitted coordinates only; do not retain clipping/noise error or add it back. Optional residual TTL and clear schema mismatch policy. No commit yet.
4. Clip projected vector: `a = p * min(1, C / ||p||_2)` with zero-vector handling. Optional private bit `b = 1[||p||_2 <= C]` for clipping adaptation; never expose raw bit. Reject nonfinite or incompatible payloads locally without value-dependent public details.
5. For private modes, add independent client noise through selected mechanism, then encode and mask according to its reviewed protocol; continuous model uses ideal shares as below. Actual integer noise/encoding order must match the chosen finite-precision mechanism, not an improvised rounding scheme. Keep payload size fixed for a given config. Separate model and auxiliary scaling/noise if applicable.
6. Accept unique, valid, on-time masked uploads matching round/schema/support. Freeze accepted set before recovery; refuse replays, stale IDs, duplicates and unauthorized membership changes. Check m >= m_min and conservative hidden-share lower bound m-c >= h_min before any unmasking/release. Recovery responders and accepted contributors are different sets; apply r_min and backend-specific recovery rules separately. If a gate fails, abort and do not release even if arithmetic is possible.
7. On successful aggregate release, journal the release and account it even if a later model update fails. Decode sum, divide by fixed public B, scatter into d dimensions, update global weights once, evaluate on public data. Nonselected coordinates unchanged. If adaptive clipping enabled, update C from only the released noisy indicator statistic, using documented denominator/target (adjust for dropout or use an explicitly defined fixed-slot target), clamp C to public bounds. Avoid unaccounted private diagnostics.
8. Commit candidate residual only for clients whose updates are confirmed included; others retain old residual. Reconcile uncertain acknowledgments using durable release records; retries use new round IDs and fresh randomness. On abort, no model or residual update; determine privacy cost based on actual transcript, not on success flag alone. Server applies each released round at most once. Report both released and aborted attempts.

State machine: CREATED -> ADMITTED -> TRAINING -> UPLOADING -> RECOVERY -> RELEASED -> APPLIED; any pre-release state can transition to ABORTED. RELEASED but not APPLIED is recoverable, not an abort. Persist model version/release ID/accounting event and commits atomically or use idempotent recovery. MVP in-memory behavior must be explicit; persistence added before remote use.

## 7. Privacy, noise and secure aggregation

Threat model: protocol-compliant honest-but-curious coordinator and bounded colluding clients; adversary sees declared transcript and released outputs. Assumptions include fixed public roster/adjacency, unchanged other clients and public transcript conditional on adjacency, independent hidden noise conditional on survival, non-sensitive scheduler telemetry (not a guarantee for real telemetry), and no extra disclosure through recovery. Active adversaries and leakage through behavior/timing outside analyzed assumptions are not covered.

Use replacement adjacency (one client's entire dataset changes) as conservative starting point: sensitivity of clipped projected sum <= 2C conditional on same contributing clients. Fixed-slot add/remove with a zero contribution may give C under its own assumptions. Never interchange them. For ideal Gaussian target sum variance tau^2, each client adds N(0, tau^2 / h_min) per coordinate. If h hidden shares contribute, conditional aggregate variance is `(h/h_min)*tau^2`; normalized variance divides by B^2. Example (M=B=10, c=0): h_min=8 vs 2 yields full-cohort sum variance 1.25 tau^2 vs 5 tau^2. This is analytical, not an experiment.

For ideal continuous model noise, at RDP order alpha>1, `rdp_model = alpha*(2*C)^2/(2*tau_m^2)`. If noisy indicator is also released, `rdp_bit = alpha/(2*tau_b^2)` (replacement sensitivity 1, independent noise). Add only valid conditional costs across releases and convert via `epsilon = min_alpha(total_rdp(alpha) + log(1/delta)/(alpha-1))`. No amplification by default. Select delta and budget explicitly; use public C initialization or account for private calibration. Handle attempted releases, metadata, adaptive thresholds, retries and abort transcripts in threat model. Label continuous accountant illustrative/conditional until actual implementation is validated. No epsilon value for unaccounted or nonprivate modes.

**Critical boundary:** rounding each noisy float and modularly aggregating does not establish the continuous Gaussian DP guarantee. Real SecAgg uses finite-precision messages. Select and review an established distributed discrete Gaussian or equivalent compatible mechanism, analyze quantized sensitivity, modular overflow/tails across coordinates and rounds, and verify an accountant for the exact release/transcript. Track scale, modulus, signed decoding, bounds and errors. Do not claim a formal DP guarantee for a toy simulator.

Aggregation interface modes:
- `plain`: trusted baseline, no confidentiality or DP.
- `simulated`: functional aggregate oracle with threshold/failure injection; may simulate noise and integer payloads for tests. No cryptographic confidentiality. Mark UI and manifests `simulation_only`.
- `secure`: optional later integration of reviewed SecAgg implementation, with documented threat assumptions, key/mask lifecycle, dropout recovery and no individual update disclosure. Fail closed if unavailable; do not silently fall back. Never build ad-hoc production cryptography. Real random secrets/noise must use appropriate vetted randomness, never fixed public experiment seeds. If vetted integration or finite-precision accounting is unavailable, report as blocked rather than misrepresenting functionality.

Reference research to verify before integration: McMahan et al. (FedAvg), Bonawitz et al. (Practical Secure Aggregation), Kairouz et al. (Distributed Discrete Gaussian Mechanism), Mironov (RDP), Andrew et al. (Adaptive Clipping), Nishio & Yonetani (FedCS). Use the existing manuscript bibliography; do not fabricate citations.

## 8. Data structures and interfaces

Use typed immutable configs where practical and explicit units. Suggested contracts (names can evolve with documented decisions):

- `ExperimentConfig`: run seed, dataset/model, partition, number of clients/rounds, cohort size, local steps/lr, scheduler, resource profile/failure config, compression, privacy, aggregation, output path.
- `RoundConfig`: round ID, model version/schema hash, support seed/indices, C/E/gamma, B, m_min/r_min/c/h_min, deadline, encoding/noise settings.
- `ClientProfile`: internal client ID, device class, compute rate, bandwidth up/down, memory and energy, availability.
- `ClientRuntime.train(round_config, model)`: produces pending contribution and residual locally; public interface for private modes returns only masked payload, not raw delta.
- `Aggregator.begin/accept/finalize/abort`: validates messages, returns aggregate release receipt or typed failure, not individual data. Backend reports capability/security status.
- `RoundResult`: attempted round ID, status, failure phase/reason, accepted/recovery counts, model version, cohort-level timings/bytes/energy, release ID, privacy status. Public sanitized subset only.
- `PrivacyLedger`: append unique release events (or transcript events requiring accounting), preview budget, prevent duplicate charge, serialize assumptions. Missing/unvalidated accountant yields unavailable, never zero epsilon.
- `RunManifest`: config snapshot, seed, software versions, dataset ID/split provenance, simulator/real hardware flag, backend, privacy status, code revision if available.

Suggested CLI contract: `python -m fededge.cli run --config configs/smoke.yaml --output runs/smoke`; `python -m fededge.cli compare --config configs/benchmark.yaml --output runs/benchmark` (later); `streamlit run src/fededge/dashboard.py` (later). Implement help, meaningful exit codes, explicit download flag, config validation, no network use for smoke. Each run writes `manifest.json`, `rounds.jsonl` and `summary.json`; optional `metrics.csv`, checkpoints and plots. Never overwrite runs implicitly. Define stable schema and tests. Use a public aggregate evaluation metric such as accuracy and loss, along with configured target attainment.

## 9. Dashboard requirements

Read existing sanitized runs; no fabricated demo metrics. Empty state tells operator to run CLI. Overview: run/backend status, released/aborted rounds, accuracy/loss, total elapsed time, communication and energy source. Charts: learning curves vs attempts and elapsed time; uplink/downlink/control bytes; phase latency and dropout distribution; class-level admission/inclusion; compression fraction and coordinate coverage; clipping threshold/noisy statistic and privacy ledger only if appropriate, prominently mark conditional/unavailable. Compare methods/seeds using real artifact files, with config and assumptions visible. Export aggregate CSV and run summary. No sensitive per-client traces or private artifacts.

## 10. Evaluation design

Use same data split, initialization, optimizer/local steps, target, seed set and paired failure traces for comparisons. Report weighting/denominator differences explicitly: classical sample-weighted FedAvg baseline vs uniform-client update variants are distinct; match uniform weighting and fixed B for component-isolation comparisons, especially under dropout. Baselines: dense FedAvg (uniform/noise-free and standard sample-weighted separately if desired); dense SecAgg (or clearly named simulation oracle if no real backend); dense private SecAgg; shared sparse private SecAgg with/without residual; uniform vs resource-aware admission at identical thresholds. Do not present a simulated secure backend as measured cryptographic overhead.

Ablations: K/d in {1,0.5,0.1,0.01} where feasible; residual on/off; fixed vs private adaptive clipping at matched valid budgets; h_min/m_min/recovery threshold and dropout timing; fairness-aware vs cost-only scheduler; public support vs previously protected aggregate-guided support later. Run at least 3 seeds where resources permit, paired traces and mean/std or intervals. Record failures and configurations that never reach target. Avoid selecting configurations using test results.

Metrics: public held-out accuracy/loss vs rounds/time; time/bytes/energy to target and censoring; total model and control bytes separated by direction, retransmits and aborted attempts included; per-phase latency and end-to-end critical path; success/abort/dropout rate; peak memory and energy per attempt/release/target; class-level participation, parameter coverage/coordinate age; privacy epsilon/delta only under validated conditions plus threat/adjacency/accountant; simulated versus measured costs clearly distinguished. No improvement percentages until measured against explicit baseline. Save raw aggregate artifacts and plotting scripts for reproducibility.

## 11. Implementation phases and acceptance gates

| Phase | Work | Completion gate |
|---|---|---|
| 1 | Repository, configs, offline synthetic data, model, client, dense plain FedAvg, CLI, artifacts, tests | clean install, offline smoke completes, disjoint data, correct weighted/uniform aggregation, model update once, genuine metrics saved |
| 2 | Resource profiles, scheduling, phase failures, round state, resource metrics | deterministic feasibility checks, independent upload/recovery counts, abort preserves model, all attempts logged |
| 3 | Shared supports, residual, clipping, simulation noise/ledger | full-support matches dense path, residual bound/commit tested, clipping invariants, no misleading privacy claim |
| 4 | Aggregation oracle, finite-precision experiments, vetted secure-backend investigation | threshold gates and replay/recovery tests; actual crypto and DP claims remain blocked until validated |
| 5 | Fashion-MNIST experiments, comparisons, read-only dashboard | reproducible artifact-driven plots, visible mode/units, no dummy results, failure scenarios included |
| 6 | FEMNIST/CIFAR-10, optional real edge trials, research report | documented hardware, actual results with limitations and provenance |

Start with Phase 1 only. Extend in small tested changes. If time is constrained, deliver an honest simulation and document unresolved security research rather than sacrificing correctness for breadth.

## 12. Test matrix and definition of done

- Unit: configuration cross-field validation; split determinism/disjointness; flatten/scatter roundtrip; known numeric mean, weighting and fixed denominator; scheduler infeasible/ties/coverage; clipping zero/large/nonfinite cases; support shared and unique; residual transaction; noise variance statistical sanity; RDP monotonicity/auxiliary composition (illustrative only); modular encode/decode and headroom tests if implemented.
- Protocol: duplicate/stale payload rejection, mismatched schema, insufficient accepted uploads vs insufficient recovery, pre/post-upload dropouts, h_min check, abort no update/no residual commit, recovery from lost ack, release and ledger idempotence, budget stop, no silent backend fallback, sanitized logging. Test that a release followed by apply failure is still accounted for.
- Integration: CPU offline CLI completes; public metrics and files parse; fixed seed reruns equivalent results except timings/IDs; at least one successful and one deliberately aborted case; dashboard empty and real-data states. CI lint and pytest. No slow/download tests required for default offline suite.
- Done per phase means implemented, tested with commands and results recorded, docs updated, known limitations explicit. No placeholder result masquerading as implementation; no raw training data, secrets, private updates or checkpoints committed. For research results, retain config, dataset provenance, commit and machine details.

## 13. Open decisions and limitations

Working repository name `fededge-pr`, stack, CLI, MVP scale, config defaults, dashboard library, and fairness policy are proposed engineering defaults. Confirm deployment hardware, dataset priority beyond Fashion-MNIST, final protocol/backend and privacy budget with team/guide. The manuscript is design-stage and does not supply measured results. Exact finite-precision mechanism, accounting assumptions, public transcript policy and actual SecAgg integration remain research decisions. Update `docs/decisions.md` when chosen. Preserve academic project title even if repository name changes.
