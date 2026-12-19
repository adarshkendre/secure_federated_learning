# Phase 4 secure backend review

## Decision

Keep secure mode unavailable. This review compares documented capabilities against FedEdge-PR's requirements. Neither candidate was installed, audited or exercised. The local threshold oracle provides a test reference for permitted releases. Its success cannot establish confidentiality.

## Candidate comparison

| Candidate | Evidence and fit | Required validation |
|---|---|---|
| [Flower SecAgg+ workflow](https://flower.ai/docs/framework/ref-api/flwr.server.workflow.SecAggPlusWorkflow.html) | The documented workflow separates setup, key sharing, masked upload and unmasking. It exposes reconstruction, weighting, clipping, quantization and modulus settings. Investigate this candidate first because its stages allow a direct comparison with the simulator. | Verify that all FedEdge-PR gates can veto unmasking. Demonstrate that weighted averaging can be replaced or configured to recover the exact fixed-denominator sum. Check each participant's reconstruction feasibility and distinguish share counts from responding client counts. Review the exact pinned client and server implementations, keys, authentication, leakage and failure transcripts. |
| [TensorFlow Federated secure sum](https://www.tensorflow.org/federated/api_docs/python/tff/federated_secure_sum) | The interface accepts bounded nonnegative integers. Support and implementation depend on the executor. | Identify an executor with an actual reviewed protocol. Verify signed mapping, aggregate range, dropout handling, release vetoes and PyTorch integration. An API invocation alone is insufficient evidence. |

## Finite-precision privacy

[Kairouz, Liu and Steinke, ICML 2021](https://proceedings.mlr.press/v139/kairouz21a.html) analyze a distributed discrete Gaussian design including discretization and modular summation. Treat this as a candidate mechanism for a separate validation effort. FedEdge-PR currently implements a deterministic rounding experiment without discrete noise.

Before enabling a private integer experiment, specify the actual rounding, transformed sensitivity, discrete noise sampler, independent surviving shares, signed decoding and modular error probability across all coordinates and attempts. Include a separate auxiliary mechanism if adaptive clipping remains enabled. Match the accountant to replacement adjacency, collusion and the observable transcript, including aborts and retries. Do not reuse the float ledger.

## Acceptance plan for a future adapter

1. Pin the backend and document its threat model, license, deployment topology and trust boundaries. Use isolated synthetic fixtures.
2. Compare full and partial cohorts to the oracle with identical fixed B. Instrument whether any pre-release failure reveals a sum. Reject late, duplicate, stale or mismatched messages.
3. Test reconstruction after upload loss and after loss of accepted contributors. Refuse recovery when any protocol-specific condition fails, even if global counts pass.
4. Verify durable release, accounting and residual reconciliation across crashes. Audit aggregate-only public logs separately from restricted internal evidence.
5. Measure actual setup, upload and recovery traffic and time. Keep the current simulator's costs labeled as modeled.
