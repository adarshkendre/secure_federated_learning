# Exposure and trust boundaries

Phase 2 uses synthetic class profiles and a public experiment seed. The simulator keeps individual draws, membership, invitation history and remaining energy in memory. Artifacts expose class counts and scenario parameters. Public seeds can reconstruct synthetic schedules, and small classes or differences between attempts can reveal participation. Never substitute real device traces into these public files. Real telemetry needs restricted storage and a separate leakage analysis.

Upload and recovery checks are plain simulation rules. In Phase 3 the additional check uses accepted count minus a configured collusion bound as a hypothetical lower bound on hidden shares. The check cannot hide individual shares. There is no cryptographic recovery or masking. Resource ranking has no assumed privacy amplification. Aborting cannot undo the runner's access to individual updates.

Use synthetic data only. Client partitions, local optimizers and the coordinator share one trusted process. The runner can inspect individual dense or sparse uploads, sample counts, membership and local state. Only plain aggregation is supported. Unsupported modes fail configuration validation.

The Phase 3 ledger models a hypothetical observer seeing only ideal continuous noisy aggregates. It assumes replacement of one client's complete dataset, identical other clients, fixed participation and transcript conditional on prior releases, and independent hidden noise conditional on survival. Changing the roster, value-dependent rejection, timing, availability, recovery messages, individual payloads and aborted transcripts fall outside the calculation. Even a run without aggregate releases can expose information.

The adaptive path reports realized conditional costs. The budget preview and order minimization are illustrative diagnostics without a validated adaptive privacy filter. Float32 payloads, numerical sampling and plain aggregation do not implement the ideal channel. No actual epsilon is assigned to the runner. No claim covers real deployments.

Runs include public synthetic generation settings and aggregate diagnostics. Never put samples, per-client updates, raw scheduling telemetry, private seeds or credentials in these files. Keep any future restricted telemetry separately access-controlled. Inspect console errors before sharing. No dashboard exists yet.

The proposed adversary is an honest-but-curious coordinator with bounded client collusion. Future analysis must specify replacement adjacency, fixed roster and transcript assumptions, timing and abort leakage, independent hidden shares, distinct upload and recovery gates, and auxiliary releases. Active attackers are outside the proposed model. A reviewed aggregation backend, finite-precision noise analysis, release accounting and durable replay handling remain prerequisites for security claims.
