# Exposure and trust boundaries

Phase 2 uses synthetic class profiles and a public experiment seed. The simulator keeps individual draws, membership, invitation history and remaining energy in memory. Artifacts expose class counts and scenario parameters. Public seeds can reconstruct synthetic schedules, and small classes or differences between attempts can reveal participation. Never substitute real device traces into these public files. Real telemetry needs restricted storage and a separate leakage analysis.

Upload and recovery checks are plain simulation rules. There is no cryptographic recovery, hidden noise share gate or masking. Resource ranking has no assumed privacy amplification. Aborting cannot undo the local runner's access to individual updates.

Use synthetic data only. Client partitions, local optimizers and the coordinator share one trusted process. Logical separation does not isolate memory. The runner sees individual dense deltas, sample counts and membership. Updates, participation, failures and timings may reveal information. No DP, noise, clipping, masking, encryption, privacy amplification or privacy budget applies. Only plain aggregation is supported. Unsupported modes fail configuration validation.

Runs include public synthetic generation settings and aggregate diagnostics. Never put samples, per-client updates, raw scheduling telemetry, private seeds or credentials in these files. Keep any future restricted telemetry separately access-controlled. Inspect console errors before sharing. No dashboard exists yet.

The proposed adversary is an honest-but-curious coordinator with bounded client collusion. Future analysis must specify replacement adjacency, fixed roster and transcript assumptions, timing and abort leakage, independent hidden shares, distinct upload and recovery gates, and auxiliary releases. Active attackers are outside the proposed model. A reviewed aggregation backend, finite-precision noise analysis, release accounting and durable replay handling remain prerequisites for security claims.
