# Agent instructions — FedEdge-PR

Read `PROJECT_DOCUMENTATION.md`, `README.md` and this file before modifying code. `CODEX_PROMPT.md` defines the initial task; later explicit user tasks may refine the roadmap. The academic protocol in the specification is the source of truth for design. Inspect existing code/config first; preserve user changes. Log any design deviation in `docs/decisions.md` and update docs after implementation.

## Working rules

- Deliver small runnable increments, starting with Phase 1. Avoid unnecessary framework complexity. Use Python 3.11-compatible, typed modular code with meaningful comments for non-obvious algorithms. Use `pathlib`, validated configs, explicit units, and structured errors.
- Use CPU by default, no credentials or paid services, no automatic downloads in offline tests. Pin tested compatible dependencies; do not assume installed APIs. Do not delete unrelated files or alter external systems. Respect sandbox/network permissions and ask before destructive operations.
- Write tests alongside code; run targeted tests and default offline suite. Suggested checks: `python -m pytest -q`, `ruff check .`, `ruff format --check .` once configured. Report commands actually executed and outcomes. Do not claim tests passed if they did not run.
- Maintain `docs/implementation_status.md` with implemented/verified/planned/blocked status, `docs/decisions.md`, `docs/threat_model.md`, and `docs/evaluation.md`. Keep README commands aligned with actual CLI. Use actual run artifacts, not fabricated values.
- Keep data, runs, private checkpoints, secrets and local environment files out of git. Do not publish or commit private training samples, gradients, per-client updates, residuals, noise or masks. Dashboard reads sanitized aggregate artifacts only. Restrict raw scheduling telemetry separately.

## Protocol invariants (non-negotiable)

1. Client training data stays local; baseline plain aggregation is explicitly nonprivate.
2. Stable model schema, delta = local minus global, common public coordinate support, projection before clipping, bounded omitted-coordinate residual. Commit residual only for accepted released contributions; abort leaves model and residual unchanged.
3. Distinguish accepted upload threshold, recovery threshold and hidden noise share threshold. Do not unmask/release below required gates. Unique round IDs, duplicate/stale rejection, fresh randomness, apply and account releases at most once. Release with later apply failure still requires accounting.
4. Fixed public denominator for initial research protocol; classical sample-weighted FedAvg may exist only as a separately labeled baseline. No silent normalization changes.
5. No formal DP claim for continuous illustration or unverified integer noise/accounting; no epsilon value for unaccounted modes. No privacy amplification for deterministic resource selection. Account auxiliary clipping queries and all observable releases when supported. Explicitly label assumptions and unresolved transcript leakage.
6. No ad-hoc production cryptography. Simulated aggregation is not encryption. Use reviewed backend only after validation; unavailable secure mode must fail closed without plain fallback. Keep private randomness separate from public reproducibility seeds.
7. Label modeled latency/energy vs real measured quantities. Do not invent benchmarks, security guarantees, references or hardware availability. Include aborted attempts in experiment metrics.

## Definition of done

An increment is done when implementation, tests, actual command outputs, documented assumptions and limitations, and runnable setup are consistent. If blocked by dependencies, permissions, datasets or unvalidated privacy/security components, implement the safe subset, report the blocker and leave a precise next task. Do not implement later phases merely to make the UI appear complete.
