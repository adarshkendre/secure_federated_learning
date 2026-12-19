from collections.abc import Callable
from time import perf_counter

import numpy as np

from .aggregation import GlobalModel, Round, aggregate
from .client import Client
from .compression import model_support, scatter
from .config import ExperimentConfig
from .data import Partition
from .models import evaluate, flatten, initialize, schema
from .privacy import BudgetStop, Ledger, next_radius
from .protocol import GateFailure, ThresholdOracle
from .scheduler import Scheduler


class Coordinator:
    def __init__(
        self,
        cfg: ExperimentConfig,
        run_id: str,
        clients: list[Client],
        public: Partition,
    ):
        self.cfg = ExperimentConfig.model_validate(cfg.model_dump())
        self.oracle = (
            ThresholdOracle(cfg.upload_size, cfg.cohort_size, cfg.fixed_point)
            if cfg.aggregation == "simulated"
            else None
        )
        self.run_id = run_id
        self.clients = clients
        self.public = public
        self.state = GlobalModel(initialize(cfg))
        self.rng = np.random.default_rng([cfg.seed, 2])
        self.attempts = 0
        self.radius = cfg.compression.clip_radius if cfg.compression else None
        self.ledger = Ledger(cfg.noise) if cfg.noise else None
        self.covered: set[int] = set()
        self.scheduler = None
        if cfg.resources:
            vector = flatten(self.state.model)
            self.scheduler = Scheduler(
                cfg.resources,
                cfg.seed,
                cfg.clients,
                cfg.cohort_size,
                vector.numel() * vector.element_size(),
                cfg.local_epochs,
                cfg.upload_bytes,
            )

    def reconcile(self) -> bool:
        """Retry a released model update or acknowledge an already applied one."""
        if not self.oracle or not self.oracle.pending:
            return False
        ctx = self.oracle.pending
        if ctx.round_id not in self.state.applied:
            delta = self.oracle.recover(ctx).mean
            if ctx.support:
                delta = scatter(
                    delta[: len(ctx.support)],
                    ctx.support,
                    flatten(self.state.model).numel(),
                )
            self.state.apply(ctx, delta)
        self.oracle.acknowledge(ctx)
        return True

    def step(self, record: Callable[[dict], None]) -> dict:
        start = perf_counter()
        cfg = self.cfg
        if self.oracle and self.oracle.pending:
            raise RuntimeError("Reconcile pending release before starting a new round")
        if self.ledger and self.radius is not None and cfg.noise:
            if self.ledger.preview(self.radius) > cfg.noise.illustrative_budget:
                raise BudgetStop("Illustrative budget exhausted before admission")
        self.attempts += 1
        model = self.state.model
        lengths = [p.numel() for p in model.parameters()]
        size = sum(lengths)
        support = (
            model_support(
                cfg.seed,
                self.attempts,
                lengths,
                cfg.compression.k,
            )
            if cfg.compression
            else ()
        )
        plan = self.scheduler.simulate(self.attempts) if self.scheduler else None
        members = (
            plan.invited
            if plan
            else tuple(
                self.rng.choice(cfg.clients, cfg.cohort_size, replace=False).tolist()
            )
        )
        ctx = Round(
            f"{self.run_id}/{self.attempts}",
            self.state.version,
            schema(model),
            members,
            cfg.resources.min_uploads if cfg.resources else None,
            cfg.resources.min_recovery if cfg.resources else None,
            support,
            self.radius,
            cfg.noise.min_hidden if cfg.noise else 0,
            cfg.noise.max_colluding if cfg.noise else 0,
        )
        row = dict(
            attempt=self.attempts,
            round_id=ctx.round_id,
            version_before=ctx.version,
            invited=len(members),
            status="aborted",
            aggregation=cfg.aggregation,
            weighting=cfg.weighting,
            privacy="not_provided",
        )
        phase = "training"
        included: set[int] = set()
        if cfg.compression:
            row.update(
                clip_radius=self.radius,
                coordinates=len(support),
                fraction=len(support) / size,
                upload_payload_bytes=cfg.upload_bytes,
                simulation_only=True,
                noise_mode=cfg.privacy,
            )
        if self.oracle:
            row.update(
                simulation_only=True,
                encoding="fixed_point" if cfg.fixed_point else "float32",
                upload_payload_bytes=cfg.upload_bytes,
            )
        try:
            if plan:
                row.update(plan.metrics)
            uploads = []
            for i in members:
                if plan and i not in plan.trained:
                    continue
                msg = self.clients[i].train(ctx, model, cfg)
                if msg.client_id != i or msg.context != ctx:
                    raise ValueError("Unexpected upload sender or round")
                if not plan or i in plan.accepted:
                    uploads.append(msg)
            if (
                plan
                and plan.failure
                and (not self.oracle or plan.failure == "admission")
            ):
                row.update(failure_phase=plan.failure)
                return row
            phase = "aggregation"
            responders = plan.responders if plan else frozenset()
            if self.oracle:
                try:
                    receipt = self.oracle.release(ctx, uploads, responders)
                except GateFailure as exc:
                    row["failure_phase"] = exc.phase
                    return row
                delta = receipt.mean
                included = set(receipt.included)
            else:
                delta = aggregate(
                    ctx, uploads, cfg.upload_size, cfg.weighting, responders=responders
                )
                included = {msg.client_id for msg in uploads}
            row.update(
                status="released", accepted=len(uploads), release_id=ctx.round_id
            )
            if self.ledger and ctx.clip_radius is not None:
                self.ledger.charge(ctx.round_id, ctx.clip_radius)
            if self.scheduler and plan:
                self.scheduler.release(plan)
            if cfg.compression:
                self.covered.update(support)
                if cfg.noise and cfg.noise.adaptive and ctx.clip_radius is not None:
                    self.radius = next_radius(
                        ctx.clip_radius, delta[-1].item(), cfg.noise.adaptive
                    )
                    row["next_clip_radius"] = self.radius
                delta = scatter(delta[: len(support)], support, size)
            phase = "apply"
            self.state.apply(ctx, delta)
            row.update(status="applied")
            if self.oracle:
                phase = "acknowledgement"
                self.oracle.acknowledge(ctx)
            phase = "evaluation"
            row.update(evaluate(model, self.public))
        except (ValueError, RuntimeError, OverflowError):
            row["failure_phase"] = phase
            raise
        finally:
            if cfg.compression:
                for i in members:
                    self.clients[i].finish(ctx, i in included)
                row["coordinate_coverage"] = len(self.covered) / size
            if self.ledger:
                row["accounting"] = self.ledger.report()
            row.update(
                version_after=self.state.version, elapsed_s=perf_counter() - start
            )
            record(row)
        return row
