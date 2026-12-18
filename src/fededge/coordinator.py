from collections.abc import Callable
from time import perf_counter

import numpy as np

from .aggregation import GlobalModel, Round, aggregate
from .client import Client
from .compression import scatter, shared_support
from .config import ExperimentConfig
from .data import Partition
from .models import evaluate, flatten, initialize, schema
from .privacy import BudgetStop, Ledger, next_radius
from .scheduler import Scheduler


class Coordinator:
    def __init__(
        self,
        cfg: ExperimentConfig,
        run_id: str,
        clients: list[Client],
        public: Partition,
    ):
        self.cfg = cfg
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
                cfg.upload_size * vector.element_size(),
            )

    def step(self, record: Callable[[dict], None]) -> dict:
        start = perf_counter()
        cfg = self.cfg
        if self.ledger and self.radius is not None and cfg.noise:
            if self.ledger.preview(self.radius) > cfg.noise.illustrative_budget:
                raise BudgetStop("Illustrative budget exhausted before admission")
        self.attempts += 1
        model = self.state.model
        size = model.weight.numel() + model.bias.numel()
        support = (
            shared_support(
                cfg.seed,
                self.attempts,
                model.weight.numel(),
                model.bias.numel(),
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
                upload_payload_bytes=4 * cfg.upload_size,
                simulation_only=True,
                noise_mode=cfg.privacy,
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
            if plan and plan.failure:
                row.update(failure_phase=plan.failure)
                return row
            phase = "aggregation"
            delta = aggregate(
                ctx,
                uploads,
                cfg.upload_size,
                cfg.weighting,
                responders=plan.responders if plan else frozenset(),
            )
            row.update(
                status="released", accepted=len(uploads), release_id=ctx.round_id
            )
            included = {msg.client_id for msg in uploads}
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
