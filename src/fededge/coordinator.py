from collections.abc import Callable
from time import perf_counter

import numpy as np

from .aggregation import GlobalModel, Round, aggregate
from .client import Client
from .config import ExperimentConfig
from .data import Partition
from .models import evaluate, flatten, initialize, schema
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
            )

    def step(self, record: Callable[[dict], None]) -> dict:
        start = perf_counter()
        self.attempts += 1
        cfg = self.cfg
        model = self.state.model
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
                flatten(model).numel(),
                cfg.weighting,
                responders=plan.responders if plan else frozenset(),
            )
            row.update(
                status="released", accepted=len(uploads), release_id=ctx.round_id
            )
            if self.scheduler and plan:
                self.scheduler.release(plan)
            phase = "apply"
            self.state.apply(ctx, delta)
            row.update(status="applied")
            phase = "evaluation"
            row.update(evaluate(model, self.public))
        except (ValueError, RuntimeError, OverflowError):
            row["failure_phase"] = phase
            raise
        finally:
            row.update(
                version_after=self.state.version, elapsed_s=perf_counter() - start
            )
            record(row)
        return row
