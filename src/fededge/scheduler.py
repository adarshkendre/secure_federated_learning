from dataclasses import dataclass

import numpy as np

from .config import Resources
from .resources import CLASSES, estimate, feasible, trace


@dataclass(frozen=True)
class Plan:
    invited: tuple[int, ...]
    trained: frozenset[int]
    accepted: frozenset[int]
    responders: frozenset[int]
    failure: str | None
    metrics: dict


class Scheduler:
    """Simulate a parallel attempt with a shared recovery barrier."""

    def __init__(
        self,
        r: Resources,
        seed: int,
        clients: int,
        cohort: int,
        payload: int,
        epochs: int,
        uplink: int | None = None,
    ):
        self.r = r
        self.seed = seed
        self.cohort = cohort
        self.payload = payload
        self.uplink = payload if uplink is None else uplink
        self.labels = [CLASSES[i % len(CLASSES)] for i in range(clients)]
        self.devices = [getattr(r, label) for label in self.labels]
        self.costs = [
            estimate(d, r, payload, epochs, self.uplink) for d in self.devices
        ]
        self.remaining = [d.energy_j for d in self.devices]
        self.invitations = [0] * clients
        self.included: set[int] = set()

    def select(self, eligible: list[int], attempt: int) -> tuple[int, ...]:
        if len(eligible) < self.cohort:
            return ()
        # A seeded shuffle breaks ties without permanently preferring low IDs.
        order = (
            np.random.default_rng([self.seed, 5, attempt])
            .permutation(eligible)
            .tolist()
        )
        if self.r.policy == "cost":
            order.sort(key=lambda i: self.costs[i].seconds)
        elif self.r.policy == "fair":
            order.sort(key=lambda i: (self.invitations[i], self.costs[i].seconds))
        return tuple(order[: self.cohort])

    def simulate(self, attempt: int) -> Plan:
        r = self.r
        events = [trace(self.seed, attempt, i, d) for i, d in enumerate(self.devices)]
        eligible = [
            i
            for i, d in enumerate(self.devices)
            if feasible(d, r, self.costs[i], self.remaining[i], events[i].available)
        ]
        invited = self.select(eligible, attempt)
        trained = frozenset(i for i in invited if not events[i].early)
        accepted = frozenset(i for i in trained if not events[i].upload)
        recover = len(accepted) >= r.min_uploads
        responders = frozenset(
            i for i in accepted if recover and not events[i].recovery
        )
        failure = None
        if not invited:
            failure = "admission"
        elif not recover:
            failure = "upload"
        elif len(responders) < r.min_recovery:
            failure = "recovery"

        # Early exits consume broadcast only. Lost uploads consume a full transmission.
        energy = critical = down = train = up = 0.0
        for i in invited:
            self.invitations[i] += 1
            cost, d = self.costs[i], self.devices[i]
            t = cost.train_s if i in trained else 0.0
            u = cost.up_s if i in trained else 0.0
            wait = r.recovery_s if recover and i in accepted else 0.0
            spent = (cost.down_s + u + wait) * d.radio_w + t * d.train_w
            self.remaining[i] -= spent
            energy += spent
            critical = max(critical, cost.down_s + t + u)
            down = max(down, cost.down_s)
            train = max(train, t)
            up = max(up, u)
        recovery = r.recovery_s if recover else 0.0
        classes = {}
        for label in CLASSES:
            group = {i for i, name in enumerate(self.labels) if name == label}
            if group:
                classes[label] = dict(
                    population=len(group),
                    eligible=len(group.intersection(eligible)),
                    selected=len(group.intersection(invited)),
                    accepted=len(group & accepted),
                    included=0,
                )
        metrics = dict(
            eligible=len(eligible),
            accepted=len(accepted),
            recovery_responders=len(responders),
            early_dropouts=len(invited) - len(trained),
            upload_dropouts=len(trained) - len(accepted),
            recovery_dropouts=len(accepted) - len(responders) if recover else 0,
            modeled=dict(
                latency_s=critical + recovery,
                energy_j=energy,
                downlink_bytes=len(invited) * self.payload,
                uplink_bytes=len(trained) * self.uplink,
                control_down_bytes=len(invited) * r.control_bytes,
                control_up_bytes=len(responders) * r.control_bytes,
                peak_client_memory_bytes=r.required_memory_bytes if trained else 0,
                phase_s=dict(
                    download=down, training=train, upload=up, recovery=recovery
                ),
            ),
            by_class=classes,
        )
        return Plan(invited, trained, accepted, responders, failure, metrics)

    def release(self, plan: Plan) -> None:
        self.included.update(plan.accepted)
        for counts in plan.metrics["by_class"].values():
            counts["included"] = counts["accepted"]
