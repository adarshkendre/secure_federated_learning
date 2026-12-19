"""Single-process threshold oracle. No keys, masks or confidentiality."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .aggregation import Round, Upload
from .config import FixedPoint
from .encoding import decode_mean, encode
from .models import check_vector


class GateFailure(ValueError):
    def __init__(self, phase: str):
        self.phase = phase
        super().__init__(f"Threshold failed during {phase}")


@dataclass(frozen=True)
class Receipt:
    context: Round
    included: frozenset[int]
    responders: int
    mean: Tensor


class ThresholdOracle:
    """One active round. Retain the released aggregate only until application."""

    def __init__(self, size: int, cohort: int, encoding: FixedPoint | None = None):
        self.size = size
        self.cohort = cohort
        self.encoding = encoding
        self.version = 0
        self._seen: set[str] = set()
        self._active: Round | None = None
        self._pending: Receipt | None = None
        self._total: Tensor | None = None
        self._accepted: set[int] = set()
        self._responders: set[int] = set()
        self._frozen = False

    def begin(self, ctx: Round) -> None:
        if (
            self._active
            or self._pending
            or ctx.round_id in self._seen
            or ctx.version != self.version
        ):
            raise ValueError("Busy oracle, stale version or replayed round")
        if (
            not ctx.round_id
            or len(set(ctx.members)) != self.cohort
            or len(ctx.members) != self.cohort
            or not 1 <= (ctx.min_uploads or 0) <= self.cohort
            or not 1 <= (ctx.min_recovery or 0) <= self.cohort
            or ctx.min_hidden < 0
            or ctx.max_colluding < 0
        ):
            raise ValueError("Invalid public round parameters")
        if self.encoding and (
            ctx.clip_radius is None
            or ctx.clip_radius <= 0
            or self.encoding.headroom(self.cohort, ctx.clip_radius) < 0
        ):
            raise ValueError("Unsafe modular parameters")
        self._seen.add(ctx.round_id)
        self._active = ctx
        self._total = torch.zeros(
            self.size, dtype=torch.int64 if self.encoding else torch.float64
        )

    @property
    def pending(self) -> Round | None:
        return self._pending.context if self._pending else None

    def release(
        self, ctx: Round, uploads: list[Upload], responders: frozenset[int]
    ) -> Receipt:
        self.begin(ctx)
        try:
            for msg in uploads:
                self.accept(msg)
            self.freeze(ctx)
            for client_id in responders:
                self.respond(ctx, client_id)
            return self.finalize(ctx)
        finally:
            if self._active == ctx:
                self.abort(ctx)

    def _check(self, ctx: Round, frozen: bool) -> None:
        if self._active != ctx or self._frozen != frozen:
            raise ValueError("Stale context or incorrect round phase")

    def accept(self, msg: Upload) -> None:
        ctx = msg.context
        self._check(ctx, False)
        if msg.client_id not in ctx.members or msg.client_id in self._accepted:
            raise ValueError("Unauthorized or duplicate upload")
        check_vector(msg.delta, self.size)
        assert self._total is not None
        if self.encoding:
            assert ctx.clip_radius is not None
            # Reduce after each addition so operands stay below 2**32.
            self._total.add_(
                encode(msg.delta, self.encoding, ctx.clip_radius)
            ).remainder_(self.encoding.modulus)
        else:
            self._total.add_(msg.delta.double())
        self._accepted.add(msg.client_id)

    def freeze(self, ctx: Round) -> None:
        self._check(ctx, False)
        if len(self._accepted) < (ctx.min_uploads or 0):
            self.abort(ctx)
            raise GateFailure("upload")
        if len(self._accepted) - ctx.max_colluding < ctx.min_hidden:
            self.abort(ctx)
            raise GateFailure("hidden_shares")
        self._frozen = True

    def respond(self, ctx: Round, client_id: int) -> None:
        self._check(ctx, True)
        if client_id not in self._accepted or client_id in self._responders:
            raise ValueError("Unauthorized or duplicate response")
        self._responders.add(client_id)

    def finalize(self, ctx: Round) -> Receipt:
        self._check(ctx, True)
        if len(self._responders) < (ctx.min_recovery or 0):
            self.abort(ctx)
            raise GateFailure("recovery")
        assert self._total is not None
        mean = (
            decode_mean(self._total, self.encoding, self.cohort)
            if self.encoding
            else (self._total / self.cohort).float()
        )
        check_vector(mean, self.size)
        self._pending = Receipt(
            ctx, frozenset(self._accepted), len(self._responders), mean
        )
        self._clear()
        return self.recover(ctx)

    def recover(self, ctx: Round) -> Receipt:
        if not self._pending or self._pending.context != ctx:
            raise ValueError("No matching pending release")
        return Receipt(
            ctx,
            self._pending.included,
            self._pending.responders,
            self._pending.mean.clone(),
        )

    def acknowledge(self, ctx: Round) -> None:
        if not self._pending or self._pending.context != ctx:
            raise ValueError("No matching pending release")
        self.version += 1
        self._pending = None

    def abort(self, ctx: Round) -> None:
        if self._active != ctx:
            raise ValueError("Cannot abort inactive or released round")
        self._clear()

    def _clear(self) -> None:
        self._active = None
        self._total = None
        self._frozen = False
        self._accepted.clear()
        self._responders.clear()
