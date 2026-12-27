"""A source's daily decision mining budget within one pass of the `decision_mining`
worker (docs/features/knowledge.md#mining-decisions).

A pass reads each mining source's spend of the UTC day once (`open_budgets`), adds every
spend it records for the source (`TurnBudget.record`) and checks the allowance before
each document (`TurnBudget.left`), so one document's spend counts before the next starts.
A document started under the budget finishes even past it: a source overshoots by at most
one document's spend. Only mining and its lineage calls count against the budget.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime

from server.knowledge.domain.mining import QUEUED_PAUSED, QUEUED_SPENT
from server.knowledge.store import mining_spend
from server.observability import metrics


@dataclass(frozen=True, slots=True)
class Allowance:
    """What a source may still spend today, and why it may not mine: '' while it may,
    QUEUED_SPENT once its budget is spent, QUEUED_PAUSED at a budget of 0."""

    left_usd: float
    reason: str


@dataclass(slots=True)
class TurnBudget:
    """One source's budget for one pass: the day's spend read when the pass opened it and
    what the pass has recorded since."""

    org: str
    namespace: str
    source_id: str
    budget_usd: float
    day: date  # the pass's UTC day
    spent_usd: float  # the day's budgeted spend when the pass read it
    turn_usd: float = 0.0  # the budgeted spend this pass recorded for the source

    def left(self) -> Allowance:
        """The allowance before the next document."""
        if self.budget_usd <= 0:
            return Allowance(0.0, QUEUED_PAUSED)
        # Rounded past the six places spend is kept to, so summed float noise never leaves
        # a spent budget a sliver to start one more document with.
        left = round(self.budget_usd - (self.spent_usd + self.turn_usd), 9)
        return Allowance(left, QUEUED_SPENT if left <= 0 else "")

    async def record(self, kind: str, usd: float, calls: int) -> None:
        """Add one document's spend of `kind` to the source's day: counted for the rest of
        the pass before the row is written, so a write that fails still holds the pass to
        the budget. Nothing to add writes nothing."""
        if usd <= 0 and calls <= 0:
            return
        if kind in mining_spend.BUDGETED:
            self.turn_usd += usd
            metrics.record_decision_mining_spend(kind, usd)
        await mining_spend.add(self.org, self.namespace, self.source_id, kind, usd, calls, self.day)


def utc_day(now: datetime) -> date:
    return now.astimezone(UTC).date()


async def open_budgets(
    org: str, budgets: Iterable[tuple[str, str, float]], now: datetime
) -> dict[str, TurnBudget]:
    """source id -> its budget for the pass, for each of `budgets` (namespace, source id,
    daily budget in USD): one read of the UTC day's spend for all of them."""
    wanted = list(budgets)
    day = utc_day(now)
    spent = await mining_spend.today(org, [(ns, sid) for ns, sid, _ in wanted], day)
    return {sid: TurnBudget(org, ns, sid, usd, day, spent.get(sid, 0.0)) for ns, sid, usd in wanted}


__all__ = ["Allowance", "TurnBudget", "open_budgets", "utc_day"]
