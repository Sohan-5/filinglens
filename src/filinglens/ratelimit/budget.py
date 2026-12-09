"""Daily spend cap for paid LLM providers.

The default budget is $0, which means a paid provider is refused before any call is made: the system
is cost-free unless someone opts in by setting FILINGLENS_DAILY_COST_BUDGET_USD.
"""

from __future__ import annotations

import datetime as dt
import threading


class BudgetExceeded(RuntimeError):
    pass


class CostBudget:
    def __init__(self, daily_usd: float, today=lambda: dt.datetime.now(dt.UTC).date()):
        self.daily_usd = daily_usd
        self._today = today
        self._day = today()
        self._spent = 0.0
        self._lock = threading.Lock()

    def _roll(self) -> None:
        d = self._today()
        if d != self._day:
            self._day, self._spent = d, 0.0

    @property
    def spent(self) -> float:
        with self._lock:
            self._roll()
            return self._spent

    def reserve(self, estimated_usd: float) -> None:
        """Raise if this call could push today's spend over the cap."""
        if estimated_usd <= 0:
            return
        with self._lock:
            self._roll()
            if self._spent + estimated_usd > self.daily_usd:
                raise BudgetExceeded(
                    f"daily LLM budget ${self.daily_usd:.2f} would be exceeded "
                    f"(spent ${self._spent:.4f}, call est. ${estimated_usd:.4f})"
                )

    def record(self, actual_usd: float) -> None:
        with self._lock:
            self._roll()
            self._spent += max(0.0, actual_usd)
