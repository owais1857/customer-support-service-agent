from datetime import UTC, datetime, timedelta
from typing import Protocol


class Clock(Protocol):
    """Contract for retrieving current UTC time."""

    def now(self) -> datetime: ...


class SystemClock:
    """Production clock returning real current UTC time."""

    def now(self) -> datetime:
        return datetime.now(UTC)


class FakeClock:
    """Controllable clock for deterministic evals and lease-timeout tests."""

    def __init__(self, initial: datetime | None = None) -> None:
        # Default fixed reference timestamp matching docs/evaluation.md
        self._current = initial or datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)

    def now(self) -> datetime:
        return self._current

    def advance(self, *, seconds: int = 0, days: int = 0) -> datetime:
        """Advance simulated time without blocking on sleep()."""
        self._current = self._current + timedelta(days=days, seconds=seconds)
        return self._current
