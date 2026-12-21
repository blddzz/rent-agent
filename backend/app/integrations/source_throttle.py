from collections.abc import Callable
from dataclasses import dataclass
from math import ceil
from threading import Lock
from time import monotonic, sleep, time_ns

from app.integrations.listing_source_errors import (
    BrowserAuthInProgress,
    ListingSourceError,
)
from app.rental.listings import ExternalProvider

_COOLDOWN_CODES = {"source_verification_required", "source_unavailable"}


class SourceCooldownError(ListingSourceError):
    """A previous failure postponed a new outbound attempt."""


@dataclass(frozen=True)
class _Cooldown:
    until: float
    recorded_at_ns: int
    code: str
    message: str
    status: int
    setup_command: str | None


class SourceThrottle:
    def __init__(
        self,
        *,
        monotonic: Callable[[], float] = monotonic,
        sleep: Callable[[float], None] = sleep,
        time_ns: Callable[[], int] = time_ns,
    ) -> None:
        self._monotonic = monotonic
        self._sleep = sleep
        self._time_ns = time_ns
        self._lock = Lock()
        self._last_started: dict[ExternalProvider, float] = {}
        self._cooldowns: dict[ExternalProvider, _Cooldown] = {}

    def pace(self, provider: ExternalProvider, min_interval: float) -> None:
        if min_interval <= 0:
            return
        while True:
            with self._lock:
                now = self._monotonic()
                last_started = self._last_started.get(provider)
                wait = 0 if last_started is None else last_started + min_interval - now
                if wait <= 0:
                    self._last_started[provider] = now
                    return
            self._sleep(wait)

    def check_cooldown(self, provider: ExternalProvider) -> SourceCooldownError | None:
        with self._lock:
            failure = self._cooldowns.get(provider)
            if failure is None:
                return None
            remaining = failure.until - self._monotonic()
            if remaining <= 0:
                del self._cooldowns[provider]
                return None
        return SourceCooldownError(
            failure.code,
            f"{failure.message} 该来源正在冷却，请约 {ceil(remaining)} 秒后重试。",
            failure.status,
            setup_command=failure.setup_command,
        )

    def record_failure(
        self,
        provider: ExternalProvider,
        error: ListingSourceError,
        cooldown_seconds: float,
    ) -> None:
        if (
            isinstance(error, BrowserAuthInProgress)
            or error.code not in _COOLDOWN_CODES
            or cooldown_seconds <= 0
        ):
            return
        with self._lock:
            self._cooldowns[provider] = _Cooldown(
                self._monotonic() + cooldown_seconds,
                self._time_ns(),
                error.code,
                str(error),
                error.status,
                error.setup_command,
            )

    def clear_cooldown(
        self, provider: ExternalProvider, *, credentials_updated_ns: int | None = None
    ) -> None:
        with self._lock:
            failure = self._cooldowns.get(provider)
            if failure is not None and (
                credentials_updated_ns is None
                or credentials_updated_ns > failure.recorded_at_ns
            ):
                del self._cooldowns[provider]

    def reset(self) -> None:
        with self._lock:
            self._last_started.clear()
            self._cooldowns.clear()


default_throttle = SourceThrottle()
pace = default_throttle.pace
check_cooldown = default_throttle.check_cooldown
record_failure = default_throttle.record_failure
clear_cooldown = default_throttle.clear_cooldown
reset = default_throttle.reset
