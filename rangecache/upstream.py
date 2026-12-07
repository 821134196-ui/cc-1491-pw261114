"""A deliberately slow upstream with short outage windows.

The upstream is driven by a *virtual* clock owned by the caller: ``fetch`` is
handed the virtual time at which the request is issued and reports when it
completes.  No wall-clock sleeping happens, so experiments are fast and
deterministic.

Outages can be expressed two ways:

* by virtual time (:class:`OutageWindow`) for wall-clock shaped scenarios;
* by request ordinal (``outage_ordinals``), i.e. "the 7th request times out",
  which keeps the schedule deterministic no matter how many prefetches happen
  before it.  An ordinal applies to a single attempt: the retry is a new
  request with a new ordinal and normally succeeds.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from .model import Device

PAGE_BYTES = 4096


class UpstreamTimeout(Exception):
    """One attempt sat in a degraded window and was abandoned without payload."""


class UpstreamUnavailable(Exception):
    """Every attempt of a request timed out."""


@dataclass
class UpstreamStats:
    requests: int = 0
    attempts: int = 0
    retries: int = 0
    timeouts: int = 0
    successful_fetches: int = 0
    pages_fetched: int = 0
    bytes_fetched: int = 0
    request_seconds_virtual: float = 0.0
    failures: int = 0

    def as_dict(self) -> dict[str, float | int]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class OutageWindow:
    """Requests issued inside ``[start_ms, end_ms)`` time out."""

    start_ms: float
    end_ms: float


@dataclass(frozen=True)
class FetchReport:
    pages: dict[int, bytes]
    completion_ms: float
    retries: int
    timed_out_once: bool

    @property
    def payload_bytes(self) -> int:
        return sum(len(data) for data in self.pages.values())


@dataclass(frozen=True)
class _Attempt:
    """One upstream request/attempt in the log."""

    pages: tuple[int, ...]
    issued_ms: float
    completion_ms: float
    timed_out: bool


class SlowUpstream:
    def __init__(
        self,
        device: Device,
        *,
        request_latency_ms: float = 1.0,
        page_latency_ms: float = 0.35,
        retry_backoff_ms: float = 2.0,
        max_attempts: int = 4,
        outage_windows: tuple[OutageWindow, ...] = (),
        outage_ordinals: tuple[int, ...] = (),
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.device = device
        self.request_latency_ms = request_latency_ms
        self.page_latency_ms = page_latency_ms
        self.retry_backoff_ms = retry_backoff_ms
        self.max_attempts = max_attempts
        self.outage_windows = tuple(outage_windows)
        self.outage_ordinals = set(outage_ordinals)
        self.stats = UpstreamStats()
        self.attempt_log: list[_Attempt] = []
        # Optional hook used by the cache/simulator to announce a timed-out attempt.
        self.on_timeout = None

    # -- helpers ---------------------------------------------------------
    def latency_pages(self, page_count: int) -> float:
        return self.request_latency_ms + self.page_latency_ms * page_count

    def _should_time_out(self, issued_ms: float, ordinal: int) -> bool:
        if ordinal in self.outage_ordinals:
            self.outage_ordinals.discard(ordinal)
            return True
        return any(
            window.start_ms <= issued_ms < window.end_ms
            for window in self.outage_windows
        )

    # -- request ---------------------------------------------------------
    def fetch(
        self,
        page_ids: list[int],
        at_ms: float,
        *,
        allow_retry: bool = True,
    ) -> FetchReport:
        """Fetch ``page_ids`` issued at virtual time ``at_ms``.

        Pages are deduplicated in order; one call is one upstream *request*.
        A timed-out attempt costs latency and counts in the stats but yields no
        payload.  Retries are spaced by ``retry_backoff_ms * attempt``.
        """
        if not page_ids:
            return FetchReport({}, at_ms, 0, False)
        unique = list(dict.fromkeys(page_ids))
        self.stats.requests += 1
        attempts = 0
        retries = 0
        timed_out_once = False
        now = at_ms
        while True:
            attempts += 1
            self.stats.attempts += 1
            completion = now + self.latency_pages(len(unique))
            self.stats.request_seconds_virtual += completion - now
            timed_out = self._should_time_out(now, self.stats.attempts)
            log = _Attempt(tuple(unique), now, completion, timed_out)
            self.attempt_log.append(log)
            if timed_out:
                self.stats.timeouts += 1
                timed_out_once = True
                if self.on_timeout is not None:
                    self.on_timeout(unique, now, completion)
                if not allow_retry or attempts >= self.max_attempts:
                    self.stats.failures += 1
                    raise UpstreamUnavailable(
                        f"upstream unavailable for pages starting p{unique[0]} "
                        f"after {attempts} attempt(s) from {at_ms:.1f}ms"
                    )
                retries += 1
                self.stats.retries += 1
                now = completion + self.retry_backoff_ms * attempts
                continue
            pages = {page_id: self.device.read_page(page_id) for page_id in unique}
            self.stats.successful_fetches += 1
            self.stats.pages_fetched += len(unique)
            self.stats.bytes_fetched += sum(len(data) for data in pages.values())
            return FetchReport(pages, completion, retries, timed_out_once)
