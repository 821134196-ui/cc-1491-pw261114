"""Page-granular range cache.

Design points exercised by the experiment:

* a read prefetches neighbouring pages: both sides for a short range, ahead for
  a sequential scan.  Prefetch is best-effort: it is bounded by the read's
  remaining borrow budget so neighbour fan-out never defeats the cap;
* every access is classified as ``short`` or ``scan``.  Scan pages are confined
  to a reserved segment and are the first eviction choice, so a scan cannot
  push the short-range working set out of the cache;
* pages borrowed by a read are pinned until the slice that owns them finishes
  assembling its payload.  An eviction candidate that is pinned is not
  released: it is marked *pending* and freed when its pin count drops.  While
  pending pages exist the cache may exceed its capacity (the overshoot is
  visible in the peak)
* a read holds at most ``borrow_cap_pages`` resident slots at once.  Longer
  ranges are served in slices; each slice unpins its pages before the next
  slice borrows more.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Iterable

from .model import PAGE_SIZE, PageIndex
from .upstream import FetchReport, SlowUpstream

HOT = "hot"
SCAN = "scan"


def format_pages(pages: Iterable[int], limit: int | None = None) -> str:
    """Render global page ids as a compact 'p12-15,p20' string."""
    ordered = sorted(set(pages))
    if not ordered:
        return "-"
    spans: list[tuple[int, int]] = []
    start = prev = ordered[0]
    for page in ordered[1:]:
        if page != prev + 1:
            spans.append((start, prev))
            start = page
        prev = page
    spans.append((start, prev))
    parts = [f"p{lo}" if lo == hi else f"p{lo}-{hi}" for lo, hi in spans]
    if limit is not None and len(parts) > limit:
        parts = parts[:limit] + [f"+{len(parts) - limit} more spans"]
    return ",".join(parts)


@dataclass
class CacheEvent:
    time_ms: float
    kind: str  # enter | exit | defer | revive | timeout
    segment: str
    pages: tuple[int, ...]
    reason: str

    def render(self) -> str:
        return f"{self.time_ms:9.2f}ms {self.kind:7s} {self.segment:5s} " \
               f"{format_pages(self.pages, limit=4):<28s} {self.reason}"


@dataclass
class RangeStats:
    reads: int = 0
    failed_reads: int = 0
    requested_bytes: int = 0
    served_bytes: int = 0
    demand_pages: int = 0
    hits: int = 0
    misses: int = 0
    prefetch_admitted: int = 0
    prefetch_hits: int = 0
    admissions: int = 0
    evictions: int = 0
    deferred_evictions: int = 0
    pending_released: int = 0
    revived: int = 0
    peak_resident_pages: int = 0
    peak_resident_bytes: int = 0
    peak_pinned_pages: int = 0
    peak_pending_pages: int = 0
    max_borrowed_pages: int = 0
    short_reads: int = 0
    scan_reads: int = 0
    short_hits: int = 0
    short_pages: int = 0
    scan_hits: int = 0
    scan_pages: int = 0
    upstream_bytes: int = 0
    upstream_pages: int = 0
    upstream_requests: int = 0
    retries: int = 0
    timeouts: int = 0

    @property
    def hit_rate(self) -> float:
        return self.hits / self.demand_pages if self.demand_pages else 0.0

    def hit_rate_for(self, kind: str) -> float:
        pages = self.scan_pages if kind == SCAN else self.short_pages
        hits = self.scan_hits if kind == SCAN else self.short_hits
        return hits / pages if pages else 0.0

    @property
    def extra_bytes(self) -> int:
        return self.upstream_bytes - self.requested_bytes

    @property
    def extra_ratio(self) -> float:
        return self.extra_bytes / self.requested_bytes if self.requested_bytes else 0.0

    def as_dict(self) -> dict[str, float | int]:
        data = dict(self.__dict__)
        data["hit_rate"] = self.hit_rate
        data["extra_bytes"] = self.extra_bytes
        data["extra_ratio"] = self.extra_ratio
        return data


@dataclass
class ReadResult:
    key: str
    offset: int
    length: int
    kind: str
    start_ms: float
    end_ms: float
    bytes_requested: int
    data: bytes
    hits: int = 0
    misses: int = 0
    prefetched: int = 0
    retries: int = 0
    timed_out: bool = False
    entered: list[int] = field(default_factory=list)
    exited: list[int] = field(default_factory=list)
    deferred: list[int] = field(default_factory=list)
    revived: list[int] = field(default_factory=list)
    slices: int = 0

    @property
    def ok(self) -> bool:
        return len(self.data) == self.bytes_requested


@dataclass
class _Entry:
    data: bytes
    segment: str
    pinned: int = 0
    pending: str | None = None


class PageCache:
    def __init__(
        self,
        index: PageIndex,
        upstream: SlowUpstream,
        *,
        capacity_pages: int,
        scan_reserve_pages: int = 8,
        prefetch_radius: int = 2,
        scan_prefetch_pages: int = 4,
        short_max_pages: int = 2,
        borrow_cap_pages: int = 8,
        protect_hot: bool = True,
    ) -> None:
        if capacity_pages < 1:
            raise ValueError("capacity_pages must be positive")
        if borrow_cap_pages < 1:
            raise ValueError("borrow_cap_pages must be positive")
        if scan_reserve_pages < 0:
            raise ValueError("scan_reserve_pages must be non-negative")
        if protect_hot and scan_reserve_pages >= capacity_pages:
            raise ValueError("scan_reserve_pages must leave room for hot pages")
        if not protect_hot:
            scan_reserve_pages = 0
        self.index = index
        self.upstream = upstream
        self.capacity_pages = capacity_pages
        self.protect_hot = protect_hot
        self.scan_reserve_pages = scan_reserve_pages
        self.hot_max = capacity_pages - scan_reserve_pages
        self.prefetch_radius = prefetch_radius
        self.scan_prefetch_pages = scan_prefetch_pages
        self.short_max_pages = short_max_pages
        self.borrow_cap_pages = borrow_cap_pages
        self.resident: dict[int, _Entry] = {}
        self._lru: dict[str, OrderedDict[int, None]] = {HOT: OrderedDict(), SCAN: OrderedDict()}
        self.events: list[CacheEvent] = []
        self.stats = RangeStats()
        self.reads: list[ReadResult] = []
        self._seq: dict[str, tuple[int, str]] = {}
        self.upstream.on_timeout = self._on_timeout
        self._cursor = 0.0
        self._classifications: dict[str, int] = {}

    # ------------------------------------------------------------------
    # public entry point
    # ------------------------------------------------------------------
    def read_range(
        self,
        key: str,
        offset: int,
        length: int,
        at_ms: float,
        *,
        kind: str | None = None,
    ) -> ReadResult:
        spec = self.index.object_spec(key)
        offset = max(0, offset)
        if length <= 0 or offset >= spec.size_bytes:
            requested = 0
            demand: list[int] = []
        else:
            requested = min(offset + length, spec.size_bytes) - offset
            demand = self.index.page_ids_for_range(key, offset, length)
        kind = kind or self._classify(key, offset, requested, demand)
        self._classifications[kind] = self._classifications.get(kind, 0) + 1
        cursor = at_ms
        assembled = bytearray()
        result = ReadResult(key, offset, requested, kind, at_ms, at_ms, requested, b"")
        try:
            for chunk in self._slices(demand):
                assembled.extend(self._service_chunk(key, chunk, kind, cursor, result))
                cursor = self._cursor
            result.data = self._clip(offset, requested, demand, assembled)
            result.end_ms = cursor
        except Exception:
            self.stats.failed_reads += 1
            raise
        else:
            self.stats.reads += 1
            self.stats.requested_bytes += requested
            self.stats.served_bytes += len(result.data)
            if demand:
                self._seq[key] = (offset + requested, kind)
            if kind == SCAN:
                self.stats.scan_reads += 1
            else:
                self.stats.short_reads += 1
            self._sync_upstream_stats()
        self.reads.append(result)
        return result

    # ------------------------------------------------------------------
    # classification / slicing / prefetch
    # ------------------------------------------------------------------
    def _classify(self, key: str, offset: int, requested: int, demand: list[int]) -> str:
        if len(demand) > self.short_max_pages:
            return SCAN
        previous = self._seq.get(key)
        if previous is not None:
            prev_end, prev_kind = previous
            if prev_kind == SCAN and offset >= prev_end:
                return SCAN
        return HOT

    def _slices(self, demand: list[int]) -> list[list[int]]:
        if not demand:
            return []
        cap = self.borrow_cap_pages
        return [demand[i : i + cap] for i in range(0, len(demand), cap)]

    def _prefetch_ids(self, key: str, chunk: list[int], kind: str) -> list[int]:
        base = self.index.base_page(key)
        spec = self.index.object_spec(key)
        first = chunk[0] - base
        last = chunk[-1] - base
        wanted: list[int] = []
        if kind == SCAN:
            stop = min(last + 1 + self.scan_prefetch_pages, spec.page_count)
            wanted.extend(base + page for page in range(last + 1, stop))
            if first - 1 >= 0:
                wanted.append(base + first - 1)
        else:
            for delta in range(1, self.prefetch_radius + 1):
                if first - delta >= 0:
                    wanted.append(base + first - delta)
                if last + delta < spec.page_count:
                    wanted.append(base + last + delta)
        seen = set(chunk)
        out = []
        for page in wanted:
            if page not in seen:
                seen.add(page)
                out.append(page)
        return out

    # ------------------------------------------------------------------
    # one borrow slice of a read
    # ------------------------------------------------------------------
    def _service_chunk(
        self, key: str, chunk: list[int], kind: str, at_ms: float, result: ReadResult
    ) -> bytes:
        self._cursor = at_ms
        if not chunk:
            return b""
        result.slices += 1
        segment = SCAN if (kind == SCAN and self.protect_hot) else HOT
        hits = [page for page in chunk if page in self.resident]
        misses = [page for page in chunk if page not in self.resident]
        for page in hits:
            self._touch(page, at_ms, result)
            self._pin(page)
        self.stats.hits += len(hits)
        self.stats.misses += len(misses)
        self.stats.demand_pages += len(chunk)
        if kind == SCAN:
            self.stats.scan_hits += len(hits)
            self.stats.scan_pages += len(chunk)
        else:
            self.stats.short_hits += len(hits)
            self.stats.short_pages += len(chunk)
        self.stats.max_borrowed_pages = max(self.stats.max_borrowed_pages, len(chunk))
        result.hits += len(hits)
        result.misses += len(misses)

        fetch_ids = list(misses)
        prefetch_ids: list[int] = []
        # The cap counts every slot the read holds in this slice: demand
        # misses already claimed len(misses); prefetch gets what is left.
        budget = self.borrow_cap_pages - len(misses)
        for page in self._prefetch_ids(key, chunk, kind):
            if page in self.resident:
                self._touch(page, at_ms, result)
                self.stats.prefetch_hits += 1
                result.prefetched += 1
            elif budget > 0:
                fetch_ids.append(page)
                prefetch_ids.append(page)
                budget -= 1
        if len(fetch_ids) > self.borrow_cap_pages:
            raise AssertionError("borrow cap exceeded within one slice")

        if fetch_ids:
            report: FetchReport = self.upstream.fetch(fetch_ids, at_ms)
            self._cursor = report.completion_ms
            result.retries += report.retries
            result.timed_out = result.timed_out or report.timed_out_once
            for page in misses:
                self._admit(page, report.pages[page], segment, at_ms, result, "miss", pin=True)
            for page in prefetch_ids:
                if page in report.pages:
                    self._admit(
                        page, report.pages[page], segment, at_ms, result, "prefetch", pin=False
                    )
                    self.stats.prefetch_admitted += 1
                    result.prefetched += 1

        # The payload is assembled while the borrow is still held: every page
        # the read is using has a pin, so an eviction cannot free it.
        payload = b"".join(self.resident[page].data for page in chunk)
        for page in chunk:
            entry = self.resident.get(page)
            if entry is not None:
                entry.pinned = max(0, entry.pinned - 1)
        self._release_pending(at_ms, result)
        self._trim(at_ms, result)
        return payload

    def _clip(self, offset: int, requested: int, demand: list[int], assembled: bytes) -> bytes:
        if not demand:
            return b""
        head = offset - self.index.ref(demand[0]).offset
        return assembled[head:head + requested]

    # ------------------------------------------------------------------
    # residency bookkeeping
    # ------------------------------------------------------------------
    def _touch(self, page: int, at_ms: float, result: ReadResult) -> None:
        entry = self.resident[page]
        if entry.pending is not None:
            # A read wants the page again after it was chosen for eviction:
            # the deferred release is cancelled, the page stays.
            entry.pending = None
            self.stats.revived += 1
            result.revived.append(page)
            self._event(at_ms, "revive", entry.segment, (page,), "pending eviction cancelled")
        self._lru[entry.segment].move_to_end(page)

    def _pin(self, page: int) -> None:
        self.resident[page].pinned += 1

    def _release_pending(self, at_ms: float, result: ReadResult) -> None:
        for page, entry in list(self.resident.items()):
            if entry.pinned == 0 and entry.pending is not None:
                entry.pending = None
                self.stats.pending_released += 1
                self._free(page, at_ms, "deferred eviction released")
                result.exited.append(page)

    def _admit(
        self,
        page: int,
        data: bytes,
        segment: str,
        at_ms: float,
        result: ReadResult,
        reason: str,
        *,
        pin: bool,
    ) -> None:
        if page in self.resident:
            self._touch(page, at_ms, result)
            return
        self._make_room(segment, at_ms, result)
        self.resident[page] = _Entry(data=data, segment=segment, pinned=1 if pin else 0)
        self._lru[segment][page] = None
        self.stats.admissions += 1
        result.entered.append(page)
        self._event(at_ms, "enter", segment, (page,), reason)
        if len(self.resident) > self.stats.peak_resident_pages:
            self.stats.peak_resident_pages = len(self.resident)
            self.stats.peak_resident_bytes = len(self.resident) * PAGE_SIZE
            # Freeze the composition at the peak so the report can say *why*
            # residency exceeded the capacity: pins held by in-flight reads,
            # and pages already chosen for eviction but still pinned.
            self.stats.peak_pinned_pages = sum(
                1 for entry in self.resident.values() if entry.pinned
            )
            self.stats.peak_pending_pages = sum(
                1 for entry in self.resident.values() if entry.pending is not None
            )

    def _make_room(self, segment: str, at_ms: float, result: ReadResult) -> None:
        limit = self.hot_max if segment == HOT else self.scan_reserve_pages
        if limit <= 0:
            self._defer_one(segment, at_ms, result)
            return
        lru = self._lru[segment]
        while len(lru) >= limit:
            victim = next(iter(lru), None)
            if victim is None:
                return
            entry = self.resident[victim]
            if entry.pinned:
                # A page being read is chosen for eviction.  Keep it, mark
                # it pending, and admit over capacity; the slot is returned
                # when the pin drops.
                if entry.pending is None:
                    entry.pending = "pinned by in-flight read"
                    self.stats.deferred_evictions += 1
                    result.deferred.append(victim)
                    self._event(at_ms, "defer", segment, (victim,), entry.pending)
                return
            self._free(victim, at_ms, "lru")
            result.exited.append(victim)

    def _defer_one(self, segment: str, at_ms: float, result: ReadResult) -> None:
        lru = self._lru[segment]
        victim = next(iter(lru), None)
        if victim is None:
            return
        entry = self.resident[victim]
        if entry.pending is None:
            entry.pending = "segment reserved for hot pages"
            self.stats.deferred_evictions += 1
            result.deferred.append(victim)
            self._event(at_ms, "defer", segment, (victim,), entry.pending)
        result.exited.append(victim)

    def _free(self, page: int, at_ms: float, reason: str) -> None:
        entry = self.resident.pop(page)
        self._lru[entry.segment].pop(page, None)
        self.stats.evictions += 1
        self._event(at_ms, "exit", entry.segment, (page,), reason)

    def _trim(self, at_ms: float, result: ReadResult) -> None:
        overflow = len(self.resident) - self.capacity_pages
        if overflow <= 0:
            return
        # Scan pages go first; within a segment the oldest unpinned page goes.
        order = list(self._lru[SCAN]) + list(self._lru[HOT])
        for page in order:
            if overflow <= 0:
                break
            if self.resident[page].pinned == 0:
                self._free(page, at_ms, "trim over capacity")
                result.exited.append(page)
                overflow -= 1

    # ------------------------------------------------------------------
    # reporting helpers
    # ------------------------------------------------------------------
    def resident_pages(self) -> list[int]:
        return list(self.resident)

    def resident_bytes(self) -> int:
        return len(self.resident) * PAGE_SIZE

    def segment_of(self, page: int) -> str:
        return self.resident[page].segment

    def _event(self, at_ms: float, kind: str, segment: str, pages: Iterable[int], reason: str) -> None:
        self.events.append(CacheEvent(at_ms, kind, segment, tuple(pages), reason))

    def _on_timeout(self, pages: list[int], at_ms: float, completion: float) -> None:
        self._event(
            at_ms,
            "timeout",
            "upstream",
            pages,
            f"attempt timed out after {completion - at_ms:.1f}ms; retrying",
        )

    def _sync_upstream_stats(self) -> None:
        self.stats.upstream_bytes = self.upstream.stats.bytes_fetched
        self.stats.upstream_pages = self.upstream.stats.pages_fetched
        self.stats.upstream_requests = self.upstream.stats.requests
        self.stats.retries = self.upstream.stats.retries
        self.stats.timeouts = self.upstream.stats.timeouts
