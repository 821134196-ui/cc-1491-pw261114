"""Whole-object cache used as the page cache's baseline.

An object is fetched once, in full, and occupies its entire size.  There is no
prefetch decision (the unit *is* the object) and no pinning: an object is only
ever held or released at read boundaries.  To admit an object the cache
evicts LRU objects until the object fits, so peak residency is bounded by
``capacity_bytes`` (plus nothing, because an object larger than the whole
cache is rejected).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

from .model import PageIndex
from .upstream import FetchReport, SlowUpstream


@dataclass
class ObjectReadResult:
    key: str
    offset: int
    length: int
    start_ms: float
    end_ms: float
    data: bytes
    hit: bool
    retries: int = 0
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return len(self.data) == self.length


class ObjectCache:
    def __init__(
        self,
        index: PageIndex,
        upstream: SlowUpstream,
        *,
        capacity_bytes: int,
    ) -> None:
        if capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be positive")
        self.index = index
        self.upstream = upstream
        self.capacity_bytes = capacity_bytes
        self.resident: OrderedDict[str, bytes] = OrderedDict()
        self.admissions = 0
        self.evictions = 0
        self.hits = 0
        self.misses = 0
        self.bypasses = 0
        self.peak_bytes = 0

    def read_range(self, key: str, offset: int, length: int, at_ms: float) -> ObjectReadResult:
        spec = self.index.object_spec(key)
        if length <= 0 or offset >= spec.size_bytes:
            # Nothing was asked for: an empty read is trivially complete,
            # regardless of whether the object happens to be resident.
            return ObjectReadResult(key, offset, 0, at_ms, at_ms, b"", key in self.resident)
        end = min(offset + length, spec.size_bytes)
        wanted_length = end - offset
        data = self.resident.get(key)
        hit = data is not None
        cursor = at_ms
        retries = 0
        timed_out = False
        if data is None:
            self.misses += 1
            pages = self.index.object_pages(key)
            if spec.size_bytes > self.capacity_bytes:
                # Too large to hold as a whole: bypass the cache and pull only
                # the pages the reader asked for.  This keeps peak memory
                # bounded at the cost of no reuse across reads.
                self.bypasses += 1
                wanted = self.index.page_ids_for_range(key, offset, wanted_length)
                report = self.upstream.fetch(wanted, at_ms)
                cursor = report.completion_ms
                retries = report.retries
                timed_out = report.timed_out_once
                ref = self.index.ref(wanted[0])
                head = offset - ref.offset
                payload = b"".join(report.pages[page] for page in wanted)[head:head + wanted_length]
                return ObjectReadResult(
                    key, offset, wanted_length, at_ms, cursor, payload, False, retries, timed_out
                )
            report: FetchReport = self.upstream.fetch(pages, at_ms)
            cursor = report.completion_ms
            retries = report.retries
            timed_out = report.timed_out_once
            self._admit(key, b"".join(report.pages[page] for page in pages))
            data = self.resident[key]
        else:
            self.hits += 1
            self.resident.move_to_end(key)
        return ObjectReadResult(
            key, offset, wanted_length, at_ms, cursor, data[offset:end], hit, retries, timed_out
        )

    def _admit(self, key: str, data: bytes) -> None:
        size = len(data)
        if size > self.capacity_bytes:
            raise ValueError(
                f"object {key!r} ({size} B) exceeds whole object cache "
                f"({self.capacity_bytes} B) and cannot be admitted"
            )
        while self.resident and self.resident_bytes() + size > self.capacity_bytes:
            self.resident.popitem(last=False)
            self.evictions += 1
        self.resident[key] = data
        self.admissions += 1
        self.peak_bytes = max(self.peak_bytes, self.resident_bytes())

    def resident_bytes(self) -> int:
        return sum(len(data) for data in self.resident.values())

    def peak_resident_bytes(self) -> int:
        return max(self.peak_bytes, self.resident_bytes())

    def resident_objects(self) -> list[str]:
        return list(self.resident)


def summarize_object_runs(cache: ObjectCache) -> dict[str, int]:
    return {
        "admissions": cache.admissions,
        "evictions": cache.evictions,
        "bypasses": cache.bypasses,
        "hits": cache.hits,
        "misses": cache.misses,
        "peak_bytes": cache.peak_resident_bytes(),
    }
