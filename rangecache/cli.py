"""Experiment driver: one scan plus interleaved short reads, with a brief outage.

Workload
--------
* ``hot0`` and ``hot1`` are large objects (``HOT_OBJECT_PAGES`` pages each, 80
  KiB at the default).  Short reads touch two pages near the *head* of ``hot0``
  (``pair, n-1-pair``, rotating over ``SHORT_PAIRS`` chunks) plus page 0 of
  ``hot1``.  That is the short-range working set.
* ``scan`` is a 160-page object read front to back in 12-page chunks.  After
  every chunk, five rounds of short reads touch the two hot objects (three
  reads per round: one page from each, then a two-page lead read).
* upstream request ordinals 7 and 10 time out once each; both succeed on the
  retry, so no read fails but the recovery is visible in the transcript.

Whole-object cache: a short read that misses fetches the *whole* 80 KiB object
even though one page was asked for; a scan object larger than the cache is
read through range by range.  That is the extra traffic this experiment
measures.

Page cache: fetches only the pages a read needs (plus prefetched neighbours),
confines scan pages to a small reserved segment so they cannot evict the
short working set, serves long ranges in borrow-cap slices, and pins pages
that an in-flight read is holding (a pinned eviction target is deferred).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .cache import PAGE_SIZE, HOT, SCAN, PageCache, format_pages
from .model import Device, ObjectSpec, reset_content_cache
from .object_cache import ObjectCache
from .upstream import SlowUpstream

HOT_OBJECTS = 2
HOT_OBJECT_PAGES = 20
SHORT_PAIRS = 2
SHORT_LEAD_PAGES = 2  # pages after the short page that are always read too
SCAN_PAGES = 160
SCAN_CHUNK_PAGES = 12
SHORT_ROUNDS = 5


# ---------------------------------------------------------------------------
# workload
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Workload:
    hot_objects: tuple[ObjectSpec, ...]
    scan_object: ObjectSpec
    scan_chunk_pages: int = SCAN_CHUNK_PAGES
    short_rounds: int = SHORT_ROUNDS

    @property
    def objects(self) -> tuple[ObjectSpec, ...]:
        return self.hot_objects + (self.scan_object,)

    @property
    def scan_chunks(self) -> int:
        return self.scan_object.page_count // self.scan_chunk_pages


def default_workload() -> Workload:
    hot = tuple(ObjectSpec(f"hot{index}", HOT_OBJECT_PAGES) for index in range(HOT_OBJECTS))
    return Workload(hot, ObjectSpec("scan", SCAN_PAGES))


def _short_page_pairs(workload: Workload) -> list[tuple[int, int]]:
    """Page pair for chunk i: (i, n-1-i) inside the first hot object.

    Both pages live in ``hot0``; ``hot1`` always serves page 0.  The pairs
    rotate every chunk, so short reads keep arriving at pages that the scan
    is not touching -- a working set a scan-driven LRU would evict.  The
    second page leaves room for the ``SHORT_LEAD_PAGES``-page follow-up read,
    so every short read stays inside its object.
    """
    size = workload.hot_objects[0].page_count
    last_start = size - SHORT_LEAD_PAGES
    return [(pair, last_start - pair) for pair in range(SHORT_PAIRS)]


def build_schedule(workload: Workload) -> list[Op]:
    """Scan chunk i, then five rounds of short reads over the hot objects.

    Chunk i makes the short pair ``(i % SHORT_PAIRS, n-1-i % SHORT_PAIRS)`` of
    ``hot0`` and page 0 of ``hot1`` the destination of two short reads: a
    one-page read and a ``SHORT_LEAD_PAGES``-page read starting at the pair.
    The page cache prefetches the neighbours of each read; the object cache
    fetches the whole hot object on a miss.
    """
    ops: list[Op] = []
    chunk_bytes = workload.scan_chunk_pages * PAGE_SIZE
    pairs = _short_page_pairs(workload)
    keys = [spec.key for spec in workload.hot_objects]
    if len(keys) < 2:
        raise ValueError("the workload needs at least two hot objects")
    for chunk in range(workload.scan_chunks):
        offset = chunk * chunk_bytes
        ops.append(Op(f"scan[{chunk}]", workload.scan_object.key, offset, chunk_bytes, "scan", chunk))
        page_a, page_b = pairs[chunk % len(pairs)]
        for round_index in range(workload.short_rounds):
            first, second = ((keys[0], page_a), (keys[1], 0))
            # Alternate which object is read first so neither object is
            # systematically favoured by LRU ordering.
            if round_index % 2:
                first, second = second, first
            for key, page in (first, second):
                ops.append(Op(f"{keys[0]}/{keys[1]}", key, page * PAGE_SIZE, PAGE_SIZE, "short", chunk))
            page, key = (page_a if round_index % 2 == 0 else page_b), keys[0]
            ops.append(
                Op(
                    f"{keys[0]}/{keys[1]}",
                    key,
                    page * PAGE_SIZE,
                    SHORT_LEAD_PAGES * PAGE_SIZE,
                    "short",
                    chunk,
                )
            )
    ops.append(Op("tail", keys[0], 0, PAGE_SIZE, "short", -1))
    return ops


@dataclass(frozen=True)
class Op:
    label: str
    key: str
    offset: int
    length: int
    kind: str
    chunk: int


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------
@dataclass
class RunResult:
    name: str
    params: dict[str, object]
    reads: int
    correctness_ok: bool
    requested_bytes: int
    upstream_bytes: int
    upstream_requests: int
    attempts: int
    retries: int
    timeouts: int
    hit_rate: float
    demand_hits: int
    demand_misses: int
    prefetch_admitted: int
    peak_resident_bytes: int
    capacity_bytes: int
    peak_pinned_pages: int
    peak_pending_pages: int
    admissions: int
    evictions: int
    deferred_evictions: int
    pending_released: int
    revived: int
    max_borrowed_pages: int
    short_hit_rate: float = 0.0
    scan_hit_rate: float = 0.0
    short_reads: int = 0
    scan_reads: int = 0
    bypasses: int = 0
    final_resident_pages: int = 0
    ended_ms: float = 0.0
    transcript: list[str] = field(default_factory=list)
    page_cache: PageCache | None = field(default=None, repr=False)
    object_cache: ObjectCache | None = field(default=None, repr=False)

    @property
    def extra_bytes(self) -> int:
        return self.upstream_bytes - self.requested_bytes

    @property
    def extra_ratio(self) -> float:
        return self.extra_bytes / self.requested_bytes if self.requested_bytes else 0.0

    @property
    def overshoot_bytes(self) -> int:
        return max(0, self.peak_resident_bytes - self.capacity_bytes)

    def as_dict(self) -> dict[str, object]:
        data = dataclasses.asdict(self)
        for key in ("transcript", "page_cache", "object_cache"):
            data.pop(key)
        data["extra_bytes"] = self.extra_bytes
        data["extra_ratio"] = self.extra_ratio
        data["overshoot_bytes"] = self.overshoot_bytes
        return data


# ---------------------------------------------------------------------------
# runners
# ---------------------------------------------------------------------------
def _trace_line(op: Op, result) -> str:
    return (
        f"{result.start_ms:8.2f}ms {op.kind:>5s} {op.label:>10s} "
        f"{op.key:>5s}[{op.offset:>6d}+{op.length:>5d}] "
        f"hit={result.hits:>2d} miss={result.misses:>2d} pf={result.prefetched:>2d} "
        f"in={format_pages(result.entered, 3):<20s} out={format_pages(result.exited, 3):<20s}"
        + (f" defer={format_pages(result.deferred, 2)}" if result.deferred else "")
        + (f" retry={result.retries}" if result.retries else "")
    )


def run_page_cache(
    workload: Workload,
    *,
    capacity_pages: int,
    scan_reserve_pages: int,
    prefetch_radius: int,
    scan_prefetch_pages: int,
    borrow_cap_pages: int,
    short_max_pages: int = SHORT_LEAD_PAGES,
    protect_hot: bool = True,
    outage_requests: Sequence[int] = (),
    name: str = "page",
) -> RunResult:
    reset_content_cache()
    device = Device(workload.objects)
    upstream = SlowUpstream(device, outage_ordinals=tuple(outage_requests))
    cache = PageCache(
        device.index,
        upstream,
        capacity_pages=capacity_pages,
        scan_reserve_pages=scan_reserve_pages,
        prefetch_radius=prefetch_radius,
        scan_prefetch_pages=scan_prefetch_pages,
        short_max_pages=short_max_pages,
        borrow_cap_pages=borrow_cap_pages,
        protect_hot=protect_hot,
    )
    correct = True
    transcript: list[str] = []
    clock = 0.0
    for op in build_schedule(workload):
        result = cache.read_range(op.key, op.offset, op.length, clock)
        correct = correct and result.ok
        clock = result.end_ms
        transcript.append(_trace_line(op, result))
    stats = cache.stats
    return RunResult(
        name=name,
        params={
            "capacity_pages": capacity_pages,
            "scan_reserve_pages": cache.scan_reserve_pages,
            "prefetch_radius": prefetch_radius,
            "scan_prefetch_pages": scan_prefetch_pages,
            "borrow_cap_pages": borrow_cap_pages,
            "short_max_pages": short_max_pages,
            "protect_hot": protect_hot,
            "outage_requests": list(outage_requests),
        },
        reads=stats.reads,
        correctness_ok=correct,
        requested_bytes=stats.requested_bytes,
        upstream_bytes=stats.upstream_bytes,
        upstream_requests=stats.upstream_requests,
        attempts=upstream.stats.attempts,
        retries=upstream.stats.retries,
        timeouts=upstream.stats.timeouts,
        hit_rate=stats.hit_rate,
        demand_hits=stats.hits,
        demand_misses=stats.misses,
        prefetch_admitted=stats.prefetch_admitted,
        peak_resident_bytes=stats.peak_resident_bytes,
        capacity_bytes=capacity_pages * PAGE_SIZE,
        peak_pinned_pages=stats.peak_pinned_pages,
        peak_pending_pages=stats.peak_pending_pages,
        admissions=stats.admissions,
        evictions=stats.evictions,
        deferred_evictions=stats.deferred_evictions,
        pending_released=stats.pending_released,
        revived=stats.revived,
        max_borrowed_pages=stats.max_borrowed_pages,
        short_hit_rate=stats.hit_rate_for("short"),
        scan_hit_rate=stats.hit_rate_for("scan"),
        short_reads=stats.short_reads,
        scan_reads=stats.scan_reads,
        final_resident_pages=len(cache.resident),
        ended_ms=clock,
        transcript=transcript,
        page_cache=cache,
    )


def run_object_cache(
    workload: Workload,
    *,
    capacity_bytes: int,
    outage_requests: Sequence[int] = (),
    name: str = "object",
) -> RunResult:
    reset_content_cache()
    device = Device(workload.objects)
    upstream = SlowUpstream(device, outage_ordinals=tuple(outage_requests))
    cache = ObjectCache(device.index, upstream, capacity_bytes=capacity_bytes)
    correct = True
    hits = misses = 0
    class_hits = {"short": 0, "scan": 0}
    class_pages = {"short": 0, "scan": 0}
    requested = 0
    clock = 0.0
    transcript: list[str] = []
    for op in build_schedule(workload):
        result = cache.read_range(op.key, op.offset, op.length, clock)
        correct = correct and result.ok
        requested += result.length  # clipped to the object, like the page cache
        clock = result.end_ms
        pages = result.length // PAGE_SIZE
        class_pages[op.kind] += pages
        if result.hit:
            hits += 1
            class_hits[op.kind] += pages
        else:
            misses += 1
        transcript.append(
            f"{result.start_ms:8.2f}ms {op.kind:>5s} {op.label:>10s} "
            f"{op.key:>5s}[{op.offset:>6d}+{op.length:>5d}] "
            f"{'hit' if result.hit else 'MISS':>4s} "
            + ("bypass" if cache.bypasses and op.key == workload.scan_object.key else "object")
        )
    return RunResult(
        name=name,
        params={"capacity_bytes": capacity_bytes, "outage_requests": list(outage_requests)},
        reads=hits + misses,
        correctness_ok=correct,
        requested_bytes=requested,
        upstream_bytes=upstream.stats.bytes_fetched,
        upstream_requests=upstream.stats.requests,
        attempts=upstream.stats.attempts,
        retries=upstream.stats.retries,
        timeouts=upstream.stats.timeouts,
        hit_rate=hits / (hits + misses) if hits + misses else 0.0,
        demand_hits=hits,
        demand_misses=misses,
        prefetch_admitted=0,
        peak_resident_bytes=cache.peak_resident_bytes(),
        capacity_bytes=capacity_bytes,
        peak_pinned_pages=0,
        peak_pending_pages=0,
        admissions=cache.admissions,
        evictions=cache.evictions,
        deferred_evictions=0,
        pending_released=0,
        revived=0,
        max_borrowed_pages=0,
        short_hit_rate=class_hits["short"] / class_pages["short"] if class_pages["short"] else 0.0,
        scan_hit_rate=class_hits["scan"] / class_pages["scan"] if class_pages["scan"] else 0.0,
        # Report reads per class, matching the page cache's counters.
        short_reads=sum(1 for op in build_schedule(workload) if op.kind == "short"),
        scan_reads=sum(1 for op in build_schedule(workload) if op.kind == "scan"),
        bypasses=cache.bypasses,
        final_resident_pages=cache.resident_bytes() // PAGE_SIZE,
        ended_ms=clock,
        transcript=transcript,
        object_cache=cache,
    )


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------
def _outage_text(results: Sequence[RunResult]) -> str:
    ordinals = results[0].params.get("outage_requests") if results else ()
    parts = ", ".join(str(part) for part in (ordinals or ()))
    return f"upstream outage at request{'s' if len(ordinals or ()) > 1 else ''} {parts}" if parts else "no upstream outage"


def render_comparison(results: Sequence[RunResult], workload: Workload) -> str:
    lines = [
        "=" * 116,
        "page-granular vs whole-object reclamation: extra upstream traffic and peak resident memory",
        "=" * 116,
        f"workload: scan {workload.scan_object.page_count} pages in {workload.scan_chunk_pages}-page chunks, "
        f"{workload.short_rounds} short reads of 2 objects after each chunk; hot objects "
        f"{len(workload.hot_objects)}x{workload.hot_objects[0].page_count} pages = "
        f"{sum(obj.page_count for obj in workload.hot_objects) * PAGE_SIZE // 1024} KiB, "
        f"of which {len(_short_page_pairs(workload)) * len(workload.hot_objects)} pages are the short working set; "
        f"cache {results[0].capacity_bytes // 1024} KiB; {_outage_text(results)}",
        "",
        f"{'variant':<26s} {'reads':>5s} {'ok':>3s} {'hit%':>6s} "
        f"{'short%':>7s} {'scan%':>6s} "
        f"{'asked KiB':>10s} {'upstream':>12s} {'extra KiB':>11s} {'extra%':>7s} "
        f"{'reqs':>5s} {'peak KiB':>9s} {'cap KiB':>8s} {'over KiB':>9s} "
        f"{'defer':>6s} {'pend':>5s}",
        "-" * 116,
    ]
    for r in results:
        lines.append(
            f"{r.name:<26s} {r.reads:>5d} {'Y' if r.correctness_ok else 'N':>3s} "
            f"{r.hit_rate * 100:>5.1f}% {r.short_hit_rate * 100:>6.1f}% "
            f"{r.scan_hit_rate * 100:>5.1f}% "
            f"{r.requested_bytes / 1024:>10.1f} {r.upstream_bytes / 1024:>12.1f} "
            f"{r.extra_bytes / 1024:>11.1f} {r.extra_ratio * 100:>6.1f}% "
            f"{r.upstream_requests:>5d} {r.peak_resident_bytes / 1024:>9.1f} "
            f"{r.capacity_bytes / 1024:>8.1f} {r.overshoot_bytes / 1024:>9.1f} "
            f"{r.deferred_evictions:>6d} {r.pending_released:>5d}"
        )
    lines.append("")
    lines.append("column notes: short% / scan% = demand-page hit rate for each access class;")
    lines.append("asked = bytes the readers requested; upstream = payload actually fetched")
    lines.append("(retried attempts contribute no payload); defer = evictions of pinned pages that were postponed;")
    lines.append("pend = postponed evictions carried out once the page was unpinned. over = peak above capacity.")
    lines.append("")
    for r in results:
        lines.append(
            f"  {r.name}: attempts={r.attempts} retries={r.retries} timeouts={r.timeouts}; "
            f"admissions={r.admissions} evictions={r.evictions}"
            + (f" bypasses={r.bypasses}" if r.bypasses else "")
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# lifecycle / residency
# ---------------------------------------------------------------------------
def render_page_lifecycle(run: RunResult, workload: Workload) -> list[str]:
    cache = run.page_cache
    assert cache is not None
    index = cache.index
    scan_spec = workload.scan_object
    scan_base = index.base_page(scan_spec.key)
    scan_end = scan_base + scan_spec.page_count

    entered = {"hot": set(), "scan": set()}
    exited = {"hot": set(), "scan": set()}
    deferred: set[int] = set()
    revived: set[int] = set()
    timeout_lines: list[str] = []
    for event in cache.events:
        bucket = entered if event.kind == "enter" else exited
        if event.kind in ("enter", "exit") and event.segment in bucket:
            bucket[event.segment].update(event.pages)
        elif event.kind == "defer":
            deferred.update(event.pages)
        elif event.kind == "revive":
            revived.update(event.pages)
        elif event.kind == "timeout":
            timeout_lines.append(event.render())

    def split(pages):
        hot = sorted(page for page in pages if page < scan_base)
        scan = sorted(page for page in pages if scan_base <= page < scan_end)
        return hot, scan

    lines = ["pages entering / leaving the page cache", "-" * 116]
    for segment in ("hot", "scan"):
        hot, scan = split(entered[segment])
        if segment == "hot":
            lines.append(f"  entered hot   {format_pages(entered['hot'], 40)}")
        else:
            lines.append(f"  entered scan  {_scan_summary(entered['scan'], scan_base, scan_end)}")
    lines.append(f"  admitted {run.admissions}, evicted {run.evictions}, "
                 f"deferred {run.deferred_evictions}, released-after-unpin {run.pending_released}, "
                 f"revived {run.revived}")
    for segment in ("hot", "scan"):
        if segment == "hot":
            lines.append(f"  left hot      {format_pages(exited['hot'], 20)}")
        else:
            lines.append(f"  left scan     {_scan_summary(exited['scan'], scan_base, scan_end)}")
    if deferred:
        hot_def, scan_def = split(deferred)
        lines.append(f"  deferred pages  hot {format_pages(hot_def, 10)}; "
                     f"scan {_scan_summary(scan_def, scan_base, scan_end)}")
    if revived:
        lines.append(f"  revived pages   {format_pages(revived, 10)} (a read touched them before release)")
    lines.append("  upstream timeouts:")
    for line in timeout_lines:
        lines.append(f"    {line}")
    lines.append("")
    return lines


def _scan_summary(pages, scan_base: int, scan_end: int) -> str:
    pages = sorted(page for page in pages if scan_base <= page < scan_end)
    if not pages:
        return "none"
    low, high = pages[0] - scan_base, pages[-1] - scan_base
    return (
        f"{len(pages)}/{scan_end - scan_base} object pages, "
        f"object pages {low}-{high} "
        f"(g{pages[0]}-g{pages[-1]})"
    )


def render_residency(run: RunResult, workload: Workload) -> list[str]:
    cache = run.page_cache
    assert cache is not None
    index = cache.index
    scan_base = index.base_page(workload.scan_object.key)
    resident = sorted(cache.resident)
    hot_pages = [page for page in resident if page < scan_base]
    scan_pages = [page for page in resident if scan_base <= page]
    lines = [
        "final residency (page cache)",
        "-" * 116,
        f"  {len(resident)}/{cache.capacity_pages} pages = "
        f"{len(hot_pages)} hot + {len(scan_pages)} scan "
        f"({len(resident) * PAGE_SIZE // 1024} KiB)",
    ]
    for spec in workload.hot_objects:
        kept = [page for page in index.object_pages(spec.key) if page in cache.resident]
        lines.append(f"  {spec.key}: {len(kept)}/{spec.page_count} pages  {format_pages(kept)}")
    lines.append(f"  scan: {_scan_summary(scan_pages, scan_base, scan_base + workload.scan_object.page_count)}")
    lines.append(f"  peak {run.peak_resident_bytes // 1024} KiB vs capacity {run.capacity_bytes // 1024} KiB "
                 f"(overshoot {run.overshoot_bytes // 1024} KiB); "
                 f"at the peak {run.peak_pinned_pages} pages were pinned by in-flight reads, "
                 f"{run.peak_pending_pages} of them deferred eviction targets; "
                 f"largest single-read borrow {run.max_borrowed_pages} pages / cap "
                 f"{cache.borrow_cap_pages}")
    lines.append("")
    return lines


def render_object_summary(run: RunResult, workload: Workload) -> list[str]:
    cache = run.object_cache
    assert cache is not None
    if run.peak_resident_bytes:
        peak_text = (
            f"  peak {cache.peak_resident_bytes() // 1024} KiB of {cache.capacity_bytes // 1024} KiB capacity; "
            f"no overshoot because whole objects are reclaimed, not pinned"
        )
    else:
        peak_text = (
            f"  peak 0 KiB of {cache.capacity_bytes // 1024} KiB capacity: no hot object fits "
            f"whole, so every read is a ranged bypass and nothing is cached"
        )
    lines = [
        "whole-object cache counterpart",
        "-" * 116,
        f"  resident objects: {cache.resident_objects()} "
        f"({cache.resident_bytes() // PAGE_SIZE} pages, {cache.resident_bytes() // 1024} KiB)",
        f"  admissions {cache.admissions} (whole objects), evictions {cache.evictions}, "
        f"ranged bypasses {cache.bypasses}",
        peak_text,
        f"  demand hit rate {run.hit_rate * 100:.1f}%, upstream {run.upstream_bytes // 1024} KiB "
        f"for {run.requested_bytes // 1024} KiB requested",
        "",
    ]
    return lines


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacity-pages", type=int, default=24)
    parser.add_argument("--scan-reserve-pages", type=int, default=8)
    parser.add_argument("--borrow-cap-pages", type=int, default=16)
    parser.add_argument("--prefetch-radius", type=int, default=2)
    parser.add_argument("--scan-prefetch-pages", type=int, default=8)
    parser.add_argument("--outage-requests", type=str, default="7,10")
    parser.add_argument("--transcript", action="store_true", help="per-read page movement")
    parser.add_argument("--json", action="store_true", help="machine-readable results")
    args = parser.parse_args(argv)

    workload = default_workload()
    outage = tuple(int(part) for part in args.outage_requests.split(",") if part.strip())
    base = dict(
        capacity_pages=args.capacity_pages,
        scan_reserve_pages=args.scan_reserve_pages,
        prefetch_radius=args.prefetch_radius,
        scan_prefetch_pages=args.scan_prefetch_pages,
        borrow_cap_pages=args.borrow_cap_pages,
        outage_requests=outage,
    )
    page = run_page_cache(workload, name="page: hot+scan LRU", **base)
    flat = run_page_cache(workload, name="page: no scan reserve", **dict(base, protect_hot=False))
    no_prefetch = run_page_cache(
        workload, name="page: no prefetch",
        **dict(base, prefetch_radius=0, scan_prefetch_pages=0),
    )
    obj = run_object_cache(
        workload,
        capacity_bytes=args.capacity_pages * PAGE_SIZE,
        outage_requests=outage,
        name="object: whole-object LRU",
    )
    results = [page, flat, no_prefetch, obj]

    if args.json:
        print(json.dumps({r.name: r.as_dict() for r in results}, indent=2))
        return 0

    print(render_comparison(results, workload))
    if args.transcript:
        print("per-read page movement (page cache)")
        print("-" * 116)
        for line in page.transcript:
            print(line)
        print()
    for line in render_page_lifecycle(page, workload):
        print(line)
    for line in render_residency(page, workload):
        print(line)
    for line in render_object_summary(obj, workload):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
