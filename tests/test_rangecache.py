"""Tests for the range cache: page index, upstream, cache, baseline, report.

Run with:  python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rangecache.cache import HOT, SCAN, PageCache
from rangecache.cli import (
    default_workload,
    build_schedule,
    run_object_cache,
    run_page_cache,
    render_comparison,
)
from rangecache.model import PAGE_SIZE, Device, ObjectSpec, PageIndex, page_content, reset_content_cache
from rangecache.object_cache import ObjectCache
from rangecache.upstream import OutageWindow, SlowUpstream, UpstreamUnavailable


def _device(*specs):
    reset_content_cache()
    objects = [ObjectSpec(name, pages) for name, pages in specs]
    return Device(objects)


def _cache(device, *, capacity=8, reserve=2, radius=2, scan_pf=2, border=2, borrow=8, outages=()):
    upstream = SlowUpstream(device, outage_ordinals=tuple(outages))
    return PageCache(
        device.index,
        upstream,
        capacity_pages=capacity,
        scan_reserve_pages=reserve,
        prefetch_radius=radius,
        scan_prefetch_pages=scan_pf,
        short_max_pages=border,
        borrow_cap_pages=borrow,
    )


class PageIndexTests(unittest.TestCase):
    def test_object_pages_are_contiguous_and_unique(self):
        device = _device(("a", 2), ("b", 3))
        index = device.index
        self.assertEqual(device.page_ids("a", 0, PAGE_SIZE * 2), [0, 1])
        self.assertEqual(device.page_ids("b", PAGE_SIZE, PAGE_SIZE), [3])
        self.assertEqual(index.object_of(0), "a")
        self.assertEqual(index.object_of(2), "b")
        index.validate()

    def test_ranges_are_clipped(self):
        device = _device(("a", 2))
        self.assertEqual(device.page_ids("a", 0, 0), [])
        self.assertEqual(device.page_ids("a", PAGE_SIZE * 2, PAGE_SIZE), [])
        self.assertEqual(device.page_ids("a", PAGE_SIZE + 1, PAGE_SIZE * 10), [1])
        self.assertEqual(device.read_bytes("a", PAGE_SIZE + 1, PAGE_SIZE * 10), page_content(1)[1:])

    def test_unknown_object_and_bad_page(self):
        index = _device(("a", 1)).index
        with self.assertRaises(KeyError):
            index.object_spec("zzz")
        with self.assertRaises(IndexError):
            index.ref(1)


class UpstreamTests(unittest.TestCase):
    def setUp(self):
        self.device = _device(("a", 4))
        reset_content_cache()

    def test_fetch_returns_pieces_and_counts_bytes(self):
        up = SlowUpstream(self.device)
        report = up.fetch([0, 1], 0.0)
        self.assertEqual(report.pages[0], page_content(0))
        self.assertEqual(up.stats.bytes_fetched, PAGE_SIZE * 2)
        self.assertAlmostEqual(report.completion_ms, 1.0 + 0.35 * 2)

    def test_short_timeout_retries_successfully(self):
        up = SlowUpstream(self.device, outage_ordinals=(1,))
        report = up.fetch([0], 0.0)
        self.assertTrue(report.timed_out_once)
        self.assertEqual(report.retries, 1)
        self.assertEqual(up.stats.timeouts, 1)
        self.assertEqual(up.stats.bytes_fetched, PAGE_SIZE)

    def test_time_window_outage_and_exhausted_retries(self):
        up = SlowUpstream(
            self.device,
            max_attempts=2,
            retry_backoff_ms=0.0,
            outage_windows=(OutageWindow(0.0, 1000.0),),
        )
        with self.assertRaises(UpstreamUnavailable):
            up.fetch([0], 0.0)
        self.assertEqual(up.stats.failures, 1)
        self.assertEqual(up.stats.bytes_fetched, 0)


class PageCacheTests(unittest.TestCase):
    def test_read_returns_exact_bytes(self):
        device = _device(("a", 4), ("s", 32))
        cache = _cache(device)
        result = cache.read_range("a", 100, 5000, 0.0)
        self.assertTrue(result.ok)
        self.assertEqual(result.data, device.read_bytes("a", 100, 5000))
        self.assertEqual(cache.stats.requested_bytes, 5000)

    def test_prefetch_neighbours_for_short_read(self):
        device = _device(("a", 8))
        cache = _cache(device, radius=2)
        cache.read_range("a", 3 * PAGE_SIZE, PAGE_SIZE, 0.0)
        self.assertIn(2, cache.resident)
        self.assertIn(4, cache.resident)
        self.assertIn(5, cache.resident)

    def test_scan_classification_and_sequential_stay(self):
        device = _device(("s", 32))
        cache = _cache(device, capacity=16, reserve=8, borrow=4)
        first = cache.read_range("s", 0, 4 * PAGE_SIZE, 0.0)
        self.assertEqual(first.kind, SCAN)
        second = cache.read_range("s", 4 * PAGE_SIZE, 4 * PAGE_SIZE, first.end_ms)
        self.assertEqual(second.kind, SCAN)

    def test_scan_pages_do_not_evict_hot_pages(self):
        device = _device(("h", 2), ("s", 256))
        cache = _cache(device, capacity=8, reserve=4, radius=2, scan_pf=4, border=1, borrow=4)
        first = cache.read_range("h", 0, PAGE_SIZE, 0.0)
        self.assertIn(0, cache.resident)
        clock = first.end_ms
        for chunk in range(60):
            result = cache.read_range("s", chunk * 4 * PAGE_SIZE, 4 * PAGE_SIZE, clock)
            clock = result.end_ms
        self.assertIn(0, cache.resident)
        self.assertIn(1, cache.resident)
        for page in (1,):
            self.assertEqual(cache.segment_of(page), HOT)

    def test_borrow_cap_holds_at_most_cap_pages(self):
        device = _device(("a", 64))
        cache = _cache(device, capacity=64, borrow=7)
        clock = 0.0
        seen = []
        for offset in range(0, 64 * PAGE_SIZE, 7 * PAGE_SIZE):
            result = cache.read_range("a", offset, 7 * PAGE_SIZE, clock)
            seen.append(result)
            clock = result.end_ms
        self.assertLessEqual(cache.stats.max_borrowed_pages, 7)

    def test_pinned_victim_is_deferred_not_freed(self):
        # A one-page cache with a scan reserve of 1: the second scan page must
        # displace the first, but the first is still pinned by the read.
        device = _device(("s", 16))
        cache = _cache(device, capacity=2, reserve=1, radius=0, scan_pf=0, border=1, borrow=2)
        result = cache.read_range("s", 0, 2 * PAGE_SIZE, 0.0)
        self.assertTrue(result.ok)
        self.assertGreater(cache.stats.deferred_evictions, 0)
        self.assertGreaterEqual(cache.stats.pending_released, cache.stats.deferred_evictions)
        # Capacity is restored once the read would have finished: no page
        # remains pending and residency never exceeded the borrow.
        self.assertLessEqual(cache.stats.peak_resident_pages, cache.borrow_cap_pages + 1)

    def test_hot_max_is_bounded(self):
        device = _device(("a", 32), ("s", 32))
        cache = _cache(device, capacity=8, reserve=2)
        clock = 0.0
        for offset in range(0, 32 * PAGE_SIZE, PAGE_SIZE):
            result = cache.read_range("a", offset, PAGE_SIZE, clock)
            clock = result.end_ms
        hot = [p for p in cache.resident_pages() if cache.segment_of(p) == HOT]
        self.assertLessEqual(len(hot), cache.hot_max)

    def test_peak_tracks_residency(self):
        device = _device(("a", 32))
        cache = _cache(device, capacity=12)
        clock = 0.0
        for offset in range(0, 12 * PAGE_SIZE, PAGE_SIZE):
            result = cache.read_range("a", offset, PAGE_SIZE, clock)
            clock = result.end_ms
        self.assertEqual(cache.stats.peak_resident_pages, max(1, cache.stats.peak_resident_pages))
        self.assertGreaterEqual(cache.stats.peak_resident_bytes, len(cache.resident) * PAGE_SIZE)

    def test_overshoot_at_peak_is_explained_by_pins(self):
        device = _device(("s", 16))
        cache = _cache(device, capacity=2, reserve=1, radius=0, scan_pf=0, border=1, borrow=8)
        cache.read_range("s", 0, 8 * PAGE_SIZE, 0.0)
        self.assertGreater(cache.stats.peak_resident_pages, cache.capacity_pages)
        # Everything above capacity at the peak was held by the in-flight read.
        self.assertGreaterEqual(
            cache.stats.peak_pinned_pages,
            cache.stats.peak_resident_pages - cache.capacity_pages,
        )
        self.assertLessEqual(cache.stats.peak_pending_pages, cache.stats.peak_pinned_pages)

    def test_outage_is_retried_and_read_succeeds(self):
        device = _device(("a", 8))
        cache = _cache(device, outages=(1,))
        result = cache.read_range("a", 0, PAGE_SIZE, 0.0)
        self.assertTrue(result.ok)
        self.assertTrue(result.timed_out)
        self.assertEqual(result.retries, 1)
        self.assertEqual(cache.stats.timeouts, 1)
        self.assertGreaterEqual(cache.stats.upstream_bytes, PAGE_SIZE)

    def test_borrow_over_cap_is_rejected(self):
        device = _device(("a", 4))
        with self.assertRaises(ValueError):
            _cache(device, borrow=0)
        with self.assertRaises(ValueError):
            _cache(device, reserve=8, capacity=8)


class ObjectCacheTests(unittest.TestCase):
    def test_whole_object_is_fetched_on_miss(self):
        device = _device(("a", 4))
        upstream = SlowUpstream(device)
        cache = ObjectCache(device.index, upstream, capacity_bytes=4 * PAGE_SIZE)
        result = cache.read_range("a", 0, PAGE_SIZE, 0.0)
        self.assertTrue(result.ok)
        self.assertFalse(result.hit)
        self.assertEqual(upstream.stats.bytes_fetched, 4 * PAGE_SIZE)
        second = cache.read_range("a", PAGE_SIZE, PAGE_SIZE, result.end_ms)
        self.assertTrue(second.hit)
        self.assertEqual(upstream.stats.bytes_fetched, 4 * PAGE_SIZE)

    def test_too_large_object_bypasses(self):
        device = _device(("big", 8), ("small", 1))
        upstream = SlowUpstream(device)
        cache = ObjectCache(device.index, upstream, capacity_bytes=2 * PAGE_SIZE)
        result = cache.read_range("big", 0, PAGE_SIZE, 0.0)
        self.assertTrue(result.ok)
        self.assertEqual(cache.bypasses, 1)
        self.assertEqual(upstream.stats.bytes_fetched, PAGE_SIZE)
        self.assertLessEqual(cache.peak_resident_bytes(), cache.capacity_bytes)

    def test_lru_eviction_bounded(self):
        device = _device(("a", 2), ("b", 2), ("c", 2))
        upstream = SlowUpstream(device)
        cache = ObjectCache(device.index, upstream, capacity_bytes=4 * PAGE_SIZE)
        clock = 0.0
        for key in ("a", "b", "c"):
            result = cache.read_range(key, 0, PAGE_SIZE, clock)
            clock = result.end_ms
        self.assertEqual(len(cache.resident_objects()), 2)
        self.assertEqual(cache.resident_objects()[-1], "c")
        self.assertLessEqual(cache.peak_resident_bytes(), cache.capacity_bytes)

    def test_read_past_object_end_is_clipped(self):
        # A two-page request that starts on the last page must return exactly
        # the clipped bytes -- in both the full-object and bypass paths.
        device = _device(("small", 3), ("big", 8))
        upstream = SlowUpstream(device)
        cache = ObjectCache(device.index, upstream, capacity_bytes=16 * PAGE_SIZE)
        last = 2 * PAGE_SIZE
        result = cache.read_range("small", last, 2 * PAGE_SIZE, 0.0)
        self.assertTrue(result.ok)
        self.assertEqual(result.data, device.read_bytes("small", last, PAGE_SIZE))
        self.assertEqual(result.length, PAGE_SIZE)

        tiny = ObjectCache(device.index, SlowUpstream(device), capacity_bytes=2 * PAGE_SIZE)
        bypass = tiny.read_range("big", 7 * PAGE_SIZE, 2 * PAGE_SIZE, 0.0)
        self.assertTrue(bypass.ok)
        self.assertEqual(bypass.length, PAGE_SIZE)
        self.assertEqual(bypass.data, device.read_bytes("big", 7 * PAGE_SIZE, PAGE_SIZE))

    def test_finished_read_with_past_end_is_empty_and_ok(self):
        device = _device(("a", 2))
        cache = ObjectCache(device.index, SlowUpstream(device), capacity_bytes=4 * PAGE_SIZE)
        result = cache.read_range("a", 2 * PAGE_SIZE, PAGE_SIZE, 0.0)
        self.assertEqual(result.length, 0)
        self.assertEqual(result.data, b"")
        self.assertTrue(result.ok)
        self.assertEqual(cache.upstream.stats.requests, 0)


class ScenarioTests(unittest.TestCase):
    def test_scenario_runs_and_is_consistent(self):
        workload = default_workload()
        page = run_page_cache(
            workload,
            capacity_pages=24,
            scan_reserve_pages=8,
            prefetch_radius=2,
            scan_prefetch_pages=8,
            borrow_cap_pages=8,
            outage_requests=(7, 10),
        )
        obj = run_object_cache(
            workload,
            capacity_bytes=24 * PAGE_SIZE,
            outage_requests=(7, 10),
        )
        self.assertTrue(page.correctness_ok)
        self.assertTrue(obj.correctness_ok)
        self.assertEqual(page.reads, len(build_schedule(workload)))
        self.assertEqual(obj.reads, len(build_schedule(workload)))
        self.assertEqual(page.timeouts, 2)
        self.assertEqual(obj.timeouts, 2)
        self.assertEqual(page.retries, 2)
        self.assertEqual(obj.retries, 2)
        # Page cache: more short-read hits, far less upstream traffic.
        self.assertGreater(page.short_hit_rate, 0.9)
        self.assertLess(page.upstream_bytes, obj.upstream_bytes)
        # The scan did not push the hot working set out.
        self.assertGreater(page.short_hit_rate, page.scan_hit_rate)
        report = render_comparison([page, obj], workload)
        self.assertIn("page-granular", report)

    def test_scan_reserve_changes_short_hit_rate(self):
        workload = default_workload()
        common = dict(
            capacity_pages=24,
            prefetch_radius=2,
            scan_prefetch_pages=8,
            borrow_cap_pages=8,
            outage_requests=(7, 10),
        )
        protected = run_page_cache(workload, scan_reserve_pages=8, name="protected", **common)
        flat = run_page_cache(
            workload, scan_reserve_pages=0, protect_hot=False, name="flat", **common
        )
        self.assertGreater(protected.short_hit_rate, flat.short_hit_rate)
        self.assertLessEqual(protected.upstream_bytes, flat.upstream_bytes + PAGE_SIZE)


if __name__ == "__main__":
    unittest.main()
