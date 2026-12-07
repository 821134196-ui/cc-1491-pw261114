# rangecache

A page-granular range cache in front of a deliberately slow upstream, plus a
whole-object cache used as the comparison baseline. Python standard library
only.

## Layout

| module | role |
| --- | --- |
| `rangecache/model.py` | `ObjectSpec`, `PageIndex`, `Device` — the only place that maps a byte range onto global page ids. Objects are packed contiguously. |
| `rangecache/upstream.py` | `SlowUpstream` — virtual clock, per-request and per-page latency, retries with backoff, time-window and request-ordinal outages. |
| `rangecache/cache.py` | `PageCache` — LRU with HOT/SCAN segments, prefetch, pinning, borrow cap, deferred eviction. |
| `rangecache/object_cache.py` | `ObjectCache` — whole-object LRU baseline; objects larger than the cache are read in ranged bypass mode. |
| `rangecache/cli.py` | Workload, runners, metrics and the rendered report. |

## Cache rules

* **Access classification.** A read touching more than two pages — or a read
  that continues sequentially after a scan chunk — is a *scan*; everything else
  is *short*.
* **Prefetch.** Short reads fetch up to `prefetch_radius` pages on each side.
  Scan reads fetch ahead `scan_prefetch_pages`. Prefetch never exceeds the
  read's remaining borrow budget.
* **Scan reserve.** Scan pages live in a segment capped at
  `scan_reserve_pages`; hot pages get the rest. A scan can only evict scan
  pages, so it cannot push the short-range working set out.
* **Pinning / deferred eviction.** Pages in the current borrow slice are
  pinned while the payload is assembled. If LRU selects a pinned page as the
  victim it is marked *pending* and freed when the pin drops; residency may
  overshoot capacity, and the peak records how many pages were pinned and
  pending at that moment.
* **Borrow cap.** One read holds at most `borrow_cap_pages` resident slots;
  longer ranges are sliced and each slice unpins before the next borrows.
  `borrow_cap_pages` must leave at least one slot free for the cap to mean
  anything: peak residency is bounded by `capacity + borrow_cap`, not by
  `capacity`.
* **Revival.** A pending page touched by a new read before release has its
  deferred eviction cancelled.

## Run

```bash
python3 -m rangecache.cli                       # comparison + lifecycle + residency
python3 -m rangecache.cli --transcript          # per-read page movement
python3 -m rangecache.cli --json                # machine-readable
python3 -m rangecache.cli --capacity-pages 16 --scan-reserve-pages 6 \
                          --borrow-cap-pages 8 --outage-requests 5
python3 -m unittest discover -s tests -v
```

## Default experiment

One 160-page scan (13 chunks of 12 pages) interleaved with 196 short reads
over two 20-page hot objects; cache 96 KiB (24 pages), scan reserve 8 pages,
borrow cap 16 pages; upstream requests 7 and 10 time out once and succeed on
retry.

```
variant                    reads  ok   hit%  short%  scan%  asked KiB     upstream   extra KiB  ...  peak KiB  over KiB  defer  pend
page: hot+scan LRU           209   Y  83.7%   98.5%  59.0%     1668.0        692.0      -976.0  ...     136.0      40.0     13    13
page: no scan reserve        209   Y  75.1%   84.7%  59.0%     1668.0       1148.0      -520.0  ...      96.0       0.0      0     0
page: no prefetch            209   Y  60.9%   97.3%   0.0%     1668.0        652.0     -1016.0  ...      76.0       0.0     13    13
object: whole-object LRU     209   Y  31.1%   34.9%   0.0%     1668.0      11104.0     +9436.0  ...      80.0       0.0      0     0
```

Reading the table:

* The whole-object baseline moves **16x** the upstream bytes for the same
  requested data (11,104 vs 692 KiB): every short-read miss pulls a full
  80 KiB object, and the 160-page scan does not fit at all, so it bypasses
  page by page.
* The scan reserve lifts the short-read hit rate from 84.7% to 98.5% and cuts
  requests from 64 to 19.
* The page cache's peak is 136 KiB vs the 96 KiB capacity — the 40 KiB
  overshoot is entirely pages pinned by the in-flight read (12 pinned, 1
  already marked for eviction). That is the cost of never freeing a page
  under a reader; the whole-object cache cannot overshoot because it only
  reclaims whole objects at read boundaries.
* Prefetch trades a few extra admissions for hit rate and can reduce total
  upstream bytes when neighbouring pages are reused (extra% is negative).
* `__pycache__` is git-ignored.