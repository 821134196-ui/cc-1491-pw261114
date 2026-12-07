"""Range cache package: page index, slow upstream, page/object caches, sim."""

from .cache import CacheEvent, PageCache, RangeStats, ReadResult
from .model import PAGE_SIZE, Device, ObjectSpec, PageIndex, PageRef
from .object_cache import ObjectCache, ObjectReadResult
from .upstream import OutageWindow, SlowUpstream, UpstreamTimeout, UpstreamUnavailable

__all__ = [
    "PAGE_SIZE",
    "PageIndex",
    "PageRef",
    "ObjectSpec",
    "Device",
    "SlowUpstream",
    "OutageWindow",
    "UpstreamTimeout",
    "UpstreamUnavailable",
    "PageCache",
    "RangeStats",
    "ReadResult",
    "CacheEvent",
    "ObjectCache",
    "ObjectReadResult",
]
