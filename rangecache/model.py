"""Object layout and the page index shared by every cache implementation.

Logical data is a set of named objects laid out back to back on a device.  Every
object is cut into fixed-size *pages*; a global page id is unique on the device.
All caching below the object level operates on global page ids, and the page
index is the only component that knows how a byte range maps onto them.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, Iterator, Sequence

PAGE_SIZE = 4096


@dataclass(frozen=True)
class ObjectSpec:
    key: str
    page_count: int

    def __post_init__(self) -> None:
        if self.page_count <= 0:
            raise ValueError(f"object {self.key!r} must have at least one page")

    @property
    def size_bytes(self) -> int:
        return self.page_count * PAGE_SIZE


@dataclass(frozen=True)
class PageRef:
    """Where a global page lives inside an object."""

    object_key: str
    object_page: int
    page_id: int
    offset: int  # byte offset of the page inside the object


class PageIndex:
    """Maps objects and byte ranges to global page ids and back.

    Objects are packed one after another, so each object owns a contiguous run
    of page ids.  Ranges are clipped to the object's extent.
    """

    def __init__(self, objects: Sequence[ObjectSpec]) -> None:
        keys = [obj.key for obj in objects]
        if not keys:
            raise ValueError("at least one object is required")
        if len(set(keys)) != len(keys):
            raise ValueError("object keys must be unique")
        self._objects: dict[str, ObjectSpec] = {}
        self._base: dict[str, int] = {}
        self._refs: list[PageRef] = []
        next_page = 0
        for spec in objects:
            self._objects[spec.key] = spec
            self._base[spec.key] = next_page
            for index in range(spec.page_count):
                self._refs.append(
                    PageRef(spec.key, index, next_page + index, index * PAGE_SIZE)
                )
            next_page += spec.page_count
        self.total_pages = next_page

    # -- forward lookups -------------------------------------------------
    def objects(self) -> Sequence[ObjectSpec]:
        return tuple(self._objects.values())

    def object_spec(self, key: str) -> ObjectSpec:
        try:
            return self._objects[key]
        except KeyError:
            raise KeyError(f"unknown object {key!r}") from None

    def base_page(self, key: str) -> int:
        return self._base[self.object_spec(key).key]

    def page_ids_for_range(self, key: str, offset: int, length: int) -> list[int]:
        """Return every page id covering ``[offset, offset + length)``.

        ``offset``/``length`` are clipped to the object.  A zero-length or
        entirely out-of-bounds request yields an empty list.
        """
        spec = self.object_spec(key)
        if length <= 0 or offset >= spec.size_bytes:
            return []
        if offset < 0:
            offset = 0
        end = min(offset + length, spec.size_bytes)
        first = offset // PAGE_SIZE
        last = (end - 1) // PAGE_SIZE
        base = self._base[key]
        return list(range(base + first, base + last + 1))

    def object_page_count(self, key: str, offset: int, length: int) -> int:
        return len(self.page_ids_for_range(key, offset, length))

    # -- reverse lookups -------------------------------------------------
    def ref(self, page_id: int) -> PageRef:
        if page_id < 0 or page_id >= self.total_pages:
            raise IndexError(f"page id {page_id} outside [0, {self.total_pages})")
        return self._refs[page_id]

    def object_of(self, page_id: int) -> str:
        return self._refs[page_id].object_key

    def object_pages(self, key: str) -> list[int]:
        base = self._base[key]
        return list(range(base, base + self._objects[key].page_count))

    def find_pages(self, predicate) -> Iterable[int]:
        return (ref.page_id for ref in self._refs if predicate(ref))

    def validate(self) -> None:
        assert len(self._refs) == self.total_pages
        for page_id, ref in enumerate(self._refs):
            spec = self._objects[ref.object_key]
            assert ref.page_id == page_id
            assert 0 <= ref.object_page < spec.page_count
            assert self._base[ref.object_key] + ref.object_page == page_id
            assert ref.offset == ref.object_page * PAGE_SIZE


# -- deterministic object contents -------------------------------------

_CONTENT_CACHE: dict[int, bytes] = {}


def page_content(page_id: int) -> bytes:
    """Synthetic, deterministic page payload (the "upstream" data).

    Contents are generated once and reused; the cache counts ``len(payload)``
    for every resident page, so sharing the immutable payload with the
    simulated device does not hide any cache memory.
    """
    data = _CONTENT_CACHE.get(page_id)
    if data is not None:
        return data
    seed = f"rangecache:{page_id}".encode("ascii")
    out = bytearray()
    counter = 0
    while len(out) < PAGE_SIZE:
        out.extend(hashlib.blake2b(f"{seed}:{counter}".encode("ascii"), digest_size=64).digest())
        counter += 1
    data = bytes(out[:PAGE_SIZE])
    _CONTENT_CACHE[page_id] = data
    return data


def reset_content_cache() -> None:
    _CONTENT_CACHE.clear()


class Device:
    """Object store plus page index; upstream reads are served from here."""

    def __init__(self, objects: Sequence[ObjectSpec]) -> None:
        self.index = PageIndex(objects)

    def page_ids(self, key: str, offset: int, length: int) -> list[int]:
        return self.index.page_ids_for_range(key, offset, length)

    def read_page(self, page_id: int) -> bytes:
        return page_content(page_id)

    def read_bytes(self, key: str, offset: int, length: int) -> bytes:
        spec = self.index.object_spec(key)
        if length <= 0 or offset >= spec.size_bytes:
            return b""
        offset = max(0, offset)
        end = min(offset + length, spec.size_bytes)
        out = bytearray()
        for page_id in self.index.page_ids_for_range(key, offset, length):
            page_start = self.index.ref(page_id).offset
            lo = max(offset - page_start, 0)
            hi = min(end - page_start, PAGE_SIZE)
            out.extend(page_content(page_id)[lo:hi])
        return bytes(out)

    def object_bytes(self, key: str) -> bytes:
        spec = self.index.object_spec(key)
        return self.read_bytes(key, 0, spec.size_bytes)

    def page_range(self, key: str, start_page: int, end_page: int) -> Iterator[int]:
        base = self.index.base_page(key)
        spec = self.index.object_spec(key)
        for index in range(max(0, start_page), min(end_page, spec.page_count)):
            yield base + index
