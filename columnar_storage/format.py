"""On-disk format: header, page payloads, JSON footer with zone maps.

Layout::

    [magic "COL1"] [page payload ...] [footer JSON] [footer_len u64] ["COL1"]

Each column of each row group is split into pages.  Every page payload is
``[null bitmap (optional)] [encoded non-null values]`` and is described in
the footer by offset/length/CRC32/encoding plus a zone map
(min/max/null_count/distinct_count, and the exact value set when it is
small).  Because all pruning metadata lives in the footer, a reader can
decide to skip a page *before reading a single byte of it* — that is the
whole point of predicate pushdown.
"""
from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from . import encodings

MAGIC = b"COL1"
SMALL_VALUE_SET_LIMIT = 32


@dataclass
class ZoneMap:
    """Pruning statistics for one page (or aggregated over a row group)."""
    min_value: Any = None
    max_value: Any = None
    null_count: int = 0
    value_count: int = 0          # non-null values
    distinct_count: int = 0
    small_values: Optional[List[Any]] = None  # exact set iff distinct <= limit

    def to_list(self) -> list:
        # compact footer form: [min, max, nulls, values, distinct, small]
        return [self.min_value, self.max_value, self.null_count,
                self.value_count, self.distinct_count, self.small_values]

    @classmethod
    def from_list(cls, d: list) -> "ZoneMap":
        return cls(d[0], d[1], d[2], d[3], d[4], d[5])


def compute_zone_map(values: Sequence[Any]) -> ZoneMap:
    non_null = [v for v in values if v is not None]
    zm = ZoneMap(null_count=len(values) - len(non_null),
                 value_count=len(non_null))
    if non_null:
        zm.min_value = min(non_null)
        zm.max_value = max(non_null)
        distinct = set(non_null)
        zm.distinct_count = len(distinct)
        if len(distinct) <= SMALL_VALUE_SET_LIMIT:
            zm.small_values = sorted(distinct)
    return zm


def merge_zone_maps(zones: Sequence[ZoneMap]) -> ZoneMap:
    out = ZoneMap()
    mins = [z.min_value for z in zones if z.min_value is not None]
    maxs = [z.max_value for z in zones if z.max_value is not None]
    out.min_value = min(mins) if mins else None
    out.max_value = max(maxs) if maxs else None
    out.null_count = sum(z.null_count for z in zones)
    out.value_count = sum(z.value_count for z in zones)
    # distinct counts cannot be merged exactly without the sets; keep the
    # exact set only when every page carried one and the union stays small.
    if zones and all(z.small_values is not None for z in zones):
        union = set()
        for z in zones:
            union.update(z.small_values)
        out.distinct_count = len(union)
        if len(union) <= SMALL_VALUE_SET_LIMIT:
            out.small_values = sorted(union)
    else:
        out.distinct_count = max((z.distinct_count for z in zones), default=0)
    return out


def pack_null_bitmap(values: Sequence[Any]) -> bytes:
    """One bit per row: 1 = null."""
    out = bytearray((len(values) + 7) // 8)
    for i, v in enumerate(values):
        if v is None:
            out[i // 8] |= 1 << (i % 8)
    return bytes(out)


def unpack_null_bitmap(buf: bytes, count: int) -> List[bool]:
    return [bool(buf[i // 8] >> (i % 8) & 1) for i in range(count)]


@dataclass
class PageMeta:
    offset: int
    length: int
    crc32: int
    encoding: str
    num_rows: int
    num_values: int               # non-null values in the payload
    has_nulls: bool
    zone: ZoneMap

    def to_list(self) -> list:
        return [self.offset, self.length, self.crc32,
                encodings.ENCODINGS.index(self.encoding), self.num_rows,
                self.num_values, int(self.has_nulls), self.zone.to_list()]

    @classmethod
    def from_list(cls, d: list) -> "PageMeta":
        return cls(d[0], d[1], d[2], encodings.ENCODINGS[d[3]], d[4], d[5],
                   bool(d[6]), ZoneMap.from_list(d[7]))


@dataclass
class ColumnChunkMeta:
    name: str
    dtype: str
    pages: List[PageMeta] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return sum(p.length for p in self.pages)

    @property
    def zone(self) -> ZoneMap:
        return merge_zone_maps([p.zone for p in self.pages])

    def to_list(self) -> list:
        return [self.name, self.dtype, [p.to_list() for p in self.pages]]

    @classmethod
    def from_list(cls, d: list) -> "ColumnChunkMeta":
        return cls(d[0], d[1], [PageMeta.from_list(p) for p in d[2]])


@dataclass
class RowGroupMeta:
    num_rows: int
    columns: Dict[str, ColumnChunkMeta] = field(default_factory=dict)

    def to_list(self) -> list:
        return [self.num_rows,
                [c.to_list() for c in self.columns.values()]]

    @classmethod
    def from_list(cls, d: list) -> "RowGroupMeta":
        cols = [ColumnChunkMeta.from_list(c) for c in d[1]]
        return cls(d[0], {c.name: c for c in cols})


@dataclass
class FileMeta:
    schema: Dict[str, str]        # column name -> dtype, insertion ordered
    num_rows: int
    row_groups: List[RowGroupMeta] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"s": self.schema, "n": self.num_rows,
                "rg": [rg.to_list() for rg in self.row_groups]}

    @classmethod
    def from_dict(cls, d: dict) -> "FileMeta":
        return cls(d["s"], d["n"],
                   [RowGroupMeta.from_list(rg) for rg in d["rg"]])


class CorruptFileError(Exception):
    """Raised when magic bytes, footer, or a page CRC do not check out."""


def encode_page(values: Sequence[Any], dtype: str,
                encoding: Optional[str] = None) -> tuple:
    """Return (payload_bytes, encoding_used, zone_map)."""
    zone = compute_zone_map(values)
    non_null = [v for v in values if v is not None]
    enc = encoding or encodings.choose_encoding(non_null, dtype)
    payload = encodings.encode(non_null, dtype, enc)
    if zone.null_count:
        payload = pack_null_bitmap(values) + payload
    return payload, enc, zone


def decode_page(payload: bytes, meta: PageMeta, dtype: str) -> List[Any]:
    if zlib.crc32(payload) & 0xFFFFFFFF != meta.crc32:
        raise CorruptFileError(
            f"CRC32 mismatch on page at offset {meta.offset} "
            f"(encoding={meta.encoding}, rows={meta.num_rows})")
    if meta.has_nulls:
        bitmap_len = (meta.num_rows + 7) // 8
        is_null = unpack_null_bitmap(payload[:bitmap_len], meta.num_rows)
        values = encodings.decode(payload[bitmap_len:], dtype,
                                  meta.encoding, meta.num_values)
        out: List[Any] = []
        it = iter(values)
        for flag in is_null:
            out.append(None if flag else next(it))
        return out
    return encodings.decode(payload, dtype, meta.encoding, meta.num_values)


def write_file(path: str, schema: Dict[str, str],
               columns: Dict[str, Sequence[Any]],
               row_group_size: int = 50_000,
               page_size: int = 8_192,
               forced_encoding: Optional[str] = None) -> FileMeta:
    """Write a columnar file. ``columns`` maps name -> full column values."""
    lengths = {len(v) for v in columns.values()}
    if len(lengths) != 1:
        raise ValueError("all columns must have the same length")
    num_rows = lengths.pop() if lengths else 0
    for name, dtype in schema.items():
        if dtype not in encodings.TYPES:
            raise ValueError(f"unknown dtype {dtype!r} for column {name!r}")
        if name not in columns:
            raise ValueError(f"missing column {name!r}")

    meta = FileMeta(schema=dict(schema), num_rows=num_rows)
    payloads: List[bytes] = []
    offset = len(MAGIC)

    for rg_start in range(0, num_rows, row_group_size) or [0]:
        rg_end = min(rg_start + row_group_size, num_rows)
        rg = RowGroupMeta(num_rows=rg_end - rg_start)
        for name, dtype in schema.items():
            chunk = ColumnChunkMeta(name=name, dtype=dtype)
            col = columns[name]
            for p_start in range(rg_start, rg_end, page_size):
                page_values = list(col[p_start:min(p_start + page_size, rg_end)])
                payload, enc, zone = encode_page(page_values, dtype,
                                                 forced_encoding)
                chunk.pages.append(PageMeta(
                    offset=offset, length=len(payload),
                    crc32=zlib.crc32(payload) & 0xFFFFFFFF,
                    encoding=enc, num_rows=len(page_values),
                    num_values=zone.value_count,
                    has_nulls=zone.null_count > 0, zone=zone))
                payloads.append(payload)
                offset += len(payload)
            rg.columns[name] = chunk
        meta.row_groups.append(rg)

    footer = json.dumps(meta.to_dict(), separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(MAGIC)
        for payload in payloads:
            fh.write(payload)
        fh.write(footer)
        fh.write(struct.pack("<Q", len(footer)))
        fh.write(MAGIC)
    return meta


def read_footer(path: str) -> tuple:
    """Return (FileMeta, footer_bytes_read). Validates both magic markers."""
    import os
    size = os.path.getsize(path)
    if size < len(MAGIC) * 2 + 8:
        raise CorruptFileError("file too small to be a columnar file")
    with open(path, "rb") as fh:
        head = fh.read(len(MAGIC))
        if head != MAGIC:
            raise CorruptFileError("bad leading magic bytes")
        fh.seek(size - len(MAGIC) - 8)
        footer_len = struct.unpack("<Q", fh.read(8))[0]
        tail = fh.read(len(MAGIC))
        if tail != MAGIC:
            raise CorruptFileError("bad trailing magic bytes")
        if footer_len > size:
            raise CorruptFileError("footer length exceeds file size")
        fh.seek(size - len(MAGIC) - 8 - footer_len)
        footer = fh.read(footer_len)
    try:
        meta = FileMeta.from_dict(json.loads(footer.decode("utf-8")))
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        raise CorruptFileError(f"unreadable footer: {exc}") from exc
    return meta, len(footer) + 8 + 2 * len(MAGIC)
