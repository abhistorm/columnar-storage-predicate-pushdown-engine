"""Reader with projection pushdown, predicate pushdown, late materialisation.

Execution model for ``scan(predicates, projection)``:

1. Read the footer only (zone maps for every page of every column).
2. Per row group, prune with the merged zone maps.  Per page, prune again
   with the page zone maps.  Skipped pages are never read from disk.
3. Decode only the predicate columns of surviving pages and build a
   boolean mask per page (early filtering).
4. Late materialisation: decode projected columns only for pages that
   produced at least one matching row, and only emit matching positions.
   Columns that are neither projected nor filtered on are never read
   (projection pushdown).

``ScanStats`` accounts every byte actually read (footer + page payloads),
so pushdown savings are measured, not asserted.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from . import format as fmt
from .query import Predicate, page_can_match


@dataclass
class ScanStats:
    bytes_read: int = 0
    footer_bytes: int = 0
    pages_read: int = 0
    pages_skipped: int = 0
    row_groups_read: int = 0
    row_groups_skipped: int = 0
    rows_scanned: int = 0        # rows in pages actually decoded for filtering
    rows_matched: int = 0
    columns_read: List[str] = field(default_factory=list)
    elapsed_s: float = 0.0

    def to_dict(self) -> dict:
        return {k: (round(v, 6) if isinstance(v, float) else v)
                for k, v in self.__dict__.items()}


@dataclass
class ScanResult:
    rows: List[Dict[str, Any]]
    stats: ScanStats


class ColumnarReader:
    def __init__(self, path: str):
        self.path = path
        self.meta, self._footer_bytes = fmt.read_footer(path)
        self._fh = open(path, "rb")

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> "ColumnarReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def schema(self) -> Dict[str, str]:
        return self.meta.schema

    @property
    def num_rows(self) -> int:
        return self.meta.num_rows

    def _read_page(self, chunk: fmt.ColumnChunkMeta, page_idx: int,
                   stats: ScanStats) -> List[Any]:
        page = chunk.pages[page_idx]
        self._fh.seek(page.offset)
        payload = self._fh.read(page.length)
        if len(payload) != page.length:
            raise fmt.CorruptFileError(
                f"short read on page at offset {page.offset}")
        stats.bytes_read += page.length
        stats.pages_read += 1
        return fmt.decode_page(payload, page, chunk.dtype)

    def scan(self, predicates: Optional[Sequence[Predicate]] = None,
             projection: Optional[Sequence[str]] = None,
             pushdown: bool = True) -> ScanResult:
        """Run a filtered scan.

        ``pushdown=False`` disables zone-map pruning *and* projection
        pushdown (every column of every page is read), giving the honest
        no-pushdown columnar baseline with identical decoding code.
        """
        started = time.perf_counter()
        predicates = list(predicates or [])
        projection = list(projection) if projection else list(self.schema)
        for col in projection:
            if col not in self.schema:
                raise ValueError(f"unknown projected column {col!r}")
        for pred in predicates:
            if pred.column not in self.schema:
                raise ValueError(f"unknown predicate column {pred.column!r}")

        stats = ScanStats(footer_bytes=self._footer_bytes,
                          bytes_read=self._footer_bytes)
        pred_columns = sorted({p.column for p in predicates})
        if pushdown:
            needed = sorted(set(projection) | set(pred_columns))
        else:
            needed = list(self.schema)
        stats.columns_read = needed

        rows: List[Dict[str, Any]] = []
        for rg in self.meta.row_groups:
            if rg.num_rows == 0:
                continue
            if pushdown and predicates:
                rg_zones = {name: rg.columns[name].zone
                            for name in pred_columns}
                if not page_can_match(predicates, rg_zones):
                    stats.row_groups_skipped += 1
                    stats.pages_skipped += sum(
                        len(rg.columns[c].pages) for c in needed)
                    continue
            stats.row_groups_read += 1
            num_pages = len(rg.columns[projection[0]].pages) \
                if projection else 0
            # page counts are identical across columns (same page size)
            any_chunk = next(iter(rg.columns.values()))
            num_pages = len(any_chunk.pages)

            for page_idx in range(num_pages):
                page_rows = any_chunk.pages[page_idx].num_rows
                if pushdown and predicates:
                    zones = {name: rg.columns[name].pages[page_idx].zone
                             for name in pred_columns}
                    if not page_can_match(predicates, zones):
                        stats.pages_skipped += len(needed)
                        continue

                # --- early filtering on predicate columns only ---
                decoded: Dict[str, List[Any]] = {}
                if not pushdown:
                    # Baseline: read every column of every page up front,
                    # regardless of whether the page yields matches.
                    for col in needed:
                        decoded[col] = self._read_page(
                            rg.columns[col], page_idx, stats)
                if predicates:
                    for col in pred_columns:
                        if col not in decoded:
                            decoded[col] = self._read_page(
                                rg.columns[col], page_idx, stats)
                    stats.rows_scanned += page_rows
                    mask = [all(p.matches(decoded[p.column][i])
                                for p in predicates)
                            for i in range(page_rows)]
                else:
                    stats.rows_scanned += page_rows
                    mask = [True] * page_rows
                match_idx = [i for i, keep in enumerate(mask) if keep]
                if not match_idx:
                    continue

                # --- late materialisation of projected columns ---
                for col in projection:
                    if col not in decoded:
                        decoded[col] = self._read_page(
                            rg.columns[col], page_idx, stats)
                for i in match_idx:
                    rows.append({col: decoded[col][i] for col in projection})

        stats.rows_matched = len(rows)
        stats.elapsed_s = time.perf_counter() - started
        return ScanResult(rows=rows, stats=stats)

    def read_all(self) -> Dict[str, List[Any]]:
        """Materialise the whole table column-wise (verification helper)."""
        result = self.scan()
        return {col: [r[col] for r in result.rows] for col in self.schema}
