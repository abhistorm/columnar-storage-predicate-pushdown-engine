"""Columnar storage engine with predicate pushdown, from scratch.

Parquet-inspired, pure Python + NumPy (NumPy only for dataset generation;
the storage/query path is stdlib-only).
"""
from .format import CorruptFileError, FileMeta, ZoneMap, read_footer, write_file
from .query import (Predicate, between, eq, ge, gt, is_in, is_not_null,
                    is_null, le, lt, ne)
from .reader import ColumnarReader, ScanResult, ScanStats

__all__ = [
    "ColumnarReader", "CorruptFileError", "FileMeta", "Predicate",
    "ScanResult", "ScanStats", "ZoneMap", "between", "eq", "ge", "gt",
    "is_in", "is_not_null", "is_null", "le", "lt", "ne", "read_footer",
    "write_file",
]
__version__ = "1.0.0"
