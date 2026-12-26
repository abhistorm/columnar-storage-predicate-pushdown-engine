"""Command-line interface: write a demo file, inspect it, run pushed-down queries.

Examples::

    python -m columnar_storage.cli write demo.col --rows 200000
    python -m columnar_storage.cli inspect demo.col
    python -m columnar_storage.cli query demo.col --where region=us-east \
        --where temperature'>'30 --select event_id,region,temperature
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import format as fmt
from .benchmark import SCHEMA, generate_dataset
from .query import Predicate
from .reader import ColumnarReader

_OPS = [(">=", "ge"), ("<=", "le"), ("!=", "ne"), ("=", "eq"),
        (">", "gt"), ("<", "lt")]


def parse_where(expr: str, schema: dict) -> Predicate:
    for symbol, op in _OPS:
        if symbol in expr:
            column, _, raw = expr.partition(symbol)
            column, raw = column.strip(), raw.strip()
            if column not in schema:
                raise SystemExit(f"unknown column {column!r}")
            dtype = schema[column]
            value = {"int": int, "float": float,
                     "bool": lambda s: s.lower() == "true"}.get(
                         dtype, str)(raw)
            return Predicate(column, op, value)
    raise SystemExit(f"cannot parse --where {expr!r} (expected col<op>value)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="columnar-storage")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_write = sub.add_parser("write", help="write a synthetic demo file")
    p_write.add_argument("path")
    p_write.add_argument("--rows", type=int, default=200_000)
    p_write.add_argument("--seed", type=int, default=42)

    p_inspect = sub.add_parser("inspect", help="show footer/zone-map summary")
    p_inspect.add_argument("path")

    p_query = sub.add_parser("query", help="run a pushed-down scan")
    p_query.add_argument("path")
    p_query.add_argument("--where", action="append", default=[])
    p_query.add_argument("--select", default=None,
                         help="comma-separated projection")
    p_query.add_argument("--limit", type=int, default=10)
    p_query.add_argument("--no-pushdown", action="store_true")

    args = parser.parse_args(argv)

    if args.cmd == "write":
        columns = generate_dataset(args.rows, args.seed)
        meta = fmt.write_file(args.path, SCHEMA, columns)
        print(json.dumps({"path": args.path, "rows": meta.num_rows,
                          "bytes": os.path.getsize(args.path),
                          "row_groups": len(meta.row_groups)}, indent=2))
        return 0

    if args.cmd == "inspect":
        with ColumnarReader(args.path) as reader:
            summary = {"path": args.path, "rows": reader.num_rows,
                       "bytes": os.path.getsize(args.path),
                       "schema": reader.schema, "columns": {}}
            for name in reader.schema:
                pages = [p for rg in reader.meta.row_groups
                         for p in rg.columns[name].pages]
                encodings = {}
                for p in pages:
                    encodings[p.encoding] = encodings.get(p.encoding, 0) + 1
                summary["columns"][name] = {
                    "bytes": sum(p.length for p in pages),
                    "pages": len(pages), "encodings": encodings}
            print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "query":
        with ColumnarReader(args.path) as reader:
            predicates = [parse_where(w, reader.schema) for w in args.where]
            projection = (args.select.split(",") if args.select
                          else list(reader.schema))
            result = reader.scan(predicates, projection,
                                 pushdown=not args.no_pushdown)
            for row in result.rows[:args.limit]:
                print(row)
            print(json.dumps({"matched": len(result.rows),
                              "stats": result.stats.to_dict()}, indent=2))
        return 0

    return 1  # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())
