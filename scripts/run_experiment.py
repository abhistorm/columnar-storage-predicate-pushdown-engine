"""Full benchmark: write 600k synthetic rows, compare pushdown vs baselines.

Writes results.json (repo root) and three PNGs in docs/images/ from the
actual run.  Every query result is checked against a brute-force oracle;
the script fails loudly if any engine disagrees.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from columnar_storage import ColumnarReader, between, eq, gt
from columnar_storage import encodings
from columnar_storage import format as fmt
from columnar_storage.benchmark import (SCHEMA, brute_force, csv_full_scan,
                                        generate_dataset, write_csv)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "data")
IMG_DIR = os.path.join(ROOT, "docs", "images")
N_ROWS = 600_000
REPEATS = 3


def median_scan(reader, predicates, projection, pushdown=True):
    best = None
    for _ in range(REPEATS):
        result = reader.scan(predicates, projection, pushdown=pushdown)
        if best is None or result.stats.elapsed_s < best.stats.elapsed_s:
            best = result
    return best


def main() -> int:
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(IMG_DIR, exist_ok=True)
    print(f"Generating {N_ROWS:,} synthetic rows (seed=42) ...")
    columns = generate_dataset(N_ROWS, seed=42)
    n = len(columns["event_id"])

    col_path = os.path.join(DATA_DIR, "events.col")
    csv_path = os.path.join(DATA_DIR, "events.csv")
    t0 = time.perf_counter()
    meta = fmt.write_file(col_path, SCHEMA, columns,
                          row_group_size=50_000, page_size=8_192)
    write_s = time.perf_counter() - t0
    col_bytes = os.path.getsize(col_path)
    csv_bytes = write_csv(csv_path, columns)
    print(f"columnar file {col_bytes:,} B | csv {csv_bytes:,} B | "
          f"write {write_s:.2f}s")

    # ---- per-column storage + encoding contest ---------------------------
    column_report = {}
    for name, dtype in SCHEMA.items():
        pages = [p for rg in meta.row_groups for p in rg.columns[name].pages]
        stored = sum(p.length for p in pages)
        non_null = [v for v in columns[name] if v is not None]
        sizes = encodings.encoding_sizes(non_null, dtype)
        chosen = {}
        for p in pages:
            chosen[p.encoding] = chosen.get(p.encoding, 0) + 1
        column_report[name] = {
            "dtype": dtype, "stored_bytes": stored,
            "bytes_per_row": round(stored / n, 3),
            "distinct": len(set(non_null)),
            "nulls": n - len(non_null),
            "whole_column_encoding_bytes": sizes,
            "page_encodings_chosen": chosen,
            "plain_bytes": sizes["plain"],
            "compression_vs_plain": round(sizes["plain"] / max(stored, 1), 2),
        }

    # ---- queries ----------------------------------------------------------
    base_ts = 1_700_000_000
    day = 24 * 3600
    queries = {
        "region_eq": {
            "description": "region = 'us-east', project event_id/region/temperature",
            "predicates": [eq("region", "us-east")],
            "projection": ["event_id", "region", "temperature"],
        },
        "region_and_3day_window": {
            "description": "region = 'eu-west' AND timestamp in a 3-day window",
            "predicates": [eq("region", "eu-west"),
                           between("timestamp", base_ts + 10 * day,
                                   base_ts + 13 * day)],
            "projection": ["event_id", "timestamp", "temperature"],
        },
        "event_id_range_0.1pct": {
            "description": "event_id in a 600-row range (0.1% selectivity)",
            "predicates": [between("event_id", 300_000, 300_599)],
            "projection": ["event_id", "region", "latency_ms"],
        },
        "temperature_gt_30": {
            "description": "temperature > 30 (unclustered-ish, weak pruning)",
            "predicates": [gt("temperature", 30.0)],
            "projection": ["event_id", "region", "temperature"],
        },
        "user_id_eq": {
            "description": "user_id = 123456 (random column, zone maps useless)",
            "predicates": [eq("user_id", 123456)],
            "projection": ["event_id", "user_id", "region"],
        },
    }

    query_report = {}
    with ColumnarReader(col_path) as reader:
        for qname, q in queries.items():
            oracle = brute_force(columns, q["predicates"], q["projection"])
            push = median_scan(reader, q["predicates"], q["projection"], True)
            nopush = median_scan(reader, q["predicates"], q["projection"], False)
            csv_rows, csv_stats = csv_full_scan(
                csv_path, SCHEMA, q["predicates"], q["projection"])
            assert push.rows == oracle, f"{qname}: pushdown != oracle"
            assert nopush.rows == oracle, f"{qname}: no-pushdown != oracle"
            assert csv_rows == oracle, f"{qname}: csv != oracle"
            query_report[qname] = {
                "description": q["description"],
                "matched_rows": len(oracle),
                "selectivity_pct": round(100.0 * len(oracle) / n, 4),
                "oracle_verified": True,
                "pushdown": push.stats.to_dict(),
                "no_pushdown_columnar": nopush.stats.to_dict(),
                "csv_row_store": {k: (round(v, 6) if isinstance(v, float) else v)
                                  for k, v in csv_stats.items()},
                "bytes_saved_vs_csv_x": round(
                    csv_stats["bytes_read"] / push.stats.bytes_read, 1),
                "bytes_saved_vs_no_pushdown_x": round(
                    nopush.stats.bytes_read / push.stats.bytes_read, 1),
                "speedup_vs_csv_x": round(
                    csv_stats["elapsed_s"] / max(push.stats.elapsed_s, 1e-9), 1),
            }
            r = query_report[qname]
            print(f"{qname}: matched={len(oracle):,} "
                  f"({r['selectivity_pct']}%) pushdown "
                  f"{push.stats.bytes_read:,} B / {push.stats.elapsed_s*1000:.1f} ms | "
                  f"no-pushdown {nopush.stats.bytes_read:,} B | "
                  f"csv {csv_stats['bytes_read']:,} B / "
                  f"{csv_stats['elapsed_s']:.2f} s")

        # ---- latency vs selectivity (timestamp window width) -------------
        selectivity_curve = []
        for width_days in [0.25, 0.5, 1, 2, 4, 8, 16, 30]:
            preds = [eq("region", "eu-west"),
                     between("timestamp", base_ts,
                             base_ts + int(width_days * day))]
            proj = ["event_id", "timestamp", "temperature"]
            res = median_scan(reader, preds, proj, True)
            oracle = brute_force(columns, preds, proj)
            assert res.rows == oracle
            selectivity_curve.append({
                "window_days": width_days,
                "matched_rows": len(oracle),
                "selectivity_pct": round(100.0 * len(oracle) / n, 4),
                "bytes_read": res.stats.bytes_read,
                "elapsed_ms": round(res.stats.elapsed_s * 1000, 2),
                "pages_skipped": res.stats.pages_skipped,
                "rows_scanned": res.stats.rows_scanned,
            })
            print(f"window {width_days}d: matched={len(oracle):,} "
                  f"bytes={res.stats.bytes_read:,} "
                  f"{res.stats.elapsed_s*1000:.1f} ms")

    results = {
        "dataset": {"rows": n, "seed": 42, "synthetic": True,
                    "columns": list(SCHEMA),
                    "layout": "clustered by region, then timestamp",
                    "row_group_size": 50_000, "page_size": 8_192,
                    "row_groups": len(meta.row_groups)},
        "files": {"columnar_bytes": col_bytes, "csv_bytes": csv_bytes,
                  "columnar_vs_csv_ratio": round(csv_bytes / col_bytes, 2),
                  "write_seconds": round(write_s, 3)},
        "columns": column_report,
        "queries": query_report,
        "selectivity_curve": selectivity_curve,
    }
    with open(os.path.join(ROOT, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    _plot_bytes(query_report)
    _plot_latency(selectivity_curve)
    _plot_compression(column_report)
    print("Wrote results.json and docs/images/*.png")
    return 0


def _plot_bytes(query_report: dict) -> None:
    names = list(query_report)
    push = [query_report[k]["pushdown"]["bytes_read"] / 1e6 for k in names]
    nopush = [query_report[k]["no_pushdown_columnar"]["bytes_read"] / 1e6
              for k in names]
    csvb = [query_report[k]["csv_row_store"]["bytes_read"] / 1e6 for k in names]
    x = range(len(names))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    w = 0.27
    ax.bar([i - w for i in x], csvb, w, label="CSV row-store full scan")
    ax.bar(list(x), nopush, w, label="Columnar, no pushdown")
    ax.bar([i + w for i in x], push, w, label="Columnar + pushdown")
    ax.set_yscale("log")
    ax.set_ylabel("Bytes read (MB, log scale)")
    ax.set_title("Bytes read per query: pushdown vs baselines (600k synthetic rows)")
    ax.set_xticks(list(x))
    ax.set_xticklabels([k.replace("_", "\n") for k in names], fontsize=8)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, "bytes_read_comparison.png"), dpi=150)
    plt.close(fig)


def _plot_latency(curve: list) -> None:
    sel = [c["selectivity_pct"] for c in curve]
    ms = [c["elapsed_ms"] for c in curve]
    mb = [c["bytes_read"] / 1e6 for c in curve]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(sel, ms, marker="o", label="Latency (ms)")
    ax.set_xlabel("Selectivity (% of 600k rows matched)")
    ax.set_ylabel("Latency (ms)")
    ax2 = ax.twinx()
    ax2.plot(sel, mb, marker="s", color="tab:orange", label="Bytes read (MB)")
    ax2.set_ylabel("Bytes read (MB)")
    ax.set_title("region='eu-west' + timestamp window: latency & bytes vs selectivity")
    ax.grid(alpha=0.3)
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, "latency_by_selectivity.png"), dpi=150)
    plt.close(fig)


def _plot_compression(column_report: dict) -> None:
    names = list(column_report)
    encs = ["plain", "dictionary", "rle", "delta_varint"]
    fig, ax = plt.subplots(figsize=(11, 5.4))
    x = range(len(names))
    w = 0.2
    for j, enc in enumerate(encs):
        vals = []
        for name in names:
            sizes = column_report[name]["whole_column_encoding_bytes"]
            vals.append(sizes.get(enc, 0) / 1e6)
        ax.bar([i + (j - 1.5) * w for i in x], vals, w, label=enc)
    ax.set_yscale("log")
    ax.set_ylabel("Whole-column encoded size (MB, log scale)")
    ax.set_title("Encoding contest per column (0 = not applicable)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, "compression_by_encoding.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
