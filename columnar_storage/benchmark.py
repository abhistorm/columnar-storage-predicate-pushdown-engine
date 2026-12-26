"""Synthetic dataset generation and honest baselines.

Dataset (seeded, SYNTHETIC — not real telemetry): 600k sensor/event rows
clustered by region then timestamp, the layout that real ingestion
pipelines produce and that zone maps exploit.  Columns deliberately mix
cardinalities and shapes so every encoding has somewhere to win and
somewhere to lose:

- ``event_id``    monotonic int          -> delta+varint
- ``timestamp``   clustered int          -> delta+varint
- ``region``      8 sorted-block strings -> RLE / dictionary
- ``device_type`` 6 strings              -> dictionary
- ``status``      long runs of "ok"      -> RLE
- ``user_id``     ~250k distinct ints    -> plain-ish (hard to compress)
- ``temperature`` float, region-shifted  -> plain (floats resist all four)
- ``humidity``    float                  -> plain
- ``latency_ms``  int, log-normal        -> delta/dictionary contest
- ``is_error``    bool, 2% true          -> dictionary/RLE
- ``note``        nullable string, 90% null

Baselines: (1) naive row-store CSV full scan with the stdlib csv module,
(2) this engine with pushdown disabled (all columns, all pages).
"""
from __future__ import annotations

import csv
import os
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .query import Predicate

REGIONS = ["ap-north", "ap-south", "eu-central", "eu-west",
           "sa-east", "us-central", "us-east", "us-west"]
DEVICES = ["gateway", "handheld", "kiosk", "sensor-a", "sensor-b", "vehicle"]
SCHEMA: Dict[str, str] = {
    "event_id": "int", "timestamp": "int", "region": "str",
    "device_type": "str", "status": "str", "user_id": "int",
    "temperature": "float", "humidity": "float", "latency_ms": "int",
    "is_error": "bool", "note": "str",
}


def generate_dataset(n_rows: int = 600_000,
                     seed: int = 42) -> Dict[str, List[Any]]:
    rng = np.random.default_rng(seed)
    per_region = n_rows // len(REGIONS)
    n = per_region * len(REGIONS)

    region_idx = np.repeat(np.arange(len(REGIONS)), per_region)
    # timestamps increase inside each region block (clustered layout)
    base_ts = 1_700_000_000
    ts = np.empty(n, dtype=np.int64)
    for r in range(len(REGIONS)):
        sl = slice(r * per_region, (r + 1) * per_region)
        ts[sl] = base_ts + np.sort(
            rng.integers(0, 30 * 24 * 3600, size=per_region))

    region_mean_temp = np.array([-2.0, 28.0, 12.0, 14.0, 26.0, 18.0, 16.0, 20.0])
    temperature = rng.normal(region_mean_temp[region_idx], 4.0)
    humidity = np.clip(rng.normal(55.0, 15.0, n), 0.0, 100.0)
    latency = np.maximum(1, rng.lognormal(3.5, 0.8, n)).astype(np.int64)
    user_id = rng.integers(0, 250_000, n)
    device_idx = rng.integers(0, len(DEVICES), n)
    is_error = rng.random(n) < 0.02

    # status: long runs, mostly "ok" with short degraded/error bursts
    status: List[str] = []
    while len(status) < n:
        r = rng.random()
        if r < 0.85:
            status.extend(["ok"] * int(rng.integers(200, 2000)))
        elif r < 0.95:
            status.extend(["degraded"] * int(rng.integers(5, 60)))
        else:
            status.extend(["error"] * int(rng.integers(1, 10)))
    status = status[:n]

    notes = ["calibrated", "maintenance", "firmware-2.1", "inspected"]
    note_idx = rng.integers(0, len(notes), n)
    has_note = rng.random(n) < 0.10
    note: List[Any] = [notes[i] if keep else None
                       for i, keep in zip(note_idx, has_note)]

    return {
        "event_id": list(range(n)),
        "timestamp": ts.tolist(),
        "region": [REGIONS[i] for i in region_idx],
        "device_type": [DEVICES[i] for i in device_idx],
        "status": status,
        "user_id": user_id.tolist(),
        "temperature": [round(float(x), 3) for x in temperature],
        "humidity": [round(float(x), 3) for x in humidity],
        "latency_ms": latency.tolist(),
        "is_error": [bool(x) for x in is_error],
        "note": note,
    }


def write_csv(path: str, columns: Dict[str, Sequence[Any]]) -> int:
    names = list(columns)
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(names)
        for row in zip(*(columns[name] for name in names)):
            writer.writerow(["" if v is None else v for v in row])
    return os.path.getsize(path)


def _coerce(raw: str, dtype: str) -> Any:
    if raw == "":
        return None
    if dtype == "int":
        return int(raw)
    if dtype == "float":
        return float(raw)
    if dtype == "bool":
        return raw == "True"
    return raw


def csv_full_scan(path: str, schema: Dict[str, str],
                  predicates: Sequence[Predicate],
                  projection: Sequence[str]) -> Tuple[List[Dict[str, Any]], dict]:
    """Naive row-store baseline: parse every row, filter in Python."""
    started = time.perf_counter()
    rows: List[Dict[str, Any]] = []
    scanned = 0
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            scanned += 1
            record = {name: _coerce(raw[name], schema[name]) for name in schema}
            if all(p.matches(record[p.column]) for p in predicates):
                rows.append({col: record[col] for col in projection})
    return rows, {
        "bytes_read": os.path.getsize(path),
        "rows_scanned": scanned,
        "rows_matched": len(rows),
        "elapsed_s": time.perf_counter() - started,
    }


def brute_force(columns: Dict[str, Sequence[Any]],
                predicates: Sequence[Predicate],
                projection: Sequence[str]) -> List[Dict[str, Any]]:
    """Oracle: filter the in-memory columns directly, no storage involved."""
    n = len(next(iter(columns.values()))) if columns else 0
    out = []
    for i in range(n):
        if all(p.matches(columns[p.column][i]) for p in predicates):
            out.append({col: columns[col][i] for col in projection})
    return out
