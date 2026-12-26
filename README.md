# Columnar Storage Engine with Predicate Pushdown (from scratch)

A Parquet-inspired columnar storage engine in pure Python: row groups,
pages, four encodings (plain, dictionary + bit-packed codes, RLE,
delta + varint), zone maps, **predicate pushdown** with row-group and page
skipping, **projection pushdown**, **late materialisation**, and
CRC32-checked persistence. NumPy is used only to generate the benchmark
dataset; the storage and query path is standard-library only.

The point of the project is to make the classic columnar-format claim
measurable: *a selective query should not read the whole file.* Every scan
accounts for the exact bytes it read (footer + page payloads), so the
savings below are counted, not asserted.

## Headline results (600,000 synthetic rows, seed 42)

- Columnar file: **13,673,596 bytes** vs the same data as CSV:
  **42,167,061 bytes** (3.08x smaller overall; per-column compression
  ranges from 1.0x for raw floats to 5,578.51x for the clustered `region`
  column, see the table below).
- `region = 'eu-west'` + a 3-day timestamp window (1.2627% selectivity,
  7,576 matched rows) read **172,347 bytes in 36.3 ms**, versus
  13,673,596 bytes with pushdown disabled and 42,167,061 bytes /
  9,699.9 ms for a CSV full scan: **244.7x fewer bytes than CSV**.
- A 600-row `event_id` range (0.1% selectivity) read **99,098 bytes**
  (425.5x fewer than CSV), of which 81,307 bytes is the one-off footer.
- Where pushdown cannot help, it honestly does not: `user_id = 123456`
  on a randomly distributed column skipped **0 pages** and still scanned
  all 600,000 rows (projection pushdown alone cut bytes to 1,850,640).
- Every benchmark query result was verified row-for-row against a
  brute-force in-memory oracle; the experiment script fails loudly on any
  mismatch.

> **Synthetic-data note:** the benchmark dataset is generated in-repo
> (`columnar_storage/benchmark.py`, seeded) and is not real telemetry.
> It is clustered by region then timestamp, the layout real ingestion
> pipelines produce and the layout zone maps exploit. Results on
> unclustered data would be far weaker, as the `user_id` query shows.

## Benchmark: pushdown vs baselines

Methodology: columnar timings are the best of 3 runs; the CSV baseline is
a single run of a stdlib `csv` full scan that parses and type-coerces
every row. Byte counts are exact in all three engines (footer included
for columnar). Projections are 3 columns per query. Full machine-readable
numbers are in [`results.json`](results.json).

| Query | Selectivity | Matched | Pushdown bytes | Pushdown ms | No-pushdown bytes | No-pushdown ms | CSV bytes | CSV ms | Bytes saved vs CSV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `region = 'us-east'` | 12.5% | 75,000 | 806,319 | 281.7 | 13,673,596 | 4,816.6 | 42,167,061 | 7,618.4 | 52.3x |
| `region='eu-west'` + 3-day timestamp window | 1.2627% | 7,576 | 172,347 | 36.3 | 13,673,596 | 5,370.7 | 42,167,061 | 9,699.9 | 244.7x |
| `event_id` 600-row range | 0.1% | 600 | 99,098 | 12.1 | 13,673,596 | 4,387.8 | 42,167,061 | 5,464.1 | 425.5x |
| `temperature > 30` | 5.9182% | 35,509 | 3,362,589 | 1793.6 | 13,673,596 | 3,489.4 | 42,167,061 | 4,317.1 | 12.5x |
| `user_id = 123456` | 0.0002% | 1 | 1,850,640 | 779.9 | 13,673,596 | 3,013.3 | 42,167,061 | 3,953.6 | 22.8x |

Reading the table honestly:

- `temperature > 30` is the weak case for pruning: temperatures overlap
  across regions, so only 3 of 12 row groups were skipped and 374,576
  rows were scanned. Pushdown still won on bytes (12.5x vs CSV) mostly
  through projection, but latency (1,793.6 ms) was only 2.4x better than
  CSV because pure-Python decoding of float pages is slow.
- `user_id = 123456` shows the fundamental limit of zone maps: min/max
  statistics say nothing about a uniformly random column. Zero pages
  skipped; the win is projection pushdown only. A Bloom filter or an
  index would be needed here (see Limitations).
- The 81,307-byte JSON footer is a fixed tax on every query and
  dominates the most selective one (82% of its 99,098 bytes). A binary
  footer (as in real Parquet/Thrift) would shrink this substantially.

![Bytes read comparison](docs/images/bytes_read_comparison.png)

![Latency by selectivity](docs/images/latency_by_selectivity.png)

The selectivity sweep (`region = 'eu-west'` plus a widening timestamp
window) shows the expected staircase: bytes and latency stay flat while
the window fits inside already-open pages, then step up as new pages
survive pruning (0.1147% selectivity: 162,460 bytes / 25.5 ms; 12.5%:
828,462 bytes / 341.0 ms).

## Compression by encoding

The writer tries every applicable encoding per page and keeps the
smallest, so the chosen encoding is auditable against the whole-column
contest in `results.json`. 12 row groups x 7 pages = 84 pages per column.

| Column | Type | Distinct | Nulls | Stored bytes | Bytes/row | Plain bytes | Compression vs plain | Page encoding(s) chosen |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `event_id` | int | 600,000 | 0 | 600,166 | 1.0 | 4,800,000 | 8.0x | delta_varint x84 |
| `timestamp` | int | 535,607 | 0 | 696,046 | 1.16 | 4,800,000 | 6.9x | delta_varint x84 |
| `region` | str | 8 | 0 | 968 | 0.002 | 5,400,000 | 5578.51x | rle x84 |
| `device_type` | str | 6 | 0 | 229,284 | 0.382 | 4,899,067 | 21.37x | dictionary x84 |
| `status` | str | 3 | 0 | 1,806 | 0.003 | 1,814,676 | 1004.8x | rle x84 |
| `user_id` | int | 227,485 | 0 | 1,761,128 | 2.935 | 4,800,000 | 2.73x | delta_varint x84 |
| `temperature` | float | 48,120 | 0 | 4,653,312 | 7.756 | 4,800,000 | 1.03x | dictionary x72, plain x12 |
| `humidity` | float | 75,387 | 0 | 4,800,000 | 8.0 | 4,800,000 | 1.0x | plain x84 |
| `latency_ms` | int | 657 | 0 | 706,688 | 1.178 | 4,800,000 | 6.79x | delta_varint x84 |
| `is_error` | bool | 2 | 0 | 48,818 | 0.081 | 600,000 | 12.29x | rle x84 |
| `note` | str | 4 | 539,970 | 94,073 | 0.157 | 690,370 | 7.34x | dictionary x84 |

Honest caveats: `humidity` does not compress at all (1.0x) and
`temperature` barely (1.03x). Page-local dictionaries repeat their
dictionary on every page, so `temperature` stores 4,653,312 bytes even
though a single whole-column dictionary would be 1,584,964 bytes; a
row-group-level dictionary page (as Parquet does) would fix most of
that. For `note`, the null bitmap (600,000 bits = 75,000 bytes) is most
of the 94,073 stored bytes. The two float columns together are
9,453,312 of the 13,673,596-byte file: floats are where a real format
would add a general-purpose codec (Snappy/Zstd) or a float-specific
encoding (Gorilla/XOR), neither of which is implemented here.

![Compression by encoding](docs/images/compression_by_encoding.png)

## Design

```
[magic "COL1"] [page payload ...] [footer JSON] [footer_len u64] ["COL1"]
```

- **Row groups** (default 50,000 rows) contain one **column chunk** per
  column; each chunk is split into **pages** (default 8,192 rows).
- A page payload is `[null bitmap][encoded non-null values]`. Nulls are
  a separate stream from values, as in Parquet definition levels.
- The **footer** carries, for every page: offset, length, CRC32,
  encoding, and a **zone map** (min, max, null count, value count,
  distinct count, and the exact value set when distinct <= 32). All
  pruning decisions are made from the footer before reading any payload.
- **Encodings** (`columnar_storage/encodings.py`): plain (fixed-width /
  length-prefixed), dictionary with LSB-first bit-packed codes, RLE
  (run-length + value pairs), and delta + zig-zag varint for integers.
  The writer encodes each page with every applicable encoding and keeps
  the smallest.
- **Predicate pushdown** (`columnar_storage/query.py`): each predicate
  (`eq`, `ne`, `lt`, `le`, `gt`, `ge`, `between`, `in`, `is_null`,
  `is_not_null`, AND-combined) implements `can_match(zone)`, which may
  return False only when the zone map *proves* no row can match.
  Small-value sets make `eq`/`in` pruning exact for low-cardinality
  columns instead of min/max-approximate.
- **Execution** (`columnar_storage/reader.py`): prune row groups, then
  pages; decode only predicate columns of surviving pages and build a
  mask (early filtering); decode projected columns only for pages with
  at least one match and emit only matching positions (**late
  materialisation**). Columns neither projected nor filtered on are
  never read (**projection pushdown**). `pushdown=False` disables all
  of this for the honest baseline, using identical decoding code.
- **Integrity**: both magic markers and the footer are validated on
  open; every page payload is CRC32-checked on read. Corruption,
  truncation, and footer tampering raise `CorruptFileError` (tested).
- Null semantics are SQL-like: comparisons against NULL are never true;
  `is_null` / `is_not_null` test nullness explicitly.

### Module map

| Module | Responsibility |
|---|---|
| `columnar_storage/encodings.py` | varint, bit-packing, plain/dictionary/RLE/delta-varint codecs, encoding selection |
| `columnar_storage/format.py` | zone maps, page encode/decode, file writer, footer reader, CRC |
| `columnar_storage/query.py` | predicates and zone-map pruning rules |
| `columnar_storage/reader.py` | pushdown scan execution, late materialisation, byte accounting |
| `columnar_storage/benchmark.py` | seeded synthetic dataset, CSV baseline, brute-force oracle |
| `columnar_storage/cli.py` | `write` / `inspect` / `query` command-line interface |
| `scripts/run_experiment.py` | full benchmark, writes `results.json` + the 3 images |

## Correctness testing

99 tests, all passing (`python -m pytest tests/ -q`):

- Round-trip of every encoding, including empty inputs, single values,
  negative and int64-boundary integers, huge deltas, Unicode strings,
  long runs, and no-run data.
- Zone-map pruning rules for every operator, including the exact
  small-value-set path and all-null pages.
- Oracle comparisons: fixed predicate sets plus 30 random predicate
  combinations over 60,000 generated rows, all checked row-for-row
  against brute-force filtering, with pushdown on and off.
- Skipping is verified, not assumed: a narrow clustered range asserts
  9 of 10 row groups skipped and at most 4 pages read.
- Persistence: full round-trip, empty table, odd sizes, forced
  encodings; CRC corruption, bad magic, truncation, and footer
  corruption are all detected.

## How to run

```bash
pip install -r requirements.txt

# tests (99)
python -m pytest tests/ -q

# full benchmark: regenerates results.json and docs/images/*.png
# (writes data/events.col and data/events.csv; a few minutes)
python scripts/run_experiment.py

# CLI demo
python -m columnar_storage.cli write demo.col --rows 200000
python -m columnar_storage.cli inspect demo.col
python -m columnar_storage.cli query demo.col \
    --where region=us-east --where "temperature>30" \
    --select event_id,region,temperature
```

Library use:

```python
from columnar_storage import ColumnarReader, eq, gt, write_file

write_file("events.col", {"region": "str", "temperature": "float"},
           {"region": ["us-east", "eu-west"], "temperature": [31.5, 12.0]})
with ColumnarReader("events.col") as reader:
    result = reader.scan([eq("region", "us-east"), gt("temperature", 30.0)],
                         projection=["region", "temperature"])
    print(result.rows, result.stats.bytes_read)
```

## Limitations

- **No general-purpose compression** (Snappy/Zstd) and no float-specific
  encoding, so float columns store essentially raw (see above).
- **JSON footer** (81,307 bytes on the benchmark file) is far larger
  than a binary Thrift/Protobuf footer; it taxes every query.
- **No Bloom filters or indexes**: equality on high-cardinality random
  columns cannot prune (the `user_id` result). Zone maps only help when
  data is clustered or low-cardinality.
- **Page-local dictionaries** repeat per page; Parquet-style
  dictionary pages shared across a row group would compress
  medium-cardinality columns much better.
- **Pure-Python decoding** is slow in absolute terms (the no-pushdown
  full scan takes 3.0-5.4 s for 600k rows) and writing is slow too
  (36.94 s for the benchmark file, partly because encoding selection
  tries every encoding per page). This is a teaching/research engine,
  not a Parquet replacement.
- AND-only predicates, no joins/aggregations/group-by, no nested types,
  no schema evolution, single-writer, no concurrent reads guarantee
  beyond separate file handles.
- Encoding selection by exact size is optimal per page but costs write
  time; a cardinality heuristic would be faster and occasionally wrong.

## License

MIT, see [LICENSE](LICENSE).
