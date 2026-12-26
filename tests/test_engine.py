import os
import random

import pytest

from columnar_storage import (ColumnarReader, CorruptFileError, between, eq,
                              ge, gt, is_in, is_not_null, is_null, le, lt, ne,
                              write_file)
from columnar_storage.benchmark import SCHEMA, brute_force, generate_dataset
from columnar_storage.format import compute_zone_map
from columnar_storage.query import Predicate

SMALL_SCHEMA = {"id": "int", "city": "str", "temp": "float",
                "flag": "bool", "note": "str"}


def make_columns(n=1000):
    return {
        "id": list(range(n)),
        "city": [["delhi", "mumbai", "pune"][i % 3] for i in range(n)],
        "temp": [float(i % 50) for i in range(n)],
        "flag": [i % 7 == 0 for i in range(n)],
        "note": [None if i % 4 else "x" for i in range(n)],
    }


@pytest.fixture()
def small_file(tmp_path):
    path = str(tmp_path / "small.col")
    columns = make_columns()
    write_file(path, SMALL_SCHEMA, columns, row_group_size=250, page_size=100)
    return path, columns


# ---------------------------------------------------------------- zone maps

def test_zone_map_stats():
    zm = compute_zone_map([3, None, 1, 9, None, 3])
    assert (zm.min_value, zm.max_value) == (1, 9)
    assert zm.null_count == 2 and zm.value_count == 4
    assert zm.distinct_count == 3
    assert zm.small_values == [1, 3, 9]


def test_zone_map_all_null_and_empty():
    zm = compute_zone_map([None, None])
    assert zm.value_count == 0 and zm.min_value is None
    assert compute_zone_map([]).value_count == 0


@pytest.mark.parametrize("pred,zone_values,expected", [
    (eq("c", 5), [1, 2, 3], False),          # small-value set proves absence
    (eq("c", 2), [1, 2, 3], True),
    (eq("c", 50), list(range(100)), True),   # inside [min,max], no small set
    (eq("c", 500), list(range(100)), False),
    (ne("c", 2), [2, 2, 2], False),
    (ne("c", 2), [2, 3], True),
    (lt("c", 1), [1, 2], False),
    (lt("c", 2), [1, 2], True),
    (le("c", 0), [1, 2], False),
    (gt("c", 9), [1, 9], False),
    (ge("c", 9), [1, 9], True),
    (between("c", 10, 20), [1, 5], False),
    (between("c", 4, 20), [1, 5], True),
    (is_in("c", [7, 8]), [1, 2, 3], False),
    (is_in("c", [7, 2]), [1, 2, 3], True),
    (is_null("c"), [1, 2], False),
    (is_null("c"), [1, None], True),
    (is_not_null("c"), [None, None], False),
    (eq("c", 1), [None, None], False),
])
def test_zone_pruning_rules(pred, zone_values, expected):
    assert pred.can_match(compute_zone_map(zone_values)) is expected


def test_predicate_validation():
    with pytest.raises(ValueError):
        Predicate("c", "like", "x")
    with pytest.raises(ValueError):
        between("c", 10, 1)


def test_null_comparison_semantics():
    assert eq("c", 1).matches(None) is False
    assert ne("c", 1).matches(None) is False
    assert is_null("c").matches(None) is True


# ------------------------------------------------------------- file roundtrip

def test_roundtrip_all_columns(small_file):
    path, columns = small_file
    with ColumnarReader(path) as reader:
        assert reader.num_rows == 1000
        assert reader.read_all() == columns


def test_empty_table(tmp_path):
    path = str(tmp_path / "empty.col")
    write_file(path, SMALL_SCHEMA, {k: [] for k in SMALL_SCHEMA})
    with ColumnarReader(path) as reader:
        assert reader.num_rows == 0
        assert reader.scan([eq("city", "delhi")], ["id"]).rows == []


def test_single_row_and_odd_sizes(tmp_path):
    for n in (1, 7, 99, 101, 251):
        path = str(tmp_path / f"n{n}.col")
        columns = make_columns(n)
        write_file(path, SMALL_SCHEMA, columns, row_group_size=250,
                   page_size=100)
        with ColumnarReader(path) as reader:
            assert reader.read_all() == columns


def test_forced_encodings_roundtrip(tmp_path):
    columns = make_columns(500)
    for encoding in ("plain", "dictionary", "rle"):
        path = str(tmp_path / f"{encoding}.col")
        write_file(path, SMALL_SCHEMA, columns, row_group_size=200,
                   page_size=64, forced_encoding=encoding)
        with ColumnarReader(path) as reader:
            assert reader.read_all() == columns


def test_mismatched_column_lengths_raise(tmp_path):
    columns = make_columns(10)
    columns["id"] = columns["id"][:5]
    with pytest.raises(ValueError):
        write_file(str(tmp_path / "bad.col"), SMALL_SCHEMA, columns)


# ------------------------------------------------------------------- queries

@pytest.mark.parametrize("predicates,projection", [
    ([eq("city", "pune")], ["id", "city"]),
    ([gt("temp", 40.0)], ["id", "temp"]),
    ([between("id", 100, 199)], ["id"]),
    ([eq("city", "delhi"), lt("temp", 10.0)], ["id", "city", "temp"]),
    ([is_null("note")], ["id", "note"]),
    ([is_not_null("note"), eq("flag", True)], ["id", "flag", "note"]),
    ([is_in("city", ["delhi", "pune"])], ["id", "city"]),
    ([ne("city", "delhi")], ["id", "city"]),
    ([ge("id", 990)], ["id", "city", "temp", "flag", "note"]),
    ([le("id", -1)], ["id"]),                       # matches nothing
    ([eq("city", "chennai")], ["id", "city"]),     # absent value
    ([], ["id", "city"]),                           # no predicates
])
def test_scan_matches_oracle(small_file, predicates, projection):
    path, columns = small_file
    expected = brute_force(columns, predicates, projection)
    with ColumnarReader(path) as reader:
        assert reader.scan(predicates, projection).rows == expected
        assert reader.scan(predicates, projection,
                           pushdown=False).rows == expected


def test_random_predicates_match_oracle(tmp_path):
    rng = random.Random(7)
    columns = generate_dataset(60_000, seed=3)
    path = str(tmp_path / "rand.col")
    write_file(path, SCHEMA, columns, row_group_size=10_000, page_size=2_000)
    pool = [
        eq("region", rng.choice(["us-east", "eu-west", "ap-south"])),
        gt("temperature", rng.uniform(-5, 35)),
        between("timestamp", 1_700_500_000, 1_701_500_000),
        eq("status", "error"),
        lt("latency_ms", 20),
        is_null("note"),
        eq("is_error", True),
        is_in("device_type", ["kiosk", "vehicle"]),
        between("event_id", 10_000, 12_345),
        ne("region", "us-east"),
    ]
    projection = ["event_id", "region", "temperature", "status"]
    with ColumnarReader(path) as reader:
        for trial in range(30):
            preds = rng.sample(pool, rng.randint(1, 3))
            expected = brute_force(columns, preds, projection)
            assert reader.scan(preds, projection).rows == expected, preds


def test_projection_pushdown_reads_only_needed_columns(small_file):
    path, _ = small_file
    with ColumnarReader(path) as reader:
        result = reader.scan([eq("city", "pune")], ["id"])
        assert set(result.stats.columns_read) == {"id", "city"}
        full = reader.scan([eq("city", "pune")], ["id"], pushdown=False)
        assert set(full.stats.columns_read) == set(SMALL_SCHEMA)
        assert result.stats.bytes_read < full.stats.bytes_read


def test_page_and_rowgroup_skipping_actually_skips(tmp_path):
    # clustered ids: a narrow range must skip most pages/row groups
    columns = make_columns(100_000)
    path = str(tmp_path / "clustered.col")
    write_file(path, SMALL_SCHEMA, columns, row_group_size=10_000,
               page_size=1_000)
    with ColumnarReader(path) as reader:
        result = reader.scan([between("id", 50_000, 50_099)], ["id", "city"])
        assert len(result.rows) == 100
        assert result.stats.row_groups_skipped == 9
        assert result.stats.pages_skipped > 0
        assert result.stats.rows_scanned <= 2_000
        assert result.stats.pages_read <= 4
        # payload bytes (excluding the one-off footer) are tiny
        assert result.stats.bytes_read - result.stats.footer_bytes < 5_000
        assert result.stats.bytes_read < os.path.getsize(path) // 2


def test_unknown_column_raises(small_file):
    path, _ = small_file
    with ColumnarReader(path) as reader:
        with pytest.raises(ValueError):
            reader.scan([eq("nope", 1)], ["id"])
        with pytest.raises(ValueError):
            reader.scan([], ["nope"])


# ---------------------------------------------------------------- corruption

def test_crc_detects_payload_corruption(small_file):
    path, _ = small_file
    with open(path, "r+b") as fh:
        fh.seek(20)                      # inside the first page payload
        original = fh.read(1)
        fh.seek(20)
        fh.write(bytes([original[0] ^ 0xFF]))
    with ColumnarReader(path) as reader:
        with pytest.raises(CorruptFileError):
            reader.scan()


def test_bad_magic_detected(tmp_path):
    path = tmp_path / "junk.col"
    path.write_bytes(b"NOTACOLUMNARFILE" * 4)
    with pytest.raises(CorruptFileError):
        ColumnarReader(str(path))


def test_truncated_file_detected(small_file, tmp_path):
    path, _ = small_file
    data = open(path, "rb").read()
    truncated = tmp_path / "trunc.col"
    truncated.write_bytes(data[: len(data) // 2])
    with pytest.raises(CorruptFileError):
        ColumnarReader(str(truncated))


def test_footer_corruption_detected(small_file):
    path, _ = small_file
    size = os.path.getsize(path)
    with open(path, "r+b") as fh:
        fh.seek(size - 13)               # last footer byte before length+magic
        fh.write(b"#")
    with pytest.raises(CorruptFileError):
        ColumnarReader(path)
