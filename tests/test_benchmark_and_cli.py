import json

from columnar_storage import ColumnarReader, eq, write_file
from columnar_storage.benchmark import (SCHEMA, brute_force, csv_full_scan,
                                        generate_dataset, write_csv)
from columnar_storage.cli import main, parse_where


def test_dataset_is_deterministic_and_shaped():
    a = generate_dataset(16_000, seed=42)
    b = generate_dataset(16_000, seed=42)
    assert a == b
    assert len(a["event_id"]) == 16_000
    assert a["event_id"] == list(range(16_000))
    assert len(set(a["region"])) == 8
    # clustered: each region occupies one contiguous block
    seen = []
    for r in a["region"]:
        if not seen or seen[-1] != r:
            seen.append(r)
    assert len(seen) == 8
    assert 0.85 < sum(v is None for v in a["note"]) / 16_000 < 0.95


def test_csv_baseline_matches_oracle(tmp_path):
    columns = generate_dataset(24_000, seed=1)
    csv_path = str(tmp_path / "events.csv")
    write_csv(csv_path, columns)
    preds = [eq("region", "eu-west")]
    proj = ["event_id", "region", "temperature", "note", "is_error"]
    rows, stats = csv_full_scan(csv_path, SCHEMA, preds, proj)
    assert rows == brute_force(columns, preds, proj)
    assert stats["rows_scanned"] == 24_000
    assert stats["bytes_read"] > 0


def test_pushdown_reads_fewer_bytes_than_both_baselines(tmp_path):
    columns = generate_dataset(120_000, seed=42)
    col_path = str(tmp_path / "events.col")
    csv_path = str(tmp_path / "events.csv")
    write_file(col_path, SCHEMA, columns, row_group_size=20_000,
               page_size=4_000)
    write_csv(csv_path, columns)
    preds = [eq("region", "us-east")]
    proj = ["event_id", "region", "temperature"]
    with ColumnarReader(col_path) as reader:
        push = reader.scan(preds, proj, pushdown=True)
        nopush = reader.scan(preds, proj, pushdown=False)
    _, csv_stats = csv_full_scan(csv_path, SCHEMA, preds, proj)
    assert push.rows == nopush.rows
    assert push.stats.bytes_read < nopush.stats.bytes_read
    assert push.stats.bytes_read < csv_stats["bytes_read"] / 5
    assert push.stats.row_groups_skipped > 0


def test_cli_write_inspect_query(tmp_path, capsys):
    path = str(tmp_path / "demo.col")
    assert main(["write", path, "--rows", "16000"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["rows"] == 16_000

    assert main(["inspect", path]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["schema"]["region"] == "str"
    assert out["columns"]["event_id"]["bytes"] > 0

    assert main(["query", path, "--where", "region=us-east",
                 "--select", "event_id,region", "--limit", "3"]) == 0
    text = capsys.readouterr().out
    assert "us-east" in text
    assert '"matched": 2000' in text


def test_parse_where_types():
    assert parse_where("temperature>30.5", SCHEMA).value == 30.5
    assert parse_where("event_id>=10", SCHEMA).op == "ge"
    assert parse_where("region=us-east", SCHEMA).value == "us-east"
    assert parse_where("is_error=true", SCHEMA).value is True
