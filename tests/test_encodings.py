import pytest

from columnar_storage import encodings as enc


@pytest.mark.parametrize("values", [[], [0], [1], [-1], [127], [128],
                                    [2**63 - 1], [-(2**63)], [300, -300, 0]])
def test_svarint_roundtrip(values):
    for v in values:
        decoded, pos = enc.decode_svarint(enc.encode_svarint(v))
        assert decoded == v
        assert pos == len(enc.encode_svarint(v))


def test_uvarint_rejects_negative():
    with pytest.raises(ValueError):
        enc.encode_uvarint(-1)


def test_truncated_varint_raises():
    with pytest.raises(ValueError):
        enc.decode_uvarint(b"\x80")


@pytest.mark.parametrize("width", [1, 2, 3, 5, 8, 13])
def test_bit_pack_roundtrip(width):
    values = [i % (1 << width) for i in range(257)]
    assert enc.bit_unpack(enc.bit_pack(values, width), width, len(values)) == values


def test_bit_pack_rejects_overflow():
    with pytest.raises(ValueError):
        enc.bit_pack([8], 3)


@pytest.mark.parametrize("dtype,values", [
    ("int", [1, -2, 3, 10**12, 0]),
    ("float", [1.5, -0.25, 3.14159, 0.0]),
    ("str", ["alpha", "", "héllo 🌍", "x" * 500]),
    ("bool", [True, False, True, True]),
])
def test_plain_roundtrip(dtype, values):
    assert enc.decode(enc.encode(values, dtype, "plain"), dtype,
                      "plain", len(values)) == values


def test_plain_empty():
    assert enc.decode(enc.encode([], "int", "plain"), "int", "plain", 0) == []


@pytest.mark.parametrize("dtype,values", [
    ("int", [7] * 100 + [3] * 50 + [7] * 10),
    ("str", ["us-east"] * 500 + ["eu-west"] * 3),
    ("float", [1.5, 2.5] * 200),
    ("bool", [False] * 999 + [True]),
    ("str", ["only"]),
    ("int", []),
])
def test_dictionary_roundtrip(dtype, values):
    assert enc.decode(enc.encode(values, dtype, "dictionary"), dtype,
                      "dictionary", len(values)) == values


def test_dictionary_beats_plain_for_low_cardinality():
    values = ["us-east", "eu-west", "ap-south"] * 10_000
    assert len(enc.encode(values, "str", "dictionary")) < \
        len(enc.encode(values, "str", "plain")) / 5


@pytest.mark.parametrize("dtype,values", [
    ("str", ["ok"] * 5000 + ["error"] * 2 + ["ok"] * 100),
    ("int", [1, 2, 3, 4, 5]),           # no runs at all
    ("int", [42]),
    ("bool", [True] * 10 + [False] * 10),
    ("str", []),
])
def test_rle_roundtrip(dtype, values):
    assert enc.decode(enc.encode(values, dtype, "rle"), dtype,
                      "rle", len(values)) == values


def test_rle_beats_dictionary_for_long_runs():
    values = ["ok"] * 100_000
    assert len(enc.encode(values, "str", "rle")) < \
        len(enc.encode(values, "str", "dictionary"))


@pytest.mark.parametrize("values", [
    list(range(10_000)),                      # monotonic
    list(range(10_000, 0, -3)),               # decreasing
    [100, 5, 99999, -4000, 7],                # unsorted jumps
    [-(2**62), 2**62],                       # huge deltas
    [5], [],
])
def test_delta_varint_roundtrip(values):
    assert enc.decode(enc.encode(values, "int", "delta_varint"), "int",
                      "delta_varint", len(values)) == values


def test_delta_varint_rejects_non_int():
    with pytest.raises(ValueError):
        enc.encode([1.5], "float", "delta_varint")


def test_delta_beats_plain_for_monotonic():
    values = list(range(100_000))
    assert len(enc.encode(values, "int", "delta_varint")) < \
        len(enc.encode(values, "int", "plain")) / 4


def test_choose_encoding_picks_smallest():
    for dtype, values in [("int", list(range(5000))),
                          ("str", ["a"] * 5000),
                          ("str", ["a", "b", "c"] * 2000),
                          ("float", [float(i) for i in range(5000)])]:
        chosen = enc.choose_encoding(values, dtype)
        sizes = enc.encoding_sizes(values, dtype)
        assert sizes[chosen] == min(sizes.values())


def test_unknown_encoding_raises():
    with pytest.raises(ValueError):
        enc.encode([1], "int", "snappy")
    with pytest.raises(ValueError):
        enc.decode(b"", "int", "snappy", 0)
