"""Column encodings: plain, dictionary (+bit-packed codes), RLE, delta+varint.

All encodings operate on the *non-null* values of a page.  Nulls are carried
separately as a bitmap by the writer/reader, exactly as in Parquet-style
formats (definition levels are a separate stream from values).

Supported logical types: ``int``, ``float``, ``str``, ``bool``.
"""
from __future__ import annotations

import struct
from typing import Any, List, Sequence, Tuple

TYPES = ("int", "float", "str", "bool")
ENCODINGS = ("plain", "dictionary", "rle", "delta_varint")


# --------------------------------------------------------------------------
# varint primitives (unsigned LEB128 + zig-zag for signed values)
# --------------------------------------------------------------------------

def encode_uvarint(n: int) -> bytes:
    if n < 0:
        raise ValueError("uvarint cannot encode negative values")
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def decode_uvarint(buf: bytes, pos: int = 0) -> Tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise ValueError("truncated varint")
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift > 70:
            raise ValueError("varint too long")


def zigzag_encode(n: int) -> int:
    # arbitrary-precision safe (deltas can exceed the int64 range)
    return (n << 1) if n >= 0 else ((-n << 1) - 1)


def zigzag_decode(u: int) -> int:
    return (u >> 1) if (u & 1) == 0 else -((u + 1) >> 1)


def encode_svarint(n: int) -> bytes:
    return encode_uvarint(zigzag_encode(int(n)))


def decode_svarint(buf: bytes, pos: int = 0) -> Tuple[int, int]:
    u, pos = decode_uvarint(buf, pos)
    return zigzag_decode(u), pos


# --------------------------------------------------------------------------
# bit packing (LSB-first) for dictionary codes
# --------------------------------------------------------------------------

def bit_width(max_value: int) -> int:
    return max(1, int(max_value).bit_length())


def bit_pack(values: Sequence[int], width: int) -> bytes:
    out = bytearray((len(values) * width + 7) // 8)
    bitpos = 0
    for v in values:
        if v < 0 or v >= (1 << width):
            raise ValueError(f"value {v} does not fit in {width} bits")
        byte_i, bit_i = divmod(bitpos, 8)
        # a value spans at most width/8 + 1 bytes; write it little-endian style
        remaining = width
        val = v
        while remaining > 0:
            take = min(remaining, 8 - bit_i)
            out[byte_i] |= (val & ((1 << take) - 1)) << bit_i
            val >>= take
            remaining -= take
            byte_i += 1
            bit_i = 0
        bitpos += width
    return bytes(out)


def bit_unpack(buf: bytes, width: int, count: int) -> List[int]:
    values: List[int] = []
    bitpos = 0
    for _ in range(count):
        byte_i, bit_i = divmod(bitpos, 8)
        remaining = width
        val = 0
        shift = 0
        while remaining > 0:
            if byte_i >= len(buf):
                raise ValueError("truncated bit-packed stream")
            take = min(remaining, 8 - bit_i)
            val |= ((buf[byte_i] >> bit_i) & ((1 << take) - 1)) << shift
            shift += take
            remaining -= take
            byte_i += 1
            bit_i = 0
        values.append(val)
        bitpos += width
    return values


# --------------------------------------------------------------------------
# plain encoding
# --------------------------------------------------------------------------

def _plain_encode_one(value: Any, dtype: str) -> bytes:
    if dtype == "int":
        return struct.pack("<q", int(value))
    if dtype == "float":
        return struct.pack("<d", float(value))
    if dtype == "bool":
        return b"\x01" if value else b"\x00"
    if dtype == "str":
        raw = str(value).encode("utf-8")
        return encode_uvarint(len(raw)) + raw
    raise ValueError(f"unknown dtype {dtype!r}")


def _plain_decode_one(buf: bytes, pos: int, dtype: str) -> Tuple[Any, int]:
    if dtype == "int":
        return struct.unpack_from("<q", buf, pos)[0], pos + 8
    if dtype == "float":
        return struct.unpack_from("<d", buf, pos)[0], pos + 8
    if dtype == "bool":
        return buf[pos] != 0, pos + 1
    if dtype == "str":
        n, pos = decode_uvarint(buf, pos)
        return buf[pos:pos + n].decode("utf-8"), pos + n
    raise ValueError(f"unknown dtype {dtype!r}")


def plain_encode(values: Sequence[Any], dtype: str) -> bytes:
    return b"".join(_plain_encode_one(v, dtype) for v in values)


def plain_decode(buf: bytes, dtype: str, count: int) -> List[Any]:
    values, pos = [], 0
    for _ in range(count):
        v, pos = _plain_decode_one(buf, pos, dtype)
        values.append(v)
    return values


# --------------------------------------------------------------------------
# dictionary encoding: dictionary (plain) + bit-packed codes
# --------------------------------------------------------------------------

def dictionary_encode(values: Sequence[Any], dtype: str) -> bytes:
    dictionary: List[Any] = []
    index = {}
    codes: List[int] = []
    for v in values:
        code = index.get(v)
        if code is None:
            code = len(dictionary)
            index[v] = code
            dictionary.append(v)
        codes.append(code)
    width = bit_width(len(dictionary) - 1) if dictionary else 1
    header = encode_uvarint(len(dictionary)) + encode_uvarint(width)
    return header + plain_encode(dictionary, dtype) + bit_pack(codes, width)


def dictionary_decode(buf: bytes, dtype: str, count: int) -> List[Any]:
    dict_len, pos = decode_uvarint(buf, 0)
    width, pos = decode_uvarint(buf, pos)
    dictionary = []
    for _ in range(dict_len):
        v, pos = _plain_decode_one(buf, pos, dtype)
        dictionary.append(v)
    codes = bit_unpack(buf[pos:], width, count)
    return [dictionary[c] for c in codes]


# --------------------------------------------------------------------------
# run-length encoding: (run_length varint, plain value) pairs
# --------------------------------------------------------------------------

def rle_encode(values: Sequence[Any], dtype: str) -> bytes:
    out = bytearray()
    i, n = 0, len(values)
    while i < n:
        j = i + 1
        while j < n and values[j] == values[i]:
            j += 1
        out += encode_uvarint(j - i)
        out += _plain_encode_one(values[i], dtype)
        i = j
    return bytes(out)


def rle_decode(buf: bytes, dtype: str, count: int) -> List[Any]:
    values: List[Any] = []
    pos = 0
    while len(values) < count:
        run, pos = decode_uvarint(buf, pos)
        v, pos = _plain_decode_one(buf, pos, dtype)
        values.extend([v] * run)
    if len(values) != count:
        raise ValueError("RLE stream produced wrong number of values")
    return values


# --------------------------------------------------------------------------
# delta + varint (integers; ideal for monotonic / clustered sequences)
# --------------------------------------------------------------------------

def delta_varint_encode(values: Sequence[Any], dtype: str = "int") -> bytes:
    if dtype != "int":
        raise ValueError("delta_varint only supports int columns")
    if not values:
        return b""
    out = bytearray(encode_svarint(int(values[0])))
    prev = int(values[0])
    for v in values[1:]:
        out += encode_svarint(int(v) - prev)
        prev = int(v)
    return bytes(out)


def delta_varint_decode(buf: bytes, dtype: str, count: int) -> List[Any]:
    if dtype != "int":
        raise ValueError("delta_varint only supports int columns")
    values: List[Any] = []
    pos = 0
    prev = 0
    for i in range(count):
        d, pos = decode_svarint(buf, pos)
        prev = d if i == 0 else prev + d
        values.append(prev)
    return values


# --------------------------------------------------------------------------
# dispatch + automatic selection
# --------------------------------------------------------------------------

_ENCODERS = {
    "plain": plain_encode,
    "dictionary": dictionary_encode,
    "rle": rle_encode,
    "delta_varint": delta_varint_encode,
}
_DECODERS = {
    "plain": plain_decode,
    "dictionary": dictionary_decode,
    "rle": rle_decode,
    "delta_varint": delta_varint_decode,
}


def encode(values: Sequence[Any], dtype: str, encoding: str) -> bytes:
    if encoding not in _ENCODERS:
        raise ValueError(f"unknown encoding {encoding!r}")
    return _ENCODERS[encoding](values, dtype)


def decode(buf: bytes, dtype: str, encoding: str, count: int) -> List[Any]:
    if encoding not in _DECODERS:
        raise ValueError(f"unknown encoding {encoding!r}")
    return _DECODERS[encoding](buf, dtype, count)


def applicable_encodings(dtype: str) -> List[str]:
    encs = ["plain", "dictionary", "rle"]
    if dtype == "int":
        encs.append("delta_varint")
    return encs


def choose_encoding(values: Sequence[Any], dtype: str) -> str:
    """Pick the encoding that actually produces the fewest bytes.

    Trying every candidate is cheap at page granularity and removes the
    guesswork of cardinality heuristics; the benchmark reports the
    per-encoding sizes so the choice is auditable.
    """
    if not values:
        return "plain"
    best, best_size = "plain", None
    for enc in applicable_encodings(dtype):
        size = len(encode(values, dtype, enc))
        if best_size is None or size < best_size:
            best, best_size = enc, size
    return best


def encoding_sizes(values: Sequence[Any], dtype: str) -> dict:
    return {enc: len(encode(values, dtype, enc))
            for enc in applicable_encodings(dtype)}
