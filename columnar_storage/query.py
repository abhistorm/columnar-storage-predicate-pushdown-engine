"""Predicates and zone-map pruning logic.

A predicate can be pushed down when the zone map *proves* no row in a
page/row-group can satisfy it.  ``can_match(zone)`` must be conservative:
returning True for a page that turns out to have no matches is fine
(false positive, just wasted I/O); returning False for a page that does
have a match would silently drop rows, so every rule below is derived
directly from min/max/null/value-set semantics and oracle-tested.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

from .format import ZoneMap

OPS = ("eq", "ne", "lt", "le", "gt", "ge", "between", "in", "is_null",
       "is_not_null")


@dataclass(frozen=True)
class Predicate:
    column: str
    op: str
    value: Any = None        # scalar, (lo, hi) for between, tuple for in

    def __post_init__(self):
        if self.op not in OPS:
            raise ValueError(f"unknown op {self.op!r}; expected one of {OPS}")
        if self.op == "between":
            lo, hi = self.value
            if lo > hi:
                raise ValueError("between requires lo <= hi")
        if self.op == "in":
            object.__setattr__(self, "value", tuple(self.value))

    # -- row-level evaluation (the oracle semantics) -----------------------
    def matches(self, cell: Any) -> bool:
        if self.op == "is_null":
            return cell is None
        if self.op == "is_not_null":
            return cell is not None
        if cell is None:
            return False  # SQL-like: comparisons with NULL are not true
        v = self.value
        if self.op == "eq":
            return cell == v
        if self.op == "ne":
            return cell != v
        if self.op == "lt":
            return cell < v
        if self.op == "le":
            return cell <= v
        if self.op == "gt":
            return cell > v
        if self.op == "ge":
            return cell >= v
        if self.op == "between":
            return v[0] <= cell <= v[1]
        if self.op == "in":
            return cell in v
        raise AssertionError(self.op)  # pragma: no cover

    # -- zone-map pruning ---------------------------------------------------
    def can_match(self, zone: ZoneMap) -> bool:
        """False only when the zone map proves no row can match."""
        if self.op == "is_null":
            return zone.null_count > 0
        if zone.value_count == 0:
            return False  # all null: no comparison can match
        if self.op == "is_not_null":
            return True
        lo, hi, v = zone.min_value, zone.max_value, self.value
        if self.op == "eq":
            if zone.small_values is not None:
                return v in zone.small_values
            return lo <= v <= hi
        if self.op == "ne":
            # Only prunable when every value equals v.
            return not (lo == hi == v)
        if self.op == "lt":
            return lo < v
        if self.op == "le":
            return lo <= v
        if self.op == "gt":
            return hi > v
        if self.op == "ge":
            return hi >= v
        if self.op == "between":
            return hi >= v[0] and lo <= v[1]
        if self.op == "in":
            if zone.small_values is not None:
                return any(x in zone.small_values for x in v)
            return any(lo <= x <= hi for x in v)
        raise AssertionError(self.op)  # pragma: no cover

    def describe(self) -> str:
        if self.op in ("is_null", "is_not_null"):
            return f"{self.column} {self.op}"
        return f"{self.column} {self.op} {self.value!r}"


def eq(column: str, value: Any) -> Predicate:
    return Predicate(column, "eq", value)


def ne(column: str, value: Any) -> Predicate:
    return Predicate(column, "ne", value)


def lt(column: str, value: Any) -> Predicate:
    return Predicate(column, "lt", value)


def le(column: str, value: Any) -> Predicate:
    return Predicate(column, "le", value)


def gt(column: str, value: Any) -> Predicate:
    return Predicate(column, "gt", value)


def ge(column: str, value: Any) -> Predicate:
    return Predicate(column, "ge", value)


def between(column: str, lo: Any, hi: Any) -> Predicate:
    return Predicate(column, "between", (lo, hi))


def is_in(column: str, values: Sequence[Any]) -> Predicate:
    return Predicate(column, "in", tuple(values))


def is_null(column: str) -> Predicate:
    return Predicate(column, "is_null")


def is_not_null(column: str) -> Predicate:
    return Predicate(column, "is_not_null")


def page_can_match(predicates: Sequence[Predicate],
                   zones: dict) -> bool:
    """AND semantics: a page survives iff every predicate can match it.

    ``zones`` maps column name -> ZoneMap for the page.  Predicates on
    columns absent from ``zones`` cannot prune (conservative True).
    """
    for pred in predicates:
        zone = zones.get(pred.column)
        if zone is not None and not pred.can_match(zone):
            return False
    return True
