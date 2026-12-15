"""Labeled dataset schema: ``{"case", "label"}`` records.

cfar accepts labeled datasets directly: a JSON array of records, each with
exactly two non-empty string fields::

    {"case": "Your invoice #48122 ... is due on March 15",
     "label": "bill"}

    case    the raw input exactly as the scorer will see it at runtime —
            an email, a query, a document.
    label   ground truth for the route: the signal class (e.g. "bill") or
            benign H0 traffic (e.g. "benign"). Drives the H0/H1 partition.

Workflow roles — calibration data, held-out evaluation traffic, live
monitoring samples — are expressed with separate dataset files rather than
an extra field, keeping the schema minimal.

Validation is dependency-free (stdlib dataclass + cfar's ValidationError),
keeping the library's numpy + scipy only dependency policy intact.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from cfar.exceptions import ValidationError

__all__ = ["DatasetRecord", "validate_dataset", "load_dataset"]

_REQUIRED_KEYS = ("case", "label")


@dataclass(frozen=True)
class DatasetRecord:
    """One validated labeled dataset record."""

    case: str
    label: str


def _as_record(item: Any, index: int) -> DatasetRecord:
    if isinstance(item, DatasetRecord):
        return item
    if not isinstance(item, dict) or set(item) != set(_REQUIRED_KEYS):
        raise ValidationError(
            f"dataset record {index} must be an object with exactly the keys "
            f"'case', 'label'"
        )
    values: dict[str, str] = {}
    for key in _REQUIRED_KEYS:
        value = item[key]
        if not isinstance(value, str) or not value.strip():
            raise ValidationError(
                f"dataset record {index}: '{key}' must be a non-empty string, "
                f"got {value!r}"
            )
        values[key] = value
    return DatasetRecord(**values)


def validate_dataset(records: Sequence[Any]) -> list[DatasetRecord]:
    """Validate a sequence of raw dataset records and return them typed.

    Args:
        records: sequence of mappings with exactly the keys ``case`` and
            ``label`` (both non-empty strings), or already-built
            :class:`DatasetRecord` instances.

    Returns:
        The validated :class:`DatasetRecord` list.

    Raises:
        ValidationError: empty dataset or any malformed record (the message
            names the offending record index).
    """
    try:
        items = list(records)
    except TypeError as exc:
        raise ValidationError(f"dataset must be a sequence of records: {exc}") from exc
    if not items:
        raise ValidationError("dataset must contain at least one record")
    return [_as_record(item, index) for index, item in enumerate(items)]


def load_dataset(path: str | Path) -> list[DatasetRecord]:
    """Load and validate a dataset from a JSON file.

    Args:
        path: JSON file containing an array of ``{"case", "label"}`` records.

    Returns:
        The validated :class:`DatasetRecord` list.

    Raises:
        ValidationError: unreadable file, invalid JSON, non-array payload,
            or any malformed record.
    """
    target = Path(path)
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValidationError(
            f"cannot read dataset file {str(path)!r}: {exc}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise ValidationError(
            f"dataset file {str(path)!r} is not valid JSON: {exc}"
        ) from exc
    if not isinstance(data, list):
        raise ValidationError(
            f"dataset file {str(path)!r} must contain a JSON array of records"
        )
    return validate_dataset(data)
