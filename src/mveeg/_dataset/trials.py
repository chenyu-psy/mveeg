"""Typed trial-table contract shared by every subject in a dataset.

A subject's trial table holds one row per epoch: the identity columns followed
by the experiment's trial columns. Each trial column has one logical type,
taken from its pandas dtype and never inferred from its values. Every subject
in a dataset has the same trial columns, read back in one dataset order, and every subject
with values in a column agrees on its type. A column without values in a
subject is untyped there.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from numbers import Integral, Real
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from .metadata import IDENTITY_COLUMNS, normalize_identity

TRIAL_TYPES = ("text", "integer", "float", "boolean")

# Column types per subject: name -> logical type, or None when the subject has
# no values in that column.
SubjectTypes = dict[str, str | None]


def logical_type(column: pd.Series) -> str | None:
    """Return a column's logical trial type, or ``None`` when it has no values.

    The type comes from the pandas dtype. Object and categorical columns are
    typed by their Python values (``str``, ``bool``, integers, or reals), not
    by parsing text, so ``"1801"`` is text.
    """

    values = column.dropna()
    if len(values) == 0:
        return None
    dtype = column.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return logical_type(pd.Series(np.asarray(values, dtype=object), name=column.name))
    if ptypes.is_bool_dtype(dtype):
        return "boolean"
    if ptypes.is_integer_dtype(dtype):
        return "integer"
    if ptypes.is_float_dtype(dtype):
        return "float"
    if ptypes.is_string_dtype(dtype) and not ptypes.is_object_dtype(dtype):
        return "text"
    if ptypes.is_object_dtype(dtype):
        kinds = {_value_kind(value) for value in values}
        if len(kinds) == 1 and None not in kinds:
            return kinds.pop()
    raise TypeError(
        f"Trial column {column.name!r} has unsupported values (dtype {dtype}). Trial columns "
        f"must hold one of {', '.join(TRIAL_TYPES)}; convert it first, for example to text."
    )


def _value_kind(value: object) -> str | None:
    if isinstance(value, (bool, np.bool_)):
        return "boolean"
    if isinstance(value, str):
        return "text"
    if isinstance(value, Integral):
        return "integer"
    if isinstance(value, Real):
        return "float"
    return None


def trial_columns(frame: pd.DataFrame) -> list[str]:
    """Return the trial columns of a table, in order, without identity columns."""

    return [column for column in frame.columns if column not in IDENTITY_COLUMNS]


def validate_trial_names(names: Sequence[str], *, context: str) -> None:
    """Require string names that are unique ignoring case and not identity names.

    Result files compare column names ignoring case, so ``SetSize`` and
    ``setsize`` cannot both be trial columns. Artifact field names are allowed:
    a dataset without an artifact sidecar may define ``final_status`` itself,
    and a clash with a sidecar is rejected when the two are merged.
    """

    seen: dict[str, str] = {}
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{context} column names must be non-empty strings, got {name!r}.")
        if name in IDENTITY_COLUMNS:
            raise ValueError(f"{context} cannot define reserved column {name!r}.")
        key = name.casefold()
        if key in seen:
            raise ValueError(
                f"{context} columns {seen[key]!r} and {name!r} differ only in case; "
                "rename or drop one."
            )
        seen[key] = name


def subject_types(frame: pd.DataFrame, *, context: str) -> SubjectTypes:
    """Validate one subject's trial columns and return their logical types."""

    names = trial_columns(frame)
    validate_trial_names(names, context=context)
    return {name: logical_type(frame[name]) for name in names}


def merge_subject_types(subjects: Mapping[str, SubjectTypes]) -> SubjectTypes:
    """Combine subject types into one dataset schema, or raise on disagreement.

    Subjects must have the same columns; their order may differ (raw
    preprocessing adds event-time columns in the order events first occur),
    and the schema keeps the order of the lowest subject index. A column's
    type is the type shared by every subject with values in it; it stays
    ``None`` when no subject has values. The result does not depend on build
    order.
    """

    if not subjects:
        return {}
    items = sorted(subjects.items())
    reference_subject, reference = items[0]
    reference_names = list(reference)
    for subject, types in items[1:]:
        names = list(types)
        if set(names) == set(reference_names):
            continue
        missing = [name for name in reference_names if name not in types]
        extra = [name for name in names if name not in reference]
        if missing:
            raise ValueError(
                f"Trial column {missing[0]!r} is in subject {reference_subject} but not in "
                f"{subject}. All subjects must have the same columns."
            )
        if extra:
            raise ValueError(
                f"Trial column {extra[0]!r} is in subject {subject} but not in "
                f"{reference_subject}. All subjects must have the same columns."
            )
    schema: SubjectTypes = {}
    for name in reference_names:
        typed = {subject: types[name] for subject, types in items if types[name] is not None}
        found = sorted(set(typed.values()))
        if len(found) > 1:
            examples = ", ".join(
                f"{kind} in {next(s for s, t in typed.items() if t == kind)}" for kind in found
            )
            hint = ""
            if found == ["float", "integer"]:
                hint = (
                    " pandas stores an integer column with missing values as float; read it "
                    "with pd.read_csv(..., dtype_backend='numpy_nullable') or cast it with "
                    ".astype('Int64')."
                )
            raise ValueError(f"Trial column {name!r} has inconsistent types: {examples}.{hint}")
        schema[name] = found[0] if found else None
    return schema


def schema_entries(schema: SubjectTypes) -> list[dict[str, str | None]]:
    """Return the JSON form of a schema for ``provenance.json``."""

    return [{"name": name, "type": kind} for name, kind in schema.items()]


def schema_from_entries(entries: Iterable[Mapping[str, object]]) -> SubjectTypes:
    """Read the schema stored in ``provenance.json``."""

    schema: SubjectTypes = {}
    for entry in entries:
        name = str(entry["name"])
        kind = entry.get("type")
        if kind is not None and kind not in TRIAL_TYPES:
            raise ValueError(f"Unknown trial column type {kind!r} for {name!r}.")
        schema[name] = None if kind is None else str(kind)
    return schema


_PANDAS_DTYPES = {
    "text": "string",
    "integer": "Int64",
    "float": "float64",
    "boolean": "boolean",
    None: "string",
}


def canonicalize(frame: pd.DataFrame, schema: SubjectTypes) -> pd.DataFrame:
    """Return identity plus trial columns, in schema order, cast to its pandas dtypes.

    Integers and booleans use pandas nullable dtypes, so missing values do not
    turn them into floats; floats use NumPy ``float64`` with ``NaN``. Text uses
    the pandas string dtype. A column untyped
    across the whole dataset is stored as text with no values.
    """

    output = normalize_identity(frame, context="trial table")
    names = trial_columns(output)
    if set(names) != set(schema) or len(names) != len(schema):
        raise ValueError(f"Trial table columns {names} do not match the schema {list(schema)}.")
    output = output.loc[:, [*IDENTITY_COLUMNS, *schema]]
    for name, kind in schema.items():
        column = output[name]
        if kind is None or logical_type(column) is None:
            output[name] = pd.Series(pd.NA, index=output.index, dtype=_PANDAS_DTYPES[kind])
        else:
            output[name] = column.astype(_PANDAS_DTYPES[kind])
    return output


def write_trial_table(frame: pd.DataFrame, path: Path) -> None:
    """Write one canonical trial table as Parquet through DuckDB."""

    path.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect()
    try:
        connection.register("trial_rows", frame)
        escaped = path.as_posix().replace("'", "''")
        connection.execute(f"COPY trial_rows TO '{escaped}' (FORMAT parquet)")
    finally:
        connection.close()


def read_trial_table(path: Path, schema: SubjectTypes) -> pd.DataFrame:
    """Read one Parquet trial table and cast it to the dataset schema."""

    connection = duckdb.connect()
    try:
        frame = connection.execute("SELECT * FROM read_parquet(?)", [path.as_posix()]).df()
    finally:
        connection.close()
    return canonicalize(frame, schema)


def stored_subject_types(path: Path) -> SubjectTypes:
    """Return the logical types of one written trial table without the schema."""

    connection = duckdb.connect()
    try:
        frame = connection.execute("SELECT * FROM read_parquet(?)", [path.as_posix()]).df()
    finally:
        connection.close()
    return {name: logical_type(frame[name]) for name in trial_columns(frame)}
