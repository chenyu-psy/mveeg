"""Tests for the typed trial-table contract."""

import numpy as np
import pandas as pd
import pytest

from mveeg._dataset.trials import (
    canonicalize,
    logical_type,
    merge_subject_types,
    read_trial_table,
    schema_entries,
    schema_from_entries,
    stored_subject_types,
    subject_types,
    validate_trial_names,
    write_trial_table,
)


def trial_frame(**columns):
    n_rows = len(next(iter(columns.values())))
    return pd.DataFrame(
        {"subject_index": ["001"] * n_rows, "epoch_index": range(n_rows), **columns}
    )


def test_logical_type_follows_dtype_not_text_content():
    assert logical_type(pd.Series(["1801", "007"], name="code")) == "text"
    assert logical_type(pd.Series([1, 2], name="n")) == "integer"
    assert logical_type(pd.Series([1, None], dtype="Int64", name="n")) == "integer"
    assert logical_type(pd.Series([1.0, 2.0], name="x")) == "float"
    assert logical_type(pd.Series([True, None], dtype=object, name="ok")) == "boolean"
    assert logical_type(pd.Series(["a", "b"], dtype="category", name="c")) == "text"
    assert logical_type(pd.Series([np.nan, np.nan], name="empty")) is None


def test_logical_type_rejects_unsupported_values():
    with pytest.raises(TypeError, match="'lists' has unsupported values"):
        logical_type(pd.Series([[1], [2]], name="lists"))
    with pytest.raises(TypeError, match="'mixed' has unsupported values"):
        logical_type(pd.Series(["a", 1], name="mixed"))


@pytest.mark.parametrize(
    ("names", "message"),
    [
        (["SetSize", "setsize"], "differ only in case"),
        (["epoch_index"], "reserved column"),
        ([""], "non-empty strings"),
    ],
)
def test_trial_names_are_unique_ignoring_case_and_not_reserved(names, message):
    with pytest.raises(ValueError, match=message):
        validate_trial_names(names, context="trial table")


def test_schema_ignores_subjects_without_values_and_subject_order():
    first = subject_types(trial_frame(age=[np.nan, np.nan], rt=[0.5, 0.6]), context="001")
    second = {"age": "integer", "rt": "float"}

    assert first == {"age": None, "rt": "float"}
    assert merge_subject_types({"001": first, "002": second}) == second
    assert merge_subject_types({"002": second, "001": first}) == second
    assert merge_subject_types({"001": first}) == {"age": None, "rt": "float"}


def test_schema_reports_both_sides_of_a_type_disagreement():
    message = "'resp' has inconsistent types: integer in 002, text in 001"
    with pytest.raises(ValueError, match=message):
        merge_subject_types({"001": {"resp": "text"}, "002": {"resp": "integer"}})


def test_schema_explains_pandas_integer_columns_with_missing_values():
    with pytest.raises(ValueError, match="numpy_nullable"):
        merge_subject_types({"001": {"acc": "integer"}, "002": {"acc": "float"}})


@pytest.mark.parametrize(
    ("second", "message"),
    [
        ({"rt": "float"}, "'age' is in subject 001 but not in 002"),
        ({"age": None, "rt": "float", "sex": "text"}, "'sex' is in subject 002 but not in 001"),
    ],
)
def test_schema_requires_identical_columns(second, message):
    first = {"age": None, "rt": "float"}
    with pytest.raises(ValueError, match=message):
        merge_subject_types({"001": first, "002": second})


def test_schema_round_trips_through_provenance_entries():
    schema = {"code": "text", "age": None}
    assert schema_from_entries(schema_entries(schema)) == schema
    with pytest.raises(ValueError, match="Unknown trial column type"):
        schema_from_entries([{"name": "x", "type": "date"}])


def test_trial_table_round_trip_keeps_types_and_text(tmp_path):
    frame = trial_frame(
        code=["1801", "007", None],
        n=[1, 2, 3],
        rt=[0.5, np.nan, 1.0],
        ok=[True, False, None],
        age=[np.nan, np.nan, np.nan],
    )
    # Another subject has ages, so the dataset types the column as integer.
    schema = {"code": "text", "n": "integer", "rt": "float", "ok": "boolean", "age": "integer"}
    path = tmp_path / "trials.parquet"

    write_trial_table(canonicalize(frame, schema), path)
    loaded = read_trial_table(path, schema)

    assert loaded["code"].tolist()[:2] == ["1801", "007"]
    assert str(loaded["n"].dtype) == "Int64"
    assert str(loaded["age"].dtype) == "Int64"
    assert loaded["age"].isna().all()
    assert str(loaded["ok"].dtype) == "boolean"
    assert loaded["rt"].dtype == np.float64
    assert stored_subject_types(path) == {
        "code": "text",
        "n": "integer",
        "rt": "float",
        "ok": "boolean",
        "age": None,
    }


def test_canonicalize_requires_schema_columns():
    with pytest.raises(ValueError, match="do not match the schema"):
        canonicalize(trial_frame(a=[1]), {"b": "integer"})


def test_schema_accepts_another_column_order_and_reads_back_in_schema_order():
    schema = merge_subject_types(
        {"002": {"rt": "float", "age": None}, "001": {"age": "integer", "rt": "float"}}
    )

    assert list(schema) == ["age", "rt"]
    reordered = canonicalize(trial_frame(rt=[0.5], age=[20]), schema)
    assert list(reordered.columns) == ["subject_index", "epoch_index", "age", "rt"]
