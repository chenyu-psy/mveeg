"""Temporal generalization of encoding expression."""

from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd
import pytest

from mveeg.encoding._analysis import encode_subject
from tests.encoding.test_encoding import _build_dataset, _pipeline

KEYS = ["condition", "component", "time"]


def _settings(**overrides):
    rng = np.random.default_rng(31)
    labels = np.repeat(np.array(["A", "B", "AB", "P", "Q"], object), [10, 12, 10, 3, 4])
    a = np.isin(labels, ["A", "AB"]).astype(float)
    b = np.isin(labels, ["B", "AB"]).astype(float)
    data = rng.normal(scale=0.5, size=(len(labels), 6, 3))
    data += a[:, None, None] * np.array([1.0, 0.6, 0.2, -0.2, -0.6, -1.0])[None, :, None]
    data += b[:, None, None] * np.array([0.2, -0.8, 1.0, 0.4, -0.4, 0.0])[None, :, None]
    settings = dict(
        subject="001",
        data=data,
        metadata=pd.DataFrame({"a": a, "b": b, "condition": labels}),
        training_labels=np.array([c if c in ["A", "B", "AB"] else None for c in labels], object),
        expression_labels=labels,
        trial_ids=np.arange(len(labels)),
        times=np.array([25, 75, 125]),
        condition_order=["A", "B", "AB"],
        formula="a + b",
        penalty={"component": 0.0, "condition": 0.1},
        method="orthogonal",
        weights={"A": 1 / 3, "B": 1 / 3, "AB": 1 / 3},
        folds=3,
        seed=5,
        progress=False,
        generalization=True,
    )
    settings.update(overrides)
    return settings


def _diagonal(table):
    diagonal = table.query("train_time == test_time").rename(columns={"train_time": "time"})
    return diagonal.drop(columns="test_time").set_index(KEYS).sort_index()


def test_diagonal_reproduces_same_time_condition_means():
    result = encode_subject(**_settings())
    grid = result.tables["generalization"]
    times = _settings()["times"]
    assert len(grid) == grid.condition.nunique() * 2 * len(times) ** 2

    expression = result.tables["pattern_expression"].rename(
        columns={"expression_group": "condition"}
    )
    same_time = expression.groupby(KEYS).expression.agg(["mean", "count"])
    diagonal = _diagonal(grid)
    np.testing.assert_allclose(diagonal.expression, same_time["mean"], rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(diagonal.n_trials, same_time["count"])

    referenced = result.tables["referenced_pattern_expression"].rename(
        columns={"expression_group": "condition"}
    )
    referenced_mean = referenced.groupby(KEYS)[
        ["raw_expression", "reference_expression", "expression"]
    ].mean()
    referenced_diagonal = _diagonal(result.tables["referenced_generalization"])
    for column in referenced_mean:
        np.testing.assert_allclose(
            referenced_diagonal[column], referenced_mean[column], rtol=1e-10, atol=1e-12
        )


def test_referenced_grid_subtracts_the_reference_in_every_cell():
    result = encode_subject(**_settings())
    referenced = result.tables["referenced_generalization"]
    assert set(referenced.component) == {"a", "b"}
    np.testing.assert_allclose(
        referenced.expression, referenced.raw_expression - referenced.reference_expression
    )
    raw = result.tables["generalization"].set_index(
        ["condition", "component", "train_time", "test_time"]
    )
    joined = referenced.join(raw.expression.rename("grid"), on=raw.index.names)
    np.testing.assert_allclose(joined.raw_expression, joined.grid)


def test_off_diagonal_cells_recover_a_pattern_that_returns_later():
    rng = np.random.default_rng(7)
    labels = np.repeat(np.array(["A", "B"], object), 40)
    a = (labels == "A").astype(float)
    pattern = np.array([1.0, -1.0, 0.5, -0.5, 0.0, 0.0])
    data = rng.normal(scale=0.5, size=(len(labels), 6, 3))
    # The pattern is present at the first and last bins, not in the middle one.
    data[:, :, [0, 2]] += a[:, None, None] * pattern[None, :, None]
    result = encode_subject(
        **_settings(
            data=data,
            metadata=pd.DataFrame({"a": a, "condition": labels}),
            training_labels=labels,
            expression_labels=labels,
            trial_ids=np.arange(len(labels)),
            condition_order=["A", "B"],
            formula="a",
            weights={"A": 0.5, "B": 0.5},
        )
    )
    grid = result.tables["referenced_generalization"].pivot_table(
        index=["train_time", "test_time"], columns="condition", values="expression"
    )
    effect = grid["A"] - grid["B"]
    assert effect.loc[(25, 125)] > 0.5 * effect.loc[(25, 25)]
    assert abs(effect.loc[(25, 75)]) < 0.25 * effect.loc[(25, 25)]


def test_generalization_is_identical_in_parallel():
    serial = encode_subject(**_settings())
    parallel = encode_subject(**_settings(n_jobs=3))
    for name in ("generalization", "referenced_generalization"):
        pd.testing.assert_frame_equal(serial.tables[name], parallel.tables[name])


def test_generalization_off_adds_no_tables_and_keeps_same_time_results():
    off = encode_subject(**_settings(generalization=False))
    on = encode_subject(**_settings())
    assert "generalization" not in off.tables
    assert "referenced_generalization" not in off.tables
    for name, table in off.tables.items():
        pd.testing.assert_frame_equal(table, on.tables[name])


def test_pipeline_writes_generalization_tables_and_records_the_setting(tmp_path):
    dataset = _build_dataset(tmp_path / "dataset", ["001"])
    result_file = tmp_path / "encoding.duckdb"
    arguments = dict(
        formula="1 + a + b",
        target="condition",
        conditions={"A": ["A"], "B": ["B"], "AB": ["AB"]},
        expression={"A": ["A"], "B": ["B"], "AB": ["AB"], "probe": ["P"]},
        file=result_file,
        progress=False,
    )
    _pipeline(dataset).encode(**arguments, generalization=True)

    with duckdb.connect(str(result_file), read_only=True) as connection:
        n_times = connection.execute("SELECT COUNT(*) FROM time_bins").fetchone()[0]
        n_rows = connection.execute("SELECT COUNT(*) FROM generalization").fetchone()[0]
        assert n_rows == 4 * 2 * n_times**2
        assert connection.execute(
            "SELECT DISTINCT n_trials FROM generalization WHERE condition = 'probe'"
        ).fetchall() == [(3,)]
        assert (
            connection.execute("SELECT COUNT(*) FROM referenced_generalization").fetchone()[0]
            == n_rows
        )
        config = json.loads(
            connection.execute("SELECT config::VARCHAR FROM analysis").fetchone()[0]
        )
        assert config["generalization"] is True

    with pytest.raises(ValueError, match="incompatible analysis settings"):
        _pipeline(dataset).encode(**arguments)
    _pipeline(dataset).encode(**arguments, recompute="all")
    with duckdb.connect(str(result_file), read_only=True) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema='main'"
            ).fetchall()
        }
        assert "generalization" not in tables
        assert "referenced_generalization" not in tables


def test_generalization_must_be_boolean(tmp_path):
    dataset = _build_dataset(tmp_path / "dataset", ["001"])
    with pytest.raises(TypeError, match="True or False"):
        _pipeline(dataset).encode(
            formula="1 + a + b",
            target="condition",
            conditions={"A": ["A"], "B": ["B"], "AB": ["AB"]},
            generalization="yes",
            file=tmp_path / "encoding.duckdb",
            progress=False,
        )
