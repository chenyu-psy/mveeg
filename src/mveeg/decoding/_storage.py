"""Decoding-specific DuckDB schema and subject write adapter."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

from .._provenance import jsonable
from .._results.store import (
    initialize_result_file,
    insert_frame,
    normalize_result_path,
    read_analysis_row,
    require_equal_frame,
    table_exists,
    write_subject_transaction,
)

RESULT_SCHEMA_VERSION = 2
SUBJECT_TABLES = (
    "trials",
    "accuracy",
    "classifier_evidence",
    "confusion_matrix",
    "patterns",
    "generalization",
)
ANALYSIS_COLUMNS = (
    "schema_version",
    "mveeg_version",
    "output",
    "generalization",
    "seed",
    "config",
    "fingerprint",
    "created",
    "updated",
)
MEAN_COLUMNS = {
    "accuracy": ("subject_index", "time", "permutation", "accuracy", "n_correct", "n_trials"),
    "classifier_evidence": ("subject_index", "epoch_index", "time", "evidence", "n_models"),
    "confusion_matrix": ("subject_index", "time", "actual", "predicted", "count"),
    "patterns": ("subject_index", "time", "channel", "component", "pattern"),
    "generalization": (
        "subject_index",
        "condition",
        "train_time",
        "test_time",
        "permutation",
        "accuracy",
        "n_correct",
        "n_trials",
        "target_evidence",
    ),
}
ALL_COLUMNS = {
    "accuracy": (
        "subject_index",
        "repeat",
        "fold",
        "time",
        "permutation",
        "accuracy",
        "n_correct",
        "n_trials",
    ),
    "classifier_evidence": ("subject_index", "epoch_index", "repeat", "fold", "time", "evidence"),
    "confusion_matrix": ("subject_index", "repeat", "fold", "time", "actual", "predicted", "count"),
    "patterns": ("subject_index", "repeat", "fold", "time", "channel", "component", "pattern"),
    "generalization": (
        "subject_index",
        "condition",
        "repeat",
        "fold",
        "train_time",
        "test_time",
        "permutation",
        "accuracy",
        "n_correct",
        "n_trials",
        "target_evidence",
    ),
}


def result_path(file: str | Path) -> Path:
    return normalize_result_path(file, analysis="decoding")


def read_analysis(path: Path, *, recompute: str) -> dict[str, object] | None:
    """Read the analysis row; files of another schema need ``recompute='all'``."""

    return read_analysis_row(
        path,
        analysis="decoding",
        columns=ANALYSIS_COLUMNS,
        schema_version=RESULT_SCHEMA_VERSION,
        recompute=recompute,
    )


def initialize_store(
    path: Path,
    *,
    mveeg_version: str,
    output: str,
    generalization: dict[str, list[object]] | None,
    seed: int,
    config: dict[str, object],
    fingerprint: str,
    reset: bool,
) -> None:
    """Create or reset decoding analysis and subject-state tables."""

    initialize_result_file(
        path,
        columns=ANALYSIS_COLUMNS,
        schema_version=RESULT_SCHEMA_VERSION,
        mveeg_version=mveeg_version,
        seed=seed,
        config=config,
        fingerprint=fingerprint,
        reset=reset,
        model_columns={"output": ("VARCHAR", output), "generalization": ("JSON", generalization)},
    )


def write_subject(
    path: Path,
    *,
    subject: str,
    fingerprint: str,
    trials: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    classifier: dict[str, object],
    components: list[list[str]],
    channels: pd.DataFrame,
    time_bins: pd.DataFrame,
) -> None:
    """Write one complete decoding subject in a transaction."""

    write_subject_transaction(
        path,
        subject=subject,
        fingerprint=fingerprint,
        trials=trials,
        trial_prefix=("subject_index", "epoch_index", "class", "evidence_group"),
        tables=tables,
        columns=ALL_COLUMNS if "repeat" in tables["accuracy"].columns else MEAN_COLUMNS,
        write_support=lambda connection: _write_support(
            connection, classifier, components, channels, time_bins
        ),
    )


def _write_support(
    connection: duckdb.DuckDBPyConnection,
    classifier: dict[str, object],
    components: list[list[str]],
    channels: pd.DataFrame,
    time_bins: pd.DataFrame,
) -> None:
    if not table_exists(connection, "classifier"):
        connection.execute(
            """
            CREATE TABLE classifier (
                name VARCHAR,
                parameters JSON,
                classes JSON,
                evidence_shape JSON
            )
            """
        )
        connection.execute(
            "INSERT INTO classifier VALUES (?, ?::JSON, ?::JSON, ?::JSON)",
            [
                classifier["name"],
                json.dumps(jsonable(classifier["parameters"]), sort_keys=True),
                json.dumps(jsonable(classifier["classes"])),
                json.dumps(jsonable(classifier["evidence_shape"])),
            ],
        )
        component_table = pd.DataFrame(
            {
                "component": range(len(components)),
                "classes": [json.dumps(values) for values in components],
            }
        )
        connection.register("_mveeg_rows", component_table)
        connection.execute(
            "CREATE TABLE pattern_components AS "
            "SELECT component, classes::JSON AS classes FROM _mveeg_rows"
        )
        connection.unregister("_mveeg_rows")
        insert_frame(connection, "channels", channels)
        insert_frame(connection, "time_bins", time_bins)
        return
    saved = connection.execute(
        "SELECT name, parameters::VARCHAR, classes::VARCHAR, evidence_shape::VARCHAR "
        "FROM classifier"
    ).fetchone()
    expected = (
        classifier["name"],
        json.dumps(jsonable(classifier["parameters"]), sort_keys=True, separators=(",", ":")),
        json.dumps(jsonable(classifier["classes"]), separators=(",", ":")),
        json.dumps(jsonable(classifier["evidence_shape"]), separators=(",", ":")),
    )
    normalized = (
        saved[0],
        *[
            json.dumps(json.loads(value), sort_keys=True, separators=(",", ":"))
            for value in saved[1:]
        ],
    )
    if normalized != expected:
        raise RuntimeError("Classifier geometry differs between subjects.")
    observed_components = connection.execute(
        "SELECT component, classes::VARCHAR FROM pattern_components ORDER BY component"
    ).fetchall()
    expected_components = [
        (index, json.dumps(values, separators=(",", ":")))
        for index, values in enumerate(components)
    ]
    normalized_components = [
        (index, json.dumps(json.loads(values), separators=(",", ":")))
        for index, values in observed_components
    ]
    if normalized_components != expected_components:
        raise RuntimeError("Pattern components differ between subjects.")
    require_equal_frame(connection, "channels", channels, key="channel")
    require_equal_frame(connection, "time_bins", time_bins)
