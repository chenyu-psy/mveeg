"""Encoding DuckDB schemas: slope and expression result files."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .._provenance import jsonable
from .._results.store import (
    completed_subjects,
    create_subjects_table,
    insert_frame,
    mark_complete,
    mark_failed,
    normalize_result_path,
    now,
    read_analysis_row,
    require_columns,
    require_equal_frame,
    require_trial_prefix,
    subject_state,
    table_exists,
    table_names,
)
from .._results.store import mark_pending as _mark_pending

RESULT_SCHEMA_VERSION = 2
ANALYSIS_COLUMNS = (
    "schema_version",
    "mveeg_version",
    "seed",
    "config",
    "fingerprint",
    "created",
    "updated",
)
_PATTERN = ("time", "channel", "predictor", "mean", "sd", "lo", "hi")
RESULT_COLUMNS = {
    # Both files
    "patterns_subjects": ("subject_index", *_PATTERN),
    # Hierarchical file
    "patterns_population": _PATTERN,
    "deviations_subjects": ("subject_index", *_PATTERN),
    "sizes_population": ("time", "predictor", "class", "mean", "lo", "hi"),
    "consistency_population": ("time", "component", "mean", "lo", "hi"),
    "similarity_population": ("time", "component_a", "component_b", "measure", "mean", "lo", "hi"),
    "bayes_factors_population": ("time", "test", "component", "component_b", "log_bf"),
    "noise_scales_subjects": ("subject_index", "time", "scale"),
    "diagnostics_population": ("time", "parameter", "effective_draws", "half_split"),
    # Subject file
    "sizes_subjects": ("subject_index", "time", "predictor", "class", "mean", "lo", "hi"),
    "bayes_factors_subjects": ("subject_index", "time", "test", "component", "log_bf"),
    "diagnostics_subjects": ("subject_index", "time", "parameter", "effective_draws", "half_split"),
    "design_diagnostics": (
        "subject_index",
        "diagnostic",
        "predictor",
        "value",
        "threshold",
        "status",
        "message",
    ),
    # Expression files: per-subject scores
    "expression_subjects": ("subject_index", "epoch_index", "time", "component", "expression"),
    "generalization_subjects": (
        "subject_index",
        "condition",
        "component",
        "train_time",
        "test_time",
        "expression",
        "n_trials",
    ),
    "channel_noise_subjects": ("subject_index", "time", "noise_sd", "n_channels"),
}
SUBJECT_TABLES = (
    "trials",
    "patterns_subjects",
    "sizes_subjects",
    "bayes_factors_subjects",
    "diagnostics_subjects",
    "design_diagnostics",
)
EXPRESSION_SUBJECT_TABLES = (
    "trials",
    "expression_subjects",
    "generalization_subjects",
    "channel_noise_subjects",
    "design_diagnostics",
)
TRIAL_PREFIX = ("subject_index", "epoch_index")


def result_path(file: str | Path) -> Path:
    return normalize_result_path(file, analysis="encoding")


def read_analysis(path: Path, *, recompute: str) -> dict[str, object] | None:
    """Read the analysis row; files of another schema need ``recompute='all'``."""

    row = read_analysis_row(path, analysis="encoding")
    if row is None:
        return None
    if tuple(row) != ANALYSIS_COLUMNS or row.get("schema_version") != RESULT_SCHEMA_VERSION:
        if recompute == "all":
            return {"fingerprint": None, "seed": None, "config": None}
        raise ValueError(
            "The result file was written by an earlier encoding release with another "
            "schema; use another file or recompute='all'."
        )
    return row


def priors_table(priors: dict) -> pd.DataFrame:
    """One row per prior class; sizes in µV per code SD."""

    rows = []
    for name, prior in priors.items():
        settings = prior.settings()
        rows.append(
            {
                "class": name,
                "distribution": prior.distribution,
                "median": settings.get("median"),
                "factor": settings.get("factor"),
                "eta": settings.get("eta"),
            }
        )
    return pd.DataFrame(rows, columns=["class", "distribution", "median", "factor", "eta"]).astype(
        {"median": float, "factor": float, "eta": float}
    )


def _create_analysis(connection, *, mveeg_version, seed, config, fingerprint, created=None):
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS analysis (
            schema_version INTEGER,
            mveeg_version VARCHAR,
            seed BIGINT,
            config JSON,
            fingerprint VARCHAR,
            created VARCHAR,
            updated VARCHAR
        )
        """
    )
    if connection.execute("SELECT COUNT(*) FROM analysis").fetchone()[0] == 0:
        timestamp = now()
        connection.execute(
            "INSERT INTO analysis VALUES (?, ?, ?, ?::JSON, ?, ?, ?)",
            [
                RESULT_SCHEMA_VERSION,
                mveeg_version,
                seed,
                json.dumps(jsonable(config), sort_keys=True),
                fingerprint,
                created or timestamp,
                timestamp,
            ],
        )


def _drop_all(connection) -> None:
    for (view,) in connection.execute(
        "SELECT view_name FROM duckdb_views() WHERE NOT internal AND schema_name = 'main'"
    ).fetchall():
        connection.execute(f'DROP VIEW "{view}"')
    for table in table_names(connection):
        connection.execute(f'DROP TABLE "{table}"')


# ---------------------------------------------------------------------------
# Files saved one subject at a time (subject slopes, expression)


def initialize_subject_store(
    path: Path,
    *,
    mveeg_version: str,
    seed: int,
    config: dict[str, object],
    fingerprint: str,
    priors: pd.DataFrame,
    reset: bool,
) -> None:
    """Create or reset the analysis, subjects and priors tables."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(path)) as connection:
        connection.execute("BEGIN TRANSACTION")
        try:
            if reset:
                _drop_all(connection)
            _create_analysis(
                connection,
                mveeg_version=mveeg_version,
                seed=seed,
                config=config,
                fingerprint=fingerprint,
            )
            create_subjects_table(connection)
            if not table_exists(connection, "priors"):
                insert_frame(connection, "priors", priors)
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise


def mark_pending(
    path: Path, subject: str, fingerprint: str, *, subject_tables: tuple[str, ...]
) -> None:
    _mark_pending(path, subject, fingerprint, subject_tables=subject_tables)


def write_subject(
    path: Path,
    *,
    subject: str,
    fingerprint: str,
    trials: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    support: dict[str, pd.DataFrame],
) -> None:
    """Write one complete subject in a transaction.

    ``support`` holds predictors, channels and time_bins, which every subject
    of the file must share.
    """

    require_trial_prefix(trials, TRIAL_PREFIX)
    for name, table in tables.items():
        require_columns(table, RESULT_COLUMNS[name], table_name=name)
    with duckdb.connect(str(path)) as connection:
        connection.execute("BEGIN TRANSACTION")
        try:
            _write_support(connection, **support)
            insert_frame(connection, "trials", trials)
            for name, table in tables.items():
                insert_frame(connection, name, table)
            mark_complete(connection, subject, fingerprint)
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise


def _write_support(connection, predictors, channels, time_bins) -> None:
    if not table_exists(connection, "predictors"):
        insert_frame(connection, "predictors", predictors)
        insert_frame(connection, "channels", channels)
        insert_frame(connection, "time_bins", time_bins)
        return
    require_equal_frame(connection, "predictors", predictors)
    require_equal_frame(connection, "channels", channels, key="channel")
    require_equal_frame(connection, "time_bins", time_bins)


# ---------------------------------------------------------------------------
# Hierarchical file (estimate_hierarchical_slopes)


def write_hierarchical(
    path: Path,
    *,
    mveeg_version: str,
    seed: int,
    config: dict[str, object],
    fingerprint: str,
    subjects: dict[str, str],
    support: dict[str, pd.DataFrame],
    tables: dict[str, pd.DataFrame],
) -> None:
    """Replace the whole hierarchical result in one transaction.

    ``subjects`` maps every pooled subject to its input fingerprint;
    ``support`` holds trials, predictors, channels, time_bins and priors.
    """

    require_trial_prefix(support["trials"], TRIAL_PREFIX)
    for name, table in tables.items():
        require_columns(table, RESULT_COLUMNS[name], table_name=name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(path)) as connection:
        connection.execute("BEGIN TRANSACTION")
        try:
            created = None
            if table_exists(connection, "analysis"):
                row = connection.execute("SELECT created FROM analysis").fetchone()
                created = row[0] if row else None
            _drop_all(connection)
            _create_analysis(
                connection,
                mveeg_version=mveeg_version,
                seed=seed,
                config=config,
                fingerprint=fingerprint,
                created=created,
            )
            create_subjects_table(connection)
            timestamp = now()
            for subject, value in subjects.items():
                connection.execute(
                    "INSERT INTO subjects VALUES (?, 'complete', ?, NULL, ?)",
                    [subject, value, timestamp],
                )
            for name in ("trials", "predictors", "channels", "time_bins", "priors"):
                insert_frame(connection, name, support[name])
            for name, table in tables.items():
                insert_frame(connection, name, table)
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise


# ---------------------------------------------------------------------------
# Trial scores of the expression file


def read_expression_scores(
    path: Path, *, component: str, segments: dict[str, list[float]]
) -> dict[str, object]:
    """Configuration, trials, trial scores and channel noise of the complete subjects.

    ``scores`` has one row per trial and time bin (``time``) or, with
    ``segments``, per trial and segment (``segment``): each trial's scores
    averaged over the bins whose centers lie in the segment.
    """

    row = read_analysis(path, recompute="changed") if path.exists() else None
    config = json.loads(row["config"]) if row is not None else {}
    if config.get("analysis") != "expression":
        raise ValueError(f"{path} is not a result of estimate_expression().")
    complete = "SELECT subject_index FROM subjects WHERE status = 'complete'"
    with duckdb.connect(str(path), read_only=True) as connection:
        if not table_exists(connection, "expression_subjects"):
            raise ValueError(f"{path} has no scored subjects; run estimate_expression().")
        trials = connection.execute(
            f"SELECT * FROM trials WHERE subject_index IN ({complete})"
        ).df()
        noise = connection.execute(
            f"SELECT * FROM channel_noise_subjects WHERE subject_index IN ({complete}) "
            "ORDER BY subject_index, time"
        ).df()
        scores = f"""
            SELECT subject_index, epoch_index, time, expression FROM expression_subjects
            WHERE component = ? AND subject_index IN ({complete})
        """
        if not segments:
            frame = connection.execute(
                f"SELECT * FROM ({scores}) ORDER BY time, subject_index, epoch_index",
                [component],
            ).df()
        else:
            times = np.array(
                [time for (time,) in connection.execute("SELECT time FROM time_bins").fetchall()]
            )
            frames = []
            for name, (start, end) in segments.items():
                if not ((times >= start) & (times <= end)).any():
                    raise ValueError(
                        f"Segment {name!r} ({start}, {end}) ms contains no time bin center."
                    )
                frames.append(
                    connection.execute(
                        f"""
                        SELECT subject_index, epoch_index, ? AS segment,
                            AVG(expression) AS expression
                        FROM ({scores}) WHERE time BETWEEN ? AND ?
                        GROUP BY subject_index, epoch_index
                        ORDER BY subject_index, epoch_index
                        """,
                        [name, component, start, end],
                    ).df()
                )
            frame = pd.concat(frames, ignore_index=True)
    if frame.empty:
        raise ValueError(
            f"component {component!r} is not a component of formula {config['formula']!r}."
        )
    return {"config": config, "trials": trials, "scores": frame, "noise": noise}


__all__ = [
    "completed_subjects",
    "initialize_subject_store",
    "mark_failed",
    "mark_pending",
    "priors_table",
    "read_analysis",
    "read_expression_scores",
    "result_path",
    "subject_state",
    "write_hierarchical",
    "write_subject",
]
