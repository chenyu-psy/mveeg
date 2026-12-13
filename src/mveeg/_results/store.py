"""Mechanical DuckDB operations shared by result writers."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pandas as pd

from .._dataset.metadata import IDENTITY_COLUMNS
from .._dataset.trials import logical_type, validate_trial_names
from .._provenance import jsonable, settings_fingerprint


def normalize_result_path(file: str | Path, *, analysis: str) -> Path:
    """Normalize a caller-provided DuckDB result path, appending ``.duckdb`` if needed."""

    path = Path(file).expanduser()
    if path.suffix != ".duckdb":
        # Append rather than replace, so names like "load_tmin-0.2" keep their dots.
        path = path.with_name(path.name + ".duckdb")
    return path.resolve()


def table_exists(connection: duckdb.DuckDBPyConnection, table_name: str) -> bool:
    """Return whether a main-schema table exists."""

    return bool(
        connection.execute(
            "SELECT COUNT(*) FROM information_schema.tables "
            "WHERE table_schema = 'main' AND table_name = ?",
            [table_name],
        ).fetchone()[0]
    )


def table_names(connection: duckdb.DuckDBPyConnection) -> list[str]:
    """Return all main-schema table names."""

    return [
        row[0]
        for row in connection.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
        ).fetchall()
    ]


def read_analysis_row(
    path: Path,
    *,
    analysis: str,
    columns: tuple[str, ...],
    schema_version: int,
    recompute: str,
) -> dict[str, object] | None:
    """Read the single analysis row of an existing result file.

    A file of another schema is an error unless ``recompute='all'``, which
    returns a placeholder row so the file is replaced.
    """

    if not path.exists():
        return None
    with duckdb.connect(str(path), read_only=True) as connection:
        if not table_exists(connection, "analysis"):
            raise ValueError(f"Existing DuckDB file is not an mveeg {analysis} result.")
        names = [row[1] for row in connection.execute("PRAGMA table_info('analysis')").fetchall()]
        values = connection.execute("SELECT * FROM analysis").fetchall()
        if len(values) != 1:
            raise ValueError(f"The {analysis} analysis table must contain exactly one row.")
    row = dict(zip(names, values[0], strict=True))
    if tuple(row) == columns and row.get("schema_version") == schema_version:
        return row
    if recompute == "all":
        return {"fingerprint": None, "seed": None, "config": None}
    raise ValueError(
        f"The result file has {analysis} result schema {row.get('schema_version')}; this "
        f"mveeg release writes schema {schema_version}. Use another file or recompute='all'."
    )


def check_analysis_settings(
    path: Path,
    existing: dict[str, object] | None,
    config: dict[str, object],
    recompute: str,
) -> tuple[str, bool]:
    """Settings fingerprint of ``config`` and whether the existing file must be replaced.

    Settings that differ only in mveeg version or dataset location keep the
    file and update its stored fingerprint; other differences need
    ``recompute='all'``.
    """

    analysis_fingerprint = settings_fingerprint(config)
    if (
        existing is not None
        and existing["fingerprint"] is not None
        and existing["fingerprint"] != analysis_fingerprint
        and settings_fingerprint(existing["config"]) == analysis_fingerprint
    ):
        update_analysis_fingerprint(path, analysis_fingerprint)
        existing["fingerprint"] = analysis_fingerprint
    reset = existing is not None and existing["fingerprint"] != analysis_fingerprint
    if reset and recompute != "all":
        raise ValueError(
            "Existing result file uses incompatible analysis settings; "
            "use another file or recompute='all'."
        )
    return analysis_fingerprint, reset


def create_analysis(
    connection: duckdb.DuckDBPyConnection,
    *,
    columns: tuple[str, ...],
    schema_version: int,
    mveeg_version: str,
    seed: int,
    config: dict[str, object],
    fingerprint: str,
    model_columns: Mapping[str, tuple[str, object]] | None = None,
    created: str | None = None,
) -> None:
    """Create the analysis table and its single row if the file has none.

    ``model_columns`` maps a model's own analysis columns, placed after
    ``mveeg_version``, to their DuckDB type and value; JSON values are
    serialized here. The resulting column names must equal ``columns``, the
    model's documented analysis columns.
    """

    model_columns = dict(model_columns or {})
    definitions = [
        ("schema_version", "INTEGER"),
        ("mveeg_version", "VARCHAR"),
        *[(name, kind) for name, (kind, _value) in model_columns.items()],
        ("seed", "BIGINT"),
        ("config", "JSON"),
        ("fingerprint", "VARCHAR"),
        ("created", "VARCHAR"),
        ("updated", "VARCHAR"),
    ]
    if tuple(name for name, _kind in definitions) != columns:
        raise ValueError(
            f"Analysis columns {[name for name, _kind in definitions]} differ from the "
            f"model's analysis columns {list(columns)}."
        )
    definition = ", ".join(f"{name} {kind}" for name, kind in definitions)
    connection.execute(f"CREATE TABLE IF NOT EXISTS analysis ({definition})")
    if connection.execute("SELECT COUNT(*) FROM analysis").fetchone()[0] > 0:
        return
    model_values = [
        json.dumps(jsonable(value)) if kind == "JSON" and value is not None else value
        for kind, value in model_columns.values()
    ]
    timestamp = now()
    values = [
        schema_version,
        mveeg_version,
        *model_values,
        seed,
        json.dumps(jsonable(config), sort_keys=True),
        fingerprint,
        created or timestamp,
        timestamp,
    ]
    placeholders = ", ".join("?::JSON" if kind == "JSON" else "?" for _name, kind in definitions)
    connection.execute(f"INSERT INTO analysis VALUES ({placeholders})", values)


def drop_all(connection: duckdb.DuckDBPyConnection) -> None:
    """Drop every view and table of the main schema."""

    for (view,) in connection.execute(
        "SELECT view_name FROM duckdb_views() WHERE NOT internal AND schema_name = 'main'"
    ).fetchall():
        connection.execute(f'DROP VIEW "{view}"')
    for table in table_names(connection):
        connection.execute(f'DROP TABLE "{table}"')


def initialize_result_file(
    path: Path,
    *,
    columns: tuple[str, ...],
    schema_version: int,
    mveeg_version: str,
    seed: int,
    config: dict[str, object],
    fingerprint: str,
    reset: bool,
    model_columns: Mapping[str, tuple[str, object]] | None = None,
    support: Mapping[str, pd.DataFrame] | None = None,
) -> None:
    """Create, or with ``reset`` replace, a file saved one subject at a time.

    Creates the analysis and subjects tables and any ``support`` table the
    file does not have yet.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(path)) as connection:
        connection.execute("BEGIN TRANSACTION")
        try:
            if reset:
                drop_all(connection)
            create_analysis(
                connection,
                columns=columns,
                schema_version=schema_version,
                mveeg_version=mveeg_version,
                seed=seed,
                config=config,
                fingerprint=fingerprint,
                model_columns=model_columns,
            )
            create_subjects_table(connection)
            for name, frame in (support or {}).items():
                if not table_exists(connection, name):
                    insert_frame(connection, name, frame)
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise


def write_subject_transaction(
    path: Path,
    *,
    subject: str,
    fingerprint: str,
    trials: pd.DataFrame,
    trial_prefix: tuple[str, ...],
    tables: Mapping[str, pd.DataFrame],
    columns: Mapping[str, tuple[str, ...]],
    write_support: Callable[[duckdb.DuckDBPyConnection], None],
) -> None:
    """Write one complete subject and mark it complete in one transaction.

    ``columns`` gives each result table's fixed columns; ``write_support``
    creates the model's shared support tables on the first subject and checks
    them on later ones.
    """

    require_trial_prefix(trials, trial_prefix)
    for name, table in tables.items():
        require_columns(table, columns[name], table_name=name)
    with duckdb.connect(str(path)) as connection:
        connection.execute("BEGIN TRANSACTION")
        try:
            write_support(connection)
            insert_frame(connection, "trials", trials)
            for name, table in tables.items():
                insert_frame(connection, name, table)
            mark_complete(connection, subject, fingerprint)
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise


def update_analysis_fingerprint(path: Path, fingerprint: str) -> None:
    """Replace the stored analysis fingerprint for compatible existing settings."""

    with duckdb.connect(str(path)) as connection:
        connection.execute("UPDATE analysis SET fingerprint = ?", [fingerprint])


def create_subjects_table(connection: duckdb.DuckDBPyConnection) -> None:
    """Create the common subject-state table."""

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS subjects (
            subject_index VARCHAR,
            status VARCHAR,
            fingerprint VARCHAR,
            reason VARCHAR,
            updated VARCHAR
        )
        """
    )


def subject_state(path: Path) -> dict[str, tuple[str, str | None]]:
    """Return saved status and input fingerprint by subject index."""

    if not path.exists():
        return {}
    with duckdb.connect(str(path), read_only=True) as connection:
        if not table_exists(connection, "subjects"):
            return {}
        rows = connection.execute(
            "SELECT subject_index, status, fingerprint FROM subjects"
        ).fetchall()
    return {str(subject): (str(status), fingerprint) for subject, status, fingerprint in rows}


def mark_pending(
    path: Path,
    subject_index: str,
    fingerprint: str,
    *,
    subject_tables: tuple[str, ...],
) -> None:
    """Delete stale subject rows and mark a new transaction pending."""

    with duckdb.connect(str(path)) as connection:
        connection.execute("BEGIN TRANSACTION")
        try:
            _delete_subject_rows(connection, subject_index, subject_tables)
            connection.execute(
                "INSERT INTO subjects VALUES (?, 'pending', ?, NULL, ?)",
                [subject_index, fingerprint, now()],
            )
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise


def delete_subject(path: Path, subject_index: str, *, subject_tables: tuple[str, ...]) -> None:
    """Atomically remove a subject's results and state without scheduling work."""

    with duckdb.connect(str(path)) as connection:
        connection.execute("BEGIN TRANSACTION")
        try:
            _delete_subject_rows(connection, subject_index, subject_tables)
            connection.execute("UPDATE analysis SET updated = ?", [now()])
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise


def _delete_subject_rows(
    connection: duckdb.DuckDBPyConnection,
    subject_index: str,
    subject_tables: tuple[str, ...],
) -> None:
    for table in subject_tables:
        if table_exists(connection, table):
            connection.execute(f'DELETE FROM "{table}" WHERE subject_index = ?', [subject_index])
    connection.execute("DELETE FROM subjects WHERE subject_index = ?", [subject_index])


def mark_failed(
    path: Path,
    subject_index: str,
    fingerprint: str,
    reason: str,
    *,
    subject_tables: tuple[str, ...],
) -> None:
    """Delete a subject's result rows and record its failure atomically."""

    with duckdb.connect(str(path)) as connection:
        connection.execute("BEGIN TRANSACTION")
        try:
            _delete_subject_rows(connection, subject_index, subject_tables)
            connection.execute(
                "INSERT INTO subjects VALUES (?, 'failed', ?, ?, ?)",
                [subject_index, fingerprint, reason, now()],
            )
            connection.execute("UPDATE analysis SET updated = ?", [now()])
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise


def mark_complete(
    connection: duckdb.DuckDBPyConnection,
    subject_index: str,
    fingerprint: str,
) -> None:
    """Mark a subject complete within its active write transaction."""

    connection.execute("DELETE FROM subjects WHERE subject_index = ?", [subject_index])
    connection.execute(
        "INSERT INTO subjects VALUES (?, 'complete', ?, NULL, ?)",
        [subject_index, fingerprint, now()],
    )
    connection.execute("UPDATE analysis SET updated = ?", [now()])


def completed_subjects(path: Path) -> int:
    """Return the number of completed subjects."""

    with duckdb.connect(str(path), read_only=True) as connection:
        return int(
            connection.execute(
                "SELECT COUNT(*) FROM subjects WHERE status = 'complete'"
            ).fetchone()[0]
        )


_DUCKDB_TRIAL_TYPES = {
    "VARCHAR": "text",
    "BOOLEAN": "boolean",
    "TINYINT": "integer",
    "SMALLINT": "integer",
    "INTEGER": "integer",
    "BIGINT": "integer",
    "HUGEINT": "integer",
    "UTINYINT": "integer",
    "USMALLINT": "integer",
    "UINTEGER": "integer",
    "UBIGINT": "integer",
    "FLOAT": "float",
    "DOUBLE": "float",
}


def require_matching_trial_types(path: Path, trials: pd.DataFrame) -> None:
    """Require a subject's trial rows to fit the saved ``trials`` table.

    Run before model fitting, so a subject stops before any work instead of
    failing or being cast silently when it is saved: column names must be
    unique ignoring case, and each column must have the saved column's type.
    Columns without values in this subject are not compared.
    """

    validate_trial_names(
        [column for column in trials.columns if column not in IDENTITY_COLUMNS],
        context="Result trial table",
    )
    if not path.exists():
        return
    with duckdb.connect(str(path)) as connection:
        if not table_exists(connection, "trials"):
            return
        saved = {
            row[1]: _DUCKDB_TRIAL_TYPES.get(str(row[2]).upper())
            for row in connection.execute("PRAGMA table_info('trials')").fetchall()
        }
    for column in trials.columns:
        saved_type = saved.get(column)
        current_type = logical_type(trials[column])
        if saved_type is None or current_type is None or saved_type == current_type:
            continue
        raise ValueError(
            f"Trial column {column!r} is {current_type} for this subject but {saved_type} in "
            "the result file's earlier subjects. Make transform_metadata() return one type "
            "for every subject."
        )


def insert_frame(
    connection: duckdb.DuckDBPyConnection,
    table_name: str,
    frame: pd.DataFrame,
) -> None:
    """Create or append a frame by matching existing columns by name."""

    if len(frame) == 0:
        return
    connection.register("_mveeg_rows", frame)
    try:
        if not table_exists(connection, table_name):
            connection.execute(f'CREATE TABLE "{table_name}" AS SELECT * FROM _mveeg_rows')
            return
        columns = [
            row[1] for row in connection.execute(f"PRAGMA table_info('{table_name}')").fetchall()
        ]
        if len(columns) != len(frame.columns) or set(columns) != set(frame.columns):
            raise ValueError(
                f"{table_name} columns changed between subjects: "
                f"saved={columns}, new={list(frame.columns)}."
            )
        names = ", ".join(f'"{column}"' for column in columns)
        connection.execute(f'INSERT INTO "{table_name}" ({names}) SELECT {names} FROM _mveeg_rows')
    finally:
        connection.unregister("_mveeg_rows")


def require_equal_frame(
    connection: duckdb.DuckDBPyConnection,
    table_name: str,
    expected: pd.DataFrame,
    *,
    key: str | None = None,
) -> None:
    """Require one support table to match earlier subjects.

    Values are compared after the DuckDB round trip, so dtype differences
    (for example int32 versus int64) and float rounding are ignored. With
    ``key``, rows are matched by that column, so row order may differ.
    """

    observed = connection.execute(f'SELECT * FROM "{table_name}"').df()
    expected = expected.reset_index(drop=True)
    if list(observed.columns) != list(expected.columns):
        raise RuntimeError(f"{table_name} differs between subjects.")
    if key is not None:
        if set(observed[key]) != set(expected[key]) or len(observed) != len(expected):
            raise RuntimeError(f"{table_name} differs between subjects.")
        observed = observed.sort_values(key, kind="stable").reset_index(drop=True)
        expected = expected.sort_values(key, kind="stable").reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(
            observed, expected, check_dtype=False, check_exact=False, rtol=1e-9, atol=1e-12
        )
    except AssertionError as error:
        raise RuntimeError(f"{table_name} differs between subjects.") from error


def require_columns(
    frame: pd.DataFrame,
    expected: tuple[str, ...],
    *,
    table_name: str,
) -> None:
    """Require exact fixed-result columns and order."""

    if tuple(frame.columns) != expected:
        raise ValueError(
            f"{table_name} has invalid columns: expected={list(expected)}, "
            f"observed={list(frame.columns)}."
        )


def require_trial_prefix(frame: pd.DataFrame, prefix: tuple[str, ...]) -> None:
    """Require canonical identity and model columns before dynamic metadata."""

    observed = tuple(frame.columns[: len(prefix)])
    if observed != prefix:
        raise ValueError(f"trials must begin with {list(prefix)}, observed {list(observed)}.")


def now() -> str:
    """Return the current UTC timestamp."""

    return datetime.now(UTC).isoformat()
