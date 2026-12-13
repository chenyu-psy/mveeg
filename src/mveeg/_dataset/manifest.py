"""Prepared-dataset manifest paths and read contracts."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath

import mne
import pandas as pd

from .._provenance import fingerprint, fingerprint_files
from .metadata import (
    IDENTITY_COLUMNS,
    assign_metadata_variables,
    merge_artifact_metadata,
    normalize_identity,
)
from .trials import SubjectTypes, read_trial_table, schema_from_entries

DATASET_SCHEMA_VERSION = 3
MANIFEST_COLUMNS = [
    "subject_index",
    "task",
    "stage",
    "epochs_path",
    "trials_path",
    "eeg_json_path",
    "artifacts_path",
    "input_fingerprint",
    "pipeline_fingerprint",
    "n_epochs",
    "n_channels",
    "sampling_rate",
    "tmin",
    "tmax",
]
PATH_COLUMNS = {
    "epochs": "epochs_path",
    "trials": "trials_path",
    "eeg_json": "eeg_json_path",
    "artifacts": "artifacts_path",
}


def normalize_subject_index(value: str | int) -> str:
    """Normalize common subject-folder prefixes to a stable index."""

    subject = str(value).strip()
    if subject.startswith("sub-"):
        subject = subject[4:]
    elif subject.startswith("sub") and subject[3:].isdigit():
        subject = subject[3:]
    return validate_entity(subject, "subject_index")


def validate_entity(value: str, name: str) -> str:
    """Validate a compact filename entity."""

    value = str(value)
    if not value or re.fullmatch(r"[A-Za-z0-9]+", value) is None:
        raise ValueError(f"{name} must contain only letters and numbers, got {value!r}.")
    return value


def relative_paths(subject: str, task: str, stage: str) -> dict[str, str]:
    """Build standard root-relative POSIX paths for one subject."""

    stem = f"sub-{subject}_task-{task}_desc-{stage}"
    directory = Path(f"sub-{subject}")
    return {
        "epochs_path": (directory / f"{stem}_epo.fif").as_posix(),
        "trials_path": (directory / f"sub-{subject}_task-{task}_trials.parquet").as_posix(),
        "eeg_json_path": (directory / f"sub-{subject}_task-{task}_eeg.json").as_posix(),
        "artifacts_path": (directory / f"sub-{subject}_task-{task}_desc-artifacts.tsv").as_posix(),
    }


def read_manifest(root: str | Path, *, missing_ok: bool = False) -> pd.DataFrame:
    """Read a manifest with stable identifiers and ordered columns."""

    root = Path(root)
    path = root / "manifest.tsv"
    if not path.exists():
        if missing_ok:
            return pd.DataFrame(columns=MANIFEST_COLUMNS)
        raise FileNotFoundError(f"No mveeg manifest found at {path}.")
    manifest = pd.read_csv(
        path,
        sep="\t",
        keep_default_na=False,
        dtype={column: str for column in MANIFEST_COLUMNS[:9]},
    )
    missing = [column for column in MANIFEST_COLUMNS if column not in manifest]
    if missing:
        raise ValueError(f"Dataset manifest is missing columns: {missing}.")
    manifest = manifest.loc[:, MANIFEST_COLUMNS]
    if manifest["subject_index"].duplicated().any():
        duplicates = manifest.loc[
            manifest["subject_index"].duplicated(False), "subject_index"
        ].tolist()
        raise ValueError(f"Manifest has duplicate subject_index values: {duplicates}")
    return manifest


def single_value(table: pd.DataFrame, column: str) -> str:
    """Return one required dataset-wide manifest value."""

    values = table[column].astype(str).unique()
    if len(values) != 1:
        raise ValueError(f"Manifest must contain one {column!r} value, found {list(values)}.")
    return str(values[0])


def load_validated_manifest(root: str | Path) -> pd.DataFrame:
    """Validate the complete dataset contract without loading signal data."""

    root = Path(root).expanduser().resolve()
    provenance = read_json(root / "provenance.json")
    validate_schema_version(provenance)
    manifest = read_manifest(root)
    if len(manifest) == 0:
        raise ValueError(f"Dataset manifest is empty: {root / 'manifest.tsv'}.")
    description = read_json(root / "dataset_description.json")
    task = single_value(manifest, "task")
    stage = single_value(manifest, "stage")
    pipeline_fingerprint = single_value(manifest, "pipeline_fingerprint")
    if provenance.get("pipeline_fingerprint") != pipeline_fingerprint:
        raise ValueError("Manifest and provenance contain different pipeline fingerprints.")
    if provenance.get("task") != task or provenance.get("stage") != stage:
        raise ValueError("Manifest and provenance disagree on task or processing stage.")
    if description.get("Task") != task or description.get("Stage") != stage:
        raise ValueError("Manifest and dataset_description disagree on task or stage.")
    return manifest


def subject_paths(
    root: str | Path,
    subject_index: str | int,
) -> dict[str, Path | None]:
    """Resolve one manifest row to root-contained paths."""

    root = Path(root).expanduser().resolve()
    subject = normalize_subject_index(subject_index)
    manifest = read_manifest(root)
    rows = manifest.loc[manifest["subject_index"].astype(str).eq(subject)]
    if len(rows) != 1:
        raise KeyError(f"subject_index {subject!r} is not present exactly once in manifest.tsv.")
    row = rows.iloc[0]
    output: dict[str, Path | None] = {}
    for column in PATH_COLUMNS.values():
        raw = str(row[column]).strip()
        if not raw:
            output[column] = None
            continue
        relative = PurePosixPath(raw)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Manifest paths must remain inside dataset root: {raw}")
        output[column] = root.joinpath(*relative.parts)
    return output


def validate_schema_version(provenance: dict[str, object]) -> None:
    """Reject datasets written in another storage format."""

    schema_version = provenance.get("schema_version")
    if schema_version == DATASET_SCHEMA_VERSION:
        return
    message = f"Dataset schema {schema_version!r} is unsupported by mveeg schema "
    message += f"{DATASET_SCHEMA_VERSION}."
    if schema_version == 2:
        message += (
            " Convert it once with "
            "mveeg._dataset.migrate.migrate_schema2(root), which keeps artifact labels "
            "and review decisions, or rebuild it."
        )
    else:
        message += " Rebuild it."
    raise ValueError(message)


def read_trial_schema(root: str | Path) -> SubjectTypes:
    """Return the dataset's trial-column schema from ``provenance.json``."""

    provenance = read_json(Path(root) / "provenance.json")
    validate_schema_version(provenance)
    entries = provenance.get("trial_columns")
    if not isinstance(entries, list):
        raise ValueError(f"provenance.json in {root} has no trial_columns schema.")
    return schema_from_entries(entries)


def load_subject_trials(root: str | Path, subject_index: str | int) -> pd.DataFrame:
    """Load one subject's typed trial table without artifact fields."""

    subject = normalize_subject_index(subject_index)
    paths = subject_paths(root, subject)
    trials = read_trial_table(
        required_file(paths["trials_path"], "trials"), read_trial_schema(root)
    )
    if set(trials["subject_index"]) != {subject}:
        raise ValueError(f"Trial table contains subject_index values other than {subject!r}.")
    return trials


def attach_trials(epochs: mne.BaseEpochs, trials: pd.DataFrame, *, context: str) -> None:
    """Check that the FIF identity matches the trial table, then attach the table."""

    if epochs.metadata is None or not set(IDENTITY_COLUMNS).issubset(epochs.metadata.columns):
        raise ValueError(f"{context}: epochs file has no identity metadata.")
    identity = normalize_identity(
        epochs.metadata.loc[:, list(IDENTITY_COLUMNS)], context=f"{context} epochs"
    )
    same = len(identity) == len(trials) and all(
        identity[column].astype(str).tolist() == trials[column].astype(str).tolist()
        for column in IDENTITY_COLUMNS
    )
    if not same:
        raise ValueError(
            f"{context}: the trial table and epochs file list different epochs or a "
            "different order."
        )
    with mne.use_log_level("ERROR"):
        epochs.metadata = trials


def load_subject_epochs_and_metadata(
    root: str | Path,
    subject_index: str | int,
    *,
    preload: bool,
) -> tuple[mne.Epochs, pd.DataFrame]:
    """Load one subject's epochs and typed trial table, merging artifact fields."""

    subject = normalize_subject_index(subject_index)
    paths = subject_paths(root, subject)
    epochs_path = required_file(paths["epochs_path"], "epochs")
    epochs = mne.read_epochs(epochs_path, preload=preload, verbose="ERROR")
    trials = load_subject_trials(root, subject)
    attach_trials(epochs, trials, context=f"Subject {subject}")
    return epochs, merge_artifacts(trials, paths["artifacts_path"])


def load_subject_metadata(root: str | Path, subject_index: str | int) -> pd.DataFrame:
    """Load the typed trial table and optional artifact fields without signal data."""

    paths = subject_paths(root, subject_index)
    return merge_artifacts(load_subject_trials(root, subject_index), paths["artifacts_path"])


def subject_input_fingerprint(
    root: Path,
    manifest: pd.DataFrame,
    subject: str,
    metadata_variables: Mapping[str, Callable[[pd.DataFrame], object]],
) -> str:
    """Fingerprint one subject's analysis input.

    Covers the subject's manifest fingerprints, the size and modification time
    of its files, and the values of the registered metadata variables, so a
    subject is refit when its data or a ``transform_metadata()`` result change.
    """

    row = manifest.loc[manifest["subject_index"].astype(str).eq(subject)].iloc[0]
    paths = [
        path for path in subject_paths(root, subject).values() if path is not None and path.exists()
    ]
    variables = None
    if metadata_variables:
        metadata = load_subject_metadata(root, subject)
        metadata = assign_metadata_variables(metadata, metadata_variables)
        names = list(metadata_variables)
        table = metadata.loc[:, names]
        variables = {
            "columns": names,
            "dtypes": [str(table[name].dtype) for name in names],
            "values": table.to_json(orient="split", date_format="iso", double_precision=15),
        }
    return fingerprint(
        {
            "manifest_input": row["input_fingerprint"],
            "manifest_pipeline": row["pipeline_fingerprint"],
            "files": fingerprint_files(paths, root=root),
            "metadata_variables": variables,
        }
    )


def merge_artifacts(trials: pd.DataFrame, artifacts_path: Path | None) -> pd.DataFrame:
    """Merge the artifact sidecar's summary fields when the subject has one."""

    if artifacts_path is None:
        return trials
    artifacts = pd.read_csv(
        required_file(artifacts_path, "artifacts"),
        sep="\t",
        dtype={"subject_index": "string"},
    )
    return merge_artifact_metadata(trials, artifacts)


def read_json(path: str | Path, *, missing_ok: bool = False) -> dict[str, object]:
    """Read one JSON object."""

    path = Path(path)
    if not path.exists():
        if missing_ok:
            return {}
        raise FileNotFoundError(path)
    with path.open("r") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def required_file(path: Path | None, label: str) -> Path:
    """Return an existing required path."""

    if path is None or not path.is_file():
        raise FileNotFoundError(f"Subject {label} file not found: {path}")
    return path
