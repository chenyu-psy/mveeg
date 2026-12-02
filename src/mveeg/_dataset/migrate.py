"""Private one-time conversion of schema 2 datasets to schema 3.

Development helper, not public API. Schema 3 stores each subject's trial
table once, as typed Parquet, keeps only identity in the FIF metadata, and
places subject files directly in ``sub-<id>/``. Rebuilding cannot replace
this conversion because rebuilding deletes artifact sidecars and the manual
review decisions they hold. Convert a prepared root before the preprocessed
roots built from it.
"""

from __future__ import annotations

import shutil
import tempfile
import warnings
from pathlib import Path, PurePosixPath

import mne
import pandas as pd

from .._provenance import fingerprint_files
from .manifest import (
    DATASET_SCHEMA_VERSION,
    MANIFEST_COLUMNS,
    read_json,
    relative_paths,
    single_value,
)
from .metadata import normalize_identity
from .store import (
    publish_transaction,
    recover_transaction,
    write_epochs_identity_atomic,
    write_json_atomic,
    write_table_atomic,
    write_trials_atomic,
)
from .trials import (
    canonicalize,
    logical_type,
    merge_subject_types,
    schema_entries,
    subject_types,
    trial_columns,
)

_SCHEMA2_PATHS = ("epochs_path", "events_path", "eeg_json_path", "artifacts_path")


def migrate_schema2(root: str | Path) -> Path:
    """Convert one schema 2 dataset root in place and return its path.

    Trial values come from ``events.tsv`` and column types from the FIF
    metadata, which kept text such as ``"0042"`` as text. Artifact sidecars,
    AutoReject state, and ``subject_selection.tsv`` are kept unchanged. A
    preprocessed root gets fresh input fingerprints from its converted source,
    so ``recompute="changed"`` does not treat every subject as changed.
    Nothing is recomputed. The live root is replaced in one transaction.
    """

    root = Path(root).expanduser().resolve()
    recover_transaction(root)
    provenance = read_json(root / "provenance.json")
    if provenance.get("schema_version") != 2:
        raise ValueError(
            f"{root} has dataset schema {provenance.get('schema_version')!r}; "
            "only schema 2 can be converted."
        )
    manifest = _read_schema2_manifest(root)
    task = single_value(manifest, "task")
    stage = single_value(manifest, "stage")
    source = _converted_source(provenance) if stage == "preprocessed" else None

    stage_root = Path(tempfile.mkdtemp(prefix=f".{root.name}.mveeg-stage-", dir=root.parent))
    try:
        rows = []
        types = {}
        old_relatives: set[Path] = set()
        for row in manifest.to_dict(orient="records"):
            subject = str(row["subject_index"])
            new = relative_paths(subject, task, stage)
            old = {column: str(row[column]).strip() for column in _SCHEMA2_PATHS}
            old_relatives.update(
                Path(*PurePosixPath(value).parts) for value in old.values() if value
            )

            epochs = mne.read_epochs(root / old["epochs_path"], preload=True, verbose="ERROR")
            trials = _schema2_trial_table(epochs, root / old["events_path"], subject)
            types[subject] = subject_types(trials, context=f"Subject {subject} trial table")
            merge_subject_types(types)
            write_trials_atomic(
                canonicalize(trials, types[subject]), stage_root / new["trials_path"]
            )
            with mne.use_log_level("ERROR"):
                epochs.metadata = trials
            write_epochs_identity_atomic(epochs, stage_root / new["epochs_path"])
            del epochs

            _copy(root / old["eeg_json_path"], stage_root / new["eeg_json_path"])
            artifacts_path = ""
            if old["artifacts_path"]:
                _copy(root / old["artifacts_path"], stage_root / new["artifacts_path"])
                artifacts_path = new["artifacts_path"]
            old_quality = (root / old["epochs_path"]).parent / (
                f"sub-{subject}_task-{task}_desc-autoreject.npz"
            )
            if old_quality.exists():
                old_relatives.add(old_quality.relative_to(root))
                _copy(old_quality, stage_root / f"sub-{subject}" / old_quality.name)

            input_fingerprint = str(row["input_fingerprint"])
            if source is not None:
                input_fingerprint = _source_fingerprint(source, subject)
            rows.append(
                {
                    **{column: row[column] for column in MANIFEST_COLUMNS if column in row},
                    "epochs_path": new["epochs_path"],
                    "trials_path": new["trials_path"],
                    "eeg_json_path": new["eeg_json_path"],
                    "artifacts_path": artifacts_path,
                    "input_fingerprint": input_fingerprint,
                }
            )

        schema = merge_subject_types(types)
        provenance = {
            **provenance,
            "schema_version": DATASET_SCHEMA_VERSION,
            "trial_columns": schema_entries(schema),
        }
        write_json_atomic(provenance, stage_root / "provenance.json")
        shutil.copy2(root / "dataset_description.json", stage_root / "dataset_description.json")
        new_manifest = pd.DataFrame(rows).loc[:, MANIFEST_COLUMNS]
        write_table_atomic(new_manifest, stage_root / "manifest.tsv")
    except Exception:
        shutil.rmtree(stage_root, ignore_errors=True)
        raise

    publish_transaction(root, stage_root, delete_relatives=sorted(old_relatives))
    for directory in sorted(root.glob("sub-*/eeg")):
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
    return root


def _read_schema2_manifest(root: Path) -> pd.DataFrame:
    columns = [column if column != "trials_path" else "events_path" for column in MANIFEST_COLUMNS]
    manifest = pd.read_csv(
        root / "manifest.tsv",
        sep="\t",
        keep_default_na=False,
        dtype={column: str for column in columns[:9]},
    )
    missing = [column for column in columns if column not in manifest]
    if missing:
        raise ValueError(f"Schema 2 manifest in {root} is missing columns: {missing}.")
    return manifest


def _schema2_trial_table(epochs: mne.BaseEpochs, events_path: Path, subject: str) -> pd.DataFrame:
    """Combine FIF column types with ``events.tsv`` values.

    The FIF copy keeps text as text but may round floats; ``events.tsv`` keeps
    floats exactly but reads digit text as numbers. Floats therefore come from
    ``events.tsv`` and every other column from the FIF metadata.
    """

    if epochs.metadata is None:
        raise ValueError(f"Subject {subject}: epochs file has no metadata.")
    fif = normalize_identity(epochs.metadata, context=f"Subject {subject} FIF metadata")
    events = normalize_identity(
        pd.read_csv(events_path, sep="\t", dtype={"subject_index": "string"}),
        context=f"Subject {subject} events.tsv",
    )
    if list(fif.columns) != list(events.columns) or len(fif) != len(events):
        raise ValueError(f"Subject {subject}: FIF metadata and events.tsv differ in shape.")
    if not fif["epoch_index"].equals(events["epoch_index"]):
        raise ValueError(f"Subject {subject}: FIF metadata and events.tsv differ in trial order.")
    trials = fif.copy()
    for column in trial_columns(fif):
        if logical_type(fif[column]) == "float":
            trials[column] = pd.to_numeric(events[column], errors="raise").astype(float)
    return trials


def _converted_source(provenance: dict[str, object]) -> Path | None:
    source = provenance.get("source_dataset")
    if not source or not Path(str(source)).exists():
        warnings.warn(
            "The source dataset of this preprocessed root is unavailable, so its saved input "
            "fingerprints are kept; recompute='changed' may then redo preprocessing.",
            stacklevel=3,
        )
        return None
    source = Path(str(source))
    if read_json(source / "provenance.json").get("schema_version") != DATASET_SCHEMA_VERSION:
        raise RuntimeError(
            f"Convert the source dataset {source} first; this preprocessed root's input "
            "fingerprints are computed from the converted source files."
        )
    return source


def _source_fingerprint(source: Path, subject: str) -> str:
    """Repeat preprocessing's input fingerprint on the converted source files."""

    manifest = pd.read_csv(source / "manifest.tsv", sep="\t", keep_default_na=False, dtype=str)
    rows = manifest.loc[manifest["subject_index"].eq(subject)]
    if len(rows) != 1:
        raise KeyError(f"Subject {subject} is not in the source dataset {source}.")
    row = rows.iloc[0]
    paths = [source / row[column] for column in ("epochs_path", "trials_path", "eeg_json_path")]
    return fingerprint_files(paths, root=source)


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
