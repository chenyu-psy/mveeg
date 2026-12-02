"""Tests for the private schema 2 to schema 3 dataset conversion."""

import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest

from mveeg._dataset.manifest import relative_paths
from mveeg._dataset.migrate import migrate_schema2
from mveeg._provenance import fingerprint_files
from mveeg.prep import open_pipeline

FLOATS = [0.8275291992661313, 0.593530612259512]


def _schema2_root(root: Path, *, stage: str, source: Path | None = None) -> Path:
    """Write a schema 2 root as mveeg 0.4 did: eeg/ folders, FIF + events.tsv."""

    rows = []
    for subject in ("001", "002"):
        eeg_dir = root / f"sub-{subject}" / "eeg"
        eeg_dir.mkdir(parents=True)
        stem = f"sub-{subject}_task-task"
        metadata = pd.DataFrame(
            {
                "subject_index": [subject] * 2,
                "epoch_index": [0, 1],
                "source_code": ["1801", "007"],
                "value": FLOATS,
                "count": [1, 2],
            }
        )
        info = mne.create_info(["Cz"], sfreq=100, ch_types="eeg")
        events = np.column_stack([np.arange(2) * 10, np.zeros(2, dtype=int), np.ones(2, dtype=int)])
        epochs = mne.EpochsArray(
            np.ones((2, 1, 5)), info, events=events, tmin=0, metadata=metadata, verbose=False
        )
        epochs.save(eeg_dir / f"{stem}_desc-{stage}_epo.fif", verbose=False)
        metadata.to_csv(eeg_dir / f"{stem}_events.tsv", sep="\t", index=False, na_rep="n/a")
        (eeg_dir / f"{stem}_eeg.json").write_text("{}")
        artifacts = ""
        if stage == "preprocessed":
            artifacts = f"sub-{subject}/eeg/{stem}_desc-artifacts.tsv"
            pd.DataFrame(
                {
                    "subject_index": [subject] * 2,
                    "epoch_index": [0, 1],
                    "initial_status": ["accepted", "review"],
                    "final_status": ["accepted", "rejected"],
                    "epoch_reasons": ["", ""],
                    "reviewed": [False, True],
                }
            ).to_csv(root / artifacts, sep="\t", index=False)
            (eeg_dir / f"{stem}_desc-autoreject.npz").write_bytes(b"quality")
        rows.append(
            {
                "subject_index": subject,
                "task": "task",
                "stage": stage,
                "epochs_path": f"sub-{subject}/eeg/{stem}_desc-{stage}_epo.fif",
                "events_path": f"sub-{subject}/eeg/{stem}_events.tsv",
                "eeg_json_path": f"sub-{subject}/eeg/{stem}_eeg.json",
                "artifacts_path": artifacts,
                "input_fingerprint": "old",
                "pipeline_fingerprint": "pipeline",
                "n_epochs": 2,
                "n_channels": 1,
                "sampling_rate": 100.0,
                "tmin": 0.0,
                "tmax": 0.04,
            }
        )
    pd.DataFrame(rows).to_csv(root / "manifest.tsv", sep="\t", index=False)
    provenance = {
        "schema_version": 2,
        "task": "task",
        "stage": stage,
        "pipeline_fingerprint": "pipeline",
        "pipeline": {"kind": "external"},
    }
    if source is not None:
        provenance["source_dataset"] = source.as_posix()
    (root / "provenance.json").write_text(json.dumps(provenance))
    (root / "dataset_description.json").write_text(json.dumps({"Task": "task", "Stage": stage}))
    if stage == "preprocessed":
        (root / "subject_selection.tsv").write_text("subject_index\treason\n002\tPoor signal\n")
    return root


@pytest.fixture
def roots(tmp_path):
    prepared = _schema2_root(tmp_path / "prepared", stage="prepared")
    preprocessed = _schema2_root(tmp_path / "preprocessed", stage="preprocessed", source=prepared)
    return prepared, preprocessed


def test_conversion_keeps_text_floats_and_drops_eeg_folders(roots):
    prepared, _ = roots

    migrate_schema2(prepared)

    dataset = open_pipeline(prepared)
    metadata = dataset.load_epochs("001").metadata
    assert metadata["source_code"].tolist() == ["1801", "007"]
    assert metadata["value"].tolist() == FLOATS
    assert str(metadata["count"].dtype) == "Int64"
    assert not list(prepared.glob("sub-*/eeg"))
    assert not list(prepared.glob("**/*events.tsv"))
    saved = mne.read_epochs(dataset.path_for_subject("001"), preload=False, verbose=False)
    assert list(saved.metadata.columns) == ["subject_index", "epoch_index"]
    provenance = json.loads((prepared / "provenance.json").read_text())
    assert provenance["schema_version"] == 3
    assert provenance["trial_columns"][0] == {"name": "source_code", "type": "text"}


def test_conversion_keeps_review_decisions_selection_and_quality_state(roots):
    prepared, preprocessed = roots
    migrate_schema2(prepared)

    migrate_schema2(preprocessed)

    dataset = open_pipeline(preprocessed)
    artifacts = pd.read_csv(dataset.path_for_subject("001", "artifacts"), sep="\t")
    assert artifacts["final_status"].tolist() == ["accepted", "rejected"]
    assert artifacts["reviewed"].tolist() == [False, True]
    assert (preprocessed / "subject_selection.tsv").read_text().endswith("002\tPoor signal\n")
    assert (preprocessed / "sub-001" / "sub-001_task-task_desc-autoreject.npz").exists()


def test_preprocessed_fingerprints_match_the_converted_source(roots):
    prepared, preprocessed = roots
    migrate_schema2(prepared)

    migrate_schema2(preprocessed)

    manifest = pd.read_csv(preprocessed / "manifest.tsv", sep="\t", dtype=str)
    paths = relative_paths("001", "task", "prepared")
    expected = fingerprint_files(
        [prepared / paths[column] for column in ("epochs_path", "trials_path", "eeg_json_path")],
        root=prepared,
    )
    assert manifest.loc[manifest["subject_index"].eq("001"), "input_fingerprint"].item() == expected


def test_preprocessed_root_requires_its_source_to_be_converted_first(roots):
    _, preprocessed = roots

    with pytest.raises(RuntimeError, match="Convert the source dataset"):
        migrate_schema2(preprocessed)
    assert json.loads((preprocessed / "provenance.json").read_text())["schema_version"] == 2


def test_converted_and_unknown_schemas_are_rejected(roots):
    prepared, _ = roots
    migrate_schema2(prepared)

    with pytest.raises(ValueError, match="only schema 2 can be converted"):
        migrate_schema2(prepared)


def test_schema2_dataset_error_names_the_conversion(roots):
    prepared, _ = roots

    with pytest.raises(ValueError, match="migrate_schema2"):
        open_pipeline(prepared)
