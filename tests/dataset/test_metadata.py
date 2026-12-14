"""Tests for the shared dataset-root metadata contract."""

from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest

from mveeg import prep
from mveeg._dataset.manifest import load_subject_epochs_and_metadata, read_trial_schema
from mveeg._dataset.metadata import assign_metadata_variables
from mveeg._dataset.trials import read_trial_table, write_trial_table
from mveeg._provenance import fingerprint, fingerprint_files, jsonable


def test_assign_metadata_variables_builds_columns_in_order():
    metadata = pd.DataFrame(
        {
            "subject_index": ["001", "001"],
            "epoch_index": [0, 1],
            "value": [2, 4],
        }
    )

    output = assign_metadata_variables(
        metadata,
        {
            "double": lambda frame: frame["value"] * 2,
            "centered": lambda frame: frame["double"] - frame["double"].mean(),
        },
    )

    assert output["double"].tolist() == [4, 8]
    assert output["centered"].tolist() == [-2.0, 2.0]
    assert list(metadata.columns) == ["subject_index", "epoch_index", "value"]


def test_assign_metadata_variables_requires_one_trial_aligned_column():
    metadata = pd.DataFrame({"subject_index": ["001", "001"], "epoch_index": [0, 1]})

    with pytest.raises(ValueError, match="returned 1 values for 2 trials"):
        assign_metadata_variables(metadata, {"bad": lambda frame: [1]})
    with pytest.raises(TypeError, match="not a DataFrame"):
        assign_metadata_variables(metadata, {"bad": lambda frame: frame[["epoch_index"]]})

    with pytest.raises(ValueError, match="cannot replace subject_index"):
        assign_metadata_variables(metadata, {"subject_index": lambda frame: "changed"})


def test_provenance_accepts_only_stable_data():
    value = {
        "path": Path("data/sub-001"),
        "array": np.array([1, 2], dtype=np.int64),
        "scalar": np.float64(0.5),
    }
    assert jsonable(value) == {
        "path": "data/sub-001",
        "array": [1, 2],
        "scalar": 0.5,
    }
    assert fingerprint(value) == fingerprint(value)

    for unsupported in (lambda: None, object(), {"unordered"}):
        with pytest.raises(TypeError, match="Unsupported provenance value"):
            fingerprint(unsupported)
    with pytest.raises(TypeError, match="keys must be strings or integers"):
        fingerprint({(1, 2): "value"})
    with pytest.raises(ValueError, match="duplicate key"):
        fingerprint({1: "a", "1": "b"})


def test_provenance_accepts_missing_values_and_integer_keys():
    value = {
        np.int64(2): "low",
        6: "high",
        "rt": [0.5, float("nan"), pd.NA],
        "h_freq": float("inf"),
        "l_freq": -np.inf,
    }
    assert jsonable(value) == {
        "2": "low",
        "6": "high",
        "rt": [0.5, None, None],
        "h_freq": "inf",
        "l_freq": "-inf",
    }
    metadata = pd.DataFrame({"rt": [0.4, np.nan], "probe": ["a", None]})
    assert fingerprint(metadata.to_dict(orient="list")) == fingerprint(
        metadata.to_dict(orient="list")
    )


def test_dataset_loader_rejects_artifact_key_mismatch(tmp_path):
    root = _write_dataset(tmp_path)
    artifacts_path = next(root.glob("sub-001/*artifacts.tsv"))
    artifacts = pd.read_csv(artifacts_path, sep="\t", dtype={"subject_index": "string"})
    artifacts.iloc[:-1].to_csv(artifacts_path, sep="\t", index=False)

    with pytest.raises(ValueError, match="exactly the same trial keys"):
        load_subject_epochs_and_metadata(root, "001", preload=False)


def test_dataset_loader_rejects_epochs_that_disagree_with_the_trial_table(tmp_path):
    root = _write_dataset(tmp_path)
    trials_path = next(root.glob("sub-001/*trials.parquet"))
    trials = read_trial_table(trials_path, read_trial_schema(root))
    write_trial_table(trials.iloc[[1, 0, 2, 3]], trials_path)

    with pytest.raises(ValueError, match="list different epochs or a different order"):
        load_subject_epochs_and_metadata(root, "001", preload=False)


def test_dataset_loader_keeps_exact_floats_and_digit_text(tmp_path):
    root = _write_dataset(tmp_path)

    epochs, metadata = load_subject_epochs_and_metadata(root, "001", preload=False)

    assert metadata["continuous_value"].tolist() == CONTINUOUS_VALUES
    assert metadata["source_code"].tolist() == ["0042", "007", "0042", "007"]
    assert epochs.metadata["source_code"].tolist() == ["0042", "007", "0042", "007"]


def test_saved_epochs_hold_only_identity_metadata(tmp_path):
    root = _write_dataset(tmp_path)
    epochs_path = next(root.glob("sub-001/*_epo.fif"))

    saved = mne.read_epochs(epochs_path, preload=False, verbose=False)

    assert list(saved.metadata.columns) == ["subject_index", "epoch_index"]


def test_dataset_loader_does_not_discover_unlisted_artifact_sidecar(tmp_path):
    root = _write_dataset(tmp_path)
    manifest_path = root / "manifest.tsv"
    manifest = pd.read_csv(manifest_path, sep="\t", dtype={"subject_index": "string"})
    manifest["artifacts_path"] = ""
    manifest.to_csv(manifest_path, sep="\t", index=False)

    _, metadata = load_subject_epochs_and_metadata(root, "001", preload=False)

    assert "final_status" not in metadata.columns


CONTINUOUS_VALUES = [
    0.8275291992661313,
    0.593530612259512,
    0.5481671573183453,
    0.8483204297152385,
]


def _write_dataset(tmp_path: Path) -> Path:
    root = tmp_path / "dataset"
    info = mne.create_info(["Fz", "Cz"], sfreq=100, ch_types="eeg")
    events = np.column_stack([np.arange(4) * 10, np.zeros(4, dtype=int), np.ones(4, dtype=int)])
    epochs = mne.EpochsArray(
        np.arange(40, dtype=float).reshape(4, 2, 5),
        info,
        events=events,
        event_id={"trial": 1},
        tmin=0,
        verbose=False,
    )
    external = prep.init_external(subject_index="001", data=epochs)
    external.merge_metadata(
        pd.DataFrame(
            {
                "raw_condition": ["A", "B", "A", "B"],
                "continuous_value": CONTINUOUS_VALUES,
                "source_code": ["0042", "007", "0042", "007"],
            }
        )
    )
    external.build_epochs(root, task="task")

    artifacts_path = root / "sub-001" / "sub-001_task-task_desc-artifacts.tsv"
    pd.DataFrame(
        {
            "subject_index": ["001"] * 4,
            "epoch_index": [3, 1, 0, 2],
            "initial_status": ["accepted", "rejected", "accepted", "review"],
            "final_status": ["accepted", "rejected", "accepted", "review"],
            "epoch_reasons": [pd.NA, "large_p2p", pd.NA, "high_frequency_noise"],
            "reviewed": [False] * 4,
            "channel_Fz": [pd.NA, "large_p2p", pd.NA, "high_frequency_noise"],
        }
    ).to_csv(artifacts_path, sep="\t", index=False)
    manifest_path = root / "manifest.tsv"
    manifest = pd.read_csv(manifest_path, sep="\t", dtype=str, keep_default_na=False)
    manifest["artifacts_path"] = artifacts_path.relative_to(root).as_posix()
    manifest.to_csv(manifest_path, sep="\t", index=False)
    return root


def test_file_fingerprint_follows_symlinked_subject_folders(tmp_path):
    stored = tmp_path / "stored" / "sub-1"
    stored.mkdir(parents=True)
    data = stored / "sub-1_epo.fif"
    data.write_bytes(b"one")
    root = tmp_path / "dataset"
    root.mkdir()
    (root / "sub-1").symlink_to(stored, target_is_directory=True)
    linked = root / "sub-1" / "sub-1_epo.fif"

    first = fingerprint_files([linked], root=root)
    data.write_bytes(b"changed")
    assert fingerprint_files([linked], root=root) != first

    with pytest.raises(ValueError, match="outside root"):
        fingerprint_files([data], root=root)
    with pytest.raises(ValueError, match="outside root"):
        fingerprint_files([root / ".." / "stored" / "sub-1" / "sub-1_epo.fif"], root=root)
