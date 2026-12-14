"""Focused contracts for the mveeg 0.3 preparation core."""

from __future__ import annotations

import json
import subprocess

import mne
import numpy as np
import pandas as pd
import pytest

from mveeg._dataset.manifest import MANIFEST_COLUMNS
from mveeg._dataset.store import DatasetBuilder
from mveeg._provenance import fingerprint
from mveeg.prep import DatasetPipeline, init_external, open_pipeline
from mveeg.prep.events import _ordered_code_alignment, extract_events
from mveeg.prep.eyelink import (
    eyelink_files as _eyelink_files,
)
from mveeg.prep.eyelink import (
    read_eyelink as _read_eyelink,
)
from mveeg.prep.pipeline.raw import (
    _source_dependencies,
    init_pipeline,
)
from mveeg.prep.steps import (
    align_behavior,
    assign_identity,
    filter_eeg,
    merge_metadata,
    sync_eyelink,
)


def _epochs(n_epochs: int = 3) -> mne.EpochsArray:
    """Build small deterministic epochs for metadata tests."""
    info = mne.create_info(["Cz", "Pz"], sfreq=100, ch_types="eeg")
    events = np.column_stack(
        [np.arange(n_epochs), np.zeros(n_epochs, dtype=int), np.ones(n_epochs, dtype=int)]
    )
    return mne.EpochsArray(
        np.zeros((n_epochs, 2, 20)),
        info,
        events=events,
        event_id={"trial": 1},
        verbose="ERROR",
    )


def _write_raw_subject(root, subject: str, n_events: int) -> None:
    """Write one tiny annotated FIF recording for raw-pipeline tests."""
    subject_dir = root / f"sub{subject}"
    subject_dir.mkdir(parents=True)
    raw = mne.io.RawArray(np.zeros((1, 600)), mne.create_info(["Cz"], 100, "eeg"), verbose="ERROR")
    raw.set_annotations(
        mne.Annotations(
            onset=np.arange(1, n_events + 1, dtype=float),
            duration=np.zeros(n_events),
            description=["stim"] * n_events,
        )
    )
    raw.save(subject_dir / f"sub{subject}_raw.fif", overwrite=True, verbose="ERROR")


def test_eyelink_registration_preserves_canonical_provenance(tmp_path) -> None:
    """The no-argument API keeps existing prepared-dataset fingerprints stable."""
    pipeline = init_pipeline(tmp_path).load_eyelink()

    assert pipeline._pipeline_spec()["load_eyelink"] == {"format": "asc_or_edf"}


def test_eyelink_edf_is_converted_before_input_fingerprinting(tmp_path, monkeypatch) -> None:
    """Raw input discovery fingerprints the generated ASC used by the reader."""
    subject_dir = tmp_path / "raw" / "sub4001"
    subject_dir.mkdir(parents=True)
    eeg = subject_dir / "sub4001_raw.fif"
    edf = subject_dir / "sub4001.edf"
    eeg.write_bytes(b"eeg")
    edf.write_bytes(b"edf")

    monkeypatch.setattr("mveeg.prep.eyelink.shutil.which", lambda name: "/bin/edf2asc")

    def convert(command, **kwargs):
        assert command == ["/bin/edf2asc", str(edf)]
        assert kwargs == {"capture_output": True, "text": True, "check": False}
        edf.with_suffix(".asc").write_text("asc")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("mveeg.prep.eyelink.subprocess.run", convert)
    pipeline = init_pipeline(tmp_path / "raw").load_eeg("*.fif").load_eyelink()

    assert pipeline._input_paths(subject_dir) == sorted([eeg, edf.with_suffix(".asc")])


def test_eyelink_conversion_is_case_insensitive_and_fills_only_missing_files(
    tmp_path,
    monkeypatch,
) -> None:
    """Existing ASC files are reused while missing EDF counterparts are converted."""
    subject_dir = tmp_path / "sub4001"
    subject_dir.mkdir()
    existing = subject_dir / "RUN1.ASC"
    existing.write_text("asc")
    (subject_dir / "run1.edf").write_bytes(b"edf")
    pending = subject_dir / "run2.EDF"
    pending.write_bytes(b"edf")
    calls = []

    monkeypatch.setattr("mveeg.prep.eyelink.shutil.which", lambda name: "/bin/edf2asc")

    def convert(command, **kwargs):
        calls.append(command)
        pending.with_suffix(".asc").write_text("asc")
        return subprocess.CompletedProcess(command, 7, "converted successfully", "")

    monkeypatch.setattr("mveeg.prep.eyelink.subprocess.run", convert)

    assert _eyelink_files(subject_dir) == [existing, pending.with_suffix(".asc")]
    assert calls == [["/bin/edf2asc", str(pending)]]


def test_eyelink_conversion_reports_missing_source_and_converter(tmp_path, monkeypatch) -> None:
    """Missing EyeLink inputs and converter installations have distinct errors."""
    subject_dir = tmp_path / "sub4001"
    subject_dir.mkdir()
    with pytest.raises(FileNotFoundError, match=r"No EyeLink \.asc or \.edf.*sub4001"):
        _eyelink_files(subject_dir)

    (subject_dir / "sub4001.edf").write_bytes(b"edf")
    monkeypatch.setattr("mveeg.prep.eyelink.shutil.which", lambda name: None)
    with pytest.raises(FileNotFoundError, match=r"edf2asc.*PATH.*sub4001"):
        _eyelink_files(subject_dir)


def test_eyelink_conversion_failure_reports_process_output(tmp_path, monkeypatch) -> None:
    """A converter that creates no ASC reports all useful diagnostics."""
    subject_dir = tmp_path / "sub4001"
    subject_dir.mkdir()
    edf = subject_dir / "sub4001.edf"
    edf.write_bytes(b"edf")
    monkeypatch.setattr("mveeg.prep.eyelink.shutil.which", lambda name: "/bin/edf2asc")
    monkeypatch.setattr(
        "mveeg.prep.eyelink.subprocess.run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command,
            2,
            "bad stdout",
            "bad stderr",
        ),
    )

    with pytest.raises(RuntimeError) as error:
        _eyelink_files(subject_dir)
    message = str(error.value)
    assert "sub4001.edf" in message
    assert "exit status 2" in message
    assert "bad stdout" in message
    assert "bad stderr" in message


def test_behavior_alignment_is_strict_count_and_order() -> None:
    """Behavior labels never drive alignment or reordering."""
    epochs = _epochs(2)
    behavior = pd.DataFrame({"label": ["second", "first"]})
    aligned = align_behavior(epochs, behavior)
    assert aligned.metadata["label"].tolist() == ["second", "first"]
    with pytest.raises(ValueError, match="equal row counts"):
        align_behavior(epochs, behavior.iloc[:1])


def test_eyelink_sync_keeps_eeg_trials_with_extra_leading_eyelink_trials() -> None:
    """Trial-code synchronization handles extra leading EyeLink warm-ups."""
    eeg_raw = mne.io.RawArray(
        np.zeros((1, 600)), mne.create_info(["Cz"], 100, "eeg"), verbose="ERROR"
    )
    eeg_raw.set_annotations(mne.Annotations([2.0, 4.0], [0.0, 0.0], ["condition_a", "condition_b"]))
    eeg = mne.Epochs(
        eeg_raw,
        np.asarray([[200, 0, 1], [400, 0, 2]]),
        event_id={"condition_a": 1, "condition_b": 2},
        tmin=-0.1,
        tmax=0.2,
        preload=True,
        verbose="ERROR",
    )
    eye = mne.io.RawArray(
        np.zeros((1, 600)),
        mne.create_info(["xpos_left"], 100, "eyegaze"),
        verbose="ERROR",
    )
    eye.set_annotations(
        mne.Annotations(
            [1.0, 2.0, 4.0],
            [0.0, 0.0, 0.0],
            ["condition_b", "condition_a", "condition_b"],
        )
    )
    synced = sync_eyelink(
        eeg,
        eye,
        event_id={"condition_a": 1, "condition_b": 2},
    )
    assert len(synced) == 2
    assert synced.events[:, 2].tolist() == [1, 2]
    assert synced.ch_names == ["Cz", "xpos_left"]
    assert synced.metadata["gaze_available"].tolist() == [True, True]


def test_eyelink_sync_keeps_unmatched_eeg_trials_with_missing_gaze() -> None:
    """Partial EyeLink streams add missing gaze values without dropping EEG."""
    eeg_raw = mne.io.RawArray(
        np.zeros((1, 800)), mne.create_info(["Cz"], 100, "eeg"), verbose="ERROR"
    )
    eeg = mne.Epochs(
        eeg_raw,
        np.asarray([[200, 0, 1], [400, 0, 2], [600, 0, 3]]),
        event_id={"condition_a": 1, "condition_b": 2, "condition_c": 3},
        tmin=-0.1,
        tmax=0.2,
        preload=True,
        verbose="ERROR",
    )
    eye = mne.io.RawArray(
        np.zeros((2, 800)),
        mne.create_info(["xpos_left", "pupil_left"], 100, ["eyegaze", "pupil"]),
        verbose="ERROR",
    )
    eye.set_annotations(mne.Annotations([4.0, 6.0], [0.0, 0.0], ["condition_b", "condition_c"]))

    synced = sync_eyelink(
        eeg,
        eye,
        event_id={"condition_a": 1, "condition_b": 2, "condition_c": 3},
    )

    assert len(synced) == 3
    assert synced.events[:, 2].tolist() == [1, 2, 3]
    assert synced.metadata["gaze_available"].tolist() == [False, True, True]
    gaze = synced.get_data(picks=["xpos_left", "pupil_left"])
    assert np.isnan(gaze[0]).all()
    assert np.isfinite(gaze[1:]).all()


def test_eyelink_internal_duplicate_alignment_is_rejected() -> None:
    """Repeated internal condition codes are never resolved by guessing."""
    with pytest.raises(RuntimeError, match="ambiguous"):
        _ordered_code_alignment([1, 2, 3], [1, 2, 2, 3])


def test_eyelink_reader_preserves_missing_sample_clock(tmp_path) -> None:
    """Native parsing keeps explicit and absent sample rows as NaN time points."""
    asc = tmp_path / "eye.asc"
    asc.write_text(
        "SAMPLES GAZE LEFT RIGHT RATE 1000\n"
        "MSG 999 out_of_range_warmup\n"
        "1000 1 2 3 4 5 6\n"
        "1001 . . . . . .\n"
        "1003 7 8 9 10 11 12\n"
        "MSG 1003 condition_a\n"
        "MSG 2000 out_of_range_after_recording\n"
    )
    raw = _read_eyelink(asc)
    assert raw.n_times == 4
    assert np.isnan(raw.get_data()[:, 1:3]).all()
    assert raw.annotations.onset.tolist() == pytest.approx([0.003])
    assert raw.annotations.description.tolist() == ["condition_a"]
    events = extract_events(raw, event_id={"condition_a": 1})
    assert len(np.unique(events[:, 0])) == len(events) == 1


@pytest.mark.filterwarnings("error")
def test_eyelink_reader_bypasses_mne_and_preserves_signed_values(tmp_path, monkeypatch) -> None:
    """The native reader avoids MNE's signed-value/status parsing bug."""
    asc = tmp_path / "eye.asc"
    asc.write_text("SAMPLES GAZE LEFT RIGHT RATE 1000\n1000 1 2 3 4 -94.4 6 .....\n")

    def fail_mne(*args, **kwargs):  # pragma: no cover - called only on regression
        pytest.fail("mveeg's native EyeLink reader must not call MNE")

    monkeypatch.setattr(mne.io, "read_raw_eyelink", fail_mne)
    raw = _read_eyelink(asc)
    assert raw.get_data()[4, 0] == pytest.approx(-94.4)


def test_eyelink_reader_supports_monocular_recordings(tmp_path) -> None:
    """Monocular files give one eye's channels and ignore extra sample columns."""
    asc = tmp_path / "eye.asc"
    asc.write_text(
        "SAMPLES GAZE RIGHT VEL RATE 500 TRACKING CR FILTER 2\n"
        "1000 1 2 3 0.1 0.2 ...\n"
        "1002 4 5 6 0.3 0.4 ...\n"
    )
    raw = _read_eyelink(asc)
    assert raw.ch_names == ["xpos_right", "ypos_right", "pupil_right"]
    assert raw.info["sfreq"] == 500
    assert raw.get_data().tolist() == [[1, 4], [2, 5], [3, 6]]


def test_eyelink_reader_rejects_unreadable_file(tmp_path) -> None:
    """A wholly unreadable file reports the missing native ASC content."""
    asc = tmp_path / "eye.asc"
    asc.write_text("not EyeLink data\n")

    with pytest.raises(ValueError, match="Could not find sampling rate, tracked eyes, and samples"):
        _read_eyelink(asc)


def test_event_extraction_restricts_numeric_messages_to_configured_codes() -> None:
    """Numeric non-task messages such as display dimensions are ignored."""
    raw = mne.io.RawArray(np.zeros((1, 300)), mne.create_info(["Cz"], 100, "eeg"), verbose="ERROR")
    raw.set_annotations(
        mne.Annotations(
            [1.0, 2.0],
            [0.0, 0.0],
            ["DISPLAY_COORDS 0 0 1920 1080", "Stimulus/S 20"],
        )
    )
    assert extract_events(raw, event_id={"condition": 20})[:, 2].tolist() == [20]


def test_external_merge_and_transform_protect_identity() -> None:
    """External metadata merges are one-to-one and identity stays reserved."""
    epochs = _epochs(3)
    epochs.metadata = pd.DataFrame({"source_trial": [2, 1, 3]})
    merged = merge_metadata(
        epochs,
        pd.DataFrame({"behavior_trial": [1, 2, 3], "condition": ["b", "a", "c"]}),
        epoch_key="source_trial",
        metadata_key="behavior_trial",
    )
    assert merged.metadata["condition"].tolist() == ["a", "b", "c"]
    with_practice = merge_metadata(
        epochs,
        pd.DataFrame({"behavior_trial": [0, 1, 2, 3], "condition": ["p", "b", "a", "c"]}),
        epoch_key="source_trial",
        metadata_key="behavior_trial",
    )
    assert with_practice.metadata["condition"].tolist() == ["a", "b", "c"]
    with pytest.raises(ValueError, match="no row for epoch keys"):
        merge_metadata(
            epochs,
            pd.DataFrame({"behavior_trial": [1, 2], "condition": ["b", "a"]}),
            epoch_key="source_trial",
            metadata_key="behavior_trial",
        )
    with pytest.raises(ValueError, match="unique"):
        merge_metadata(
            epochs,
            pd.DataFrame({"behavior_trial": [1, 1, 3]}),
            epoch_key="source_trial",
            metadata_key="behavior_trial",
        )
    with pytest.raises(ValueError, match="reserved identity"):
        merge_metadata(epochs, pd.DataFrame({"subject_index": [1, 1, 1]}))
    with pytest.raises(ValueError, match="cannot replace"):
        init_external(subject_index="4001", data=merged).transform_metadata(
            epoch_index=lambda frame: range(len(frame))
        )


def test_external_subjects_missing_an_event_share_one_dataset(tmp_path) -> None:
    """A study-wide event_id fits subjects that lack one of its events."""
    output = tmp_path / "prepared"
    event_id = {"study": 1, "test": 2}
    for subject, phases in (("1", [1, 2, 2]), ("2", [2, 2, 2])):
        init_external(subject_index=subject, data=np.zeros((3, 2, 20))).make_epochs(
            sampling_rate=100, ch_names=["Cz", "Pz"], events=phases, event_id=event_id
        ).build_epochs(output, task="exp5")

    dataset = DatasetPipeline(output)
    assert dataset.subject_indices == ("1", "2")
    assert dataset.manifest["pipeline_fingerprint"].nunique() == 1


def test_external_pipeline_writes_standard_dataset(tmp_path) -> None:
    """Array and MNE inputs converge on the same standard storage contract."""
    output = tmp_path / "prepared"
    metadata = pd.DataFrame(
        {
            "trial_type": ["exp", "pra", "exp"],
            "score": [1, 2, 3],
            "continuous_value": [
                0.8275291992661313,
                0.593530612259512,
                0.5481671573183453,
            ],
        }
    )
    pipeline = init_external(subject_index="4001", data=np.zeros((3, 2, 20), dtype=float))
    dataset = (
        pipeline.make_epochs(sampling_rate=100, ch_names=["Cz", "Pz"])
        .merge_metadata(metadata)
        .transform_metadata(
            centered=lambda frame: frame["score"] - frame["score"].mean(),
        )
        .select_epochs(include={"trial_type": "exp"})
        .build_epochs(output, task="exp4")
    )

    assert list(dataset.manifest.columns) == MANIFEST_COLUMNS
    assert dataset.subject_indices == ("4001",)
    assert dataset.path_for_subject("sub4001").name == "sub-4001_task-exp4_desc-prepared_epo.fif"
    # One folder per subject, without a BIDS-style eeg/ level.
    assert dataset.path_for_subject("4001").parent == output.resolve() / "sub-4001"
    assert (
        dataset.path_for_subject("4001", "artifacts").name
        == "sub-4001_task-exp4_desc-artifacts.tsv"
    )
    assert dataset.path_for_subject("4001", "trials").name == "sub-4001_task-exp4_trials.parquet"
    assert dataset.path_for_subject("4001", "trials").exists()
    saved = dataset.load_epochs("4001")
    assert saved.metadata["subject_index"].astype(str).tolist() == ["4001", "4001"]
    assert saved.metadata["epoch_index"].tolist() == [0, 1]
    assert saved.metadata["trial_type"].tolist() == ["exp", "exp"]
    assert saved.metadata["continuous_value"].tolist() == [
        0.8275291992661313,
        0.5481671573183453,
    ]
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["stage"] == "prepared"
    assert provenance["trial_columns"] == [
        {"name": "trial_type", "type": "text"},
        {"name": "score", "type": "integer"},
        {"name": "continuous_value", "type": "float"},
        {"name": "centered", "type": "float"},
    ]
    assert open_pipeline(output).subject_indices == ("4001",)


def test_raw_gaze_geometry_is_persisted_after_build_without_changing_fingerprint(
    tmp_path,
) -> None:
    """Raw geometry is pending until a successful build and is not a signal step."""
    input_dir = tmp_path / "raw"
    _write_raw_subject(input_dir, "4001", 2)

    configured = init_pipeline(input_dir)
    configured.load_eeg("*_raw.fif")
    configured.make_epochs(event_id={"stim": 1}, time_window=(0, 0.1))
    assert (
        configured.configure_gaze(
            viewing_distance_cm=80,
            screen_width_cm=53.2,
            screen_width_px=1920,
        )
        is configured
    )
    configured_root = tmp_path / "configured"
    assert not configured_root.exists()
    configured_dataset = configured.build_epochs(
        configured_root,
        task="task",
        progress=False,
    )

    plain = init_pipeline(input_dir)
    plain.load_eeg("*_raw.fif")
    plain.make_epochs(event_id={"stim": 1}, time_window=(0, 0.1))
    plain_dataset = plain.build_epochs(tmp_path / "plain", task="task", progress=False)

    provenance = json.loads((configured_root / "provenance.json").read_text())
    assert provenance["gaze_geometry"] == {
        "viewing_distance_cm": 80.0,
        "screen_width_cm": 53.2,
        "screen_width_px": 1920,
    }
    assert (
        configured_dataset.manifest.loc[0, "pipeline_fingerprint"]
        == (plain_dataset.manifest.loc[0, "pipeline_fingerprint"])
    )


def test_prepared_gaze_geometry_is_idempotent_overwritable_and_inherited(
    tmp_path,
    monkeypatch,
) -> None:
    """Reopened prepared roots persist one geometry across later subject writes."""
    import mveeg.prep.pipeline.dataset as dataset_module

    output = tmp_path / "prepared"
    first = (
        init_external(subject_index="4001", data=np.zeros((2, 1, 10)))
        .make_epochs(sampling_rate=100, ch_names=["Cz"])
        .configure_gaze(
            viewing_distance_cm=80,
            screen_width_cm=53.2,
            screen_width_px=1920,
        )
        .build_epochs(output, task="task")
    )
    fingerprint_before = first.manifest.loc[0, "pipeline_fingerprint"]
    reopened = open_pipeline(output)

    with monkeypatch.context() as patch:
        writes = []
        original_write = dataset_module.write_json_atomic

        def track_write(value, path):
            writes.append(path)
            original_write(value, path)

        patch.setattr(dataset_module, "write_json_atomic", track_write)
        assert (
            reopened.configure_gaze(
                viewing_distance_cm=80.0,
                screen_width_cm=53.2,
                screen_width_px=1920,
            )
            is reopened
        )
        assert writes == []
        reopened.configure_gaze(
            viewing_distance_cm=90,
            screen_width_cm=60,
            screen_width_px=2560,
        )
        assert writes == [output / "provenance.json"]

    second = (
        init_external(subject_index="4002", data=np.zeros((2, 1, 10)))
        .make_epochs(sampling_rate=100, ch_names=["Cz"])
        .build_epochs(output, task="task")
    )
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["gaze_geometry"] == {
        "viewing_distance_cm": 90.0,
        "screen_width_cm": 60.0,
        "screen_width_px": 2560,
    }
    assert second.subject_indices == ("4001", "4002")
    assert set(second.manifest["pipeline_fingerprint"]) == {fingerprint_before}


def test_preprocessed_dataset_cannot_configure_gaze(tmp_path) -> None:
    """Only prepared roots own the persisted acquisition geometry."""
    epochs = assign_identity(_epochs(2), "4001")
    pipeline_spec = {"kind": "test_preprocessed"}
    builder = DatasetBuilder(
        tmp_path / "preprocessed",
        task="task",
        stage="preprocessed",
        pipeline_fingerprint=fingerprint(pipeline_spec),
        pipeline_spec=pipeline_spec,
        recompute="never",
        subject_indices=["4001"],
        complete_subject_set=True,
    )
    builder.write_subject("4001", epochs, input_fingerprint="input")
    summary = builder.finish()
    preprocessed = DatasetPipeline(tmp_path / "preprocessed", run_summary=summary)

    with pytest.raises(ValueError, match="only available for prepared"):
        preprocessed.configure_gaze(
            viewing_distance_cm=80,
            screen_width_cm=53.2,
            screen_width_px=1920,
        )


def test_dataset_keeps_digit_text_after_saving(tmp_path) -> None:
    output = tmp_path / "prepared"
    dataset = (
        init_external(subject_index="4001", data=_epochs(2))
        .merge_metadata(pd.DataFrame({"block_code": ["0042", "007"]}))
        .build_epochs(output, task="task")
    )

    assert dataset.load_epochs("4001").metadata["block_code"].tolist() == ["0042", "007"]


def test_dataset_rejects_subjects_with_different_columns_or_types(tmp_path) -> None:
    output = tmp_path / "prepared"
    init_external(subject_index="4001", data=_epochs(2)).merge_metadata(
        pd.DataFrame({"resp": ["s", "d"], "age": [np.nan, np.nan]})
    ).build_epochs(output, task="task")

    with pytest.raises(ValueError, match="'resp' has inconsistent types: integer in 4002"):
        init_external(subject_index="4002", data=_epochs(2)).merge_metadata(
            pd.DataFrame({"resp": [1, 2], "age": [20, 21]})
        ).build_epochs(output, task="task")
    with pytest.raises(ValueError, match="'age' is in subject 4001 but not in 4002"):
        init_external(subject_index="4002", data=_epochs(2)).merge_metadata(
            pd.DataFrame({"resp": ["s", "d"]})
        ).build_epochs(output, task="task")

    init_external(subject_index="4002", data=_epochs(2)).merge_metadata(
        pd.DataFrame({"resp": ["s", "d"], "age": [20, 21]})
    ).build_epochs(output, task="task")
    dataset = open_pipeline(output)
    assert dataset.subject_indices == ("4001", "4002")
    assert str(dataset.load_epochs("4001").metadata["age"].dtype) == "Int64"


def test_dataset_rejects_trial_columns_differing_only_in_case(tmp_path) -> None:
    with pytest.raises(ValueError, match="'rt' and 'RT' differ only in case"):
        init_external(subject_index="4001", data=_epochs(2)).merge_metadata(
            pd.DataFrame({"rt": [0.5, 0.6], "RT": [0.5, 0.6]})
        ).build_epochs(tmp_path / "prepared", task="task")


def test_external_dataset_rejects_partial_global_rebuild(tmp_path) -> None:
    """A changed global pipeline cannot silently mix old and new subjects."""
    output = tmp_path / "prepared"
    for subject in ["4001", "4002"]:
        (
            init_external(subject_index=subject, data=np.zeros((2, 1, 10)))
            .make_epochs(sampling_rate=100, ch_names=["Cz"])
            .build_epochs(output, task="task")
        )
    changed = init_external(subject_index="4001", data=np.zeros((2, 1, 10))).make_epochs(
        sampling_rate=100, ch_names=["Pz"]
    )
    with pytest.raises(RuntimeError, match="rebuilding every existing subject"):
        changed.build_epochs(output, task="task", recompute="changed")


def test_recompute_never_reuses_and_changed_updates_subject(tmp_path) -> None:
    """Input-only changes obey the explicit never/changed policy."""
    output = tmp_path / "prepared"
    first = init_external(subject_index="4001", data=np.zeros((2, 1, 10))).make_epochs(
        sampling_rate=100, ch_names=["Cz"]
    )
    first.build_epochs(output, task="task")
    changed = init_external(subject_index="4001", data=np.ones((2, 1, 10))).make_epochs(
        sampling_rate=100, ch_names=["Cz"]
    )
    with pytest.warns(UserWarning, match="Input changed"):
        reused = changed.build_epochs(output, task="task", recompute="never")
    assert reused.load_epochs("4001").get_data(copy=True).sum() == 0
    updated = changed.build_epochs(output, task="task", recompute="changed")
    assert updated.load_epochs("4001").get_data(copy=True).sum() == 20


def test_raw_changed_uses_actual_transformed_metadata_values(tmp_path) -> None:
    input_dir = tmp_path / "raw"
    _write_raw_subject(input_dir, "4001", 2)
    output = tmp_path / "prepared"

    first = init_pipeline(input_dir)
    first.load_eeg("*_raw.fif").make_epochs(
        event_id={"stim": 1}, time_window=(0, 0.1)
    ).transform_metadata(derived=lambda frame: 1)
    first.build_epochs(output, task="task")

    changed = init_pipeline(input_dir)
    changed.load_eeg("*_raw.fif").make_epochs(
        event_id={"stim": 1}, time_window=(0, 0.1)
    ).transform_metadata(derived=lambda frame: 2)
    rebuilt = changed.build_epochs(output, task="task", recompute="changed")

    assert rebuilt.run_summary.loc[0, "status"] == "written"
    assert rebuilt.load_epochs("4001").metadata["derived"].tolist() == [2, 2]


def test_reuse_requires_all_manifest_files(tmp_path) -> None:
    """Missing trial-table or signal-sidecar files cannot be reported as reused."""
    output = tmp_path / "prepared"
    pipeline = init_external(subject_index="4001", data=np.zeros((2, 1, 10))).make_epochs(
        sampling_rate=100, ch_names=["Cz"]
    )
    dataset = pipeline.build_epochs(output, task="task")
    dataset.path_for_subject("4001", "trials").unlink()
    with pytest.raises(FileNotFoundError, match="trials_path"):
        pipeline.build_epochs(output, task="task", recompute="never")


def test_brainvision_fingerprint_includes_signal_and_marker_files(tmp_path) -> None:
    """BrainVision headers bring their signal and marker companions into provenance."""
    header = tmp_path / "recording.vhdr"
    signal = tmp_path / "recording.eeg"
    marker = tmp_path / "recording.vmrk"
    for path in (header, signal, marker):
        path.write_bytes(b"test")
    assert _source_dependencies(header) == [header, signal, marker]


def test_raw_pipeline_prefilters_then_aligns_then_selects(tmp_path) -> None:
    """Raw behavior filtering occurs before strict alignment and selection after."""
    input_dir = tmp_path / "raw"
    subject_dir = input_dir / "sub4001"
    subject_dir.mkdir(parents=True)
    info = mne.create_info(["Cz", "Pz"], sfreq=100, ch_types="eeg")
    raw = mne.io.RawArray(np.zeros((2, 600)), info, verbose="ERROR")
    raw.set_annotations(
        mne.Annotations(onset=[1.0, 3.0], duration=[0.0, 0.0], description=["stim", "stim"])
    )
    raw.save(subject_dir / "sub4001_raw.fif", overwrite=True, verbose="ERROR")
    pd.DataFrame(
        {
            "trial_type": ["exp", "pra", "discard"],
            "rejection": ["no", "no", "yes"],
            "label": ["A", "B", "A"],
        }
    ).to_csv(subject_dir / "sub4001_beh.csv", index=False)

    pipeline = init_pipeline(input_dir)
    pipeline.load_eeg("*_raw.fif")
    pipeline.load_behavior(
        "*_beh.csv",
        include={"trial_type": ["exp", "pra"], "rejection": "no"},
    )
    pipeline.make_epochs(event_id={"stim": 1}, time_window=(-0.1, 0.2))
    pipeline.align_behavior()
    pipeline.select_epochs(include={"trial_type": "exp"})
    dataset = pipeline.build_epochs(tmp_path / "prepared", task="task")

    saved = dataset.load_epochs("4001")
    assert len(saved) == 1
    assert saved.metadata.loc[0, "trial_type"] == "exp"
    assert dataset.run_summary.to_dict("records") == [
        {"subject_index": "4001", "status": "written"}
    ]


def test_raw_behavior_stacks_block_files_in_sorted_order(tmp_path) -> None:
    """Per-block behavior files are stacked in the same sorted order as EEG files."""
    input_dir = tmp_path / "raw"
    subject_dir = input_dir / "sub4001"
    subject_dir.mkdir(parents=True)
    info = mne.create_info(["Cz", "Pz"], sfreq=100, ch_types="eeg")
    raw = mne.io.RawArray(np.zeros((2, 600)), info, verbose="ERROR")
    raw.set_annotations(
        mne.Annotations(onset=[1.0, 3.0], duration=[0.0, 0.0], description=["stim", "stim"])
    )
    raw.save(subject_dir / "sub4001_raw.fif", overwrite=True, verbose="ERROR")
    pd.DataFrame({"label": ["B"]}).to_csv(subject_dir / "sub4001_block2_beh.csv", index=False)
    pd.DataFrame({"label": ["A"]}).to_csv(subject_dir / "sub4001_block1_beh.csv", index=False)

    pipeline = init_pipeline(input_dir)
    pipeline.load_eeg("*_raw.fif")
    pipeline.load_behavior("*_beh.csv")
    pipeline.make_epochs(event_id={"stim": 1}, time_window=(-0.1, 0.2))
    pipeline.align_behavior()
    dataset = pipeline.build_epochs(tmp_path / "prepared", task="task")
    assert dataset.load_epochs("4001").metadata["label"].tolist() == ["A", "B"]

    pd.DataFrame({"other": ["C"]}).to_csv(subject_dir / "sub4001_block3_beh.csv", index=False)
    pipeline = init_pipeline(input_dir)
    pipeline.load_eeg("*_raw.fif")
    pipeline.load_behavior("*_beh.csv")
    pipeline.make_epochs(event_id={"stim": 1}, time_window=(-0.1, 0.2))
    pipeline.align_behavior()
    with pytest.raises(ValueError, match="different columns"):
        pipeline.build_epochs(tmp_path / "prepared2", task="task")


def test_raw_behavior_integer_with_missing_value_stays_integer(tmp_path) -> None:
    """A missing response does not make one subject's integer column float."""
    input_dir = tmp_path / "raw"
    for subject, rows in (("4001", "1,1\n2,0\n3,1\n"), ("4002", "1,1\n2,\n3,0\n")):
        _write_raw_subject(input_dir, subject, n_events=3)
        (input_dir / f"sub{subject}" / f"sub{subject}_beh.csv").write_text("trial,acc\n" + rows)

    pipeline = init_pipeline(input_dir)
    pipeline.load_eeg("*_raw.fif")
    pipeline.load_behavior("*_beh.csv")
    pipeline.make_epochs(event_id={"stim": 1}, time_window=(-0.1, 0.2))
    pipeline.align_behavior()
    dataset = pipeline.build_epochs(tmp_path / "prepared", task="task", progress=False)

    acc = dataset.load_epochs("4002").metadata["acc"]
    assert str(acc.dtype) == "Int64"
    assert acc.isna().tolist() == [False, True, False]


def test_raw_behavior_columns_keep_listed_columns_in_order(tmp_path) -> None:
    """columns= selects behavior columns; a listed column must exist for every subject."""
    input_dir = tmp_path / "raw"
    _write_raw_subject(input_dir, "4001", n_events=2)
    (input_dir / "sub4001" / "sub4001_beh.csv").write_text("trial,acc,note\n1,1,a\n2,0,b\n")

    def build(columns, output):
        pipeline = init_pipeline(input_dir)
        pipeline.load_eeg("*_raw.fif")
        pipeline.load_behavior("*_beh.csv", columns=columns)
        pipeline.make_epochs(event_id={"stim": 1}, time_window=(-0.1, 0.2))
        pipeline.align_behavior()
        return pipeline.build_epochs(tmp_path / output, task="task", progress=False)

    metadata = build(["acc", "trial"], "selected").load_epochs("4001").metadata
    assert "note" not in metadata.columns
    assert metadata.columns.tolist().index("acc") < metadata.columns.tolist().index("trial")
    with pytest.raises(ValueError, match="'age' listed in load_behavior.*sub4001"):
        build(["trial", "age"], "missing")
    with pytest.raises(ValueError, match="must not repeat"):
        init_pipeline(input_dir).load_behavior("*_beh.csv", columns=["acc", "acc"])


def test_raw_behavior_without_columns_keeps_the_pipeline_fingerprint(tmp_path) -> None:
    """Existing pipelines without columns= keep their saved fingerprint."""
    pipeline = init_pipeline(tmp_path).load_behavior("*_beh.csv")
    assert "columns" not in pipeline._pipeline_spec()["load_behavior"]


def test_raw_build_progress_tracks_selected_and_reused(tmp_path, monkeypatch) -> None:
    """The one dataset bar covers every selected subject, including reuse."""
    input_dir = tmp_path / "raw"
    _write_raw_subject(input_dir, "4001", 2)
    _write_raw_subject(input_dir, "4002", 2)
    output = tmp_path / "prepared"
    calls = []

    def capture_tqdm(iterable, **kwargs):
        items = list(iterable)
        calls.append((len(items), kwargs))
        return items

    monkeypatch.setattr("mveeg.prep.pipeline.raw.tqdm", capture_tqdm)
    pipeline = init_pipeline(input_dir)
    pipeline.load_eeg("*_raw.fif")
    pipeline.make_epochs(event_id={"stim": 1}, time_window=(0, 0.1))

    written = pipeline.build_epochs(output, task="task", progress=False)
    assert calls == [(2, {"desc": "Building epochs", "unit": "subject", "disable": True})]
    assert written.run_summary["status"].tolist() == ["written", "written"]

    calls.clear()
    reused = pipeline.build_epochs(output, task="task", progress=True)
    assert calls == [(2, {"desc": "Building epochs", "unit": "subject", "disable": False})]
    assert reused.run_summary["status"].tolist() == ["reused", "reused"]


def test_filter_eeg_silences_raw_loading() -> None:
    """Package-owned loading does not emit MNE's uninformative read log."""
    calls = []

    class RawStub:
        def copy(self):
            return self

        def load_data(self, *, verbose=None):
            calls.append(verbose)
            return self

        def filter(self, **kwargs):
            return self

    raw = RawStub()
    assert filter_eeg(raw, h_freq=40) is raw
    assert calls == ["ERROR"]


def test_existing_dataset_is_unchanged_when_global_rebuild_fails(tmp_path) -> None:
    """A later-subject failure discards all earlier staged global changes."""
    input_dir = tmp_path / "raw"
    _write_raw_subject(input_dir, "4001", 2)
    _write_raw_subject(input_dir, "4002", 3)
    output = tmp_path / "prepared"

    initial = init_pipeline(input_dir)
    initial.load_eeg("*_raw.fif")
    initial.make_epochs(event_id={"stim": 1}, time_window=(0, 0.1))
    initial.build_epochs(output, task="task")
    old_provenance = (output / "provenance.json").read_text()

    def change_then_fail(epochs):
        if len(epochs) == 3:
            raise RuntimeError("synthetic second-subject failure")
        changed = epochs.copy()
        changed._data += 1
        return changed

    changed = init_pipeline(input_dir)
    changed.load_eeg("*_raw.fif")
    changed.make_epochs(event_id={"stim": 1}, time_window=(0, 0.1))
    changed.add_epoch_step(change_then_fail, name="failing_change", version="1")
    with pytest.raises(RuntimeError, match="second-subject failure"):
        changed.build_epochs(output, task="task", recompute="changed")

    reopened = open_pipeline(output)
    assert (output / "provenance.json").read_text() == old_provenance
    assert reopened.load_epochs("4001").get_data(copy=True).sum() == 0
    assert not list(tmp_path.glob(".prepared.mveeg-stage-*"))
    with pytest.raises(RuntimeError, match="outside the current cohort"):
        initial.build_epochs(
            output,
            task="task",
            exclude_subjects=["4002"],
            recompute="never",
        )


def test_raw_pipeline_requires_real_phase_dependencies(tmp_path) -> None:
    """Optional modalities stay optional while epoch construction remains required."""
    pipeline = init_pipeline(tmp_path)
    with pytest.raises(RuntimeError, match="load_eeg"):
        pipeline.make_epochs(event_id={"stim": 1}, time_window=(0, 1))
    pipeline.load_eeg("*.fif")
    with pytest.raises(RuntimeError, match="make_epochs"):
        pipeline.select_epochs(include={"condition": "A"})
    pipeline.make_epochs(event_id={"stim": 1}, time_window=(0, 1))
    pipeline.load_behavior("*.csv")
    pipeline.align_behavior()


def test_subject_selection_persists_without_hiding_data(tmp_path, monkeypatch):
    from mveeg._dataset.selection import read_subject_selection

    prepared = init_external(subject_index="001", data=_epochs()).build_epochs(
        tmp_path / "prepared", task="task"
    )
    eligibility = {"eeg": {"absolute_value": 1.0, "step": 1.0, "p2p": 1.0, "bad_channels": 2}}
    dataset = prepared.preprocess_epochs(tmp_path / "preprocessed", eligibility=eligibility)
    assert read_subject_selection(dataset.root, dataset.subject_indices).empty
    assert dataset.select_subjects(exclude={"sub-001": "有效试次不足"}) is dataset
    saved = (dataset.root / "subject_selection.tsv").read_bytes()
    reopened = open_pipeline(dataset.root)
    assert reopened.subject_indices == ("001",)
    assert len(reopened.manifest) == 1
    assert len(reopened.load_epochs("001")) == 3
    selection = read_subject_selection(reopened.root, reopened.subject_indices)
    assert selection.to_dict("records") == [{"subject_index": "001", "reason": "有效试次不足"}]
    dataset.label_artifacts(reject={}, review=eligibility)
    reviewed = []
    monkeypatch.setattr(
        "mveeg.prep.review.figure.open_review_figure",
        lambda session, epochs, **kwargs: reviewed.append(len(epochs)),
    )
    dataset.review_artifacts(subject_index="001")
    assert reviewed == [3]
    dataset.select_subjects(exclude={"001": "整体质量差"})
    dataset.select_subjects(exclude={"001": "有效试次不足"})
    assert (dataset.root / "subject_selection.tsv").read_bytes() == saved
    dataset = prepared.preprocess_epochs(dataset.root, eligibility=eligibility, recompute="all")
    assert (dataset.root / "subject_selection.tsv").read_bytes() == saved
    dataset.label_artifacts(reject={}, review=eligibility)
    assert (dataset.root / "subject_selection.tsv").read_bytes() == saved
    fresh = prepared.preprocess_epochs(tmp_path / "fresh", eligibility=eligibility)
    assert read_subject_selection(fresh.root, fresh.subject_indices).empty
    dataset.select_subjects(exclude={})
    assert read_subject_selection(dataset.root, dataset.subject_indices).empty


def test_subject_selection_read_ignores_subjects_no_longer_in_dataset(tmp_path):
    from mveeg._dataset.selection import read_subject_selection

    (tmp_path / "subject_selection.tsv").write_text(
        "subject_index\treason\n001\tnoisy\n002\tremoved later\n", encoding="utf-8"
    )
    with pytest.warns(UserWarning, match="not in the dataset"):
        selection = read_subject_selection(tmp_path, ["001"])
    assert selection.to_dict("records") == [{"subject_index": "001", "reason": "noisy"}]


@pytest.mark.parametrize(
    "exclude, error, message",
    [
        ({"001": "one", "sub-001": "two"}, ValueError, "duplicate"),
        ({"002": "unknown"}, ValueError, "unknown"),
        ({"001": None}, TypeError, "reasons"),
        (["001"], TypeError, "map subject"),
    ],
)
def test_subject_selection_rejects_invalid_updates_atomically(tmp_path, exclude, error, message):
    dataset = init_external(subject_index="001", data=_epochs()).build_epochs(
        tmp_path / "prepared", task="task"
    )
    dataset.select_subjects(exclude={"001": "keep this exclusion"})
    saved = (dataset.root / "subject_selection.tsv").read_bytes()
    with pytest.raises(error, match=message):
        dataset.select_subjects(exclude=exclude)
    assert (dataset.root / "subject_selection.tsv").read_bytes() == saved
