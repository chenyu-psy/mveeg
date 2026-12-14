"""Researcher-facing decoding configuration and subject orchestration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path

import pandas as pd

from .._analysis.epochs import prepare_subject_epochs
from .._analysis.jobs import resolve_n_jobs
from .._analysis.pipeline import ModelPipeline
from .._analysis.settings import cv_integers, resolve_seed, validate_seed
from .._analysis.subjects import save_subjects
from .._dataset.manifest import load_subject_epochs_and_metadata
from .._dataset.metadata import assign_metadata_variables
from .._results.store import check_analysis_settings, require_matching_trial_types
from .._values import is_value_list, value_list
from ._analysis import SubjectDecoding, decode_subject
from ._models import classifier_settings
from ._prepare import select_trials, validate_generalization, validate_groups
from ._storage import SUBJECT_TABLES, initialize_store, read_analysis, result_path, write_subject


class DecodingPipeline(ModelPipeline):
    """Lazy decoding analysis bound to one or more manifest-backed EEG datasets."""

    _name = "Decoding"

    def __init__(self, dataset: str | Path | Sequence[str | Path]):
        """Validate dataset roots without loading any subject signal data."""

        super().__init__(dataset)
        self._classifier = {
            "name": "logistic_regression",
            "parameters": classifier_settings("logistic_regression", {}),
        }
        self._cv = {
            "folds": 5,
            "repeats": 20,
            "trial_averaging": 5,
            "permutations": 0,
            "seed": None,
        }

    def setup_classifier(
        self,
        *,
        classifier: str = "logistic_regression",
        **parameters,
    ) -> DecodingPipeline:
        """Select a built-in linear classifier without fitting it yet."""

        self._classifier = {
            "name": classifier,
            "parameters": classifier_settings(classifier, parameters),
        }
        return self

    def setup_cv(
        self,
        *,
        folds: int = 5,
        repeats: int = 20,
        trial_averaging: int = 5,
        permutations: int = 0,
        seed: int | None = None,
    ) -> DecodingPipeline:
        """Configure repeated stratified cross-validation."""

        integers = cv_integers(
            folds=folds, repeats=repeats, trial_averaging=trial_averaging, permutations=permutations
        )
        if folds < 2 or repeats < 1 or trial_averaging < 1 or permutations < 0:
            raise ValueError(
                "folds must be >=2, repeats/trial_averaging >=1, and permutations >=0."
            )
        self._cv = {**integers, "seed": validate_seed(seed)}
        return self

    def decode(
        self,
        *,
        target: str,
        classes: Mapping[str, Sequence[object]],
        evidence: Mapping[str, Sequence[object]] | None = None,
        generalization: Mapping[str, Sequence[object]] | None = None,
        output: str = "mean",
        store_metadata: Sequence[str] | None = None,
        file: str | Path,
        recompute: str = "never",
        n_jobs: int = 1,
        progress: bool = True,
    ) -> None:
        """Run decoding and write the documented DuckDB result tables."""

        self._refresh_dataset()
        if not isinstance(target, str) or target.strip() == "":
            raise ValueError("target must be a non-empty post-transform metadata column.")
        if output not in {"mean", "all"}:
            raise ValueError("output must be 'mean' or 'all'.")
        if recompute not in {"never", "changed", "all"}:
            raise ValueError("recompute must be 'never', 'changed', or 'all'.")
        n_jobs = resolve_n_jobs(n_jobs)
        progress = bool(progress)
        stored_metadata = _normalize_store_metadata(store_metadata)
        class_map, evidence_map = validate_groups(classes, evidence)
        generalization_map = validate_generalization(class_map, generalization)
        if (
            generalization_map is not None
            and len(class_map) > 2
            and self._classifier["name"] == "linear_svm"
            and self._classifier["parameters"].get("decision_function_shape", "ovr") == "ovo"
        ):
            raise ValueError(
                "Multiclass generalization target evidence requires "
                "linear_svm decision_function_shape='ovr'."
            )
        path = result_path(file)
        existing = read_analysis(path, recompute=recompute)
        seed = resolve_seed(self._cv["seed"], existing)
        config = {
            **self._common_config(),
            "classifier": self._classifier,
            "cv": {**self._cv, "seed": seed},
            "target": target,
            "classes": class_map,
            "evidence": evidence_map,
            "generalization": generalization_map,
            "output": output,
        }
        if stored_metadata is not None:
            config["store_metadata"] = stored_metadata
        analysis_fingerprint, reset = check_analysis_settings(path, existing, config, recompute)
        initialize_store(
            path,
            mveeg_version=config["mveeg_version"],
            output=output,
            generalization=generalization_map,
            seed=seed,
            config=config,
            fingerprint=analysis_fingerprint,
            reset=reset,
        )
        selection = self._subjects_to_fit(path, recompute, subject_tables=SUBJECT_TABLES)
        if selection is None:
            return None
        fingerprints, subjects = selection

        job = partial(
            _decode_job,
            self,
            path=path,
            target=target,
            classes=class_map,
            evidence=evidence_map,
            generalization=generalization_map,
            store_metadata=stored_metadata,
            seed=seed,
            output=output,
            n_jobs=n_jobs,
            progress=progress,
        )
        # n_jobs parallelizes repeats within a subject, so subjects run one at a time.
        save_subjects(
            path,
            subjects,
            fingerprints,
            job=job,
            write=write_subject,
            label="Decoding",
            subject_tables=SUBJECT_TABLES,
            n_jobs=1,
            progress=False,
        )
        return None


def init_pipeline(dataset: str | Path | Sequence[str | Path]) -> DecodingPipeline:
    """Initialize decoding for one mveeg dataset root or a list of them.

    A list is analyzed as one cohort. Its datasets must share task, stage and
    trial columns, and subject indices must be unique across them.
    """

    return DecodingPipeline(dataset)


def _decode_job(
    pipeline: DecodingPipeline,
    subject: str,
    *,
    path: Path,
    target: str,
    classes: dict[str, list[object]],
    evidence: dict[str, list[object]],
    generalization: dict[str, list[object]] | None,
    store_metadata: list[str] | None,
    seed: int,
    output: str,
    n_jobs: int,
    progress: bool,
) -> dict:
    """Prepare and decode one subject; errors are returned with the failing phase."""

    phase = "preparation"
    try:
        prepared = _prepare_subject(
            pipeline,
            subject=subject,
            target=target,
            classes=classes,
            evidence=evidence,
            generalization=generalization,
            store_metadata=store_metadata,
        )
        # Subjects run one at a time, so check trial types before the long fit.
        require_matching_trial_types(path, prepared["trials"])
        phase = "model fitting"
        decoded = decode_subject(
            subject=subject,
            data=prepared["data"],
            class_labels=prepared["class_labels"],
            evidence_labels=prepared["evidence_labels"],
            generalization_labels=prepared["generalization_labels"],
            condition_values=prepared["condition_values"],
            trial_ids=prepared["trials"]["epoch_index"].to_numpy(dtype=int),
            times=prepared["time_bins"]["time"].to_numpy(dtype=int),
            class_order=list(classes),
            classifier=pipeline._classifier["name"],
            classifier_parameters=pipeline._classifier["parameters"],
            folds=pipeline._cv["folds"],
            repeats=pipeline._cv["repeats"],
            trial_averaging=pipeline._cv["trial_averaging"],
            permutations=pipeline._cv["permutations"],
            seed=seed,
            output=output,
            n_jobs=n_jobs,
            progress=progress,
        )
        phase = "result persistence"
        _name_pattern_channels(decoded, prepared["channels"])
        return {
            "trials": prepared["trials"],
            "tables": decoded.tables,
            "classifier": decoded.classifier,
            "components": decoded.pattern_components,
            "channels": prepared["channels"],
            "time_bins": prepared["time_bins"],
        }
    except Exception as error:  # reported by save_subjects with the subject and phase
        return {"error": error, "phase": phase}


def _prepare_subject(
    pipeline: DecodingPipeline,
    *,
    subject: str,
    target: str,
    classes: dict[str, list[object]],
    evidence: dict[str, list[object]],
    generalization: dict[str, list[object]] | None,
    store_metadata: list[str] | None,
) -> dict[str, object]:
    epochs, metadata = load_subject_epochs_and_metadata(
        pipeline._subject_dataset(subject),
        subject,
        preload=True,
    )
    if pipeline._metadata_variables:
        metadata = assign_metadata_variables(metadata, pipeline._metadata_variables)
    selected, class_labels, evidence_labels, generalization_labels, rows = select_trials(
        metadata,
        target=target,
        classes=classes,
        evidence=evidence,
        generalization=generalization,
        **pipeline._trial_selection,
    )
    identity = ["subject_index", "epoch_index"]
    if store_metadata is None:
        metadata_columns = [column for column in selected.columns if column not in identity]
    else:
        missing = [column for column in store_metadata if column not in selected.columns]
        if missing:
            raise ValueError(
                f"store_metadata columns are missing after transform_metadata: {missing}."
            )
        metadata_columns = list(store_metadata)
    leading = [*identity, "class", "evidence_group"]
    saved_columns = [*leading, *metadata_columns]
    folded: dict[str, list[str]] = {}
    for column in saved_columns:
        folded.setdefault(column.casefold(), []).append(column)
    collisions = [columns for columns in folded.values() if len(columns) > 1]
    if collisions:
        raise ValueError(
            "Stored trial columns must be unique ignoring case for DuckDB; "
            f"collisions={collisions}. Use store_metadata to select unambiguous columns."
        )
    trials = selected.loc[:, [*identity, *metadata_columns]].copy()
    trials.insert(2, "class", class_labels)
    trials.insert(3, "evidence_group", evidence_labels)
    data, time_bins, channels = prepare_subject_epochs(epochs, rows, **pipeline._epoch_preparation)

    return {
        "data": data,
        "class_labels": class_labels,
        "evidence_labels": evidence_labels,
        "generalization_labels": generalization_labels,
        "condition_values": selected[target].to_numpy(dtype=object),
        "trials": trials[saved_columns],
        "channels": channels,
        "time_bins": time_bins,
    }


def _normalize_store_metadata(store_metadata: Sequence[str] | None) -> list[str] | None:
    """Validate optional metadata columns retained in the trials table."""

    if store_metadata is None:
        return None
    if not is_value_list(store_metadata):
        raise TypeError("store_metadata must be a sequence of column names or None.")
    columns = value_list(store_metadata)
    if any(not isinstance(column, str) or not column.strip() for column in columns):
        raise ValueError("store_metadata column names must be non-empty strings.")
    folded = [column.casefold() for column in columns]
    if len(set(folded)) != len(folded):
        raise ValueError("store_metadata column names must be unique ignoring case.")
    always_stored = {"subject_index", "epoch_index", "class", "evidence_group"}
    redundant = [column for column in columns if column.casefold() in always_stored]
    if redundant:
        raise ValueError(
            f"store_metadata must not include columns that are always stored: {redundant}."
        )
    return columns


def _name_pattern_channels(decoded: SubjectDecoding, channels: pd.DataFrame) -> None:
    table = decoded.tables["patterns"].copy()
    names = channels["channel"].tolist()
    table["channel"] = table.pop("channel_index").map(dict(enumerate(names)))
    keys = ["subject_index"]
    if "repeat" in table:
        keys.extend(["repeat", "fold"])
    decoded.tables["patterns"] = table[[*keys, "time", "channel", "component", "pattern"]]
