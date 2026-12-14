"""Dataset binding and trial/epoch setup methods shared by model pipelines."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from importlib.metadata import version
from numbers import Real
from os import PathLike
from pathlib import Path
from typing import Self

import mne
import numpy as np
import pandas as pd

from .._dataset.manifest import (
    load_subject_epochs_and_metadata,
    load_validated_manifest,
    read_trial_schema,
    subject_input_fingerprint,
)
from .._dataset.metadata import assign_metadata_variables, validate_metadata_variables
from .._dataset.selection import read_subject_selection
from .._dataset.trials import merge_subject_types
from .._results.store import delete_subject, subject_state
from .._values import is_value_list, value_list
from .epochs import prepare_subject_epochs

DEFAULT_DROP_TYPES = ("eog", "eyegaze", "pupil", "misc")


class ModelPipeline:
    """Lazy model analysis bound to one or more manifest-backed EEG datasets.

    Decoding and encoding pipelines share this dataset binding and the
    ``transform_metadata()``, ``select_trials()`` and ``prepare_epochs()``
    setup methods; each adds its own model methods. A list of datasets is
    analyzed as one cohort.
    """

    # Model name used in messages, for example "Decoding".
    _name = "Model"

    def __init__(self, dataset: str | Path | Sequence[str | Path]):
        """Validate dataset roots without loading any subject signal data."""

        if isinstance(dataset, (str, PathLike)):
            self.dataset: Path | tuple[Path, ...] = Path(dataset).expanduser().resolve()
            self._roots: tuple[Path, ...] = (self.dataset,)
        elif isinstance(dataset, (list, tuple)) and all(
            isinstance(root, (str, PathLike)) for root in dataset
        ):
            if not dataset:
                raise ValueError("dataset must name at least one dataset root.")
            self.dataset = tuple(Path(root).expanduser().resolve() for root in dataset)
            self._roots = self.dataset
        else:
            raise TypeError("dataset must be a dataset root path or a list of them.")
        self._refresh_dataset()
        self._metadata_variables: dict[str, Callable[[pd.DataFrame], object]] = {}
        self._trial_selection = {
            "qc": "final_status",
            "keep": ["accepted"],
            "exclude": {},
        }
        self._epoch_preparation = {
            "crop": [0.0, 0.8],
            "time_bin": 50,
            "drop_channel_types": list(DEFAULT_DROP_TYPES),
            "drop_channels": [],
        }

    def transform_metadata(self, **variables: Callable[[pd.DataFrame], object]) -> Self:
        """Register ordered DataFrame-to-column analysis variable functions."""

        validate_metadata_variables(variables)
        self._metadata_variables = dict(variables)
        return self

    def select_trials(
        self,
        *,
        qc: str | None = "final_status",
        keep: Sequence[object] = ("accepted",),
        exclude: Mapping[str, Sequence[object] | str] | None = None,
    ) -> Self:
        """Register trial quality and metadata exclusions."""

        if qc is not None and (not isinstance(qc, str) or qc.strip() == ""):
            raise ValueError("qc must be a non-empty column name or None.")
        normalized_exclude: dict[str, tuple[object, ...] | str] = {}
        for column, rule in (exclude or {}).items():
            if not isinstance(column, str) or column.strip() == "":
                raise ValueError("exclude keys must be non-empty metadata column names.")
            if isinstance(rule, str) and rule == "notna":
                normalized_exclude[column] = "notna"
            elif not is_value_list(rule):
                raise TypeError("exclude rules must be lists or arrays of values, or 'notna'.")
            else:
                normalized_exclude[column] = tuple(value_list(rule))
        self._trial_selection = {
            "qc": qc,
            "keep": list(keep),
            "exclude": normalized_exclude,
        }
        return self

    def prepare_epochs(
        self,
        *,
        crop: tuple[float | None, float | None] | None = (0.0, 0.8),
        time_bin: float = 50,
        drop_channel_types: Sequence[str] = DEFAULT_DROP_TYPES,
        drop_channels: Sequence[str] = (),
    ) -> Self:
        """Register epoch cropping, time bins, and analysis channels."""

        if crop is not None:
            if len(crop) != 2:
                raise ValueError("crop must contain start/end times in seconds.")
            # None keeps the epoch's own start or end, as in mne.Epochs.crop.
            crop_value = [None if bound is None else float(bound) for bound in crop]
            bounds = [bound for bound in crop_value if bound is not None]
            if not np.all(np.isfinite(bounds)) or (len(bounds) == 2 and bounds[0] >= bounds[1]):
                raise ValueError("crop must contain finite increasing start/end times in seconds.")
        else:
            crop_value = None
        if (
            isinstance(time_bin, (bool, np.bool_))
            or not isinstance(time_bin, Real)
            or not float(time_bin).is_integer()
            or time_bin < 1
        ):
            raise ValueError("time_bin must be a positive whole number of milliseconds.")
        self._epoch_preparation = {
            "crop": crop_value,
            "time_bin": int(time_bin),
            "drop_channel_types": list(drop_channel_types),
            "drop_channels": list(drop_channels),
        }
        return self

    @property
    def subject_indices(self) -> tuple[str, ...]:
        """Return subject indices from the most recently validated manifest."""

        return tuple(self._manifest["subject_index"].astype(str))

    def _refresh_dataset(self) -> None:
        manifests = [load_validated_manifest(root) for root in self._roots]
        excluded: set[str] = set()
        for root, manifest in zip(self._roots, manifests, strict=True):
            subjects = tuple(manifest["subject_index"].astype(str))
            excluded.update(read_subject_selection(root, subjects)["subject_index"])
        self._manifest = pd.concat(manifests, ignore_index=True)
        self._subject_roots = {
            str(subject): root
            for root, manifest in zip(self._roots, manifests, strict=True)
            for subject in manifest["subject_index"]
        }
        if len(self._subject_roots) < len(self._manifest):
            index = self._manifest["subject_index"].astype(str)
            duplicates = sorted(set(index[index.duplicated()]))
            raise ValueError(
                f"Subjects {duplicates} appear in more than one dataset; subject indices "
                "must be unique across datasets."
            )
        for column in ("task", "stage"):
            values = sorted(set(self._manifest[column].astype(str)))
            if len(values) > 1:
                raise ValueError(f"Datasets must share one {column}, found {values}.")
        if len(self._roots) > 1:
            try:
                merge_subject_types({str(root): read_trial_schema(root) for root in self._roots})
            except ValueError as error:
                raise ValueError(f"Datasets have different trial columns. {error}") from None
        self._excluded_subjects = frozenset(excluded)
        self.task = str(self._manifest["task"].iloc[0])
        self.stage = str(self._manifest["stage"].iloc[0])
        if self.stage not in {"prepared", "preprocessed"}:
            raise ValueError(
                f"{self._name} requires a prepared or preprocessed dataset, "
                f"found stage {self.stage!r}."
            )

    def _common_config(self) -> dict[str, object]:
        """Configuration every model result file stores.

        The configuration is fingerprinted, so a key added here changes the
        fingerprint of every existing result file.
        """

        return {
            "mveeg_version": version("mveeg"),
            "dataset": {
                "root": (
                    str(self.dataset)
                    if isinstance(self.dataset, Path)
                    else [str(root) for root in self.dataset]
                ),
                "task": self.task,
                "stage": self.stage,
            },
            "metadata_variables": list(self._metadata_variables),
            "trial_selection": self._trial_selection,
            "epoch_preparation": self._epoch_preparation,
        }

    def _subject_dataset(self, subject: str) -> Path:
        """Dataset root that holds one subject."""

        return self._subject_roots[subject]

    def _load_subject(self, subject: str) -> tuple[mne.BaseEpochs, pd.DataFrame]:
        """One subject's epochs and trial metadata after ``transform_metadata()``."""

        epochs, metadata = load_subject_epochs_and_metadata(
            self._subject_dataset(subject), subject, preload=True
        )
        if self._metadata_variables:
            metadata = assign_metadata_variables(metadata, self._metadata_variables)
        return epochs, metadata

    def _bin_epochs(
        self, epochs: mne.BaseEpochs, rows: np.ndarray
    ) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
        """Selected trials ``rows`` cropped and binned by ``prepare_epochs()`` (data in volts).

        Returns the data (trials, channels, bins), the time-bin table and the
        channel table, as ``prepare_subject_epochs``.
        """

        return prepare_subject_epochs(epochs, rows, **self._epoch_preparation)

    def _included_subjects(self, *, stacklevel: int = 3) -> list[str]:
        """Subjects that ``subject_selection.tsv`` keeps; warns when none are left."""

        subjects = [s for s in self.subject_indices if s not in self._excluded_subjects]
        if not subjects:
            warnings.warn(
                "All subjects are excluded; no subjects to analyze.", stacklevel=stacklevel
            )
        return subjects

    def _input_fingerprints(self, subjects: Iterable[str]) -> dict[str, str]:
        """Input fingerprint of each subject."""

        return {
            subject: subject_input_fingerprint(
                self._subject_roots[subject], self._manifest, subject, self._metadata_variables
            )
            for subject in subjects
        }

    def _subjects_to_fit(
        self, path: Path, recompute: str, *, subject_tables: tuple[str, ...]
    ) -> tuple[dict[str, str], list[str]] | None:
        """Remove excluded subjects from the file and choose the subjects to (re)fit.

        Returns the included subjects' input fingerprints and the subjects to
        fit, or ``None`` when every subject is excluded. Excluded subjects are
        removed unless ``recompute='never'``, and are never read or
        fingerprinted.
        """

        saved = subject_state(path)
        if recompute != "never":
            for subject in self._excluded_subjects:
                if subject in saved:
                    delete_subject(path, subject, subject_tables=subject_tables)
        included = self._included_subjects(stacklevel=4)
        if not included:
            return None
        fingerprints = self._input_fingerprints(included)
        subjects = []
        for subject in included:
            status, previous = saved.get(subject, ("missing", None))
            changed = previous != fingerprints[subject]
            if recompute == "all" or status != "complete" or (recompute == "changed" and changed):
                subjects.append(subject)
            elif recompute == "never" and changed:
                warnings.warn(
                    f"Input changed for subject {subject}, but recompute='never' "
                    "reuses the result.",
                    stacklevel=3,
                )
        return fingerprints, subjects
