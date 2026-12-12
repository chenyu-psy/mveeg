"""Researcher-facing encoding configuration and Bayesian slope orchestration."""

from __future__ import annotations

import secrets
import warnings
from collections.abc import Callable, Mapping, Sequence
from importlib.metadata import version
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm.auto import tqdm

from .._analysis.epochs import average_time_bins, build_time_bins, channels_to_drop
from .._analysis.jobs import resolve_n_jobs
from .._analysis.topography import build_topography_coord_table
from .._dataset.manifest import (
    load_subject_epochs_and_metadata,
    load_subject_metadata,
    load_validated_manifest,
    subject_paths,
)
from .._dataset.metadata import assign_metadata_variables, validate_metadata_variables
from .._dataset.selection import read_subject_selection
from .._provenance import fingerprint, fingerprint_files, settings_fingerprint
from .._results.store import (
    delete_subject,
    require_matching_trial_types,
    update_analysis_fingerprint,
)
from .._values import is_value_list, value_list
from ._engine import SAMPLER
from ._prepare import (
    DEFAULT_DROP_TYPES,
    Formula,
    _ordered_unique,
    build_design,
    check_component_identifiability,
    design_diagnostics,
    parse_formula,
    select_trials,
)
from ._priors import LKJ, LogNormal, resolve_priors
from ._slopes import (
    _BF_DRAWS,
    _SUMMARY_DRAWS,
    FitSettings,
    bin_seed,
    design_transform,
    fit_bin,
    subject_statistics,
)
from ._storage import (
    RESULT_COLUMNS,
    SUBJECT_TABLES,
    completed_subjects,
    initialize_subject_store,
    mark_failed,
    mark_pending,
    priors_table,
    read_analysis,
    result_path,
    subject_state,
    write_hierarchical,
    write_subject,
)


class EncodingPipeline:
    """Lazy encoding analysis bound to one manifest-backed EEG dataset."""

    def __init__(self, dataset: str | Path):
        self.dataset = Path(dataset).expanduser().resolve()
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

    def transform_metadata(
        self,
        **variables: Callable[[pd.DataFrame], object],
    ) -> EncodingPipeline:
        """Register ordered DataFrame-to-column analysis variables."""

        validate_metadata_variables(variables)
        self._metadata_variables = dict(variables)
        return self

    def select_trials(
        self,
        *,
        qc: str | None = "final_status",
        keep: Sequence[object] = ("accepted",),
        exclude: Mapping[str, Sequence[object] | str] | None = None,
    ) -> EncodingPipeline:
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
    ) -> EncodingPipeline:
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

    def estimate_subject_slopes(
        self,
        *,
        formula: str,
        prior: Mapping[str, object] | None = None,
        bf_tests: Sequence[str] | None = None,
        bf_method: str = "draws",
        file: str | Path,
        recompute: str = "never",
        seed: int | None = None,
        n_jobs: int = 1,
        progress: bool = True,
    ) -> None:
        """Fit the Bayesian slope model to each subject alone and save per-subject results.

        Each subject and time bin is fitted separately (no pooling), with the
        same model and formula grammar as ``estimate_hierarchical_slopes()``
        but without ``(... | subject)``; ``(1 | column)`` is optional. Prior
        classes are ``"component"`` (slope pattern sizes) and ``"condition"``.
        ``bf_tests=["component"]`` adds, per subject, component and bin, the
        log BF of the model with versus without that component ("does this
        person show the pattern"). Results are per subject only: population
        conclusions come from ``estimate_hierarchical_slopes()``.

        Subjects are saved one at a time. ``recompute`` is ``"never"`` (reuse
        complete subjects), ``"changed"`` (also refit subjects whose input
        changed) or ``"all"``. ``n_jobs`` fits subjects in parallel.
        """

        self._refresh_dataset()
        parsed = parse_formula(formula, hierarchical=False)
        if recompute not in {"never", "changed", "all"}:
            raise ValueError("recompute must be 'never', 'changed', or 'all'.")
        classes = {"component": LogNormal}
        if parsed.condition is not None:
            classes["condition"] = LogNormal
        priors = resolve_priors(prior, classes=classes, function="estimate_subject_slopes")
        tests = _validate_bf_tests(bf_tests, {"component"}, "estimate_subject_slopes")
        _validate_bf_method(bf_method)
        n_jobs = resolve_n_jobs(n_jobs)
        progress = bool(progress)

        path = result_path(file)
        existing = read_analysis(path, recompute=recompute)
        seed = _resolve_seed(seed, existing)
        config = self._slope_config("subject_slopes", parsed, priors, tests, bf_method, seed)
        analysis_fingerprint = settings_fingerprint(config)
        existing = _sync_fingerprint(path, existing, analysis_fingerprint)
        reset = existing is not None and existing["fingerprint"] != analysis_fingerprint
        if reset and recompute != "all":
            raise ValueError(
                "Existing result file uses incompatible analysis settings; "
                "use another file or recompute='all'."
            )
        initialize_subject_store(
            path,
            mveeg_version=config["mveeg_version"],
            seed=seed,
            config=config,
            fingerprint=analysis_fingerprint,
            priors=priors_table(priors),
            reset=reset,
        )

        saved = subject_state(path)
        if recompute != "never":
            for subject in self._excluded_subjects:
                if subject in saved:
                    delete_subject(path, subject, subject_tables=SUBJECT_TABLES)
        included = [s for s in self.subject_indices if s not in self._excluded_subjects]
        if not included:
            warnings.warn("All subjects are excluded; no subjects to analyze.", stacklevel=2)
            return None
        fingerprints = {subject: _input_fingerprint(self, subject) for subject in included}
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
                    stacklevel=2,
                )

        settings = FitSettings(
            level="subject",
            components=parsed.components,
            random=(),
            correlated=False,
            condition=parsed.condition,
            priors=priors,
            bf_tests=tests,
            bf_method=bf_method,
        )
        results = Parallel(n_jobs=n_jobs, return_as="generator")(
            delayed(_subject_job)(self, subject, parsed, settings, seed) for subject in subjects
        )
        bar = tqdm(total=len(subjects), desc="Subject slopes", disable=not progress)
        try:
            for subject, outcome in zip(subjects, results, strict=True):
                phase = outcome.get("phase", "result persistence")
                try:
                    if "error" in outcome:
                        raise outcome["error"]
                    phase = "preparation"
                    require_matching_trial_types(path, outcome["trials"])
                    phase = "result persistence"
                    mark_pending(path, subject, fingerprints[subject])
                    write_subject(
                        path,
                        subject=subject,
                        fingerprint=fingerprints[subject],
                        trials=outcome["trials"],
                        tables=outcome["tables"],
                        predictors=outcome["predictors"],
                        channels=outcome["channels"],
                        time_bins=outcome["time_bins"],
                    )
                except Exception as error:
                    mark_failed(path, subject, fingerprints[subject], str(error))
                    raise RuntimeError(
                        f"Subject slopes {phase} failed for subject {subject}: {error}"
                    ) from error
                bar.update()
        finally:
            bar.close()

        if completed_subjects(path) == 0:
            raise RuntimeError(
                f"No subject completed the slope fit; inspect the subjects table in {path}."
            )
        return None

    def estimate_hierarchical_slopes(
        self,
        *,
        formula: str,
        prior: Mapping[str, object] | None = None,
        bf_tests: Sequence[str] | None = None,
        bf_method: str = "draws",
        file: str | Path,
        recompute: str = "changed",
        seed: int | None = None,
        n_jobs: int = 1,
        progress: bool = True,
    ) -> None:
        """Fit the hierarchical Bayesian slope model to all subjects and save the result.

        The formula carries the hierarchy: ``(terms | subject)`` adds
        correlated subject deviations, ``(terms || subject)`` independent
        ones, and no subject term fits population patterns only.
        ``(1 | column)`` adds condition patterns orthogonal to the theory.
        Prior classes are ``"population"``, ``"random"``, ``"condition"``
        (``lognormal``) and ``"random_correlation"`` (``lkj``). ``bf_tests``
        chooses from ``"population"``, ``"random"``, ``"individual"`` and
        ``"random_correlation"``; ``bf_method`` is ``"draws"`` (from the full
        model's posterior) or ``"bridge"`` (fit each reduced model).

        The fit is one unit written in one transaction. ``recompute="changed"``
        reuses an existing result with the same settings and data and refits
        when the subject set or any subject's data changed; ``"all"`` always
        refits. ``n_jobs`` fits time bins in parallel.
        """

        self._refresh_dataset()
        if recompute == "never":
            raise ValueError(
                "recompute='never' is not available for estimate_hierarchical_slopes(): "
                "all subjects are pooled into one fit, so there are no per-subject results "
                "to keep. Use 'changed' (reuse the result unless the data changed) or 'all'."
            )
        if recompute not in {"changed", "all"}:
            raise ValueError("recompute must be 'changed' or 'all'.")
        parsed = parse_formula(formula, hierarchical=True)
        correlated = parsed.correlated and len(parsed.random) > 1
        classes = {"population": LogNormal}
        if parsed.random:
            classes["random"] = LogNormal
        if parsed.condition is not None:
            classes["condition"] = LogNormal
        if correlated:
            classes["random_correlation"] = LKJ
        priors = resolve_priors(prior, classes=classes, function="estimate_hierarchical_slopes")
        tests = _validate_bf_tests(
            bf_tests,
            {"population", "random", "individual", "random_correlation"},
            "estimate_hierarchical_slopes",
        )
        if {"random", "individual"} & set(tests) and not parsed.random:
            raise ValueError(
                "bf_tests 'random' and 'individual' need subject deviations; add a "
                "(... | subject) term to the formula."
            )
        if "random_correlation" in tests and not correlated:
            raise ValueError(
                "bf_tests 'random_correlation' needs correlated subject deviations of at "
                "least two components: write them as (a + b | subject), not '||'."
            )
        _validate_bf_method(bf_method)
        n_jobs = resolve_n_jobs(n_jobs)
        progress = bool(progress)

        path = result_path(file)
        existing = read_analysis(path, recompute=recompute)
        seed = _resolve_seed(seed, existing)
        config = self._slope_config("hierarchical_slopes", parsed, priors, tests, bf_method, seed)
        analysis_fingerprint = settings_fingerprint(config)
        existing = _sync_fingerprint(path, existing, analysis_fingerprint)
        if (
            existing is not None
            and existing["fingerprint"] != analysis_fingerprint
            and recompute != "all"
        ):
            raise ValueError(
                "Existing result file uses incompatible analysis settings; "
                "use another file or recompute='all'."
            )

        included = [s for s in self.subject_indices if s not in self._excluded_subjects]
        if not included:
            warnings.warn("All subjects are excluded; no subjects to analyze.", stacklevel=2)
            return None
        fingerprints = {subject: _input_fingerprint(self, subject) for subject in included}
        if recompute == "changed" and existing is not None:
            saved = {
                s: fp for s, (status, fp) in subject_state(path).items() if status == "complete"
            }
            if saved == fingerprints:
                return None

        stats, scale, conditions, channels, time_bins, trials = _pool_subjects(
            self, included, formula, parsed, progress
        )

        settings = FitSettings(
            level="hierarchical",
            components=parsed.components,
            random=parsed.random,
            correlated=correlated,
            condition=parsed.condition,
            priors=priors,
            bf_tests=tests,
            bf_method=bf_method,
        )
        K = len(parsed.components)
        transforms = [design_transform(K, scale, conditions, s.conditions) for s in stats]
        A = np.stack([T.T @ s.A @ T for T, s in zip(transforms, stats, strict=True)])
        n = np.array([s.n for s in stats])
        times = time_bins["time"].to_numpy(dtype=int)

        def bin_inputs(t):
            B = np.stack([T.T @ s.B[t] for T, s in zip(transforms, stats, strict=True)])
            C = np.stack([s.C[t] for s in stats])
            return B, C

        jobs = (
            delayed(fit_bin)(
                A, *bin_inputs(t), n, settings=settings, scale=scale, seed=bin_seed(seed, times[t])
            )
            for t in range(len(times))
        )
        rows = list(
            tqdm(
                Parallel(n_jobs=n_jobs, return_as="generator")(jobs),
                total=len(times),
                desc="Hierarchical slopes",
                disable=not progress,
            )
        )
        tables = _hierarchical_tables(rows, times, included, channels)
        write_hierarchical(
            path,
            mveeg_version=config["mveeg_version"],
            seed=seed,
            config=config,
            fingerprint=analysis_fingerprint,
            subjects=fingerprints,
            support={
                "trials": trials,
                "predictors": _predictors(parsed),
                "channels": channels,
                "time_bins": time_bins,
                "priors": priors_table(priors),
            },
            tables=tables,
        )
        return None

    def _slope_config(self, analysis, parsed, priors, tests, bf_method, seed) -> dict:
        return {
            "mveeg_version": _version(),
            "analysis": analysis,
            "dataset": {"root": str(self.dataset), "task": self.task, "stage": self.stage},
            "metadata_variables": list(self._metadata_variables),
            "trial_selection": self._trial_selection,
            "epoch_preparation": self._epoch_preparation,
            "formula": parsed.text,
            "prior": {
                name: {"distribution": p.distribution, **p.settings()} for name, p in priors.items()
            },
            "prior_units": "µV per code SD",
            "bf_tests": list(tests),
            "bf_method": bf_method,
            "sampler": {
                **SAMPLER,
                "walkers": "max(4 x parameters, 24)",
                "warm_up": "first half of the steps",
                "bf_draws": _BF_DRAWS,
                "summary_draws": _SUMMARY_DRAWS,
                "optimizer_starts": 3,
            },
            "interval": 0.95,
            "seed": seed,
        }

    @property
    def subject_indices(self) -> tuple[str, ...]:
        return tuple(self._manifest["subject_index"].astype(str))

    def _refresh_dataset(self) -> None:
        self._manifest = load_validated_manifest(self.dataset)
        selection = read_subject_selection(self.dataset, self.subject_indices)
        self._excluded_subjects = frozenset(selection["subject_index"])
        self.task = str(self._manifest["task"].iloc[0])
        self.stage = str(self._manifest["stage"].iloc[0])
        if self.stage not in {"prepared", "preprocessed"}:
            raise ValueError(
                f"Encoding requires a prepared or preprocessed dataset, found stage {self.stage!r}."
            )


def init_pipeline(dataset: str | Path) -> EncodingPipeline:
    """Initialize encoding for one standard mveeg dataset root."""

    return EncodingPipeline(dataset)


def _validate_bf_tests(bf_tests, allowed: set[str], function: str) -> tuple[str, ...]:
    if bf_tests is None:
        return ()
    if isinstance(bf_tests, str) or not is_value_list(bf_tests):
        raise TypeError(f"bf_tests must be None or a list of test names from {sorted(allowed)}.")
    tests = tuple(dict.fromkeys(bf_tests))
    unknown = [test for test in tests if test not in allowed]
    if unknown:
        raise ValueError(f"{function}() has no bf_tests {unknown}; choose from {sorted(allowed)}.")
    return tests


def _validate_bf_method(bf_method: str) -> None:
    if bf_method not in {"draws", "bridge"}:
        raise ValueError("bf_method must be 'draws' or 'bridge'.")


def _resolve_seed(seed, existing) -> int:
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
            raise ValueError("seed must be a non-negative integer or None.")
        return int(seed)
    if existing is not None and existing.get("seed") is not None:
        return int(existing["seed"])
    return secrets.randbelow(2**63 - 1)


def _sync_fingerprint(path: Path, existing, analysis_fingerprint: str):
    """Accept files with the same settings written by another version or location."""
    if (
        existing is not None
        and existing["fingerprint"] is not None
        and existing["fingerprint"] != analysis_fingerprint
        and settings_fingerprint(existing["config"]) == analysis_fingerprint
    ):
        update_analysis_fingerprint(path, analysis_fingerprint)
        existing["fingerprint"] = analysis_fingerprint
    return existing


def _predictors(parsed: Formula) -> pd.DataFrame:
    rows = [{"predictor": name, "role": "component"} for name in parsed.components]
    if parsed.condition is not None:
        rows.append({"predictor": parsed.condition, "role": "condition"})
    return pd.DataFrame(rows, columns=["predictor", "role"])


def _check_condition_space(conditions: dict, K: int, column: str | None) -> None:
    if column is not None and len(conditions) <= K + 1:
        raise ValueError(
            f"The condition term (1 | {column}) leaves no condition patterns: "
            f"{len(conditions)} conditions are fully explained by {K} components plus the "
            "intercept. Remove the condition term."
        )


def _subject_job(pipeline, subject: str, formula: Formula, settings, seed: int) -> dict:
    """Prepare and fit one subject; errors are returned with the failing phase."""

    phase = "preparation"
    try:
        prepared = _prepare_subject(pipeline, subject=subject)
        metadata = prepared["metadata"]
        parsed = parse_formula(
            formula.text, hierarchical=False, allowed_predictors=set(metadata.columns)
        )
        design = build_design(metadata, parsed, context=f"the trials of subject {subject}")
        K = len(parsed.components)
        _check_condition_space(design.conditions, K, parsed.condition)
        diagnostics = design_diagnostics(subject, design, metadata, parsed)
        phase = "model fitting"
        stats = subject_statistics(prepared["data"], design.codes, design.labels, design.conditions)
        scale = np.sqrt(stats.code_ms)
        T = design_transform(K, scale, design.conditions, list(design.conditions))
        A = (T.T @ stats.A @ T)[None]
        times = prepared["time_bins"]["time"].to_numpy(dtype=int)
        rows = [
            fit_bin(
                A,
                (T.T @ stats.B[t])[None],
                stats.C[t][None],
                np.array([stats.n]),
                settings=settings,
                scale=scale,
                seed=bin_seed(seed, subject, times[t]),
            )
            for t in range(len(times))
        ]
        channels = prepared["channels"]["channel"].tolist()
        tables = {
            "patterns_subjects": _frame(rows, "patterns_subjects", times, [subject], channels),
            "sizes_subjects": _frame(rows, "sizes", times, [subject], subject=subject),
            "diagnostics_subjects": _frame(rows, "diagnostics", times, [subject], subject=subject),
            "design_diagnostics": diagnostics.astype({"predictor": "string"}),
        }
        if settings.bf_tests:
            bf = _frame(rows, "bayes_factors", times, [subject], subject=subject)
            tables["bayes_factors_subjects"] = bf.drop(columns="component_b")
        return {
            "trials": prepared["trials"],
            "tables": {name: tables[name][list(RESULT_COLUMNS[name])] for name in tables},
            "predictors": _predictors(parsed),
            "channels": prepared["channels"],
            "time_bins": prepared["time_bins"],
        }
    except Exception as error:  # reported by the caller with the subject and phase
        return {"error": error, "phase": phase}


def _frame(rows, key, times, subjects, channels=None, *, subject=None) -> pd.DataFrame:
    """Concatenate one table's rows over bins, adding time and naming subjects/channels."""

    records = []
    for t, bin_rows in zip(times, rows, strict=True):
        for row in bin_rows.get(key, []):
            record = {"time": int(t), **row}
            if "subject" in record:
                record["subject_index"] = subjects[record.pop("subject")]
            elif subject is not None:
                record["subject_index"] = subject
            if channels is not None and "channel" in record:
                record["channel"] = channels[record["channel"]]
            records.append(record)
    frame = pd.DataFrame.from_records(records)
    if "component_b" in frame:
        frame["component_b"] = frame["component_b"].astype("string")
    return frame


def _hierarchical_tables(rows, times, subjects, channels: pd.DataFrame) -> dict[str, pd.DataFrame]:
    names = channels["channel"].tolist()
    sources = {
        "patterns_population": "patterns_population",
        "patterns_subjects": "patterns_subjects",
        "deviations_subjects": "deviations_subjects",
        "sizes_population": "sizes",
        "consistency_population": "consistency",
        "similarity_population": "similarity",
        "bayes_factors_population": "bayes_factors",
        "noise_scales_subjects": "noise_scales",
        "diagnostics_population": "diagnostics",
    }
    tables = {}
    for name, key in sources.items():
        frame = _frame(rows, key, times, subjects, names)
        if len(frame):
            tables[name] = frame[list(RESULT_COLUMNS[name])]
    return tables


def _pool_subjects(pipeline, subjects, formula: str, parsed: Formula, progress: bool):
    """Load every subject into sufficient statistics on a common channel order."""

    stats, trials, codes = [], [], []
    channels = time_bins = None
    conditions: dict[object, tuple[float, ...]] = {}
    owner: dict[object, str] = {}
    for subject in tqdm(subjects, desc="Loading subjects", disable=not progress):
        try:
            prepared = _prepare_subject(pipeline, subject=subject)
            metadata = prepared["metadata"]
            subject_formula = parse_formula(
                formula, hierarchical=True, allowed_predictors=set(metadata.columns)
            )
            design = build_design(
                metadata, subject_formula, context=f"the trials of subject {subject}", check=False
            )
            names = prepared["channels"]["channel"].tolist()
            if channels is None:
                channels, time_bins = prepared["channels"], prepared["time_bins"]
            else:
                if sorted(names) != sorted(channels["channel"]):
                    raise ValueError(
                        "channels differ from the first subject's channels "
                        f"{channels['channel'].tolist()}: {names}."
                    )
                if not prepared["time_bins"].equals(time_bins):
                    raise ValueError("time bins differ from the first subject's time bins.")
            order = [names.index(name) for name in channels["channel"]]
            for value, code in design.conditions.items():
                if value in conditions and not np.allclose(conditions[value], code):
                    raise ValueError(
                        f"condition {value!r} has codes {code} here but {conditions[value]} "
                        f"for subject {owner[value]}; every subject needs the same codes."
                    )
                conditions.setdefault(value, code)
                owner.setdefault(value, subject)
            stats.append(
                subject_statistics(
                    prepared["data"][:, order], design.codes, design.labels, design.conditions
                )
            )
            codes.append(design.codes)
            trials.append(prepared["trials"])
        except Exception as error:
            raise RuntimeError(
                f"Hierarchical slopes preparation failed for subject {subject}: {error}"
            ) from error
    check_component_identifiability(
        np.vstack(codes), list(parsed.components), context="the pooled trials"
    )
    conditions = {value: conditions[value] for value in _ordered_unique(list(conditions))}
    _check_condition_space(conditions, len(parsed.components), parsed.condition)
    scale = np.sqrt(np.mean([s.code_ms for s in stats], axis=0))
    return stats, scale, conditions, channels, time_bins, pd.concat(trials, ignore_index=True)


def _prepare_subject(pipeline: EncodingPipeline, *, subject: str) -> dict[str, object]:
    """Load, select, crop and bin one subject; EEG is returned in µV."""

    epochs, metadata = load_subject_epochs_and_metadata(pipeline.dataset, subject, preload=True)
    if pipeline._metadata_variables:
        metadata = assign_metadata_variables(metadata, pipeline._metadata_variables)
    selected, rows = select_trials(metadata, **pipeline._trial_selection)
    preparation = pipeline._epoch_preparation
    drop = channels_to_drop(
        epochs,
        drop_channel_types=preparation["drop_channel_types"],
        drop_channels=preparation["drop_channels"],
    )
    if drop:
        epochs.drop_channels(drop)
    if preparation["crop"] is not None:
        epochs.crop(tmin=preparation["crop"][0], tmax=preparation["crop"][1], include_tmax=True)
    time_bins, masks = build_time_bins(epochs.times, preparation["time_bin"])
    # MNE stores EEG in volts; the slope model works in µV.
    data = average_time_bins(epochs.get_data(copy=True)[rows], masks) * 1e6
    channels = build_topography_coord_table(info=epochs.info, channels=list(epochs.ch_names))
    leading = ["subject_index", "epoch_index"]
    trials = selected[[*leading, *[c for c in selected.columns if c not in leading]]]
    return {
        "data": data,
        "metadata": selected,
        "trials": trials,
        "channels": channels,
        "time_bins": time_bins,
    }


def _input_fingerprint(pipeline: EncodingPipeline, subject: str) -> str:
    row = pipeline._manifest.loc[pipeline._manifest["subject_index"].astype(str).eq(subject)].iloc[
        0
    ]
    paths = [
        path
        for path in subject_paths(pipeline.dataset, subject).values()
        if path is not None and path.exists()
    ]
    metadata_variables = None
    if pipeline._metadata_variables:
        metadata = load_subject_metadata(pipeline.dataset, subject)
        metadata = assign_metadata_variables(metadata, pipeline._metadata_variables)
        names = list(pipeline._metadata_variables)
        table = metadata.loc[:, names]
        metadata_variables = {
            "columns": names,
            "dtypes": [str(table[name].dtype) for name in names],
            "values": table.to_json(
                orient="split",
                date_format="iso",
                double_precision=15,
            ),
        }
    return fingerprint(
        {
            "manifest_input": row["input_fingerprint"],
            "manifest_pipeline": row["pipeline_fingerprint"],
            "files": fingerprint_files(paths, root=pipeline.dataset),
            "metadata_variables": metadata_variables,
        }
    )


def _version() -> str:
    return version("mveeg")
