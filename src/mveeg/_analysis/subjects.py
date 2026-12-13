"""The per-subject save loop shared by model pipelines."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from joblib import Parallel, delayed
from tqdm.auto import tqdm

from .._results.store import (
    completed_subjects,
    mark_failed,
    mark_pending,
    require_matching_trial_types,
)


def save_subjects(
    path: Path,
    subjects: list[str],
    fingerprints: dict[str, str],
    *,
    job: Callable[[str], dict],
    write: Callable[..., None],
    label: str,
    subject_tables: tuple[str, ...],
    n_jobs: int,
    progress: bool,
) -> None:
    """Run ``job`` for each subject and save each result in its own transaction.

    ``job(subject)`` returns the keyword arguments of ``write`` beyond path,
    subject and fingerprint (always including ``trials``), or
    ``{"error": ..., "phase": ...}``. Jobs run in parallel with ``n_jobs`` > 1
    and are saved in subject order. A subject's old result is replaced only
    when its new result is saved; the loop stops at the first failure, which
    deletes that subject's rows and records the reason.
    """

    results = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(job)(subject) for subject in subjects
    )
    bar = tqdm(total=len(subjects), desc=label, disable=not progress)
    try:
        for subject, outcome in zip(subjects, results, strict=True):
            phase = outcome.get("phase", "result persistence")
            try:
                if "error" in outcome:
                    raise outcome["error"]
                phase = "preparation"
                require_matching_trial_types(path, outcome["trials"])
                phase = "result persistence"
                mark_pending(path, subject, fingerprints[subject], subject_tables=subject_tables)
                write(path, subject=subject, fingerprint=fingerprints[subject], **outcome)
            except Exception as error:
                mark_failed(
                    path, subject, fingerprints[subject], str(error), subject_tables=subject_tables
                )
                raise RuntimeError(
                    f"{label} {phase} failed for subject {subject}: {error}"
                ) from error
            bar.update()
    finally:
        # After a failure, stop the jobs still running instead of leaving them to shutdown.
        results.close()
        bar.close()
    if completed_subjects(path) == 0:
        raise RuntimeError(f"No subject completed; inspect the subjects table in {path}.")
