"""Temporal generalization of held-out component expression.

A fold model fitted at training time ``s`` supplies the training mean and the
expression filters of time ``s``. They are applied unchanged to each held-out
trial's EEG at every test time ``t``. At ``t == s`` this is exactly the
same-time ``pattern_expression`` score, because both use the same filters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._reference import ExpressionReference, held_out_reference_rows


@dataclass
class FoldGeneralization:
    """Condition sums of one fold's held-out scores and its reference offsets."""

    labels: list[object]
    sums: np.ndarray  # labels x components x training times x test times
    counts: np.ndarray  # held-out trials per label
    offsets: np.ndarray  # references x training times x test times


def score_from_training_time(
    data: np.ndarray,
    train_mean: np.ndarray,
    filters: np.ndarray,
    train_index: int,
) -> np.ndarray:
    """Score trials at every test time with the model fitted at one training time.

    Returns an array of trials x components x test times.
    """

    centered = data - train_mean[:, :, [train_index]]
    return np.einsum("nct,kc->nkt", centered, filters[:, :, train_index])


def fold_generalization(
    *,
    fold: int,
    data: np.ndarray,
    train_rows: np.ndarray,
    test_rows: np.ndarray,
    train_mean: np.ndarray,
    filters: np.ndarray,
    expression_labels: np.ndarray,
    references: tuple[ExpressionReference, ...],
) -> FoldGeneralization:
    """Score one fold's held-out trials for every training and test time pair.

    Reference offsets use the same held-out code-0 trials as same-time
    referencing, including never-trained expression-only trials.
    """

    test_labels = expression_labels[test_rows]
    labels = list(pd.unique(test_labels))
    masks = [test_labels == label for label in labels]
    members = [held_out_reference_rows(plan, train_rows, fold) for plan in references]
    n_components, _, n_times = filters.shape
    sums = np.empty((len(labels), n_components, n_times, n_times))
    offsets = np.empty((len(references), n_times, n_times))
    for train_index in range(n_times):
        scores = score_from_training_time(data[test_rows], train_mean, filters, train_index)
        for label_index, mask in enumerate(masks):
            sums[label_index, :, train_index, :] = scores[mask].sum(axis=0)
        for reference_index, (plan, rows) in enumerate(zip(references, members)):
            reference_scores = score_from_training_time(
                data[rows], train_mean, filters[[plan.component_index]], train_index
            )
            offsets[reference_index, train_index, :] = reference_scores[:, 0, :].mean(axis=0)
    counts = np.array([int(mask.sum()) for mask in masks])
    return FoldGeneralization(labels=labels, sums=sums, counts=counts, offsets=offsets)


def generalization_tables(
    parts: list[FoldGeneralization],
    *,
    subject: str,
    components: list[str],
    references: tuple[ExpressionReference, ...],
    times: np.ndarray,
) -> dict[str, pd.DataFrame]:
    """Pool fold results into trial-weighted condition grids.

    Each held-out trial counts once, so a condition mean weights each fold by
    its number of held-out trials. The reference of a condition is the same
    trial-weighted mixture of fold offsets that same-time referencing gives.
    """

    sums: dict[object, np.ndarray] = {}
    counts: dict[object, int] = {}
    weighted_offsets: dict[object, np.ndarray] = {}
    for part in parts:
        for label_index, label in enumerate(part.labels):
            count = int(part.counts[label_index])
            if label not in sums:
                sums[label] = np.zeros_like(part.sums[label_index])
                counts[label] = 0
                weighted_offsets[label] = np.zeros_like(part.offsets)
            sums[label] += part.sums[label_index]
            counts[label] += count
            weighted_offsets[label] += count * part.offsets

    n_cells = len(times) ** 2
    train_times = np.repeat(times, len(times))
    test_times = np.tile(times, len(times))
    raw_tables, referenced_tables = [], []
    for label in sums:
        means = sums[label] / counts[label]
        for component_index, component in enumerate(components):
            raw_tables.append(
                pd.DataFrame(
                    {
                        "subject_index": np.repeat(subject, n_cells),
                        "condition": np.repeat(label, n_cells),
                        "component": np.repeat(component, n_cells),
                        "train_time": train_times,
                        "test_time": test_times,
                        "expression": means[component_index].reshape(-1),
                        "n_trials": np.repeat(counts[label], n_cells),
                    }
                )
            )
        reference_means = weighted_offsets[label] / counts[label]
        for reference_index, plan in enumerate(references):
            raw = means[plan.component_index].reshape(-1)
            reference = reference_means[reference_index].reshape(-1)
            referenced_tables.append(
                pd.DataFrame(
                    {
                        "subject_index": np.repeat(subject, n_cells),
                        "condition": np.repeat(label, n_cells),
                        "component": np.repeat(plan.component, n_cells),
                        "train_time": train_times,
                        "test_time": test_times,
                        "raw_expression": raw,
                        "reference_expression": reference,
                        "expression": raw - reference,
                        "n_trials": np.repeat(counts[label], n_cells),
                    }
                )
            )

    tables = {"generalization": _sorted(raw_tables)}
    if references:
        tables["referenced_generalization"] = _sorted(referenced_tables)
    return tables


def _sorted(tables: list[pd.DataFrame]) -> pd.DataFrame:
    order = ["subject_index", "condition", "component", "train_time", "test_time"]
    return pd.concat(tables, ignore_index=True).sort_values(order).reset_index(drop=True)
