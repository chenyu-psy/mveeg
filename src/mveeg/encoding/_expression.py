"""Held-out pattern expression: cross-validated trial scores.

In each CV fold, the subject's patterns are fitted to the training trials of
every bin with a flat pattern prior: the posterior-mean patterns ``beta`` are
the least-squares patterns, and the channel covariance ``Sigma`` is its
posterior mean under the Jeffreys prior. They give one filter per component,

    w = inv(Sigma) beta / sqrt(beta' inv(Sigma) beta),

and each held-out trial ``y`` scores ``(y - training mean)' w``. Trial noise
then has SD about 1: scores are in units of the subject's trial noise.

The slope model's size priors are not used. A filter does not change when its
pattern is scaled, so a size prior could change it only by mixing the
patterns of correlated codes (the posterior mean is
``(X'X + diag(1/g))^-1 X'X`` times least squares), which biases expression of
one code's pattern by the other code.
"""

from __future__ import annotations

import numpy as np

from ._engine import pooled_noise_sd
from ._slopes import design_transform, subject_statistics


def assign_folds(labels: np.ndarray, training: np.ndarray, folds: int, seed: int) -> np.ndarray:
    """Stratified fold of every trial (0-based).

    Within each condition, trials are shuffled and dealt to the folds in turn,
    so every condition is spread evenly. Training conditions need at least
    ``folds`` trials, so each fold's training set contains every condition.
    Expression-only trials are dealt the same way and scored by one fold.
    """

    rng = np.random.default_rng(seed)
    fold = np.empty(len(labels), dtype=int)
    for value in _unique(labels):
        rows = np.flatnonzero(labels == value)
        if training[rows].any() and len(rows) < folds:
            raise ValueError(
                f"Condition {value!r} has {len(rows)} trials, fewer than folds={folds}; "
                "use fewer folds or exclude the condition with select_trials()."
            )
        order = rng.permutation(rows)
        fold[order] = (np.arange(len(order)) + rng.integers(folds)) % folds
    return fold


def score_subject(
    data: np.ndarray,
    labels: np.ndarray,
    training: np.ndarray,
    codes: np.ndarray,
    condition_labels: np.ndarray | None,
    conditions: dict,
    *,
    folds: int,
    fold_seed: int,
    generalization: bool,
) -> dict[str, object]:
    """Held-out scores of one subject.

    ``data`` (n, p, T) in µV; ``labels`` the condition of every trial;
    ``fold_seed`` seeds the fold assignment;
    ``training`` marks trials that enter fitting; ``codes`` (n_train, K),
    ``condition_labels`` and ``conditions`` describe the training trials as
    in ``estimate_subject_slopes()``. Returns the fold of every trial, the
    scores (n, K, T), the subject's channel noise SD per bin (µV, RMS over
    channels), and with ``generalization`` the per-condition sums of scores
    over train x test time.
    """

    n, p, T = data.shape
    K = codes.shape[1]
    fold = assign_folds(labels, training, folds, fold_seed)
    train_rows = np.flatnonzero(training)
    scores = np.full((n, K, T), np.nan)
    grid = {value: np.zeros((K, T, T)) for value in _unique(labels)} if generalization else None
    for f in range(folds):
        fit = fold[train_rows] != f
        rows = train_rows[fit]
        held = np.flatnonzero(fold == f)
        stats = subject_statistics(
            data[rows],
            codes[fit],
            None if condition_labels is None else condition_labels[fit],
            conditions,
        )
        scale = np.sqrt(stats.code_ms)
        Tm = design_transform(K, scale, conditions, list(conditions))
        A = Tm.T @ stats.A @ Tm
        mean = data[rows].mean(0)  # (p, T) training mean of the fold
        filters = np.empty((T, K, p))
        for t in range(T):
            beta, sigma = fold_patterns(A, Tm.T @ stats.B[t], stats.C[t], stats.n)
            filters[t] = expression_filters(beta[:K], sigma)
            scores[held, :, t] = (data[held, :, t] - mean[:, t]) @ filters[t].T
        if grid is not None:
            for s in range(T):
                # Model trained at time s scores its held-out trials at every test time.
                values = np.einsum("npt,kp->nkt", data[held] - mean[None, :, s, None], filters[s])
                for value in grid:
                    grid[value][:, s, :] += values[labels[held] == value].sum(0)
    full = subject_statistics(data[train_rows], codes, condition_labels, conditions)
    Tm = design_transform(K, np.sqrt(full.code_ms), conditions, list(conditions))
    A = (Tm.T @ full.A @ Tm)[None]
    noise_sd = np.array(
        [
            pooled_noise_sd(A, (Tm.T @ full.B[t])[None], full.C[t][None], np.array([full.n]))
            for t in range(T)
        ]
    )
    counts = {value: int(np.sum(labels == value)) for value in _unique(labels)}
    return {"fold": fold, "scores": scores, "noise_sd": noise_sd, "grid": grid, "counts": counts}


def fold_patterns(
    A: np.ndarray, B: np.ndarray, C: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Posterior means of the patterns and channel covariance under a flat pattern prior.

    ``A`` (m, m), ``B`` (m, p), ``C`` (p, p) are centered statistics of ``n``
    trials. The patterns (m, p) are the least-squares patterns; with the
    Jeffreys prior, Sigma | y is inverse-Wishart(R, n - 1 - m), R the residual
    SSCP, so E[Sigma] = R / (n - 1 - m - p - 1).
    """

    m, p = B.shape
    beta = np.linalg.solve(A, B)
    df = n - 1 - m - p - 1
    if df <= 0:
        raise ValueError(
            f"A training fold has {n} trials, too few for {m} design columns and "
            f"{p} channels; use fewer folds or fewer channels."
        )
    return beta, (C - B.T @ beta) / df


def expression_filters(beta: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Filters ``inv(Sigma) beta / sqrt(beta' inv(Sigma) beta)`` (K, p), one per component."""

    projected = np.linalg.solve(sigma, beta.T).T  # (K, p) rows inv(Sigma) beta_k
    norm = np.sqrt(np.einsum("kp,kp->k", projected, beta))
    return projected / norm[:, None]


def score_prior_scale(n_channels: int, noise_sd: np.ndarray) -> float:
    """Expression per µV of condition difference: sqrt(p) / sigma.

    A difference of size a µV (RMS over channels) shaped like the noise
    covariance gives an expression difference of about a sqrt(p) / sigma, with
    sigma the pooled channel noise SD. ``noise_sd`` holds the subjects'
    channel noise SDs of the bin (or of every bin of a segment).
    """

    return float(np.sqrt(n_channels) / np.sqrt(np.mean(np.asarray(noise_sd) ** 2)))


def _unique(values) -> list:
    unique = list(dict.fromkeys(values.tolist()))
    try:
        return sorted(unique)
    except TypeError:
        return unique


__all__ = [
    "assign_folds",
    "expression_filters",
    "fold_patterns",
    "score_prior_scale",
    "score_subject",
]
