"""Hypotheses on the pattern expression of one component.

A hypothesis is a linear statement about condition-level coefficients,
compared with 0 (``=``, ``>`` or ``<``):

- without a formula, the coefficients are the levels of ``factor`` (the
  condition labels by default); conditions sharing a level are averaged with
  equal weight;
- with a formula, the coefficients are its terms, from a regression of the
  condition means on condition-level codes (conditions weighted equally).

Either way the hypothesis is a fixed contrast ``w`` of the condition means,
tested with its own trial-level hierarchical model: every trial's score is
subject intercept + (beta + b_s) x_c + condition term + noise, with
``x_c = w_c / (w'w)`` so that ``beta = w'mu``. ``b_s`` is the subject's
deviation from ``beta``, and the condition term (with subject deviations)
absorbs the condition differences that the contrast does not describe. Each
subject is in its own noise units. ``=`` compares the model with and without
``beta`` while both keep ``b_s``; ``>`` and ``<`` give the posterior
probability and the ratio P(> 0) / P(< 0), exact per draw.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from scipy.special import logsumexp

from ._engine import (
    BinStats,
    Model,
    nested_log_bf_halves,
    normalize,
    pooled_noise_sd,
    posterior_sample,
)
from ._prepare import check_component_identifiability, parse_formula
from ._priors import LogNormal
from ._slopes import (
    _BF_DRAWS,
    _CHUNK,
    _INTERVAL,
    FitSettings,
    _full_spec,
    _without,
    design_transform,
    subject_statistics,
)

_TOKEN = re.compile(
    r"\s*(?:(?P<name>`[^`]+`)|(?P<number>\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)"
    r"|(?P<ident>[A-Za-z_][A-Za-z0-9_.]*(?::[A-Za-z_][A-Za-z0-9_.]*)*)"
    r"|(?P<op>==|[=<>+\-*/()]))"
)
_TESTS = {("op", "="), ("op", "=="), ("op", "<"), ("op", ">")}


@dataclass(frozen=True)
class Hypothesis:
    """Parsed hypothesis: ``sum_j weights[j] * name_j  test  0``."""

    text: str
    test: str  # "=", ">" or "<"
    weights: dict[str, float]


def parse_hypothesis(text: str) -> Hypothesis:
    """Parse a linear hypothesis such as ``"COLOR - NUMBER > 0"``.

    Names are bare identifiers (``color_count:number_count`` for an
    interaction) or backticked (``\\`SS2/COLOR\\```, ``\\`2\\```). Both sides
    may hold names, numbers, ``+ - * /`` and parentheses, but the statement
    must be linear and compare with 0 once the sides are subtracted.
    """

    if not isinstance(text, str) or text.strip() == "":
        raise ValueError("hypothesis must be a non-empty string such as 'a - b > 0'.")
    tokens = _tokenize(text)
    tests = [i for i, token in enumerate(tokens) if token in _TESTS]
    if len(tests) != 1:
        raise ValueError(f"hypothesis {text!r} needs exactly one of '=', '>' or '<'.")
    i = tests[0]
    test = "=" if tokens[i][1] in {"=", "=="} else tokens[i][1]
    left, right = _Linear.parse(tokens[:i], text), _Linear.parse(tokens[i + 1 :], text)
    weights = dict(left.weights)
    for name, value in right.weights.items():
        weights[name] = weights.get(name, 0.0) - value
    weights = {name: value for name, value in weights.items() if value != 0}
    if left.const - right.const != 0:
        raise ValueError(
            f"hypothesis {text!r} must compare its terms with 0 (for example 'a - b > 0')."
        )
    if not weights:
        raise ValueError(f"hypothesis {text!r} names no coefficient.")
    return Hypothesis(text=text.strip(), test=test, weights=weights)


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens, position = [], 0
    while position < len(text):
        if text[position:].strip() == "":
            break
        match = _TOKEN.match(text, position)
        if match is None or match.end() == position:
            raise ValueError(f"hypothesis {text!r}: cannot read {text[position:]!r}.")
        kind = match.lastgroup
        value = match.group(kind)
        if kind == "name":
            kind, value = "ident", value[1:-1]
        tokens.append((kind, value))
        position = match.end()
    return tokens


@dataclass
class _Linear:
    weights: dict[str, float]
    const: float

    @classmethod
    def parse(cls, tokens, text):
        if not tokens:
            raise ValueError(f"hypothesis {text!r} has an empty side.")
        parser = _Parser(tokens, text)
        value = parser.expr()
        if parser.i != len(tokens):
            raise ValueError(f"hypothesis {text!r}: unexpected {tokens[parser.i][1]!r}.")
        return value

    def __add__(self, other):
        weights = dict(self.weights)
        for name, value in other.weights.items():
            weights[name] = weights.get(name, 0.0) + value
        return _Linear(weights, self.const + other.const)

    def scaled(self, factor):
        return _Linear({k: v * factor for k, v in self.weights.items()}, self.const * factor)


class _Parser:
    def __init__(self, tokens, text):
        self.tokens, self.text, self.i = tokens, text, 0

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else (None, None)

    def expr(self):
        value = self.term()
        while self.peek() in {("op", "+"), ("op", "-")}:
            op = self.peek()[1]
            self.i += 1
            other = self.term()
            value = value + (other if op == "+" else other.scaled(-1))
        return value

    def term(self):
        value = self.factor()
        while self.peek() in {("op", "*"), ("op", "/")}:
            op = self.peek()[1]
            self.i += 1
            other = self.factor()
            if op == "*":
                if value.weights and other.weights:
                    raise ValueError(f"hypothesis {self.text!r} must be linear in its terms.")
                value = other.scaled(value.const) if other.weights else value.scaled(other.const)
            else:
                if other.weights or other.const == 0:
                    raise ValueError(f"hypothesis {self.text!r}: divide only by nonzero numbers.")
                value = value.scaled(1 / other.const)
        return value

    def factor(self):
        kind, value = self.peek()
        if kind is None:
            raise ValueError(f"hypothesis {self.text!r} ends unexpectedly.")
        self.i += 1
        if (kind, value) in {("op", "+"), ("op", "-")}:
            inner = self.factor()
            return inner if value == "+" else inner.scaled(-1)
        if kind == "number":
            return _Linear({}, float(value))
        if kind == "ident":
            return _Linear({value: 1.0}, 0.0)
        if (kind, value) == ("op", "("):
            inner = self.expr()
            if self.peek() != ("op", ")"):
                raise ValueError(f"hypothesis {self.text!r} has unbalanced parentheses.")
            self.i += 1
            return inner
        raise ValueError(f"hypothesis {self.text!r}: unexpected {value!r}.")


def condition_table(trials: pd.DataFrame, condition: str, columns: list[str]) -> pd.DataFrame:
    """One row per condition with condition-level columns; they must not vary within a condition."""

    missing = [c for c in columns if c not in trials.columns]
    if missing:
        raise ValueError(
            f"Columns {missing} are not in the trials table; create them in "
            "transform_metadata() before estimate_expression()."
        )
    columns = list(dict.fromkeys(c for c in columns if c != condition))
    varying = trials.groupby(condition, sort=False)[columns].nunique(dropna=False)
    for column in columns:
        bad = varying.index[varying[column] > 1].tolist()
        if bad:
            raise ValueError(
                f"Column {column!r} varies within conditions {bad} of {condition!r}; "
                "hypotheses use condition-level columns only."
            )
    table = trials.groupby(condition, sort=False)[columns].first().reset_index()
    return table


def contrast_weights(
    hypothesis: Hypothesis,
    rows: pd.DataFrame,
    conditions: list,
    *,
    condition: str,
    factor: str | None,
    formula: str | None,
) -> np.ndarray:
    """Weights over ``conditions`` (all scored conditions) of a hypothesis on ``rows``.

    ``rows`` is the condition table of the conditions the hypothesis is about
    (one ``by`` group, or all selected conditions).
    """

    w = np.zeros(len(conditions))
    index = {value: i for i, value in enumerate(conditions)}
    if formula is None:
        column = factor or condition
        values = rows[column].tolist()
        for name, weight in hypothesis.weights.items():
            members = [r for r, value in enumerate(values) if _is_level(value, name)]
            if not members:
                raise ValueError(
                    f"hypothesis {hypothesis.text!r}: {name!r} is not a level of {column!r}"
                    f" here; levels are {sorted(set(map(str, values)))}."
                )
            for r in members:
                w[index[rows[condition].iloc[r]]] += weight / len(members)
        if abs(w.sum()) > 1e-9:
            raise ValueError(
                f"hypothesis {hypothesis.text!r} does not compare conditions: its weights sum "
                f"to {w.sum():.3g}, not 0. Condition means are relative to each subject's "
                "mean, so a level alone cannot be tested against 0."
            )
        return w
    parsed = parse_formula(
        formula, hierarchical=False, allowed_predictors=set(rows.columns), products=True
    )
    if parsed.condition is not None:
        raise ValueError("a hypothesis formula has no (1 | column) term.")
    codes = np.column_stack(
        [
            np.prod([rows[f].to_numpy(dtype=float) for f in term.split(":")], axis=0)
            for term in parsed.components
        ]
    )
    check_component_identifiability(codes, list(parsed.components), context="these conditions")
    X = np.column_stack([np.ones(len(rows)), codes])
    coefficients = np.linalg.pinv(X)  # (1 + K, conditions in the group)
    for name, weight in hypothesis.weights.items():
        if name not in parsed.components:
            raise ValueError(
                f"hypothesis {hypothesis.text!r}: {name!r} is not a term of formula "
                f"{formula!r}; terms are {list(parsed.components)}."
            )
        k = 1 + parsed.components.index(name)
        for r, value in enumerate(rows[condition]):
            w[index[value]] += weight * coefficients[k, r]
    return w


def _is_level(value, name: str) -> bool:
    """Whether a hypothesis name refers to a column value (the name 2 matches 2 and 2.0)."""

    if str(value) == name:
        return True
    try:
        return isinstance(value, (int, float, np.number)) and float(value) == float(name)
    except ValueError:
        return False


def fit_contrast(
    values: np.ndarray,
    subjects: np.ndarray,
    labels: np.ndarray,
    x: dict[object, float],
    *,
    priors: dict[str, LogNormal],
    prior_scale: float,
    test: str,
    warmup: int,
    iterations: int,
    seed: int,
) -> dict[str, float]:
    """Estimate, 95% interval, evidence and diagnostics of one contrast in one bin or segment.

    ``values``, ``subjects`` and ``labels`` give every trial's score, subject
    and condition; ``x`` maps each condition to its code ``w_c / (w'w)``.
    ``priors`` (``"population"``, ``"random"``, ``"condition"``) are in µV per
    code SD and ``prior_scale`` converts them to expression units.
    ``effective_draws`` is the smallest effective number of draws among the
    sampled variances; ``half_split`` is the absolute difference between the
    log BFs from the two halves of the draws.
    """

    conditions = {value: (float(code),) for value, code in x.items()}
    nuisance = len(conditions) > 2  # two conditions leave no difference outside the contrast
    per_subject = []
    for subject in pd.unique(subjects):
        rows = subjects == subject
        own = labels[rows]
        present = {value: code for value, code in conditions.items() if np.any(own == value)}
        per_subject.append(
            subject_statistics(
                values[rows][:, None, None],
                np.array([x[value] for value in own])[:, None],
                own if nuisance else None,
                present,
            )
        )
    scale = np.sqrt(np.mean([s.code_ms for s in per_subject], axis=0))
    transforms = [
        design_transform(1, scale, conditions if nuisance else {}, list(s.conditions))
        for s in per_subject
    ]
    A = np.stack([T.T @ s.A @ T for T, s in zip(transforms, per_subject, strict=True)])
    B = np.stack([T.T @ s.B[0] for T, s in zip(transforms, per_subject, strict=True)])
    C = np.stack([s.C[0] for s in per_subject])
    n = np.array([s.n for s in per_subject])
    Bn, Cn, _sigma = normalize(A, B, C, n)
    noise = pooled_noise_sd(A, Bn, Cn, n)
    settings = FitSettings(
        level="hierarchical",
        components=("contrast",),
        random=("contrast",),
        correlated=False,
        condition="condition" if nuisance else None,
        priors={
            name: LogNormal(median=p.median * prior_scale, factor=p.factor)
            for name, p in priors.items()
        },
        bf_tests=(),
        bf_method="draws",
    )
    full = Model(BinStats(A, Bn, Cn.sum(0), int((n - 1).sum()), 1), _full_spec(settings, noise))
    draws, ess = posterior_sample(full, warmup, iterations, seed=seed)
    draws = draws[:: max(1, len(draws) // _BF_DRAWS)]

    # Given the variances, beta is t(n_eff) (one channel) with scale sqrt(var Q / nu).
    nu = full.stats.n_eff
    loc, spread = [], []
    for chunk in np.array_split(draws, max(1, len(draws) // _CHUNK)):
        mom = full.solve(chunk, moments=True)
        loc.append(mom["mu_pop"][:, 0, 0])
        spread.append(np.sqrt(mom["var_pop"][:, 0, 0] * mom["quad"][:, 0, 0] / nu))
    loc, spread = np.concatenate(loc) / scale[0], np.concatenate(spread) / scale[0]
    rng = np.random.default_rng(seed)
    lo, hi = np.percentile(loc + spread * rng.standard_t(nu, len(loc)), _INTERVAL)
    out = {"estimate": float(loc.mean()), "lo": float(lo), "hi": float(hi)}
    if test == "=":
        reduced = Model(full.stats, _without(full.spec, 0, pop=True))
        halves = -np.array(nested_log_bf_halves(full, draws, reduced))
        out["log_bf"] = float(halves.mean())
        out["probability"] = np.nan
    else:
        # Directional: P(> 0) and P(< 0) averaged over draws, exact given each draw.
        upper = scipy_stats.t.logsf(-loc / spread, nu)
        lower = scipy_stats.t.logcdf(-loc / spread, nu)
        if test == "<":
            upper, lower = lower, upper

        def log_ratio(part):
            return float(logsumexp(upper[part]) - logsumexp(lower[part]))

        half = len(loc) // 2
        halves = np.array([log_ratio(slice(0, half)), log_ratio(slice(half, None))])
        out["log_bf"] = log_ratio(slice(None))
        out["probability"] = float(np.exp(logsumexp(upper) - np.log(len(loc))))
    out["effective_draws"] = float(ess.min())
    out["half_split"] = float(abs(halves[0] - halves[1]))
    return out


__all__ = ["Hypothesis", "condition_table", "contrast_weights", "fit_contrast", "parse_hypothesis"]
