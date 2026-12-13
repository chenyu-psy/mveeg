"""Formula grammar, trial selection, and per-subject slope designs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .._analysis.trials import base_trial_mask, drop_redundant_subject_alias
from .._values import is_value_list, value_list

DEFAULT_DROP_TYPES = ("eog", "eyegaze", "pupil", "misc")
# Identity columns cannot name a condition: subjects are grouped by "subject".
_IDENTITY = {"subject_index", "epoch_index"}
# Columns that expression adds to its trials table.
RESERVED_EXPRESSION_COLUMNS = {"fold"}


@dataclass(frozen=True)
class Formula:
    """Parsed slope formula.

    ``components`` are the theory terms (numeric codes and their products),
    ``random`` the components with subject deviations (a subset, in component
    order), ``correlated`` whether those deviations may correlate (``|``) or
    are independent (``||``), and ``condition`` the optional condition column.
    """

    text: str
    components: tuple[str, ...]
    interactions: tuple[str, ...]
    random: tuple[str, ...] = ()
    correlated: bool = False
    condition: str | None = None

    @property
    def factors(self) -> list[str]:
        """Metadata columns that the theory terms read."""
        names: list[str] = []
        for component in self.components:
            for factor in component.split(":"):
                if factor not in names:
                    names.append(factor)
        return names


def parse_formula(
    formula: str,
    *,
    hierarchical: bool,
    allowed_predictors: set[str] | None = None,
) -> Formula:
    """Parse the RHS slope formula.

    Theory terms: numeric additive terms, ``a:b`` and two-way ``a * b``.
    ``(terms | subject)`` adds correlated subject deviations and
    ``(terms || subject)`` independent ones (hierarchical fits only).
    ``(1 | column)`` adds condition patterns for the levels of ``column``.
    With ``allowed_predictors=None`` only the syntax is checked.
    """

    if not isinstance(formula, str) or formula.strip() == "":
        raise ValueError("formula must be a non-empty right-hand-side formula.")
    text = formula.strip()
    if "~" in text:
        raise ValueError("formula must contain only right-hand-side terms.")

    components: list[str] = []
    interactions: list[str] = []
    random: list[str] | None = None
    correlated = False
    condition: str | None = None

    for term in _split_terms(text):
        if term.startswith("(") and term.endswith(")"):
            lhs, bar, group = _split_group(term)
            if group == "subject":
                if not hierarchical:
                    raise ValueError(
                        f"{term!r}: subject deviations belong to "
                        "estimate_hierarchical_slopes(). estimate_subject_slopes() fits "
                        "each subject alone, so its formula has no (... | subject) term."
                    )
                if random is not None:
                    raise ValueError("formula may contain only one (... | subject) term.")
                random_terms: list[str] = []
                _parse_theory(lhs, random_terms, [], allowed_predictors, formula)
                random = random_terms
                correlated = bar == "|"
                continue
            if group in _IDENTITY:
                raise ValueError(f"{term!r}: group subjects with 'subject', not {group!r}.")
            if not _is_column_name(group):
                raise ValueError(
                    f"{term!r}: grouping terms must be 'subject' or one condition column."
                )
            if lhs.strip() != "1" or bar != "|":
                raise ValueError(
                    f"{term!r}: a condition term must be written (1 | {group}); "
                    "condition patterns have no slopes and no '||' form."
                )
            if condition is not None:
                raise ValueError(
                    "formula may contain only one condition term (1 | column); "
                    f"found {condition!r} and {group!r}."
                )
            if allowed_predictors is not None and group not in allowed_predictors:
                raise ValueError(
                    f"Condition column {group!r} in formula {formula!r} is missing; "
                    f"available columns are {sorted(allowed_predictors)}."
                )
            condition = group
            continue
        if any(token in term for token in ("(", ")", "|", "^")):
            raise ValueError(f"Unsupported formula term: {term!r}.")
        _parse_theory(term, components, interactions, allowed_predictors, formula)

    if not components:
        raise ValueError("formula must include at least one numeric component.")
    if "intercept" in components:
        raise ValueError("'intercept' is reserved by the encoding model.")
    random = random or []
    extra = [name for name in random if name not in components]
    if extra:
        raise ValueError(
            f"Subject deviations {extra} need the same terms outside the "
            "(... | subject) term: random slopes must be a subset of the components."
        )
    return Formula(
        text=text,
        components=tuple(components),
        interactions=tuple(interactions),
        random=tuple(name for name in components if name in random),
        correlated=correlated,
        condition=condition,
    )


def _split_terms(text: str) -> list[str]:
    terms, depth, start = [], 0, 0
    for index, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                raise ValueError(f"Unbalanced parentheses in formula {text!r}.")
        elif char == "+" and depth == 0:
            terms.append(text[start:index].strip())
            start = index + 1
    if depth != 0:
        raise ValueError(f"Unbalanced parentheses in formula {text!r}.")
    terms.append(text[start:].strip())
    if any(term == "" for term in terms):
        raise ValueError(f"Empty term in formula {text!r}.")
    return terms


def _split_group(term: str) -> tuple[str, str, str]:
    inner = term[1:-1]
    if "(" in inner or ")" in inner:
        raise ValueError(f"Unsupported formula term: {term!r}.")
    if "||" in inner:
        lhs, group = inner.split("||", 1)
        bar = "||"
    elif "|" in inner:
        lhs, group = inner.split("|", 1)
        bar = "|"
    else:
        raise ValueError(f"Unsupported formula term: {term!r}.")
    group = group.strip()
    if lhs.strip() == "" or group == "" or "|" in group:
        raise ValueError(f"Unsupported formula term: {term!r}.")
    return lhs.strip(), bar, group


def _is_column_name(text: str) -> bool:
    return not any(token in text for token in (" ", ":", "*", "+", "/", "|"))


def _parse_theory(
    text: str,
    predictors: list[str],
    interactions: list[str],
    allowed: set[str] | None,
    formula: str,
) -> None:
    def add(name: str) -> None:
        if name not in predictors:
            predictors.append(name)

    for term in (part.strip() for part in text.split("+")):
        if term == "" or term == "1":
            continue
        if term in {"0", "-1"}:
            raise ValueError("Intercepts are always estimated per subject; remove '0'/'-1'.")
        if any(token in term for token in ("(", ")", "|", "^")):
            raise ValueError(f"Unsupported formula term: {term!r}.")
        if "*" in term:
            factors = [factor.strip() for factor in term.split("*")]
            if len(factors) != 2 or any(factor == "" for factor in factors):
                raise ValueError("Only two-way '*' interactions are supported.")
            _require_factors(factors, allowed, formula)
            for factor in factors:
                add(factor)
            interaction = ":".join(factors)
            add(interaction)
            if interaction not in interactions:
                interactions.append(interaction)
            continue
        factors = [factor.strip() for factor in term.split(":")]
        _require_factors(factors, allowed, formula)
        name = ":".join(factors)
        add(name)
        if len(factors) > 1 and name not in interactions:
            interactions.append(name)


def _require_factors(factors: Sequence[str], allowed: set[str] | None, formula: str) -> None:
    if any(factor == "" for factor in factors):
        raise ValueError(f"Invalid interaction in formula {formula!r}.")
    if allowed is None:
        return
    unknown = [factor for factor in factors if factor not in allowed]
    if unknown:
        raise ValueError(
            f"Unknown component(s) {unknown} in formula {formula!r}; "
            f"available columns are {sorted(allowed)}."
        )


def select_trials(
    metadata: pd.DataFrame,
    *,
    qc: str | None,
    keep: Sequence[object],
    exclude: Mapping[str, Sequence[object] | str],
) -> tuple[pd.DataFrame, np.ndarray]:
    """Apply QC and metadata exclusions; return selected trials and source rows."""

    metadata = drop_redundant_subject_alias(metadata)
    mask = base_trial_mask(metadata, qc=qc, keep=tuple(keep), exclude=dict(exclude))
    if not np.any(mask):
        raise ValueError("No trials remain after trial selection.")
    rows = np.flatnonzero(mask)
    return metadata.loc[mask].reset_index(drop=True).copy(), rows


def validate_expression_only(
    expression_only: Mapping[str, Sequence[object]] | None,
) -> dict[str, list[object]]:
    """Validate the columns and values of trials that are scored but never fitted."""

    rules = {}
    for column, values in (expression_only or {}).items():
        if not isinstance(column, str) or column.strip() == "":
            raise ValueError("expression_only keys must be non-empty metadata column names.")
        if isinstance(values, str) or not is_value_list(values):
            raise TypeError("expression_only values must be lists or arrays of values.")
        rules[column] = list(value_list(values))
    return rules


def validate_segments(segments: Mapping[str, Sequence[float]] | None) -> dict[str, list[float]]:
    """Validate named ``(start, end)`` time segments in ms."""

    if segments is None:
        return {}
    if not isinstance(segments, Mapping):
        raise TypeError("segments must be a dict from segment name to (start, end) in ms.")
    out = {}
    for name, bounds in segments.items():
        if not isinstance(name, str) or name.strip() == "":
            raise ValueError("segment names must be non-empty strings.")
        if isinstance(bounds, str) or not is_value_list(bounds) or len(bounds) != 2:
            raise ValueError(f"segment {name!r} must be (start, end) in ms.")
        start, end = (float(bound) for bound in bounds)
        if not (np.isfinite(start) and np.isfinite(end) and start < end):
            raise ValueError(f"segment {name!r} needs finite start < end in ms.")
        out[name] = [start, end]
    return out


def expression_labels(
    metadata: pd.DataFrame, *, condition: str, expression_only: dict[str, list[object]]
) -> tuple[np.ndarray, np.ndarray]:
    """Condition label of every selected trial and whether it enters model fitting."""

    for column in (condition, *expression_only):
        if column not in metadata.columns:
            raise ValueError(f"Column {column!r} is missing after transform_metadata.")
    collisions = sorted(RESERVED_EXPRESSION_COLUMNS.intersection(metadata.columns))
    if collisions:
        raise ValueError(f"Metadata uses reserved expression columns: {collisions}.")
    labels = metadata[condition].to_numpy(dtype=object)
    if pd.isna(labels).any():
        raise ValueError(f"Column {condition!r} has missing values.")
    training = np.ones(len(metadata), dtype=bool)
    for column, values in expression_only.items():
        training &= ~metadata[column].isin(values).to_numpy()
    if not training.any():
        raise ValueError("expression_only leaves no trials to fit.")
    return labels, training


@dataclass(frozen=True)
class SubjectDesign:
    """One subject's raw theory codes and condition labels.

    ``conditions`` maps each condition present to its constant codes.
    """

    codes: np.ndarray  # (n, K) original code units
    labels: np.ndarray | None  # (n,) condition values, or None without a condition term
    conditions: dict[object, tuple[float, ...]]


def build_design(
    metadata: pd.DataFrame, formula: Formula, *, context: str, check: bool = True
) -> SubjectDesign:
    """Build numeric theory codes and check them against the condition term.

    ``check=False`` skips the aliasing check, for pooled fits that check the
    codes of all subjects together.
    """

    columns = []
    for component in formula.components:
        values = np.ones(len(metadata), dtype=float)
        try:
            for factor in component.split(":"):
                values *= metadata[factor].to_numpy(dtype=float)
        except (TypeError, ValueError) as error:
            raise TypeError(
                f"formula component {component!r} must contain numeric values."
            ) from error
        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"formula component {component!r} contains missing or non-finite values."
            )
        columns.append(values)
    codes = np.column_stack(columns)
    if check:
        check_component_identifiability(codes, list(formula.components), context=context)

    if formula.condition is None:
        return SubjectDesign(codes, None, {})
    column = metadata[formula.condition]
    if column.isna().any():
        raise ValueError(
            f"Condition column {formula.condition!r} has missing values; exclude those "
            "trials with select_trials()."
        )
    labels = column.to_numpy(dtype=object)
    conditions: dict[object, tuple[float, ...]] = {}
    for value in _ordered_unique(labels):
        rows = codes[labels == value]
        if not np.all(rows == rows[0]):
            varying = [
                name
                for name, values in zip(formula.components, rows.T, strict=True)
                if not np.all(values == values[0])
            ]
            raise ValueError(
                f"Codes {varying} vary within condition {value!r} of "
                f"{formula.condition!r}. With a condition term, every condition needs one "
                "code per component (trial-varying codes are not supported in this version)."
            )
        conditions[value] = tuple(float(x) for x in rows[0])
    return SubjectDesign(codes, labels, conditions)


def _ordered_unique(values: np.ndarray) -> list[object]:
    unique = list(pd.unique(pd.Series(values, dtype=object)))
    try:
        return sorted(unique)
    except TypeError:
        return unique


def check_component_identifiability(codes: np.ndarray, names: list[str], *, context: str) -> None:
    """Reject aliased components, whose patterns the data cannot separate.

    The intercept-plus-component block must have full column rank. When
    components are exactly dependent, how signal is split among the aliased
    terms is set by the prior rather than by the data.
    """

    block = np.column_stack([np.ones(len(codes)), codes])
    names = ["intercept", *names]
    if np.linalg.matrix_rank(block) == block.shape[1]:
        return
    relations = []
    independent: list[int] = []
    for column in range(block.shape[1]):
        candidate = [*independent, column]
        if np.linalg.matrix_rank(block[:, candidate]) == len(candidate):
            independent = candidate
            continue
        weights = np.linalg.lstsq(block[:, independent], block[:, column], rcond=None)[0]
        terms = []
        for index, weight in zip(independent, weights, strict=True):
            if abs(weight) < 1e-8:
                continue
            magnitude = "" if np.isclose(abs(weight), 1.0) else f"{abs(weight):.3g}*"
            sign = "-" if weight < 0 else "+"
            terms.append((weight < 0, f"{sign} {magnitude}{names[index]}"))
        # Positive terms first, so relations read like "c = a + b - intercept".
        terms.sort(key=lambda term: term[0])
        right = " ".join(text for _, text in terms).removeprefix("+ ") if terms else "0"
        relations.append(f"{names[column]} = {right}")
    raise ValueError(
        f"Formula components are aliased in {context}: " + "; ".join(relations) + ". "
        "These patterns cannot be separated by the data. Remove or recode one of the "
        "terms in each relation."
    )


def design_diagnostics(
    subject: str, design: SubjectDesign, metadata: pd.DataFrame, formula: Formula
) -> pd.DataFrame:
    """Rank, conditioning, and interaction-cell checks of one subject's design."""

    rows = []

    def add(diagnostic, value, threshold, bad, predictor=None, message=""):
        rows.append(
            {
                "subject_index": subject,
                "diagnostic": diagnostic,
                "predictor": predictor,
                "value": float(value),
                "threshold": float(threshold),
                "status": "warning" if bad else "ok",
                "message": message,
            }
        )

    block = np.column_stack([np.ones(len(design.codes)), design.codes])
    rank = np.linalg.matrix_rank(block)
    add("component_rank", rank, block.shape[1], rank < block.shape[1])
    cond = np.linalg.cond(block)
    add("component_condition_number", cond, 1e8, cond > 1e8)
    for interaction in formula.interactions:
        factors = interaction.split(":")
        for values, count in metadata.groupby(factors, dropna=False).size().items():
            values = values if isinstance(values, tuple) else (values,)
            add(
                "interaction_cell_n_trials",
                count,
                20.0,
                count < 20,
                predictor=interaction,
                message=",".join(f"{f}={v}" for f, v in zip(factors, values, strict=True)),
            )
    if formula.condition is not None:
        theory = np.column_stack(
            [np.ones(len(design.conditions)), np.array(list(design.conditions.values()))]
        )
        cond = np.linalg.cond(theory)
        add(
            "theory_condition_number",
            cond,
            1e8,
            cond > 1e8,
            message="condition-level codes, every condition weighted equally",
        )
    return pd.DataFrame(
        rows,
        columns=[
            "subject_index",
            "diagnostic",
            "predictor",
            "value",
            "threshold",
            "status",
            "message",
        ],
    )
