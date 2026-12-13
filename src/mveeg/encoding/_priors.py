"""Public prior objects for the Bayesian slope models."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real


@dataclass(frozen=True)
class LogNormal:
    """Log-normal prior on a pattern size (µV per code SD).

    ``median`` is the prior median and ``factor`` the multiplicative change
    of one prior SD, so the log size is Normal(log(median), log(factor)).
    """

    median: float
    factor: float

    @property
    def distribution(self) -> str:
        return "lognormal"

    def settings(self) -> dict[str, float]:
        return {"median": self.median, "factor": self.factor}


@dataclass(frozen=True)
class LKJ:
    """LKJ prior on a correlation matrix (subject deviations or population patterns)."""

    eta: float

    @property
    def distribution(self) -> str:
        return "lkj"

    def settings(self) -> dict[str, float]:
        return {"eta": self.eta}


@dataclass(frozen=True)
class Constant:
    """A parameter fixed at ``value`` (brms's ``constant()``)."""

    value: float

    @property
    def distribution(self) -> str:
        return "constant"

    def settings(self) -> dict[str, float]:
        return {"value": self.value}


def lognormal(*, median: float = 0.5, factor: float = 10.0) -> LogNormal:
    """Log-normal prior on a pattern size.

    A pattern size is the RMS over channels of a pattern in µV per SD of its
    code. ``median`` is in µV per code SD; ``factor`` is one prior SD on the
    log scale (``factor=10``: 68% of the prior lies between median / 10 and
    median x 10). The default ``lognormal(median=0.5, factor=10)`` is brms's
    ``lognormal(-0.69, 2.30)`` on the size in µV per code SD. Arguments are
    keyword-only because brms's positional arguments are meanlog and sdlog.
    """

    median = _positive("median", median)
    factor = _positive("factor", factor)
    if factor <= 1:
        raise ValueError("lognormal factor must be greater than 1.")
    return LogNormal(median=median, factor=factor)


def lkj(eta: float = 1.0) -> LKJ:
    """LKJ(eta) prior on a correlation matrix of slope patterns.

    ``eta=1`` is uniform over correlation matrices; larger values favor
    correlations near 0.
    """

    return LKJ(eta=_positive("eta", eta))


def constant(value: float) -> Constant:
    """Fix a prior class at ``value``, as brms's ``constant()``.

    Available for ``"population_correlation"`` with value 0 only:
    ``constant(0)`` makes the population patterns of different components
    independent a priori.
    """

    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise TypeError("constant value must be a finite number.")
    return Constant(value=float(value))


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a positive number.")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number.")
    return value


def resolve_priors(
    prior: Mapping[str, object] | None,
    *,
    classes: dict[str, type | tuple[type, ...]],
    function: str,
) -> dict[str, LogNormal | LKJ | Constant]:
    """Merge user priors with the defaults for the classes present in the model.

    ``classes`` maps each prior class of the model to its allowed family, or a
    tuple of families whose first is the default. Omitted classes keep the
    defaults; unknown classes, classes the formula does not contain, and other
    families raise errors.
    """

    defaults = {LogNormal: lognormal(), LKJ: lkj()}
    if prior is None:
        prior = {}
    if not isinstance(prior, Mapping):
        raise TypeError("prior must be a dict from prior class to lognormal(...) or lkj(...).")
    families = {name: f if isinstance(f, tuple) else (f,) for name, f in classes.items()}
    out = {name: defaults[f[0]] for name, f in families.items()}
    for name, value in prior.items():
        if name not in classes:
            raise ValueError(
                f"{function}() has no prior class {name!r} for this formula; "
                f"its classes are {sorted(classes)}."
            )
        allowed = families[name]
        if isinstance(value, Constant) and Constant not in allowed:
            hint = (
                " For independent subject deviations, write the subject term with '||'."
                if name == "random_correlation"
                else ""
            )
            raise TypeError(
                f"prior[{name!r}] cannot be constant(); only 'population_correlation' "
                f"can be fixed.{hint}"
            )
        if not isinstance(value, allowed):
            maker = "lognormal(median=..., factor=...)" if allowed[0] is LogNormal else "lkj(eta)"
            if Constant in allowed:
                maker += " or encoding.constant(0)"
            raise TypeError(
                f"prior[{name!r}] must be encoding.{maker}; got {value!r}. "
                "Other distributions are not supported in this version."
            )
        if isinstance(value, Constant) and value.value != 0:
            raise ValueError(
                f"prior[{name!r}] supports only constant(0) (independent patterns); "
                f"got constant({value.value:g})."
            )
        out[name] = value
    return out
