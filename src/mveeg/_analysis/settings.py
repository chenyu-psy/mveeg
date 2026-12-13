"""CV and seed settings shared by model pipelines."""

from __future__ import annotations

import secrets

import numpy as np


def cv_integers(**settings: object) -> dict[str, int]:
    """Require whole-number CV settings (``True``/``False`` are rejected) and return ints."""

    if any(_is_bool_or_not_integer(value) for value in settings.values()):
        raise TypeError("CV settings must be integers.")
    return {name: int(value) for name, value in settings.items()}


def validate_seed(seed: int | None) -> int | None:
    """Require a non-negative whole-number seed or ``None``."""

    if seed is None:
        return None
    if _is_bool_or_not_integer(seed) or int(seed) < 0:
        raise ValueError("seed must be a non-negative integer or None.")
    return int(seed)


def _is_bool_or_not_integer(value: object) -> bool:
    return isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))


def resolve_seed(seed: int | None, existing: dict[str, object] | None) -> int:
    """Return ``seed``, else the seed stored in the result file, else a new random seed."""

    if seed is not None:
        return validate_seed(seed)
    if existing is not None and existing.get("seed") is not None:
        return int(existing["seed"])
    return secrets.randbelow(2**63 - 1)
