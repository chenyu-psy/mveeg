"""Trial metadata identity, transformation, and sidecar merge contracts."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd

IDENTITY_COLUMNS = ("subject_index", "epoch_index")
ARTIFACT_METADATA_COLUMNS = ("initial_status", "final_status", "epoch_reasons")


def assign_metadata_variables(
    metadata: pd.DataFrame,
    variables: Mapping[str, Callable[[pd.DataFrame], object]],
) -> pd.DataFrame:
    """Evaluate ordered scalar or trial-aligned metadata variables."""

    if not isinstance(metadata, pd.DataFrame):
        raise TypeError("metadata must be a pandas DataFrame.")
    validate_metadata_variables(variables)
    validate_identity(metadata, context="metadata")

    output = metadata.copy().reset_index(drop=True)
    identity = output.loc[:, IDENTITY_COLUMNS].copy()
    for name, function in variables.items():
        value = function(output.copy())
        if isinstance(value, pd.DataFrame):
            raise TypeError(f"Metadata variable {name!r} must return one column, not a DataFrame.")
        if not np.isscalar(value):
            try:
                value_length = len(value)
            except TypeError as error:
                raise TypeError(
                    f"Metadata variable {name!r} must return a scalar or one column."
                ) from error
            if value_length != len(output):
                raise ValueError(
                    f"Metadata variable {name!r} returned {value_length} values for "
                    f"{len(output)} trials."
                )
        output[name] = value

    if not output.loc[:, IDENTITY_COLUMNS].equals(identity):
        raise ValueError(
            "transform_metadata must preserve subject_index and epoch_index values and order."
        )
    return output


def validate_metadata_variables(
    variables: Mapping[str, Callable[[pd.DataFrame], object]],
) -> None:
    """Validate the common public ``transform_metadata`` registration contract."""

    if not isinstance(variables, Mapping):
        raise TypeError("variables must be a mapping from column names to callables.")
    if not variables:
        raise ValueError("transform_metadata requires at least one named variable.")
    for name, function in variables.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Metadata variable names must be non-empty strings.")
        if name in IDENTITY_COLUMNS:
            raise ValueError("transform_metadata cannot replace subject_index or epoch_index.")
        if not callable(function):
            raise TypeError(f"Metadata variable {name!r} must be defined by a callable.")


def normalize_identity(metadata: pd.DataFrame, *, context: str) -> pd.DataFrame:
    """Return metadata with canonical string/integer identity dtypes."""

    output = metadata.copy()
    missing = sorted(set(IDENTITY_COLUMNS).difference(output.columns))
    if missing:
        raise ValueError(f"{context} is missing identity columns: {missing}")
    if output["subject_index"].isna().any():
        raise ValueError(f"{context} subject_index cannot contain missing values.")
    output["subject_index"] = output["subject_index"].astype(str)
    if output["subject_index"].str.strip().eq("").any():
        raise ValueError(f"{context} subject_index cannot contain empty values.")
    epoch_index = pd.to_numeric(output["epoch_index"], errors="raise")
    if epoch_index.isna().any() or not np.equal(epoch_index, np.floor(epoch_index)).all():
        raise ValueError(f"{context} epoch_index must contain integers without missing values.")
    output["epoch_index"] = epoch_index.astype(np.int64)
    validate_identity(output, context=context)
    return output.reset_index(drop=True)


def validate_identity(metadata: pd.DataFrame, *, context: str) -> None:
    """Require non-missing, unique canonical trial keys."""

    missing = sorted(set(IDENTITY_COLUMNS).difference(metadata.columns))
    if missing:
        raise ValueError(f"{context} is missing identity columns: {missing}")
    if metadata.loc[:, IDENTITY_COLUMNS].isna().any(axis=None):
        raise ValueError(f"{context} identity columns cannot contain missing values.")
    if metadata.duplicated(list(IDENTITY_COLUMNS)).any():
        raise ValueError(f"{context} must have unique subject_index + epoch_index keys.")


def merge_artifact_metadata(metadata: pd.DataFrame, artifacts: pd.DataFrame) -> pd.DataFrame:
    """Key-merge the three analysis-facing artifact fields into metadata."""

    base = normalize_identity(metadata, context="trial table")
    sidecar = normalize_identity(artifacts, context="artifacts.tsv")
    missing = sorted(set(ARTIFACT_METADATA_COLUMNS).difference(sidecar.columns))
    if missing:
        raise ValueError(f"artifacts.tsv is missing required summary columns: {missing}")
    collisions = sorted(set(ARTIFACT_METADATA_COLUMNS).intersection(base.columns))
    if collisions:
        raise ValueError(f"Artifact fields are duplicated in base metadata: {collisions}")
    merged = base.merge(
        sidecar.loc[:, [*IDENTITY_COLUMNS, *ARTIFACT_METADATA_COLUMNS]],
        on=list(IDENTITY_COLUMNS),
        how="outer",
        sort=False,
        validate="one_to_one",
        indicator=True,
    )
    if not merged["_merge"].eq("both").all():
        mismatches = merged.loc[merged["_merge"].ne("both"), [*IDENTITY_COLUMNS, "_merge"]].to_dict(
            orient="records"
        )
        raise ValueError(
            "The trial table and artifacts.tsv must contain exactly the same trial keys. "
            f"Mismatches: {mismatches[:10]}"
        )
    merged = merged.drop(columns="_merge")
    if (
        not merged.loc[:, IDENTITY_COLUMNS]
        .reset_index(drop=True)
        .equals(base.loc[:, IDENTITY_COLUMNS].reset_index(drop=True))
    ):
        raise ValueError("Artifact merge changed trial order.")
    return merged
