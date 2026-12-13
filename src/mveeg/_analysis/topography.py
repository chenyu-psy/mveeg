"""Stable, unitless topography coordinates from MNE's public layout API."""

from __future__ import annotations

import mne
import numpy as np
import pandas as pd


def build_topography_coord_table(*, info: mne.Info, channels: list[str]) -> pd.DataFrame:
    """Return normalized layout-box centers in the requested channel order.

    Coordinates are only used for plotting. Epochs without electrode positions
    get NaN ``x``/``y`` so models can still be fit and stored.
    """

    missing = [channel for channel in channels if channel not in info["ch_names"]]
    if missing:
        raise ValueError(f"Topography channels are missing from MNE info: {missing}")
    picks = mne.pick_channels(info["ch_names"], include=channels, ordered=True)
    picked_info = mne.pick_info(info, picks, copy=True)
    missing_coordinates = pd.DataFrame({"channel": channels, "x": np.nan, "y": np.nan})
    # Check positions first: without them MNE logs a warning on the root logger
    # (once per subject) before failing.
    locations = np.array([channel["loc"][:3] for channel in picked_info["chs"]])
    if not np.isfinite(locations).any() or np.allclose(locations, 0.0):
        return missing_coordinates
    try:
        layout = mne.channels.make_eeg_layout(picked_info, exclude=[])
    except (RuntimeError, ValueError):
        return missing_coordinates
    positions = {
        name: position[:2] + position[2:] / 2
        for name, position in zip(layout.names, layout.pos, strict=True)
    }
    try:
        coordinates = np.asarray([positions[channel] for channel in channels], dtype=float)
    except KeyError as error:
        raise ValueError(f"MNE layout omitted channel {error.args[0]!r}.") from error
    if coordinates.shape != (len(channels), 2) or not np.isfinite(coordinates).all():
        raise ValueError("MNE layout returned invalid topography coordinates.")
    minimum = coordinates.min(axis=0)
    span = coordinates.max(axis=0) - minimum
    normalized = np.full_like(coordinates, 0.5)
    varying = span > 0
    normalized[:, varying] = (coordinates[:, varying] - minimum[varying]) / span[varying]
    return pd.DataFrame({"channel": channels, "x": normalized[:, 0], "y": normalized[:, 1]})
