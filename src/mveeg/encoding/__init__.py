"""Bayesian multivariate slope analysis of EEG (encoding models)."""

from ._pipeline import EncodingPipeline, init_pipeline
from ._priors import lkj, lognormal

__all__ = ["EncodingPipeline", "init_pipeline", "lkj", "lognormal"]
