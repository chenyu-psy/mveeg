"""Bayesian multivariate pattern analysis of EEG (encoding models)."""

from ._pipeline import EncodingPipeline, init_pipeline
from ._priors import constant, lkj, lognormal

__all__ = ["EncodingPipeline", "constant", "init_pipeline", "lkj", "lognormal"]
