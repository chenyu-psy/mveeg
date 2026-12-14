"""One time bin of a Bayesian slope fit: statistics, Bayes factors, and summaries.

The same model serves both public functions: the hierarchical fit pools all
subjects (S > 1, optional subject deviations); the subject fit is the same
model for one subject without subject deviations.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace

import numpy as np

from ._engine import (
    SAMPLER,
    BinStats,
    FixedCorr,
    Model,
    ModelSpec,
    ess_1d,
    integrate_bridge,
    nested_log_bf,
    normalize,
    pattern_similarity,
    permute_draws,
    permuted_order,
    permuted_spec,
    permuted_stats,
    pooled_noise_sd,
    posterior_draws,
    residual_basis,
    variance_explained,
)
from ._engine import consistency as consistency_draws
from ._engine import within_similarity as within_draws
from ._priors import LKJ, Constant, LogNormal

# Posterior draws used for BFs from draws, and for pattern summaries.
_BF_DRAWS = 8000
_SUMMARY_DRAWS = 2000
_CHUNK = 250
_INTERVAL = (2.5, 97.5)


@dataclass(frozen=True)
class FitSettings:
    """Scientific settings of one slope fit (the same for every bin)."""

    level: str  # "hierarchical" or "subject"
    components: tuple[str, ...]
    random: tuple[str, ...]
    correlated: bool
    condition: str | None
    priors: dict[str, LogNormal | LKJ | Constant]
    bf_tests: tuple[str, ...]
    bf_method: str
    n_steps: int = SAMPLER["n_steps"]

    @property
    def size_classes(self) -> dict[str, str]:
        """Prior class of the slope sizes at each level."""
        if self.level == "hierarchical":
            return {"pop": "population", "sub": "random"}
        return {"pop": "component", "sub": "random"}


@dataclass
class SubjectStatistics:
    """One subject's centered sufficient statistics with raw codes and condition dummies.

    ``A`` (m, m), ``B`` (T, m, p), ``C`` (T, p, p); columns are the K raw
    codes followed by one dummy per condition of ``conditions``.
    """

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    n: int
    code_ms: np.ndarray  # mean squared deviation of each code
    conditions: dict[object, tuple[float, ...]] = field(default_factory=dict)


def subject_statistics(
    data: np.ndarray, codes: np.ndarray, labels, conditions
) -> SubjectStatistics:
    """Centered statistics of one subject; ``data`` is (trials, channels, bins) in µV."""

    columns = [codes]
    if labels is not None:
        columns.append(np.column_stack([labels == value for value in conditions]).astype(float))
    L = np.column_stack(columns)
    L = L - L.mean(0)
    Y = data - data.mean(0, keepdims=True)
    return SubjectStatistics(
        A=L.T @ L,
        B=np.einsum("nm,npt->tmp", L, Y),
        C=np.einsum("npt,nqt->tpq", Y, Y),
        n=len(codes),
        code_ms=((codes - codes.mean(0)) ** 2).mean(0),
        conditions=dict(conditions),
    )


def design_transform(
    K: int, scale: np.ndarray, conditions: dict[object, tuple[float, ...]], subject_conditions
) -> np.ndarray:
    """Map one subject's [codes, condition dummies] to [codes / s_x, condition basis].

    The condition basis is built from the full theory over all ``conditions``
    (every condition weighted equally) and kept fixed across model comparisons.
    """

    if not conditions:
        return np.diag(1 / scale)
    basis = residual_basis(np.array(list(conditions.values())))
    order = list(conditions)
    rows = basis[[order.index(value) for value in subject_conditions]]
    T = np.zeros((K + len(subject_conditions), K + basis.shape[1]))
    T[:K, :K] = np.diag(1 / scale)
    T[K:, K:] = rows
    return T


def bin_seed(*parts: object) -> int:
    digest = hashlib.blake2b(":".join(map(str, parts)).encode(), digest_size=4).digest()
    return int.from_bytes(digest, "little")


def fit_bin(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    n: np.ndarray,
    *,
    settings: FitSettings,
    scale: np.ndarray,
    seed: int,
) -> dict[str, list[dict[str, object]]]:
    """Fit one time bin and return table rows (without the time column).

    ``A`` (S, m, m), ``B`` (S, m, p), ``C`` (S, p, p) are transformed
    statistics in µV; ``scale`` is the SD of each code.
    """

    K = len(settings.components)
    # Each subject in its own noise units: only the data are rescaled.
    Bn, Cn, sigma = normalize(A, B, C, n)
    noise = pooled_noise_sd(A, Bn, Cn, n)
    stats = BinStats(A, Bn, Cn.sum(0), int((np.asarray(n) - 1).sum()), K)
    spec = _full_spec(settings, noise)
    full = Model(stats, spec)
    evidence = integrate_bridge(full, n_steps=settings.n_steps, seed=seed)
    draws = evidence.draws
    bf_draws = draws[:: max(1, len(draws) // _BF_DRAWS)]
    summary_draws = draws[:: max(1, len(draws) // _SUMMARY_DRAWS)]

    rows: dict[str, list[dict[str, object]]] = {}
    rows["bayes_factors"] = _bayes_factors(full, evidence, bf_draws, settings, seed)
    rows["sizes"] = _sizes(full, draws, settings, noise)
    rows["diagnostics"] = _diagnostics(full, evidence, settings)
    patterns = _patterns(full, summary_draws, settings, scale, sigma, seed)
    rows.update(patterns)
    rows["r2"] = _r2(full, summary_draws, settings, A / np.asarray(n)[:, None, None], seed)
    if settings.level == "hierarchical":
        rows["consistency"] = _consistency(full, summary_draws, settings)
        rows["similarity"] = _similarity(full, summary_draws, settings, seed)
        rows["noise_scales"] = [{"subject": s, "scale": float(v)} for s, v in enumerate(sigma)]
    return rows


def fit_patterns(
    A: np.ndarray, B: np.ndarray, C: np.ndarray, n: int, *, settings: FitSettings, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Posterior means of one subject's slope patterns and channel covariance in one bin.

    The subject model of ``estimate_subject_slopes()`` (same formula grammar
    and prior), fitted to ``A`` (m, m), ``B`` (m, p), ``C`` (p, p) in µV.
    Returns the patterns (K, p) per code SD and E[Sigma] (p, p) in µV², both
    exact mixtures over the posterior draws of the pattern sizes.
    """

    A, B, C, n = A[None], B[None], C[None], np.array([n])
    noise = pooled_noise_sd(A, B, C, n)
    K = len(settings.components)
    stats = BinStats(A, B, C[0], int(n[0] - 1), K)
    full = Model(stats, _full_spec(settings, noise))
    draws = posterior_draws(full, seed=seed)
    draws = draws[:: max(1, len(draws) // _SUMMARY_DRAWS)]
    p = B.shape[2]
    pattern, quad = np.zeros((K, p)), np.zeros((p, p))
    for chunk in np.array_split(draws, max(1, len(draws) // _CHUNK)):
        mom = full.solve(chunk, moments=True)
        pattern += mom["mu_pop"][:, :K].sum(0)
        quad += mom["quad"].sum(0)
    # Sigma | y, sizes is inverse-Wishart(Q, n_eff): E[Sigma] = Q / (n_eff - p - 1).
    return pattern / len(draws), quad / len(draws) / (stats.n_eff - p - 1)


def _full_spec(settings: FitSettings, noise: float) -> ModelSpec:
    priors = settings.priors
    pop = priors[settings.size_classes["pop"]]
    has_condition = settings.condition is not None
    kwargs = dict(
        pop_slopes=(True,) * len(settings.components),
        sub_slopes=tuple(c in settings.random for c in settings.components),
        pop_residual=has_condition,
        sub_residual=has_condition and settings.level == "hierarchical",
        r_slope=pop.median / noise,
        sd_slope=float(np.log(pop.factor)),
    )
    if settings.random:
        random = priors["random"]
        kwargs.update(r_random=random.median / noise, sd_random=float(np.log(random.factor)))
        if settings.correlated and len(settings.random) > 1:
            kwargs.update(corr_sub=True, lkj_eta=priors["random_correlation"].eta)
    if isinstance(priors.get("population_correlation"), LKJ):
        kwargs.update(corr_pop=True, lkj_eta_pop=priors["population_correlation"].eta)
    if has_condition:
        condition = priors["condition"]
        kwargs.update(
            r_residual=condition.median / noise, sd_residual=float(np.log(condition.factor))
        )
    return ModelSpec(**kwargs)


def _without(spec: ModelSpec, k: int, *, pop: bool = False, sub: bool = False) -> ModelSpec:
    return replace(
        spec,
        pop_slopes=tuple(v and not (pop and j == k) for j, v in enumerate(spec.pop_slopes)),
        sub_slopes=tuple(v and not (sub and j == k) for j, v in enumerate(spec.sub_slopes)),
    )


def _bayes_factors(full: Model, evidence, draws, settings: FitSettings, seed: int) -> list[dict]:
    """Requested BFs (natural log) for every component, from draws or bridge sampling.

    With draws, every BF comes from the full model's draws except ``individual``,
    which comes from the draws of one extra fit per component (M01, all retained draws).
    """

    tests = settings.bf_tests
    if not tests:
        return []
    comps = settings.components
    K = len(comps)
    stats, spec = full.stats, full.spec
    rows = []
    lq1 = full.log_post(draws) if settings.bf_method == "draws" else None
    cache: dict[str, float] = {}

    def log_ml_ratio(key: str, model) -> float:
        """log p(y | model) - log p(y | full)."""
        if key not in cache:
            if settings.bf_method == "draws":
                cache[key] = nested_log_bf(full, draws, model, lq1)
            else:
                ev = integrate_bridge(model, n_steps=settings.n_steps, seed=bin_seed(seed, key))
                cache[key] = ev.log_ml - evidence.log_ml
        return cache[key]

    for k, comp in enumerate(comps):
        if "population" in tests or "component" in tests:
            r01 = log_ml_ratio(f"pop{k}", Model(stats, _without(spec, k, pop=True)))
            test = "population" if "population" in tests else "component"
            rows.append(_bf_row(test, comp, None, -r01))
        if comp not in settings.random:
            continue
        if "random" in tests:
            r10 = log_ml_ratio(f"sub{k}", Model(stats, _without(spec, k, sub=True)))
            rows.append(_bf_row("random", comp, None, -r10))
        if "individual" in tests:
            m01 = Model(stats, _without(spec, k, pop=True))
            m00 = Model(stats, _without(spec, k, pop=True, sub=True))
            if settings.bf_method == "draws":
                # From the draws of M01, not of the full model: then only the subject term
                # is dropped. When the population term is strong, both M01 and M00 lie far
                # from the full posterior, and their two draws estimates were unreliable.
                draws01 = posterior_draws(m01, settings.n_steps, bin_seed(seed, f"pop{k}"))
                log_bf = -nested_log_bf(m01, draws01, m00)
            else:
                log_bf = log_ml_ratio(f"pop{k}", m01) - log_ml_ratio(f"both{k}", m00)
            rows.append(_bf_row("individual", comp, None, log_bf))

    def correlation_log_bf(prefix: str, a: int, b: int) -> float:
        """log BF of a correlation of slopes a and b against 0.

        The slopes are reordered so the pair comes first in the C-vine, where
        partial correlation ``{prefix}10`` is their plain correlation.
        """
        order = permuted_order(K, a, b)
        perm = Model(permuted_stats(stats, order), permuted_spec(spec, order))
        reduced = FixedCorr(perm, f"{prefix}10")
        key = {"y": "cor", "z": "popcor"}
        if settings.bf_method == "draws":
            dp = permute_draws(full, perm, draws, order)
            lq = perm.log_post(dp)
            ok = np.isfinite(lq)  # draws outside the reordered truncation box
            return -nested_log_bf(perm, dp[ok], reduced, lq[ok])
        ev = integrate_bridge(
            reduced, n_steps=settings.n_steps, seed=bin_seed(seed, f"{key[prefix]}{a}{b}")
        )
        return evidence.log_ml - ev.log_ml

    pairs = {
        "random_correlation": ("y", [k for k, c in enumerate(comps) if c in settings.random]),
        "population_correlation": ("z", list(range(K))),
    }
    for test, (prefix, ids) in pairs.items():
        if test not in tests:
            continue
        for i, a in enumerate(ids):
            for b in ids[i + 1 :]:
                rows.append(_bf_row(test, comps[a], comps[b], correlation_log_bf(prefix, a, b)))
    return rows


def _bf_row(test, component, component_b, log_bf):
    return {
        "test": test,
        "component": component,
        "component_b": component_b,
        "log_bf": float(log_bf),
    }


def _parameter_names(full: Model, settings: FitSettings) -> dict[str, tuple[str, str]]:
    """Map sampled variance names to (prior class, predictor)."""
    comps, cond = settings.components, settings.condition
    out = {}
    for name in full.names:
        if name[0] == "g":
            out[name] = (settings.size_classes["pop"], comps[int(name[1:])])
        elif name[0] == "h":
            out[name] = ("random", comps[int(name[1:])])
        elif name == "kp":
            out[name] = ("condition", cond)
        elif name == "ks":
            out[name] = ("condition", f"subject:{cond}")
    return out


def _sizes(full: Model, draws, settings: FitSettings, noise: float) -> list[dict]:
    """Pattern sizes in µV per code SD (RMS over channels), the unit of the prior.

    Hierarchical fits add an ``individual`` size for each random slope: the
    size of one person's whole pattern (population plus deviation), whose
    channel variance is the sum of the two variances in each draw.
    """
    rows = []

    def add(predictor, cls, variance):
        size = np.sqrt(variance) * noise
        lo, hi = np.percentile(size, _INTERVAL)
        rows.append(
            {
                "predictor": predictor,
                "class": cls,
                "mean": float(size.mean()),
                "lo": float(lo),
                "hi": float(hi),
            }
        )

    def variance(name):
        return np.exp(draws[:, full.names.index(name)])

    for name, (cls, predictor) in _parameter_names(full, settings).items():
        add(predictor, cls, variance(name))
    if settings.level == "hierarchical":
        for k, comp in enumerate(settings.components):
            if comp in settings.random:
                add(comp, "individual", variance(f"g{k}") + variance(f"h{k}"))
    return rows


def _diagnostics(full: Model, evidence, settings: FitSettings) -> list[dict]:
    """Effective draws per reported parameter and the full model's half-split check."""
    rows = []
    chain = evidence.draws.reshape(-1, evidence.n_walkers, full.dim)
    for name, (cls, predictor) in _parameter_names(full, settings).items():
        j = full.names.index(name)
        rows.append(
            {
                "parameter": f"{cls}[{predictor}]",
                "effective_draws": float(evidence.ess[j]),
                "half_split": float(evidence.half_split),
            }
        )
    steps, walkers, dim = chain.shape
    for cls, idx, chol, ids in (
        ("random_correlation", full.cs_idx, full.corr_chol, settings.random),
        ("population_correlation", full.ps_idx, full.pop_corr_chol, settings.components),
    ):
        if not len(idx):
            continue
        w = chol(chain.reshape(-1, dim))
        R = (w @ w.transpose(0, 2, 1)).reshape(steps, walkers, *w.shape[1:])
        ids = [c for c in settings.components if c in ids]
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                rows.append(
                    {
                        "parameter": f"{cls}[{ids[i]},{ids[j]}]",
                        "effective_draws": ess_1d(R[:, :, i, j]),
                        "half_split": float(evidence.half_split),
                    }
                )
    return rows


def _patterns(
    full: Model, draws, settings: FitSettings, scale, sigma, seed
) -> dict[str, list[dict]]:
    """Posterior mean, SD and 95% interval of every pattern entry.

    Given the sampled variances, patterns are matrix-normal given Sigma and
    Sigma | y is inverse-Wishart(Q, n_eff), so each entry is a scaled t with
    n_eff - p + 1 degrees of freedom. Means and SDs are exact mixtures over
    the draws; intervals come from one t draw per variance draw. Values are in
    µV per original code unit; subject-level values are in each subject's own
    µV (times its noise scale).
    """

    K, S, p = len(settings.components), full.S, full.p
    n_eff = full.stats.n_eff
    nu = n_eff - p + 1
    rng = np.random.default_rng(bin_seed(seed, "patterns"))
    ib = {k: list(full.b).index(k) for k in range(K) if full.spec.sub_slopes[k]}
    pop_acc = _Accumulator(len(draws), (K, p))
    subj_acc = _Accumulator(len(draws), (S, K, p))
    dev_acc = _Accumulator(len(draws), (S, len(ib), p)) if ib else None
    start = 0
    for chunk in np.array_split(draws, max(1, len(draws) // _CHUNK)):
        mom = full.solve(chunk, moments=True)
        q = np.diagonal(mom["quad"], axis1=1, axis2=2)  # (n, p)
        Pinv = mom["var_pop"][:, :K, :K]
        mu = mom["mu_pop"][:, :K]
        t = rng.standard_t(nu, size=(len(chunk), K, p))
        pop_acc.add(start, mu, Pinv[:, np.arange(K), np.arange(K)][..., None] * q[:, None], t, nu)
        smean = np.repeat(mu[:, None], S, axis=1)
        svar = np.repeat(Pinv[:, np.arange(K), np.arange(K)][:, None], S, axis=1)
        if ib:
            ks = list(ib)
            cols = [ib[k] for k in ks]
            # Deviation | population ~ N(mu_sub, Finv) with Cov(dev, pop) = -X1 Var(pop),
            # over all population rows (slopes and condition basis).
            X1 = mom["X1"][:, :, cols]  # (n, S, r, na)
            XP = X1 @ mom["var_pop"][:, None]  # (n, S, r, na)
            dmean = mom["mu_sub"][:, :, cols]
            dvar = np.diagonal(mom["Finv"], axis1=2, axis2=3)[:, :, cols] + np.einsum(
                "nsia,nsia->nsi", XP, X1
            )
            for r, k in enumerate(ks):
                smean[:, :, k] += dmean[:, :, r]
                svar[:, :, k] += dvar[:, :, r] - 2 * XP[:, :, r, k]
            td = rng.standard_t(nu, size=(len(chunk), S, len(ks), p))
            dev_acc.add(start, dmean, dvar[..., None] * q[:, None, None], td, nu)
        ts = rng.standard_t(nu, size=(len(chunk), S, K, p))
        subj_acc.add(start, smean, svar[..., None] * q[:, None, None], ts, nu)
        start += len(chunk)

    unit_pop = 1 / scale  # (K,) per original code unit
    out = {"patterns_population": [], "patterns_subjects": [], "deviations_subjects": []}
    if settings.level == "hierarchical":
        out["patterns_population"] = _pattern_rows(
            pop_acc.summary(n_eff, p), unit_pop[:, None], settings.components
        )
    unit = sigma[:, None] / scale[None, :]  # (S, K)
    for s, row in enumerate(_split_subjects(subj_acc.summary(n_eff, p))):
        out["patterns_subjects"] += [
            {"subject": s, **r} for r in _pattern_rows(row, unit[s][:, None], settings.components)
        ]
    if dev_acc is not None:
        names = tuple(settings.components[k] for k in ib)
        unit_dev = sigma[:, None] / scale[list(ib)][None, :]
        for s, row in enumerate(_split_subjects(dev_acc.summary(n_eff, p))):
            out["deviations_subjects"] += [
                {"subject": s, **r} for r in _pattern_rows(row, unit_dev[s][:, None], names)
            ]
    return out


class _Accumulator:
    """Collects conditional means, variances and t draws of pattern entries."""

    def __init__(self, n: int, shape: tuple[int, ...]):
        self.mean = np.zeros((n, *shape))
        self.scale2 = np.zeros((n, *shape))  # row variance x Q_cc
        self.sample = np.zeros((n, *shape))

    def add(self, start, mean, scale2, t, nu):
        stop = start + len(mean)
        self.mean[start:stop] = mean
        self.scale2[start:stop] = scale2
        self.sample[start:stop] = mean + np.sqrt(scale2 / nu) * t

    def summary(self, n_eff, p):
        mean = self.mean.mean(0)
        # E[Sigma_cc] = Q_cc / (n_eff - p - 1); law of total variance over draws.
        var = (self.scale2 / (n_eff - p - 1)).mean(0) + self.mean.var(0)
        lo, hi = np.percentile(self.sample, _INTERVAL, axis=0)
        return mean, np.sqrt(var), lo, hi


def _split_subjects(summary):
    mean, sd, lo, hi = summary
    return [(mean[s], sd[s], lo[s], hi[s]) for s in range(mean.shape[0])]


def _pattern_rows(summary, unit, names) -> list[dict]:
    mean, sd, lo, hi = (x * unit for x in summary)  # unit > 0
    rows = []
    for k, name in enumerate(names):
        for c in range(mean.shape[1]):
            rows.append(
                {
                    "channel": c,
                    "predictor": name,
                    "mean": float(mean[k, c]),
                    "sd": float(sd[k, c]),
                    "lo": float(lo[k, c]),
                    "hi": float(hi[k, c]),
                }
            )
    return rows


def _interval_row(values) -> dict[str, float]:
    lo, hi = np.percentile(values, _INTERVAL)
    return {"mean": float(np.mean(values)), "lo": float(lo), "hi": float(hi)}


def _r2(full: Model, draws, settings: FitSettings, code_cov, seed: int) -> list[dict]:
    """Total R² of the slopes and unique R² of each component, noise metric.

    Hierarchical fits report the population and the individual level (a
    person's own pattern, averaged over persons); a subject fit reports its
    subject's pattern.
    """

    rng = np.random.default_rng(bin_seed(seed, "r2"))
    parts = [
        variance_explained(full, chunk, code_cov, rng)
        for chunk in np.array_split(draws, max(1, len(draws) // _CHUNK))
    ]
    levels = ("population", "individual") if settings.level == "hierarchical" else ("population",)
    rows = []
    for level in levels:
        values = np.concatenate([part[level] for part in parts])
        names = [("total", None)] + [("unique", comp) for comp in settings.components]
        for j, (measure, comp) in enumerate(names):
            row = {"measure": measure, "component": comp, **_interval_row(values[:, j])}
            rows.append({"level": level, **row} if settings.level == "hierarchical" else row)
    return rows


def _consistency(full: Model, draws, settings: FitSettings) -> list[dict]:
    rows = []
    for k, comp in enumerate(settings.components):
        if comp in settings.random:
            rows.append({"component": comp, **_interval_row(consistency_draws(full, draws, k))})
    return rows


def _similarity(full: Model, draws, settings: FitSettings, seed: int) -> list[dict]:
    comps = settings.components
    rows = []
    for (a, b), values in pattern_similarity(
        full, draws, seed=bin_seed(seed, "similarity")
    ).items():
        rows.append(
            {
                "component_a": comps[a],
                "component_b": comps[b],
                "measure": "population",
                **_interval_row(values),
            }
        )
    if len(full.cs_idx):
        ids = [k for k, c in enumerate(comps) if c in settings.random]
        for i, a in enumerate(ids):
            for b in ids[i + 1 :]:
                sim, corr = within_draws(full, draws, (a, b), seed=bin_seed(seed, f"within{a}{b}"))
                pair = {"component_a": comps[a], "component_b": comps[b]}
                rows.append({**pair, "measure": "within_person", **_interval_row(sim)})
                rows.append({**pair, "measure": "random_correlation", **_interval_row(corr)})
    return rows
