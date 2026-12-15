"""Bayesian slope model for one time bin: likelihood, integrator, and summaries.

Model, after within-subject centering (subject intercepts are always per
subject) and per-subject scalar noise normalization:

    y_s = L_s (theta_pop + theta_s) + e_s,     rows of e_s ~ N(0, Sigma)
    L_s = [X_s / s_x, Z_s]                     (standardized codes, condition basis)
    theta_pop[j] ~ N(0, d_pop[j] Sigma),  theta_s[j] ~ N(0, d_sub[j] Sigma)
    p(Sigma) propto |Sigma|^{-(p+1)/2}

With ``corr_pop``, the population slope patterns are correlated across
components, rows ~ N(0, D^1/2 R_pop D^1/2) with R_pop ~ LKJ; with
``corr_sub``, so are the subject deviations of the slopes.

so y ~ MN(0, V, Sigma), V = I + U D U', and with the patterns and Sigma
integrated analytically

    log p(y | d) = const - p/2 log|V| - n_eff/2 log|y' V^-1 y|.

Only the log pattern variances (and atanh partial correlations of correlated
subject deviations) are sampled. Variance names: ``g{k}`` population slope k,
``h{k}`` subject-deviation SD of slope k, ``kp`` population condition
patterns, ``ks`` subject condition patterns, ``y{i}{j}`` partial correlation
of the subject deviations of slopes i and j, ``z{i}{j}`` partial correlation
of the population patterns of slopes i and j. Excluding a term removes its
columns, a genuine restriction rather than a tiny variance.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import optimize
from scipy.special import betaln, gammaln, logsumexp
from scipy.stats import multivariate_normal

# Log-variance support of every size prior. Variance e^6 is a per-channel
# effect of about 20 noise SD: impossible for EEG and numerically unstable.
LOG_VAR_BOUNDS = (-35.0, 6.0)
# Partial correlations are sampled on the atanh scale within |atanh z| <= 4.
CORR_BOUND = 4.0
# Internal integrator settings (recorded in the analysis configuration).
SAMPLER = {
    "method": "ensemble_differential_evolution_bridge",
    "warmup": 500,
    "iterations": 500,
    "n_proposals": 5000,
}


@dataclass
class BinStats:
    """Sufficient statistics of one time bin (already centered and normalized)."""

    A: np.ndarray  # (S, m, m)  L_s' L_s
    B: np.ndarray  # (S, m, p)  L_s' y_s
    C: np.ndarray  # (p, p)     sum_s y_s' y_s
    n_eff: int  # sum_s (n_s - 1)
    K: int  # number of slope columns (first K of m)


@dataclass
class ModelSpec:
    """Which terms are present, and their log-normal size priors.

    ``r_*`` is the prior median of a pattern size in noise units (the square
    root of its variance) and ``sd_*`` the prior SD of the log size, so the
    log variance has mean ``2 log r`` and SD ``2 sd``. ``corr_sub`` gives the
    subject deviations of the slopes an LKJ(``lkj_eta``) correlation and
    ``corr_pop`` the population slope patterns an LKJ(``lkj_eta_pop``) one.
    """

    pop_slopes: tuple[bool, ...]
    sub_slopes: tuple[bool, ...]
    pop_residual: bool = True
    sub_residual: bool = True
    r_slope: float = 0.5
    r_random: float = 0.5
    r_residual: float = 0.5
    sd_slope: float = float(np.log(10.0))
    sd_random: float = float(np.log(10.0))
    sd_residual: float = float(np.log(10.0))
    corr_sub: bool = False
    lkj_eta: float = 1.0
    corr_pop: bool = False
    lkj_eta_pop: float = 1.0


def _groups(spec: ModelSpec, K: int, m: int):
    """Return active columns, their hyperparameter index, names and priors."""
    names, rscale, lnsd = [], [], []
    pop_cols, pop_hyper, sub_cols, sub_hyper = [], [], [], []
    for k in range(K):
        if spec.pop_slopes[k]:
            pop_cols.append(k)
            pop_hyper.append(len(names))
            names.append(f"g{k}")
            rscale.append(spec.r_slope)
            lnsd.append(spec.sd_slope)
    if spec.pop_residual and m > K:
        idx = len(names)
        names.append("kp")
        rscale.append(spec.r_residual)
        lnsd.append(spec.sd_residual)
        pop_cols += list(range(K, m))
        pop_hyper += [idx] * (m - K)
    for k in range(K):
        if spec.sub_slopes[k]:
            sub_cols.append(k)
            sub_hyper.append(len(names))
            names.append(f"h{k}")
            rscale.append(spec.r_random)
            lnsd.append(spec.sd_random)
    if spec.sub_residual and m > K:
        idx = len(names)
        names.append("ks")
        rscale.append(spec.r_residual)
        lnsd.append(spec.sd_residual)
        sub_cols += list(range(K, m))
        sub_hyper += [idx] * (m - K)
    for flag, active, prefix in (
        (spec.corr_sub, spec.sub_slopes, "y"),
        (spec.corr_pop, spec.pop_slopes, "z"),
    ):
        ids = [k for k in range(K) if active[k]]
        if not flag or len(ids) < 2:
            continue
        for i in range(1, len(ids)):
            for j in range(i):
                names.append(f"{prefix}{ids[i]}{ids[j]}")
                rscale.append(np.nan)
                lnsd.append(np.nan)
    return (
        np.array(pop_cols, int),
        np.array(pop_hyper, int),
        np.array(sub_cols, int),
        np.array(sub_hyper, int),
        names,
        np.array(rscale),
        np.array(lnsd),
    )


def lkj_betas(n: int, eta: float) -> list[float]:
    """Beta(b, b) parameters on (-1, 1) of the C-vine partial correlations of LKJ(eta).

    Partial correlation (i, j) at vine level j (0-based column) has
    b = eta + (n - 2 - j) / 2 (Lewandowski, Kurowicka & Joe, 2009).
    """
    return [eta + (n - 2 - j) / 2 for i in range(1, n) for j in range(i)]


def _logdet_pd(a: np.ndarray) -> np.ndarray:
    """Log determinants of a stack of symmetric matrices; NaN where one is not positive definite.

    Cholesky rather than ``slogdet``: the matrices are positive definite, Cholesky
    is cheaper, and batched ``slogdet`` on Apple Accelerate raises spurious
    floating-point warnings.
    """
    try:
        chol = np.linalg.cholesky(a)
    except np.linalg.LinAlgError:
        # One failure fails the whole batch; redo matrix by matrix.
        out = np.full(a.shape[:-2], np.nan)
        for index in np.ndindex(out.shape):
            try:
                out[index] = 2 * np.log(np.diagonal(np.linalg.cholesky(a[index]))).sum()
            except np.linalg.LinAlgError:
                pass
        return out
    return 2 * np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(-1)


class Model:
    """Marginal likelihood p(y | log variances) for one spec and one time bin."""

    def __init__(self, stats: BinStats, spec: ModelSpec):
        self.stats = stats
        S, m, p = stats.B.shape
        self.S, self.m, self.p = S, m, p
        a, ah, b, bh, names, rscale, lnsd = _groups(spec, stats.K, m)
        self.a, self.ah, self.b, self.bh = a, ah, b, bh
        self.names, self.rscale, self.lnsd = names, rscale, lnsd
        self.is_corr = np.array([nm[0] in "yz" for nm in names], bool)
        self.var_idx = np.flatnonzero(~self.is_corr)
        self.corr_idx = np.flatnonzero(self.is_corr)  # subject ("y") then population ("z")
        self.cs_idx = np.array([i for i, nm in enumerate(names) if nm[0] == "y"], int)
        self.ps_idx = np.array([i for i, nm in enumerate(names) if nm[0] == "z"], int)
        # slope rows come first in a (population) and in b (subject)
        self.n_slope = int(sum(spec.pop_slopes))
        self.n_sub_slope = int(sum(spec.sub_slopes))
        self.corr_beta = np.array(
            (lkj_betas(self.n_sub_slope, spec.lkj_eta) if len(self.cs_idx) else [])
            + (lkj_betas(self.n_slope, spec.lkj_eta_pop) if len(self.ps_idx) else [])
        )
        self.spec = spec
        A, B = stats.A, stats.B
        self.Aaa = A[:, a][:, :, a]
        self.Aab = A[:, a][:, :, b]
        self.Abb = A[:, b][:, :, b]
        self.Ba = B[:, a]
        self.Bb = B[:, b]
        self.sum_Aaa = self.Aaa.sum(0)
        self.sum_Ba = self.Ba.sum(0)
        # Flattened over subjects so theta-batched sums run as BLAS matmuls.
        S_, na_, nb_ = self.Aab.shape
        self.Bb_flatT = self.Bb.reshape(S_ * nb_, p).T  # (p, S*nb)
        self.Aab_flat = self.Aab.transpose(1, 0, 2).reshape(na_, S_ * nb_)  # (na, S*nb)
        self.Rb = np.concatenate([self.Bb, self.Aab.transpose(0, 2, 1)], axis=2)  # (S, nb, p+na)
        # Constant shared by every model with the same data.
        n = stats.n_eff
        self.const = -0.5 * n * p * np.log(np.pi) + gammaln((n - np.arange(p)) / 2).sum()

    @property
    def dim(self) -> int:
        return len(self.names)

    def log_prior(self, theta: np.ndarray) -> np.ndarray:
        """Log prior of log variances (plus atanh partial correlations if any)."""
        theta = np.atleast_2d(theta)
        lv = self._log_prior_var(theta[:, self.var_idx])
        if not len(self.corr_idx):
            return lv
        z = np.tanh(theta[:, self.corr_idx])
        b = self.corr_beta
        # Beta(b, b) on (-1, 1) for each partial correlation, times d z / d atanh z.
        lc = (
            (b - 1) * np.log1p(-(z**2)) - (2 * b - 1) * np.log(2) - betaln(b, b) + np.log1p(-(z**2))
        ).sum(1)
        inside_c = np.all(np.abs(theta[:, self.corr_idx]) <= CORR_BOUND, axis=1)
        return np.where(inside_c, lc, -np.inf) + lv

    def corr_chol(self, theta: np.ndarray) -> np.ndarray:
        """Cholesky factor (n, ns, ns) of the subject-deviation slope correlation."""
        return _vine_chol(np.tanh(theta[:, self.cs_idx]), self.n_sub_slope)

    def pop_corr_chol(self, theta: np.ndarray) -> np.ndarray:
        """Cholesky factor (n, na, na) of the population slope-pattern correlation."""
        return _vine_chol(np.tanh(theta[:, self.ps_idx]), self.n_slope)

    def _log_prior_var(self, theta: np.ndarray) -> np.ndarray:
        r, sd = self.rscale[self.var_idx], 2 * self.lnsd[self.var_idx]
        m = 2 * np.log(r)
        lo, hi = LOG_VAR_BOUNDS
        # Truncation removes < 3% of the prior mass per variance at the default prior.
        inside = np.all((theta >= lo) & (theta <= hi), axis=1)
        dens = np.sum(-0.5 * ((theta - m) / sd) ** 2 - np.log(sd * np.sqrt(2 * np.pi)), axis=1)
        return np.where(inside, dens, -np.inf)

    def solve(self, theta: np.ndarray, moments: bool = False):
        """Batched log p(y | theta); theta has shape (n, dim)."""
        theta = np.atleast_2d(theta)
        n = theta.shape[0]
        S, p = self.S, self.p
        var = np.exp(theta)
        dpop = var[:, self.ah]  # (n, na)
        dsub = var[:, self.bh]  # (n, nb)
        na, nb = len(self.a), len(self.b)
        logdet_v = np.log(dpop).sum(1) + S * np.log(dsub).sum(1)
        quad = np.broadcast_to(self.stats.C, (n, p, p)).copy()
        if nb:
            sub_prec = np.einsum("ij,nj->nij", np.eye(nb), 1 / dsub)
            if len(self.cs_idx):
                ms = self.n_sub_slope
                ws = self.corr_chol(theta)
                wsinv = np.linalg.solve(ws, np.broadcast_to(np.eye(ms), ws.shape))
                sd_inv = 1 / np.sqrt(dsub[:, :ms])
                sub_prec[:, :ms, :ms] = (
                    np.einsum("nki,nkj->nij", wsinv, wsinv)
                    * sd_inv[:, :, None]
                    * sd_inv[:, None, :]
                )
                logdet_v += S * 2 * np.log(np.diagonal(ws, axis1=1, axis2=2)).sum(1)
            F = self.Abb[None] + sub_prec[:, None]
            Lf = np.linalg.cholesky(F)  # (n, S, nb, nb)
            logdet_v += 2 * np.log(np.diagonal(Lf, axis1=2, axis2=3)).sum((1, 2))
            # nb is small (a few slopes), so an explicit inverse then one broadcast
            # matmul is much faster than solve() on a copied right-hand side.
            Finv = np.linalg.inv(F)
            sol = Finv @ self.Rb
            T, X1 = sol[..., :p], sol[..., p:]
            Tf = T.reshape(n, S * nb, p)
            quad -= self.Bb_flatT @ Tf
            P = self.sum_Aaa[None] - self.Aab_flat @ X1.reshape(n, S * nb, na)
            q = self.sum_Ba[None] - self.Aab_flat @ Tf
        else:
            P = np.broadcast_to(self.sum_Aaa, (n, na, na)).copy()
            q = np.broadcast_to(self.sum_Ba, (n, na, p)).copy()
        if na:
            pop_prec = np.einsum("ij,nj->nij", np.eye(na), 1 / dpop)
            if len(self.ps_idx):
                ms = self.n_slope
                wp = self.pop_corr_chol(theta)
                wpinv = np.linalg.solve(wp, np.broadcast_to(np.eye(ms), wp.shape))
                sd_inv = 1 / np.sqrt(dpop[:, :ms])
                pop_prec[:, :ms, :ms] = (
                    np.einsum("nki,nkj->nij", wpinv, wpinv)
                    * sd_inv[:, :, None]
                    * sd_inv[:, None, :]
                )
                logdet_v += 2 * np.log(np.diagonal(wp, axis1=1, axis2=2)).sum(1)
            P = P + pop_prec
            Lp = np.linalg.cholesky(P)
            logdet_v += 2 * np.log(np.diagonal(Lp, axis1=1, axis2=2)).sum(1)
            mu = np.linalg.solve(P, q)  # (n, na, p) population posterior mean
            quad -= q.transpose(0, 2, 1) @ mu
        logdet_q = _logdet_pd(quad)
        ll = self.const - p / 2 * logdet_v - self.stats.n_eff / 2 * logdet_q
        ll = np.where(np.isfinite(logdet_q), ll, -np.inf)
        if not moments:
            return ll
        out = {"ll": ll, "quad": quad}
        if na:
            out["mu_pop"] = mu
            out["var_pop"] = np.linalg.inv(P)
        if nb:
            # Subject deviations: F^-1 (B_b - A_ba mu_pop)
            out["mu_sub"] = T - np.einsum("nsjk,nkp->nsjp", X1, mu) if na else T
            out["Finv"] = Finv
            out["X1"] = X1
        return out

    def log_post(self, theta):
        theta = np.atleast_2d(theta)
        lp = self.log_prior(theta)
        out = np.full(len(theta), -np.inf)
        ok = np.isfinite(lp)
        if ok.any():
            out[ok] = self.solve(theta[ok]) + lp[ok]
        return out


class FixedCorr:
    """A model with one correlation coordinate fixed at 0.

    Provides the part of the Model API that ``integrate_bridge`` and
    ``nested_log_bf`` use. The fixed coordinate's prior density at 0 is
    divided out as ``Model.log_prior`` writes it (Beta(b, b) on r without
    renormalizing the truncation), so with two components it is exactly the
    model with independent deviations.
    """

    def __init__(self, full: Model, name: str):
        self.full, self.j = full, full.names.index(name)
        self.keep = [i for i in range(full.dim) if i != self.j]
        self.names = [full.names[i] for i in self.keep]
        self.is_corr = full.is_corr[self.keep]
        b = full.corr_beta[list(full.corr_idx).index(self.j)]
        self.lp0 = float(-(2 * b - 1) * np.log(2) - betaln(b, b))

    @property
    def dim(self):
        return len(self.keep)

    def log_post(self, theta):
        theta = np.atleast_2d(theta)
        th = np.zeros((len(theta), self.full.dim))
        th[:, self.keep] = theta
        return self.full.log_post(th) - self.lp0


def permuted_order(K: int, a: int, b: int) -> list[int]:
    """Slope order that puts slopes a and b first (the rest keep their order)."""
    return [a, b] + [k for k in range(K) if k not in (a, b)]


def permuted_stats(st: BinStats, order) -> BinStats:
    """Reorder the slope columns of the statistics (condition columns keep their place)."""
    idx = np.concatenate([np.asarray(order), np.arange(st.K, st.A.shape[1])])
    return BinStats(st.A[:, idx][:, :, idx], st.B[:, idx], st.C, st.n_eff, st.K)


def permuted_spec(spec: ModelSpec, order) -> ModelSpec:
    """The same model with its slopes in ``order``."""
    return replace(
        spec,
        pop_slopes=tuple(spec.pop_slopes[k] for k in order),
        sub_slopes=tuple(spec.sub_slopes[k] for k in order),
    )


def permute_draws(full: Model, perm: Model, draws: np.ndarray, order) -> np.ndarray:
    """Map draws of ``full`` to the parameterization of ``perm`` (slopes reordered).

    LKJ is invariant to reordering, so ``perm`` is the same model; only its
    partial correlations differ. With the pair under test first, the partial
    correlation ``y10`` of ``perm`` is their plain correlation.
    """
    out = np.empty((len(draws), perm.dim))
    for i, nm in enumerate(perm.names):
        if nm[0] in "gh":
            out[:, i] = draws[:, full.names.index(f"{nm[0]}{order[int(nm[1:])]}")]
        elif nm in ("kp", "ks"):
            out[:, i] = draws[:, full.names.index(nm)]
    for active, chol, idx in (
        (full.spec.sub_slopes, full.corr_chol, perm.cs_idx),
        (full.spec.pop_slopes, full.pop_corr_chol, perm.ps_idx),
    ):
        if not len(idx):
            continue
        ids = [k for k in range(full.stats.K) if active[k]]
        q = [ids.index(k) for k in order if k in ids]
        W = chol(draws)
        R = (W @ W.transpose(0, 2, 1))[:, q][:, :, q]
        out[:, idx] = _vine_partials(np.linalg.cholesky(R))
    return out


def _vine_chol(z: np.ndarray, k: int) -> np.ndarray:
    """Cholesky factors (n, k, k) of correlation matrices from C-vine partial correlations."""
    n = z.shape[0]
    w = np.zeros((n, k, k))
    w[:, 0, 0] = 1.0
    c = 0
    for i in range(1, k):
        ssq = np.zeros(n)
        for j in range(i):
            w[:, i, j] = z[:, c] * np.sqrt(1 - ssq)
            ssq += w[:, i, j] ** 2
            c += 1
        w[:, i, i] = np.sqrt(1 - ssq)
    return w


def _vine_partials(w: np.ndarray) -> np.ndarray:
    """atanh partial correlations (n, k(k-1)/2) of Cholesky factors w (inverse of _vine_chol)."""
    n, k = w.shape[0], w.shape[1]
    out = np.empty((n, k * (k - 1) // 2))
    c = 0
    for i in range(1, k):
        ssq = np.zeros(n)
        for j in range(i):
            z = w[:, i, j] / np.sqrt(1 - ssq)
            out[:, c] = np.arctanh(np.clip(z, -1 + 1e-15, 1 - 1e-15))
            ssq += w[:, i, j] ** 2
            c += 1
    return out


# ---------------------------------------------------------------------------
# Integration


@dataclass
class Posterior:
    """Retained posterior draws of one sampler run.

    ``draws`` holds the retained chain in step-major order, so
    ``draws.reshape(n_kept_steps, n_walkers, dim)`` recovers the chain.
    ``log_post`` is each draw's unnormalized log posterior, as the sampler
    computed it; ``ess`` is the effective number of draws of each sampled
    coordinate.
    """

    draws: np.ndarray
    log_post: np.ndarray
    ess: np.ndarray
    n_walkers: int


@dataclass
class Evidence(Posterior):
    """``Posterior`` plus the log marginal likelihood from bridge sampling.

    ``half_split`` is the |difference| between the bridge estimates from the
    two halves of the draws swapped.
    """

    log_ml: float
    half_split: float


def _ensemble_mcmc(log_post, init, n_steps, rng, reset_at=()):
    """Ensemble sampler with differential-evolution moves, vectorized.

    Each half of the walkers moves by gamma times the difference of two walkers
    from the other half (ter Braak 2006; emcee's ``DEMove``), with gamma =
    2.38 / sqrt(2 d) and gamma = 1 every tenth step. In the correlated models
    these moves settle several times faster than affine-invariant stretch moves.

    init (W, d) walkers inside the support. Returns chain (n_steps, W, d) and
    log posterior (n_steps, W). At each step in reset_at (warm-up only), walkers
    far below the ensemble median are moved onto randomly chosen walkers from
    the upper half: a walker left on a low plateau (e.g. a variance at ~0) can
    stay there for thousands of steps.
    """
    W, d = init.shape
    x = init.copy()
    lp = log_post(x)
    chain = np.empty((n_steps, W, d))
    lps = np.empty((n_steps, W))
    half = W // 2
    gamma0 = 2.38 / np.sqrt(2 * d)
    for t in range(n_steps):
        if t in reset_at:
            med = np.median(lp)
            low = lp < med - (10 + d)
            if low.any():
                top = np.where(lp >= med)[0]
                pick = rng.choice(top, low.sum())
                sd = x[top].std(0) + 1e-6
                new = x[pick] + 1e-2 * sd * rng.normal(size=(low.sum(), d))
                lp_new = log_post(new)
                ok = np.isfinite(lp_new)  # jitter outside the support: copy exactly
                new[~ok], lp_new[~ok] = x[pick[~ok]], lp[pick[~ok]]
                x[low], lp[low] = new, lp_new
        gamma = 1.0 if t % 10 == 9 else gamma0
        for s in (slice(0, half), slice(half, W)):
            other = x[slice(half, W) if s.start == 0 else slice(0, half)]
            n_s, n_o = x[s].shape[0], other.shape[0]
            i = rng.integers(0, n_o, n_s)
            j = (i + rng.integers(1, n_o, n_s)) % n_o  # a second, different partner
            g = gamma * (1 + 0.1 * rng.normal(size=n_s))
            prop = x[s] + g[:, None] * (other[i] - other[j]) + 1e-5 * rng.normal(size=(n_s, d))
            lp_prop = log_post(prop)
            acc = np.log(rng.random(n_s)) < lp_prop - lp[s]
            xs, lps_s = x[s], lp[s]
            xs[acc], lps_s[acc] = prop[acc], lp_prop[acc]
            x[s], lp[s] = xs, lps_s
        chain[t], lps[t] = x, lp
    return chain, lps


def _bridge(lp_post, lq_post, lp_prop, lq_prop, n1_eff, tol=1e-10, iters=1000):
    """Meng & Wong (1996) optimal bridge estimate of log p(y), iterated on the log scale."""
    l1 = lp_post - lq_post
    l2 = np.where(np.isfinite(lp_prop), lp_prop - lq_prop, -np.inf)
    n2 = len(l2)
    ls1, ls2 = np.log(n1_eff / (n1_eff + n2)), np.log(n2 / (n1_eff + n2))

    def lmean(v):
        return logsumexp(v) - np.log(len(v))

    logr = float(np.median(l1))
    for _ in range(iters):
        num = lmean(l2 - np.logaddexp(ls1 + l2, ls2 + logr))
        den = lmean(-np.logaddexp(ls1 + l1, ls2 + logr))
        new = num - den
        if abs(new - logr) < tol:
            return float(new)
        logr = new
    return float(logr)


def ess_1d(x: np.ndarray) -> float:
    """Effective sample size of a (steps, walkers) trace.

    Geyer's initial positive sequence on the autocorrelation of the walkers
    averaged over walkers.
    """
    T = x.shape[0]
    xc = x - x.mean(0)
    f = np.fft.rfft(xc, n=2 * T, axis=0)
    acf = np.fft.irfft(f * np.conj(f), axis=0)[:T].mean(1)
    if acf[0] <= 0:
        return float(x.size)
    acf /= acf[0]
    tau, k = 1.0, 1
    while k + 1 < T:
        pair = acf[k] + acf[k + 1]
        if pair < 0:
            break
        tau += 2 * pair
        k += 2
    return float(x.size / tau)


def _sample(model, rng, n_walkers, warmup, iterations):
    """Optimizer starts, then the ensemble sampler; returns chain, log posterior, walkers.

    The chain has ``warmup + iterations`` steps; stuck walkers are reset at 1/8,
    1/4, 1/2 and 3/4 of the warm-up.
    """
    d = model.dim
    W = n_walkers or max(4 * d, 24)
    W += W % 2
    lo = np.where(model.is_corr, -CORR_BOUND + 0.01, LOG_VAR_BOUNDS[0] + 0.1)
    hi = np.where(model.is_corr, CORR_BOUND - 0.01, LOG_VAR_BOUNDS[1] - 0.1)

    # Several optimizer starts: on a flat region (a variance at ~0) the gradient
    # vanishes and L-BFGS stops there, far below the real peak. Own
    # forward-difference gradient, kept inside the bounds and evaluated as one
    # batch (SciPy's version rejects points a rounding error past a bound).
    def fg(t):
        t = np.clip(t, lo, hi)
        h = np.where(t + 1e-5 <= hi, 1e-5, -1e-5)
        vals = -model.log_post(np.vstack([t, t + np.diag(h)]))
        if not np.isfinite(vals[0]):
            return 1e300, np.zeros_like(t)
        return vals[0], np.nan_to_num((vals[1:] - vals[0]) / h, posinf=1e10, neginf=-1e10)

    res = min(
        (
            optimize.minimize(
                fg,
                np.where(model.is_corr, 0.0, v),
                jac=True,
                method="L-BFGS-B",
                bounds=list(zip(lo, hi, strict=True)),
            )
            for v in (0.0, np.log(0.01), -8.0)
        ),
        key=lambda r: r.fun,
    )
    init = res.x + 0.1 * rng.normal(size=(W, d))
    init = np.clip(init, lo + 1e-3, hi - 1e-3)
    ok = np.isfinite(model.log_post(init))
    init[~ok] = res.x
    chain, lps = _ensemble_mcmc(
        model.log_post,
        init,
        warmup + iterations,
        rng,
        reset_at=(warmup // 8, warmup // 4, warmup // 2, 3 * warmup // 4),
    )
    return chain, lps, W


def sample_posterior(
    model,
    n_walkers: int | None = None,
    warmup: int = SAMPLER["warmup"],
    iterations: int = SAMPLER["iterations"],
    seed: int = 0,
) -> Posterior:
    """Posterior draws without the marginal likelihood, from the ``iterations`` steps after warm-up.

    The same sampler and random numbers as ``integrate_bridge``, so the same
    seed gives the same draws.
    """
    return _posterior(model, np.random.default_rng(seed), n_walkers, warmup, iterations)


def _posterior(model, rng, n_walkers, warmup, iterations) -> Posterior:
    d = model.dim
    if d == 0:
        return Posterior(np.zeros((1, 0)), model.log_post(np.zeros((1, 0))), np.zeros(0), 1)
    chain, lps, W = _sample(model, rng, n_walkers, warmup, iterations)
    keep = chain[warmup:]
    ess = np.array([ess_1d(keep[..., j]) for j in range(d)])
    return Posterior(keep.reshape(-1, d), lps[warmup:].reshape(-1), ess, W)


def posterior_draws(
    model,
    warmup: int = SAMPLER["warmup"],
    iterations: int = SAMPLER["iterations"],
    seed: int = 0,
) -> np.ndarray:
    """Draws of ``sample_posterior``."""
    return sample_posterior(model, warmup=warmup, iterations=iterations, seed=seed).draws


def posterior_sample(
    model,
    warmup: int = SAMPLER["warmup"],
    iterations: int = SAMPLER["iterations"],
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Draws and effective number of draws of each sampled coordinate of ``sample_posterior``."""
    post = sample_posterior(model, warmup=warmup, iterations=iterations, seed=seed)
    return post.draws, post.ess


def integrate_bridge(
    model,
    n_walkers: int | None = None,
    warmup: int = SAMPLER["warmup"],
    iterations: int = SAMPLER["iterations"],
    n_prop: int = SAMPLER["n_proposals"],
    seed: int = 0,
) -> Evidence:
    """log p(y | M) by ensemble MCMC + bridge sampling (as R's bridgesampling).

    Draws from the posterior over log variances (and atanh correlations), then
    a multivariate normal fitted to the first half of the retained draws is the
    bridge density; the second half and n_prop normal draws give the
    Meng-Wong estimate, and the halves are swapped and averaged.
    """
    d = model.dim
    rng = np.random.default_rng(seed)
    post = _posterior(model, rng, n_walkers, warmup, iterations)
    if d == 0:
        return Evidence(**vars(post), log_ml=float(post.log_post[0]), half_split=0.0)
    draws, ess = post.draws, post.ess
    # split by time (first/second half of retained steps) so halves are nearly independent
    half = (len(draws) // post.n_walkers) // 2 * post.n_walkers
    A, lpA = draws[:half], post.log_post[:half]
    B, lpB = draws[half:], post.log_post[half:]

    def one(fit, use, lp_use):
        mu = fit.mean(0)
        cov = np.cov(fit.T).reshape(d, d) + 1e-9 * np.eye(d)
        Lc = np.linalg.cholesky(cov)
        logdet = 2 * np.log(np.diag(Lc)).sum()

        def lq(x):
            z = np.linalg.solve(Lc, (x - mu).T)
            return -0.5 * (z**2).sum(0) - 0.5 * d * np.log(2 * np.pi) - 0.5 * logdet

        prop = mu + rng.normal(size=(n_prop, d)) @ Lc.T
        lp_prop = np.concatenate(
            [model.log_post(c) for c in np.array_split(prop, max(1, n_prop // 2000))]
        )
        n1 = len(use) * ess.min() / len(draws)
        return _bridge(lp_use, lq(use), lp_prop, lq(prop), n1)

    est1 = one(A, B, lpB)
    est2 = one(B, A, lpA)
    log_ml, half_split = float(0.5 * (est1 + est2)), float(abs(est1 - est2))
    return Evidence(**vars(post), log_ml=log_ml, half_split=half_split)


def nested_log_bf(full: Model, draws: np.ndarray, reduced, lq1: np.ndarray | None = None) -> float:
    """log p(y | reduced) - log p(y | full) from posterior draws of the full model."""
    return float(np.mean(nested_log_bf_halves(full, draws, reduced, lq1)))


def nested_log_bf_halves(
    full: Model, draws: np.ndarray, reduced, lq1: np.ndarray | None = None
) -> tuple[float, float]:
    """The two half-sample estimates whose mean is ``nested_log_bf``.

    Identity (Meng & Wong 1996; Gelman & Meng 1998; Chen & Shao 1997):
    c0/c1 = E_1[q0/q1], with q1 the full unnormalized posterior and
    q0(phi, psi) = reduced unnormalized posterior on its own parameters phi
    (a subset of the full ones, matched by name) times a normalized density
    w(psi) on the dropped coordinates, so q0 integrates to p(y | reduced).
    w is a normal fitted to the dropped coordinates of half the draws; the
    other half estimates, then the halves swap.
    """
    idx = [full.names.index(nm) for nm in reduced.names]
    dropped = [j for j in range(full.dim) if j not in idx]
    chunks = np.array_split(np.arange(len(draws)), max(1, len(draws) // 2000))
    if lq1 is None:
        lq1 = np.concatenate([full.log_post(draws[c]) for c in chunks])
    lq0 = np.concatenate([reduced.log_post(draws[c][:, idx]) for c in chunks])
    half = len(draws) // 2
    parts = (np.arange(half), np.arange(half, len(draws)))
    ests = []
    for fit, use in (parts, parts[::-1]):
        if dropped:
            psi = draws[fit][:, dropped]
            cov = np.atleast_2d(np.cov(psi.T)) + 1e-9 * np.eye(len(dropped))
            lw = multivariate_normal(psi.mean(0), cov).logpdf(draws[use][:, dropped])
        else:
            lw = 0.0
        lr = lq0[use] + lw - lq1[use]
        ests.append(float(logsumexp(lr) - np.log(len(lr))))
    return ests[0], ests[1]


# ---------------------------------------------------------------------------
# Posterior summaries (equal-weight draws)


def _pattern_draws(model: Model, draws: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """One draw of the whitened population slope patterns per hyperparameter draw.

    Returns (u, mom): u (n, n_slope, p) with u_k = Sigma^-1/2 beta_k, using
    Sigma^-1 = E[Sigma^-1 | y, theta] = n_eff Q^-1, and the solve() moments.
    """
    mom = model.solve(draws, moments=True)
    ns = model.n_slope
    L = np.linalg.cholesky(mom["quad"] / model.stats.n_eff)
    mu = mom["mu_pop"][:, :ns]
    muw = np.linalg.solve(L[:, None], mu[..., None])[..., 0]
    Lv = np.linalg.cholesky(mom["var_pop"][:, :ns, :ns])
    return muw + Lv @ rng.normal(size=muw.shape), mom


def pattern_similarity(model: Model, draws: np.ndarray, seed: int = 0):
    """Draws of the population similarity of every pair of slope patterns.

    Cosine in the noise-covariance metric, beta_j' Sigma^-1 beta_k / (|beta_j| |beta_k|),
    of one draw of the population patterns per hyperparameter draw. Returns
    {(j, k): draws}.
    """
    u, _ = _pattern_draws(model, draws, np.random.default_rng(seed))
    slopes = [int(k) for k in model.a[: model.n_slope]]
    norm = np.einsum("nkp,nkp->nk", u, u)
    out = {}
    for a in range(len(slopes)):
        for b in range(a + 1, len(slopes)):
            dot = np.einsum("np,np->n", u[:, a], u[:, b])
            out[(slopes[a], slopes[b])] = dot / np.sqrt(norm[:, a] * norm[:, b])
    return out


def within_similarity(
    model: Model, draws: np.ndarray, pair, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Draws of within-person similarity of two slopes and of their deviation correlation.

    A person's pattern is population + deviation, deviations ~ MN(0, H, Sigma).
    With one draw u of the whitened population patterns per hyperparameter draw,
    the expected noise-metric inner products over persons are
        u_j' u_k + p H_jk,
    and similarity = inner_jk / sqrt(inner_jj inner_kk). Needs correlated
    deviations (``corr_sub``) and a subject term for both slopes.
    """
    u, _ = _pattern_draws(model, draws, np.random.default_rng(seed))
    ia = [list(model.a).index(k) for k in pair]
    ib = [list(model.b).index(k) for k in pair]
    ua = u[:, ia]
    inner = np.einsum("nip,njp->nij", ua, ua)
    dsub = np.exp(draws)[:, model.bh][:, ib]
    H = np.einsum("ni,nj->nij", np.sqrt(dsub), np.sqrt(dsub))
    ws = model.corr_chol(draws)
    R = np.einsum("nik,njk->nij", ws, ws)[:, ib][:, :, ib]
    inner = inner + model.p * H * R
    sim = inner[:, 0, 1] / np.sqrt(inner[:, 0, 0] * inner[:, 1, 1])
    return sim, R[:, 0, 1]


def variance_explained(
    model: Model, draws: np.ndarray, code_cov: np.ndarray, rng
) -> dict[str, np.ndarray]:
    """Draws of R² (noise metric) of the population and individual slope patterns.

    Per hyperparameter draw, one draw of Sigma^-1 ~ Wishart(Q^-1, n_eff) and of the
    population rows given it; Gram matrices are inner products in the metric
    Sigma^-1, so the residual variance of a person is p. Subject deviations enter
    through their expectation over persons, E[d_i' Sigma^-1 d_j] = p H_ij (as in
    ``within_similarity``). With ``code_cov`` (S, m, m) = A_s / n_s, subject s's
    explained variance of a set of columns is sum_ij G_ij C_s,ij. Component k's
    unique part is G_kk / (C_s^-1)_kk: the drop in explained variance when k is
    removed and the other columns take over what they can (exact in least
    squares). Its marginal part is (C_s G C_s)_kk / C_s,kk: what code k explains
    by itself, the slopes' signal projected on code k alone. The denominator
    is everything the person's pattern explains, slopes and condition
    columns, plus p. Values are averaged over subjects.

    Returns {"population": (n, 2K + 1), "individual": (n, 2K + 1)}, columns total
    R² of the slopes, then the unique R² of each slope, then the marginal R² of
    each slope. Without subject terms both
    levels are the same.
    """
    K, p, m = model.stats.K, model.p, model.m
    n_eff = model.stats.n_eff
    mom = model.solve(draws, moments=True)
    n = len(draws)
    # Bartlett: Sigma^-1 = M M', M = chol(Q^-1) T. Then u = beta M has
    # u u' = beta Sigma^-1 beta', and the row noise of beta becomes white.
    Lq = np.linalg.cholesky(np.linalg.inv(mom["quad"]))
    T = np.tril(rng.normal(size=(n, p, p)), -1)
    T[:, np.arange(p), np.arange(p)] = np.sqrt(rng.chisquare(n_eff - np.arange(p), size=(n, p)))
    M = Lq @ T
    Lv = np.linalg.cholesky(mom["var_pop"])
    u = mom["mu_pop"] @ M + Lv @ rng.normal(size=mom["mu_pop"].shape)
    G = np.zeros((n, m, m))
    G[:, model.a[:, None], model.a[None]] = u @ u.transpose(0, 2, 1)
    Gi = G.copy()
    if len(model.b):
        sd = np.sqrt(np.exp(draws[:, model.bh]))
        R = np.broadcast_to(np.eye(len(model.b)), (n, len(model.b), len(model.b))).copy()
        if len(model.cs_idx):
            ws = model.corr_chol(draws)
            ms = model.n_sub_slope
            R[:, :ms, :ms] = ws @ ws.transpose(0, 2, 1)
        Gi[:, model.b[:, None], model.b[None]] += p * sd[:, :, None] * sd[:, None, :] * R
    C = np.asarray(code_cov)
    c_unique = 1 / np.diagonal(np.linalg.inv(C), axis1=1, axis2=2)[:, :K]  # (S, K)
    Ck = C[:, :K, :K]
    c_var = np.diagonal(Ck, axis1=1, axis2=2)  # (S, K)
    total = np.einsum("nij,sij->ns", Gi, C) + p
    out = {}
    for level, Gl in (("population", G), ("individual", Gi)):
        Gk = Gl[:, :K, :K]
        slopes = np.einsum("nij,sij->ns", Gk, Ck)
        unique = np.diagonal(Gl, axis1=1, axis2=2)[:, None, :K] * c_unique[None]
        marginal = np.einsum("ski,nij,skj->nsk", Ck, Gk, Ck) / c_var[None]
        out[level] = np.column_stack(
            [
                (slopes / total).mean(1),
                (unique / total[..., None]).mean(1),
                (marginal / total[..., None]).mean(1),
            ]
        )
    return out


# ---------------------------------------------------------------------------
# Design and noise scaling


def residual_basis(codes: np.ndarray) -> np.ndarray:
    """Condition basis orthogonal to the theory (C x (C - K - 1)).

    Orthogonal complement of [1, codes] over conditions, every condition
    weighted equally, scaled so that the mean over conditions of each squared
    column is 1. Built from the full theory and fixed across model comparisons.
    """
    C = codes.shape[0]
    A = np.column_stack([np.ones(C), codes])
    q, _ = np.linalg.qr(A, mode="complete")
    return q[:, A.shape[1] :] * np.sqrt(C)


def normalize(A, B, Cs, n, iters: int = 20):
    """Scalar per-subject noise normalization for one time bin.

    A (S,m,m), B (S,m,p), Cs (S,p,p). Returns normalized B, Cs and sigma_s.
    sigma_s^2 = tr(Sigma_pool^-1 R_s) / (p df_s) with R_s the residual SSCP of
    the subject's own unregularized fit; sigma_s has geometric mean 1.
    """
    S, m, p = B.shape
    R = Cs - np.einsum("smp,smq->spq", B, np.linalg.pinv(A) @ B)
    df = np.asarray(n) - 1 - np.array([np.linalg.matrix_rank(a) for a in A])
    sig2 = np.ones(S)
    if S > 1:
        for _ in range(iters):
            pool = np.einsum("s,spq->pq", 1 / sig2, R) / df.sum()
            pinv = np.linalg.inv(pool)
            sig2 = np.einsum("pq,sqp->s", pinv, R) / (p * df)
            sig2 /= np.exp(np.mean(np.log(sig2)))  # geometric mean 1
    s = np.sqrt(sig2)
    return B / s[:, None, None], Cs / sig2[:, None, None], s


def pooled_noise_sd(A, B, Cs, n) -> float:
    """Pooled residual noise SD (RMS over channels) of the subjects' own fits."""
    R = Cs - np.einsum("smp,smq->spq", B, np.linalg.pinv(A) @ B)
    df = (np.asarray(n) - 1 - np.array([np.linalg.matrix_rank(a) for a in A])).sum()
    return float(np.sqrt(np.trace(R.sum(0) / df) / B.shape[2]))
