"""Exactness checks of the Bayesian slope engine against closed forms and grids."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.special import logsumexp

from mveeg.encoding._engine import (
    BinStats,
    FixedCorr,
    Model,
    ModelSpec,
    _logdet_pd,
    integrate_bridge,
    lkj_betas,
    nested_log_bf,
    permute_draws,
    permuted_order,
    permuted_spec,
    permuted_stats,
    posterior_draws,
    residual_basis,
    sample_posterior,
    variance_explained,
    within_similarity,
)
from mveeg.encoding._engine import pattern_similarity as population_similarity


def _stats(Ys, Ls, K):
    Ys = [y - y.mean(0) for y in Ys]
    Ls = [x - x.mean(0) for x in Ls]
    A = np.stack([x.T @ x for x in Ls])
    B = np.stack([x.T @ y for x, y in zip(Ls, Ys, strict=True)])
    C = sum(y.T @ y for y in Ys)
    return BinStats(A, B, C, sum(len(y) - 1 for y in Ys), K), Ys, Ls


def _covariance(model, Ls, var, H=None, G=None):
    """Dense N x N trial covariance (in noise units) implied by the variances."""
    ns = len(Ls[0])
    V = np.eye(len(Ls) * ns)
    U_pop = np.vstack(Ls)[:, model.a]
    G = np.diag(var[model.ah]) if G is None else G
    V += U_pop @ G @ U_pop.T
    H = np.diag(var[model.bh]) if H is None else H
    for s, x in enumerate(Ls):
        block = slice(s * ns, (s + 1) * ns)
        Ub = x[:, model.b]
        V[block, block] += Ub @ H @ Ub.T
    return V


def _dense(model, Ls, Ys, var, H=None, G=None):
    """log p(y | theta) from the dense N x N covariance."""
    V = _covariance(model, Ls, var, H, G)
    N = len(V)
    Y = np.vstack(Ys)
    n_eff = N - len(Ls)
    p = Y.shape[1]
    return (
        model.const
        - p / 2 * np.linalg.slogdet(V)[1]
        - n_eff / 2 * np.linalg.slogdet(Y.T @ np.linalg.solve(V, Y))[1]
    )


def _grid_ml(model, axes):
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(axes))
    lp = np.concatenate(
        [model.log_post(c) for c in np.array_split(grid, max(1, len(grid) // 20000))]
    )
    return logsumexp(lp) + sum(np.log(a[1] - a[0]) for a in axes)


def test_log_determinant_by_cholesky():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(6, 200, 40))
    a = z.transpose(0, 2, 1) @ z
    assert np.allclose(_logdet_pd(a), np.log(np.linalg.eigvalsh(a)).sum(-1), rtol=0, atol=1e-9)
    a[2] = -a[2]  # not positive definite: NaN for that matrix only
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = _logdet_pd(a)
    assert np.isnan(out[2]) and np.isfinite(np.delete(out, 2)).all()


def test_univariate_bayes_factor_matches_zellner_closed_form():
    rng = np.random.default_rng(1)
    n = 40
    x = rng.normal(size=n)
    y = 0.4 * x + rng.normal(size=n)
    s = np.sqrt(np.mean((x - x.mean()) ** 2))
    st, _, _ = _stats([y[:, None]], [(x / s)[:, None]], 1)
    g = 0.3
    m1 = Model(st, ModelSpec((True,), (False,), False, False))
    m0 = Model(st, ModelSpec((False,), (False,), False, False))
    ours = m1.solve(np.array([[np.log(g)]]))[0] - m0.solve(np.zeros((1, 0)))[0]
    xc, yc = x - x.mean(), y - y.mean()
    r2 = (xc @ yc) ** 2 / (xc @ xc * (yc @ yc))
    gz = n * g
    ref = (n - 2) / 2 * np.log1p(gz) - (n - 1) / 2 * np.log1p(gz * (1 - r2))
    assert ours == pytest.approx(ref, abs=1e-9)


def test_hierarchical_likelihood_matches_dense_covariance():
    rng = np.random.default_rng(2)
    S, ns, p, K, Cr = 3, 9, 2, 2, 2
    st, Ys, Ls = _stats(
        [rng.normal(size=(ns, p)) for _ in range(S)],
        [rng.normal(size=(ns, K + Cr)) for _ in range(S)],
        K,
    )
    model = Model(st, ModelSpec((True, False), (True, True)))
    theta = rng.normal(size=model.dim) - 1
    assert model.solve(theta[None])[0] == pytest.approx(
        _dense(model, Ls, Ys, np.exp(theta)), abs=1e-8
    )


def test_sigma_integral_matches_numerical_integration():
    rng = np.random.default_rng(3)
    S, ns, K, Cr = 3, 9, 2, 2
    st, Ys, Ls = _stats(
        [rng.normal(size=(ns, 1)) for _ in range(S)],
        [rng.normal(size=(ns, K + Cr)) for _ in range(S)],
        K,
    )
    model = Model(st, ModelSpec((True, False), (True, True)))
    theta = rng.normal(size=model.dim) - 1
    ours = model.solve(theta[None])[0]
    V = _covariance(model, Ls, np.exp(theta))
    N = S * ns
    # Restrict to the within-subject centered subspace with an orthonormal basis.
    bases = []
    for _ in range(S):
        q, _ = np.linalg.qr(np.column_stack([np.ones(ns), rng.normal(size=(ns, ns - 1))]))
        bases.append(q[:, 1:])
    H = block_diag(*bases)
    n_eff = N - S
    Vr = H.T @ V @ H
    yr = H.T @ np.vstack(Ys)[:, 0]
    logdet = np.linalg.slogdet(Vr)[1]
    quad = yr @ np.linalg.solve(Vr, yr)
    peak = np.log(quad / n_eff)
    grid = np.linspace(peak - 5, peak + 5, 20001)
    log_f = -n_eff / 2 * np.log(2 * np.pi) - n_eff / 2 * grid - logdet / 2 - quad / 2 / np.exp(grid)
    assert ours == pytest.approx(logsumexp(log_f) + np.log(grid[1] - grid[0]), abs=1e-6)


def test_correlated_deviations_match_dense_covariance():
    rng = np.random.default_rng(4)
    S, ns, p, K, Cr = 3, 10, 2, 3, 2
    st, Ys, Ls = _stats(
        [rng.normal(size=(ns, p)) for _ in range(S)],
        [rng.normal(size=(ns, K + Cr)) for _ in range(S)],
        K,
    )
    model = Model(st, ModelSpec((True, False, True), (True, True, True), corr_sub=True))
    theta = rng.normal(size=model.dim) - 1
    theta[model.cs_idx] = [0.7, -0.4, 0.2]
    var = np.exp(theta)
    w = model.corr_chol(theta[None])[0]
    sd = np.sqrt(var[model.bh])
    H = np.diag(sd**2)
    H[:3, :3] = np.diag(sd[:3]) @ (w @ w.T) @ np.diag(sd[:3])
    assert model.solve(theta[None])[0] == pytest.approx(_dense(model, Ls, Ys, var, H), abs=1e-8)


def test_population_correlation_matches_dense_covariance():
    rng = np.random.default_rng(12)
    S, ns, p, K, Cr = 3, 10, 2, 3, 2
    st, Ys, Ls = _stats(
        [rng.normal(size=(ns, p)) for _ in range(S)],
        [rng.normal(size=(ns, K + Cr)) for _ in range(S)],
        K,
    )
    spec = ModelSpec((True,) * 3, (True, False, True), corr_sub=True, corr_pop=True)
    model = Model(st, spec)
    theta = rng.normal(size=model.dim) - 1
    theta[model.cs_idx] = [0.5]
    theta[model.ps_idx] = [-0.6, 0.3, 0.8]
    var = np.exp(theta)
    w = model.pop_corr_chol(theta[None])[0]
    sd = np.sqrt(var[model.ah])
    G = np.diag(sd**2)
    G[:3, :3] = np.diag(sd[:3]) @ (w @ w.T) @ np.diag(sd[:3])
    ws = model.corr_chol(theta[None])[0]
    sd = np.sqrt(var[model.bh])
    H = np.diag(sd**2)
    H[:2, :2] = np.diag(sd[:2]) @ (ws @ ws.T) @ np.diag(sd[:2])
    assert model.solve(theta[None])[0] == pytest.approx(_dense(model, Ls, Ys, var, H, G), abs=1e-8)
    # Zero partial correlations give the model with independent population patterns.
    theta[model.ps_idx] = 0
    independent = Model(st, ModelSpec((True,) * 3, (True, False, True), corr_sub=True))
    assert model.solve(theta[None])[0] == pytest.approx(
        independent.solve(np.delete(theta, model.ps_idx)[None])[0], abs=1e-10
    )


def _absent_random_slope(seed):
    rng = np.random.default_rng(seed)
    S, ns, p = 8, 60, 6
    beta = rng.normal(size=p) * 0.3
    Ls = [rng.normal(size=(ns, 1)) for _ in range(S)]
    Ys = [x @ beta[None] + rng.normal(size=(ns, p)) for x in Ls]
    return _stats(Ys, Ls, 1)[0]


def test_bridge_matches_grid_with_absent_random_slope():
    # Long-tailed posterior: the random-slope variance has no signal.
    st = _absent_random_slope(5)
    model = Model(st, ModelSpec((True,), (True,), r_slope=0.1, r_random=0.1))
    grid = np.linspace(-34.9, 5.9, 800)
    ref = _grid_ml(model, [grid, grid])
    assert integrate_bridge(model, seed=1).log_ml == pytest.approx(ref, abs=0.1)


def test_bridge_matches_grid_with_correlation_at_boundary():
    rng = np.random.default_rng(6)
    S, ns, p = 6, 80, 6
    Ls = [rng.normal(size=(ns, 2)) for _ in range(S)]
    devs = [rng.normal(size=p) * 0.4 for _ in range(S)]
    Ys = [x @ np.stack([d, -d]) + rng.normal(size=(ns, p)) for x, d in zip(Ls, devs, strict=True)]
    st = _stats(Ys, Ls, 2)[0]
    model = Model(st, ModelSpec((False, False), (True, True), corr_sub=True, r_random=0.2))
    gv = np.linspace(-12, 4, 120)
    gz = np.linspace(-3.99, 3.99, 160)
    ref = _grid_ml(model, [gv, gv, gz])
    assert integrate_bridge(model, seed=2).log_ml == pytest.approx(ref, abs=0.15)


def test_draws_bayes_factor_matches_grid():
    st = _absent_random_slope(7)
    spec = dict(r_slope=0.1, r_random=0.1)
    full = Model(st, ModelSpec((True,), (True,), **spec))
    reduced = Model(st, ModelSpec((True,), (False,), **spec))
    grid = np.linspace(-34.9, 5.9, 800)
    ref = _grid_ml(reduced, [grid]) - _grid_ml(full, [grid, grid])
    draws = integrate_bridge(full, seed=3).draws
    assert nested_log_bf(full, draws, reduced) == pytest.approx(ref, abs=0.15)


@pytest.mark.parametrize("eta", [0.5, 1.0, 3.0])
def test_lkj_partial_correlations_give_lkj_density(eta):
    """Density over correlation matrices is proportional to det(R)^(eta - 1)."""
    rng = np.random.default_rng(8)
    st = BinStats(np.eye(3)[None], np.zeros((1, 3, 2)), np.eye(2), 10, 3)
    model = Model(
        st, ModelSpec((False,) * 3, (True,) * 3, False, False, corr_sub=True, lkj_eta=eta)
    )
    assert list(model.corr_beta) == lkj_betas(3, eta)

    def corr(z):
        th = np.zeros((1, model.dim))
        th[0, model.cs_idx] = np.arctanh(z)
        w = model.corr_chol(th)[0]
        r = w @ w.T
        return np.array([r[1, 0], r[2, 0], r[2, 1]])

    values = []
    for _ in range(6):
        z = rng.uniform(-0.8, 0.8, size=3)
        th = np.zeros((1, model.dim))
        th[0, model.cs_idx] = np.arctanh(z)
        # Prior over atanh z, back to z, then to R with a numerical Jacobian.
        log_pz = (model.log_prior(th) - model._log_prior_var(th[:, model.var_idx]))[0]
        log_pz -= np.log1p(-(z**2)).sum()
        h = 1e-6
        jac = np.column_stack([(corr(z + h * e) - corr(z - h * e)) / (2 * h) for e in np.eye(3)])
        log_pr = log_pz - np.log(abs(np.linalg.det(jac)))
        w = model.corr_chol(th)[0]
        values.append(log_pr - (eta - 1) * np.log(np.linalg.det(w @ w.T)))
    assert np.ptp(values) < 1e-6


def test_fixed_correlation_with_two_slopes_is_the_independent_model():
    rng = np.random.default_rng(9)
    st, _, _ = _stats(
        [rng.normal(size=(12, 3)) for _ in range(4)],
        [rng.normal(size=(12, 4)) for _ in range(4)],
        2,
    )
    correlated = Model(st, ModelSpec((True, True), (True, True), corr_sub=True))
    independent = Model(st, ModelSpec((True, True), (True, True)))
    fixed = FixedCorr(correlated, "y10")
    theta = rng.normal(size=(5, independent.dim)) - 1
    np.testing.assert_allclose(fixed.log_post(theta), independent.log_post(theta), atol=1e-9)


def test_reordered_model_is_the_same_model():
    rng = np.random.default_rng(10)
    st, _, _ = _stats(
        [rng.normal(size=(12, 3)) for _ in range(4)],
        [rng.normal(size=(12, 5)) for _ in range(4)],
        3,
    )
    spec = ModelSpec((True,) * 3, (True,) * 3, corr_sub=True, lkj_eta=2.0)
    full = Model(st, spec)
    order = [1, 2, 0]
    perm = Model(permuted_stats(st, order), spec)
    theta = rng.normal(size=(5, full.dim)) - 1
    theta[:, full.cs_idx] = rng.uniform(-1, 1, size=(5, 3))
    # The likelihood is unchanged; the LKJ prior over R is order-invariant
    # (test_lkj_partial_correlations_give_lkj_density), but the densities over
    # the two sets of partial correlations differ by their Jacobian.
    np.testing.assert_allclose(
        perm.solve(permute_draws(full, perm, theta, order)), full.solve(theta), atol=1e-8
    )


def test_reordering_with_subject_deviations_on_a_subset_of_slopes():
    rng = np.random.default_rng(11)
    st, _, _ = _stats(
        [rng.normal(size=(12, 3)) for _ in range(4)],
        [rng.normal(size=(12, 6)) for _ in range(4)],
        4,
    )
    spec = ModelSpec((True,) * 4, (True, False, True, True), corr_sub=True, corr_pop=True)
    full = Model(st, spec)
    order = permuted_order(4, 2, 3)
    perm = Model(permuted_stats(st, order), permuted_spec(spec, order))
    theta = rng.normal(size=(5, full.dim)) - 1
    theta[:, full.cs_idx] = rng.uniform(-1, 1, size=(5, 3))
    theta[:, full.ps_idx] = rng.uniform(-1, 1, size=(5, 6))
    mapped = permute_draws(full, perm, theta, order)
    np.testing.assert_allclose(perm.solve(mapped), full.solve(theta), atol=1e-8)
    # With the pair first, "y10" and "z10" are the plain correlations of slopes 2 and 3.
    w = full.corr_chol(theta)
    r23 = (w @ w.transpose(0, 2, 1))[:, 1, 2]
    np.testing.assert_allclose(np.tanh(mapped[:, perm.names.index("y10")]), r23, atol=1e-10)
    w = full.pop_corr_chol(theta)
    r23 = (w @ w.transpose(0, 2, 1))[:, 2, 3]
    np.testing.assert_allclose(np.tanh(mapped[:, perm.names.index("z10")]), r23, atol=1e-10)


def _two_codes(seed, S, d, c, rho, n=500, p=28, r=0.5, dev=0.7):
    """Statistics of S subjects with two correlated codes in white noise.

    Population patterns of noise-metric size d and cosine c; subject deviations
    of size dev * d with correlation rho.
    """
    rng = np.random.default_rng(seed)
    basis = np.linalg.qr(rng.normal(size=(p, 2)))[0].T
    pop = d * np.stack([basis[0], c * basis[0] + np.sqrt(1 - c**2) * basis[1]])
    Lh = dev * d / np.sqrt(p) * np.linalg.cholesky([[1, rho], [rho, 1]])
    Ys, Ls = [], []
    for _ in range(S):
        x = rng.multivariate_normal([0, 0], [[1, r], [r, 1]], size=n)
        x = (x - x.mean(0)) / x.std(0)
        Ys.append(x @ (pop + Lh @ rng.normal(size=(2, p))) + rng.normal(size=(n, p)))
        Ls.append(x)
    return _stats(Ys, Ls, 2)[0]


def _similarity_intervals(st, corr_pop):
    spec = ModelSpec((True, True), (True, True), False, False, corr_sub=True, corr_pop=corr_pop)
    model = Model(st, spec)
    draws = posterior_draws(model, seed=1)[::10]
    pop = population_similarity(model, draws, seed=2)[(0, 1)]
    within, _ = within_similarity(model, draws, (0, 1), seed=3)
    return np.percentile(pop, [2.5, 97.5]), np.percentile(within, [2.5, 97.5])


def test_population_similarity_covers_truth_with_three_subjects():
    # Weak overlapping patterns: independent pattern priors pull the cosine to 0
    # (prior SD 1 / sqrt(p)); the LKJ population correlation removes that pull.
    st = _two_codes(1, S=3, d=0.2, c=-0.6, rho=0.0)
    (lo, hi), _ = _similarity_intervals(st, corr_pop=True)
    assert lo < -0.6 < hi
    (lo, _hi), _ = _similarity_intervals(st, corr_pop=False)
    assert lo > -0.6


def test_within_person_similarity_covers_truth_with_strong_signal():
    st = _two_codes(0, S=5, d=0.8, c=-0.4, rho=-0.5)
    truth = (-0.4 + 0.7**2 * -0.5) / (1 + 0.7**2)
    (lo, hi), (wlo, whi) = _similarity_intervals(st, corr_pop=True)
    assert lo < -0.4 < hi
    assert wlo < truth < whi


def test_population_correlation_bayes_factor_draws_match_bridge():
    st = _two_codes(2, S=5, d=0.8, c=-0.8, rho=0.0)  # log BF about 8
    spec = ModelSpec((True, True), (True, True), False, False, corr_sub=True, corr_pop=True)
    full = Model(st, spec)
    reduced = FixedCorr(full, "z10")
    ev = integrate_bridge(full, seed=1)
    bridge = ev.log_ml - integrate_bridge(reduced, seed=2).log_ml
    draws = -nested_log_bf(full, ev.draws[:: max(1, len(ev.draws) // 8000)], reduced)
    assert draws == pytest.approx(bridge, abs=0.3)


def test_population_correlation_bayes_factor_of_a_reordered_pair_matches_bridge():
    # Three codes; codes 1 and 2 have overlapping population patterns, so testing
    # that pair reorders the slopes and maps the draws to the new C-vine.
    rng = np.random.default_rng(4)
    S, n, p = 5, 300, 16
    basis = np.linalg.qr(rng.normal(size=(p, 3)))[0].T
    pop = 0.8 * np.stack([basis[0], basis[1], -0.7 * basis[1] + np.sqrt(1 - 0.49) * basis[2]])
    Ys, Ls = [], []
    for _ in range(S):
        x = rng.normal(size=(n, 3))
        x = (x - x.mean(0)) / x.std(0)
        dev = 0.5 / np.sqrt(p) * rng.normal(size=(3, p))
        Ys.append(x @ (pop + dev) + rng.normal(size=(n, p)))
        Ls.append(x)
    st = _stats(Ys, Ls, 3)[0]
    spec = ModelSpec((True,) * 3, (True,) * 3, False, False, corr_sub=True, corr_pop=True)
    full = Model(st, spec)
    ev = integrate_bridge(full, seed=1)
    draws = ev.draws[:: max(1, len(ev.draws) // 8000)]
    for (a, b), sign in (((1, 2), 1), ((0, 2), -1)):
        order = permuted_order(3, a, b)
        perm = Model(permuted_stats(st, order), permuted_spec(spec, order))
        reduced = FixedCorr(perm, "z10")
        bridge = ev.log_ml - integrate_bridge(reduced, seed=2).log_ml
        dp = permute_draws(full, perm, draws, order)
        assert np.isfinite(perm.log_post(dp)).all()
        assert -nested_log_bf(perm, dp, reduced) == pytest.approx(bridge, abs=0.3)
        assert sign * bridge > 0


def test_residual_basis_is_orthogonal_to_theory_with_equal_condition_weights():
    codes = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [2, 1.0]])
    basis = residual_basis(codes)
    assert basis.shape == (5, 2)
    np.testing.assert_allclose(np.column_stack([np.ones(5), codes]).T @ basis, 0, atol=1e-12)
    np.testing.assert_allclose(basis.T @ basis / 5, np.eye(2), atol=1e-12)


def test_variance_explained_matches_truth_with_correlated_codes():
    """R² of a well-measured subject: total, unique and marginal R² against the true values."""
    rng = np.random.default_rng(4)
    n, p = 3000, 8
    X = rng.normal(size=(n, 2)) @ np.linalg.cholesky([[1, 0.7], [0.7, 1]]).T
    M = rng.normal(size=(p, p))
    Sigma = M @ M.T / p + np.eye(p)
    beta = rng.normal(size=(2, p)) * [[0.4], [0.25]]
    Y = X @ beta + rng.normal(size=(n, p)) @ np.linalg.cholesky(Sigma).T
    st, _, Ls = _stats([Y], [X], 2)
    model = Model(st, ModelSpec(pop_slopes=(True, True), sub_slopes=(False, False)))
    draws = posterior_draws(model, seed=1)[::10]
    C = st.A / n
    r2 = variance_explained(model, draws, C, np.random.default_rng(2))
    G = beta @ np.linalg.solve(Sigma, beta.T)
    total = np.sum(G * C[0]) + p
    truth = [
        np.sum(G * C[0]),
        *(np.diag(G) / np.diag(np.linalg.inv(C[0]))),
        *(np.diag(C[0] @ G @ C[0]) / np.diag(C[0])),
    ]
    assert r2["population"].mean(0) == pytest.approx(np.array(truth) / total, rel=0.1)
    # Without subject terms the individual level is the population level.
    assert np.array_equal(r2["individual"], r2["population"])


def test_variance_explained_separates_population_and_individual_patterns():
    """No shared pattern but clear deviations: population R² near 0, individual R² at truth."""
    rng = np.random.default_rng(6)
    S, n, p, h = 15, 400, 8, 0.05
    M = rng.normal(size=(p, p))
    Lsig = np.linalg.cholesky(M @ M.T / p + np.eye(p))
    Ys, Xs = [], []
    for _ in range(S):
        x = rng.normal(size=(n, 1))
        dev = np.sqrt(h) * rng.normal(size=(1, p)) @ Lsig.T  # deviations shaped like the noise
        Ys.append(x @ dev + rng.normal(size=(n, p)) @ Lsig.T)
        Xs.append(x)
    st, _, _ = _stats(Ys, Xs, 1)
    model = Model(st, ModelSpec(pop_slopes=(True,), sub_slopes=(True,)))
    draws = posterior_draws(model, seed=3)[::10]
    C = st.A / n
    r2 = variance_explained(model, draws, C, np.random.default_rng(4))
    truth = np.mean(h * p * C[:, 0, 0] / (h * p * C[:, 0, 0] + p))
    lo, hi = np.percentile(r2["individual"][:, 0], [2.5, 97.5])
    assert lo < truth < hi
    assert r2["population"][:, 0].mean() < 0.1 * truth
    # One component: its unique and marginal R² are the total.
    assert np.allclose(r2["individual"][:, 1], r2["individual"][:, 0])
    assert np.allclose(r2["individual"][:, 2], r2["individual"][:, 0])


def test_saved_log_posterior_equals_recomputation():
    # BFs from draws reuse the sampler's log posterior instead of evaluating it again.
    st = _two_codes(1, S=3, d=0.5, c=0.0, rho=0.3)
    spec = ModelSpec((True, True), (True, True), False, False, corr_sub=True, corr_pop=True)
    model = Model(st, spec)
    ev = integrate_bridge(model, warmup=100, iterations=150, seed=1)
    np.testing.assert_array_equal(ev.log_post, model.log_post(ev.draws))
    post = sample_posterior(model, warmup=100, iterations=150, seed=1)
    assert len(post.draws) == 150 * post.n_walkers  # only the steps after warm-up are kept
    np.testing.assert_array_equal(post.log_post, model.log_post(post.draws))
    # Sampling without the bridge step gives the same draws as integrate_bridge.
    np.testing.assert_array_equal(post.draws, ev.draws)
    np.testing.assert_array_equal(post.ess, ev.ess)
