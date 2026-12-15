"""Encoding pipeline: formula grammar, priors, pattern fits, expression, and DuckDB contract."""

from __future__ import annotations

import json
import warnings
from dataclasses import replace

import duckdb
import mne
import numpy as np
import pandas as pd
import pytest

import mveeg.encoding._hypotheses as encoding_hypotheses
import mveeg.encoding._pipeline as encoding_pipeline
import mveeg.encoding._slopes as encoding_slopes
from mveeg._dataset.store import DatasetBuilder
from mveeg._results.store import subject_state, table_exists
from mveeg.encoding import EncodingPipeline, constant, init_pipeline, lkj, lognormal
from mveeg.encoding._engine import (
    BinStats,
    Model,
    nested_log_bf,
    normalize,
    pooled_noise_sd,
    posterior_draws,
    residual_basis,
)
from mveeg.encoding._expression import (
    assign_folds,
    expression_filters,
    fold_patterns,
    score_subject,
)
from mveeg.encoding._hypotheses import contrast_weights, fit_contrast, parse_hypothesis
from mveeg.encoding._pipeline import _prior_config, _warn_correlation_bfs, _warn_many_components
from mveeg.encoding._prepare import build_design, parse_formula
from mveeg.encoding._priors import LKJ, Constant, LogNormal, resolve_priors
from mveeg.encoding._slopes import (
    FitSettings,
    _full_spec,
    _without,
    bin_seed,
    design_transform,
    fit_bin,
    subject_statistics,
)
from mveeg.encoding._storage import RESULT_COLUMNS, SUBJECT_TABLES, priors_table
from mveeg.prep import open_pipeline

# ---------------------------------------------------------------------------
# Formula grammar


def test_formula_parses_theory_subject_and_condition_terms():
    parsed = parse_formula(
        "a + b + c + (a + b | subject) + (1 | condition)",
        hierarchical=True,
        allowed_predictors={"a", "b", "c", "condition"},
    )
    assert parsed.components == ("a", "b", "c")
    assert parsed.random == ("a", "b")
    assert parsed.correlated
    assert parsed.condition == "condition"
    independent = parse_formula("a + b + (1 + b || subject)", hierarchical=True)
    assert independent.random == ("b",) and not independent.correlated
    assert parse_formula("a + (1 | subject)", hierarchical=True).random == ()
    assert parse_formula("1 + a", hierarchical=False).components == ("a",)


@pytest.mark.parametrize(
    "formula, message",
    [
        ("y ~ a", "right-hand-side"),
        ("0 + a", "always estimated per subject"),
        ("(1 | condition)", "at least one numeric component"),
        ("a + (b | subject)", "subset of the components"),
        ("a + (a | subject) + (a || subject)", "only one"),
        ("a + (1 | condition) + (1 | other)", "only one condition term"),
        ("a + (a | condition)", "must be written"),
        ("a + (1 || condition)", "must be written"),
        ("a + (1 | subject_index)", "group subjects with 'subject'"),
        ("a + (1 | a:b)", "grouping terms"),
        ("a + (1 | missing)", "missing"),
        ("a + b^2", "Unsupported"),
        ("a + (a | subject", "Unbalanced"),
    ],
)
def test_formula_rejects_unsupported_terms(formula, message):
    with pytest.raises(ValueError, match=message):
        parse_formula(formula, hierarchical=True, allowed_predictors={"a", "b", "condition"})


@pytest.mark.parametrize("formula", ["a + b + a:b", "a * b", "a + (a:b | subject)"])
def test_slope_formula_rejects_interaction_terms(formula):
    with pytest.raises(ValueError, match="is not supported"):
        parse_formula(formula, hierarchical=True, allowed_predictors={"a", "b"})


def test_hypothesis_formula_allows_products():
    parsed = parse_formula(
        "a * b + c", hierarchical=False, allowed_predictors={"a", "b", "c"}, products=True
    )
    assert parsed.components == ("a", "b", "a:b", "c")


def test_condition_codes_must_be_constant_within_condition():
    formula = parse_formula("a + (1 | condition)", hierarchical=False)
    metadata = pd.DataFrame({"a": [0.0, 1.0, 1.0, 2.0], "condition": ["x", "x", "y", "y"]})
    with pytest.raises(ValueError, match=r"vary within condition 'x'"):
        build_design(metadata, formula, context="test")


def test_aliased_components_are_rejected_with_their_relation():
    formula = parse_formula("color + number + both", hierarchical=False)
    codes = {"C": (1.0, 0.0, 0.0), "N": (0.0, 1.0, 0.0), "CN": (1.0, 1.0, 1.0)}
    metadata = pd.DataFrame(
        [dict(zip(["color", "number", "both"], codes[c], strict=True)) for c in list(codes) * 3]
    )
    with pytest.raises(ValueError, match=r"both = color \+ number - intercept\."):
        build_design(metadata, formula, context="test")


# ---------------------------------------------------------------------------
# Priors


def test_prior_objects_validate_and_merge_with_defaults():
    assert lognormal() == LogNormal(median=0.5, factor=10.0)
    assert lkj() == LKJ(eta=1.0)
    with pytest.raises(TypeError):
        lognormal(0.5, 10)  # keyword-only: brms reads positional values as meanlog/sdlog
    for bad in ({"median": 0}, {"factor": 1}, {"median": float("inf")}):
        with pytest.raises(ValueError):
            lognormal(**bad)
    with pytest.raises(ValueError):
        lkj(0)
    classes = {"population": LogNormal, "random_correlation": LKJ}
    priors = resolve_priors({"population": lognormal(median=1)}, classes=classes, function="f")
    assert priors == {"population": lognormal(median=1), "random_correlation": lkj(1)}
    with pytest.raises(ValueError, match="no prior class 'random'"):
        resolve_priors({"random": lognormal()}, classes=classes, function="f")
    with pytest.raises(TypeError, match="lkj"):
        resolve_priors({"random_correlation": lognormal()}, classes=classes, function="f")
    with pytest.raises(TypeError, match="lognormal"):
        resolve_priors({"population": "lognormal(0.5, 10)"}, classes=classes, function="f")


def test_constant_prior_fixes_population_correlation_only_at_zero():
    assert constant(0) == Constant(value=0.0)
    with pytest.raises(TypeError):
        constant("0")
    classes = {
        "population": LogNormal,
        "random_correlation": LKJ,
        "population_correlation": (LKJ, Constant),
    }
    priors = resolve_priors(None, classes=classes, function="f")
    assert priors["population_correlation"] == lkj(1)
    priors = resolve_priors({"population_correlation": constant(0)}, classes=classes, function="f")
    assert priors["population_correlation"] == constant(0)
    with pytest.raises(ValueError, match="only constant\\(0\\)"):
        resolve_priors({"population_correlation": constant(0.5)}, classes=classes, function="f")
    with pytest.raises(TypeError, match="'\\|\\|'"):
        resolve_priors({"random_correlation": constant(0)}, classes=classes, function="f")
    with pytest.raises(TypeError, match="cannot be constant"):
        resolve_priors({"population": constant(0)}, classes=classes, function="f")
    with pytest.raises(TypeError, match="constant\\(0\\)"):
        resolve_priors({"population_correlation": lognormal()}, classes=classes, function="f")
    # Saved settings tell constant(0) from lkj, so a changed choice refits.
    assert _prior_config(priors)["population_correlation"] == {
        "distribution": "constant",
        "value": 0.0,
    }
    table = priors_table(priors).set_index("class")
    assert table.loc["population_correlation", "distribution"] == "constant"


def test_constant_population_correlation_is_the_independent_model():
    rng = np.random.default_rng(3)
    S, n, p = 3, 120, 4
    beta = rng.normal(size=(2, p))
    A, B, C = [], [], []
    for _ in range(S):
        x = rng.normal(size=(n, 2))
        x = (x - x.mean(0)) / x.std(0)
        y = x @ (beta + 0.3 * rng.normal(size=(2, p))) + rng.normal(size=(n, p))
        y = y - y.mean(0)
        A.append(x.T @ x)
        B.append(x.T @ y)
        C.append(y.T @ y)
    base = dict(
        level="hierarchical",
        components=("a", "b"),
        random=("a", "b"),
        correlated=True,
        condition=None,
        bf_tests=("population", "random", "individual", "random_correlation"),
        bf_method="draws",
    )
    sizes = {"population": lognormal(), "random": lognormal(), "random_correlation": lkj()}
    fixed = FitSettings(**base, priors={**sizes, "population_correlation": constant(0)})
    independent = FitSettings(**base, priors=sizes)  # no population correlation at all
    free = FitSettings(**base, priors={**sizes, "population_correlation": lkj()})
    assert _full_spec(fixed, 1.0) == _full_spec(independent, 1.0)
    assert _full_spec(free, 1.0).corr_pop and not _full_spec(fixed, 1.0).corr_pop
    data = (np.stack(A), np.stack(B), np.stack(C), np.full(S, n))
    kwargs = dict(scale=np.ones(2), seed=4)
    assert fit_bin(*data, settings=fixed, **kwargs) == fit_bin(
        *data, settings=independent, **kwargs
    )


def test_correlation_bfs_for_every_pair_of_three_components():
    rng = np.random.default_rng(5)
    S, n, p = 4, 200, 8
    beta = rng.normal(size=(3, p))
    beta[2] = -0.9 * beta[1] + 0.4 * rng.normal(size=p)  # b and c overlap strongly
    A, B, C = [], [], []
    for _ in range(S):
        x = rng.normal(size=(n, 3))
        x = (x - x.mean(0)) / x.std(0)
        y = x @ (beta + 0.3 * rng.normal(size=(3, p))) + rng.normal(size=(n, p))
        y = y - y.mean(0)
        A.append(x.T @ x)
        B.append(x.T @ y)
        C.append(y.T @ y)
    data = (np.stack(A), np.stack(B), np.stack(C), np.full(S, n))
    priors = {
        "population": lognormal(),
        "random": lognormal(),
        "random_correlation": lkj(),
        "population_correlation": lkj(),
    }
    settings = FitSettings(
        level="hierarchical",
        components=("a", "b", "c"),
        random=("a", "b", "c"),
        correlated=True,
        condition=None,
        priors=priors,
        bf_tests=("random_correlation", "population_correlation"),
        bf_method="draws",
    )
    rows = fit_bin(*data, settings=settings, scale=np.ones(3), seed=6)["bayes_factors"]
    pairs = {(r["test"], r["component"], r["component_b"]): r["log_bf"] for r in rows}
    for test in ("random_correlation", "population_correlation"):
        assert {k[1:] for k in pairs if k[0] == test} == {("a", "b"), ("a", "c"), ("b", "c")}
    assert pairs["population_correlation", "b", "c"] > 2


def test_individual_bf_from_draws_uses_the_fit_without_the_population_pattern():
    rng = np.random.default_rng(3)
    S, n, p = 3, 200, 8
    codes = np.linalg.cholesky(np.array([[1, 0.8, 0.4], [0.8, 1, 0.6], [0.4, 0.6, 1]]))
    beta = 0.1 * rng.normal(size=(3, p))
    A, B, C = [], [], []
    for _ in range(S):
        x = rng.normal(size=(n, 3)) @ codes.T
        x = (x - x.mean(0)) / x.std(0)
        y = x @ (beta + 0.1 * rng.normal(size=(3, p))) + rng.normal(size=(n, p))
        y = y - y.mean(0)
        A.append(x.T @ x)
        B.append(x.T @ y)
        C.append(y.T @ y)
    data = (np.stack(A), np.stack(B), np.stack(C), np.full(S, n))
    priors = {
        "population": lognormal(),
        "random": lognormal(),
        "random_correlation": lkj(),
        "population_correlation": lkj(),
    }
    settings = FitSettings(
        level="hierarchical",
        components=("a", "b", "c"),
        random=("a", "b", "c"),
        correlated=True,
        condition=None,
        priors=priors,
        bf_tests=("individual",),
        bf_method="draws",
    )

    def individual(method):
        method_settings = replace(settings, bf_method=method)
        rows = fit_bin(*data, settings=method_settings, scale=np.ones(3), seed=1)["bayes_factors"]
        return {r["component"]: r["log_bf"] for r in rows}

    draws, bridge = individual("draws"), individual("bridge")
    # One extra fit per component (M01); only the subject term is dropped from its draws.
    Bn, Cn, _ = normalize(*data)
    stats = BinStats(data[0], Bn, Cn.sum(0), int((data[3] - 1).sum()), 3)
    spec = _full_spec(settings, pooled_noise_sd(data[0], Bn, Cn, data[3]))
    m01 = Model(stats, _without(spec, 1, pop=True))
    m00 = Model(stats, _without(spec, 1, pop=True, sub=True))
    draws01 = posterior_draws(m01, settings.warmup, settings.iterations, bin_seed(1, "pop1"))
    assert draws["b"] == pytest.approx(-nested_log_bf(m01, draws01, m00))
    for comp in ("a", "b", "c"):
        assert draws[comp] == pytest.approx(bridge[comp], abs=0.3)
    assert 2 < bridge["b"] < 10  # a moderate BF, where errors can change a conclusion


def test_full_model_bridge_runs_only_for_bridge_bfs(monkeypatch):
    rng = np.random.default_rng(4)
    S, n, p = 3, 150, 6
    A, B, C = [], [], []
    for _ in range(S):
        x = rng.normal(size=(n, 2))
        y = x @ (0.2 * rng.normal(size=(2, p))) + rng.normal(size=(n, p))
        x, y = x - x.mean(0), y - y.mean(0)
        A.append(x.T @ x)
        B.append(x.T @ y)
        C.append(y.T @ y)
    data = (np.stack(A), np.stack(B), np.stack(C), np.full(S, n))
    calls = []
    bridge = encoding_slopes.integrate_bridge

    def record(model, **kwargs):
        calls.append(model.dim)
        return bridge(model, **kwargs)

    monkeypatch.setattr(encoding_slopes, "integrate_bridge", record)

    def fit(tests, method):
        settings = FitSettings(
            level="hierarchical",
            components=("a", "b"),
            random=("a", "b"),
            correlated=False,
            condition=None,
            priors={"population": lognormal(), "random": lognormal()},
            bf_tests=tests,
            bf_method=method,
            warmup=100,
            iterations=100,
        )
        calls.clear()
        rows = fit_bin(*data, settings=settings, scale=np.ones(2), seed=1)
        return list(calls), rows

    for tests, method in [((), "bridge"), (("population",), "draws")]:
        used, rows = fit(tests, method)
        assert used == []
        assert set(rows["diagnostics"][0]) == {"parameter", "effective_draws"}
    used, bridge_rows = fit(("population",), "bridge")
    assert len(used) == 3  # full model and one reduced model per component
    _, draws_rows = fit((), "draws")
    # Same draws with or without the bridge step, so the summaries match.
    assert bridge_rows["sizes"] == draws_rows["sizes"]


def test_warnings_for_correlation_bfs_from_draws_and_many_components():
    with pytest.warns(UserWarning, match="bf_method='bridge' for values you report"):
        _warn_correlation_bfs(["random_correlation"], "draws")
    with pytest.warns(UserWarning, match="default of 1000 iterations may not be enough"):
        _warn_many_components(3, 1000)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_correlation_bfs(["population_correlation"], "bridge")
        _warn_correlation_bfs(["population", "random"], "draws")
        _warn_many_components(2, 1000)
        _warn_many_components(3, 2000)


# ---------------------------------------------------------------------------
# Units and condition basis


def test_subject_patterns_are_in_microvolts_per_original_code_unit():
    rng = np.random.default_rng(0)
    n, p = 400, 5
    codes = np.column_stack([rng.choice([0.0, 2.0], n), rng.choice([0.0, 1.0, 3.0], n)])
    beta = np.array([[3.0, -2.0, 1.0, 0.0, 2.5], [-1.0, 0.5, 2.0, 1.5, 0.0]])  # µV per unit
    data = (codes @ beta + rng.normal(size=(n, p)))[:, :, None]
    stats = subject_statistics(data, codes, None, {})
    scale = np.sqrt(stats.code_ms)
    T = design_transform(2, scale, {}, [])
    rows = fit_bin(
        (T.T @ stats.A @ T)[None],
        (T.T @ stats.B[0])[None],
        stats.C[0][None],
        np.array([n]),
        settings=FitSettings(
            level="subject",
            components=("a", "b"),
            random=(),
            correlated=False,
            condition=None,
            priors={"component": lognormal()},
            bf_tests=(),
            bf_method="draws",
        ),
        scale=scale,
        seed=1,
    )
    table = pd.DataFrame(rows["patterns_subjects"]).pivot(
        index="predictor", columns="channel", values="mean"
    )
    xc = codes - codes.mean(0)
    ols = np.linalg.lstsq(xc, data[:, :, 0] - data[:, :, 0].mean(0), rcond=None)[0]
    np.testing.assert_allclose(table.loc[["a", "b"]].to_numpy(), ols, atol=0.02)
    assert (pd.DataFrame(rows["patterns_subjects"])["lo"] < table.to_numpy().min()).any()


def test_condition_basis_maps_dummies_to_the_fixed_residual_space():
    conditions = {"x": (0.0,), "y": (1.0,), "z": (2.0,), "w": (0.0,)}
    T = design_transform(1, np.array([2.0]), conditions, ["y", "w"])
    basis = residual_basis(np.array(list(conditions.values())))
    np.testing.assert_allclose(T[1:, 1:], basis[[1, 3]])
    assert T[0, 0] == 0.5


# ---------------------------------------------------------------------------
# Synthetic dataset


def _epochs(subject: str) -> mne.EpochsArray:
    rng = np.random.default_rng(int(subject))
    labels = np.repeat(["A", "B", "AB", "P"], [10, 10, 10, 6])
    a = np.isin(labels, ["A", "AB"]).astype(float)
    b = np.isin(labels, ["B", "AB"]).astype(float)
    data = rng.normal(scale=2.0, size=(len(labels), 3, 11))
    data += a[:, None, None] * np.array([6.0, 1.0, 0.0])[None, :, None]
    data += b[:, None, None] * np.array([0.5, 6.0, 1.0])[None, :, None]
    info = mne.create_info(["Fz", "Cz", "Pz"], sfreq=100, ch_types="eeg")
    info.set_montage("standard_1020")
    metadata = pd.DataFrame(
        {
            "subject_index": [subject] * len(labels),
            "epoch_index": np.arange(len(labels)),
            "condition": labels,
            "final_status": ["accepted"] * len(labels),
        }
    )
    return mne.EpochsArray(
        data * 1e-6,  # µV-sized signals in MNE's volts
        info,
        events=np.column_stack(
            [np.arange(len(labels)) * 20, np.zeros(len(labels), int), np.ones(len(labels), int)]
        ),
        event_id={"epoch_index": 1},
        tmin=0,
        metadata=metadata,
        verbose="ERROR",
    )


def _build_dataset(root, subjects, reused=()):
    builder = DatasetBuilder(
        root,
        task="task",
        stage="preprocessed",
        pipeline_fingerprint="pipeline",
        pipeline_spec={"stage": "test"},
        recompute="never",
        subject_indices=[*reused, *subjects],
        complete_subject_set=True,
    )
    for subject in reused:
        builder.record_reused(subject)
    for subject in subjects:
        builder.write_subject(subject, _epochs(subject), input_fingerprint=f"input-{subject}")
    builder.finish()
    return root


def _pipeline(dataset):
    pipeline = init_pipeline(dataset)
    pipeline.transform_metadata(
        a=lambda frame: frame["condition"].isin(["A", "AB"]).astype(float),
        b=lambda frame: frame["condition"].isin(["B", "AB"]).astype(float),
    )
    pipeline.prepare_epochs(crop=None, time_bin=50)
    return pipeline


SUPPORT_TABLES = {"analysis", "subjects", "priors", "trials", "predictors", "channels", "time_bins"}


def _tables(path):
    with duckdb.connect(str(path), read_only=True) as connection:
        return {
            row[0]
            for row in connection.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema='main' AND table_type='BASE TABLE'"
            ).fetchall()
        }


def _columns(path, table):
    with duckdb.connect(str(path), read_only=True) as connection:
        return tuple(r[1] for r in connection.execute(f"PRAGMA table_info('{table}')").fetchall())


def test_pipeline_is_lazy_and_chains_preparation(tmp_path, monkeypatch):
    dataset = _build_dataset(tmp_path / "dataset", ["001"])

    def fail_read(*args, **kwargs):
        raise AssertionError("init_pipeline must not load epochs")

    monkeypatch.setattr(mne, "read_epochs", fail_read)
    pipeline = init_pipeline(dataset)
    assert isinstance(pipeline, EncodingPipeline)
    assert pipeline.transform_metadata(a=lambda frame: frame["condition"].eq("A")) is pipeline
    assert pipeline.select_trials(qc=None) is pipeline
    assert pipeline.prepare_epochs(crop=None) is pipeline
    with pytest.raises(TypeError):
        init_pipeline(open_pipeline(dataset))
    for invalid in (12.5, True, 0):
        with pytest.raises(ValueError, match="whole number of milliseconds"):
            pipeline.prepare_epochs(time_bin=invalid)


# ---------------------------------------------------------------------------
# fit_subjects


def test_fit_subjects_write_the_documented_tables(tmp_path):
    dataset = _build_dataset(tmp_path / "dataset", ["001"])
    file = tmp_path / "subject.duckdb"
    pipeline = _pipeline(dataset)
    assert (
        pipeline.fit_subjects(
            formula="a + b + (1 | condition)",
            prior={"condition": lognormal(median=1.0, factor=5)},
            bf_tests=["component"],
            file=file,
            seed=3,
            progress=False,
        )
        is None
    )
    expected = {
        "patterns_subjects",
        "sizes_subjects",
        "r2_subjects",
        "bayes_factors_subjects",
        "diagnostics_subjects",
        "design_diagnostics",
    }
    assert _tables(file) == expected | SUPPORT_TABLES
    for table in expected:
        assert _columns(file, table) == RESULT_COLUMNS[table], table
    with duckdb.connect(str(file), read_only=True) as connection:
        assert connection.execute("SELECT status FROM subjects").fetchone()[0] == "complete"
        assert connection.execute("SELECT predictor, role FROM predictors").fetchall() == [
            ("a", "component"),
            ("b", "component"),
            ("condition", "condition"),
        ]
        assert connection.execute(
            "SELECT class, distribution, median, factor FROM priors ORDER BY class"
        ).fetchall() == [
            ("component", "lognormal", 0.5, 10.0),
            ("condition", "lognormal", 1.0, 5.0),
        ]
        assert connection.execute(
            "SELECT DISTINCT class FROM sizes_subjects ORDER BY class"
        ).fetchall() == [("component",), ("condition",)]
        bf = connection.execute(
            "SELECT component, MIN(log_bf) FROM bayes_factors_subjects GROUP BY component "
            "ORDER BY component"
        ).fetchall()
        # 6 µV patterns against 2 µV noise: decisive evidence for both components.
        assert [c for c, _ in bf] == ["a", "b"] and all(v > 5 for _, v in bf)
        r2 = connection.execute(
            "SELECT measure, component, mean, lo, hi FROM r2_subjects WHERE time = 25 "
            "ORDER BY measure, component NULLS FIRST"
        ).fetchall()
        assert [(m, c) for m, c, *_ in r2] == [
            ("marginal", "a"),
            ("marginal", "b"),
            ("total", None),
            ("unique", "a"),
            ("unique", "b"),
        ]
        assert all(0 <= lo <= mean <= hi <= 1 for *_, mean, lo, hi in r2)
        patterns = connection.execute(
            "SELECT predictor, channel, mean FROM patterns_subjects WHERE time = 25"
        ).df()
        pattern = patterns.set_index(["predictor", "channel"])["mean"]
        assert pattern["b", "Cz"] == pytest.approx(6.0, abs=1.5)
        config = json.loads(
            connection.execute("SELECT config::VARCHAR FROM analysis").fetchone()[0]
        )
        assert connection.execute("SELECT seed FROM analysis").fetchone()[0] == 3
    assert config["analysis"] == "subject_slopes"
    assert config["prior"] == {
        "component": {"distribution": "lognormal", "median": 0.5, "factor": 10.0},
        "condition": {"distribution": "lognormal", "median": 1.0, "factor": 5.0},
    }
    assert config["sampler"]["warmup"] == 500 and config["sampler"]["iterations"] == 1000
    assert config["sampler"]["n_proposals"] == 5000 and "warm_up" not in config["sampler"]
    assert config["bf_tests"] == ["component"] and config["bf_method"] == "draws"


def test_fit_subjects_without_bf_tests_have_no_bf_table(tmp_path):
    dataset = _build_dataset(tmp_path / "dataset", ["001"])
    file = tmp_path / "subject.duckdb"
    _pipeline(dataset).fit_subjects(formula="a + b", file=file, progress=False)
    assert "bayes_factors_subjects" not in _tables(file)
    with duckdb.connect(str(file), read_only=True) as connection:
        assert connection.execute("SELECT class FROM priors").fetchall() == [("component",)]


def test_fit_subjects_add_subjects_and_reject_setting_changes(tmp_path):
    dataset = _build_dataset(tmp_path / "dataset", ["001"])
    file = tmp_path / "subject.duckdb"
    pipeline = _pipeline(dataset)
    arguments = {"formula": "a + b", "file": file, "progress": False}
    pipeline.fit_subjects(**arguments)
    query = "SELECT * FROM patterns_subjects WHERE subject_index='001' ORDER BY ALL"
    with duckdb.connect(str(file), read_only=True) as connection:
        original = connection.execute(query).df()

    _build_dataset(dataset, ["002"], reused=["001"])
    pipeline.fit_subjects(**arguments)
    with duckdb.connect(str(file), read_only=True) as connection:
        assert connection.execute(
            "SELECT subject_index, status FROM subjects ORDER BY subject_index"
        ).fetchall() == [("001", "complete"), ("002", "complete")]
        pd.testing.assert_frame_equal(original, connection.execute(query).df())

    with pytest.raises(ValueError, match="incompatible analysis settings"):
        pipeline.fit_subjects(**{**arguments, "formula": "a"})
    with pytest.raises(ValueError, match="incompatible analysis settings"):
        pipeline.fit_subjects(**arguments, prior={"component": lognormal(median=1)})
    with pytest.raises(ValueError, match="incompatible analysis settings"):
        pipeline.fit_subjects(**arguments, iterations=500)
    with pytest.raises(ValueError, match="incompatible analysis settings"):
        pipeline.fit_subjects(**arguments, warmup=600)
    pipeline.fit_subjects(**{**arguments, "formula": "a", "recompute": "all"})
    with duckdb.connect(str(file), read_only=True) as connection:
        assert connection.execute(
            "SELECT DISTINCT predictor FROM patterns_subjects"
        ).fetchall() == [("a",)]


def test_fit_subjects_validate_arguments(tmp_path):
    pipeline = _pipeline(_build_dataset(tmp_path / "dataset", ["001"]))
    file = tmp_path / "x.duckdb"
    cases = [
        ({"formula": "a + (a | subject)"}, ValueError, "fit_group"),
        ({"bf_tests": ["population"]}, ValueError, "no bf_tests"),
        ({"bf_tests": "component"}, TypeError, "list"),
        ({"bf_method": "sddr"}, ValueError, "bf_method"),
        ({"recompute": "sometimes"}, ValueError, "recompute"),
        ({"prior": {"random": lognormal()}}, ValueError, "no prior class"),
        ({"seed": -1}, ValueError, "seed"),
        ({"iterations": 50}, ValueError, "iterations must be an integer"),
        ({"iterations": 1500.0}, ValueError, "iterations must be an integer"),
        ({"warmup": 50}, ValueError, "warmup must be an integer"),
        ({"warmup": True}, ValueError, "warmup must be an integer"),
    ]
    for arguments, error, message in cases:
        with pytest.raises(error, match=message):
            pipeline.fit_subjects(
                **{"formula": "a + b", "file": file, "progress": False, **arguments}
            )


def test_failed_subject_has_no_partial_result_rows(tmp_path):
    dataset = _build_dataset(tmp_path / "dataset", ["001"])
    file = tmp_path / "failed.duckdb"
    with pytest.raises(RuntimeError, match="preparation failed for subject 001"):
        _pipeline(dataset).fit_subjects(formula="a + missing", file=file, progress=False)
    with duckdb.connect(str(file), read_only=True) as connection:
        status, reason = connection.execute("SELECT status, reason FROM subjects").fetchone()
    assert status == "failed" and "missing" in reason
    assert _tables(file) == {"analysis", "subjects", "priors"}


@pytest.mark.parametrize(
    ("function", "phase", "reason"),
    [
        ("_prepare_subject", "preparation", "synthetic preparation failure"),
        ("fit_bin", "model fitting", "synthetic model failure"),
        ("write_subject", "result persistence", "synthetic persistence failure"),
    ],
)
def test_fit_subjects_stop_after_first_failure(tmp_path, monkeypatch, function, phase, reason):
    dataset = _build_dataset(tmp_path / "dataset", ["001", "002", "003"])
    file = tmp_path / "subject.duckdb"
    # fit_bin has no subject argument; jobs run in order, so use the last prepared subject.
    current = {}
    prepare = encoding_pipeline._prepare_subject

    def record_subject(*args, **kwargs):
        current["subject"] = kwargs["subject"]
        return prepare(*args, **kwargs)

    monkeypatch.setattr(encoding_pipeline, "_prepare_subject", record_subject)
    original = getattr(encoding_pipeline, function)

    def fail_for_002(*args, **kwargs):
        if kwargs.get("subject", current.get("subject")) == "002":
            raise ValueError(reason)
        return original(*args, **kwargs)

    monkeypatch.setattr(encoding_pipeline, function, fail_for_002)
    with pytest.raises(RuntimeError, match=f"{phase} failed for subject 002: {reason}"):
        _pipeline(dataset).fit_subjects(formula="a + b", file=file, progress=False)
    assert subject_state(file)["001"][0] == "complete"
    assert subject_state(file)["002"][0] == "failed"
    assert "003" not in subject_state(file)


@pytest.mark.parametrize("recompute", ["never", "changed", "all"])
def test_subject_exclusions_obey_recompute(tmp_path, monkeypatch, recompute):
    dataset = _build_dataset(tmp_path / "dataset", ["001", "002"])
    pipeline = _pipeline(dataset)
    file = tmp_path / "subject.duckdb"
    arguments = {"formula": "a + b", "file": file, "progress": False}
    pipeline.fit_subjects(**arguments)
    before = subject_state(file)
    open_pipeline(dataset).select_subjects(exclude={"001": "poor signal"})
    original = encoding_pipeline._prepare_subject

    def prepare_included(*args, **kwargs):
        assert kwargs["subject"] == "002"
        assert recompute == "all", "Changing exclusions must not recompute other subjects."
        return original(*args, **kwargs)

    monkeypatch.setattr(encoding_pipeline, "_prepare_subject", prepare_included)
    pipeline.fit_subjects(**arguments, recompute=recompute)
    expected = ["001", "002"] if recompute == "never" else ["002"]
    assert sorted(subject_state(file)) == expected
    if recompute == "never":
        assert subject_state(file)["001"] == before["001"]
    with duckdb.connect(str(file), read_only=True) as connection:
        for table in SUBJECT_TABLES:
            if table_exists(connection, table):
                subjects = connection.execute(
                    f'SELECT DISTINCT subject_index FROM "{table}" ORDER BY subject_index'
                ).fetchall()
                assert [s for (s,) in subjects] == expected, table


def _build_dataset_with(root, subjects, *, task="task", extra=None):
    """Build a dataset whose trial tables carry one extra column."""

    builder = DatasetBuilder(
        root,
        task=task,
        stage="preprocessed",
        pipeline_fingerprint=f"pipeline-{root.name}",
        pipeline_spec={"stage": root.name},
        recompute="never",
        subject_indices=subjects,
        complete_subject_set=True,
    )
    for subject in subjects:
        epochs = _epochs(subject)
        if extra is not None:
            metadata = epochs.metadata.copy()
            metadata[extra[0]] = pd.Series([extra[1]] * len(metadata), dtype=extra[2])
            epochs.metadata = metadata
        builder.write_subject(subject, epochs, input_fingerprint=f"input-{subject}")
    builder.finish()
    return root


def test_dataset_list_is_fit_as_one_cohort(tmp_path):
    first = _build_dataset_with(tmp_path / "e1", ["001", "002"], extra=("note", "x", "string"))
    second = _build_dataset_with(tmp_path / "e8", ["003"], extra=("note", pd.NA, "string"))
    open_pipeline(second).select_subjects(exclude={"003": "poor signal"})
    file = tmp_path / "subject.duckdb"
    arguments = {"formula": "a + b", "file": file, "progress": False}
    pipeline = _pipeline([first, second])
    pipeline.fit_subjects(**arguments)
    assert sorted(subject_state(file)) == ["001", "002"]

    (second / "subject_selection.tsv").unlink()
    _pipeline([first, second]).fit_subjects(**arguments)
    assert sorted(subject_state(file)) == ["001", "002", "003"]
    with duckdb.connect(str(file), read_only=True) as connection:
        config = json.loads(connection.execute("SELECT config FROM analysis").fetchone()[0])
    assert config["dataset"]["root"] == [str(first.resolve()), str(second.resolve())]


def test_dataset_list_requires_one_cohort_contract(tmp_path):
    first = _build_dataset_with(tmp_path / "e1", ["001", "002"])
    with pytest.raises(ValueError, match=r"\['002'\] appear in more than one dataset"):
        init_pipeline([first, _build_dataset_with(tmp_path / "copy", ["002"])])
    with pytest.raises(ValueError, match="share one task"):
        init_pipeline([first, _build_dataset_with(tmp_path / "other", ["003"], task="other")])
    with pytest.raises(ValueError, match="different trial columns"):
        init_pipeline(
            [first, _build_dataset_with(tmp_path / "e8", ["004"], extra=("x", 1, "Int64"))]
        )
    with pytest.raises(ValueError, match="at least one"):
        init_pipeline([])


# ---------------------------------------------------------------------------
# fit_group


def test_fit_group_write_the_documented_tables(tmp_path):
    dataset = _build_dataset(tmp_path / "dataset", ["001", "002", "003"])
    file = tmp_path / "hierarchical.duckdb"
    pipeline = _pipeline(dataset)
    with pytest.warns(UserWarning, match="bf_method='draws'"):
        pipeline.fit_group(
            formula="a + b + (a + b | subject) + (1 | condition)",
            prior={"random_correlation": lkj(2), "population_correlation": lkj(3)},
            bf_tests=[
                "population",
                "random",
                "individual",
                "random_correlation",
                "population_correlation",
            ],
            file=file,
            seed=5,
            progress=False,
        )
    expected = {
        "patterns_population",
        "patterns_subjects",
        "deviations_subjects",
        "sizes_population",
        "r2_population",
        "similarity_population",
        "bayes_factors_population",
        "noise_scales_subjects",
        "diagnostics_population",
    }
    assert _tables(file) == expected | SUPPORT_TABLES
    for table in expected:
        assert _columns(file, table) == RESULT_COLUMNS[table], table
    with duckdb.connect(str(file), read_only=True) as connection:
        assert connection.execute(
            "SELECT subject_index, status FROM subjects ORDER BY subject_index"
        ).fetchall() == [("001", "complete"), ("002", "complete"), ("003", "complete")]
        tests = connection.execute(
            "SELECT test, component, component_b FROM bayes_factors_population "
            "WHERE time = 25 ORDER BY test, component"
        ).fetchall()
        assert tests == [
            ("individual", "a", None),
            ("individual", "b", None),
            ("population", "a", None),
            ("population", "b", None),
            ("population_correlation", "a", "b"),
            ("random", "a", None),
            ("random", "b", None),
            ("random_correlation", "a", "b"),
        ]
        population = connection.execute(
            "SELECT MIN(log_bf) FROM bayes_factors_population WHERE test = 'population'"
        ).fetchone()[0]
        assert population > 5
        assert connection.execute(
            "SELECT measure FROM similarity_population WHERE time = 25 ORDER BY measure"
        ).fetchall() == [("population",), ("random_correlation",), ("within_person",)]
        assert connection.execute(
            "SELECT DISTINCT class, predictor FROM sizes_population ORDER BY ALL"
        ).fetchall() == [
            ("condition", "condition"),
            ("condition", "subject:condition"),
            ("individual", "a"),
            ("individual", "b"),
            ("population", "a"),
            ("population", "b"),
            ("random", "a"),
            ("random", "b"),
        ]
        # A person's whole pattern is at least as large as either part, in every draw.
        sizes = connection.execute(
            "SELECT time, predictor, class, mean FROM sizes_population "
            "WHERE class IN ('population', 'random', 'individual')"
        ).df()
        wide = sizes.pivot_table(index=["time", "predictor"], columns="class", values="mean")
        assert (wide["individual"] >= wide[["population", "random"]].max(axis=1)).all()
        noise = connection.execute(
            "SELECT time, EXP(AVG(LN(scale))) FROM noise_scales_subjects GROUP BY time"
        ).fetchall()
        assert all(value == pytest.approx(1.0) for _, value in noise)
        r2 = connection.execute(
            "SELECT level, measure, component, mean FROM r2_population WHERE time = 25 "
            "ORDER BY level, measure, component NULLS FIRST"
        ).fetchall()
        assert [row[:3] for row in r2] == [
            (level, measure, component)
            for level in ("individual", "population")
            for measure, component in (
                ("marginal", "a"),
                ("marginal", "b"),
                ("total", None),
                ("unique", "a"),
                ("unique", "b"),
            )
        ]
        # A person's own pattern explains at least what the shared pattern explains.
        assert r2[2][3] >= r2[7][3] > 0
        assert connection.execute(
            "SELECT class, eta FROM priors WHERE distribution = 'lkj' ORDER BY class"
        ).fetchall() == [("population_correlation", 3.0), ("random_correlation", 2.0)]
        assert connection.execute(
            "SELECT DISTINCT parameter FROM diagnostics_population "
            "WHERE parameter LIKE '%correlation%' ORDER BY parameter"
        ).fetchall() == [("population_correlation[a,b]",), ("random_correlation[a,b]",)]
        assert connection.execute("SELECT COUNT(*) FROM trials").fetchone()[0] == 3 * 36
        pop = connection.execute(
            "SELECT mean FROM patterns_population WHERE predictor='a' AND channel='Fz' "
            "AND time = 25"
        ).fetchone()[0]
        assert pop == pytest.approx(6.0, abs=1.5)


def test_hierarchical_population_only_and_independent_deviations(tmp_path):
    dataset = _build_dataset(tmp_path / "dataset", ["001", "002"])
    pipeline = _pipeline(dataset)
    file = tmp_path / "population.duckdb"
    pipeline.fit_group(
        formula="a + b", bf_tests=["population"], bf_method="bridge", file=file, progress=False
    )
    tables = _tables(file)
    assert "deviations_subjects" not in tables
    file = tmp_path / "independent.duckdb"
    pipeline.fit_group(
        formula="a + b + (a || subject)", bf_tests=["random"], file=file, progress=False
    )
    with duckdb.connect(str(file), read_only=True) as connection:
        assert connection.execute(
            "SELECT DISTINCT measure FROM similarity_population"
        ).fetchall() == [("population",)]
        assert connection.execute(
            "SELECT DISTINCT component FROM bayes_factors_population"
        ).fetchall() == [("a",)]


def test_fit_group_validate_arguments(tmp_path):
    pipeline = _pipeline(_build_dataset(tmp_path / "dataset", ["001"]))
    file = tmp_path / "x.duckdb"
    cases = [
        ({"recompute": "never"}, "no per-subject results"),
        ({"bf_tests": ["random"]}, "need subject deviations"),
        ({"formula": "a + b + (a + b || subject)", "bf_tests": ["random_correlation"]}, "'||'"),
        ({"formula": "a + b + (a | subject)", "bf_tests": ["random_correlation"]}, "at least two"),
        ({"bf_tests": ["component"]}, "no bf_tests"),
        ({"prior": {"random_correlation": lkj()}}, "no prior class"),
        ({"formula": "a", "prior": {"population_correlation": lkj()}}, "no prior class"),
        ({"formula": "a", "bf_tests": ["population_correlation"]}, "two or more components"),
        ({"iterations": 50}, "iterations must be an integer"),
        ({"iterations": 1500.0}, "iterations must be an integer"),
        ({"warmup": 50}, "warmup must be an integer"),
        ({"warmup": True}, "warmup must be an integer"),
        (
            {
                "bf_tests": ["population_correlation"],
                "prior": {"population_correlation": constant(0)},
            },
            "lkj",
        ),
    ]
    for arguments, message in cases:
        with pytest.raises(ValueError, match=message):
            pipeline.fit_group(**{"formula": "a + b", "file": file, "progress": False, **arguments})


def test_hierarchical_recompute_reuses_and_refits_whole(tmp_path, monkeypatch):
    dataset = _build_dataset(tmp_path / "dataset", ["001", "002"])
    pipeline = _pipeline(dataset)
    file = tmp_path / "hierarchical.duckdb"
    arguments = {"formula": "a + b + (a | subject)", "file": file, "progress": False}
    pipeline.fit_group(**arguments)
    with duckdb.connect(str(file), read_only=True) as connection:
        seed = connection.execute("SELECT seed FROM analysis").fetchone()

    def no_load(*args, **kwargs):
        raise AssertionError("unchanged data must reuse the fit")

    with monkeypatch.context() as patch:
        patch.setattr(encoding_pipeline, "_prepare_subject", no_load)
        pipeline.fit_group(**arguments)

    with pytest.raises(ValueError, match="incompatible analysis settings"):
        pipeline.fit_group(**arguments, bf_tests=["population"])
    with pytest.raises(ValueError, match="incompatible analysis settings"):
        pipeline.fit_group(**arguments, iterations=500)
    with pytest.raises(ValueError, match="incompatible analysis settings"):
        pipeline.fit_group(**arguments, warmup=600)
    with duckdb.connect(str(file), read_only=True) as connection:
        config = json.loads(
            connection.execute("SELECT config::VARCHAR FROM analysis").fetchone()[0]
        )
    assert config["sampler"]["warmup"] == 500 and config["sampler"]["iterations"] == 1000

    _build_dataset(dataset, ["003"], reused=["001", "002"])
    pipeline.fit_group(**arguments)
    with duckdb.connect(str(file), read_only=True) as connection:
        assert connection.execute("SELECT seed FROM analysis").fetchone() == seed
        assert (
            connection.execute(
                "SELECT COUNT(DISTINCT subject_index) FROM patterns_subjects"
            ).fetchone()[0]
            == 3
        )

    open_pipeline(dataset).select_subjects(exclude={"003": "poor signal"})
    pipeline.fit_group(**arguments)
    assert sorted(subject_state(file)) == ["001", "002"]


def test_hierarchical_failure_writes_nothing(tmp_path, monkeypatch):
    dataset = _build_dataset(tmp_path / "dataset", ["001", "002"])
    pipeline = _pipeline(dataset)
    file = tmp_path / "hierarchical.duckdb"
    with pytest.raises(RuntimeError, match="preparation failed for subject 001"):
        pipeline.fit_group(formula="a + missing", file=file, progress=False)
    assert not file.exists()

    def fail(*args, **kwargs):
        raise ValueError("synthetic model failure")

    monkeypatch.setattr(encoding_pipeline, "fit_bin", fail)
    with pytest.raises(ValueError, match="synthetic model failure"):
        pipeline.fit_group(formula="a + b", file=file, progress=False)
    assert not file.exists()


def test_hierarchical_condition_codes_must_match_between_subjects(tmp_path):
    dataset = _build_dataset(tmp_path / "dataset", ["001", "002"])
    pipeline = init_pipeline(dataset)
    pipeline.transform_metadata(
        a=lambda f: (
            f["condition"].isin(["A", "AB"]).astype(float)
            * (1 + (f["subject_index"].astype(str) == "002"))
        ),
        b=lambda f: f["condition"].isin(["B", "AB"]).astype(float),
    )
    pipeline.prepare_epochs(crop=None)
    with pytest.raises(RuntimeError, match="every subject needs the same codes"):
        pipeline.fit_group(
            formula="a + b + (1 | condition)", file=tmp_path / "x.duckdb", progress=False
        )


# ---------------------------------------------------------------------------
# Expression: scoring and hypothesis pieces


def test_folds_are_stratified_and_need_enough_training_trials():
    labels = np.repeat(np.array(["A", "B", "P"]), [11, 9, 2])
    training = labels != "P"
    fold = assign_folds(labels, training, folds=3, seed=1)
    for value in ("A", "B"):
        counts = np.bincount(fold[labels == value], minlength=3)
        assert counts.max() - counts.min() <= 1, value
    # Expression-only trials may have fewer trials than folds; training conditions may not.
    with pytest.raises(ValueError, match="fewer than folds=3"):
        assign_folds(labels, np.ones(len(labels), bool), folds=3, seed=1)


def test_expression_filters_give_unit_noise_and_project_on_the_pattern():
    rng = np.random.default_rng(0)
    root = rng.normal(size=(4, 4))
    sigma = root @ root.T + 4 * np.eye(4)
    beta = rng.normal(size=(2, 4))
    filters = expression_filters(beta, sigma)
    # Noise with covariance Sigma scores with SD 1; the pattern scores sqrt(b' inv(S) b).
    assert np.einsum("kp,pq,kq->k", filters, sigma, filters) == pytest.approx([1, 1])
    expected = np.sqrt(np.einsum("kp,kp->k", beta, np.linalg.solve(sigma, beta.T).T))
    assert np.einsum("kp,kp->k", filters, beta) == pytest.approx(expected)


def test_fold_patterns_are_least_squares_with_the_posterior_mean_covariance():
    rng = np.random.default_rng(3)
    n, p = 80, 5
    X = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], size=n)
    Y = X @ rng.normal(size=(2, p)) + rng.normal(size=(n, p))
    X, Y = X - X.mean(0), Y - Y.mean(0)
    beta, sigma = fold_patterns(X.T @ X, X.T @ Y, Y.T @ Y, n)
    ols = np.linalg.lstsq(X, Y, rcond=None)[0]
    np.testing.assert_allclose(beta, ols)
    residual = Y - X @ ols
    # Flat pattern prior, Jeffreys Sigma: Sigma | y ~ inverse-Wishart(R, n - 1 - m).
    np.testing.assert_allclose(sigma, residual.T @ residual / (n - 1 - 2 - p - 1))
    with pytest.raises(ValueError, match="too few"):
        fold_patterns(X[:6].T @ X[:6], X[:6].T @ Y[:6], Y[:6].T @ Y[:6], 6)


def _correlated_code_subject(rng, cosine, size=0.2, n=500, p=28, replicates=5):
    """Codes correlated 0.4; patterns of noise-metric size ``size`` and noise cosine ``cosine``."""

    root = rng.normal(size=(p, p)) * np.linspace(3, 0.3, p)  # unequal channel noise, correlated
    sigma = root @ root.T / p + 0.1 * np.eye(p)
    whiten = np.linalg.cholesky(sigma)
    a, b = np.linalg.qr(rng.normal(size=(p, 2)))[0].T  # orthonormal after whitening
    patterns = np.stack([a, cosine * a + np.sqrt(1 - cosine**2) * b]) @ whiten.T * size
    codes = rng.multivariate_normal([0, 0], [[1, 0.4], [0.4, 1]], size=n)
    codes = (codes - codes.mean(0)) / codes.std(0)
    noise = rng.normal(size=(n, replicates, p)) @ whiten.T
    data = (codes @ patterns)[:, None] + noise  # (n, replicates, p): each replicate a bin
    return codes, data.transpose(0, 2, 1)


@pytest.mark.parametrize("cosine", [0.0, -0.4])
def test_expression_of_correlated_codes_does_not_mix_their_patterns(cosine):
    # Codes correlated 0.4 with weak patterns, where the pattern model's size priors
    # mixed them: here the m pattern then expressed omega at +0.041 with orthogonal
    # patterns, and a true overlap of -0.4 gave a ratio of -0.02 instead of -0.33.
    rng = np.random.default_rng(17)
    cross, own = [], []
    for _ in range(40):
        codes, data = _correlated_code_subject(rng, cosine)
        n = len(codes)
        result = score_subject(
            data, np.zeros(n, int), np.ones(n, bool), codes, None, {},
            folds=5, fold_seed=int(rng.integers(1e9)), generalization=False,
        )  # fmt: skip
        X = np.column_stack([np.ones(n), codes])
        for t in range(data.shape[2]):
            m_slopes = np.linalg.lstsq(X, result["scores"][:, 0, t], rcond=None)[0]
            omega_slopes = np.linalg.lstsq(X, result["scores"][:, 1, t], rcond=None)[0]
            cross += [m_slopes[2], omega_slopes[1]]
            own += [m_slopes[1], omega_slopes[2]]
    cross, own = np.mean(cross), np.mean(own)
    assert own > 0.08
    if cosine == 0:
        assert abs(cross) < 0.02  # +0.010 here (SE 0.004)
    else:
        # A noisy filter attenuates the overlap: least squares gives about -0.33 x own.
        assert -0.45 < cross / own < -0.2


def test_hypotheses_parse_to_linear_weights():
    parsed = parse_hypothesis("COLOR - NUMBER > 0")
    assert (parsed.test, parsed.weights) == (">", {"COLOR": 1.0, "NUMBER": -1.0})
    parsed = parse_hypothesis("2 * (`SS2/COLOR` - a:b) / 4 = `6`")
    assert parsed.test == "="
    assert parsed.weights == {"SS2/COLOR": 0.5, "a:b": -0.5, "6": -1.0}
    for text, message in [
        ("a - b", "exactly one"),
        ("a - b > 1", "compare its terms with 0"),
        ("a * b = 0", "linear"),
        ("a / b = 0", "divide only"),
        ("(a - b = 0", "parentheses"),
        ("1 = 1", "names no coefficient"),
    ]:
        with pytest.raises(ValueError, match=message):
            parse_hypothesis(text)


def test_contrast_weights_from_levels_and_from_a_formula():
    rows = pd.DataFrame(
        {"label": ["1C", "2C", "3C", "N"], "kind": ["C", "C", "C", "N"], "count": [1, 2, 3, 0]}
    )
    conditions = ["N", "1C", "2C", "3C", "X"]  # all scored conditions; X is outside the rows
    w = contrast_weights(
        parse_hypothesis("C - N = 0"),
        rows,
        conditions,
        condition="label",
        factor="kind",
        formula=None,
    )
    assert w == pytest.approx([-1, 1 / 3, 1 / 3, 1 / 3, 0])
    # A numeric level matches its name ("2" is the level 2).
    w = contrast_weights(
        parse_hypothesis("`2` - `0` = 0"),
        rows,
        conditions,
        condition="label",
        factor="count",
        formula=None,
    )
    assert w == pytest.approx([-1, 0, 1, 0, 0])
    with pytest.raises(ValueError, match="sum to 1, not 0"):
        contrast_weights(
            parse_hypothesis("C = 0"),
            rows,
            conditions,
            condition="label",
            factor="kind",
            formula=None,
        )
    with pytest.raises(ValueError, match="not a level"):
        contrast_weights(
            parse_hypothesis("Z - N = 0"),
            rows,
            conditions,
            condition="label",
            factor="kind",
            formula=None,
        )
    # Formula: w' mu is the regression slope of the condition means on the code.
    w = contrast_weights(
        parse_hypothesis("count = 0"),
        rows,
        conditions,
        condition="label",
        factor=None,
        formula="count",
    )
    mu = {"N": 0.5, "1C": 0.9, "2C": 1.6, "3C": 2.0, "X": 7.0}
    slope = np.polyfit(rows["count"], rows["label"].map(mu), 1)[0]
    assert w @ np.array([mu[c] for c in conditions]) == pytest.approx(slope)
    with pytest.raises(ValueError, match="not a term"):
        contrast_weights(
            parse_hypothesis("kind = 0"),
            rows,
            conditions,
            condition="label",
            factor=None,
            formula="count",
        )


def _contrast_data(effect, seed, *, subjects=8, codes=(0.0, 1.0, 2.0, 3.0)):
    """Trial scores: noise SD near 1 for every subject, as held-out scores have."""
    rng = np.random.default_rng(seed)
    codes = np.asarray(codes)
    values, subject, labels = [], [], []
    for s in range(subjects):
        means = rng.normal(0, 0.2) + (effect + 0.05 * rng.normal()) * codes
        condition = np.repeat(np.arange(len(codes)), 40)
        noise = np.exp(0.2 * rng.normal()) * rng.normal(size=len(condition))
        values.append(means[condition] + noise)
        subject.append(np.full(len(condition), s))
        labels.append(condition)
    w = np.linalg.pinv(np.column_stack([np.ones(len(codes)), codes]))[1]
    x = {c: w[c] / (w @ w) for c in range(len(codes))}
    return np.concatenate(values), np.concatenate(subject), np.concatenate(labels), x


def test_contrast_fit_recovers_the_effect_and_its_evidence():
    priors = {name: lognormal() for name in ("population", "random", "condition")}
    arguments = {"priors": priors, "prior_scale": 1.0, "warmup": 500, "iterations": 500, "seed": 0}
    large = fit_contrast(*_contrast_data(0.4, seed=1), test="=", **arguments)
    assert large["lo"] < 0.4 < large["hi"] and large["lo"] > 0
    assert large["log_bf"] > 3 and np.isnan(large["probability"])
    assert large["effective_draws"] > 100 and large["half_split"] >= 0
    null = fit_contrast(*_contrast_data(0.0, seed=2), test="=", **arguments)
    assert null["lo"] < 0 < null["hi"] and null["log_bf"] < 0
    assert null["half_split"] < 0.5
    upper = fit_contrast(*_contrast_data(0.4, seed=1), test=">", **arguments)
    lower = fit_contrast(*_contrast_data(0.4, seed=1), test="<", **arguments)
    assert upper["probability"] > 0.99 and lower["probability"] < 0.01
    assert upper["log_bf"] == pytest.approx(-lower["log_bf"])
    # Two conditions: no condition term outside the contrast.
    two = fit_contrast(*_contrast_data(0.4, seed=3, codes=(0.0, 1.0)), test="=", **arguments)
    assert two["lo"] < 0.4 < two["hi"]


# ---------------------------------------------------------------------------
# estimate_expression


EXPRESSION = {"formula": "a + b", "condition": "condition", "progress": False}


def _expression_pipeline(dataset):
    pipeline = _pipeline(dataset).setup_cv(folds=3, seed=5, expression_only={"condition": ["P"]})
    return pipeline.transform_metadata(
        a=lambda frame: frame["condition"].isin(["A", "AB"]).astype(float),
        b=lambda frame: frame["condition"].isin(["B", "AB"]).astype(float),
        has_b=lambda frame: np.where(frame["condition"].isin(["B", "AB"]), "yes", "no"),
    )


@pytest.fixture(scope="module")
def expression_file(tmp_path_factory):
    root = tmp_path_factory.mktemp("expression")
    dataset = _build_dataset(root / "dataset", ["001", "002", "003"])
    file = root / "expression.duckdb"
    _expression_pipeline(dataset).estimate_expression(
        **EXPRESSION, generalization=True, file=file, seed=3
    )
    return dataset, file


def test_expression_writes_the_documented_tables(expression_file):
    _dataset, file = expression_file
    expected = {
        "expression_subjects",
        "generalization_subjects",
        "channel_noise_subjects",
        "design_diagnostics",
    }
    assert _tables(file) == expected | (SUPPORT_TABLES - {"priors"})
    for table in expected:
        assert _columns(file, table) == RESULT_COLUMNS[table], table
    with duckdb.connect(str(file), read_only=True) as connection:
        config = json.loads(
            connection.execute("SELECT config::VARCHAR FROM analysis").fetchone()[0]
        )
        trials = connection.execute("SELECT * FROM trials").df()
        scores = connection.execute(
            "SELECT e.*, t.condition FROM expression_subjects e "
            "JOIN trials t USING (subject_index, epoch_index)"
        ).df()
        grid = connection.execute("SELECT * FROM generalization_subjects").df()
    assert config["analysis"] == "expression" and config["condition"] == "condition"
    assert config["pattern_prior"] == "flat" and "prior" not in config
    assert config["cv"] == {"folds": 3, "seed": 5, "expression_only": {"condition": ["P"]}}
    assert list(trials.columns[:3]) == ["subject_index", "epoch_index", "fold"]
    assert set(trials["fold"]) == {1, 2, 3}
    # Every trial is scored once per bin and component, expression-only trials too.
    assert len(scores) == len(trials) * 2 * 2 and scores["expression"].notna().all()
    means = scores.groupby(["component", "condition"])["expression"].mean()
    assert means["a", "A"] > means["a", "B"] + 1 and means["b", "B"] > means["b", "A"] + 1
    # Diagonal of the generalization grid: mean score of the condition at that time.
    diagonal = grid[grid["train_time"] == grid["test_time"]].set_index(
        ["subject_index", "condition", "component", "train_time"]
    )["expression"]
    direct = scores.groupby(["subject_index", "condition", "component", "time"])[
        "expression"
    ].mean()
    assert diagonal.sort_index().to_numpy() == pytest.approx(direct.sort_index().to_numpy())


def test_expression_reuses_subjects_and_rejects_setting_changes(
    expression_file, tmp_path, monkeypatch
):
    dataset, saved = expression_file
    file = tmp_path / "expression.duckdb"
    file.write_bytes(saved.read_bytes())
    pipeline = _expression_pipeline(dataset)

    def fail_prepare(*args, **kwargs):
        raise AssertionError("unchanged subjects must not be rescored")

    monkeypatch.setattr(encoding_pipeline, "_prepare_subject", fail_prepare)
    arguments = {**EXPRESSION, "generalization": True, "file": file}
    pipeline.estimate_expression(**arguments, recompute="changed")
    with pytest.raises(ValueError, match="incompatible analysis settings"):
        pipeline.estimate_expression(**{**arguments, "formula": "a"})
    with pytest.raises(ValueError, match="incompatible analysis settings"):
        pipeline.setup_cv(folds=2).estimate_expression(**arguments)


def test_expression_validates_cv_and_conditions(tmp_path):
    dataset = _build_dataset(tmp_path / "dataset", ["001"])
    pipeline = _pipeline(dataset)
    for folds, error in [(1, ValueError), (2.0, TypeError), (True, TypeError)]:
        with pytest.raises(error):
            pipeline.setup_cv(folds=folds)
    with pytest.raises(ValueError, match="seed must be"):
        pipeline.setup_cv(seed=-1)
    # P has 6 trials and here enters fitting, so 7 folds cannot all contain it.
    with pytest.raises(RuntimeError, match="fewer than folds=7"):
        pipeline.setup_cv(folds=7).estimate_expression(
            formula="a + b + (1 | condition)",
            condition="condition",
            file=tmp_path / "e.duckdb",
            progress=False,
        )
    with pytest.raises(ValueError, match="condition must be"):
        pipeline.estimate_expression(
            formula="a + b", condition="", file=tmp_path / "f.duckdb", progress=False
        )


# ---------------------------------------------------------------------------
# test_hypothesis


def test_hypothesis_on_bins_segments_groups_and_formulas(expression_file):
    dataset, file = expression_file
    pipeline = _expression_pipeline(dataset)
    bins = pipeline.test_hypothesis(
        name="a_vs_b", component="a", hypothesis="A - B > 0", file=file, progress=False
    )
    assert list(bins.columns) == [
        "hypothesis",
        "component",
        "time",
        "estimate",
        "lo",
        "hi",
        "log_bf",
        "probability",
        "effective_draws",
        "half_split",
    ]
    assert bins["time"].tolist() == [25, 75]
    assert (bins["effective_draws"] > 100).all() and (bins["half_split"] >= 0).all()
    # Three subjects: clear but not decisive.
    assert (bins["estimate"] > 0).all() and (bins["probability"] > 0.8).all()

    # Segments replace the bins; a one-bin segment is that bin up to sampling noise.
    segments = pipeline.test_hypothesis(
        name="a_vs_b",
        component="a",
        hypothesis="A - B > 0",
        segments={"early": (0, 40), "all": (0, 100)},
        file=file,
        progress=False,
    )
    assert "time" not in segments and segments["segment"].tolist() == ["early", "all"]
    early = segments.set_index("segment").loc["early", "estimate"]
    assert early == pytest.approx(bins.set_index("time").loc[25, "estimate"], rel=0.1)

    # Within each has_b group: A vs the expression-only P, and AB vs B.
    by = pipeline.test_hypothesis(
        name="a_within_b",
        component="a",
        hypothesis="a = 0",
        formula="a",
        by="has_b",
        conditions=["A", "B", "AB", "P"],
        file=file,
        progress=False,
    )
    assert by[["has_b", "time"]].values.tolist() == [
        ["no", 25],
        ["yes", 25],
        ["no", 75],
        ["yes", 75],
    ]
    # Three subjects: the evidence favors an effect, but log BFs are only about 1-2.
    assert (by["estimate"] > 0).all() and (by["log_bf"] > 0).all()
    assert by["probability"].isna().all()
    # With A, B and AB, the formula term b is the contrast AB - A (B gets weight 0).
    formula = pipeline.test_hypothesis(
        name="b_term",
        component="b",
        hypothesis="b = 0",
        formula="a + b",
        conditions=["A", "B", "AB"],
        file=file,
        progress=False,
        n_jobs=2,
    )
    levels = pipeline.test_hypothesis(
        name="b_term", component="b", hypothesis="AB - A = 0", file=file, progress=False
    )
    # Weights equal up to round-off, which the sampler turns into sampling noise.
    assert formula["estimate"].to_numpy() == pytest.approx(levels["estimate"], rel=0.15)
    assert formula["log_bf"].to_numpy() == pytest.approx(levels["log_bf"], abs=1.0)
    assert (formula["estimate"] > 0).all() and (formula["log_bf"] > 0).all()
    prior = pipeline.test_hypothesis(
        name="b_term",
        component="b",
        hypothesis="AB - A = 0",
        prior={"population": lognormal(median=20.0)},
        file=file,
        progress=False,
    )
    assert not np.allclose(prior["log_bf"], levels["log_bf"])


def test_hypothesis_passes_warmup_and_iterations_to_the_sampler(expression_file, monkeypatch):
    dataset, file = expression_file
    pipeline = _expression_pipeline(dataset)
    used = []
    sample = encoding_hypotheses.posterior_sample

    def record(model, warmup, iterations, seed):
        used.append((warmup, iterations))
        return sample(model, warmup, iterations, seed)

    monkeypatch.setattr(encoding_hypotheses, "posterior_sample", record)
    base = {"name": "h", "component": "a", "hypothesis": "A - B = 0", "file": file}
    pipeline.test_hypothesis(**base, segments={"all": (0, 100)}, progress=False)
    pipeline.test_hypothesis(
        **base, segments={"all": (0, 100)}, warmup=300, iterations=400, progress=False
    )
    assert used == [(500, 1000), (300, 400)]


def test_hypothesis_validates_arguments(expression_file, tmp_path):
    dataset, file = expression_file
    pipeline = _expression_pipeline(dataset)
    base = {"name": "h", "component": "a", "hypothesis": "A - B = 0", "file": file}
    for arguments, error, message in [
        ({"name": ""}, ValueError, "name must be"),
        ({"factor": "a", "formula": "a"}, ValueError, "not both"),
        ({"component": "c"}, ValueError, "not a component"),
        ({"hypothesis": "A = 0"}, ValueError, "sum to 1, not 0"),
        ({"conditions": ["A", "Q"]}, ValueError, "not conditions"),
        ({"segments": {"none": (200, 300)}}, ValueError, "contains no time bin"),
        ({"prior": {"component": lognormal()}}, ValueError, "no prior class"),
        ({"iterations": 50}, ValueError, "iterations must be an integer"),
        ({"iterations": 1500.0}, ValueError, "iterations must be an integer"),
        ({"warmup": 50}, ValueError, "warmup must be an integer"),
        ({"warmup": True}, ValueError, "warmup must be an integer"),
    ]:
        with pytest.raises(error, match=message):
            pipeline.test_hypothesis(**{**base, **arguments, "progress": False})
    slopes = tmp_path / "slopes.duckdb"
    pipeline.fit_subjects(formula="a + b", file=slopes, progress=False)
    with pytest.raises(ValueError, match="not a result of estimate_expression"):
        pipeline.test_hypothesis(**{**base, "file": slopes, "progress": False})
