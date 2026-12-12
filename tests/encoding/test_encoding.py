"""Encoding pipeline: formula grammar, priors, Bayesian slope fits, and DuckDB contract."""

from __future__ import annotations

import json

import duckdb
import mne
import numpy as np
import pandas as pd
import pytest

import mveeg.encoding._pipeline as encoding_pipeline
from mveeg._dataset.store import DatasetBuilder
from mveeg._results.store import subject_state, table_exists
from mveeg.encoding import EncodingPipeline, init_pipeline, lkj, lognormal
from mveeg.encoding._engine import residual_basis
from mveeg.encoding._prepare import build_design, parse_formula
from mveeg.encoding._priors import LKJ, LogNormal, resolve_priors
from mveeg.encoding._slopes import FitSettings, design_transform, fit_bin, subject_statistics
from mveeg.encoding._storage import RESULT_COLUMNS, SUBJECT_TABLES
from mveeg.prep import open_pipeline

# ---------------------------------------------------------------------------
# Formula grammar


def test_formula_parses_theory_subject_and_condition_terms():
    parsed = parse_formula(
        "a * b + c + (a + b | subject) + (1 | condition)",
        hierarchical=True,
        allowed_predictors={"a", "b", "c", "condition"},
    )
    assert parsed.components == ("a", "b", "a:b", "c")
    assert parsed.interactions == ("a:b",)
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


def test_subject_formula_rejects_subject_deviations():
    with pytest.raises(ValueError, match="estimate_hierarchical_slopes"):
        parse_formula("a + (a | subject)", hierarchical=False)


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


# ---------------------------------------------------------------------------
# Numerical units


def _settings(**kwargs):
    base = dict(
        level="subject",
        components=("a", "b"),
        random=(),
        correlated=False,
        condition=None,
        priors={"component": lognormal()},
        bf_tests=(),
        bf_method="draws",
    )
    return FitSettings(**{**base, **kwargs})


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
        settings=_settings(),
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


def test_pipeline_is_lazy_and_has_only_the_slope_lifecycle(tmp_path, monkeypatch):
    dataset = _build_dataset(tmp_path / "dataset", ["001"])

    def fail_read(*args, **kwargs):
        raise AssertionError("init_pipeline must not load epochs")

    monkeypatch.setattr(mne, "read_epochs", fail_read)
    pipeline = init_pipeline(dataset)
    assert isinstance(pipeline, EncodingPipeline)
    assert pipeline.transform_metadata(a=lambda frame: frame["condition"].eq("A")) is pipeline
    assert pipeline.select_trials(qc=None) is pipeline
    assert pipeline.prepare_epochs(crop=None) is pipeline
    for removed in ("setup_model", "setup_cv", "encode"):
        assert not hasattr(pipeline, removed)
    with pytest.raises(TypeError):
        init_pipeline(open_pipeline(dataset))
    for invalid in (12.5, True, 0):
        with pytest.raises(ValueError, match="whole number of milliseconds"):
            pipeline.prepare_epochs(time_bin=invalid)


# ---------------------------------------------------------------------------
# estimate_subject_slopes


def test_subject_slopes_write_the_documented_tables(tmp_path):
    dataset = _build_dataset(tmp_path / "dataset", ["001"])
    file = tmp_path / "subject.duckdb"
    pipeline = _pipeline(dataset)
    assert (
        pipeline.estimate_subject_slopes(
            formula="a + b + (1 | condition)",
            prior={"condition": lognormal(median=1.0, factor=5)},
            bf_tests=["component"],
            file=file,
            seed=3,
            progress=False,
        )
        is None
    )
    assert _tables(file) == {
        "analysis",
        "subjects",
        "priors",
        "trials",
        "predictors",
        "channels",
        "time_bins",
        "patterns_subjects",
        "sizes_subjects",
        "bayes_factors_subjects",
        "diagnostics_subjects",
        "design_diagnostics",
    }
    for table in (
        "patterns_subjects",
        "sizes_subjects",
        "bayes_factors_subjects",
        "diagnostics_subjects",
        "design_diagnostics",
    ):
        assert _columns(file, table) == RESULT_COLUMNS[table]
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
        patterns = connection.execute(
            "SELECT predictor, channel, mean FROM patterns_subjects WHERE time = 25"
        ).df()
        cz = patterns.set_index(["predictor", "channel"])["mean"]
        assert cz["b", "Cz"] == pytest.approx(6.0, abs=1.5)
        config = json.loads(
            connection.execute("SELECT config::VARCHAR FROM analysis").fetchone()[0]
        )
        assert connection.execute("SELECT seed FROM analysis").fetchone()[0] == 3
    assert config["analysis"] == "subject_slopes"
    assert config["prior"] == {
        "component": {"distribution": "lognormal", "median": 0.5, "factor": 10.0},
        "condition": {"distribution": "lognormal", "median": 1.0, "factor": 5.0},
    }
    assert config["sampler"]["n_steps"] == 1000 and config["sampler"]["n_proposals"] == 5000
    assert config["bf_tests"] == ["component"] and config["bf_method"] == "draws"


def test_subject_slopes_without_bf_tests_have_no_bf_table(tmp_path):
    dataset = _build_dataset(tmp_path / "dataset", ["001"])
    file = tmp_path / "subject.duckdb"
    _pipeline(dataset).estimate_subject_slopes(formula="a + b", file=file, progress=False)
    assert "bayes_factors_subjects" not in _tables(file)
    with duckdb.connect(str(file), read_only=True) as connection:
        assert connection.execute("SELECT class FROM priors").fetchall() == [("component",)]


def test_subject_slopes_add_subjects_and_reject_setting_changes(tmp_path):
    dataset = _build_dataset(tmp_path / "dataset", ["001"])
    file = tmp_path / "subject.duckdb"
    pipeline = _pipeline(dataset)
    arguments = {"formula": "a + b", "file": file, "progress": False}
    pipeline.estimate_subject_slopes(**arguments)
    query = "SELECT * FROM patterns_subjects WHERE subject_index='001' ORDER BY ALL"
    with duckdb.connect(str(file), read_only=True) as connection:
        original = connection.execute(query).df()

    _build_dataset(dataset, ["002"], reused=["001"])
    pipeline.estimate_subject_slopes(**arguments)
    with duckdb.connect(str(file), read_only=True) as connection:
        assert connection.execute(
            "SELECT subject_index, status FROM subjects ORDER BY subject_index"
        ).fetchall() == [("001", "complete"), ("002", "complete")]
        pd.testing.assert_frame_equal(original, connection.execute(query).df())

    with pytest.raises(ValueError, match="incompatible analysis settings"):
        pipeline.estimate_subject_slopes(**{**arguments, "formula": "a"})
    with pytest.raises(ValueError, match="incompatible analysis settings"):
        pipeline.estimate_subject_slopes(**arguments, prior={"component": lognormal(median=1)})
    pipeline.estimate_subject_slopes(**{**arguments, "formula": "a", "recompute": "all"})
    with duckdb.connect(str(file), read_only=True) as connection:
        assert connection.execute(
            "SELECT DISTINCT predictor FROM patterns_subjects"
        ).fetchall() == [("a",)]


def test_subject_slopes_validate_arguments(tmp_path):
    pipeline = _pipeline(_build_dataset(tmp_path / "dataset", ["001"]))
    file = tmp_path / "x.duckdb"
    cases = [
        ({"formula": "a + (a | subject)"}, ValueError, "estimate_hierarchical_slopes"),
        ({"bf_tests": ["population"]}, ValueError, "no bf_tests"),
        ({"bf_tests": "component"}, TypeError, "list"),
        ({"bf_method": "sddr"}, ValueError, "bf_method"),
        ({"recompute": "sometimes"}, ValueError, "recompute"),
        ({"prior": {"random": lognormal()}}, ValueError, "no prior class"),
        ({"seed": -1}, ValueError, "seed"),
    ]
    for arguments, error, message in cases:
        with pytest.raises(error, match=message):
            pipeline.estimate_subject_slopes(
                **{"formula": "a + b", "file": file, "progress": False, **arguments}
            )


def test_failed_subject_has_no_partial_result_rows(tmp_path):
    dataset = _build_dataset(tmp_path / "dataset", ["001"])
    file = tmp_path / "failed.duckdb"
    with pytest.raises(RuntimeError, match="preparation failed for subject 001"):
        _pipeline(dataset).estimate_subject_slopes(formula="a + missing", file=file, progress=False)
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
def test_subject_slopes_stop_after_first_failure(tmp_path, monkeypatch, function, phase, reason):
    dataset = _build_dataset(tmp_path / "dataset", ["001", "002", "003"])
    file = tmp_path / "subject.duckdb"
    original = getattr(encoding_pipeline, function)
    calls = []

    def fail_second(*args, **kwargs):
        subject = kwargs.get("subject") or (calls[-1] if calls else None)
        if function == "fit_bin":
            subject = "002" if len(calls) >= 2 else "001"
            calls.append(subject)
            if subject == "002":
                raise ValueError(reason)
            return original(*args, **kwargs)
        calls.append(subject)
        if subject == "002":
            raise ValueError(reason)
        return original(*args, **kwargs)

    monkeypatch.setattr(encoding_pipeline, function, fail_second)
    with pytest.raises(RuntimeError, match=f"{phase} failed for subject 002: {reason}"):
        _pipeline(dataset).estimate_subject_slopes(formula="a + b", file=file, progress=False)
    assert subject_state(file)["001"][0] == "complete"
    assert subject_state(file)["002"][0] == "failed"
    assert "003" not in subject_state(file)


@pytest.mark.parametrize("recompute", ["never", "changed", "all"])
def test_subject_exclusions_obey_recompute(tmp_path, monkeypatch, recompute):
    dataset = _build_dataset(tmp_path / "dataset", ["001", "002"])
    pipeline = _pipeline(dataset)
    file = tmp_path / "subject.duckdb"
    arguments = {"formula": "a + b", "file": file, "progress": False}
    pipeline.estimate_subject_slopes(**arguments)
    before = subject_state(file)
    open_pipeline(dataset).select_subjects(exclude={"001": "poor signal"})
    original = encoding_pipeline._prepare_subject

    def prepare_included(*args, **kwargs):
        assert kwargs["subject"] == "002"
        assert recompute == "all", "Changing exclusions must not recompute other subjects."
        return original(*args, **kwargs)

    monkeypatch.setattr(encoding_pipeline, "_prepare_subject", prepare_included)
    pipeline.estimate_subject_slopes(**arguments, recompute=recompute)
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


# ---------------------------------------------------------------------------
# estimate_hierarchical_slopes


def test_hierarchical_slopes_write_the_documented_tables(tmp_path):
    dataset = _build_dataset(tmp_path / "dataset", ["001", "002", "003"])
    file = tmp_path / "hierarchical.duckdb"
    pipeline = _pipeline(dataset)
    pipeline.estimate_hierarchical_slopes(
        formula="a + b + (a + b | subject) + (1 | condition)",
        prior={"random_correlation": lkj(2)},
        bf_tests=["population", "random", "individual", "random_correlation"],
        file=file,
        seed=5,
        progress=False,
    )
    expected = {
        "patterns_population",
        "patterns_subjects",
        "deviations_subjects",
        "sizes_population",
        "consistency_population",
        "similarity_population",
        "bayes_factors_population",
        "noise_scales_subjects",
        "diagnostics_population",
    }
    support = {"analysis", "subjects", "priors", "trials", "predictors", "channels", "time_bins"}
    assert _tables(file) == expected | support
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
        assert connection.execute(
            "SELECT class, eta FROM priors WHERE distribution = 'lkj'"
        ).fetchall() == [("random_correlation", 2.0)]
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
    pipeline.estimate_hierarchical_slopes(
        formula="a + b", bf_tests=["population"], bf_method="bridge", file=file, progress=False
    )
    tables = _tables(file)
    assert "deviations_subjects" not in tables and "consistency_population" not in tables
    file = tmp_path / "independent.duckdb"
    pipeline.estimate_hierarchical_slopes(
        formula="a + b + (a || subject)", bf_tests=["random"], file=file, progress=False
    )
    with duckdb.connect(str(file), read_only=True) as connection:
        assert connection.execute(
            "SELECT DISTINCT measure FROM similarity_population"
        ).fetchall() == [("population",)]
        assert connection.execute(
            "SELECT DISTINCT component FROM bayes_factors_population"
        ).fetchall() == [("a",)]
        assert connection.execute(
            "SELECT DISTINCT component FROM consistency_population"
        ).fetchall() == [("a",)]


def test_hierarchical_slopes_validate_arguments(tmp_path):
    pipeline = _pipeline(_build_dataset(tmp_path / "dataset", ["001"]))
    file = tmp_path / "x.duckdb"
    cases = [
        ({"recompute": "never"}, "no per-subject results"),
        ({"bf_tests": ["random"]}, "need subject deviations"),
        ({"formula": "a + b + (a + b || subject)", "bf_tests": ["random_correlation"]}, "'||'"),
        ({"formula": "a + b + (a | subject)", "bf_tests": ["random_correlation"]}, "at least two"),
        ({"bf_tests": ["component"]}, "no bf_tests"),
        ({"prior": {"random_correlation": lkj()}}, "no prior class"),
    ]
    for arguments, message in cases:
        with pytest.raises(ValueError, match=message):
            pipeline.estimate_hierarchical_slopes(
                **{"formula": "a + b", "file": file, "progress": False, **arguments}
            )


def test_hierarchical_recompute_reuses_and_refits_whole(tmp_path, monkeypatch):
    dataset = _build_dataset(tmp_path / "dataset", ["001", "002"])
    pipeline = _pipeline(dataset)
    file = tmp_path / "hierarchical.duckdb"
    arguments = {"formula": "a + b + (a | subject)", "file": file, "progress": False}
    pipeline.estimate_hierarchical_slopes(**arguments)
    seed = duckdb.connect(str(file), read_only=True).execute("SELECT seed FROM analysis").fetchone()

    def no_load(*args, **kwargs):
        raise AssertionError("unchanged data must reuse the fit")

    with monkeypatch.context() as patch:
        patch.setattr(encoding_pipeline, "_prepare_subject", no_load)
        pipeline.estimate_hierarchical_slopes(**arguments)

    with pytest.raises(ValueError, match="incompatible analysis settings"):
        pipeline.estimate_hierarchical_slopes(**arguments, bf_tests=["population"])

    _build_dataset(dataset, ["003"], reused=["001", "002"])
    pipeline.estimate_hierarchical_slopes(**arguments)
    with duckdb.connect(str(file), read_only=True) as connection:
        assert connection.execute("SELECT seed FROM analysis").fetchone() == seed
        assert (
            connection.execute(
                "SELECT COUNT(DISTINCT subject_index) FROM patterns_subjects"
            ).fetchone()[0]
            == 3
        )

    open_pipeline(dataset).select_subjects(exclude={"003": "poor signal"})
    pipeline.estimate_hierarchical_slopes(**arguments)
    assert sorted(subject_state(file)) == ["001", "002"]


def test_hierarchical_failure_writes_nothing(tmp_path, monkeypatch):
    dataset = _build_dataset(tmp_path / "dataset", ["001", "002"])
    pipeline = _pipeline(dataset)
    file = tmp_path / "hierarchical.duckdb"
    with pytest.raises(RuntimeError, match="preparation failed for subject 001"):
        pipeline.estimate_hierarchical_slopes(formula="a + missing", file=file, progress=False)
    assert not file.exists()

    def fail(*args, **kwargs):
        raise ValueError("synthetic model failure")

    monkeypatch.setattr(encoding_pipeline, "fit_bin", fail)
    with pytest.raises(ValueError, match="synthetic model failure"):
        pipeline.estimate_hierarchical_slopes(formula="a + b", file=file, progress=False)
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
        pipeline.estimate_hierarchical_slopes(
            formula="a + b + (1 | condition)", file=tmp_path / "x.duckdb", progress=False
        )
