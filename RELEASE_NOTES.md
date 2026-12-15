# mveeg 0.5.0

mveeg 0.5.0 replaces encoding with Bayesian pattern models. `fit_subjects()`
and `fit_group()` fit one multivariate regression of EEG on the researcher's
codes per time bin, for each subject alone or as one group model with
population patterns and subject deviations. They report pattern sizes,
similarity, R² and Bayes factors, including evidence for the absence of an
effect. Pattern expression returns as `estimate_expression()`, with
`test_hypothesis()` for condition comparisons across subjects. Analyses can
now take several datasets at once. Encoding code and result files from 0.4.x
do not carry over: scripts must move to the new methods, and result files
must be recomputed.

## Changed

- **Breaking:** encoding's `setup_model()` and `encode()` are removed, with no
  alias, along with the OLS, ridge and orthogonal fits, the code-0 reference
  tables (`referenced_pattern_expression`, `expression_references`,
  `expression_reference_trials`, `referenced_generalization`) and their views.
  The lifecycle is `transform_metadata()` → `select_trials()` →
  `prepare_epochs()` → `fit_subjects()` / `fit_group()`, and for expression
  `setup_cv()` → `estimate_expression()` → `test_hypothesis()`.
- **Breaking:** encoding result schema 3. Files written by 0.4.x (schema 1)
  are rejected; write to a new file or pass `recompute="all"`. Tables are named
  `<thing>_population` and `<thing>_subjects`; see `docs/encoding.md`.
- **Breaking:** encoding formulas reject interaction terms (`a:b`, `a * b`),
  which 0.4.x accepted. Each formula term is a component with its own
  pattern, and a product's pattern changes with the coding. Give a predicted
  conjunction pattern its own code in `transform_metadata()`, and test
  interactions of expression with `test_hypothesis()`, whose `formula` still
  accepts products.
- **Breaking:** new dependency `scipy>=1.13`.
- Encoding `setup_cv()` gains `expression_only`, for trials that are scored
  but never used for fitting, for example conditions whose codes are undefined.
- Decoding `setup_cv()` rejects `True`/`False` as CV integers or seed, and
  `recompute="all"` now replaces a decoding file of any other schema (and its
  views), as encoding already did. Decoding result files keep schema 2 and
  are reused.
- Raw input files that are symlinks pointing inside the input folder (for
  example git-annex) now record the link's path rather than the target's, so
  those subjects are rebuilt once.

## New

- **Group and subject pattern models:** `fit_group()` fits one joint model of
  all subjects' trials (not a second-level analysis of subject fits), and
  `fit_subjects()` fits each subject alone and saves subjects one at a time.
  The formula uses lme4 notation: `(… | subject)` gives correlated subject
  deviations, `(… || subject)` independent ones, no subject term gives
  population patterns only, and `(1 | column)` adds condition patterns
  orthogonal to the theory. There is no default formula.
- **Priors:** `lognormal(median=, factor=)` on pattern sizes (default median
  0.5 µV per code SD, factor 10), `lkj(eta=)` on correlations (default
  `lkj(1)`), and `constant(0)` for independent population patterns, passed as
  `prior={class: ...}`.
- **Bayes factors**, chosen by name with `bf_tests` (none by default):
  `population`, `random`, `individual`, `random_correlation` and
  `population_correlation` for the group model; `component` for subject fits.
  `bf_method="draws"` (default) uses the full model's draws, plus one extra
  fit per component for `individual`; `"bridge"` fits each reduced model.
  A warning recommends `"bridge"` for correlation BFs you report.
- **Effect sizes:** total R² and, per component, unique and marginal R²
  (`r2_population`, with population and individual levels, and
  `r2_subjects`); marginal minus unique is the part a component shares with
  the others. Also pattern sizes and pattern similarity between components
  (`similarity_population`).
- **Sampler length:** `warmup` (default 500, discarded) and `iterations`
  (default 1000, kept) in `fit_subjects()`, `fit_group()` and
  `test_hypothesis()`. With three or more components, a warning recommends
  more than the default 1000 iterations. Every fit records its effective
  number of draws.
- **Pattern expression:** `estimate_expression()` scores every held-out trial
  on its subject's least-squares patterns, in units of the subject's trial
  noise. `generalization=True` adds train × test time scores per condition
  (`generalization_subjects`).
- **Hypotheses on expression:** `test_hypothesis()` tests a linear hypothesis
  on factor levels (`"COLOR - NUMBER > 0"`) or formula terms, with `by`,
  `conditions` and `segments`, in a trial-level hierarchical model per bin or
  segment. `=` gives a BF, `>` and `<` a posterior probability. It returns a
  data frame with sampler diagnostics and saves nothing.
- **Several datasets in one analysis:** `decoding.init_pipeline()` and
  `encoding.init_pipeline()` accept a list of dataset roots, analyzed as one
  cohort. The roots must share task, stage and trial columns, and subject
  indices must be unique across them.

## Fixed

- `ExternalPipeline.make_epochs()` ignores `event_id` codes a subject lacks,
  so one study-wide `event_id` works for every subject.
- A dataset whose subject folders are symlinks to data stored elsewhere no
  longer fails at the first fit.
- Epochs without electrode positions no longer print an MNE layout warning per
  subject.
- Encoding fits no longer print spurious NumPy floating-point warnings on
  macOS (Apple Accelerate).
