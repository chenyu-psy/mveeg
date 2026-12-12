# mveeg 0.4.1

mveeg 0.4.1 stores each subject's trial table once, as typed Parquet (dataset
schema 3), makes `method="orthogonal"` the default for encoding, and adds
temporal generalization to encoding. Despite the patch version, this release
has breaking changes: datasets written by 0.4.0 must be converted once before
use, and encoding result files must be recomputed with `recompute="all"`.
Decoding result files keep their format and refit each subject once after the
conversion.

## Changed

- **Breaking:** dataset schema 3. Each subject's trial table is stored once,
  as typed Parquet (`sub-<id>_task-<task>_trials.parquet`, manifest column
  `trials_path`), replacing `events.tsv`; the FIF metadata keeps only
  `subject_index` and `epoch_index`; subject files sit directly in `sub-<id>/`
  without an `eeg/` folder. Text such as `"0042"` or `"007"` now survives saving
  (schema 2 read it back as a number and then rejected its own dataset).
  Schema 2 datasets are rejected; convert each root once with
  `mveeg._dataset.migrate.migrate_schema2(root)` (prepared before preprocessed),
  which keeps artifact sidecars and manual review decisions and recomputes
  nothing. Saved result files stay valid; `recompute="changed"` refits each
  subject once afterwards because dataset files changed.
- **Breaking:** all subjects in a dataset must have the same trial columns,
  in the same order, with one type per column, and names unique ignoring case.
  Builds stop at the first disagreement and name both sides, instead of failing
  later during encoding or decoding. Integer and boolean trial columns load as
  pandas nullable dtypes (`Int64`, `boolean`), so a missing value no longer
  turns them into floats; raw preprocessing reads behavior files the same way.
  Code that relied on `NaN > 0` being `False` now sees a missing value.
- Encoding and decoding check each subject's trial rows against the saved
  `trials` table before fitting.
- **Breaking:** encoding result files written by earlier releases must be
  recomputed with `recompute="all"`. Running an existing script against one
  reports incompatible analysis settings, because the analysis configuration
  now records the orthogonal default and the automatic reference rule below.
  Encoding refits quickly (about 2 s per subject in a 939-trial, 31-channel
  dataset, most of it loading).
- **Breaking:** encoding now uses `method="orthogonal"` by default. It fits
  condition means, so its component patterns are identified by the data rather
  than by the ridge penalty ratio. Ridge remains available with
  `setup_model(method="ridge")` and is required when a component varies within
  a condition; the orthogonal method stops with an error that says so. Add
  `setup_model(method="ridge")` to reproduce results from earlier releases.
- Encoding now stops with an error when formula components are aliased with
  each other or with the intercept in a subject's training trials or in any
  training fold. The message names each relation, such as
  `interaction = color + number - intercept`. Earlier releases fitted these
  designs and only recorded the rank deficiency in `design_diagnostics`, but the
  patterns of aliased components were set by the ridge penalties rather than by
  the data. Formulas without aliased components give the same results as
  before.

## New

- `load_behavior(..., columns=[...])` keeps only the listed behavior columns,
  in that order (default: all columns). A listed column missing from a
  subject's files stops the build.
- Add explicit `setup_model(method="orthogonal", weights=...)` for denoised
  condition-space decomposition with theoretical-orthogonal residual patterns.
  The orthogonal method defaults to an
  unpenalized component block (`component=0.0`), so its theoretical patterns do
  not depend on code scale; its condition penalty only rescales residual
  condition patterns. Document estimator-specific penalty scales, identifiable
  condition codes, and paired synthetic accuracy tradeoffs.
- Encoding automatically references every component whose condition design
  contains code 0: per fold and time, the mean held-out expression of code-0
  trials is subtracted, so 0 means "same as code-0 trials". Raw expression and
  condition differences are unchanged. Three new tables
  (`referenced_pattern_expression`, `expression_references`,
  `expression_reference_trials`) and two views hold the referenced scores,
  offsets, and the trials behind each offset.
- `encode(..., generalization=True)` applies each fold model fitted at one
  time bin to its held-out trials at every other time bin. Trial-weighted
  condition means go to the new `generalization` table and, for referenced
  components, `referenced_generalization`; the diagonal reproduces same-time
  expression. The analysis configuration always records the setting, so
  encoding files written before this change need `recompute="all"`.
