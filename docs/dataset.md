# Dataset and metadata contract

Prepared and preprocessed data live in explicit, independent dataset roots.
There is no active or latest dataset. `prep.open_pipeline(root)` returns a
lightweight `DatasetPipeline` for one root.

## Identity

Every epoch is identified by:

```text
subject_index + epoch_index
```

`subject_index` is stored as a string and `epoch_index` as a zero-based integer
within each saved subject. These names are reserved. Experiment columns named
`subject`, `participant`, or `trial` are ordinary metadata and are retained. A
redundant `subject` alias may be omitted from model trials only when it exactly
duplicates `subject_index`.

The same identity appears in the FIF metadata, trial tables, artifact
sidecars, the manifest, and DuckDB outputs. Dataset loading checks that the
FIF identity and the trial table list the same epochs in the same order, and
joins artifact state by identity rather than row position.

## Files and schema

Dataset schema 3 contains:

- `manifest.tsv`, one row per subject;
- `provenance.json`, dataset schema, pipeline, task, stage, trial-column
  schema, and optional gaze geometry;
- `dataset_description.json`, task and stage summary;
- per subject, in `sub-<id>/`: an epochs FIF, a trial table
  (`sub-<id>_task-<task>_trials.parquet`), and an EEG JSON;
- an optional quality/artifact TSV per subject;
- optional `subject_selection.tsv`, the complete dataset-level exclusion list.

The folders are not BIDS: there is no `eeg/` level, and every path is read
from the manifest.

## Trial table

Each subject's trial table is stored once, as Parquet, with one row per epoch:
`subject_index`, `epoch_index`, then the experiment's trial columns. The FIF
file keeps only the two identity columns. `DatasetPipeline.load_epochs()`
attaches the trial table as `epochs.metadata`.

Every trial column has one of four nullable types, recorded in
`provenance.json` as `trial_columns`:

| Type | Loaded as | Example |
|---|---|---|
| `text` | pandas `string` | `"0042"`, `"007"`, `"s"` |
| `integer` | pandas `Int64` | set size, accuracy with a missing response |
| `float` | NumPy `float64` | reaction time |
| `boolean` | pandas `boolean` | `gaze_available` |

The type comes from the column's pandas dtype, never from its text, so a digit
string stays text and keeps leading zeros. Lists, dicts, dates, and mixed
values are rejected; convert them first, for example to text.

All subjects in a dataset must satisfy the same schema, checked when the
dataset is built:

- the same trial columns. Their order may differ between subjects; every
  subject is read back in the dataset's recorded order;
- the same type in every subject that has values in a column. A column with
  no values in a subject is untyped there and matches any type;
- names that are unique ignoring case (`RT` and `rt` cannot both
  exist) and are not `subject_index` or `epoch_index`.

mveeg does not add, drop, rename, or cast trial columns to make subjects
agree. A disagreement stops the build and names both sides, for example
`Trial column 'resp' has inconsistent types: integer in 4002, text in 4001.`
Fix it where the table is made: in the converter for external data, or with
`transform_metadata()`. pandas stores an integer column with missing values as
float; read such files with `pd.read_csv(..., dtype_backend="numpy_nullable")`
(raw preprocessing already does) or cast with `.astype("Int64")`. Changing a
column's type after subjects are built requires rebuilding every subject.

Datasets written by mveeg 0.4.0 (schema 2) are rejected. Convert each root once
with the private helper `mveeg._dataset.migrate.migrate_schema2(root)`,
prepared roots before the preprocessed roots built from them; it keeps artifact
sidecars, review decisions, AutoReject state, and subject selections, and
recomputes nothing.

The manifest records `subject_index`, task, stage, epoch/channel/time geometry,
relative paths, the subject input fingerprint, and the dataset pipeline
fingerprint. Paths in the manifest are authoritative; readers do not discover
unlisted sidecars.

`DatasetPipeline` provides subject enumeration, path lookup, epoch loading,
gaze configuration, preprocessing, artifact labeling, artifact review, and
subject selection.
`DatasetBuilder` remains private because partial dataset construction is not a
public workflow.

## Metadata transforms

Raw, External, Decoding, and Encoding expose the same API:

```python
pipeline.transform_metadata(
    a=lambda frame: frame["condition"].isin(["A", "AB"]).astype(float),
    b=lambda frame: frame["condition"].isin(["B", "AB"]).astype(float),
    interaction=lambda frame: frame["a"] * frame["b"],
)
```

Variables run in keyword order, so a later variable may use an earlier one.
Each function must return either one scalar or one trial-aligned column. A
DataFrame, a differently sized sequence, or an attempt to replace
`subject_index`/`epoch_index` is rejected.

Model pipelines fingerprint the actual derived values per subject. The raw
pipeline also computes transformed values before a `changed` decision, so a
same-named transform with different output is rebuilt.

## Publication and recomputation

Dataset writes stage all changed subjects and root metadata before replacing
the live root. A failed multi-subject build leaves the previous dataset intact.
Interrupted publication is recovered when the dataset is next opened.

- `never` reuses existing complete subjects and warns about changed inputs;
- `changed` writes subjects whose input fingerprint changed;
- `all` writes the selected cohort regardless of saved fingerprints.

Changes to a global pipeline cannot silently mix incompatible subjects. A
cohort-level rebuild must cover every existing subject in that root.

## Provenance

Fingerprints accept only stable JSON-like values, `pathlib.Path`, and NumPy
arrays/scalars. Missing values (NaN, `pd.NA`, `pd.NaT`) are stored as `null`,
infinities as `"inf"`/`"-inf"`, and integer mapping keys as strings, so
metadata with missing trial values can be fingerprinted. Callables, sets, and
arbitrary objects are rejected; there is no `repr()` fallback.

The package version has one source of truth, `pyproject.toml`. Dataset schema
changes only when the stored format becomes incompatible; it does not track
ordinary package releases.

## Subject exclusion contract

`DatasetPipeline.select_subjects(exclude={subject_index: reason})` atomically
replaces `subject_selection.tsv`. Its ordered columns are `subject_index`
(string) and `reason` (string), with one row per excluded subject. The file
uses UTF-8 TSV with standard quoting. An absent, zero-length, or header-only
file excludes nobody. Invalid columns, malformed rows, and duplicate
normalized indices are rejected by model readers. Indices absent from the
manifest (for example a subject later removed from the dataset) are ignored
with a warning.

Selection is independent of the dataset's manifest and signal files.
`subject_indices` continues to enumerate every manifest subject, and excluded
data remain loadable. The list belongs only to this root and is preserved
when its existing dataset files are rebuilt; it is not inherited by a new
output root. Review the reasons again if preprocessing changes the data on
which the exclusion decision was based. See [quality](quality.md#subject-selection-after-review)
for the post-review workflow and [results](results.md#dataset-level-subject-exclusions)
for saved-result behavior.

## Several datasets in one analysis

`decoding.init_pipeline()` and `encoding.init_pipeline()` accept a list of
dataset roots, for example groups or experiments prepared separately:

```python
pipeline = encoding.init_pipeline(["data/exp1/prepared", "data/exp2/prepared"])
```

The subjects of all roots are analyzed as one cohort. The roots must share
task, stage, and trial columns (a column that has no values in one root may
have any type there), and a `subject_index` may appear in only one root. Each
root's `subject_selection.tsv` applies to its own subjects. The result file
stores the list of roots; each subject's input fingerprint includes its own
root's pipeline fingerprint.
