# Common DuckDB result contract

Decoding and Encoding write independent DuckDB files and keep their scientific
schemas separate. They share only transaction handling, subject state,
failure recording, exact-column checks, and support-table mechanics.

## Versions and state

Each `analysis` table contains separate columns:

- `schema_version`, the incompatible result-format version;
- `mveeg_version`, the package version that created the analysis.

Decoding result schema is currently 2 and Encoding result schema is currently
2 (mveeg 0.5.0, Bayesian slopes and expression). Schema versions change only for incompatible
stored-format changes. An Encoding file of another schema must be written to a
new file or replaced with `recompute="all"`.

Both files contain:

```text
subjects(subject_index, status, fingerprint, reason, updated)
```

Status is `pending`, `complete`, or `failed`. Before recomputation, stale rows
for that subject are deleted and the subject is marked pending. All trials,
scientific results, and the final complete state are committed in one
transaction. Failures retain a reason and no partial result rows.
Preprocessing, Decoding, and Encoding stop on the first unhandled subject
error. Result-producing model APIs record the failure before raising it;
staged preprocessing datasets are aborted before the error is raised.
`encoding.estimate_hierarchical_slopes()` is the exception: it pools all
subjects into one fit, written in one transaction together with every
subject's `complete` row, so a failure writes nothing and leaves an existing
result unchanged.

## Trials and fixed tables

`trials` always begins with `subject_index, epoch_index` followed by the
analysis-specific role columns (Encoding expression files add `fold`; slope
files have none). Remaining experimental metadata is dynamic and preserves
its post-transform order. Decoding may restrict these dynamic columns
with `store_metadata`; the fixed identity and role columns remain unchanged.
Column types follow the dataset's [trial table](dataset.md#trial-table). Before
fitting each subject, encoding and decoding check its trial rows against the
saved `trials` table: names must be unique ignoring case, and every column must
keep the type earlier subjects saved, including columns added by
`transform_metadata()`. A mismatch stops that subject before any model work
instead of being cast when the rows are inserted.

Scientific result tables have explicit, analysis-specific columns and order.
Writers reject missing, extra, or reordered fixed columns. Support tables such
as channels, time bins, predictors, and classifier geometry must match between
subjects in the same result file. Values are compared after the DuckDB round
trip, so dtype differences and float rounding are ignored. Channels are matched
by name, so subjects may store them in a different order.

See [Decoding](decoding.md) and [Encoding](encoding.md#duckdb-tables) for
their full tables. Encoding writes three kinds of files: per-subject results
from `estimate_subject_slopes()`, one pooled result from
`estimate_hierarchical_slopes()`, and per-subject trial scores from
`estimate_expression()`. Table names ending in `_population` hold
population-level results and names ending in `_subjects` one row per subject.

## Channel coordinates

`channels(channel, x, y)` uses MNE's public `mne.channels.make_eeg_layout()`
API. Coordinates are layout-box centers, reordered to the saved EEG channel
order, checked for finite values, and normalized independently to `[0, 1]` on
both axes. A constant axis is centered at `0.5`. They are unitless plotting
coordinates, not head-space distances.
Epochs without electrode positions still run; their `x` and `y` are NaN.

## Incremental execution

Each analysis fingerprints its complete scientific configuration. A changed
configuration requires `recompute="all"` or a different result file. The
mveeg version and the dataset location are stored in the configuration as
provenance but excluded from the fingerprint, so upgrading mveeg or moving a
dataset (for example from a laptop to a cluster) keeps existing result files
compatible. Files written by earlier releases are checked against their stored
configuration and their fingerprint is updated in place.

Result paths without a `.duckdb` suffix get one appended, so
`results/load_tmin-0.2` becomes `results/load_tmin-0.2.duckdb`.

- `never` reuses complete subjects and computes missing/failed subjects;
- `changed` also recomputes subjects whose dataset files or derived metadata changed;
- `all` recomputes every requested subject and may reset an incompatible configuration.

`encoding.estimate_hierarchical_slopes()` has no `never`: its fit is reused or
refitted whole. `changed` reuses it when the settings and every subject's
input fingerprint are unchanged and refits when the subject set or any
subject's data changed; `all` always refits.

Generated seeds are stored and reused by later compatible runs. Decoding and
Encoding deliberately retain their own subject-seed/RNG algorithms because
they are independent analyses.

## Dataset-level subject exclusions

Encoding and decoding read the input dataset's `subject_selection.tsv` on
every execution. Excluded subjects are skipped before data loading, derived
metadata evaluation, fingerprinting, or fitting. Exclusion decisions do not
change the analysis configuration fingerprint or force other subjects to
recompute.

| `recompute` | Existing rows for an excluded subject | New computation |
| --- | --- | --- |
| `never` | Retained | Skipped |
| `changed` | Deleted | Skipped |
| `all` | Deleted | Skipped |

For `encoding.estimate_hierarchical_slopes()`, excluding or restoring a
subject changes the pooled subject set, so `changed` and `all` refit the whole
model without that subject; with everyone excluded, the run warns and leaves
the file unchanged.

Deletion removes that subject's rows from every model-specific subject table
and from `subjects` in one transaction; shared classifier, channel, component,
and time-bin definitions remain. Selection changes take effect in an existing
result file only when that analysis is run again. With `never`, saved results
can therefore still contain excluded subjects. Other analysis-setting
compatibility checks continue to apply, including a full reset for incompatible
settings with `all`.

When a subject is restored, missing results are computed and retained results
follow the existing recomputation rules. When everyone is excluded, the run
performs any required cleanup, warns, and returns `None`, even for a new empty
result store.
