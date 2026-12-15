# Encoding: Bayesian pattern analysis

Encoding asks how coded properties of a trial (for example, how many colors
and numbers were shown, or the memory load) are expressed in the EEG
topography at each time bin. For every component code, mveeg estimates a
*pattern*: one value per channel, in µV per unit of the code. Patterns are
estimated with a Bayesian linear model, and Bayes factors (BFs) test whether
patterns are present.

Two analyses share one model and one formula grammar:

- `fit_group()` pools all subjects in one hierarchical
  (multilevel, linear mixed) model. Use it for population-level conclusions.
- `fit_subjects()` fits each subject alone. Use it for
  per-participant estimates and analyses, for example to screen
  participants.

Pattern expression uses the subject formula, without its priors:

- `estimate_expression()` scores every trial on its subject's patterns,
  cross-validated, to show how strongly each condition expresses a pattern.
- `test_hypothesis()` tests a comparison of conditions on those scores across
  subjects.

## Lifecycle

`encoding.init_pipeline()` binds an analysis to one prepared or preprocessed
mveeg dataset root, or to a list of them
([several datasets](dataset.md#several-datasets-in-one-analysis)). Initialization validates the manifest but does not load
EEG data. The setup methods only record settings; the `estimate_*` call loads
the data, fits, and writes one DuckDB file. The `estimate_*` methods return
`None`.

```python
from mveeg import encoding

pipeline = encoding.init_pipeline("data/preprocessed")
pipeline.transform_metadata(
    color=lambda x: x["color_count"].gt(0).astype(float),
    number=lambda x: x["number_count"].gt(0).astype(float),
    load=lambda x: (x["color_count"] + x["number_count"] - 1).astype(float),
)
pipeline.select_trials(qc="final_status", keep=["accepted"], exclude={})
pipeline.prepare_epochs(crop=(-0.3, 2.2), time_bin=50)
pipeline.fit_group(
    formula="color + number + load + (color + number + load | subject)",
    prior=None,
    bf_tests=["population", "random", "individual"],
    bf_method="draws",
    warmup=500,
    iterations=1000,
    file="results/group.duckdb",
    recompute="changed",
    seed=None,
    n_jobs=4,
    progress=True,
)
```

`transform_metadata()` evaluates its keyword functions in order after artifact
fields are merged by `subject_index + epoch_index`. Each function returns one
scalar or trial-aligned column. Create every numeric code here; the formula
does not code categories. Derived values, not callable names, enter each
subject's input fingerprint.

`select_trials()` handles QC eligibility and metadata exclusions. Every
selected trial enters the fit, so exclude trials that should not inform the
patterns, for example
`select_trials(exclude={"probe_cond": ["SS4/MIXED-COLOR", "SS4/MIXED-NUMBER"]})`.
Codes must be finite in every selected trial.

`prepare_epochs()` crops in seconds, averages EEG into millisecond bins, and
removes requested channels. Each time bin is fitted separately. EEG enters the
model in µV; neither channels nor codes need to be standardized by the user.

Releases before 0.5.0 had `setup_model()` and `encode()` (ridge or
orthogonal fits). They are removed in 0.5.0: the Bayesian pattern models replace the fits, and
`estimate_expression()` replaces held-out expression. `setup_cv()` remains and
configures the cross-validation of expression.

## The model

For each time bin, every subject's EEG is modeled as

```text
EEG_trial = subject intercept + sum_k code_k,trial x pattern_k + noise
```

- **Subject intercepts** are always estimated per subject (the data are
  centered within each subject), so overall amplitude differences between
  people never count as an effect.
- **Noise** is shared across channels with a full channel covariance, which is
  estimated from the data and integrated out. Each subject has their own noise
  level per bin; patterns are expressed relative to it, so a subject with
  twice the noise is assumed to show twice the signal. The estimated noise
  levels (geometric mean 1 across subjects) are saved in
  `noise_scales_subjects`.
- **Patterns** have a population part shared by everyone and, in the
  hierarchical model, a subject deviation for each component listed in the
  subject term. A subject's pattern is their noise level times (population
  pattern + deviation).

Patterns, deviations and the channel covariance are integrated analytically;
only the sizes of the patterns (and the correlations of deviations) are
sampled. The sampler is an ensemble MCMC (differential-evolution moves)
followed by bridge sampling. Every fit in a bin, including the reduced models
of `bf_method="bridge"` and the extra fits of the `individual` test, runs
`warmup` sampler steps (default 500), which are discarded, then keeps the
draws of `iterations` more (default 1000). Unlike brms's `iter`, `iterations`
does not include the warm-up. In simulated data with 1–5 components and
3–15 subjects, 250 warm-up steps gave the same results as 3000; with 1000
kept draws, interval ends were within about 4% of the interval width of
long-run values. With three or more components, use more than the
default 1000 iterations (a warning says so): in EEG data with five
components, 1000 kept draws left an evidence error of 0.27 log units against
long runs, and 2000 brought it to 0.09. Raise `warmup` when the chains may not
have settled, and `iterations` for more precise summaries.
`fit_subjects()`, `fit_group()` and
`test_hypothesis()` all take both. The other settings (5000 bridge proposals, three optimizer starts) are internal,
and all are recorded in `analysis.config`.

### Pooling

The two functions differ only in how subjects are combined:

| | `fit_subjects()` | `fit_group()` |
| --- | --- | --- |
| Model | one model per subject | one joint model of all subjects' trials, not a second-level analysis of subject fits |
| Pooling | none: each subject alone | partial: subjects inform each other |
| Population patterns | not estimated | estimated with uncertainty |
| Population BFs | none | `population`, `random`, `individual`, `random_correlation`, `population_correlation` |
| Per-subject BF | `component` | none |
| Saved | one subject at a time | one result for all subjects |

A model without a subject term pools completely (one pattern for everyone);
see [Formula](#formula).

## Formula

The formula lists component codes on the right-hand side only:

```python
formula = "color + number + load"
```

Only numeric additive terms are supported. A response (`y ~`), `0`/`-1`,
interaction terms (`a:b`, `a * b`), functions, powers and automatic category
coding are rejected.

Each term is a component with its own pattern, so there are no interaction
terms. If the theory predicts a pattern for a combination of codes, for
example a binding process active only when both features are stored, give it
its own code:

```python
pipeline.transform_metadata(
    color=lambda x: x["color_count"].gt(0).astype(float),
    number=lambda x: x["number_count"].gt(0).astype(float),
    binding=lambda x: x["color"] * x["number"],
)
formula = "color + number + binding"
```

To test whether a pattern's strength depends on another factor, use
[`test_hypothesis()`](#hypotheses-on-expression) on expression scores.

The component codes plus
the intercept must not be aliased in the selected trials: if, for example,
every condition shows color, number or both, `color + number - both` equals
the intercept and the patterns cannot be separated. mveeg stops with the exact
relation (`both = color + number - intercept`). The hierarchical fit checks
the pooled trials, the subject fit each subject's trials.

### Subject deviations (hierarchical only)

The subject term, in brms/lme4 notation, says which components may differ
between people:

| Formula | Meaning |
| --- | --- |
| `color + number` | population patterns only: everyone has the same pattern (complete pooling) |
| `color + number + (color + number \|\| subject)` | independent subject deviations |
| `color + number + (color + number \| subject)` | correlated subject deviations |
| `color + number + (color \| subject)` | deviations for color only |

Users always write the subject term; there is no default. Leaving it out is
allowed but assumes every person has exactly the population pattern, which
overstates the evidence for population patterns when people differ. Subject
deviations may cover a subset of the components but never a term that is not
also a population term. `(1 | subject)` adds nothing: intercepts are always per
subject.

With `|`, the deviations of two components may be correlated across people
(LKJ prior). This is needed for within-person similarity and the
`random_correlation` BF. `||` assumes independent deviations; it does not
force subject estimates to be uncorrelated, but within-person similarity is
not reported.

`fit_subjects()` rejects any subject term: it fits each subject
alone.

### Condition term `(1 | column)`

The components rarely explain every condition mean exactly. Leftover
condition differences that the theory does not predict count as trial noise
unless the formula names the condition column:

```python
formula = "color + number + load + (color + number + load | subject) + (1 | label)"
```

One condition term adds condition patterns at the population level and per
subject (brms would write `(1 | label) + (1 | subject:label)`). Unlike brms,
these condition patterns are kept orthogonal to the theory: they can absorb
only what the component codes cannot express, so the component patterns and
their BFs keep the same meaning with or without the term. The leftover space
is built from the full theory and every condition counts equally (unweighted
condition means), and it stays fixed when a BF removes a component.

When to include it:

- **Include it** when conditions may differ in ways the theory does not
  describe, for example in a factorial design whose codes do not cover every
  condition difference. Without it, those differences inflate the noise
  estimate. The noise estimate sets the µV scale of the prior and the metric
  of R² and similarity, so the term can change those results too.
- **Leave it out** when leftover condition differences are not of interest
  and are expected to be negligible.
- **Write the same condition term in every formula you compare**, so the
  noise estimates match.

Rules: codes must be constant within each condition (mveeg names the condition
otherwise), every subject must use the same codes for the same condition, and
the term needs more conditions than components plus one. Conditions are never
inferred from code combinations. Only `subject` and one condition column may
appear as grouping terms; other grouping terms, codes inside the condition
term, and `||` with a condition column are rejected. Trial-varying codes (for
example a per-trial covariate) cannot be combined with a condition term in
this version. Without a condition term they are allowed: the model is then a
trial-level regression, and no condition is needed.

## Priors

Each pattern has a Normal prior with the shape of the noise covariance and a
size: the RMS over channels of the pattern in µV per SD of its code. Sizes
have log-normal priors. The defaults are

```python
from mveeg.encoding import lkj, lognormal

prior = {
    "population": lognormal(median=0.5, factor=10),          # population patterns
    "random": lognormal(median=0.5, factor=10),              # SD of subject deviations
    "condition": lognormal(median=0.5, factor=10),           # condition patterns
    "random_correlation": lkj(1),                            # correlation of deviations
    "population_correlation": lkj(1),                        # correlation of population patterns
}
```

`median` is the prior median size in µV per code SD; `factor` is one prior SD
on the log scale (with `factor=10`, 68% of the prior lies between 0.05 and
5 µV per code SD). This is brms's `lognormal(-0.69, 2.30)` on the size, since
log(0.5) = -0.69 and log(10) = 2.30. µV are converted to each fit's units with
the pooled noise SD of the bin. `lkj(1)` is uniform over correlation
matrices; larger `eta` favors correlations near 0.

`population_correlation` (hierarchical, two or more components) lets the
population patterns of different components share electrodes a priori.
`constant(0)` instead fixes them as independent, which with a few subjects
pulls `population` similarity toward 0.

Pass only the classes you change; omitted classes keep their defaults:

```python
pipeline.fit_group(
    formula=formula,
    prior={"population": lognormal(median=1.0, factor=10)},
    bf_tests=["population"],
    file="results/group_prior_median1.duckdb",
)
```

Classes the formula does not contain are rejected (for example `random`
without a subject term). `fit_subjects()` has the classes
`component` (component patterns) and `condition`. Only `lognormal()` for sizes,
`lkj()` for correlations and `constant(0)` for `population_correlation` are
available. Arguments of `lognormal()` are
keyword-only, because brms's positional arguments mean the log-scale mean and
SD.

**Robustness check.** BFs depend on the prior; posterior patterns hardly do
when the data are informative. Refit with a smaller and a larger median (for
example 0.2 and 1.0 µV) into separate files and report whether conclusions
change. The full prior is saved in `priors` and `analysis.config`.

## Bayes factors

BFs are requested by name and are none by default; a fit without BFs gives
only the full model's posterior and is much faster. All BFs are natural-log
BFs: positive values favor the more complex model, `log_bf = 2.3` is a BF of
10, `log_bf = -2.3` is 1/10. Every test is computed for each component and
time bin.

### Hierarchical tests

Write a model by its two parts for one component: the first digit is the
population pattern, the second the subject deviations; every other component
keeps all its terms.

| Test | Models | Question |
| --- | --- | --- |
| `population` | M11 vs M01 | Is there a pattern shared by the population? |
| `random` | M11 vs M10 | Do people differ from the shared pattern (BF for the SD of subject deviations)? |
| `individual` | M01 vs M00 | Do people have patterns at all, shared or not? |
| `random_correlation` | free vs 0 | Do people's deviations from two population patterns correlate (`\|` only)? |
| `population_correlation` | `lkj` vs `constant(0)` | Is the correlation of the two population patterns different from 0? |

`random` and `individual` are computed for components with subject
deviations and need a subject term. `random_correlation` tests one pair at a
time with the other correlations free, and needs `|` with at least two
components in the subject term. It tests the deviation correlation (see
[Similarity](#similarity-hierarchical)), not
within-person similarity, which has no BF.

`population_correlation` also tests one pair at a time with the other
correlations free, and needs an `lkj()` `population_correlation` prior. Like
`population` similarity, it is about the overlap of topographies, not a shared process. Its precision is set
by the number of channels, not subjects: in a simulation with 80 subjects and
28 channels, the correlation's interval was about [-.36, .40] while
`population` similarity was [-.01, .08]. So it stays modest however many
subjects there are; read overlap from `population` similarity.

**Reading `population` next to `individual`.** `population` asks whether the
average person shows the pattern; `individual` asks whether people show
patterns at all. A strong `individual` with a weak `population` means people
show patterns that do not share a direction or topography, so the average
cancels out. There is no overall BF: M11 vs M00 equals `population +
individual` on the log scale.

**`random` asks whether people differ.** Evidence for `random`
says that people's patterns differ more than trial noise explains. Evidence
against it says the shared pattern describes everyone.

### Per-subject test

`fit_subjects(bf_tests=["component"])` gives, for each subject,
component and bin, the BF of that subject's model with versus without the
component ("does this person show the pattern"), with the condition leftover
space kept fixed. Summing these log BFs over subjects is not a population BF:
it tests whether every subject shows some pattern.

### `bf_method`

- `"draws"` (default) computes every requested BF from the full model's
  posterior draws, except `individual`, which needs one extra fit per
  component (the model without that component's population pattern) and
  comes from its draws. In simulations with one to three components and 3 or
  15 subjects, where |log BF| < 4.6 (BF between 1/100 and 100), errors
  against the exact method averaged about 0.1 log units, and draws and the
  exact method put a BF on different sides of 1/10, 1/3, 3 or 10 only when
  it was within a few tenths of that cut-off.
- `"bridge"` fits each reduced model with bridge sampling (for
  `random_correlation` and `population_correlation`, the model with that
  correlation fixed at 0). It is
  several times slower.

BFs beyond about ±10 log units are strong evidence with either method, but
with `"draws"` their exact value is imprecise; use `"bridge"` when exact
values matter. Only the models the requested tests need are fitted.

Correlation BFs (`random_correlation`, `population_correlation`) from
`"draws"` can overstate the evidence for a correlation, and give a warning.
In EEG data with 80 subjects and five components, a pair whose bridge log BF
was 0.5 read 3.6 from draws. Use `"bridge"` for correlation BFs you report.

## Similarity (hierarchical)

**Similarity** (`similarity_population`) compares two components'
topographies by their cosine in the noise metric. It describes overlap and
sign at the scalp, not whether two codes share a process:

- `population`: similarity of the two population patterns. Read it as overlap
  (interval away from 0; negative means the same electrodes with opposite
  sign), not identity: values are pulled toward 0 by uncertainty, so a value
  below 1 does not rule out a shared component. When codes are correlated, the posterior-mean patterns
  in `patterns_population` blend the components, so read overlap from this
  measure rather than by comparing those patterns.
- `within_person` (`|` only): expected similarity of the two patterns within
  one person, population plus deviations. It mixes `population` similarity
  and `random_correlation`, and has no BF.
- `random_correlation` (`|` only): the correlation across people of their
  deviations from the two population patterns, the parameter tested by the
  `random_correlation` BF.

**Reading `random_correlation`.** Like lme4's random-slope correlation, it is
a between-person correlation: at each electrode, the correlation across
people of their deviations from the population patterns of A and of B, pooled
over electrodes. With one electrode it would ask whether people with a
stronger-than-average effect of A also show a stronger-than-average effect of
B. With many electrodes it mixes differences between people with topography. If
people differ only in overall strength (a person shows both patterns 20% more
strongly), their deviations are 0.2 times each population pattern; when the
two population patterns have opposite signs at the same electrodes, the
correlation is negative although the strengths go together. Read it with
`population` similarity. With few subjects (5-20) its LKJ prior pulls it
toward 0, so its BF is usually weak.

## Variance explained (R²)

R² is an effect size reported next to the BFs, not a test. In each posterior
draw it is the share of the EEG variance that the component patterns explain,
explained / (explained + noise), as in brms `bayes_R2()`, in the noise metric
of sizes and similarity: channel directions are weighted by their noise, so
the value does not change with the reference or montage. Each subject's own
code correlations are used, and values are averaged over subjects.

- `total`: what all components explain together.
- `unique`: what one component explains beyond the others, the drop in R²
  when it is removed and the others take over what they can (ΔR² in
  hierarchical regression). With correlated codes the unique parts do not
  add up to the total, and a component the others largely predict (such as a
  score computed from hit and false-alarm rates that are also components)
  can have a clear pattern but little unique R². It
  is computed from the full fit; in simulations it was within 0.05
  percentage points on average (at most 0.24) of refitting without the
  component.
- `marginal`: what one component explains by itself, not conditioned on the
  others. It is not Nakagawa's marginal R², which is the `population` level
  below. `marginal` minus `unique` is the part the component shares with the
  others, so with correlated codes the marginal parts can add up to more than
  the total. It is computed from the full fit, in its noise metric; refitting
  with the component alone counts the other components' signal as noise and
  gave values about 0.1 percentage points lower (at most 0.57) in simulations.

The hierarchical file has two levels (`r2_population`, column `level`):
`population` is the share of a person's EEG variance that the population
pattern explains, and `individual` the share that a person's own pattern
(population plus deviation) explains, averaged over persons with the
estimated deviation variance; it matches the `individual` size. A
component's `population` unique R² divided by its `individual` unique R² is
the share of a person's pattern that is shared: 1 means everyone shows the
population pattern, 0 means no part of the patterns is shared. The subject
file has each subject's own value (`r2_subjects`). A condition term
`(1 | condition)` is not counted in R²; its variance stays in the
denominator, as it would in the noise without the term.

Single-trial R² is small because most of a trial's EEG is activity unrelated
to the task: in a 12-subject working-memory dataset the `individual` R² of three
components was 0.3–0.7% after stimulus onset. The same effect explains much
more of averaged data: with single-trial R² r and t trials per average, about
r / (r + (1 − r) / t), so 0.7% becomes about 41% of the variance of
100-trial averages. R² from draws is never exactly 0 (before stimulus onset
it was at most 0.03%), so read it with its interval and the BFs.

## The two functions

`fit_group()` estimates population patterns, subject
patterns and deviations with partial pooling, and gives every population BF.
**Use it for population-level conclusions.**

`fit_subjects()` fits each subject with the same model, prior and
grammar (without a subject term) and saves subject-level results only. Use it
to screen participants (partial pooling in the hierarchical fit can hide a
participant who lacks the shared pattern) and for per-participant analyses
and BFs. Its limits:

- no population patterns, population BFs or similarity;
- weak patterns are shrunk toward 0 by each subject's prior, so an average of
  subject patterns understates the population pattern;
- with correlated codes, the posterior-mean patterns are blended (each is
  pulled toward the others' patterns where the data cannot separate them), so
  compare the patterns of correlated components with expression, not with
  subject patterns;
- group steps done downstream (for example averaging the posterior-mean
  patterns, or a t-test on them) are the user's own two-step analysis, which
  ignores each subject's uncertainty and can disagree with the hierarchical
  fit.

The two files use the same table names for the same content
(`patterns_subjects` has the same columns in both).

## Pattern expression

Expression shows how strongly each trial, and so each condition, carries a
component's pattern. Patterns are each subject's least-squares patterns for
the formula and are always cross-validated, so a trial is never scored by a
model that saw it.

```python
pipeline.setup_cv(folds=5, seed=None, expression_only={})
pipeline.estimate_expression(
    formula="color + number + load + (1 | label)",
    condition="label",
    generalization=False,
    file="results/expression.duckdb",
    recompute="never",
    seed=None,
    n_jobs=4,
    progress=True,
)
```

In each fold, the subject's patterns (same formula as
`fit_subjects()`) are fitted to the other folds' trials in every
bin with a flat pattern prior: the posterior-mean pattern `b` is the
least-squares pattern, and `S` is the posterior-mean channel covariance. They
give each held-out trial `y` the score

```text
expression = (y - m)' inv(S) b / sqrt(b' inv(S) b)
```

with `m` the training trials' mean. Expression uses no size prior. Scaling a
pattern does not change its score, so a size prior could change scores only by
mixing the patterns of correlated codes, which would make one code's pattern
express the other code. Weighting channels by `inv(S)` uses the
noise covariance, so channels with correlated noise do not count twice. The
score is in units of the subject's trial noise: trial-to-trial noise has an SD
of about 1 for every subject, and a condition mean of 0.3 means the pattern
is present at 0.3 noise SDs relative to the average trial.

`condition` names the column of conditions. Folds are stratified by it (every
fold contains every condition), `generalization=True` groups the train x test
time scores by it, and `test_hypothesis()` compares its conditions. Every
condition that enters fitting needs at least `folds` trials per subject.

`setup_cv()` sets the number of `folds`, the fold `seed` (`None` uses the
analysis seed) and `expression_only`: trials that are scored but never fitted,
for example conditions whose codes are undefined,
`expression_only={"probe_cond": ["SS4/MIXED-COLOR", "SS4/MIXED-NUMBER"]}`.
Their codes need not be finite.

Cross-validation matters for any comparison that involves the component's own
code: scoring the training trials would make conditions with a high code look
more expressive by construction.

With `generalization=True`, the model trained at each time bin also scores
held-out trials at every other bin; `generalization_subjects` keeps the mean
score per condition, so no extra per-trial rows are stored.

**Figures.** Condition means are plain averages of the scores; compute them
downstream, for example per subject and condition with a within-subject
interval. They need no model.

## Hypotheses on expression

`test_hypothesis()` reads the scores of `estimate_expression()` from the file,
fits one model per hypothesis, and returns a data frame; it saves nothing and
does not reload EEG.

```python
pipeline.test_hypothesis(
    name="load_by_color_count",
    component="load",
    hypothesis="color_count = 0",
    formula="color_count",
    by="setsize",
    file="results/expression.duckdb",
)
```

`hypothesis` compares a linear combination with 0 using `=`, `>` or `<`, for
example `"COLOR - NUMBER > 0"`. Names that are not plain identifiers, such as
`` `2C0N` `` or the numeric level `` `2` ``, go in backticks. The names are

- levels of `factor` (the condition column by default): conditions sharing a
  level are averaged with equal weight, and the weights must sum to 0,
  because each subject's overall score level carries no information; or
- with `formula`, terms of a regression of the condition means on
  condition-level columns (conditions weighted equally), for example
  `formula="color_count"` and `"color_count = 0"` for the effect of color
  count. Unlike slope formulas, hypothesis formulas accept products (`a:b`,
  `a * b`) for interactions between condition-level columns.

`by` repeats the test within each level of one or more columns, and
`conditions` restricts it to some conditions. Columns used by a hypothesis
must be constant within each condition and must exist in `transform_metadata()`
when `estimate_expression()` runs: the test reads the `trials` table saved
then. Expression-only conditions can be compared like any other.

Every time bin, or every segment of `segments`, gets its own model:

```python
segments={"early": (100, 300), "delay": (500, 1300)}  # ms
```

Each trial's scores are averaged over the bins whose centers lie in the
segment, and the segments replace the bins in the output. Choose segments
before looking at the results.

**The model.** For one bin and one `by` group, the trials of the conditions
with nonzero weight are modeled as

```text
expression = subject intercept + (effect + subject deviation) x contrast
             + condition differences outside the contrast + noise
```

`effect` is the hypothesis's value, for example the difference COLOR - NUMBER
or the color-count effect, in units of trial noise. Subject deviations let
people differ in the effect; the condition term (with three or more
conditions) absorbs condition differences the hypothesis does not describe.
Unequal trial counts are handled at the trial level. As in the pattern models, each
subject is in their own noise units.

**Results.** One row per bin (`time`) or segment (`segment`) and `by` level
with columns `hypothesis` (the `name`), `component`, the `by` columns,
`estimate`, `lo`, `hi` (posterior mean and 95% interval of the effect),
`log_bf`, `probability`, `effective_draws` and `half_split`:

- `=` gives the natural-log BF of an effect versus none, with the subject
  deviations kept in both models, so people may still differ around an
  average of 0. Positive values favor an effect; `probability` is empty.
- `>` and `<` give `probability`, the posterior probability of the
  hypothesis, and `log_bf`, the log ratio of the probabilities of the
  hypothesis and its opposite.
- `effective_draws` is the smallest effective number of posterior draws
  among the sampled variances; `half_split` is the absolute difference
  between the log BFs from the two halves of the draws. If `effective_draws`
  is low, rerun with a larger `iterations`.

Each subject's scores are on their own patterns, so subjects need not share a
topography; the effect is the average of their condition differences, which
must agree in direction.

Test hypotheses only where the pattern models show the pattern (for example, the
`individual` BF of `fit_group()`); elsewhere the scores are
noise.

**Priors.** The classes are `population` (the effect), `random` (SD of the
subject deviations) and `condition`, with the defaults of the pattern models, in µV
per SD of the contrast code. They are converted to the score scale in every
bin with the subjects' channel noise SDs (`channel_noise_subjects`). Small
effects are pulled toward 0, so near 0 the intervals are somewhat narrower
than a t interval across subjects.

## Execution, recompute and seeds

`fit_subjects()` saves subjects one at a time, each in one
transaction, with the same rules as decoding:

- `recompute="never"` (default) reuses complete subjects and fits missing or
  failed ones;
- `"changed"` also refits subjects whose dataset files or derived metadata
  changed;
- `"all"` refits every subject and may reset an incompatible configuration.

`n_jobs` fits subjects in parallel. A failure records its reason in
`subjects`, without partial rows, and stops the run. `estimate_expression()`
follows the same rules; changing `setup_cv()` changes its settings.

`fit_group()` treats the fit as one unit, reused or
refitted whole and written in one transaction: if anything fails, nothing is
written. `recompute="changed"` (default) reuses the saved result when the
settings and every subject's data are unchanged, and refits everything when
the subject set or any subject's data changed. `"all"` always refits.
`"never"` raises an error, because a pooled fit has no per-subject results to
keep. A refit reloads every subject's EEG. `n_jobs` fits time bins in
parallel.

For every `estimate_*` method, changed settings (formula, prior, `bf_tests`,
`bf_method`, `warmup`, `iterations`, `condition`, CV, `generalization`, trial
selection, epoch preparation or seed) raise an error unless `recompute="all"`
or another file is used. With `seed=None`, the first run
draws a seed and stores it; later compatible runs reuse it.

## DuckDB tables

All files are long format with natural-log BFs, 95% posterior intervals
(`lo`, `hi`), patterns in µV per original code unit, and no posterior draws.
`time` is the bin center in milliseconds; channels are named, and
`channels(channel, x, y)` gives plotting coordinates to join any pattern table.
Tables named `<thing>_population` hold population-level results and
`<thing>_subjects` one row per subject; the same name means the same columns
in every file. BF tables exist only for requested tests.

Supporting tables (all files):

- `analysis(schema_version, mveeg_version, seed, config, fingerprint, created, updated)`;
  `config` holds the formula, full prior, BF settings, sampler settings and
  seed
- `subjects(subject_index, status, fingerprint, reason, updated)`
- `trials(subject_index, epoch_index, <post-transform metadata>)`; the
  expression file inserts `fold` (1 to `folds`, the fold that scored the
  trial) after `epoch_index`
- `predictors(predictor, role)`, `role` is `component` or `condition` (the
  condition column)
- `channels(channel, x, y)`
- `time_bins(time, start, end)` in milliseconds
- `priors(class, distribution, median, factor, eta)`, one row per prior class;
  `median` in µV per code SD (`fit_subjects()` and `fit_group()` files only;
  expression uses no prior)

Group file (`fit_group()`):

| Table | Columns |
| --- | --- |
| `patterns_population` | time, channel, predictor, mean, sd, lo, hi |
| `patterns_subjects` | subject_index, time, channel, predictor, mean, sd, lo, hi |
| `deviations_subjects` | subject_index, time, channel, predictor, mean, sd, lo, hi |
| `sizes_population` | time, predictor, class, mean, lo, hi |
| `r2_population` | time, level, measure, component, mean, lo, hi |
| `similarity_population` | time, component_a, component_b, measure, mean, lo, hi |
| `bayes_factors_population` | time, test, component, component_b, log_bf |
| `noise_scales_subjects` | subject_index, time, scale |
| `diagnostics_population` | time, parameter, effective_draws |

Subject file (`fit_subjects()`):

| Table | Columns |
| --- | --- |
| `patterns_subjects` | subject_index, time, channel, predictor, mean, sd, lo, hi |
| `sizes_subjects` | subject_index, time, predictor, class, mean, lo, hi |
| `r2_subjects` | subject_index, time, measure, component, mean, lo, hi |
| `bayes_factors_subjects` | subject_index, time, test, component, log_bf |
| `diagnostics_subjects` | subject_index, time, parameter, effective_draws |
| `design_diagnostics` | subject_index, diagnostic, predictor, value, threshold, status, message |

Expression file (`estimate_expression()`):

| Table | Columns |
| --- | --- |
| `expression_subjects` | subject_index, epoch_index, time, component, expression |
| `generalization_subjects` | subject_index, condition, component, train_time, test_time, expression, n_trials |
| `channel_noise_subjects` | subject_index, time, noise_sd, n_channels |
| `design_diagnostics` | subject_index, diagnostic, predictor, value, threshold, status, message |

Details:

- **Expression.** `expression_subjects` has one held-out score per trial,
  bin and component. `generalization_subjects` (only with
  `generalization=True`) is the mean score of a condition's `n_trials`
  trials when the model trained at `train_time` scores `test_time`.
  `channel_noise_subjects` is the subject's channel noise SD in µV (RMS over
  channels) per bin, from all training trials.
- **Patterns.** `patterns_population` is in µV per code unit at the average
  noise level (geometric mean over subjects). `patterns_subjects` and
  `deviations_subjects` are in each subject's own µV: a subject's pattern is
  `scale x (population + deviation)`, with `scale` from
  `noise_scales_subjects`. Deviations exist only for components in the
  subject term. `mean` and `sd` are exact posterior moments; `lo` and `hi`
  are Monte Carlo quantiles.
- **Sizes.** Pattern sizes in µV per code SD, the unit of the prior.
  `class` is the prior class (`population`, `random`, `condition` in the
  hierarchical file; `component`, `condition` in the subject file).
  Condition sizes use the condition column as `predictor`; in the
  hierarchical file, the subject-level condition patterns use
  `subject:<column>`. The hierarchical file also has class `individual`
  for each component in the subject term: the size of one person's whole
  pattern (population plus deviation, shared or not), computed in each
  posterior draw as `sqrt(population² + random²)`. It matches the
  `individual` BF, as `population` matches the `population` BF. Sizes are
  never negative, so their intervals do not test an effect; the BFs do.
- **R².** Proportions (0–1). `measure` is `total` (empty `component`),
  `unique` or `marginal`; `level` is `population` or `individual`. Without subject terms
  the two levels are equal.
- **Similarity.** `measure` is `population`, `within_person` or
  `random_correlation`; the last two only with `|`.
- **BFs.** `test` is a requested test name; `component_b` is set only for
  `random_correlation` and `population_correlation`.
- **Diagnostics.** One row per sampled parameter, named `class[predictor]`
  (for example `population[color]`, `random_correlation[color,number]`).
  `effective_draws` is the effective number of posterior draws. If it is
  low, rerun with a larger `iterations`.
- **Design diagnostics.** Condition number of the intercept plus
  components, and the condition-level condition number with a condition term.

Time-window averaging, topographic plots and group statistics on subject
patterns belong in downstream code. Common transaction, version, fixed-column
and channel-coordinate rules are documented once in the
[DuckDB result contract](results.md).

## Dataset-level subject selection

Record shared exclusions once after preprocessing and manual review with
`prep.open_pipeline(dataset).select_subjects(exclude={"4001": "Poor signal"})`.
Every `estimate_*` method reads the saved exclusions on every run; excluded
subjects remain in `subject_indices` but are skipped before loading or
fitting. In the subject and expression files, their results are kept with `recompute="never"` and deleted with
`"changed"` or `"all"`. In the hierarchical file, a changed subject set
refits the pooled model with `"changed"` or `"all"`. See
[the review workflow](quality.md#subject-selection-after-review) and
[the result contract](results.md#dataset-level-subject-exclusions).
