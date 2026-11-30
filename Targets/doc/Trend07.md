# Trend07: bounded directional first-passage targets

`Trend07(bandratio=0.01, openwindow=120, maxwindow=240)` uses the four matching
Features006 extreme columns. By default it does not wait for confirmation or
reject an entire trend because its extreme-to-extreme leg exceeds `maxwindow`.

For each minute sample, fix its minimum and maximum anchors from the causal
feature ages. A long candidate requires positive minimum-relative regression
slope; a short candidate requires negative maximum-relative slope. Search future
pivots for the first return >= `bandratio` or <= `-bandratio`, respectively.

- Long is invalidated by a future pivot **at or below** the fixed minimum before
  success. Short is invalidated by a pivot **at or above** the fixed maximum.
- Opens require success within `openwindow` elapsed minutes and the corresponding
  sign of the existing five-sample regression ending at the current sample.
  All five samples must be available in the same contiguous minute sequence.
- Holds require success within `maxwindow` elapsed minutes, without the recent
  regression condition. A hold can therefore occur within `openwindow`.
- Open takes priority over hold. Otherwise the direction whose valid threshold
  hit occurs first wins. No qualifying candidate means `allclose`.

Both time limits include their exact endpoint: `openwindow=120` includes the
sample 120 minutes after the current sample. Require
`2 <= openwindow <= maxwindow <= 14400`. Relative gains are measured from the
current pivot to the first valid hit, not to an eventual extreme.

Missing-minute gaps reset feature anchors and recent regressions, and terminate
forward searches. No dependency crosses a gap. In-memory labels use all available
future observations. Reusable stores conservatively mark the final `maxwindow`
rows of the last contiguous sequence as `ignore`, even when an early hit exists;
completed sequences before gaps are final. Extensions recalculate that trailing
region with enough backward context for exact extreme replay, recent regressions
and, with the confirmation gate, anchor volatility.

## Fee- and delay-adjusted hit test (ambition step 2)

`entrydelay` (default 0) measures the first passage from the entry price
`entrydelay` minutes after the labelled sample, modelling the minute trade loop
plus order placement. `roundtripfee` (default 0) raises the required clearance to
`bandratio + roundtripfee` relative to that entry price. `relgain` is then the
remaining gain from the entry price to the hit. Invalidation still counts anchor
touches from the labelled sample onward. Samples without an entry sample in the
same contiguous sequence cannot hit and stay `allclose`. `entrydelay < openwindow`
is required; the forward horizon remains `maxwindow`.

## Volatility-scaled confirmation gate (ambition step 3)

`confirmk` (default 0 = disabled) gates **open** labels only: a long open requires
a causal move off the fixed minimum anchor of at least
`confirmk * sigma1 * sqrt(age)`, where `sigma1` is the trailing `volwindow`
(default 60) per-minute return volatility at the anchor and `age` the anchor age
in minutes — the same normalized statistic that `Targets.BounceStatistics`
calibrates, so calibrated `k` thresholds seed `confirmk` directly. Shorts mirror
this at the maximum anchor. Unconfirmable samples (anchor at the current sample,
or no volatility window inside the sequence) never open; holds are not gated.

Parameters at their semantically neutral defaults are omitted from
`configdescription` and `describe`, so T28 identities and stores are unchanged.

## Registered experiment

T28 uses `bandratio=0.01`, `openwindow=120`, and `maxwindow=240`, and sets
`calibration=true`: training pipelines then write confirmation-margin and
recognition-delay measurement artifacts (`Targets.BounceStatistics`,
`Classify.recognitionevents!`) into the model folder. The flag never affects
labels, `configdescription`, `describe`, target stores or experiment identities.
`ts=071` combines **F22-T28-P02-M011-B1** with **S09**.
F22 supplies the bounded causal extreme inputs.

T29 (`ts=074`) is T28 with `entrydelay=2` and `roundtripfee=0.0016` (step 2).
T30 (`ts=075`) is T29 with `confirmk=2.5` and `volwindow=60` (step 3), seeded from
the 50-60% price-gate precision range of the 2026-11-30 confirmation calibration.
Both are new target parameterizations with their own identities and stores; do not
reuse checkpoints trained with different target semantics.

Trend07 declares a finite 240-minute forward horizon for T28 and uses the common
shared-store, partition-gap, and RegimeTraining purge paths, including test mode.
Features have at most `maxwindow - 1` extreme lookback intervals and four recent
regression lookback intervals; other F22 features retain their own windows.
Targets can be calculated independently of calendar blocks. Start a new ts=071
experiment; do not reuse checkpoints trained with different target semantics.
