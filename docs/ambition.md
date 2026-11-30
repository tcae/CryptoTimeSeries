# Ambition

The ambition of this workspace project is to optimize the trading gain of exchange assets (crypto trading pairs, stocks, futures).

## Challenge

Adapting to a gain as described by labelled targets, provides the challenge that the labelled target considers an ideal forward looking gain but it is unknown when enough feature evidence is available to classify it as an open trading action, which results in a delay of such trading action. This delay may eat up part or all of the labelled gain. Consequently this delay should be considered in target labelling to only label segments as gain segments that can be recognized as such.

## Options

The delay has two parts: a *recognition delay* (minutes of causal feature evidence needed before the trend is distinguishable from noise) and an *execution delay* (the minute trade loop plus order placement, roughly 1-2 minutes). Options to make labels reflect only recognizable, still-profitable gain:

### 1. Per-sample remaining-gain labelling (implemented by Trend07)

Instead of labelling the whole extreme-to-extreme segment with the segment's ideal gain, label each minute by the gain still achievable *from that minute's price* (first passage of `bandratio` within `maxwindow`, invalidated by a return to the fixed opposite anchor). A late entry then automatically loses its `open` label once the remaining gain falls below the band.

- Pro: removes the "ideal pivot entry" fiction entirely; delay cost is priced into every sample; already the Trend07/T28 semantics.
- Con: does not model *why* a sample is recognizable — a sample right at a minimum keeps its `open` label although no causal evidence can support it yet.

### 2. Causal recognizability gating of open labels

Only assign `open` labels where the causal features themselves could support the decision: Trend07 requires a positive minimum-relative slope (long) resp. negative maximum-relative slope (short) plus the matching sign of the trailing five-sample regression. A stronger variant requires a confirmation move of `c` off the extreme before `open` labels may start, trading labelled gain for recognizability (`c` plus round-trip fee must stay below `bandratio`).

- Pro: labels become consistent with the information actually available at decision time; classifier is never trained to predict the unknowable first minutes of a trend.
- Con: choice of the gating rule injects a hand-crafted mini-classifier into the labels; too strict gating starves the `open` class.

#### Determining the confirmation margin c

`c` is a noise-vs-signal threshold: how far must price move off an extreme before the reversal is statistically distinguishable from a bounce? Candidate determination methods:

1. **Reversal-confirmation statistics from labels alone (no model training).** For every true extreme and every false bounce (move that reverted to the anchor), record the maximum move off the local low/high. The two resulting distributions yield a precision curve; pick the smallest `c` where `P(true reversal | move >= c)` exceeds the target precision net of fees. A pure counting exercise over existing OHLCV/target stores, per regime if desired.
2. **Measured recognition delay of the actual classifier.** Train once on current labels, then on validation folds measure for each label onset the price move from the extreme to the first correct `open` prediction. Set `c` to a quantile (e.g., median or 75%) of that distribution. Calibrates `c` to what the SimpleChains models actually recognize.
3. **Volatility-scaled c instead of a constant:** `c = k * sigma1 * sqrt(dhat)`, where `sigma1` is recent per-minute return volatility and `dhat` the expected recognition delay. Only the scalar `k` needs calibration; one number valid across coins and regimes. This is a functional form, not a prerequisite chain: method 1 alone (run in volatility-normalized units) suffices to pin down `k`; method 2 is an optional later refinement, and a heuristic seed (`k` of 1-2 standard deviations of accumulated noise) is acceptable for a first experiment.
4. **Black-box optimization against realized gain.** Grid or Bayesian optimization over `c` (or `k`), objective = walk-forward regime-gain evaluation. Expensive (relabel + retrain + evaluate per point); a contextual bandit over discrete `c` arms per regime is the lightweight variant. Use only to fine-tune.
5. **Full reinforcement learning.** A policy (state = causal features, actions = open/hold/close, reward = realized net gain) makes `c` implicit. Rejected for calibration purposes: discards the supervised labelling/regime pipeline, sample-inefficient and overfit-prone on minute-level financial data, hard to reproduce. At most a separate research experiment.

### 3. Fee- and delay-adjusted thresholds

Require the labelled gain to clear `bandratio + roundtripfee + expected delay slippage`, and/or measure the hit from the price `d` minutes after the labelled sample (entry at the next minute's open rather than the current pivot). With Bybit taker 0.08% per side and `bandratio=0.01`, the fee margin exists but a 1-2 minute execution delay on steep moves can still consume several tenths of a percent.

- Pro: cheap to implement inside existing target types (shift the entry price index, raise the threshold); aligns labels with the backtest accounting in Classify/TradingStrategy, which already subtracts `2*makerfee`.
- Con: a fixed `d` is a crude model of a delay that in reality depends on volatility and classifier confidence.

### 4. Empirical delay feedback loop

Train once on current labels, measure on validation folds the realized distribution of "label onset → first predicted open" per regime, then re-label with that measured delay (option 3 with data-driven `d`) and retrain.

- Pro: delay is measured, not assumed; can differ per regime/coin class.
- Con: iterative label refinement risks feedback instability and non-reproducible experiments; requires a frozen evaluation protocol and new experiment ids (no reuse of checkpoints across target semantics).

### 5. Regression target on remaining gain

Train on the `relgain` column (remaining relative gain) instead of, or alongside, categorical labels; derive actions in TradingStrategy by thresholding predicted remaining gain net of fees. Delay self-corrects: late in a segment the predicted remaining gain drops below the actionable threshold.

- Pro: single model serves multiple fee/threshold regimes without relabelling; smooth target avoids class-boundary artefacts.
- Con: regression on noisy minute returns is harder to train; still needs a recognizability gate to avoid predicting the unknowable segment start.

### 6. Gain-weighted loss instead of relabelling

Keep labels but weight each `open` sample by its remaining gain during training, so samples near segment end (where delay would erase the gain) contribute little.

- Pro: no change to target semantics or stores; purely a Classify-side training change.
- Con: treats the symptom; the classifier is still rewarded for recognizing unrecognizable early-segment samples.

### 7. Meta-labelling

A primary signal (e.g., Trend07 opens or a simple rule) proposes entries; a secondary classifier is trained on the binary label "would acting on this proposal at this minute, after fees and the execution delay, have been profitable". The recognition-delay question becomes the meta-label itself.

- Pro: directly optimizes the act/do-not-act decision at the time it is actually taken.
- Con: adds a second model and pipeline stage; primary-signal quality bounds the achievable recall.

### Assessment

Trend07 already covers the largest part of the challenge: per-sample first-passage gain (option 1) plus causal slope gating (option 2) means labels no longer promise the ideal pivot gain. The remaining gaps, in order of effort/benefit:

1. Entry-price shift and fee margin in the hit test (option 3) — small, local change to Trend07; makes every `open` label survivable under the minute loop's 1-2 minute execution delay.
2. Measure the realized recognition delay of trained SimpleChains classifiers against Trend07 onsets (option 4, measurement step only) before deciding whether labels need a further shift — avoids guessing `d`.
3. Gain-weighted loss (option 6) as a cheap Classify-side complement that needs no store regeneration.
4. Meta-labelling (option 7) as a later, larger experiment if the measured residual delay still erodes gain materially.

Options that relabel or reweight (1-4, 6) change target semantics and therefore require new experiment ids and regenerated shared stores; checkpoints trained under different target semantics must not be reused.

## Implementation plan

Each step is independently evaluable; stop early if the measured delay cost becomes immaterial.

1. **Calibration for c (method 1, volatility-normalized): `Targets.BounceStatistics`, activated by the Trend07 config parameter `calibration`.** The calibration core lives in the Targets package next to Trend07 (`Targets/src/trend07calibration.jl`): it walks OHLCV pivot prices with Trend07-consistent band/anchor/window semantics, classifies each off-extreme bounce as true reversal or false bounce, bins bounce sizes absolutely and in units of `sigma1 * sqrt(elapsed)` (`Features.rollingsigma`), and emits the precision curves plus the derived `c`/`k` at target precisions. Trend07 targets registered with `calibration=true` (e.g., T28) trigger the measurement automatically in RegimeTraining; the flag never affects labels, target hashes, stores or experiment identities. The recognition-delay measurement (step 4) runs in the same pass and yields an independent classifier-side `k` estimate from the stored eval-fold predictions at zero extra training cost. Agreement of both estimates validates the confirmation gate; a much later recognition points to a model/feature gap rather than a labelling gap.
2. **Fee- and delay-adjusted hit test in Trend07 (option 3): implemented as `Trend07(entrydelay, roundtripfee)`, registered as T29 / ts=074.** The first-passage hit is measured from the entry price `entrydelay` minutes after the labelled sample (T29: 2 minutes for the minute loop plus order placement) and must clear `bandratio + roundtripfee` (T29: 0.0016 = 2x Bybit taker); `relgain` becomes the remaining gain from the entry price. Neutral defaults (`entrydelay=0`, `roundtripfee=0`) reproduce the original semantics and keep T28 identities unchanged. T29 is a new target parameterization with its own identity; its shared target stores are generated on first use and its experiments must not reuse T28 checkpoints.
3. **Volatility-scaled confirmation gate in Trend07 (option 2 + c method 3): implemented as `Trend07(confirmk, volwindow)`, registered as T30 / ts=075.** Open labels additionally require a causal move off the fixed anchor extreme of at least `confirmk * sigma1 * sqrt(age)`, with `sigma1` the trailing `volwindow` per-minute volatility at the anchor and `age` the anchor age - the same normalized statistic the step-1 calibration measures, so calibrated `k` thresholds seed `confirmk` directly (the fixed `dhat` of the original formulation is replaced by the actual elapsed time since the anchor). Holds are not gated; unconfirmable samples never open. T30 = T29 + `confirmk=2.5` (50-60% price-gate precision of the 2026-11-30 calibration). Train ts=075 and run the walk-forward regime-gain evaluation against the ts=074 baseline.
4. **Recognition-delay measurement and feedback (option 4; c method 2): `Classify.recognitionevents!`, activated together with step 1 by the Trend07 `calibration` flag.** The measurement core lives in the Classify package (`Classify/src/recognitiondelay.jl`): it measures, per clean target-run onset in the eval folds, the delay and price move until the first correct `open` prediction of the trained classifier, normalized like the calibration core (the anchor is approximated by the trailing `maxwindow` pivot extreme). RegimeTraining writes `confirmation-*.arrow`, `recognition-*.arrow` and `calibration-report.txt` into the model folder after train/predict/evaluate whenever the configured Trend07 target carries `calibration=true`. First measured against the ts=073 checkpoint (2026-11-30 results below). The feedback rerun is configured as a registry chain, never as a mutable parameter: when the report of a gated experiment shows measured recognition `k` p50 exceeding the configured `confirmk` by more than 0.5, register one follow-up T-id (e.g., T31 = T30 with `confirmk` near the measured p50) with its derived classifier config and ts entry, citing the source experiment. At most one feedback iteration per experiment family keeps runs reproducible; the registry itself documents the iteration history.
5. **Gain-weighted loss in Classify (option 6).** Weight `open` samples by remaining `relgain` during training. Classify-side only, no store regeneration; evaluate as an orthogonal ablation on top of the best label variant from steps 2-3.
6. **Optional: fine-tune k via black-box optimization (c method 4)** over a small grid once steps 2-5 have fixed everything else.
7. **Optional: meta-labelling experiment (option 7)** only if step 4 still shows material gain erosion from residual delay.

Ordering rationale: step 1 is cheap and informs steps 2-3; steps 2-3 change label semantics and must precede classifier-dependent measurements; step 4 validates the calibration; steps 5-7 are refinements that only pay off once the label semantics are settled.

### Step 1 results (2026-11-30)

Confirmation calibration over CS02/D01 (373 coins, 186M bounces, bandratio=0.01, maxwindow=240, volwindow=60, fee=0.0008) and recognition delay against the ts=073 eval predictions (355 coins, 1.37M clean open onsets), measured with the cores now integrated in Targets/Classify and triggered via RegimeTraining:

- Price statistics: base precision of entering at every local extreme is 13.9%. Precision 50% requires `c=0.0038` (38% of the band) or `k=2.25`; precision 60% requires `c=0.005` or `k=3.0`. Expected net gain of a pure price gate peaks at only +0.0002 per confirmed entry (`c=0.0006`, precision 24%) - a fixed confirmation gate alone is not a tradable strategy, it only prices recognizability into labels.
- ts=073 behavior: 61% of clean onsets are recognized; recognized onsets are recognized fast (delay median 0, mean 0.9, p90 3 minutes). Normalized recognition distance `k`: median 1.76, p75 2.54, p90 3.56.
- Comparison: the classifier recognizes at smaller normalized moves (median `k=1.76`) than a pure price gate needs for 50% precision (`k=2.25`), so features add evidence beyond the raw move and there is no model/feature gap. The in-run delay is negligible; the dominant loss is the 39% of onsets never recognized within their run. This validates the volatility-scaled confirmation gate with a seed of `k` in 2.25-3.0 (50-60% price-gate precision) for step 3.

