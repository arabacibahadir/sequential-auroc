# Protocol: historical feedback in within-group concordance

Written on 2026-12-20 **before** any experiment in this folder was run.
Changes after results are seen are logged at the bottom with a reason; the
original text is never edited.

## 1. Setting and notation

A group `g` (customer x hour-of-week stratum, user, student-skill) is observed at
evaluation times `t = 1..T`. `Y_t in {0,1}` is the event, `F_{t-1}` the information
available when the forecast for `t` is issued, `p_t = P(Y_t = 1 | F_{t-1})`, and
`S_t` an `F_{t-1}`-measurable score. Pairs `(i, j)` with `i < j` and `j - i >= G`
(minimum gap, default 2) inside the same group are used. `h(x) = 1{x>0} + 1/2 1{x=0}`.

## 2. Three estimands (kept separate throughout)

* **A. Realized retrospective concordance** `theta_A = sum E[K_ij] / sum E[D_ij]`
  with `K_ij = Y_i(1-Y_j)h(S_i-S_j) + Y_j(1-Y_i)h(S_j-S_i)` and
  `D_ij = Y_i(1-Y_j) + Y_j(1-Y_i)`. Estimated without bias (ratio of
  expectations) by the standard within-group AUC.
* **B. Cross-replica concordance.** For each pair, the late observation is taken
  from a continuation of the process that shares the past `F_{i-1}` with the
  early one but is conditionally independent of it from time `i` on. The late
  world uses its own history consistently (its own threshold, features, label).
  `theta_B` measures discrimination of fresh outcomes without feedback from the
  early outcome into the late score. Primary target of the method.
* **C. Operational value.** Forecasts scored against their own outcome only:
  Brier, log loss, top-k per time step with real-time thresholds. Not a
  concordance target; reported as context.

`theta_A != theta_B` in general. No method in this folder claims to estimate one
by the other.

## 3. Primary hypotheses (confirmatory within this development phase)

* **H1 (theory).** For a score that is non-decreasing in the early label and a
  label process without early-to-late feedback, `theta_A <= theta_B`, with a
  closed form for rolling frequency and Beta posterior under iid Bernoulli.
  Check: exact formula vs Monte Carlo, `|diff| < 4 MC s.e.` for every grid cell.
* **H2 (estimator validity).** Replica-history rescoring (RHR) with an
  exchangeable surrogate is unbiased for `theta_B` under within-stratum
  exchangeability. Success: on S1-S3 and S8 the absolute bias of RHR is below
  0.005 or below 3 Monte Carlo s.e., for all scorers.
* **H3 (signal preservation).** On processes with real within-group signal (S4,
  S6, S7) RHR bias stays below 0.01 for the oracle and for the history
  scorers, and RHR preserves the `theta_B` ordering of scorer pairs whose true
  `theta_B` differ by at least 0.02 in at least 90 % of replicates where the
  naive estimator is evaluated the same way.
* **H4 (real-data memory shift).** In real data, if the dip of history-feature
  models is mechanical, the within-group AUC difference (history model minus
  base model) for gaps `g in (m1, m2]` is lower for memory `m2` than for `m1`,
  relative to the same difference at gaps `g > m2`. Statistic `Q(m1, m2)`
  (Section 6). Prediction: `Q < 0`, two-way bootstrap 95 % interval below 0,
  in Ausgrid and ECL, for at least two of three model families.

Secondary: coverage of uncertainty methods; robustness of RHR to the surrogate
lag; behaviour under dependence (S5, S9) and shared shocks (S10).
Exploratory: non-energy pilot, threshold variants, subsets.

## 4. Estimators compared

1. `naive`: standard within-group AUC (target A).
2. `disjoint`: only pairs with gap larger than the score memory (and the
   threshold window). Targets B restricted to long gaps.
3. `rhr`: for each early time `i`, replace the early observation (load week or
   label) by a surrogate that is independent of it given the past, recompute the
   late world (threshold, features, late label) and score with the unchanged
   model. Surrogates: `oracle` (fresh draw from the true conditional law, only
   in simulation), `shift-L` (same stratum, `L` periods earlier, outside every
   window), `pool` (random training-period week of the same stratum).
4. `replay(q)`: ChatGPT's `sum[a c + b (1-c)] / sum[a + b]` with `a = q_i(1-q_j)`,
   `b = q_j(1-q_i)`, `c = h(S_i - S_j)` and `q` the true `p` (oracle, simulation
   only) or a cross-fitted estimate.

## 5. Synthetic benchmark (which claim each family tests)

| Family | Tests |
|---|---|
| S1 iid Bernoulli | H1 closed form, H2 null |
| S2 heterogeneous groups | H2, Brier-vs-AUC reversal |
| S3 Beta-Bernoulli | Bayes-optimal forecaster gets the worst A |
| S4 Markov (neg/zero/pos) | H3 signal preservation, sign of bias under persistence |
| S5 logistic AR | H3 with smooth dependence |
| S6 seasonal p | H3, long-gap pairs differ by season |
| S7 regime switching | H3 with latent persistence |
| S8 iid loads, rolling threshold | H2 with threshold coupling |
| S9 AR loads, rolling threshold | robustness of RHR to dependence |
| S10 customer seasonality + shared shocks | coverage of bootstrap, surrogate lag |

Full Cartesian grids are not run. The closed-form grid (p, m, T, burn-in) is
cheap and run fully; simulation grids use the cells listed in `configs/`.

Metrics: bias, absolute bias, RMSE, variance vs `theta_B` (and vs `theta_A` for
naive), 95 % interval coverage, ranking recovery and false reversal rate,
runtime.

## 6. Real-data design

Data: ECL (train split only), Ausgrid years 1-2, London shard 1 (2013). Locked:
Ausgrid year 3, London shard 2, official test splits. Never opened.

Target: hour `t`, origin `t-24`, threshold = 0.97 quantile of the 720 hourly
loads ending at the origin, label strict `>` (primary) and `>=` (sensitivity).
Past-only activity filter: threshold > 0 and positive std in the window.

Split: memory experiment uses a longer evaluation window (Ausgrid and ECL: last
40 weeks, London: last 16 weeks) so that out-of-memory gaps exist. Models are
fitted on earlier weeks only, with a 24 h gap.

Feature groups: F0 calendar; F1 F0 + causal load lags; F2 F1 + threshold
position; F3 F1 + same-stratum rolling exceedance rate with memory `m` weeks;
F7 F1 + the same rate computed on a window lagged by `L` weeks so that it never
contains an evaluation-period outcome of a pair (history-independent matched
control). F4-F6 as in the earlier audits where time allows.

Models: logistic regression, HistGradientBoosting, MLP (sklearn), plus
label-based rolling frequency, Beta posterior and EWMA scorers.

Memory statistic: `D_m(g)` = within-group AUC(F3 with memory m) minus
within-group AUC(F1) on the identical set of pairs at gap `g`.
`Q(m1, m2) = mean_{g in (m1, m2]} [D_m2(g) - D_m1(g)] - mean_{g in (m2, gmax]} [D_m2(g) - D_m1(g)]`.

Uncertainty: two-way bootstrap (customers x 4-week circular time blocks, pair
weight = customer weight x product of end-week multiplicities), 2,000 draws.
Its coverage is measured in S8 and S10 before it is used on real data.
Customer subsets are made disjoint and checked with `assert`.

## 7. Decision rules fixed in advance

* RHR is called "working" only if H2 and H3 hold.
* If RHR fails H3, the paper is framed as theory + diagnostic, without a
  correction method.
* H4 counts as support for the mechanical explanation only if `Q < 0` with the
  interval excluding 0 in at least two of three model families in at least two
  data sets.

## 8. Changes after results

(none yet)
* 2026-12-20, written AFTER the real-data memory test was computed: the protocol
  did not fix which `(m1, m2)` pair is primary for H4. All pairs are reported.
  Adjacent pairs `(4, 8)` and `(8, 12)` are the only ones with out-of-memory gaps
  in all three data sets, so they are the natural reading, but this is a post hoc
  choice and the H4 verdict is stated for every pair in the experiments report.
* 2026-12-20: RHR on real data is restricted to gaps 2-14 (rescoring reach); all
  real-data comparisons between naive and RHR use the same gap range.
* 2026-12-20: H3 failed for single-week RHR on S4pos and S5 (label persistence).
  Per Section 7 the method is reported as valid under within-stratum
  exchangeability only, not as a general correction.
* 2026-12-20: H2 holds on S1-S3 and S8 (max |bias| <= 0.0015 and <= 0.0022 per
  config mean). Coverage: customer-cluster bootstrap 0.84-0.96 for its own target,
  two-way product bootstrap 0.97-1.00 (conservative, about twice as wide).
* 2026-12-20 (second round, all post hoc): the early-label replica (ELR) and a
  doubly robust combination were designed AFTER H3 failed. ELR is evaluated on
  the same synthetic families (rerun as `synthetic_*_v2`) and on real data.
  No new pre-registered hypothesis covers ELR; all ELR results are exploratory.
* 2026-12-20: v1 load-benchmark seeds used Python `hash()` of strings, which is
  salted per process, so v1 replicates cannot be regenerated. v2 uses crc32.
* 2026-12-20: E1 persistence statistic (residual autocorrelation within stratum,
  `evaluation/persistence.py`) defined after the first round. Known-generator
  null runs serve as reference.
* 2026-12-20: the real-data summary changes from a point correction (RHR under
  A1) to a sensitivity band over RHR and cross-fitted ELR, because E1 rejects A1.
  The band's members were fixed before computing it: RHR pool and shifts, ELR
  with cross-fitted lr/HGB on F2 and F4; in-sample and pool nuisances excluded.
* 2026-12-20 (third round): E10 tests the sensitivity band on known generators
  inside the real pipeline (iid and persistent rho = 0.7, 3 seeds x 3 datasets).
  Coverage criterion fixed before the grid ran: truth within [min, max] of the band
  members. Result: 26/27 (iid), 1/27 (persistent). The band is therefore not
  reported as a valid statement for real data. Confirmatory K2 revised in the
  decision report (locked data still unopened).

## 9. Confirmatory run on locked data (written BEFORE opening it, 2026-12-20)

The user authorized opening the Ausgrid third year (2012-2013, in `aus.zip`) and
the London second part (`train-00001-of-00002.parquet` of eeJunCao/London_smart_meter).
ECL's official test split stays closed (not part of K1/K2).

Panels (same construction as the exploratory panels):
- **Ausgrid3**: GC rows of all three yearly files, half-hour pairs summed to hours,
  days concatenated (2010-07-01 onwards). Customers: the 300 houses valid over the
  first two years, in the same order; customer set A = the same 36 columns as before.
  A set-A house with non-finite values in year three is dropped and reported.
  Train weeks 77-111, evaluation weeks 113-152 (all in year three), one gap week.
- **London2**: meters of the second shard, 2013 calendar year, 17,520 finite
  half-hours, first 300 by numeric id, hourly sums. Set A = linspace(0, 299, 36).
  Same weeks as London: train 20-34, evaluation 36-51.
- Everything else frozen: strict label, 720 h 97% threshold, activity filter,
  feature sets, LR/HGB/MLP settings and seeds, memories (Ausgrid 4, 8, 12, 26; London
  4, 8, 12), F7 lag (16 / 8), gaps 2-14 for contrasts, customer cluster bootstrap
  B = 2000.

Hypotheses (per dataset, model families LR, HGB, MLP):
- **K1 (primary):** Q(4,8) < 0 and Q(8,12) < 0 with customer-cluster 95% intervals
  excluding 0, in at least two of three families.
- **K2:** AUC(F3m12) - AUC(F2) (naive, gaps 2-14) has a 95% cluster interval below 0
  AND the log-loss difference (F3m12 - F2, active rows of the evaluation weeks) has a
  point estimate below 0, in at least two of three families. The log-loss interval
  (customer cluster bootstrap) is reported.
- **K3 (descriptive, no hypothesis):** RHR is not run. ELR with cross-fitted
  nuisances is reported only as a description (E10 showed it is not a valid band).
Each dataset is reported separately whatever the outcome. The data are scored once.
* 2026-12-20, confirmatory run done once (section 9). K1 supported in Ausgrid3 and
  London2 (3/3 families each). K2 supported in Ausgrid3 (3/3), not in London2 (1/3).
  One set-B Ausgrid house with gaps in year three was dropped from the ELR nuisance
  training set only (not in set A); this handling was added after opening the data.
* 2026-12-20, fourth round (exploratory data only). E7 threshold variants (95%, 99%,
  720 h block-frozen) via `--quant` / `--thr-block`; memory signature holds in all
  variants for Ausgrid and London, absent in ECL. E8: theta_A is not monotone in
  burn-in (exact rational counterexample). E9: feedback-strength statistic (post hoc,
  not pre-registered) separates ECL by sign. persistence.py no longer overwrites the
  E1 table when called with custom tags; E1 values reproduced identically.
