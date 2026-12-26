# Neurocomputing revision experiment protocol

The supplied review motivates this follow-up. Freeze this design before evaluating
the branches. Scientific results from the original paper remain archived separately.

- Use all twelve archived training seeds and all real-stream switches. Restore and
  fingerprint the original carry state and verify the first 32 minibatches. Extend
  the same draw sequence to 128 updates, keeping the original 32-update carry
  history as the source of the next checkpoint. Score all original probe rows
  at updates 0–32, 64 and 128. Report previous-task accuracy at 32 and 128.
- Compare carry and reset with projected carry at margins 0, 0.1, 0.25 and 0.5.
  At each margin use a direction-only arm with the current carry-direction norm
  and a scale-only arm with the projected norm and current carry direction.
  If carry is zero, the direction-only and scale-only arms take a zero step.
  The norm-matched arm need not retain the original relative margin.
- Compare gradient-triggered restart (negative inner product of the current
  gradient and candidate corrected momentum clears memory and age), frozen-head
  carry/reset, and a block reset crossed with a head Adam reset. Adam reset
  clears both moments and the local counter while retaining the head weights.
  Frozen-head branches start from the same incoming trained head.
- On calibration rows only, split historical fit rows into two contiguous
  halves by row order and train carry for 32 updates on the first half, then
  fork the candidates for 32 updates on the second half. Keep Beijing hours
  intact by splitting on unique timestamps. Select by mean cross entropy at
  updates 4 and 16 on historical probe rows, averaged over calibration seeds
  7301–7303. The grid is half-decade spacing. Report boundary winners and
  expand one decade in their direction if a winner lies at a boundary, for
  up to two expansions. Compare common and policy-specific rates using a common
  carry model at the selected common rate to generate scientific checkpoints.
  The tuned policy effect includes the effect of changing the local rate.
- Repeat the matched carry/reset comparison on 28x28 rotated MNIST, using
  a 784–128–10 ReLU MLP and standard SGD momentum and Adam. Preserve original
  disjoint episode memberships and rotations. Use historical-rate calibration
  independent of evaluation episodes. Clear all optimizer state at reset;
  Adam's first and second moments and counter are jointly intervened upon.
- Primary descriptive endpoint is mean accuracy at updates 4 and 16 relative
  to the designated matched carry. Average switches within seed before
  bootstrapping whole paired seeds (10,000 draws, seed 42111). Use pointwise
  95% intervals for these exploratory contrasts. Streams are fixed, and no
  row or switch is treated as independent inference. Plot stepwise alignment
  and norm ratios, and report whether incoming alignment covaries with
  early reset gains after averaging within seed. Treat alignment associations
  as descriptive and distinguish them from randomized or controlled interventions.

## Calibration audit addendum

The geometric MNIST historical fit index is grouped by digit. Its original
contiguous split creates a disjoint-digit pseudo-switch. After detecting that
during implementation review, add a within-digit split as a sensitivity check.
Preserve and report the original calibration analysis as well. The new split
uses the same historical rows, calibration seeds and loss rule. Scientific
evaluation, source checkpoints for the archived-rate branches and probe sets
are identical. This addendum is exploratory and was recorded after the first
MNIST results were available.

Calibration implementation note. The historical pseudo-task loop ends at update
16, the last scored selection endpoint. Running the unscored tail to 32 would
leave the selection objective unchanged. The historical Beijing probe includes
hours from all four historical quarters. This is offline calibration confined
to pre-scientific data and does not estimate within-window forward prediction.
