# Study design and chronology

The complete-history experiment compared seven policies over successive tasks. Its primary contrast was the difference in early gain between corrected reset and corrected carry. The matched-switch experiment instead compared interventions at the same incoming model and optimizer state. All branches received the same 32 minibatches. The primary comparison used the mean of held-out accuracy at steps 4 and 16. A fifth branch retained the first moment and reset its correction age.

The historical OGB comparison preceded both experiments. The two sensor panels and their fit and probe splits were reused in the matched-switch experiment. The new initialization and order seeds quantify training variation on those panels. The synthetic worlds are independent across teacher seeds, with paired regimes and training seeds within each world. The original MNIST test set was excluded.

## Timing and interpretation

The [execution record](chronology.json) gives UTC times and SHA-256 identifiers for the archived protocols that accompanied each run. The original protocol documents are included in the journal supplement. These records establish execution order. They do not establish when an investigator viewed the outcomes or constitute a public preregistration.

The clock-only experiment followed completion of the four-arm experiment. Its interaction estimates are secondary. The seed and switch omission analyses are descriptive. Their exact adoption time cannot be established from the complete-history run manifest.

## Selection and uncertainty

The learning-rate search used the historical calibration data. Subsequent evaluation outcomes did not determine those settings. Within an observed stream, the analysis averages switches within each training seed and resamples the paired seeds. Within a simulated regime, it averages the two training seeds within each world and resamples the eight worlds. The three primary matched-switch intervals use the Bonferroni allocation across the observed streams. Their interpretation is conditional on those streams.
