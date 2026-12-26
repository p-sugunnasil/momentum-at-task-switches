# Should momentum survive a task switch?

**A controlled study of block-orthogonal classifiers**

[Prompong Sugunnasil](https://orcid.org/0000-0002-5805-0866) · Chiang Mai University

This repository contains the code and numerical evidence for the study. At 768 saved checkpoints, the experiments compared interventions on optimizer state while holding the incoming model and subsequent minibatches fixed. Resetting momentum reduced early accuracy on gas sensor drift and improved it on Beijing air quality and rotated MNIST.

The [study design and chronology](protocols/README.md) explain how the matched comparisons relate to the complete training histories and the later clock experiment. The [figure instructions](plotting/README.md) document Figure 1 and Figure B.1. The [sensitivity analysis](journal_sensitivity/README.md) reconstructs Table D.1.

## Reproduce the results offline

Use Python 3.10–3.12 in a fresh environment. The numerical dependencies are pinned in `requirements.txt`. From the repository root, run the following commands.

```sh
python -m pip install -r requirements.txt
python reproduce.py --out reproduced
python replay_training.py from-state --stream synthetic
```

With the dependencies installed, neither command requires a network connection, a GPU, a cluster account or access to the study workspace. Run Python with numerical assertions enabled. The output directory must be new. `reproduced/effects.csv` contains 492 signed effect sizes and their interval limits in percentage points (pp). `reproduced/historical.json` contains the historical OGB comparison. The verifier independently reduces the granular scores and checks them against the archived estimates. The second command restores one saved pre-switch state per synthetic regime and verifies all five interventions across the exact next 32 batches.

### Sensitivity analysis and figures

The following commands reconstruct the four sensitivity summaries, all 78 single-unit omissions, and both figures. The figure scripts also require Matplotlib.

```sh
python journal_sensitivity/reproduce_sensitivity.py evidence/histories/measurements.csv new-influence-check
python -m pip install matplotlib==3.10.8
python -B plotting/recreate.py recreated-figures
```

## Paper-to-data map

| Paper section or display | Evidence and estimand |
|---|---|
| Historical OGB comparison, Appendix A | `evidence/historical/measurements.csv` contains all 3,680 measurements across OGB and its two synthetic controls, including terminal OGB validation and test scores. On OGB, compare Cayley momentum minus Cayley RSGD within each of ten seeds. Average held-out accuracy at steps 8 and 32 equally, then average the years 2013–2017 equally. The result is −0.552 pp, with a 95% paired-seed interval [−0.648, −0.469]. The first year's contrast is −2.185 pp and the mean of the four later years is −0.143 pp. These endpoint differences include the initialization period. |
| Complete-history experiment, main Figure 1, Table 2 and Appendix A Table A.1 | `evidence/histories/measurements.csv` contains the held-out integer correct counts and denominators for 23,450 probes on 700 trajectories. The gain per switch is (accuracy at step 4 + accuracy at step 16)/2 minus entry accuracy. Average subsequent switches equally; exclude the initial episode. The verifier also calculates entry, final and backward transfer. Backward transfer uses the final re-score of each earlier period minus its original step-32 score. Compare each of six controls against bias-corrected carry. Two real domains each have ten training seeds. The five synthetic regimes share eight independent teacher draws, each with two training seeds. Average training seeds within a teacher before resampling teachers. |
| Matched boundaries, main Table 1, Appendix B Figure B.1 and Tables B.1–B.2 | `evidence/matched/branches.csv` contains 3,072 arms across 768 source checkpoints. Mean accuracy at steps 4 and 16 is the primary endpoint. Carry and reset share entry weights, head, minibatches and step-zero predictions. The reset-minus-carry means on gas, Beijing and rotated handwriting are −1.186, +0.441 and +1.725 pp. The three pointwise 98⅓% conditional percentile intervals apply the registered Bonferroni allocation. Real-domain sampling units are twelve independent training seeds per fixed stream. Synthetic sampling units are eight paired teacher worlds, each containing two training seeds. All four branch contrasts and four endpoints are available for all nine streams. |
| Clock-only intervention, Appendix C Table C.1 | `evidence/clock/branches.csv` has 768 new age-only paths and 768 unchanged-carry replays. The interaction measures the effect of resetting the clock after deleting momentum minus the effect of resetting the clock while retaining momentum. The four conditional comparisons and interaction have descriptive 95% paired intervals, using the original matched-study bootstrap indices. |
| Historical calibration and optimization controls | The two `calibration.csv` / `grid.csv` files retain the historical-only candidate scores. `implementation/M2v02/optimizer.py` implements the Cayley step, first-moment correction and directional constraint. `forks.py` implements the matched interventions. `clock_kernels.py` contains restoration, clock intervention and factorial scoring. |

The archived checkpoints contain all nine state arrays per boundary, including both optimizer states and counter values. The replay verifier hashes all 768 states, checks all 636 successive carry links, and compares the score counts, prediction fingerprints and terminal states of the 768 archived carry replays. Real-domain uncertainty describes training variation conditional on these observed streams. The three domains do not constitute a random sample of deployments.

## Recompute predictions from saved states

`replay_training.py from-state` loads archived numeric weights and moments, restores each optimizer, recovers the original ID-specific minibatches and recomputes all five policies' held-out class predictions and cross entropies. It also checks the entire prediction vector's digest at each recorded probe. All six synthetic regimes have their exact generated input arrays in the package. The standard command samples the first teacher, optimizer seed and switch of every selected regime.

```sh
python replay_training.py from-state --stream synthetic --all-seeds
python replay_training.py matched --stream synthetic --all-seeds
python replay_training.py histories --stream synthetic --all-seeds
python replay_training.py historical --stream synthetic --all-seeds
```

`matched` and `histories` refit the original models from initialization and redo historical rate calibration. `from-state` conditions on the archived carry checkpoints and includes the additional clock-only arm. The historical control reproduces the original five years of the earlier comparison. Use `--stream NAME` to restrict cost and `--all-seeds` for the complete registered grid. Without `--all-seeds`, training processes one seed per selected domain and one world per synthetic regime. A historical synthetic rerun writes its generated input arrays under the selected data directory.

## Real-data replication

The original real-world data remain at their public providers. The optional commands below acquire the specified releases and convert the sensor data into the exact arrays needed for the portable training commands. You can also place the provider originals at the relative paths listed in `prepare_data.py` and omit `--download`. The preparation command verifies complete original file digests. For UCI data it then verifies each array's dtype, shape and SHA-256 so that container compression differences cannot change the checked numerical content.

```sh
python prepare_data.py --data reviewer-data --download uci-gas-drift uci-beijing-air mnist-rotated
python replay_training.py from-state --data reviewer-data --stream all --all-seeds
python replay_training.py matched --data reviewer-data --stream all --all-seeds
python replay_training.py histories --data reviewer-data --stream all --all-seeds
python prepare_data.py --data reviewer-data --download ogbn-arxiv
python replay_training.py historical --data reviewer-data --stream ogbn-arxiv --all-seeds
```

| Release | Source and use |
|---|---|
| UCI Gas Sensor Array Drift | Alexander Vergara (2012), 13,910 records, ten batches, 128 sensor features. UCI lists CC BY 4.0 and the original donor restricts use to research and excludes commercial use. The repository omits the original records and prepared features. [UCI record](https://doi.org/10.24432/C5RP6W) |
| Beijing Multi-Site Air Quality | Song Chen (2017), CC BY 4.0. The filtered panel contains 410,144 station-hours. Historical standardization uses only calibration fit rows. Within subsequent quarters the training/probe division groups stations by hour with a 48-hour exclusion. [UCI record](https://doi.org/10.24432/C5RK5G) |
| MNIST handwriting | LeCun, Bottou, Bengio and Haffner (1998), gradient-based learning for document recognition. The Keras distribution identifies CC BY-SA 3.0. Only original training images enter this study. Unique original images are assigned to the seven episodes before rotation; probes and fits do not share an original ID. [Original paper](https://doi.org/10.1109/5.726791) · [Keras distribution](https://keras.io/api/datasets/mnist/) |
| ogbn-arxiv | Hu et al. (2020), Open Graph Benchmark. Use the original release from the official OGB source, with the documented ODC-BY attribution and official time split. Only the earlier historical comparison depends on this release. [Dataset and splits](https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv) |

## Scientific code and numerical scope

The scientific optimizer, data preparation, calibration, training, fork generation and inference functions in `implementation/` are preserved from the experiment. The historical and supplementary clock files expose the original computational functions. The portable commands run locally. Historical directory names in the implementation identify the input layout used in the original experiments. `MANIFEST.json` records file sizes and SHA-256 checksums for the archived inputs, code, and documentation. The evidence CSVs and numeric NPZ files originate from the verified full runs. The raw-world seed namespaces and finite schedules are fixed. No operating system-specific scheduler configuration is needed. A fresh BLAS/library combination can yield different floating-point roundoff; state fingerprints refer to the archived arrays. Numerical reruns test archived probe counts, prediction digests where available, and explicit cross-entropy tolerances. A difference raises an error.

The code reports signed, paired differences in accuracy. The analysis averages repeated periods and switches within each original unit before estimating uncertainty.

## Citation

Sugunnasil, P. *Should momentum survive a task switch? A controlled study of block-orthogonal classifiers*. Research software and generated data, version 1.0.0. [GitHub repository](https://github.com/p-sugunnasil/momentum-at-task-switches).

The citation file identifies the author and version. Please cite the original dataset providers when using their data.
