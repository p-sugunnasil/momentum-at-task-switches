# Descriptive influence of individual seeds and switches

This supplement reconstructs planned secondary summaries for the R2 complete-history experiment from the original held-out integer counts. The input is evidence/histories/measurements.csv in the numerical reviewer supplement. It is byte-identical to the production dataset r2M-full01/measurements.csv (job 86663), SHA-256 f9cd9d72ea61fa2c7bb594607c5fc46f4a3a3dcc022d18c3b9f71d073ba9645d.

From the unpacked reviewer supplement directory, run:

    python journal_sensitivity/reproduce_sensitivity.py evidence/histories/measurements.csv new-influence-check

The program requires NumPy and pandas. It authenticates the integer-count file, requires the complete seed × switch × checkpoint × policy design, verifies fixed probe denominators, and refuses to overwrite an existing output directory. The output should reproduce the supplied summary.csv and leave_one.csv in journal_sensitivity/recomputed. The smaller file contains four stream-policy rows. The larger file identifies each of 78 omissions individually.

For each held-out probe, accuracy is 100 × correct / n. At each seed and switch, subtract carry's accuracy from the alternative policy at each step. The gain difference is half the sum of these differences at steps 4 and 16, minus their difference at step 0. Average equally over training seeds and over post-switch periods. A deleted unit removes a whole seed or a whole post-switch period; remaining units retain equal weights. The original primary analysis uses all eligible seeds and switches.

The minimum and maximum recomputed estimates describe the observed design's dependence on individual units. They are not interval estimates of population effects. The published main estimates and the archived 497-row Stage 06 ledger remain unchanged.
