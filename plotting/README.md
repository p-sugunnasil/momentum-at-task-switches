# Regenerating the two scientific figures

From the unpacked reviewer ZIP run:

    python -B plotting/recreate.py recreated-figures

The original Python renderers use NumPy 1.26.4, Matplotlib 3.10.8 and DejaVu Sans. OpenAI Codex assisted in implementing plotting code. Data records and fixed positions determine the vector marks. The r2/manifest.json extract supplies the two validated file hashes and run fields needed by the original renderer. Its original source digest is preserved. The four original numerical evidence folders contain the lower-level counts.

- Figure 1, panel A uses the paired gains in r2/trajectories.csv for ten seeds in each of two streams, with the 97.5% intervals in r2/contrasts.csv. Panel B uses the intervention estimates and 95% teacher-level intervals from contrasts.csv, for two policies across five regimes. original_code/make_displays.py uses fixed offsets for overlaid markers.
- Figure B.1 filters r3/switch_effects.csv to teacher 0, metric early and reset__carry. Each of the 24 empirical switches contributes twelve seed differences, giving 288 points. The lines connect seed means within a stream. original_code/plot_boundaries.py uses fixed horizontal offsets, with no smoothing.
- The driver recreates the scientific curves, points, intervals and deterministic display data. The original main figure PDF includes a creation date, which may change on rebuild. Rasterized page signatures and input identities are in figure_provenance.json.
