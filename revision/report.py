"""Regenerate figures, paired contrasts and tables from immutable integer counts."""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "Reviewer_assets"
if not ASSETS.is_dir():
    ASSETS = HERE.parent
STREAMS = {
    "uci-gas-drift": "Gas",
    "uci-beijing-air": "Beijing",
    "mnist-rotated": "Rotated MNIST",
}
MARGINS = ("0", "0.1", "0.25", "0.5")
COLORS = {"carry": "#353535", "reset": "#0072B2", "project:0.5": "#D55E00",
          "direction:0.5": "#009E73", "length:0.5": "#A44986"}
OPTIMIZER_LABELS = {"sgd": "SGD", "adam": "Adam"}
LABELS = {"carry": "Carry", "reset": "Reset", "project:0.5": "Project",
          "direction:0.5": "Direction only", "length:0.5": "Length only"}


def interval(x):
    x = np.asarray(x)
    assert x.shape == (12,) and np.isfinite(x).all()
    draws = np.random.default_rng(42111).integers(0, len(x), (10000, len(x)))
    low, high = np.quantile(x[draws].mean(axis=1), [.025, .975])
    return float(x.mean()), float(low), float(high)


def read_table(folder, name):
    path = folder/f"{name}.csv"
    return pd.read_csv(path if path.is_file() else path.with_suffix(".csv.gz"))


def load(folder, name, switches):
    table = read_table(folder, name)
    keys = ["regime", "policy", "step", "seed", "period"]
    assert not table.duplicated(keys).any()
    assert (table.groupby(keys[:3]).size() == 12*switches).all()
    assert ((table.correct >= 0) & (table.correct <= table.n) & (table.n > 0)).all()
    table["accuracy"] = 100 * table.correct / table.n
    return table


def contrasts(curves, retention, study):
    output = []
    for name, frame in (("current", curves), ("previous", retention)):
        for regime, group in frame.groupby("regime"):
            policies = group.pivot(index=["seed", "period", "step"], columns="policy", values="accuracy")
            assert np.isfinite(policies.to_numpy()).all()
            zero = policies.xs(0, level="step")
            assert np.all(zero.to_numpy() == zero.carry.to_numpy()[:, None])
            endpoints = {f"{name}{step}": policies.xs(step, level="step")
                         for step in (32, 128)}
            if name == "current":
                endpoints["early"] = (policies.xs(4, level="step") + policies.xs(16, level="step")) / 2
                endpoints["current64"] = policies.xs(64, level="step")
            pairs = [(policy, "carry") for policy in policies if policy != "carry"]
            if regime == "archived":
                pairs.extend([("frozen-reset", "frozen-carry"), ("joint-reset", "head-reset")])
                for margin in MARGINS:
                    pairs.extend([(f"project:{margin}", f"length:{margin}"),
                                  (f"project:{margin}", f"direction:{margin}")])
            for endpoint, values in endpoints.items():
                for policy, reference in pairs:
                    delta = (values[policy] - values[reference]).groupby(level="seed").mean()
                    estimate, low, high = interval(delta)
                    output.append(dict(study=study, regime=regime, endpoint=endpoint, policy=policy,
                                       reference=reference, estimate=estimate, low=low, high=high))
                if regime == "archived":
                    interaction = values["joint-reset"] - values["head-reset"] - values.reset + values.carry
                    estimate, low, high = interval(interaction.groupby(level="seed").mean())
                    output.append(dict(study=study, regime=regime, endpoint=endpoint, policy="head-interaction",
                                       reference="factorial", estimate=estimate, low=low, high=high))
    return output


def graph(curves, diagnostics, figures):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "figure.dpi": 150})
    fig, grid = plt.subplots(2, 2, figsize=(8.2, 5.1), layout="constrained")
    axes = grid.ravel()
    for ax, (study, label) in zip(axes[:3], STREAMS.items()):
        archived = curves[study].query("regime == 'archived'")
        means = archived.groupby(["policy", "step"]).accuracy.mean()
        for policy, color in COLORS.items():
            series = means.loc[policy]
            ax.plot(series.index, series, color=color, label=LABELS[policy], lw=1.2)
        ax.set_title(label)
    ax = axes[3]
    means = curves["mlp"].groupby(["regime", "policy", "step"]).accuracy.mean()
    for method, linestyle in (("sgd", "-"), ("adam", "--")):
        for policy in ("carry", "reset"):
            series = means.loc[method, policy]
            ax.plot(series.index, series, color=COLORS[policy], ls=linestyle,
                    label=f"{OPTIMIZER_LABELS[method]} {policy}", lw=1.2)
    ax.set_title("Full-resolution MLP")
    ax.legend(frameon=False, fontsize=7)
    axes[0].legend(frameon=False, fontsize=7)
    for ax in axes[::2]:
        ax.set_ylabel("Current probe accuracy (%)")
    for ax in axes:
        ax.set_xlabel("Updates after switch")
        ax.set_xticks([0, 16, 32, 64, 128])
        ax.grid(axis="y", alpha=.25)
    fig.savefig(figures/"revision_curves.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(8.8, 4.5), sharex=True, layout="constrained")
    for column, (study, label) in enumerate(STREAMS.items()):
        archived = diagnostics[study].query("regime == 'archived' and step <= 32")
        for policy in ("carry", "reset", "project:0.5"):
            means = archived.loc[archived.policy == policy].groupby("step").cosine.mean()
            axes[0, column].plot(means.index, means, label=LABELS[policy], color=COLORS[policy])
        for margin, shade in zip(MARGINS, ("#404040", "#0072B2", "#009E73", "#D55E00")):
            frame = archived.loc[archived.policy == f"project:{margin}"]
            medians = frame.groupby("step").projection_ratio.median()
            axes[1, column].plot(medians.index, medians, label=margin, color=shade)
        axes[0, column].set_title(label)
        axes[0, column].axhline(0, color=".75", lw=.7)
        axes[1, column].axhline(1, color=".75", lw=.7)
        axes[1, column].set_xlabel("Update after switch")
    axes[0, 0].set_ylabel("Mean gradient–moment cosine")
    axes[1, 0].set_ylabel("Median projected / carry norm")
    axes[0, 0].legend(frameon=False, fontsize=7)
    axes[1, 0].legend(title="Margin", frameon=False, fontsize=7)
    fig.savefig(figures/"revision_diagnostics.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 2.7), layout="constrained")
    ax.axis("off")
    box = dict(boxstyle="round,pad=.45", fc="#edf4f7", ec="#416477")
    nodes = [(0.14, .5, "Carry history\nthrough the prior episode"),
             (.40, .5, "Copy weights, head state,\nblock moment and age"),
             (.68, .76, "Carry\nretain optimizer state"),
             (.68, .25, "Intervention\nchange state or update rule"),
             (.91, .5, "Paired probe scores\nat shared update counts")]
    for x, y, label in nodes:
        ax.text(x, y, label, ha="center", va="center", bbox=box, transform=ax.transAxes)
    for start, end in [((.26,.5),(.29,.5)), ((.51,.54),(.57,.73)), ((.51,.46),(.57,.28)),
                       ((.78,.74),(.82,.57)), ((.78,.25),(.82,.43))]:
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle":"->", "color":"#416477"})
    ax.text(.52,.95,"Shared ordered minibatches; carry at step 32 supplies the next checkpoint",
            ha="center", va="center", transform=ax.transAxes)
    ax.text(.62,.045,"Entry scores are shared before any update.", ha="center", transform=ax.transAxes)
    fig.savefig(figures/"revision_branches.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def make_tables(estimates, manuscript):
    cols = list(STREAMS)
    indexed = estimates.set_index(["study", "regime", "endpoint", "policy", "reference"])

    def cell(study, regime, policy, reference="carry", endpoint="early"):
        row = indexed.loc[study, regime, endpoint, policy, reference]
        return f"{row.estimate:+.2f} [{row.low:+.2f}, {row.high:+.2f}]"

    def row(label, regime, policy, reference="carry"):
        return " & ".join([label, *(cell(s, regime, policy, reference) for s in cols)]) + r" \\"

    lines = [row("Reset (archived rate)", "archived", "reset"),
             row("Reset (new common rate)", "common", "reset"),
             row("Reset (policy-specific rate)", "tuned", "reset"),
             row("Gradient-triggered restart", "archived", "restart"),
             row("Frozen head, reset vs. carry", "archived", "frozen-reset", "frozen-carry"),
             row("Head reset only", "archived", "head-reset"),
             row("Joint reset vs. head reset only", "archived", "joint-reset", "head-reset"),
             row("Block--head interaction", "archived", "head-interaction", "factorial")]
    (manuscript/"revision_reset_rows.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")
    lines = []
    for margin in MARGINS:
        for policy, label in (("project", "Project"), ("direction", "Direction only"), ("length", "Length only")):
            lines.append(row(f"{margin} & {label}", "archived", f"{policy}:{margin}"))
    (manuscript/"revision_margin_rows.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")
    lines = []
    for method in ("sgd", "adam"):
        lines.append(" & ".join([OPTIMIZER_LABELS[method], *(cell("mlp", method, "reset", endpoint=ep)
                                for ep in ("early", "current32", "current128", "previous128"))]) + r" \\")
    (manuscript/"revision_mlp_rows.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main(root, manuscript):
    estimates, detail, curves, diagnostic = [], [], {}, {}
    archived_original = pd.read_csv(ASSETS/"evidence/matched/branches.csv")
    for study, switches in zip([*STREAMS, "mlp"], [8, 11, 5, 5]):
        folder = root/"mlp" if study == "mlp" else root/"replay"/study
        assert (folder/"COMPLETE").is_file()
        curves[study] = load(folder, "curves", switches)
        retention = load(folder, "retention", switches)
        estimates.extend(contrasts(curves[study], retention, study))
        if study in STREAMS:
            original = archived_original.query("stream == @study").replace({"projected": "project:0.5"})
            replay = curves[study].query(
                "regime == 'archived' and policy in ['carry', 'reset', 'project:0.5'] and step in [0, 4, 16, 32]"
            )
            keys = ["seed", "period", "policy"]
            for step in (0, 4, 16, 32):
                expected = original.loc[original.policy.isin(["carry", "reset", "project:0.5"])].set_index(keys)
                observed = replay.loc[replay.step == step].set_index(keys)
                joined = observed.join(expected[[f"cur{step}_correct", f"cur{step}_n"]], validate="one_to_one")
                assert len(joined) == len(expected) == 36 * switches
                np.testing.assert_array_equal(joined.correct, joined[f"cur{step}_correct"])
                np.testing.assert_array_equal(joined.n, joined[f"cur{step}_n"])
            diagnostic[study] = read_table(folder, "diagnostics")
            archive = diagnostic[study].query("regime == 'archived'")
            for policy, frame in archive.groupby("policy"):
                for through in (32, 128):
                    early = frame.loc[frame.step <= through]
                    detail.append(dict(study=study, policy=policy, through=through, active=early.active.mean(),
                                       cosine=early.cosine.mean(), norm_ratio_median=early.projection_ratio.median(),
                                       norm_ratio_p90=early.projection_ratio.quantile(.9)))
    balanced_folder = root/"balanced"/"mnist-rotated"
    assert (balanced_folder/"COMPLETE").is_file()
    balanced = load(balanced_folder, "curves", 5)
    balanced_retention = load(balanced_folder, "retention", 5)
    pd.testing.assert_frame_equal(
        curves["mnist-rotated"].query("regime == 'archived'").reset_index(drop=True),
        balanced.query("regime == 'archived'").reset_index(drop=True),
    )
    estimates.extend(contrasts(balanced, balanced_retention, "mnist-balanced"))
    estimates = pd.DataFrame(estimates)
    detail = pd.DataFrame(detail)
    estimates.to_csv(root/"contrasts.csv", index=False)
    detail.to_csv(root/"diagnostic_summary.csv", index=False)
    (manuscript/"figures").mkdir(parents=True, exist_ok=True)
    make_tables(estimates, manuscript)
    graph(curves, diagnostic, manuscript/"figures")
    alignment = {}
    for study in STREAMS:
        frame = archived_original.query("stream == @study and policy == 'carry' and incoming_zero_norm == 0")
        pivot = curves[study].query("regime == 'archived' and step in [4, 16]").pivot(
            index=["seed", "period", "step"], columns="policy", values="accuracy"
        )
        gain = (pivot.reset - pivot.carry).groupby(["seed", "period"]).mean().rename("gain")
        grouped = frame.join(gain, on=["seed", "period"]).groupby("seed")[["incoming_cosine", "gain"]].mean()
        assert grouped.shape == (12, 2)
        alignment[study] = dict(incoming_mean=grouped.incoming_cosine.mean(),
                                seed_correlation=grouped.corr().loc["incoming_cosine", "gain"])
    (root/"alignment.json").write_text(json.dumps(alignment, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=HERE/"results")
    parser.add_argument("--manuscript", type=Path, default=HERE.parent/"Manuscript_versions/final/v07")
    options = parser.parse_args()
    main(options.results, options.manuscript)
