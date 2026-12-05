"""Generate figures and LaTeX tables from the same saved evaluation."""

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from .pair_prior import CALIBRATED_SINGLES, MEASURED_ADDITIVE

DISPLAY = {
    "random": "Random, mixed depths",
    "random_singles": "Random, singles",
    "positional": "Positional (five folds)",
    "mutation_depth": "Singles to multiples",
    "held_out_pairs": "Held-out pairs",
}


def summarize(scores):
    test = scores[(scores.partition == "test") & (scores.depth == "all")].copy()
    positional = test[test.split.str.startswith("positional_")]
    average = positional.groupby("model", sort=False)[["spearman", "mae", "rmse", "ndcg_at_10pct"]].mean()
    average["fold_spearman_sd"] = positional.groupby("model", sort=False).spearman.std()
    average["split"] = "positional"
    average["partition"] = "test"
    average["depth"] = "all"
    return pd.concat([test.drop(positional.index), average.reset_index()], ignore_index=True)


def fit_plot(summary, output):
    models = list(summary.model.unique())
    fig, axes = plt.subplots(1, len(DISPLAY), figsize=(14, max(3.2, 0.26 * len(models) + 1.8)), sharey=True)
    colors = ["#60508e" if model.startswith("ESM3") else "#187273" for model in models]
    for ax, (key, label) in zip(axes, DISPLAY.items(), strict=True):
        values = summary.loc[summary.split == key].set_index("model").reindex(models)
        ax.axvline(0, color="#393939", lw=0.8)
        ax.barh(np.arange(len(models)), values.spearman, color=colors)
        for i, row in enumerate(values.itertuples()):
            if np.isfinite(row.fold_spearman_sd):
                ax.errorbar(row.spearman, i, xerr=row.fold_spearman_sd, fmt="none", color="black", capsize=2)
        ax.set_title(label, fontsize=9)
        ax.set_xlim(-1, 1)
        ax.set_xlabel("Spearman ρ")
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.24)
    axes[0].set_yticks(range(len(models)), labels=models, fontsize=8)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(output / "regression_results.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def pair_plot(pairs, output):
    rows = pairs[pairs.model == "Measured-singles additive null"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.scatter(rows.distance_angstrom, rows.observed_epistasis, s=12, alpha=0.55, color="#187273")
    ax.axhline(0, color="#393939", linewidth=0.9)
    ax.axvline(8, color="#60508e", linestyle="--", linewidth=0.9, label="8 Å decay scale")
    ax.set_xlabel("Cα distance in 1EMA (Å)")
    ax.set_ylabel("Deviation from measured additive score")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "avGFP_epistasis.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def latex_number(value):
    return f"{value:.3f}" if np.isfinite(value) else "--"


def write_figures_and_tables(scores, pairs, pair_scores, counts, run, output):
    summary = summarize(scores)
    summary.to_csv(output / "test_summary.csv", index=False)
    fit_plot(summary, output)
    pair_plot(pairs, output)
    lines = [
        r"\newcommand{\RunSeed}{" + str(run["seed"]) + "}",
        r"\newcommand{\CohortSize}{" + str(run["random_cohort_size"]) + "}",
        r"\newcommand{\WTScore}{" + str(run["wt_score"]) + "}",
        r"\newcommand{\PairTestCount}{" + str(counts.at["held_out_pairs", "test"]) + "}",
        r"\newif\ifPLMRun",
        r"\PLMRuntrue" if run["plm_executed"] and run.get("plm_scope") != "held_out_pairs" else r"\PLMRunfalse",
        r"\newcommand{\SplitRows}{%",
    ]
    for name, row in counts.iterrows():
        if name.startswith("positional_"):
            label = f"Positional fold {name[-1]}"
        else:
            label = DISPLAY[name]
        lines.append(f"{label} & {row.train} & {row.validation} & {row.test}" + r" \\")
    lines += ["}", r"\newcommand{\MetricRows}{%"]
    # Show the completed independent baseline run in the report. The full model
    # table for PLM runs lives in test_summary.csv.
    subset = summary[summary.model.isin(["Amino-acid Ridge", "Additive Ridge", "Additive + distance Ridge"])]
    for name in DISPLAY:
        for row in subset[subset.split == name].itertuples():
            values = [latex_number(v) for v in (row.spearman, row.mae, row.rmse)]
            lines.append(" & ".join([DISPLAY[name], row.model, *values]) + r" \\")
    lines += ["}", r"\newcommand{\ResidualRows}{%"]
    for row in pair_scores.itertuples():
        if row.model.startswith(("Mean", "Amino-acid", "Additive", "Measured-singles", CALIBRATED_SINGLES)):
            values = [latex_number(v) for v in (row.spearman, row.mae, row.rmse)]
            lines.append(" & ".join([row.model, *values]) + r" \\")
    lines += ["}", r"\newcommand{\GeoRows}{%"]
    paired = summary[summary.split == "held_out_pairs"].set_index("model")
    epistasis = pair_scores.set_index("model")
    names = {
        "Measured singles, raw sum": MEASURED_ADDITIVE,
        CALIBRATED_SINGLES: CALIBRATED_SINGLES,
        "Calibrated singles + distance": "Calibrated singles + distance",
    }
    for variant, short in (("GeoEpiNet", "Direct head"), ("Residual GeoEpiNet", "Residual head")):
        for mode, label in (
            ("backbone only", "backbone"),
            ("uniform pairs", "uniform pairs"),
            ("distance-weighted pairs", "weighted pairs"),
        ):
            names[f"{short}, {label}"] = f"ESM3 structure tokens + {variant} {mode}"
    for label, model in names.items():
        if model in paired.index:
            values = [
                paired.at[model, "spearman"], paired.at[model, "mae"], paired.at[model, "rmse"],
                epistasis.at[model, "calibrated_residual_spearman"],
            ]
            cells = [latex_number(v) for v in values]
        else:
            cells = ["Pending"] * 4
        lines.append(" & ".join([label, *cells]) + r" \\")
    lines.append("}")
    (output / "report_tables.tex").write_text("\n".join(lines) + "\n")
