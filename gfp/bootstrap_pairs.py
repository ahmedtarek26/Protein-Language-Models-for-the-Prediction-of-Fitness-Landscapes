"""Paired residue-pair bootstrap for the Colab held-out test predictions."""

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata

PREFIX = "ESM3 structure tokens + GeoEpiNet "
MODELS = [PREFIX + mode for mode in ("backbone only", "uniform pairs", "distance-weighted pairs")]
COMPARISONS = [(1, 0), (2, 0), (2, 1)]


def score(y, predictions):
    ranks = rankdata(np.column_stack([y, predictions]), axis=0)
    rho = np.corrcoef(ranks, rowvar=False)[0, 1:]
    errors = predictions - y[:, None]
    return np.column_stack([rho, np.abs(errors).mean(axis=0), np.sqrt((errors**2).mean(axis=0))])


def differences(scores):
    return np.array([scores[a] - scores[b] for a, b in COMPARISONS])


def bootstrap(path, draws, seed):
    data = pd.read_csv(path)
    data = data.loc[
        (data["split"] == "held_out_pairs") & (data["partition"] == "test") & data.model.isin(MODELS)
    ]
    baseline = data[data.model == MODELS[0]].set_index("variant_id").score
    table = data.pivot(index="variant_id", columns="model", values="predicted").reindex(columns=MODELS)
    y = baseline.reindex(table.index).to_numpy()
    predictions = table.to_numpy()
    if not len(y) or not np.isfinite(np.column_stack([y, predictions])).all():
        raise ValueError("Provide complete, finite Colab test predictions for all three direct GeoEpiNet heads.")

    pairs = {}
    for i, variant in enumerate(table.index):
        positions = tuple(sorted(map(int, re.findall(r"[A-Z](\d+)[A-Z]", variant))))
        if len(positions) != 2 or positions[0] == positions[1]:
            raise ValueError(f"Expected a double mutant, got {variant}")
        pairs.setdefault(positions, []).append(i)
    groups = list(pairs.values())
    if len(groups) < 2:
        raise ValueError("At least two residue pairs are required.")

    observed = differences(score(y, predictions))
    rng = np.random.default_rng(seed)
    samples = np.empty((draws, *observed.shape))
    for draw in range(draws):
        ids = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        samples[draw] = differences(score(y[ids], predictions[ids]))
    low, high = np.nanquantile(samples, [0.025, 0.975], axis=0)
    return pd.DataFrame([
        {
            "comparison": f"{MODELS[a].removeprefix(PREFIX)} minus {MODELS[b].removeprefix(PREFIX)}",
            "metric": metric,
            "difference": observed[k, j],
            "ci_low": low[k, j],
            "ci_high": high[k, j],
            "variants": len(y),
            "pairs": len(groups),
            "valid_draws": np.isfinite(samples[:, k, j]).sum(),
            "seed": seed,
        }
        for k, (a, b) in enumerate(COMPARISONS)
        for j, metric in enumerate(("spearman", "mae", "rmse"))
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("--draws must be at least 2")
    print(bootstrap(args.predictions, args.draws, args.seed).to_csv(index=False), end="")


if __name__ == "__main__":
    main()
