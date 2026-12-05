"""Run the corrected, avGFP-only ProteinGym benchmark."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ASSAY, ASSAY_CSV, DATA, TEMPLATE_PDB, Split, make_splits, read_assay
from .evaluation import (
    baseline_predictions, distance_residual_predictions, metrics, plm_predictions, prediction_tables,
)
from .pair_prior import CALIBRATED_SINGLES, MEASURED_ADDITIVE, fit_pair_prior, measured_additive_scores
from .structure import aligned_backbone, pair_distance

DEFAULT_WT_SCORE = 3.72  # Table 1 in Gonzalez Somermeyer et al. (2022), eLife 75842.


def assay_report(frame, splits):
    memberships = []
    for name, split in splits.items():
        for partition, ids in split.partitions().items():
            part = frame.loc[ids, ["variant_id", "depth"]].assign(split=name, partition=partition)
            memberships.append(part)
    return pd.concat(memberships, ignore_index=True)


def evaluate_pair_residuals(frame, split, predictions, backbone, wt_score):
    doubles = frame.loc[split.test, ["variant_id", "positions"]].copy()
    doubles["distance_angstrom"] = [pair_distance(p, backbone) for p in doubles.positions]
    doubles["sum_single_scores_minus_wt"] = measured_additive_scores(frame, split.test, wt_score)
    additive = doubles.set_index("variant_id").sum_single_scores_minus_wt
    pairs = predictions[(predictions.split == "held_out_pairs") & (predictions.partition == "test")].copy()
    pairs["distance_angstrom"] = pairs.variant_id.map(doubles.set_index("variant_id").distance_angstrom)
    pairs["measured_additive_score"] = pairs.variant_id.map(additive)
    pairs["observed_epistasis"] = pairs.score - pairs.measured_additive_score
    pairs["predicted_epistasis"] = pairs.predicted - pairs.measured_additive_score

    calibrated = pairs[pairs.model == CALIBRATED_SINGLES].set_index("variant_id").predicted
    anchor = pairs.variant_id.map(calibrated)
    pairs["observed_after_calibration"] = pairs.score - anchor
    pairs["predicted_after_calibration"] = pairs.predicted - anchor
    scores = pd.DataFrame([
        {
            "model": name,
            **metrics(group.observed_epistasis.to_numpy(), group.predicted_epistasis.to_numpy()),
            "calibrated_residual_spearman": metrics(
                group.observed_after_calibration.to_numpy(), group.predicted_after_calibration.to_numpy()
            )["spearman"],
        }
        for name, group in pairs.groupby("model", sort=False)
    ])
    return pairs, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ASSAY_CSV)
    parser.add_argument("--pdb", type=Path, default=TEMPLATE_PDB)
    parser.add_argument("--samples", type=int, default=2500, help="Random cohort size, including all singles")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("gfp/results"))
    parser.add_argument("--cache", type=Path, default=Path("gfp/cache"))
    plm = parser.add_mutually_exclusive_group()
    plm.add_argument("--plm", action="store_true", help="Compute ESM-2/ESM3 embeddings and fit the matched controls")
    plm.add_argument("--pair-only", action="store_true", help="Run ESM3 with structure tokens on held-out pairs")
    parser.add_argument("--require-cuda", action="store_true", help="Stop if the requested PLM run cannot use CUDA")
    parser.add_argument("--batch-size", type=int, default=2, help="Frozen PLM inference batch size")
    parser.add_argument("--wt-score", type=float, default=DEFAULT_WT_SCORE, help="avGFP reference score on the assay scale")
    args = parser.parse_args()
    if args.batch_size < 1 or not np.isfinite(args.wt_score):
        parser.error("Batch size must be positive and wild-type score finite")

    if args.require_cuda and not (args.plm or args.pair_only):
        parser.error("--require-cuda requires --plm or --pair-only")

    compute = None
    if args.plm or args.pair_only:
        # Fail before any baseline output is written if an optional dependency is missing.
        import importlib.util
        dependencies = ("torch", "esm") if args.pair_only else ("torch", "transformers", "esm")
        missing = [lib for lib in dependencies if importlib.util.find_spec(lib) is None]
        if missing:
            parser.error(f"The requested PLM run requires {', '.join(missing)}")

        import torch

        if args.require_cuda and not torch.cuda.is_available():
            parser.error("CUDA is unavailable in this runtime. Select a compatible GPU.")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        compute = {
            "device": device.type,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda_version": torch.version.cuda,
        }
        print(f"PLM device: {compute['gpu'] or device.type}", flush=True)

    frame, reference = read_assay(args.csv)
    backbone, mismatches = aligned_backbone(args.pdb, reference)
    splits = make_splits(frame, backbone, args.samples, args.seed)
    membership = assay_report(frame, splits)
    counts = membership.groupby(["split", "partition"], sort=False).size().unstack()
    kept = np.unique(np.concatenate([ids for split in splits.values() for ids in split.partitions().values()]))
    print(counts[["train", "validation", "test"]].to_string(), flush=True)

    results = []
    all_predictions = []

    def record(split_name, name, predictions):
        tables, rows = prediction_tables(frame, splits[split_name], split_name, name, predictions)
        all_predictions.extend(tables)
        results.extend(rows)

    for name, split in splits.items():
        for model, values in baseline_predictions(frame, split, backbone, name == "held_out_pairs"):
            record(name, model, values)

    pair_split = splits["held_out_pairs"]
    pair_prior = fit_pair_prior(frame, pair_split, args.wt_score)
    n_train = len(pair_split.train)
    record("held_out_pairs", MEASURED_ADDITIVE, pair_prior.additive[n_train:])
    record("held_out_pairs", CALIBRATED_SINGLES, pair_prior.calibrated[n_train:])
    record(
        "held_out_pairs", "Calibrated singles + distance",
        distance_residual_predictions(frame, pair_split, backbone, pair_prior),
    )

    embedding_manifests = []
    if args.plm or args.pair_only:
        from .embeddings import MODES, cached_deltas
        from .geoepinet import paired_predictions

        plm_splits = {"held_out_pairs": pair_split} if args.pair_only else splits
        embedding_ids = (
            np.unique(np.concatenate(list(pair_split.partitions().values()))) if args.pair_only else kept
        )
        subset = frame.loc[embedding_ids].reset_index(drop=True)
        modes = ("ESM3 structure tokens",) if args.pair_only else MODES
        for mode in modes:
            deltas, manifest = cached_deltas(subset, reference, backbone, mode, args.cache, device, args.batch_size)
            embedding_manifests.append(manifest)
            pooled = deltas.mean()
            for name, split in plm_splits.items():
                local = Split(*(np.searchsorted(embedding_ids, ids) for ids in split.partitions().values()))
                for model, values in plm_predictions(pooled, local, subset.score.to_numpy(), args.seed):
                    record(name, f"{mode} + {model}", values)
                if name == "held_out_pairs" and mode == "ESM3 structure tokens":
                    for model, values in paired_predictions(
                        deltas, subset, local, backbone, device, args.seed, calibrated=pair_prior.calibrated,
                    ):
                        record(name, f"{mode} + {model}", values)
            del deltas, pooled
            if device.type == "cuda":
                torch.cuda.empty_cache()

    from .reporting import write_figures_and_tables

    predictions = pd.concat(all_predictions, ignore_index=True)
    scores = pd.DataFrame(results)
    pairs, pair_scores = evaluate_pair_residuals(
        frame, splits["held_out_pairs"], predictions, backbone, args.wt_score
    )

    args.output.mkdir(parents=True, exist_ok=True)
    membership.to_csv(args.output / "split_manifest.csv", index=False)
    predictions.to_csv(args.output / "predictions.csv", index=False)
    scores.to_csv(args.output / "metrics.csv", index=False)
    pairs.to_csv(args.output / "pair_residuals.csv", index=False)
    pair_scores.to_csv(args.output / "pair_residual_metrics.csv", index=False)
    run = {
        "assay": ASSAY,
        "evaluated_variants": len(kept),
        "data_rows": len(frame),
        "seed": args.seed,
        "random_cohort_size": args.samples,
        "wt_score": args.wt_score,
        "wt_score_source": (
            "Gonzalez Somermeyer et al. (2022), eLife 75842, Table 1, reported mean"
            if args.wt_score == DEFAULT_WT_SCORE else "command-line value"
        ),
        "assay_csv_sha256": sha256(args.csv.read_bytes()).hexdigest(),
        "metadata_sha256": sha256((DATA / "assay.csv").read_bytes()).hexdigest(),
        "pdb_sha256": sha256(args.pdb.read_bytes()).hexdigest(),
        "template_residues_available": int(np.isfinite(backbone).all(axis=(1, 2)).sum()),
        "masked_template_mismatches": mismatches,
        "packages": {lib: version(lib) for lib in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib")},
        "pair_calibration_weight": pair_prior.calibration_weight,
        "plm_executed": args.plm or args.pair_only,
        "plm_scope": "held_out_pairs" if args.pair_only else "full" if args.plm else None,
        "plm_compute": compute,
        "embeddings": embedding_manifests,
    }
    (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    write_figures_and_tables(scores, pairs, pair_scores, counts, run, args.output)
    print(f"Saved results to {args.output.resolve()}")


if __name__ == "__main__":
    main()
