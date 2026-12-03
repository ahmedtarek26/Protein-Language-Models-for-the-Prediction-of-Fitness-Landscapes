"""Validated, reproducible splits of the ProteinGym avGFP assay."""

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

ASSAY = "GFP_AEQVI_Sarkisyan_2016"
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
SUBSTITUTION = re.compile(rf"([{AMINO_ACIDS}])(\d+)([{AMINO_ACIDS}])")
DATA = Path(__file__).resolve().parent / "data"
WORKSPACE_DATA = DATA.parents[2] / "data"
INPUT_FILES = ("GFP_AEQVI.csv", "1EMA.pdb")
INPUT_DATA = DATA
if not all((DATA / name).is_file() for name in INPUT_FILES):
    if all((WORKSPACE_DATA / name).is_file() for name in INPUT_FILES):
        INPUT_DATA = WORKSPACE_DATA
ASSAY_CSV, TEMPLATE_PDB = (INPUT_DATA / name for name in INPUT_FILES)


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray

    def partitions(self):
        return {"train": self.train, "validation": self.validation, "test": self.test}


def read_assay(path=ASSAY_CSV):
    """Read the fixed assay reference and check every annotated mutation against it."""
    metadata = pd.read_csv(DATA / "assay.csv").set_index("DMS_id").loc[ASSAY]
    reference = metadata.target_seq
    if len(reference) != metadata.seq_len or not set(reference) <= set(AMINO_ACIDS):
        raise ValueError("Invalid reference in the avGFP assay metadata")

    records = []
    columns = ["mutant", "mutated_sequence", "DMS_score"]
    raw = pd.read_csv(path, usecols=columns)[columns]
    for label, sequence, score in raw.itertuples(index=False, name=None):
        substitutions = {}
        for token in str(label).split(":"):
            match = SUBSTITUTION.fullmatch(token)
            if match is None:
                raise ValueError(f"Invalid substitution in {label}")
            original, number, replacement = match.groups()
            position = int(number)
            if (
                not 1 <= position <= len(reference)
                or reference[position - 1] != original
                or original == replacement
                or position in substitutions
            ):
                raise ValueError(f"Substitution does not match the assay reference: {label}")
            substitutions[position] = (token, replacement)

        positions = tuple(sorted(substitutions))
        expected = list(reference)
        for position in positions:
            expected[position - 1] = substitutions[position][1]
        if sequence != "".join(expected) or not np.isfinite(score):
            raise ValueError(f"Inconsistent sequence or non-finite score for {label}")
        tokens = tuple(substitutions[position][0] for position in positions)
        records.append((":".join(tokens), sequence, float(score), tokens, positions, len(positions)))

    columns = ["variant_id", "sequence", "score", "substitutions", "positions", "depth"]
    frame = pd.DataFrame.from_records(records, columns=columns)
    if frame.empty or frame.sequence.duplicated().any():
        raise ValueError("Expected distinct, nonempty avGFP variant sequences")
    return frame.sort_values("variant_id", ignore_index=True), reference


def make_splits(frame, backbone, sample_size, seed):
    """Sample by genotype, then generate assay-specific evaluation partitions."""
    single = frame.index[frame.depth == 1].to_numpy()
    multiple = frame.index[frame.depth >= 2].to_numpy()
    multi_count = sample_size - len(single)
    if not 30 <= multi_count <= len(multiple):
        raise ValueError(f"Sample size must leave at least 30 multi-mutants after the {len(single)} singles")

    rng = np.random.default_rng(seed)
    sampled_multi = np.sort(rng.choice(multiple, size=multi_count, replace=False))
    pool = np.sort(np.concatenate((single, sampled_multi)))
    train, remaining = train_test_split(pool, test_size=0.30, random_state=seed)
    validation, test = train_test_split(remaining, test_size=2 / 3, random_state=seed)
    splits = {"random": Split(train, validation, test)}
    train, remaining = train_test_split(single, test_size=0.40, random_state=seed)
    validation, test = train_test_split(remaining, test_size=0.5, random_state=seed)
    splits["random_singles"] = Split(train, validation, test)

    residue_folds = frame.loc[single, "positions"].map(lambda positions: positions[0] % 5).to_numpy()
    for test_fold in range(5):
        val_fold = (test_fold + 1) % 5
        splits[f"positional_{test_fold}"] = Split(
            single[~np.isin(residue_folds, [test_fold, val_fold])],
            single[residue_folds == val_fold],
            single[residue_folds == test_fold],
        )

    train, validation = train_test_split(single, test_size=0.15, random_state=seed)
    splits["mutation_depth"] = Split(train, validation, sampled_multi)

    # Complete triplets let us score the deviation from measured single effects.
    measured_singles = set(frame.loc[single, "variant_id"])
    observed = np.isfinite(backbone).all(axis=(1, 2))
    doubles = frame.loc[frame.depth == 2]
    eligible = [
        index
        for index, row in doubles.iterrows()
        if set(row.substitutions) <= measured_singles and all(observed[p - 1] for p in row.positions)
    ]
    n_doubles = min(len(eligible), multi_count)
    paired = np.sort(rng.choice(eligible, size=n_doubles, replace=False))
    groups = frame.loc[paired, "positions"].map(lambda p: f"{p[0]}:{p[1]}").to_numpy()
    group_split = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train, remaining = next(group_split.split(paired, groups=groups))
    group_split = GroupShuffleSplit(n_splits=1, test_size=2 / 3, random_state=seed)
    validation, test = next(group_split.split(remaining, groups=groups[remaining]))
    splits["held_out_pairs"] = Split(paired[train], paired[remaining[validation]], paired[remaining[test]])

    validate_splits(frame, splits)
    return splits


def validate_splits(frame, splits):
    for name, split in splits.items():
        seen = set()
        seen_groups = set()
        for indices in split.partitions().values():
            if len(indices) < 2 or len(set(indices)) != len(indices) or seen.intersection(indices):
                raise ValueError(f"{name} must have disjoint, nonempty train, validation and test partitions")
            seen.update(indices)
            positions = frame.loc[indices, "positions"]
            if name.startswith("positional_"):
                if not positions.map(len).eq(1).all():
                    raise ValueError(f"{name} requires single mutants")
                groups = set(positions)
            elif name == "held_out_pairs":
                if not positions.map(len).eq(2).all():
                    raise ValueError(f"{name} requires double mutants")
                groups = set(positions)
            else:
                continue
            if seen_groups & groups:
                raise ValueError(f"Overlapping position groups in {name}")
            seen_groups.update(groups)
        if name == "mutation_depth" and (
            not frame.loc[np.r_[split.train, split.validation], "depth"].eq(1).all()
            or not frame.loc[split.test, "depth"].ge(2).all()
        ):
            raise ValueError("Mutation-depth training and validation require singles, and test requires multiples")
