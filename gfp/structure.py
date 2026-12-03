"""Map the observed 1EMA backbone to the ProteinGym avGFP reference."""

import numpy as np

from .data import AMINO_ACIDS

PDB_RESIDUES = dict(zip(
    "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(),
    AMINO_ACIDS,
))
PDB_RESIDUES["MSE"] = "M"
BACKBONE_ATOMS = ("N", "CA", "C")


def aligned_backbone(path, reference):
    """Use chain A's author numbering and verify its residue identities.

    Retain the measured coordinates at matching positions only. The modified
    chromophore and missing atoms remain unavailable.
    """
    lines = path.read_text().splitlines()
    if not lines or lines[0][62:66] != "1EMA":
        raise ValueError("The avGFP benchmark expects the 1EMA crystal template")
    coordinates = np.full((len(reference), len(BACKBONE_ATOMS), 3), np.nan, dtype=np.float32)
    observed = {}
    mismatches = {}
    for line in lines:
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM  ", "HETATM")) or line[21] != "A":
            continue
        atom = line[12:16].strip()
        residue = PDB_RESIDUES.get(line[17:20].strip())
        if residue is None or atom not in BACKBONE_ATOMS or line[16] not in " A":
            continue
        position = int(line[22:26])
        if not 1 <= position <= len(reference) or line[26] != " ":
            raise ValueError(f"Unexpected 1EMA residue number {position}")
        if residue != reference[position - 1]:
            mismatches[position] = (reference[position - 1], residue)
            continue
        key = (position, atom)
        # Prefer an unlabelled atom if the file provides alternate conformations.
        if key in observed and observed[key] == " ":
            continue
        observed[key] = line[16]
        coordinates[position - 1, BACKBONE_ATOMS.index(atom)] = [
            float(line[offset : offset + 8]) for offset in (30, 38, 46)
        ]

    complete = np.isfinite(coordinates).all(axis=(1, 2))
    if complete.sum() < 0.85 * len(reference) or len(mismatches) > 5:
        raise ValueError("The 1EMA residue numbering does not agree with the avGFP assay reference")
    coordinates[~complete] = np.nan
    return coordinates, mismatches


def pair_distance(positions, backbone):
    first, second = np.asarray(positions) - 1
    return np.linalg.norm(backbone[first, 1] - backbone[second, 1])
