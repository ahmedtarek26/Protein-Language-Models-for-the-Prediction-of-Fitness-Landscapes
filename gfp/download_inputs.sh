#!/usr/bin/env bash
set -euo pipefail

data_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/data" && pwd)"
scratch="$(mktemp -d "$data_dir/.download.XXXXXX")"
trap 'rm -rf "$scratch"' EXIT

if [[ ! -s "$data_dir/GFP_AEQVI.csv" ]]; then
    curl -fsSL --retry 3 'https://zenodo.org/records/15293562/files/DMS_ProteinGym_substitutions.zip' \
        -o "$scratch/substitutions.zip"
    unzip -p "$scratch/substitutions.zip" '*GFP_AEQVI_Sarkisyan_2016.csv' > "$scratch/assay.csv"
    mv "$scratch/assay.csv" "$data_dir/GFP_AEQVI.csv"
fi

if [[ ! -s "$data_dir/1EMA.pdb" ]]; then
    curl -fsSL --retry 3 'https://raw.githubusercontent.com/landajuela/protein-structural-metrics/main/data/1EMA.pdb' \
        -o "$scratch/1EMA.pdb"
    (cd "$scratch" && echo 'f1b9fdc2b871cc41f21f645a21b4948ce12d79b29197256330b108c9b503b088  1EMA.pdb' | sha256sum -c)
    mv "$scratch/1EMA.pdb" "$data_dir/1EMA.pdb"
fi
