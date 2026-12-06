# Protein fitness landscapes with ESM-2, ESM3, and GeoEpiNet

The [project report](results/report.pdf) covers the original two-assay study, the GeoEpiNet architecture, and the reproducible avGFP evaluation. Section 2 has a diagram of the two GeoEpiNet branches and a results table for the three matched conditions.

## GeoEpiNet

GeoEpiNet is the custom regression head developed for the project. Its backbone MLP uses the mean of the mutated-site embeddings. A second branch combines two distinct site embeddings and optionally scales their interaction by the distance between the residues. The model adds the two branches to predict fluorescence. [Model implementation](geoepinet.py)

The revised experiment trains on double mutants and tests on held-out residue pairs. Backbone-only, uniform-pair, and distance-weighted models use the same test examples. their results are reported in the project overview. The available results include the avGFP baselines and the distance-feature Ridge comparison. [Saved baseline metrics](results/test_summary.csv)

### Residual GeoEpiNet

When the two single-mutant effects are measured, the residual model starts from their calibrated additive prediction. It uses a monotonic calibration fitted on the training doubles. Validation MAE chooses the blend between the raw additive score and the calibrated score, then selects the residual network checkpoint with a zero correction available. The residual head and direct head share the same three pair controls. [Global epistasis in avGFP](https://pmc.ncbi.nlm.nih.gov/articles/PMC6094095/)

On the main held-out-pair split, calibration reduced RMSE from **0.1774** to **0.1541**, with Spearman unchanged at **0.6823**. Across grouped redraws with seeds 42, 73, 109, 137, and 173, calibration reduced MAE and RMSE on each test set. The simple distance residual had a small, mixed effect. These data establish the calibrated baseline that the residual neural head must beat. [Test metrics](results/test_summary.csv)

The [root README](../README.md) contains the original two-assay benchmark, including ESM-2, ESM3, and GeoEpiNet. The project report reproduces the key archived scores with their provenance and limitations.

## Run GeoEpiNet from a Colab terminal

Select a GPU runtime in Colab. Request access to the
[ESM3 open checkpoint](https://huggingface.co/biohub/esm3-sm-open-v1)
before starting. In a terminal, `hf auth login` prompts for a Hugging Face
read token. Keep the token out of notebook cells and Git.

```bash
git clone --depth 1 https://github.com/ahmedtarek26/Protein-Language-Models-for-the-Prediction-of-Fitness-Landscapes.git
cd Protein-Language-Models-for-the-Prediction-of-Fitness-Landscapes
nvidia-smi
python -m pip install -r gfp/requirements-gpu.txt
hf auth login
bash gfp/download_inputs.sh
python -m gfp.benchmark --pair-only --require-cuda --batch-size 1 --output runs/avGFP-pairs
```

This runs the CPU baselines and extracts structure-conditioned ESM3 embeddings
only for the held-out-pair experiment. It fits the direct and residual
GeoEpiNet controls on the original seed-42 split. For the broader comparison
across ESM-2 and both ESM3 embedding modes, use `--plm` in place of
`--pair-only` and set a separate output directory.

Read `runs/avGFP-pairs/test_summary.csv` for fitness metrics and
`pair_residual_metrics.csv` in the same directory for residual metrics.
Download the output and `gfp/cache/` before your Colab runtime ends.
The benchmark's `run.json` records the assay and structure hashes. To repeat
the archived run with exactly the same files, supply your archived
`GFP_AEQVI.csv` and `1EMA.pdb` with `--csv` and `--pdb`.

## Reproduce the baseline run

From the repository root, install the CPU dependencies and use the local avGFP variant CSV and 1EMA PDB file.

```bash
python -m pip install -r gfp/requirements.txt
python -m gfp.benchmark --csv ../data/GFP_AEQVI.csv --pdb ../data/1EMA.pdb \
  --samples 2500 --seed 42 --output ../results/avGFP
python -m unittest -v gfp.test_benchmark
```

The command assumes a checkout inside the local `project/` directory, with
`GFP_AEQVI.csv` and `1EMA.pdb` in the adjacent `data/` directory. Elsewhere,
point `--csv` at the ProteinGym `GFP_AEQVI_Sarkisyan_2016.csv` and `--pdb` at
your [1EMA PDB file](https://www.rcsb.org/structure/1EMA). Choose a local
`--output` directory for the new run. The benchmark and test suite find the
input pair in `gfp/data/` or the adjacent `../data/` by default.
The reference sequence comes from the
included ProteinGym metadata row. The validated CSV contains 51,714 unique
variants. The exact input hashes and software versions are in
[run.json](results/run.json). The archived run used the
[bundled 1EMA mirror](https://github.com/landajuela/protein-structural-metrics/blob/main/data/1EMA.pdb).

## Run the matched ESM comparison

Use an environment with PyTorch, Transformers, and the ESM SDK and access to the named pretrained checkpoints. A GPU is practical for the 650M and 1.4B models. The same inputs, seed, and sample size give the same split memberships.

```bash
python -m gfp.benchmark --csv ../data/GFP_AEQVI.csv --pdb ../data/1EMA.pdb \
  --samples 2500 --seed 42 --plm --output ../results/avGFP-plm
```

The experiment fits Ridge, MLP, and Extra Trees to each frozen representation. It compares ESM-2 sequence embeddings with ESM3 sequence embeddings, then uses the same ESM3 checkpoint and heads to estimate the incremental effect of the fixed template tokens. The ESM3 ablation uses the structure-token input and keeps explicit coordinate attention outside that comparison. Alignment excludes unresolved or mismatched residues. A failed structural encoding stops the PLM run. Caches are keyed by variants, reference, template, embedding mode, and software version.

Only the held-out-pair experiment fits GeoEpiNet. Its three heads share the same initialization, training protocol, and two ESM3 site vectors per double mutant. The backbone-only, uniform-pair, and distance-weighted versions test the effect of adding interactions and the incremental effect of distance.

## Evaluation protocols

| Protocol | Train and validation | Test |
|---|---|---|
| Random, mixed depths | Split a pool of all singles and sampled multis by unique sequence | Other unique sequences in that pool |
| Random, singles | Random subsets of singles | Held-out singles |
| Positional | Singles at residues assigned to three training folds and one validation fold | Singles at an unseen modulo fold, rotating across all five folds |
| Singles to multiples | Separate training and validation singles | Multi-mutants, also evaluated at depths 2, 3 and 4+ |
| Held-out pairs | Double mutants grouped by unordered residue pair | Double mutants at distinct pairs, with observed coordinates and both single effects available |

Variant selection is seeded and independent of observed scores. Validation MAE selects Ridge regularization, fixed model candidates, and the GeoEpiNet checkpoint. Models fit training labels only. The held-out-pair residuals use the measured single effects and published approximate wild-type log fluorescence of 3.72. This reference can be supplied with `--wt-score` when an assay-matched measurement is available. Its value shifts all observed epistasis residuals by a constant and affects their sign and the error of the zero-epistasis baseline.

## Related research

- [ProteinGym](https://papers.nips.cc/paper_files/paper/2023/hash/cac723e5ff29f65e3fcbb0739ae91bee-Abstract-Datasets_and_Benchmarks.html) established position-aware supervised evaluation. The revision rotates all five modulo folds on singles and adds explicit validation residues for each rotation.
- [FLIP](https://openreview.net/pdf?id=ZCv5cetRuN) established mutation-depth splits. [Hie et al.](https://doi.org/10.1016/j.cels.2020.09.007) already trained on avGFP sequences with at most one substitution and evaluated on multi-mutants from the same study. Their score handling and test set differ from this run.
- [Sarkisyan et al.](https://doi.org/10.1038/nature17995) measured avGFP epistasis against additive log-fluorescence effects. [Johansson et al.](https://www.sciencedirect.com/science/article/pii/S0022283623000906) studied the same landscape with a global nonlinear map of additive effects. This motivates comparison with an additive baseline and care in interpreting a departure from additivity as a direct residue interaction.
- [Zhang et al.](https://papers.nips.cc/paper_files/paper/2024/hash/b7d795e655c1463d7299688d489e8ef4-Abstract-Conference.html) compared sequence and structure contributions to fitness prediction. The incremental question here is whether the same ESM3 checkpoint gains predictive accuracy from avGFP structure tokens under matched splits and heads.

## Results and report

The saved baseline run evaluates the training mean, a position-independent amino-acid-change Ridge, position-specific additive Ridge, and additive Ridge with a distance feature on held-out pairs. The data were run locally. The Colab follow-up completed the held-out-pair PLM mode and neural controls in a separate run.

- The benchmark generates `split_manifest.csv`, `predictions.csv`, and `pair_residuals.csv` in the output directory.
- [Test summary](results/test_summary.csv) and [metrics by split and depth](results/metrics.csv)
- [Regression figure](results/regression_results.png) and [pair residual figure](results/avGFP_epistasis.png)
- [Observed and predicted pair residual metrics](results/pair_residual_metrics.csv)
- [Revised report](results/report.pdf) and [LaTeX source](report.tex)

The benchmark generates the figure files and the LaTeX table inputs from the same predictions. To rebuild the PDF, run `pdflatex -halt-on-error -output-directory=gfp/results gfp/report.tex` twice from the repository root.

## Estimate uncertainty on the held-out-pair test

Run this on the completed Colab prediction export. It resamples whole residue
pairs and compares the three direct GeoEpiNet heads on the same resampled
examples. The percentile intervals describe test-set sampling uncertainty for
these fitted models on this split. Positive Spearman differences favor the
first model. Negative MAE and RMSE differences favor the first model.

```bash
python -m gfp.bootstrap_pairs runs/avGFP-pairs/pair_residuals.csv \
  > runs/avGFP-pairs/pair_bootstrap.csv
```
