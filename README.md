# Predicting protein fitness from protein language models

Computational Genomics project · Ahmed Tarek Elsayed Mohamed Elsayed · University of Trieste

Can a model predict the score of a protein variant before its experimental score is known? We use ProteinGym measurements to train regressors on frozen protein language model embeddings and evaluate them on held-out variants.

## Why these two proteins?

| Protein | Experimental readout | Why include it? |
| --- | --- | --- |
| TEM-1 beta-lactamase | An antibiotic-resistance assay score | Tests prediction for an enzyme under selection. |
| avGFP | Log fluorescence | Tests prediction for a fluorescent protein with a different fold and readout. Its measured single and double mutants also let us compare a double mutant with the expectation from its individual substitutions. |

We fit models within each assay. Using two assays lets us see whether trends repeat across settings.

## How we tested the models

1. **Represent each variant.** ESM-2 uses the amino acid sequence. Structure-conditioned ESM3 also receives structure tokens. We use the difference between mutant and reference embeddings at changed positions.
2. **Predict the assay score.** We train Ridge, a multilayer perceptron (MLP), and XGBoost in the original study. GeoEpiNet is our optional regression head that adds a pair interaction with a distance weight.
3. **Test generalization.** Random splits hold out variants. Positional splits hold out mutation sites. Mutation-depth splits train on single mutants and test on multiple substitutions. The avGFP follow-up groups double mutants by the unordered pair of mutated positions.

## What we found

The best standard model by Spearman correlation used **ESM3 for TEM-1** and **ESM-2 for avGFP** on both archived splits below. Spearman measures how well predictions rank variants.

| Archived result | Best ESM-2 head | Best ESM3 standard head | GeoEpiNet |
| --- | ---: | ---: | ---: |
| TEM-1 random | 0.8600 | **0.9100** | 0.9000 |
| TEM-1 positional | 0.5800 | 0.6800 | **0.7029** |
| avGFP random | **0.7314** | 0.7302 | 0.7136 |
| avGFP positional | 0.4979 | 0.4531 | **0.5355** |

The avGFP positional result is exploratory. The archived report lists 1,985 training and 515 test variants. The published split rule gives 780 and 1,720 on the first 2,500 rows of our local assay file. The saved notebook output uses a different cohort. We could verify the scores as transcribed from the report, but could not recover the exact test membership.

### Optional avGFP follow-up

We completed a matched test on **283 double mutants at held-out residue pairs**. Each direct model below uses the same structure-conditioned ESM3 embeddings. Lower MAE and RMSE mean smaller fluorescence prediction errors.

| Model | Spearman ↑ | MAE ↓ | RMSE ↓ |
| --- | ---: | ---: | ---: |
| ESM3 + Ridge | 0.5326 | 0.1799 | 0.2534 |
| GeoEpiNet backbone | 0.5557 | 0.1667 | 0.2807 |
| GeoEpiNet uniform pairs | 0.5497 | **0.1618** | 0.2652 |
| GeoEpiNet distance-weighted pairs | **0.5562** | 0.1740 | 0.2892 |
| Calibrated measured singles | 0.6823 | 0.1067 | 0.1541 |

Uniform pairs gave the lowest MAE among the direct neural heads. Distance weighting improved Spearman by about 0.0005 relative to the backbone and increased both errors. With measured single-mutant scores available, all three residual heads matched the calibrated baseline.

## Run or read the project

- [Colab commands and avGFP benchmark](gfp/README.md#run-geoepinet-from-a-colab-terminal)
- [Project report](gfp/results/report.pdf) and [LaTeX source](gfp/report.tex)
- [Presentation](presentation/Protein_Fitness_Landscapes.pptx)
- [Original benchmark code](main.py) and [archived results documentation](gfp/README.md)
