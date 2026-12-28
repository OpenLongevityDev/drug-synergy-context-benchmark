# Drug synergy context benchmark

Analysis code for *Does gene expression improve cell-line discrimination in drug synergy models?*

A high pooled ROC-AUC can reflect differences between drug pairs. To evaluate discrimination between cell lines, hold the combination fixed and compare lines with different outcomes. To ask whether the ordering is specific to the combination, check whether a model recovers opposite rankings of the same two lines for two different drug pairs.

This repository contains the evaluation and plotting code. It includes a synthetic example that runs without study files.

## Start with six invented records

We tested the scripts with Python 3.13 and NumPy 2.2.4. The example and unit tests need only NumPy.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.2.4
python Analysis/evaluate.py Analysis/example.csv --draws 5000
python -m unittest discover -s Analysis -v
```

Two of the three combinations support binary ranking. The third has unequal responses on the same side of the threshold. Only the continuous analysis includes that contrast. In the single eligible reversal, matched expression orders both combinations correctly. Its conditional randomisation expectation is 0.5. This example illustrates the calculations and is too small for inference.

## Choose a workflow

| Goal | Start here | Required input |
| --- | --- | --- |
| Evaluate another model | [CSV evaluator](Analysis/evaluate.py) and [input guide](Analysis/README.md) | Matched, RNA-free and reassigned scores on the same labelled records |
| Recreate the five held-out rotations and expression reassignment | [Split generator](Analysis/splits.py) | Ordered cell-origin and drug-connectivity groups and row indices |
| Reproduce the statistical baseline | [Pair history](Analysis/pair_history.py) | Fitting and calibration outcomes plus split indices |
| Calculate pooled macro-F1, ROC-AUC, average precision and the ROC-AUC decomposition | [Pooled analysis](Analysis/pooled.py) | Fixed scores, decisions, labels and pair identifiers |
| Estimate binary and continuous within-pair concordance | [Concordance and paired resampling](Analysis/within.py) | Outcomes, origin IDs and connectivity groups |
| Evaluate changes in cell-line order | [Reversals](Analysis/reversals.py) and [sensitivity analyses](Analysis/influence.py) | Full prediction archive, plus drug order for the order check |
| Check reported results | [Reproduction guide](Analysis/README.md) and [verification script](Analysis/verify.py) | Recomputed summaries and the supplementary workbook |
| Regenerate Figures 1–3 and the graphical abstract | [Plotting guide](Figures/README.md) | Additional file 2 from the manuscript |

## Regenerate the figures

Obtain **Additional file 2.xlsx** with the manuscript and place it in the repository root next to this README. Use the `--input` option to specify a different path. The figures use aggregate data only.

SHA-256 of the workbook used for this revision is `ababc2bd95fcbb4abcc550012701a4eb86eaac222bc6d14acb0a0c2a00c3f211`.

```sh
python -m pip install -r requirements.txt
python Figures/code/figure1.py
python Figures/code/figure2.py
python Figures/code/figure3.py
python Figures/code/graphical_abstract.py
```

The plots are written to the reproduced directory. Use `--svg` for editable SVGs in addition to the vector PDFs. For the input sheets, units and selection rule for Figure 3c, see the [plotting guide](Figures/README.md).

## Scope and interpretation

The manuscript compares eight variants from seven released families. The three neural conditions use matched query-cell expression (E), zeros in that channel (RNA-free) or intact profiles reassigned between lines. Pair history is a separate baseline fitted on training records.

The within-pair and reversal analyses are exploratory. Recovery of a reversal requires both strict orderings to be correct. The orientation-randomisation expectation depends on the fitted model and the input condition. The paired resampling intervals describe changes in panel composition with fixed predictions. They do not measure variation from retraining.

## Data and software boundaries

The manuscript supplies the aggregate workbook separately. The [data guide](Analysis/README.md) lists the additional inputs needed to recompute the reported numbers. This repository excludes record-level observations, prediction archives, donor data, model weights, third-party model implementations and raw source databases. Access to these inputs depends on their respective providers and terms.

The code covers evaluation of fixed predictions, the statistical control, split construction and plotting. Retraining the seven model families also requires the model releases, their adaptations, training configurations and original resolved inputs. No training credentials or external services are needed to run the example or render the figures.
