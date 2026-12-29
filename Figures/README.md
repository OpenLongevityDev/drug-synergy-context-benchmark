# Figures and reproducible plotting code

Use Additional file 2 (numerical workbook) supplied separately with the manuscript. This distribution contains plotting source only.

Each script reads the supplied workbook. All empirical results come from recorded scores, counts or resampling summaries. The worked example in Figure 1d and the profile symbols in the graphical abstract are illustrations defined in the scripts. No web service, training environment or private file path is required for plotting.

| Output | Python source | Input sheets |
| --- | --- | --- |
| Figure 1 · Paired training results, worked example and the same-pair bound | [figure1.py](code/figure1.py) | Panels a–c use All models, Pooled replay and Schedules. Panel d is illustrative. Panel e adds Within pairs and AUC components. |
| Figure 2 · Within-pair ranking, uncertainty and order reversals | [figure2.py](code/figure2.py) | Within folds, Within pairs, Paired intervals, Reversals, Joint deletions, Order replay, Continuous ranking, Continuous intervals |
| Figure 3 · Transfer to unseen drugs | [figure3.py](code/figure3.py) | All models, Pooled replay, E minus controls |
| Figure S1 · Ordering of shared organoid donors | [supplementary.py](code/supplementary.py) | Donor ranks |
| Figure S2 · Sources of ranking loss and a calibration check | [supplementary.py](code/supplementary.py) | Rank components, All models, Pair corrections, Frequency correction |
| Graphical abstract (PDF and PNG) | [graphical_abstract.py](code/graphical_abstract.py) | Splits, All models, Pooled replay, Within pairs, Paired intervals |

The [analysis scripts](../Analysis/README.md) document how to reconstruct the fixed-pair estimates and reversal counts from the authorised prediction files. The workbook alone suffices to draw the figures.

## Reproduce the figures

Run the following commands from the directory containing this README using Python 3.13. The [shared module](code/common.py) handles input validation, fonts and export. The scripts write to a new `reproduced` directory by default.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r code/requirements.txt
python code/figure1.py
python code/figure2.py
python code/figure3.py
python code/graphical_abstract.py
python code/supplementary.py
```

The [pinned packages](code/requirements.txt) are sufficient for plotting. After installation, the scripts run offline. If you move the workbook, supply its location with `--input`. Use `--out` for another destination. The optional `--svg` switch exports editable SVG files alongside the PDFs.

```sh
python code/figure2.py --input "../Additional file 2.xlsx" --out reproduced --svg
```

## Interpretation and checks

- **Figure 1d** illustrates two drug pairs with five cell lines in a single fold. A fixed score per pair yields 16 correct orderings, eight ties and one error among 25 positive–negative comparisons. The code computes pooled ROC-AUC (0.80) and mean within-pair concordance (0.50) directly from the hypothetical scores and labels.
- **Figure 1a–c and 1e** report benchmark results. Panels a–c show matched expression minus each comparator. Points are schedule means. Lines cover all three paired schedule differences. Panel e shows the positive magnitude of the loss in pooled ROC-AUC relative to RNA-free. The same-pair weight is computed from `same_pair_pn / (positive × negative)`. It bounds the contribution from changing only the same-pair orderings. Both quantities use absolute ROC-AUC units. The x-axis is logarithmic. The two DeepDDS variants share a test panel.
- **Figure 2** averages the three schedule-specific concordances within each fold and then gives each fold equal weight. The paired differences are checked against the workbook. The intervals use the stored 2.5th and 97.5th percentiles from 5,000 paired reweightings. These are conditional sensitivity intervals at fixed predictions. Additional file 1, section S7, describes the weighting scheme and limitations. Panel c uses the Reversals sheet at zero tolerance. Both line rankings must be strictly correct. Grey crosses (×) give the orientation-randomisation expectation for matched profiles. Orange plus signs (+) give the corresponding expectation for reassigned profiles. Each reference uses the fitted orderings and ties of its own model and condition. The adjacent columns report observed and expected recovery as percentages. Excess is observed minus expected. Its contrast is matched excess minus reassigned excess, in percentage points, before rounding. A dagger marks a central joint-deletion range including zero. A double dagger marks a sign change after caching identical inputs and averaging drug orders in the two rescored models. The deletion ranges are sensitivity summaries. See S3 for the reference and the checks. Panel d uses continuous responses at gap zero, excluding exact response ties.
- **Figure 3a–b** show 100 × (matched score − comparator score). Each signed value is calculated from the original schedule means, then checked against the separate contrast worksheet before display rounding. The two heatmaps share a colour scale. **Figure 3c** reports absolute three-schedule means on the 0–1 scale. It includes all five model–setting combinations in which matched expression exceeds both controls on all three metrics before rounding, plus the MatchMaker comparison with unseen lines and two unseen drugs discussed in the Results. It is a selected set of examples. Use the complete matrices to assess the direction of effects. The workbook field `auprc` denotes average precision.
- **Figure S1** connects ranks for the two combinations measured in the same 13 organoid donors. Crossings share donors. The script checks the number and direction of switches.
- **Figure S2** separates the contributions of pair means and deviations to the difference in ROC-AUC. Panel a uses pooled test scores only for diagnosis. Panel b uses fitting means and weights chosen on the calibration partition. Its zero line is the binary pair-frequency predictor. See S9 for the two distinct reference points.
- **Graphical abstract** illustrates matched profiles, zero vectors and reassigned profiles. Each point shows the change for one variant relative to RNA-free. Vertical offsets separate nearby points. The ranges give the smallest and largest changes across the eight variants. The footer summarises the paired resampling intervals against reassignment from Figure 2b. The PNG is 920 × 300 pixels.
- **Scope** covers reproducing figures from the aggregate data in Additional file 2. Retraining and generating new resampling draws require the corresponding upstream inputs and analyses. The scripts contain no individual-level observations.

Figures 1–3 are 170 mm wide. PDF text uses embedded subsets of DejaVu Sans. For manual editing, install the matching font and retain a separate working copy. A new run can overwrite files in the chosen output directory.
