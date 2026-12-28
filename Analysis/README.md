# Evaluating cell-line discrimination

## A six-row example with no private inputs

From this directory, using Python 3.13 with NumPy installed, run

```sh
python3 evaluate.py example.csv --draws 5000 > example-results.json
python3 -m unittest discover -s . -v
```

[The example](example.csv) contains invented scores. Two of three pairs support binary comparisons. The third has two unequal responses below the threshold and contributes only to continuous ranking. The one binary reversal is recovered by matched expression, with an orientation-randomisation expectation of 0.5. This example tests arithmetic. It has too little support for inference.

[The standalone module](evaluate.py) accepts one variant and one setting per UTF-8 CSV. Each row represents one record in one fold and schedule. Assign distinct record IDs to repeats, keeping each fold and record key stable across schedules. Supply all schedules on the same records. The three score columns are E, RNA-free and Reassigned. Higher scores predict the positive outcome. Supply the binary label (0 or 1) and optionally the native response for continuous comparisons. Cell, origin and drug identifiers must be stable across folds. Pairs are unordered. If several drug identifiers share connectivity, add group_a and group_b. Otherwise the drug IDs themselves index the independent drug weights. Use different connectivity groups for the two drugs in each record. Do not silently substitute cell IDs for unknown origins.

The JSON output gives proportions, counts and signed differences in native units. Pooled components use all records. Missing conditional AUCs are null. Coverage counts use all distinct pairs and pair–folds as denominators. Unsupported folds do not enter the ranking means. Use --tol 0.000001 for a separate score-tie check on rankings and reversals. The default uses exact ties. The optional draws give the 2.5th and 97.5th percentiles for paired concordance differences. This general interface uses its own seed and draws in batches. For the manuscript’s specific random draws use within.py below. No interval treats individual reversals as independent observations.

## Replaying the study

The workbook (Additional file 2, supplied with the manuscript) contains aggregates. The [plotting scripts](../Figures/README.md) run from those aggregates alone. Recomputing the underlying estimates requires the authorised record archive. Access to these records must be arranged separately, subject to the applicable data permissions. The evaluation scripts consume fixed predictions. The pair-history control additionally fits training frequencies and selects a decision threshold on the calibration partition. No script downloads any data or trains a neural network.

### Recreate partitions and the training-history baseline

The following two steps are independent of the CSV example. They require the original, identity-resolved arrays in their original order with their original group IDs. Use one dataset at a time. The split code never reads labels. An empty Unicode string means unresolved identity.

| Array | Definition |
| --- | --- |
| da, db, ci | Equal-length vectors of non-negative integer indices for the two drugs and the cell line on each row |
| drug_groups | Unicode connectivity groups by native drug index, using the first InChIKey block |
| cell_groups | Unicode cell-origin groups by native cell-line index |
| target | Required only for the baseline. A released binary label or a continuous response. MARSY uses column 0 for synergy. |

From this directory, replace the uppercase arguments with local paths. The split output directory and prediction file must be new.

```sh
python3 splits.py METADATA.npz SPLITS
python3 pair_history.py EVALUATION_DATA.npz SPLITS/cold_0.npz BASELINE.npz --target continuous
```

[The split generator](splits.py) rotates five groups of cell origins and drug connectivities. Reassignment rotates the complete profile pool separately in fitting, calibration and new held-out lines. Do not permute each of the five evaluation subsets independently. Apply the saved mapping to the expression rows before looking up the cell index. Retain all other inputs fixed across the three conditions.

[Pair history](pair_history.py) uses native unordered drug pairs. It averages fitting labels within each pair and line, then across lines. An unseen pair receives the fitting mean over pair–line units. Calibration maximises binary macro-F1 over the fixed grid of 19 probability cutoffs. Decisions use an inclusive threshold. Specify --target binary for DeepDDS and MultiSyn and --target continuous for the five regression families, with positive labels above 10. The script ignores the outcomes of held-out rows.

### Optional conversion of the study snapshots

[prepare_replay.py](prepare_replay.py) is only for the two original evaluation snapshot layouts. Run it with SNAPSHOTS and a new private destination ARCHIVE as positional arguments. It checks the accepted prediction file hashes, reorders the rows and writes the archives described below, including drug-order indicators. Each family directory contains evaluation_data.npz, score_acceptance.json, splits/ and predictions/. The converter expects the frozen folder names and file conventions defined in the script. It does not construct training data from raw databases. For an independent project use the CSV interface above.

## Record format

Each variant has five NumPy archives named `<variant>_<fold>.npz`, with folds numbered 0–4. The array `scenario` identifies the evaluation setting. Code 0 denotes an unseen cell line with two familiar drugs. Codes 1 and 2 denote familiar lines with one or two unseen drugs, and codes 3 and 4 unseen lines with one or two unseen drugs. pooled.py evaluates all five settings. The ranking analyses select code 0. The archive labels Permuted E and Pair-CAL denote reassigned expression and calibrated pair history. The remaining fields follow the original held-out order.

| Field | Meaning |
| --- | --- |
| pair | Integer ID of the unordered pair of native drug indices |
| cell, origin | Cell-line and recorded origin IDs, stable across folds within each panel |
| seen | Indicator that this pair occurred in fitting data |
| y | Binary response under the release-specific endpoint |
| scores | Ten rows by record. Three schedules each for matched, RNA-free and reassigned expression, then one fixed training-history score. Schedule IDs are 20261123, 20361123 and 20461123. |
| decisions | Calibrated predictions. Rankings use the preceding continuous scores. |

The companion `enrichment/<variant>_<fold>.npz` holds the primary records only, in the same order. It contains `target` (native response or supplied binary label) and `drugs` (two connectivity group IDs per row). The optional order check uses the native snapshot tree, including `evaluation_data.npz` and `splits/cold_<fold>.npz`. Alternatively, set SNAPSHOTS to ARCHIVE when it includes order/<variant>_<fold>.npy, a coded indicator of reverse drug order per primary row. The same-order check compares proportions of reversed records. It does not symmetrise model predictions. See [reversals.py](reversals.py).

## Commands

Use Python 3.13 with NumPy 2.2.4. Replace the three capitalised directory names with the archive root, a new output directory and, for the two order-dependent checks, the snapshot root or the same archive with its order indicators. Use a separate output directory for the single-model check.

```sh
python3 pooled.py ARCHIVE OUTPUT
python3 within.py ARCHIVE CHECK --model MatchMaker
python3 within.py ARCHIVE OUTPUT --draws 5000
python3 reversals.py ARCHIVE OUTPUT
python3 reversals.py ARCHIVE OUTPUT --same-order SNAPSHOTS
python3 influence.py ARCHIVE SNAPSHOTS OUTPUT
python3 reassign.py ARCHIVE OUTPUT
python3 verify.py "PATH/Additional file 2.xlsx" OUTPUT
```

[within.py](within.py) produces `table2.csv`. The MatchMaker row should contain 1,107 of 6,672 pairs, 1,742 of 17,926 pair–folds, and concordances of 0.544562, 0.500000 and 0.496580. Specifying 5,000 draws reproduces the binary and continuous resampling intervals in one table. Its gap field distinguishes binary labels from continuous outcomes with minimum gaps of 0, 10 and 20. A gap of zero excludes tied outcomes. Seeds and draws are recorded for each estimate.

[pooled.py](pooled.py) produces the pooled scores, individual schedule scores and AUC components. Pair history has a single fixed score vector per fold. Average precision uses recall increments and accounts for tied scores.

The two reversals.py commands produce switch and order summaries and the corresponding fold estimates. For each dyad the denominator is the product of the counts of combinations in the two opposing groups. Any prediction tie fails the strict test. The additional order restriction requires equal fractions of reversed inputs across the two lines for each combination. The reference obtained by randomly assigning observed orientations is an expectation for the fitted signs. It has no role in model selection. See S3 and S7 of Additional file 1 (supplied with the manuscript) for definitions and caveats.


[influence.py](influence.py) recomputes eligible dyads and orientation expectations after deleting one origin, connectivity group, combination or dyad across the panel. It also checks repeated observations, support in both directions and variation in RNA-free outputs for identical ordered drugs. An unsupported five-fold estimate is left empty.

[reassign.py](reassign.py) performs a separate, fixed-score reassignment check on complete panels. Only CCSynergy provides the required support in all five folds. This check shuffles whole score profiles. The orientation expectation in Figure 2c retains the fitted predictions and randomises observed directions within each dyad.

[verify.py](verify.py) compares the regenerated values with Additional file 2 before rounding. It checks pooled metrics, AUC decomposition, schedule differences, Table 2, the resampling intervals and the reversal and sensitivity analyses. Run all preceding commands on the complete panel first. Keep Python assertions enabled for these study-specific checks.

## Secondary analyses

The following optional analyses require separate inputs. Only the residual pilot also needs SciPy 1.15.3.

```sh
python3 residual.py COMMON OUTPUT
python3 organoid_stats.py ORGANOIDS.csv > OUTPUT/organoid_results.json
python3 verify.py "PATH/Additional file 2.xlsx" OUTPUT --secondary
```

- [Residual prediction](residual.py) uses residual_0.npz and residual_2.npz in COMMON. Arrays fit and held have columns for unordered pair ID, position on the respective origin axis and mean response. They are grouped by pair. The similarity array is the matrix of fitting-by-held origin similarities. These precomputed inputs preserve the pilot’s two fixed panels and the extreme observation used for its leave-out sensitivity check.
- [Organoid transfer](organoid_stats.py) uses the separate 21-donor experiment with columns donor, partner, Bliss_window, E_score, RNA-free_score and E__permuted_score. The donor index is 0–20 in the original order, and the three partners are BI-2865, MRTX1133 and Sotorasib. Supply one row per measured donor and partner. The output contains aggregate results only. The analysis resamples whole donors and permutes within matching measurement patterns.

## Descriptive DrugComb inventory

[inventory.py](inventory.py) requires a source summary CSV or CSV.GZ, the frozen v004 curation directory (including its manifest, entity tables, row decisions and accepted and excluded rows), and both versioned cancer-context TSV registries. It verifies source hashes, row alignment and retained ZIP values. The curation itself is an upstream dependency. The source CSV alone cannot recover the reviewed mappings.

```sh
python3 inventory.py summary_v_1_5.csv RELEASE_V004 CONFIG inventory.json
```

For the restricted inventory, annotated.median.eligible is 6588 and annotated.consensus.eligible is 6550. The mixed-system count is 12460. These data describe the motivating question and do not determine the models’ training samples.
