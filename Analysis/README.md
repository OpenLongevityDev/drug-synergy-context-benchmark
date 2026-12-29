# Evaluating cell-line discrimination

## A six-row example with no private inputs

From this directory, after installing the pinned requirements for CPython 3.13, run

```sh
python3 evaluate.py example.csv --draws 5000 > example-results.json
python3 -m unittest discover -s . -v
```

[The example](example.csv) contains invented scores. Two of three pairs support binary comparisons. The third has two unequal responses below the threshold and contributes only to continuous ranking. The one binary reversal is recovered by matched expression, with an orientation-randomisation expectation of 0.5. This example tests arithmetic. It has too little support for inference.

[The standalone module](evaluate.py) accepts one variant and one setting per UTF-8 CSV. Each row represents one record in one fold and schedule. Assign distinct record IDs to repeats, keeping each fold and record key stable across schedules. Supply all schedules on the same records. The three score columns are E, RNA-free and Reassigned. Higher scores predict the positive outcome. Supply the binary label (0 or 1) and optionally the native response for continuous comparisons. Cell, origin and drug identifiers must be stable across folds. Pairs are unordered. If several drug identifiers share connectivity, add group_a and group_b. Otherwise the drug IDs themselves index the independent drug weights. Use different connectivity groups for the two drugs in each record. Do not silently substitute cell IDs for unknown origins.

The JSON output gives proportions, counts and signed differences in native units. Pooled components use all records. Missing conditional AUCs are null. Coverage counts use all distinct pairs and pair–folds as denominators. Unsupported folds do not enter the ranking means. Use --tol 0.000001 for a separate score-tie check on rankings and reversals. The default uses exact ties. The optional draws give the 2.5th and 97.5th percentiles for paired concordance differences. This general interface uses its own seed and draws in batches. For the manuscript’s specific random draws use within.py below. No interval treats individual reversals as independent observations.

The reversal results also give the strict recovery above each condition’s own expectation, the difference between these excesses and the fraction of stable events called switches. The last fraction weights individual events. It has a different denominator from the dyad-weighted recovery. The optional ROC-AUC diagnostic replaces pair–fold means and residuals in both orders. These replacements describe the test scores. They are unsuitable for predicting a single new observation.

## Checking the study from aggregates alone

From the repository root, place the accompanying workbook there or pass its path.

```sh
python3 Analysis/audit_workbook.py "Additional file 2.xlsx"
```

[audit_workbook.py](audit_workbook.py) needs openpyxl only. It validates counts and denominators, reconstructs the 160 pooled summaries from the 400 schedule-level rows of Metric counts, and combines fold results for binary and continuous within-pair concordance and reversals. It checks the AUC decomposition, the orientation-adjusted contrasts, the common line rankings, omission references, MatchMaker strata and counts of improvements after adjustment. A successful audit establishes consistency of the released aggregates. It cannot verify the underlying assignments, individual scores or resampling draws.

For the intermediate audit from integer comparison counts and group indices, see the [reduced check](../INPUTS.md#reduced-check-for-primary-ranking-results). These inputs need separate authorisation.

## Replaying the study

The supplementary workbook, Additional file 2, contains aggregates. The [input register](../INPUTS.md) identifies source publications and the boundaries of each check. The [plotting scripts](../Figures/README.md) run from those aggregates alone. Recomputing the underlying estimates requires the authorised record archive. Access to these records must be arranged separately, subject to the applicable data permissions. The evaluation scripts consume fixed predictions. The pair-history control additionally fits training frequencies and selects a decision threshold on the calibration partition. The scripts run locally. Keep the unaltered directory structure of the approved input bundle. The additional calibrations fit simple coefficients without changing any neural weights.

### Full replay from the restricted input bundle

Use a fresh destination and an authorised copy of the input tree. Run these commands from the parent of Analysis with CPython 3.13 and the versions in [requirements.txt](../requirements.txt).

```sh
python3 -m unittest discover -s Analysis -v
python3 Analysis/replay_study.py data output "Additional file 2.xlsx"
```

[replay_study.py](replay_study.py) regenerates the rotations, checks the accepted exports and runs both stages. Use `--stage primary`, then `--stage extended` to run them separately in the same output directory. Keep assertions enabled. [verify.py](verify.py), [benchmark_checks.py](benchmark_checks.py), [support_checks.py](support_checks.py) and [report_tables.py](report_tables.py) reconcile the workbook. The underlying data and the training adaptations are separate from this source distribution. The small test suite, the CSV example and the plotting scripts require no restricted data.

| Scientific question | Code and inputs |
| --- | --- |
| Which effects depend on the evaluation panel? | [panel_checks.py](panel_checks.py) calculates metric totals for all settings, recomputes primary contrasts after omitting a cell origin or drug group, and compares two networks with their own common line rankings. The MatchMaker grids are scored on the full product but evaluated only on observed contrasts. |
| How often does the measured class change? | [block_stability.py](block_stability.py) uses the curated cancer blocks, keeping study identity and repeat blocks. [inventory.py](inventory.py) separately checks the original release against the curation. |
| How much does a general cellular effect explain? | [anchored_predictions.py](anchored_predictions.py) uses training pairs, cell profiles and a linear ridge control. [score_components.py](score_components.py) splits squared error into pair means and deviations. [auc_diagnostic.py](auc_diagnostic.py) attributes the change in rankings by averaging both substitution orders. |
| Can a smaller correction help? | [anchored_predictions.py](anchored_predictions.py), [centre_calibration.py](centre_calibration.py) and [frequency_correction.py](frequency_correction.py) use fitting outcomes and calibration records only to set means, coefficients and cutoffs. The centred variant omits the entire query origin from the calibration reference. [anchor_intervals.py](anchor_intervals.py) resamples the paired test errors. |
| Are observed switches specific to a combination? | [order_audit.py](order_audit.py) contrasts recovery above each fitted reference and counts false switches. Joint deletions describe sensitivity to panel composition. [compare_forward.py](compare_forward.py) checks both orders with shared cached inputs. |
| Which observations drive the MatchMaker result? | [match_strata.py](match_strata.py) uses the recorded continuous responses and conservative cross-release linkage. [match_assignments.py](match_assignments.py) samples 9,999 coherent derangements on the frozen prediction grid. These are additional evaluations of fixed fits. |
| What if the other modalities are retained? | [other_inputs.py](other_inputs.py) checks separate cell-only panels. [representations.py](representations.py) uses the single-schedule MultiSyn pilot, with and without cached two-order rescoring. [overlap.py](overlap.py) checks support, shared origins and reassignment. |
| Are Common and the transfer checks consistent? | [common_checks.py](common_checks.py) traces eligibility, multiplicity and residual sensitivities. [support_checks.py](support_checks.py) reconstructs the scaffold counts and verifies the Common reference values, the MultiSyn technical checks and donor orderings. |

The full replay starts with accepted predictions and score grids. The source-wide census and the Common sign-flip estimates use the separately rerun, saved outputs. It does not rerun raw data acquisition, source annotation or original neural fits. The optional upstream scripts [match_sources.py](match_sources.py), [match_grid.py](match_grid.py), [state_score.py](state_score.py), [modality_forward.py](modality_forward.py) and [other_forward.py](other_forward.py) require the original data releases or their respective model environments and checkpoints. They are unnecessary for a fixed-score replay. See the script headers for the input contracts.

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

Use Python 3.13 with the pinned analysis dependencies. Replace the three capitalised directory names with the archive root, a new output directory and, for the two order-dependent checks, the snapshot root or the same archive with its order indicators. Use a separate output directory for the single-model check.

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

The following optional analyses require separate inputs. The residual pilot requires SciPy 1.15.3. The extended Common audit also requires DuckDB 2.0.1.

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
