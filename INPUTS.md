# Inputs and reproducibility boundaries

## What each entry point verifies

| Available inputs | Entry point | Scope |
| --- | --- | --- |
| Included synthetic CSV | [evaluate.py](Analysis/evaluate.py) | Demonstrates evaluation on a new prediction table, including ties and changes in order. |
| Additional file 2 from the manuscript | [audit_workbook.py](Analysis/audit_workbook.py) and [figure scripts](Figures/README.md) | Reconstructs reported pooled means and selected fold contrasts, checks their internal consistency and redraws all plots. No individual predictions are needed. |
| Authorised, version-matched study inputs | [replay_study.py](Analysis/replay_study.py) | Checks split and assignment arrays, stored score receipts, paired analyses and sensitivity results against the workbook. The starting points are frozen predictions, fitted-state grids and selected outputs of earlier independent checks. |
| Original screens, resolved data, model adaptations and training environments | Model publications below and source-specific analyses in [Analysis](Analysis/README.md) | Required for upstream curation, fitting and forward evaluation. The evaluation release alone cannot recreate these inputs. |

## Adapted model panels

The SHA-256 digests identify the authors’ preprocessed dataset.npz files. Downloads from the publications will differ. Different compression metadata can change a file digest. Counts refer to query-line expression dimensions and individual fits. DeepDDS has two variants. CCSynergy averages 25 representations. Screens overlap.

| Source paper | Features | Fits | Processed input SHA-256 |
| --- | ---: | ---: | --- |
| [DeepDDS](https://doi.org/10.1093/bib/bbab390) | 954 | 90 | `18f759027dcc58532b4b1256e9fef26f1c2c74c1c63b508f8bace89648113920` |
| [CCSynergy](https://doi.org/10.1093/bib/bbac588) | 100 | 1,125 | `ae0cec795d97bcd35a425e4c76d113bebd18dcb40fefc53285c11f6110598fa1` |
| [MARSY](https://doi.org/10.1093/bioinformatics/btad177) | 4,639 | 45 | `e002b9660dfa44e9366775d10193c752d2639974c15050fd697f53f2f8b941fc` |
| [MatchMaker](https://doi.org/10.1109/TCBB.2021.3086702) | 972 | 45 | `94cc3c32f52b9a2c83c2a700b4b1526e43589ee856c3eb38d7c3816d55298607` |
| [TranSynergy](https://doi.org/10.1371/journal.pcbi.1008653) | 2,401 | 45 | `80b508627e75419c86f4d1ffd860f9d29bd64fc3127e039f9491486e7636c793` |
| [UniSyn](https://doi.org/10.1186/s13059-026-03972-9) | 2,086 | 45 | `d9925decf9e6ef1c54f238fe08eb01b8699bb3d811b5f3442ce7b2b8f7a368b9` |
| [MultiSyn](https://doi.org/10.1186/s12915-025-02302-y) | 954 | 45 | `605c2d3a20662ce7c6f307c4b737467f5bced7603dcb341885c61672b43397f1` |

[DrugComb 1.5](https://zenodo.org/records/15235991) supplies the descriptive census. It requires the separately curated row decisions and two context registries. [DrugComb 1.4](https://doi.org/10.5281/zenodo.11102665) supplies the MatchMaker provenance check. A reviewed PC-3 mapping, exact drug aliases, study proxy and exclusions are described in Supplementary Methods S1 and S7. The [organoid source](https://doi.org/10.6084/m9.figshare.28339340) and [article](https://doi.org/10.1038/s41586-026-10830-y) refer to a separate transfer experiment. The accession links identify upstream sources. They do not retrieve the authors’ harmonisation decisions or predictions.

## Fixed-prediction replay input contract

The first argument to replay_study.py is a directory with the following author-side components.

| Relative input | Purpose |
| --- | --- |
| panels/, training_states.csv, source_pins.json | Seven identity-resolved evaluation panels, 35 split and assignment files, 400 accepted output files including 40 deterministic baselines, score receipts and a manifest of 1,440 fit records. |
| profiles/, grid/, forward/ | Matrices for the additive line control, 15 MatchMaker matched score grids, and UniSyn and MultiSyn order checks. |
| blocks.csv.gz, proxies.npz, lines.csv, registry.tsv, uni.json, multi.json | Repeated measurements, study linkage and identity checks. |
| extra/, pilot/, modalities/ | Additional input controls and the separate MultiSyn representation pilot. |
| common/, scaffold/, support/, organoid.csv | Secondary analyses, source-wide audit results, Common comparisons, paired donor scores and outcomes. |

The full replay checks file-level agreement with the supplied workbook. Some census, Common and training results are checked against saved upstream reproductions. To inspect the split and prediction schemas, see the [analysis guide](Analysis/README.md). Rebuilding the comparison contributions requires group assignments and individual predictions. The reduced audit below starts one step later.

## Reduced check for primary ranking results

For authorised readers with the reduced contributions, [audit_reduced.py](Analysis/audit_reduced.py) recomputes 5,000 paired reweightings for binary concordance, continuous concordance with no minimum gap and the two common line rankings. It also recomputes strict and near-tie reversal summaries and the orientation expectations. Its only dependencies are NumPy and openpyxl.

```sh
python Analysis/audit_reduced.py contributions.npz "Additional file 2.xlsx"
```

The reduced input is separate from the code. Each B or C block stores the two origin indices, two compound-group indices, original number of comparisons for the pair and fold, and half-win counts summed over three schedules. A correct order gives two, a tie one and a wrong order zero. The first three count columns correspond to matched, RNA-free and reassigned expression. For CCSynergy and MatchMaker the last two columns correspond to the matched line mean and line rank. Each R or T block contains, by eligible dyad, counts of combinations in each direction and the numbers correct and incorrect in that direction for each condition and schedule. R uses exact ties and T uses a tolerance of 0.000001. All input arrays are signed 32-bit integers. The check regenerates the intervals directly from these counts and the recorded seeds. It checks all four reversal comparators at both tolerances.

An authorised holder of the full replay inputs can derive this file with `python Analysis/make_reduced.py data output/archive contributions.npz` after the primary replay. The diagnostic has no names, source identifiers, response values, expression measurements, raw scores or model weights. Cluster indices and counts are still derived from the study data and may be linkable. This file is subject to separate access review. It cannot verify assignment quality, upstream eligibility, neural training or source measurements.

## Access status

No record-level study release, third-party model implementation, training checkpoint or database is bundled with this code. An independently accessible distribution of the resolved study inputs has not yet been established. Permission to use or redistribute each source must be assessed separately. A published source URL or digest cannot by itself resolve that requirement.
