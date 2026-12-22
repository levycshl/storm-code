# Model-layer tables

Outputs of the model pipeline (`scripts/1_prepare_inputs.py` to `scripts/5_filter.py`) used by the analysis stages.

| File | Rows | SHA-256 (first 16) | Written by |
|---|---:|---|---|
| `locus_model_results.csv` | 122,220 (97 biopsies x 1,260 loci) | 3be23fa4d9d5bc09 | `4_decorate.py` |
| `locus_llr.csv` | 114,135 | 1d737a605c53886b | `5_filter.py` |

## Parameters

| Item | Value |
|---|---|
| Aggregation voting gate, \|blood_llr\| | 13.8 |
| Soft contribution cap | eps = 1/1260 (at most ln 1260 = 7.1389 nats per locus) |
| Blood-genotype filter and shift-certainty gate (`llr_min`) | 13.8 |
| Coverage and blood epsilon | `MIN_COVER` = 20 (strictly greater than), `MAX_BLOOD_EPS` = 0.2 |
| Hill filter | off (`--hill-cutoff -1`); the analysis uses the informative locus set instead |
| Slippage epsilon | corrected-epsilon HET bounds (`src/storm/slippage.py`) |

## Reproduction

Follow [steps 1–5 in the README](../../README.md#step-1-model-inputs) to regenerate these tables.
The checksums identify the supplied files. Floating-point values may vary slightly across platforms.

On a 16-core Mac, stage 1 takes about 1 minute and stage 2 about 15 minutes with 8 shards (about 14 GB of memory).
