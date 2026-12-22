# STORM: Stabilization of Repeats by Mutation

Code to reproduce the analyses, figures and tables of the STORM paper. Starting from
molecule counts by repeat length at 1,260 microsatellite loci (630 mononucleotide C loci,
630 dinucleotide AC loci) in paired blood and tumor libraries, it estimates tumor fraction,
ploidy and allele copy states, calls repeat-length shifts, simulates dilution to measure
detection limits, and draws every figure and table in the paper.

To reproduce the figures and tables from the supplied model results and dilution grid,
install the package and go to [Regenerate figures](#regenerate-figures).
To refit the model from the supplied counts, start at [Step 1](#step-1-model-inputs).

## Install

Run the commands from the repository root in Bash on Linux or macOS.

```bash
conda env create -f environment.yml      # Python 3.11, pinned dependencies, installs the storm package
conda activate storm
python build_cython.py build_ext --inplace   # optional: compiled kernel for the model grid search
```

The optional Cython build needs a C compiler with OpenMP support (including `libomp` on macOS).
Without it, the model uses Numba. Run `python -m unittest discover -s tests` to check the installation.

Figures 2a and 2b also need `pdflatex` (with the `standalone` and `helvet` packages) on your `PATH`.

Generating counts from raw reads (step 0) also needs `bowtie2` 2.4.5 and `samtools` on your `PATH`.

Use a fresh run directory when changing the inputs or simulation settings.

## Data and format requirements

The aggregated molecule counts in `data/` are keyed by
biopsy code (`B01`–`B97`, one biopsy per patient) and locus (`loc_index` / `locus_id`, 0-based;
loci 0–629 are C, 630–1259 are AC).

| File | Format |
|---|---|
| `molecule_counts.tsv` | One row per locus, one column per library (`<biopsy>_blood`, `<biopsy>_tumor`). Each cell lists molecule counts by repeat length: `length,count;length,count;...` |
| `corrected_fractions.tsv` | Same layout; each cell lists length-loss-corrected length fractions: `length,fraction;...` |
| `length_loss_factors.tsv` | Length-loss factors per library: `patient_id` (biopsy code), `sample_type`, `MSL` (repeat length), `mono_norm` (C loci), `di_norm` (AC loci) |
| `locus_panel.tsv` | Locus panel: hg38 coordinates, repeat type (C/AC), reference length, flanking sequence |
| `batches.tsv` | Batch file: the GC-correction batch of each biopsy (`patient_id`, `batch`) |
| `cohort_annotation.tsv` | One row per biopsy: `biopsy`, `group` (molecular group, `MSI-H` or `MSS`), `ms_status`, `tumor_location`, `pathology`, `figo_stage`, `loss` (mismatch-repair proteins lost by IHC), `ihc_status_initial`, `rereview_outcome`, and the True/False fields `benign`, `pole_variant`, `msh6_loss` |
| `technical_error_by_lrrr.csv` | Technical error rate of template pairs by repeat class and longest residual repeat run (LRRR) |
| `wgs_per_biopsy.csv` | Whole-genome sequencing of 59 biopsies: tumor mutation burden, MSIsensor2 score, POLE variants |
| `model_results/` | Per-locus model results and log-likelihood ratios (steps 3–5, see [Run steps 3, 4 and 5](#run-steps-3-4-and-5)) |
| `dilution_grid/` | Simulated dilution results, Q thresholds and standardized Q percentiles (see [Regenerate figures](#regenerate-figures)) |

Steps 1–5 can model other samples from the same assay and panel. Supply the three count and
correction tables, the panel and your own cohort annotation. The five fields following `loss`
are needed only for the paper analysis. The batch file is optional. The figure workflow uses
study-specific annotations, example biopsies, technical error rates and WGS results.

The repository includes three step 1 outputs in `data/` so you can regenerate the figures
without refitting the model. The file `blood_tumor_channels.csv` contains observed counts
and channel factors. The files `expected_counts_gc_corrected_blood.csv` and
`expected_counts_gc_corrected_tumor.csv` contain GC-corrected expected counts.

## Generate counts and model inputs

### Step 0: reads to counts

This optional step requires paired-end FASTQ files from the study assay and the supplied panel.
`scripts/0_generate_counts.py` skips pairs missing the required motifs or with either read shorter
than 120 bases. It parses template tags, converts reads in silico, aligns with bowtie2, calls
templates, counts repeat lengths, estimates length-loss factors and builds the cohort tables.

It needs a tab-separated manifest with one row per library:

| Column | Required | Meaning |
|---|---|---|
| `sample_id` | yes | library name |
| `patient_id` | yes | each patient needs one `blood` and one `tumor` library |
| `group` | yes | `blood` or `tumor` |
| `flowcell_id` | yes | flowcell of the library |
| `fastq1`, `fastq2` | yes | R1/R2 FASTQ (gzipped), as file names under `--fastq-dir` or absolute paths |
| `library_dir` | no | per-library output directory under `--out` (default: `flowcell_id`) |

```
sample_id	patient_id	group	flowcell_id	fastq1	fastq2
P1_blood	P1	blood	FC0001	P1_blood_R1.fastq.gz	P1_blood_R2.fastq.gz
P1_tumor	P1	tumor	FC0001	P1_tumor_R1.fastq.gz	P1_tumor_R2.fastq.gz
```

```bash
python scripts/0_generate_counts.py --manifest manifest.tsv --fastq-dir fastq/ --out upstream/ \
    --reference hg38.fa --index-dir hg38_bisulfite/ --workers 8
```

`--reference` is an hg38 FASTA with the chrY pseudoautosomal regions (PAR1 and PAR2) masked to `N`,
indexed with `samtools faidx`. The C>T and G>A bowtie2 indexes are built from it in `--index-dir`
when missing. Step 0 writes the three input tables to `upstream/storm_inputs/` along with
`library_paths.tsv`, which records the library names and paths.
Finished steps are skipped, so an interrupted run can be restarted with the same command.
`--steps` and `--libraries` run a subset, and `--seed` (default 0) seeds the length-loss
simulation; `python scripts/0_generate_counts.py --help` lists the steps.

### Step 1: model inputs

```bash
mkdir -p runs/paper/inputs
cp data/{molecule_counts,corrected_fractions,length_loss_factors}.tsv runs/paper/inputs/
cp data/{locus_panel,cohort_annotation}.tsv runs/paper/inputs/
python scripts/1_prepare_inputs.py --data-dir runs/paper/inputs --batch-file data/batches.tsv
```

Use the filenames above for a new cohort. For existing inputs with a common prefix,
`--dataset NAME` in steps 1, 2, 4 and 5 reads `NAME_counts.tsv`, `NAME_corrected.tsv`,
and `NAME_ms_length_count_adjustments_per_sample.tsv`.
The panel and annotation files are always `locus_panel.tsv` and `cohort_annotation.tsv`.

Step 1 calls blood genotypes from the observed counts and channel factors. The library
columns in `molecule_counts.tsv` and `corrected_fractions.tsv` must be in the same order.
Step 1 writes the three tables described above, plus `blood_fon_genotype_calls.csv`,
`batch_locus_weights.csv` and `locus_blacklist.csv`, to `runs/paper/inputs/`.
Use `--out-dir` to write elsewhere. The batch file groups samples for GC correction.
Without `--batch-file`, all samples form one batch.

### Step 2: tumor copy-state model

```bash
mkdir runs/paper/locus_tables &&
  printf '%s\n' {0..7} | OMP_NUM_THREADS=2 xargs -P 8 -I {} python scripts/2_run_model.py \
    --all --shard {} --nshards 8 --data-dir runs/paper/inputs --output-dir runs/paper/locus_tables
```

Step 2 estimates tumor fraction and ploidy for each biopsy and the copy state of each locus.
The eight processes each write one `<biopsy>_locus_table.csv` per assigned biopsy.
Reduce `-P 8` to run fewer processes at once. For one biopsy use `--patient B01` without
the sharding options or `--all`. If no loci qualify for a fit, the process reports the biopsy
and exits with an error. Resolve any failed jobs before proceeding.

## Run steps 3, 4 and 5

```bash
python scripts/3_aggregate.py runs/paper/locus_tables runs/paper/merged.csv --cohort data/cohort_annotation.tsv
python scripts/4_decorate.py runs/paper/merged.csv --data-dir runs/paper/inputs --output-dir runs/paper/stage4
python scripts/5_filter.py runs/paper/stage4/locus_model_results.csv --data-dir runs/paper/inputs \
    --output-dir runs/paper/stage5 --hill-cutoff -1 --llr-threshold 13.8 \
    --diversity-file runs/paper/stage4/locus_germline_diversity.csv
```

**Step 3** checks for consistent columns. With `--cohort` it also verifies that every expected biopsy
has one row per panel locus and no extra biopsies are present. It adds the biopsy code as
`patient_id` and concatenates the tables into one cohort-wide table.

**Step 4** converts the model results into an analysis-ready locus table. It adds blood and biopsy
coverage totals, repeat class and tumor frequencies for the inferred source and destination alleles.
It also calculates each locus's germline diversity as the effective number of observed germline
alleles.

**Step 5** measures the certainty of each inferred shift by comparing the fitted copy state with an
unchanged germline state using both local and shrinkage-adjusted blood error estimates. It then adds
locus diversity and biopsy metadata and applies the coverage, blood-genotype, blood-error and
shift-certainty filters. With the command above, `--hill-cutoff -1` removes the minimum diversity
threshold. Each locus must still have a row in the diversity table.

| Step | Output |
|---|---|
| 3 | `merged.csv`: the per-biopsy locus tables in one table (97 biopsies × 1,260 loci) |
| 4 | `stage4/locus_model_results.csv`: adds coverage totals, repeat type and allele frequencies; `stage4/locus_germline_diversity.csv` |
| 5 | `stage5/filtered_locus_data.csv`: loci passing coverage, blood-genotype, blood-error and shift-certainty filters; `stage5/locus_llr.csv`: per-locus shift log-likelihood ratios; `stage5/filtered_locus_data_filter_report.csv` |

Steps 4 and 5 regenerate the two tables supplied in `data/model_results/`.
The [manifest](data/model_results/MANIFEST.md) lists their row counts and checksums.

## Regenerate figures

Use the supplied grid for the paper figures and tables. [Simulating a new grid](#simulate-a-new-grid)
uses a different set of tumor fractions.

Start with the supplied model results. If you ran steps 1–5, replace the two `data/model_results/` paths
below with `runs/paper/stage4/locus_model_results.csv` and `runs/paper/stage5/locus_llr.csv`,
respectively, and add `--inputs runs/paper/inputs` to the first command.

```bash
# 1. Paired test, informative loci, joint calls, allele summaries, tumor fraction and classification
python scripts/analysis/run_all.py --run runs/paper \
    --merged data/model_results/locus_model_results.csv --llr data/model_results/locus_llr.csv

# 2. The simulated-dilution grid
cp data/dilution_grid/{dilution_grid.csv.gz,dilution_grid_dense_cells.*,dilution_curves_600x300.csv,q_threshold_derivation.csv} runs/paper/intermediate/
cp data/dilution_grid/zq_percentiles.csv runs/paper/figures/

# 3. Detection and classification limits
python scripts/dilution/derive_limits.py --run runs/paper

# 4. All figures and tables
python scripts/figures/produce_all.py --data runs/paper --out paper_figures
```

To compare the original fraction ladder with the refined curves in Figure 4a and 4b,
add `--example-curves` to step 3. This also writes `runs/paper/figures/fig4ab_example_curves.csv`
using only the original ladder. The renderer uses the full grid in either case.

Each figure can also be drawn alone, for example
`python scripts/figures/produce_figure_3.py --data runs/paper --out paper_figures`.

### Find the code for a figure or table

[run_all.py](scripts/analysis/run_all.py) runs the numbered analysis scripts in order.
The scripts read and write tables. The calculations live in [src/storm](src/storm/).
[10_export_base.py](scripts/analysis/10_export_base.py) runs the paired tests once and
uses the calls to annotate the locus panel. [30_direct_test.py](scripts/analysis/30_direct_test.py)
summarizes those saved calls. After changing the paired tests, rerun `run_all.py` and the downstream steps.

The table lists the inputs read by each renderer. Filenames are relative to
`runs/paper/figures/` unless a directory is shown. Some filenames retain earlier panel
numbers so that existing analysis directories still work.

| Paper | Data producer | Renderer inputs | Renderer |
|---|---|---|---|
| 1a, S2a | [31_blood_tables](scripts/analysis/31_blood_tables.py) | `fig1a_worked_locus.csv`, `s2a_worked_ac_locus.csv` | [Figure 1](scripts/figures/produce_figure_1.py) |
| 1b, S2b | [10_export_base](scripts/analysis/10_export_base.py) | `intermediate/eligibility.csv.gz` | [Figure 1](scripts/figures/produce_figure_1.py) |
| S1, S3a–b | [31_blood_tables](scripts/analysis/31_blood_tables.py) | `s1_technical_error.csv`, `s3_blood_r_by_length.csv` | [Figure 1](scripts/figures/produce_figure_1.py) |
| 2a | [10_export_base](scripts/analysis/10_export_base.py), [30_direct_test](scripts/analysis/30_direct_test.py) | `intermediate/paired_test_calls.csv.gz`, `fig2a_fisher_ecdf_points.csv` | [Figure 2](scripts/figures/produce_figure_2.py) |
| 2b | [30_direct_test](scripts/analysis/30_direct_test.py) | `fig2b_biopsy_rates.csv` | [Figure 2](scripts/figures/produce_figure_2.py) |
| S4 | [30_direct_test](scripts/analysis/30_direct_test.py) | `s5_locus_length_bins.csv` | [Figure 2](scripts/figures/produce_figure_2.py) |
| S8a–b | [30_direct_test](scripts/analysis/30_direct_test.py) | `s9_wgs.csv`, `fig2b_biopsy_rates.csv` | [Figure 2](scripts/figures/produce_figure_2.py) |
| 3a–d, S5a–d | [40_joint_alleles](scripts/analysis/40_joint_alleles.py) | `fig3a_summary.csv`, `fig3b_change_rate_by_length.csv`, `fig3c_mean_shift_by_length.csv`, `fig3d_r_vs_r2.csv` | [Figure 3](scripts/figures/produce_figure_3.py) |
| 4a–b | [Supplied grid](data/dilution_grid/), [derive_limits](scripts/dilution/derive_limits.py) | In `intermediate/`, `dilution_grid.csv.gz`, `dilution_grid_dense_cells.parts.json` and its parts, `detection_limits_600x300.csv` | [Figure 4](scripts/figures/produce_figure_4.py) |
| 4c–d | [derive_limits](scripts/dilution/derive_limits.py) | `intermediate/detection_limits_600x300.csv`, plus `intermediate/detection_limits_grid.csv` for 4d | [Figure 4](scripts/figures/produce_figure_4.py) |
| S6 | [derive_limits](scripts/dilution/derive_limits.py) | `fig4d_q_band_all.csv`, `fig4d_q_undiluted.csv` | [Figure 4](scripts/figures/produce_figure_4.py) |
| S7 | [Supplied grid](data/dilution_grid/) or [assemble_grid](scripts/dilution/assemble_grid.py) | `zq_percentiles.csv` | [Figure 4](scripts/figures/produce_figure_4.py) |
| Table S1 | [31_blood_tables](scripts/analysis/31_blood_tables.py) | `table_s1_cohort_summary.csv` | [Tables](scripts/figures/produce_tables.py) |
| Table S2 | [50_tumor_fraction_classify](scripts/analysis/50_tumor_fraction_classify.py) | `table_s2_patient_details.csv`, `intermediate/tumor_fraction_estimates.csv` | [Tables](scripts/figures/produce_tables.py) |
| Table S3 | [derive_limits](scripts/dilution/derive_limits.py), [50_tumor_fraction_classify](scripts/analysis/50_tumor_fraction_classify.py) | `intermediate/detection_limits_grid.csv`, `intermediate/dilution_grid_members.csv` | [Figure 4](scripts/figures/produce_figure_4.py) |
| Table S4 | [50_tumor_fraction_classify](scripts/analysis/50_tumor_fraction_classify.py) | `intermediate/tumor_fraction_estimates.csv`, `intermediate/undiluted_classification.csv` | [Figure 4](scripts/figures/produce_figure_4.py) |

PDFs are written to `paper_figures/figures/` and LaTeX tables to `paper_figures/tables/`.

### Simulate a new grid

**Use the supplied grid to reproduce the paper.** It includes 16,538 additional rows of simulation results
at fractions between the standard settings. These affect Figure 4 and Table S3. The command
below samples the standard ladder and each biopsy's native fraction. It does not recreate
those additional points.

For a new simulation, start with step 1 in a fresh run directory. Skip the two copy
commands in step 2. First preview the workload without running any simulations.

```bash
python scripts/dilution/run_grid.py --run runs/paper --seed 1 --dense --dry-run
```

To run the simulation and assemble the grid, use the commands below. Assembly writes
the Q thresholds and standardized Q percentiles. Then follow steps 3 and 4 above.

```bash
python scripts/dilution/run_grid.py --run runs/paper --seed 1 --dense --workers 14
python scripts/dilution/assemble_grid.py --run runs/paper
```

The grid covers every grid member × the 0–50% fraction ladder (up to its native fraction) × 24 panel
settings; `--dense` adds every grid member × 576 settings (50–2,000 loci and molecules) at the ladder
fractions and the native fraction, which most of the run time goes to. `run_grid.py` accepts
`--shard i/n` to split the work across machines and skips finished cells on a rerun.
