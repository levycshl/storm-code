#!/usr/bin/env python3
"""Build the base tables and run the paired R and R2 tests."""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from storm import base_tables
from storm.direct_test import pair_eligibility, paired_test_calls
from storm.io import PANEL_FILE, count_files
from storm.run_dir import REPO_ROOT, RunDirectory, build_run_parser

COPIED_TABLES = ("technical_error_by_lrrr.csv", "wgs_per_biopsy.csv")


def main() -> None:
    parser = build_run_parser(__doc__)
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data",
                        help="data directory (dataset count tables, panel, cohort annotation, technical error and "
                             "WGS tables)")
    parser.add_argument("--inputs", type=Path, default=REPO_ROOT / "data",
                        help="outputs of scripts/1_prepare_inputs.py (FON table, GC-corrected expected counts)")
    args = parser.parse_args()
    run = RunDirectory(args.run)
    data_dir, inputs_dir = args.data.resolve(), args.inputs.resolve()

    # biopsy annotation
    cohort_annotation = pd.read_csv(data_dir / "cohort_annotation.tsv", sep="\t", dtype=str)
    run.write_table(base_tables.biopsy_annotation(cohort_annotation), "base/biopsy_annotation.csv")

    # length-loss factors and per-length counts
    adjustments = pd.read_csv(data_dir / count_files().factors, sep="\t")
    run.write_table(base_tables.length_loss_factors(adjustments), "base/length_loss_factors.csv.gz")
    length_counts = run.write_and_reload(base_tables.read_length_counts(data_dir, adjustments),
                                         "base/length_counts.csv.gz", "%.15g")

    # A/B/R channels and blood genotype
    channels = run.write_and_reload(base_tables.channels_from_fon_table(inputs_dir), "base/abr_channels.csv.gz")
    genotype, epsilon, n_sites = base_tables.blood_genotype_calls(channels)
    print(f"genotyping epsilon {epsilon:.8f} from {n_sites} sample-locus pairs; "
          f"calls {genotype.call.value_counts().to_dict()}")
    genotype = run.write_and_reload(genotype, "base/blood_genotype.csv.gz")

    # Panel statistics and the downstream summaries use the same set of paired calls.
    eligibility = pair_eligibility(channels, genotype)
    run.write_table(eligibility, "intermediate/eligibility.csv.gz", "%.12g")
    calls = paired_test_calls(channels, eligibility, length_counts)
    run.write_table(calls, "intermediate/paired_test_calls.csv.gz", "%.12g")

    hill_diversity = base_tables.germline_hill_diversity(channels, genotype)
    panel_list = pd.read_csv(data_dir / PANEL_FILE, sep="\t", index_col=0)
    run.write_table(base_tables.locus_panel_table(panel_list, calls, hill_diversity), "base/locus_panel.csv", "%.10g")

    # measurement tables
    for name in COPIED_TABLES:
        shutil.copyfile(data_dir / name, run.path(f"base/{name}"))


if __name__ == "__main__":
    main()
