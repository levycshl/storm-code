#!/usr/bin/env python3
"""Write blood-side and cohort summary tables."""
from __future__ import annotations

from storm import blood_tables
from storm.cohort_tables import cohort_summary_table
from storm.run_dir import RunDirectory, build_run_parser


def main() -> None:
    args = build_run_parser(__doc__).parse_args()
    run = RunDirectory(args.run)
    channels = run.read_table("base/abr_channels.csv.gz")
    genotype = run.read_table("base/blood_genotype.csv.gz")
    length_counts = run.read_table("base/length_counts.csv.gz")
    loss_factors = run.read_table("base/length_loss_factors.csv.gz")
    annotation = run.read_table("base/biopsy_annotation.csv")
    eligible_pairs = run.read_table("intermediate/paired_test_calls.csv.gz", usecols=["biopsy", "locus_id", "class"])

    per_allele = blood_tables.blood_r_per_allele(eligible_pairs, genotype, annotation, length_counts, loss_factors)
    run.write_table(per_allele, "intermediate/blood_r_per_allele.csv.gz", "%.8g")
    # S3 statistics are computed from the full-precision per-allele values and written with six significant digits.
    run.write_table(blood_tables.blood_r_by_length_summary(per_allele), "figures/s3_blood_r_by_length.csv", "%.6g")
    for file_name, table in blood_tables.worked_locus_tables(length_counts, channels).items():
        run.write_table(table, "figures/" + file_name, "%.10g")
    run.write_table(blood_tables.technical_error_table(run.read_table("base/technical_error_by_lrrr.csv")),
                    "figures/s1_technical_error.csv", "%.10g")
    run.write_table(cohort_summary_table(run.read_table("base/biopsy_annotation.csv", keep_default_na=False)),
                    "figures/table_s1_cohort_summary.csv", "%.6g")


if __name__ == "__main__":
    main()
