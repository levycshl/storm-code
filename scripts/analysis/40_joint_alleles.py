#!/usr/bin/env python3
"""Build joint calls and allele-change summaries."""
from __future__ import annotations

import warnings

from storm import allele_summaries, joint_calls
from storm.run_dir import RunDirectory, build_run_parser

warnings.filterwarnings("ignore", category=FutureWarning)   # pandas fillna downcast notice


def main() -> None:
    args = build_run_parser(__doc__).parse_args()
    run = RunDirectory(args.run)
    annotation = run.read_table("base/biopsy_annotation.csv")
    model = run.read_table("intermediate/locus_model_fit.csv.gz")
    calls = run.read_table("intermediate/paired_test_calls.csv.gz")
    run.write_table(joint_calls.biopsy_model_fit_summary(model, annotation), "intermediate/biopsy_model_fit.csv")
    joint, exclusions = joint_calls.joint_pair_calls(calls, model)
    joint = run.write_and_reload(joint, "intermediate/joint_pair_calls.csv.gz")
    run.write_table(exclusions, "figures/text_2_3_joint_exclusions.csv")
    records = run.write_and_reload(allele_summaries.allele_records(joint, model, annotation),
                                   "intermediate/allele_records.csv.gz")
    counts = run.write_and_reload(allele_summaries.biopsy_allele_counts(records), "intermediate/biopsy_allele_counts.csv")
    run.write_table(allele_summaries.allele_change_summary(counts, records), "figures/fig3a_summary.csv")
    change_rate, mean_shift = allele_summaries.change_rate_and_mean_shift_by_length(records)
    run.write_table(change_rate, "figures/fig3b_change_rate_by_length.csv")
    run.write_table(mean_shift, "figures/fig3c_mean_shift_by_length.csv")
    per_biopsy, retention = allele_summaries.r_to_r2_retention(run.read_table("intermediate/biopsy_shift_rates.csv"))
    run.write_table(per_biopsy, "figures/fig3d_r_vs_r2.csv")
    run.write_table(retention, "figures/text_2_3_r2_retention.csv")


if __name__ == "__main__":
    main()
