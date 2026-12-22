#!/usr/bin/env python3
"""Summarize the paired R and R2 calls from 10_export_base.py."""
from __future__ import annotations

from storm import direct_test, direct_test_summaries as summaries
from storm.run_dir import RunDirectory, build_run_parser


def main() -> None:
    args = build_run_parser(__doc__).parse_args()
    run = RunDirectory(args.run)
    calls = run.read_table("intermediate/paired_test_calls.csv.gz")
    annotation = run.read_table("base/biopsy_annotation.csv")
    locus_panel = run.read_table("base/locus_panel.csv")

    rates = run.write_and_reload(direct_test.biopsy_shift_rates(calls, annotation), "intermediate/biopsy_shift_rates.csv",
                                 "%.12g")
    locus_shift = summaries.locus_shift_by_group(calls, annotation, locus_panel)
    locus_shift = run.write_and_reload(locus_shift, "intermediate/locus_shift_by_group.csv", "%.12g")

    fixed = direct_test.informative_loci(calls)
    run.write_table(summaries.fixed_set_length_bins(fixed, locus_panel), "figures/s5_locus_length_bins.csv")
    run.write_table(summaries.fixed_set_exclusion_summary(fixed, calls, locus_panel), "figures/s5_exclusion_summary.csv",
                    "%.12g")

    run.write_table(summaries.fisher_cutoff_points_table(calls), "figures/fig2a_fisher_ecdf_points.csv", "%.15g")
    biopsy_rates = run.write_and_reload(summaries.biopsy_rate_scatter_table(rates, annotation),
                                        "figures/fig2b_biopsy_rates.csv", "%.15g")
    run.write_table(summaries.length_quartile_shift_medians(locus_shift), "figures/text_2_2_length_medians.csv", "%.12g")
    run.write_table(summaries.tissue_type_shift_comparison(rates, annotation), "figures/text_2_2_tissue_type.csv", "%.12g")
    wgs = run.read_table("base/wgs_per_biopsy.csv")
    run.write_table(summaries.wgs_comparison_table(wgs, rates, annotation, biopsy_rates), "figures/s9_wgs.csv", "%.12g")


if __name__ == "__main__":
    main()
