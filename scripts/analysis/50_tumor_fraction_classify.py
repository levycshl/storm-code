#!/usr/bin/env python3
"""Estimate tumor fractions and classify native-depth samples."""
from __future__ import annotations

from storm import cohort_tables, tumor_fraction
from storm.classification import native_summed_excess_detection, undiluted_classification
from storm.run_dir import RunDirectory, build_run_parser


def main() -> None:
    args = build_run_parser(__doc__).parse_args()
    run = RunDirectory(args.run)
    annotation = run.read_table("base/biopsy_annotation.csv")
    channels = run.read_table("base/abr_channels.csv.gz")
    model = run.read_table("intermediate/locus_model_fit.csv.gz")
    calls = run.read_table("intermediate/paired_test_calls.csv.gz")
    shift_rates = run.read_table("intermediate/biopsy_shift_rates.csv")
    joint = run.read_table("intermediate/joint_pair_calls.csv.gz")

    all_loci, per_locus = tumor_fraction.per_locus_tumor_fractions(joint, model, channels)
    exclusions = all_loci.loc[~all_loci.admitted, 'exclusion_reason'].value_counts().to_dict()
    print(f"joint-shift C loci {len(all_loci)}; admitted {len(per_locus)}; exclusions {exclusions}")
    per_locus = run.write_and_reload(per_locus, "intermediate/tumor_fraction_per_locus.csv.gz")
    premembership = tumor_fraction.premembership_estimates(per_locus, annotation, calls)
    panel = tumor_fraction.dilution_panel_loci(joint, set(premembership.loc[premembership.has_estimate, "biopsy"]))
    panel = run.write_and_reload(panel, "intermediate/dilution_panel_loci.csv")
    premembership = run.write_and_reload(premembership, "intermediate/tumor_fraction_estimates_premembership.csv")
    native_detection = native_summed_excess_detection(calls)
    estimates = run.write_and_reload(tumor_fraction.member_estimates(premembership, native_detection),
                                     "intermediate/tumor_fraction_estimates.csv", "%.12g")
    print(f"members (estimate and native OR detection): {int(estimates.has_estimate.sum())} "
          f"({estimates[estimates.has_estimate].molecular_group.value_counts().to_dict()}); premembership "
          f"{int(premembership.has_estimate.sum())}; median {estimates.tf_estimate.median():.6f}")
    run.write_table(tumor_fraction.dilution_grid_members(estimates, annotation, panel, calls, shift_rates),
                    "intermediate/dilution_grid_members.csv", "%.12g")
    classification = run.write_and_reload(
        undiluted_classification(native_detection, annotation, shift_rates, estimates),
        "intermediate/undiluted_classification.csv", "%.12g")
    print(f"OR outcomes {classification.classification_or.value_counts().to_dict()}; "
          f"sum outcomes {classification.classification.value_counts().to_dict()}")
    annotation_text = run.read_table("base/biopsy_annotation.csv", keep_default_na=False)
    details = cohort_tables.patient_details_table(annotation_text, calls[["biopsy", "class", "n_blood", "n_biopsy"]],
                                                  shift_rates, run.read_table("intermediate/biopsy_model_fit.csv"),
                                                  estimates)
    run.write_table(details, "figures/table_s2_patient_details.csv", "%.8g")


if __name__ == "__main__":
    main()
