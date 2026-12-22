#!/usr/bin/env python3
"""Filter decorated locus results."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from storm.paper_constants import DATASET, LLR_THRESHOLD
from storm.format import StormLoader
from storm.io import CHANNELS_FILE
from storm.locus_llr import annotate_locus_certainty, compute_locus_llr_table

MIN_COVER = 20.0
MAX_BLOOD_EPS = 0.2
HILL_CUTOFF = 2.0

COLUMNS_TO_KEEP = [
    "patient_id", "patient", "locus_id", "p", "f",
    "obs_blood_A", "obs_blood_B", "obs_blood_R",
    "obs_tumor_A", "obs_tumor_B", "obs_tumor_R",
    "exp_tumor_A", "exp_tumor_B", "exp_tumor_R",
    "allele_a", "allele_b",
    "tumor_A", "tumor_B", "tumor_R",
    "R_t1", "R_t1_freq", "R_t1_raw",
    "R_t2", "R_t2_freq", "R_t2_raw",
    "R2_exists", "msl_case", "num_changes", "ambiguous",
    "from_1", "from_2", "to_1", "to_2",
    "ms_type", "tfreq_from_1", "tfreq_from_2", "tfreq_to_1", "tfreq_to_2",
    "map_call", "llr_local", "llr_shrunk", "llr_min", "llr_max",
    "ms_status", "type",
]


def load_metadata(data_dir: Path, dataset: str) -> pd.DataFrame:
    """
    Per-biopsy MS status and tumor location from the cohort annotation.

    Parameters
    ----------
    data_dir : Path
        Directory containing the data files.
    dataset : str
        Optional prefix for the original count table names.

    Returns
    -------
    pd.DataFrame
        Columns biopsy, ms_status (lower case, "missing" when absent), pathology, loss and type (tumor location).
    """
    loader = StormLoader(data_dir=data_dir, dataset=dataset)
    metadata = loader.patient_data[
        ["biopsy", "ms_status", "pathology", "loss", "tumor_location"]
    ].copy().reset_index(drop=True)
    metadata["ms_status"] = metadata["ms_status"].fillna("missing").str.lower()
    metadata.rename(columns={"tumor_location": "type"}, inplace=True)
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter locus_model_results.csv.",
    )
    parser.add_argument(
        "input_file",
        type=Path,
        help="locus_model_results.csv",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Path to data directory (default: data)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Output directory (default: output)",
    )
    parser.add_argument(
        "--dataset",
        default=DATASET,
        help="Optional prefix for count tables in the original prefixed format",
    )
    parser.add_argument(
        "--diversity-file",
        type=Path,
        default=None,
        help="Optional override path for locus_germline_diversity.csv",
    )
    parser.add_argument(
        "--min-cover",
        type=float,
        default=MIN_COVER,
        help=f"Minimum blood and tumor total coverage (default: {MIN_COVER:g})",
    )
    parser.add_argument(
        "--llr-threshold",
        type=float,
        default=LLR_THRESHOLD,
        help=(
            "Shared minimum LLR for blood-genotype confidence and model-called "
            f"shift certainty (default: {LLR_THRESHOLD:g})"
        ),
    )
    parser.add_argument(
        "--max-blood-eps",
        type=float,
        default=MAX_BLOOD_EPS,
        help=f"Maximum blood epsilon mean (default: {MAX_BLOOD_EPS:g})",
    )
    parser.add_argument(
        "--hill-cutoff",
        type=float,
        default=HILL_CUTOFF,
        help=f"Minimum Hill diversity (default: {HILL_CUTOFF:g})",
    )
    parser.add_argument(
        "--no-write-locus-llr",
        action="store_true",
        help=(
            "Do not write the diagnostic locus_llr.csv sidecar. The LLR is "
            "still computed because the shift-certainty gate requires it."
        ),
    )
    parser.add_argument(
        "--fon-file",
        type=Path,
        default=None,
        help=f"Override path for {CHANNELS_FILE} (default: <data-dir>/...)",
    )
    parser.add_argument(
        "--geno-file",
        type=Path,
        default=None,
        help="Override path for blood_fon_genotype_calls.csv (default: <data-dir>/...)",
    )
    parser.add_argument(
        "--gc-blood-file",
        type=Path,
        default=None,
        help="Override path for expected_counts_gc_corrected_blood.csv "
             "(default: <data-dir>/...)",
    )
    parser.add_argument(
        "--gc-tumor-file",
        type=Path,
        default=None,
        help="Override path for expected_counts_gc_corrected_tumor.csv "
             "(default: <data-dir>/...)",
    )
    return parser.parse_args()


def build_locus_llr(
    merged_df: pd.DataFrame,
    args: argparse.Namespace,
) -> pd.DataFrame:
    """Compute the per-locus MAP-vs-null LLR and optionally write its sidecar.

    Computed from the full, pre-filter decorated model output and its model inputs.
    """
    fon_path = args.fon_file or (args.data_dir / CHANNELS_FILE)
    geno_path = args.geno_file or (args.data_dir / "blood_fon_genotype_calls.csv")
    gc_blood_path = args.gc_blood_file or (
        args.data_dir / "expected_counts_gc_corrected_blood.csv")
    gc_tumor_path = args.gc_tumor_file or (
        args.data_dir / "expected_counts_gc_corrected_tumor.csv")

    print("Computing per-locus LLR (MAP vs null)...")
    print(f"  FON:      {fon_path}")
    print(f"  geno:     {geno_path}")
    print(f"  GC blood: {gc_blood_path}")
    print(f"  GC tumor: {gc_tumor_path}")

    fon = pd.read_csv(fon_path)
    geno = pd.read_csv(geno_path)
    gc_blood = pd.read_csv(gc_blood_path, index_col=0)
    gc_tumor = pd.read_csv(gc_tumor_path, index_col=0)

    llr_df = compute_locus_llr_table(
        merged_df,
        fon,
        geno,
        gc_blood,
        gc_tumor,
        blood_llr_threshold=args.llr_threshold,
    )
    n_shift = int((llr_df["map_call"] == "shifted").sum())
    if not args.no_write_locus_llr:
        llr_file = args.output_dir / "locus_llr.csv"
        llr_df.to_csv(llr_file, index=False)
        print(f"Wrote {llr_file} ({len(llr_df):,} loci, {n_shift:,} shifted)")
    else:
        print(f"Computed {len(llr_df):,} locus LLRs ({n_shift:,} shifted); sidecar disabled")
    return llr_df


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    diversity_file = args.diversity_file
    if diversity_file is None:
        output_diversity = args.output_dir / "locus_germline_diversity.csv"
        if output_diversity.exists():
            diversity_file = output_diversity
        else:
            diversity_file = args.data_dir / "locus_germline_diversity.csv"
    output_file = args.output_dir / "filtered_locus_data.csv"
    report_file = args.output_dir / "filtered_locus_data_filter_report.csv"

    print(f"Loading decorated table: {args.input_file}")
    merged_df = pd.read_csv(args.input_file)
    print(f"  {len(merged_df):,} rows, {merged_df.shape[1]} columns")

    # The certainty LLR is computed from the full model output before the
    # Hill/metadata merges; the shift-certainty gate needs it.
    llr_df = build_locus_llr(merged_df, args)

    hill_diversity_df = pd.read_csv(diversity_file)
    metadata = load_metadata(args.data_dir, args.dataset)

    merged_df = merged_df.merge(hill_diversity_df, on="locus_id")
    merged_df = merged_df.merge(
        metadata[["biopsy", "ms_status"]],
        left_on="patient_id",
        right_on="biopsy",
        how="left",
    )

    print(f"Shape before filtering: {merged_df.shape}")

    pass_blood_total = merged_df["blood_total"] > args.min_cover
    pass_tumor_total = merged_df["tumor_total"] > args.min_cover
    pass_blood_llr = merged_df["blood_llr"].abs() >= args.llr_threshold
    pass_eps_mean = merged_df["eps_mean"] < args.max_blood_eps
    pass_hill = merged_df["hill"] > args.hill_cutoff
    base_pass = (
        pass_blood_total
        & pass_tumor_total
        & pass_blood_llr
        & pass_eps_mean
        & pass_hill
    )

    candidates = annotate_locus_certainty(
        merged_df.loc[base_pass].copy(),
        llr_df,
        threshold=args.llr_threshold,
    )
    if candidates["locus_llr_missing"].any():
        missing_rows = candidates.loc[
            candidates["locus_llr_missing"], ["patient_id", "locus_id"]
        ]
        first = missing_rows.iloc[0]
        raise ValueError(
            f"{len(missing_rows):,} otherwise-filtered loci have no locus LLR; "
            "first missing key is "
            f"{first['patient_id']}/{int(first['locus_id'])}"
        )

    filtered_df = candidates.loc[~candidates["shift_llr_fail"]].copy()
    filtered_df = filtered_df.merge(
        metadata,
        left_on="patient_id",
        right_on="biopsy",
        how="left",
    )

    if "ms_status_x" in filtered_df.columns:
        filtered_df["ms_status"] = filtered_df["ms_status_x"]
    elif "ms_status_y" in filtered_df.columns:
        filtered_df["ms_status"] = filtered_df["ms_status_y"]
    if "ms_type" not in filtered_df.columns and "ms_type_x" in filtered_df.columns:
        filtered_df["ms_type"] = filtered_df["ms_type_x"]

    filtered_df = filtered_df[COLUMNS_TO_KEEP]

    base_report_df = (
        merged_df.assign(
            blood_total_fail=~pass_blood_total,
            tumor_total_fail=~pass_tumor_total,
            blood_llr_fail=~pass_blood_llr,
            eps_mean_fail=~pass_eps_mean,
            hill_fail=~pass_hill,
            base_all_pass=base_pass,
        )
        .groupby("patient", dropna=False)
        .agg(
            blood_total_fail=("blood_total_fail", "sum"),
            tumor_total_fail=("tumor_total_fail", "sum"),
            blood_llr_fail=("blood_llr_fail", "sum"),
            eps_mean_fail=("eps_mean_fail", "sum"),
            hill_fail=("hill_fail", "sum"),
            base_all_pass=("base_all_pass", "sum"),
            ms_status=("ms_status", "first"),
        )
        .reset_index()
    )
    certainty_report_df = (
        candidates.assign(all_pass=~candidates["shift_llr_fail"])
        .groupby("patient", dropna=False)
        .agg(
            locus_llr_missing_fail=("locus_llr_missing", "sum"),
            shift_llr_fail=("shift_llr_fail", "sum"),
            all_pass=("all_pass", "sum"),
        )
        .reset_index()
    )
    report_df = base_report_df.merge(
        certainty_report_df,
        on="patient",
        how="left",
        validate="one_to_one",
    )
    certainty_columns = ["locus_llr_missing_fail", "shift_llr_fail", "all_pass"]
    report_df[certainty_columns] = (
        report_df[certainty_columns].fillna(0).astype(int)
    )

    filtered_df.to_csv(output_file, index=False)
    report_df.to_csv(report_file, index=False)

    print(f"Shape after filtering: {filtered_df.shape}")
    print(
        "Thresholds used: "
        f"MIN_COVER={args.min_cover}, "
        f"LLR_THRESHOLD={args.llr_threshold}, "
        f"MAX_BLOOD_EPS={args.max_blood_eps}, "
        f"HILL_CUTOFF={args.hill_cutoff}"
    )
    print(f"Wrote {output_file}")
    print(f"Wrote {report_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
