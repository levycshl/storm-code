#!/usr/bin/env python3
"""Decorate merged locus results and compute germline diversity."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from storm.paper_constants import DATASET, LLR_THRESHOLD
from storm.format import StormLoader
from storm.stats import compute_locus_diversity


def decorate_merged_table(
    merged_df: pd.DataFrame,
    data_dir: Path,
    dataset: str,
) -> pd.DataFrame:
    obs_blood_cols = ["obs_blood_A", "obs_blood_B", "obs_blood_R"]
    obs_tumor_cols = ["obs_tumor_A", "obs_tumor_B", "obs_tumor_R"]

    merged_df = merged_df.copy()
    merged_df["blood_total"] = merged_df[obs_blood_cols].sum(axis=1)
    merged_df["tumor_total"] = merged_df[obs_tumor_cols].sum(axis=1)
    merged_df["ms_type"] = (merged_df["locus"] >= 630).map({True: "ac", False: "c"})

    loader = StormLoader(data_dir=data_dir, dataset=dataset)
    tumor_counts = loader.ldist_df.xs("tumor", level="sample_type")["counts"]

    key = pd.MultiIndex.from_frame(merged_df[["patient", "locus"]])
    counts_per_row = tumor_counts.reindex(key).to_numpy()

    def lookup_freq(counts, length):
        if pd.isna(length):
            return float("nan")
        if counts is None or counts is pd.NA or (isinstance(counts, float) and pd.isna(counts)):
            return float("nan")
        return float(counts.get(int(length), 0.0))

    for col in ["from_1", "from_2", "to_1", "to_2"]:
        merged_df[f"{col}_freq"] = [
            lookup_freq(c, length)
            for c, length in zip(counts_per_row, merged_df[col].to_numpy())
        ]

    return merged_df.rename(
        columns={
            "from_1_freq": "tfreq_from_1",
            "from_2_freq": "tfreq_from_2",
            "to_1_freq": "tfreq_to_1",
            "to_2_freq": "tfreq_to_2",
            "locus": "locus_id",
        }
    )


def compute_germline_diversity(
    df: pd.DataFrame,
    *,
    min_coverage: float = 20.0,
    min_blood_llr: float = LLR_THRESHOLD,
) -> pd.DataFrame:
    """
    Compute the per-locus germline Hill diversity (locus_germline_diversity.csv).

    - blood_total >= min_coverage
    - tumor_total >= min_coverage
    - abs(blood_llr) >= min_blood_llr
    - reshape from_1/from_2 with pd.wide_to_long
    - Hill number = exp(Shannon entropy)
    """
    print(
        "Computing germline diversity: "
        f"blood_total >= {min_coverage}, "
        f"tumor_total >= {min_coverage}, "
        f"abs(blood_llr) >= {min_blood_llr}"
    )

    filtered = df[
        (df["blood_total"] >= min_coverage)
        & (df["tumor_total"] >= min_coverage)
        & (df["blood_llr"].abs() >= min_blood_llr)
    ].copy()
    print(f"  Filtered to {len(filtered):,} rows")

    filtered = filtered.reset_index(drop=True)
    filtered["idx"] = range(len(filtered))

    germline_df = pd.wide_to_long(
        filtered,
        stubnames=["from"],
        i=["patient_id", "locus_id", "idx"],
        j="allele_num",
        suffix="_\\d+",
    ).reset_index()
    germline_df = germline_df[germline_df["from"].notna()].copy()
    print(f"  Collected {len(germline_df):,} germline alleles")

    germ_table = (
        germline_df[["locus_id", "from"]]
        .groupby("locus_id")
        .agg(["mean", "median", "size"])
    )
    germ_table.columns = [col[1] for col in germ_table.columns.values]
    germ_table.columns = ["mean", "median", "n_alleles"]

    germline_counts = germline_df.groupby(["locus_id", "from"]).size().unstack(fill_value=0)
    germ_table["hill"] = compute_locus_diversity(germline_counts)

    locus_types = filtered.groupby("locus_id")["ms_type"].first()
    germ_table["ms_type"] = locus_types

    return germ_table.reset_index()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Decorate the merged locus table and compute locus germline diversity.",
    )
    parser.add_argument("input_file", type=Path, help="merged locus table CSV")
    parser.add_argument("--data-dir", type=Path, default=Path("data"),
                        help="Path to data directory (default: data)")
    parser.add_argument("--output-dir", type=Path, default=Path("output"),
                        help="Output directory (default: output)")
    parser.add_argument("--dataset", default=DATASET,
                        help="Optional prefix for count tables in the original prefixed format")
    parser.add_argument("--skip-diversity", action="store_true",
                        help="Skip writing locus_germline_diversity.csv")
    parser.add_argument("--min-coverage", type=float, default=20.0,
                        help="Diversity: minimum blood and tumor coverage (default: 20.0)")
    parser.add_argument("--min-blood-llr", type=float, default=LLR_THRESHOLD,
                        help=("Diversity: minimum absolute blood LLR "
                              f"(default: {LLR_THRESHOLD})"))
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading merged table: {args.input_file}")
    df = pd.read_csv(args.input_file)
    print(f"  {len(df):,} rows, {df.shape[1]} columns")

    if "patient_id" not in df.columns and "patient" in df.columns:
        df.insert(0, "patient_id", df["patient"])

    decorated = decorate_merged_table(df, data_dir=args.data_dir, dataset=args.dataset)

    decorated_path = args.output_dir / "locus_model_results.csv"
    decorated.to_csv(decorated_path, index=False)
    print(f"Wrote {decorated_path}")

    if not args.skip_diversity:
        diversity = compute_germline_diversity(
            decorated,
            min_coverage=args.min_coverage,
            min_blood_llr=args.min_blood_llr,
        )
        diversity_path = args.output_dir / "locus_germline_diversity.csv"
        diversity.to_csv(diversity_path, index=False, float_format="%.4f")
        print(f"Wrote {diversity_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
