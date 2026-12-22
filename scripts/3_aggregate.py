#!/usr/bin/env python3
"""Aggregate per-patient locus tables."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from storm.paper_constants import N_LOCI


def combine_locus_tables(
    input_dir: Path,
    pattern: str = "*_locus_table.csv",
    require_same_columns: bool = True,
) -> pd.DataFrame:
    """
    Combine multiple patient locus tables into a single merged DataFrame.

    Parameters
    ----------
    input_dir : Path
        Directory containing individual locus table CSV files.
    pattern : str
        Glob pattern to match locus table files.
    require_same_columns : bool
        If True, raise error if files have different column sets.

    Returns
    -------
    pd.DataFrame
        Merged locus table with patient_id column prepended.
    """
    files = sorted(input_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matched '{pattern}' in {input_dir}")

    print(f"Found {len(files)} locus table files")

    dfs = []
    colsets = []
    for fp in files:
        df = pd.read_csv(fp)
        patient_id = fp.stem.removesuffix("_locus_table")
        df.insert(0, "patient_id", patient_id)
        dfs.append(df)
        colsets.append(set(df.columns))

    if require_same_columns:
        base = colsets[0]
        bad = [(files[i].name, sorted(colsets[i] ^ base))
               for i in range(len(files)) if colsets[i] != base]
        if bad:
            msg = "\n".join(f"  {name}: {diffs}" for name, diffs in bad[:10])
            raise ValueError(f"Column mismatch across files:\n{msg}")

    return pd.concat(dfs, ignore_index=True, copy=False)


def check_cohort(merged: pd.DataFrame, cohort: Path) -> None:
    """Require one complete panel per biopsy listed in the cohort annotation."""
    expected = pd.read_csv(cohort, sep="\t", usecols=["biopsy"], dtype=str)["biopsy"]
    found = set(merged.patient_id)
    if expected.isna().any() or expected.duplicated().any():
        raise ValueError("Cohort annotation must list each biopsy exactly once")
    if found != set(expected):
        raise ValueError(f"Missing biopsies: {sorted(set(expected) - found)}. "
                         f"Unexpected biopsies: {sorted(found - set(expected))}")
    for biopsy, rows in merged.groupby("patient_id"):
        if not rows.patient.eq(biopsy).all() or sorted(rows.locus) != list(range(N_LOCI)):
            raise ValueError(f"{biopsy} must have exactly one row for each of the {N_LOCI} panel loci")
        if "error" in rows and rows.error.notna().any():
            raise ValueError(f"{biopsy} has locus errors in its model output")


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate per-patient locus tables into a single CSV.",
    )
    parser.add_argument("input_dir", type=Path,
                        help="Directory containing individual locus table CSVs")
    parser.add_argument("output_file", type=Path,
                        help="Path for merged output CSV")
    parser.add_argument("--pattern", default="*_locus_table.csv",
                        help="Glob pattern for locus table files (default: *_locus_table.csv)")
    parser.add_argument("--allow-column-mismatch", action="store_true",
                        help="Allow files with different column sets (union columns)")
    parser.add_argument("--cohort", type=Path,
                        help="Check every biopsy and panel locus against cohort_annotation.tsv before writing")

    args = parser.parse_args()

    merged = combine_locus_tables(
        input_dir=args.input_dir,
        pattern=args.pattern,
        require_same_columns=not args.allow_column_mismatch,
    )

    if args.cohort:
        check_cohort(merged, args.cohort)

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output_file, index=False)

    n_patients = merged["patient_id"].nunique()
    print(f"Merged: {len(merged):,} rows, {merged.shape[1]} columns, {n_patients} patients")
    print(f"Wrote: {args.output_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
