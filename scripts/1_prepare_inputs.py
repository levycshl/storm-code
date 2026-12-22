#!/usr/bin/env python3
"""Prepare model input tables from dataset files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from storm.base_tables import channel_visibility_factors
from storm.paper_constants import DATASET, FIRST_AC_LOCUS
from storm.format import StormLoader
from storm.stats import effective_states
from storm.gc_correction import (
    make_counts_and_observability_matrices,
    compute_gc_content,
    censor_and_refit_quasi_poisson,
    fit_gc_loess_per_sample,
)
from storm.io import CHANNELS_FILE, count_files, save_fon_blood_genotype_calls


# ==========================================================================
# Step 1: FON table generation
# ==========================================================================

FON_COLS = [
    "patient", "locus", "a1", "a2",
    "fvec_blood_a1", "fvec_blood_a2", "fvec_blood_r",
    "fvec_tumor_a1", "fvec_tumor_a2", "fvec_tumor_r",
    "blood_neff", "tumor_neff",
    "blood_obs_a1", "blood_obs_a2", "blood_obs_r",
    "tumor_obs_a1", "tumor_obs_a2", "tumor_obs_r",
]


def compute_fon_table(dataset: str, data_dir: Path) -> pd.DataFrame:
    """Compute the FON table from project data."""
    loader = StormLoader(data_dir=data_dir, dataset=dataset)

    # MSL adjustments
    msl_path = data_dir / count_files(dataset).factors
    msl_file = pd.read_csv(msl_path, sep="\t")
    msl_adj = msl_file.set_index(["patient_id", "sample_type"]).sort_index()

    factor_columns = ["mono_norm", "di_norm"]
    blood_adj = {}
    tumor_adj = {}
    for fcol in factor_columns:
        for patient_id in msl_adj.index.levels[0]:
            blood_adj[(patient_id, fcol)] = (
                msl_adj.loc[(patient_id, "blood"), fcol].reset_index(drop=True).to_dict()
            )
            tumor_adj[(patient_id, fcol)] = (
                msl_adj.loc[(patient_id, "tumor"), fcol].reset_index(drop=True).to_dict()
            )

    dist_merge = pd.merge(
        loader.ldist_df, loader.raw_counts_df,
        on=["patient", "sample_type", "locus"],
        suffixes=("_dist", "_raw"),
    )
    dist_blood = dist_merge.xs("blood", level="sample_type")
    dist_tumor = dist_merge.xs("tumor", level="sample_type")
    blood_tumor = pd.merge(
        dist_blood, dist_tumor,
        on=["patient", "locus"],
        suffixes=("_blood", "_tumor"),
    )

    data_rows = []
    for row in blood_tumor.itertuples():
        patient, locus = row.Index
        # The first 630 zero-based loci (0..629) are C; locus 630 is the first
        # AC locus and must use dinucleotide factors.
        factor_column = factor_columns[locus >= FIRST_AC_LOCUS]

        blood_dist = row.counts_dist_blood
        tumor_dist = row.counts_dist_tumor
        blood_counts = row.counts_raw_blood
        tumor_counts = row.counts_raw_tumor

        badj = blood_adj[(patient, factor_column)]
        tadj = tumor_adj[(patient, factor_column)]

        alleles = [length for length, _ in blood_dist.most_common(2)]

        blood_12 = [blood_counts[x] for x in alleles]
        tumor_12 = [tumor_counts[x] for x in alleles]
        blood_obs = np.zeros(3, dtype=int)
        tumor_obs = np.zeros(3, dtype=int)
        blood_obs[:len(blood_12)] = blood_12
        tumor_obs[:len(tumor_12)] = tumor_12
        blood_obs[2] = sum(blood_counts.values()) - sum(blood_12)
        tumor_obs[2] = sum(tumor_counts.values()) - sum(tumor_12)

        fvec_blood = channel_visibility_factors(badj, blood_counts, *alleles)
        fvec_tumor = channel_visibility_factors(tadj, tumor_counts, *alleles)
        blood_neff = effective_states(blood_dist, set(alleles))
        tumor_neff = effective_states(tumor_dist, set(alleles))

        data_rows.append({
            "patient": patient,
            "locus": locus,
            "a1": alleles[0] if len(alleles) > 0 else np.nan,
            "a2": alleles[1] if len(alleles) > 1 else np.nan,
            **{f"fvec_blood_{k}": v for k, v in zip(("a1", "a2", "r"), fvec_blood)},
            **{f"fvec_tumor_{k}": v for k, v in zip(("a1", "a2", "r"), fvec_tumor)},
            "blood_neff": blood_neff,
            "tumor_neff": tumor_neff,
            **{f"blood_obs_{k}": int(v) for k, v in zip(("a1", "a2", "r"), blood_obs)},
            **{f"tumor_obs_{k}": int(v) for k, v in zip(("a1", "a2", "r"), tumor_obs)},
        })

    return pd.DataFrame.from_records(data_rows).reindex(columns=FON_COLS)


# ==========================================================================
# Step 3: GC correction
# ==========================================================================

def load_batch_labels(batch_file: Path | None, sample_names: np.ndarray) -> np.ndarray:
    """Integer batch label per sample from a batch file; all zeros without one.

    Parameters
    ----------
    batch_file : Path or None
        Tab-separated file with columns ``patient_id`` and ``batch``.
    sample_names : np.ndarray
        Patient IDs in matrix row order.

    Returns
    -------
    np.ndarray
        Batch index per sample, numbered in sorted order of the batch values.
    """
    if batch_file is None:
        return np.zeros(len(sample_names), dtype=int)
    batch = pd.read_csv(batch_file, sep="\t", dtype=str).set_index("patient_id")["batch"]
    missing = [s for s in sample_names if s not in batch.index]
    if missing:
        raise ValueError(f"batch file has no row for: {', '.join(missing)}")
    codes = {value: i for i, value in enumerate(sorted(batch.unique()))}
    return np.array([codes[batch[s]] for s in sample_names])


def multiplicative_fgc_center(g_hat: np.ndarray) -> np.ndarray:
    """Multiplicative centering of GC correction factors (fixes Jensen bias)."""
    f_gc = np.exp(g_hat)
    f_gc /= f_gc.mean(axis=1, keepdims=True)
    return f_gc


def run_gc_correction(
    data_dir: Path,
    out_dir: Path,
    dataset: str,
    batch_file: Path | None,
):
    """Run the full GC correction pipeline."""
    loader = StormLoader(data_dir=data_dir, dataset=dataset)

    Y_tumor, G_tumor_df, dataT = make_counts_and_observability_matrices(loader, sample_type="tumor")
    Y_blood, G_blood_df, dataB = make_counts_and_observability_matrices(loader, sample_type="blood")

    sample_names = dataT.index.values
    G_tumor = G_tumor_df.values
    G_blood = G_blood_df.values

    batch_labels = load_batch_labels(batch_file, sample_names)
    gc_arr = compute_gc_content(loader.panel_info)

    S, L = Y_blood.shape
    mu_b2_full = np.full((S, L), np.nan)
    mu_t2_full = np.full((S, L), np.nan)
    blacklist = []
    weight_records = []

    for batch_id in np.unique(batch_labels):
        row_filter = batch_labels == batch_id

        for loc_type in ["c", "ac"]:
            min_loc = 0 if loc_type == "c" else FIRST_AC_LOCUS
            max_loc = FIRST_AC_LOCUS if loc_type == "c" else L

            Y_b = Y_blood[row_filter, min_loc:max_loc]
            Y_t = Y_tumor[row_filter, min_loc:max_loc]
            G_b = G_blood[row_filter, min_loc:max_loc]
            G_t = G_tumor[row_filter, min_loc:max_loc]
            gc_block = gc_arr[min_loc:max_loc]

            x_b = Y_b.mean(axis=1)
            x_t = Y_t.mean(axis=1)

            # Initial rank-1 fit on blood without GC correction.
            w1, _, _ = censor_and_refit_quasi_poisson(
                Y_b, x_b, G_b,
            )

            mu_b1 = np.maximum(G_b * np.outer(x_b, w1), 1e-3)

            # GC LOWESS correction
            g_hat_b = fit_gc_loess_per_sample(Y_b, mu_b1, gc_block)
            f_gc_b = multiplicative_fgc_center(g_hat_b)
            G_gc_b = G_b * f_gc_b

            # Rank-1 refit with GC correction.
            w2, _, keep2 = censor_and_refit_quasi_poisson(
                Y_b, x_b, G_gc_b,
            )

            # Reconstruct expected counts using final weights + GC
            g_hat_b2 = fit_gc_loess_per_sample(Y_b, np.outer(x_b, w2), gc_block)
            g_hat_t2 = fit_gc_loess_per_sample(Y_t, np.outer(x_t, w2), gc_block)

            f_gc_b2 = multiplicative_fgc_center(g_hat_b2)
            f_gc_t2 = multiplicative_fgc_center(g_hat_t2)

            mu_b2_sub = G_b * f_gc_b2 * np.outer(x_b, w2)
            mu_t2_sub = G_t * f_gc_t2 * np.outer(x_t, w2)

            row_idx = np.where(row_filter)[0]
            mu_b2_full[np.ix_(row_idx, range(min_loc, max_loc))] = mu_b2_sub
            mu_t2_full[np.ix_(row_idx, range(min_loc, max_loc))] = mu_t2_sub

            # Blacklist
            batch_names = sample_names[row_filter]
            locus_global = np.arange(min_loc, max_loc)
            low_cov_mask = Y_b < 20
            censored_mask = ~keep2

            for s in range(Y_b.shape[0]):
                pid = str(batch_names[s])
                for j in range(Y_b.shape[1]):
                    loc = int(locus_global[j])
                    if low_cov_mask[s, j]:
                        blacklist.append({"patient_id": pid, "locus_idx": loc, "reason": "blood_coverage"})
                    if censored_mask[s, j]:
                        blacklist.append({"patient_id": pid, "locus_idx": loc, "reason": "censored_after_correction"})

            # Weights
            for loc_idx, weight in zip(locus_global, w2):
                weight_records.append({
                    "batch": int(batch_id), "loc_type": loc_type,
                    "locus": int(loc_idx), "weight": float(weight),
                })

    # Sample-specific alpha scaling
    y_mean_b = Y_blood.mean(axis=1, keepdims=True)
    mu_mean_b = np.nanmean(mu_b2_full, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha_b = np.where(mu_mean_b > 0, y_mean_b / mu_mean_b, 1.0)
    mu_b2_full = np.where(np.isnan(mu_b2_full), np.nan, np.maximum(alpha_b * mu_b2_full, 1e-3))

    y_mean_t = Y_tumor.mean(axis=1, keepdims=True)
    mu_mean_t = np.nanmean(mu_t2_full, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha_t = np.where(mu_mean_t > 0, y_mean_t / mu_mean_t, 1.0)
    mu_t2_full = np.where(np.isnan(mu_t2_full), np.nan, np.maximum(alpha_t * mu_t2_full, 1e-3))

    # Write outputs
    out_dir.mkdir(parents=True, exist_ok=True)

    mu_b2_df = pd.DataFrame(mu_b2_full, index=dataB.index, columns=dataB.columns)
    mu_t2_df = pd.DataFrame(mu_t2_full, index=dataT.index, columns=dataT.columns)
    mu_b2_df.to_csv(out_dir / "expected_counts_gc_corrected_blood.csv")
    mu_t2_df.to_csv(out_dir / "expected_counts_gc_corrected_tumor.csv")

    pd.DataFrame(weight_records).to_csv(out_dir / "batch_locus_weights.csv", index=False)
    pd.DataFrame(blacklist).to_csv(out_dir / "locus_blacklist.csv", index=False)

    print(f"  Wrote GC-corrected expected counts and weights to {out_dir}")


# ==========================================================================
# Main
# ==========================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare model inputs from the cohort count and correction tables.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"),
                        help="Path to data directory with the cohort tables (default: data)")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output directory (default: same as --data-dir)")
    parser.add_argument("--dataset", default=DATASET,
                        help="Optional prefix for count tables in the original prefixed format")
    parser.add_argument("--batch-file", type=Path, default=None,
                        help="Optional batch file (patient_id, batch) for GC correction; "
                             "without it all samples form one batch")
    parser.add_argument("--skip-fon", action="store_true",
                        help="Skip FON table generation")
    parser.add_argument("--skip-genotype", action="store_true",
                        help="Skip blood genotype calling")
    parser.add_argument("--skip-gc", action="store_true",
                        help="Skip GC correction pipeline")
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = args.out_dir or args.data_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: FON table
    fon_path = out_dir / CHANNELS_FILE
    if not args.skip_fon:
        print("=" * 60)
        print("Step 1: Generating FON table")
        print("=" * 60)
        fon_df = compute_fon_table(args.dataset, args.data_dir)
        fon_df.to_csv(fon_path, index=False)
        print(f"  Wrote {fon_path} ({len(fon_df)} rows)")
    else:
        print("Skipping FON generation")

    # Step 2: Blood genotype calls
    if not args.skip_genotype:
        print()
        print("=" * 60)
        print("Step 2: Computing blood genotype calls")
        print("=" * 60)
        if args.skip_fon:
            fon_df = pd.read_csv(fon_path)
        geno_path = out_dir / "blood_fon_genotype_calls.csv"
        geno_path, eps_stats = save_fon_blood_genotype_calls(fon_df, output_path=geno_path)
        print(f"  Epsilon stats: {eps_stats}")
        print(f"  Wrote {geno_path}")
    else:
        print("Skipping genotype calling")

    # Step 3: GC correction
    if not args.skip_gc:
        print()
        print("=" * 60)
        print("Step 3: Running GC correction pipeline")
        print("=" * 60)
        run_gc_correction(
            data_dir=args.data_dir,
            out_dir=out_dir,
            dataset=args.dataset,
            batch_file=args.batch_file,
        )
    else:
        print("Skipping GC correction")

    print()
    print("Done. Outputs written to:", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
