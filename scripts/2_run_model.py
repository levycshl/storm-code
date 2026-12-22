#!/usr/bin/env python3
"""Run Bayesian tumor copy-state inference."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from storm.paper_constants import DATASET
from storm.format import StormLoader
from storm.io import CHANNELS_FILE
from storm.inference import (
    LLR_AGG_VOTING_THRESHOLD,
    LocusModelInputs,
    aggregate_log_evidence,
    compute_tumor_posterior_grid,
    make_locus_model_inputs,
    make_slippage_kernel,
)
from storm.shifts import (
    classify_msl_change,
    get_top_r_alleles,
    map_allele_symbol,
    override_all_zero_tumor_no_call,
    override_hom_mixed_b_r_destinations,
)
from storm.slippage import EpsilonPosterior, compute_epsilon_posterior_from_blood
from storm.states import build_bt_state_space


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Bayesian tumor copy-state inference per patient.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--patient", help="Single patient ID (e.g., B01)")
    group.add_argument("--all", action="store_true", help="Run all patients sequentially")

    parser.add_argument("--data-dir", type=Path, default=Path("data"),
                        help="Path to data directory (default: data)")
    parser.add_argument("--output-dir", type=Path, default=Path("output/locus_tables"),
                        help="Output directory for locus tables (default: output/locus_tables)")
    parser.add_argument("--dataset", default=DATASET,
                        help="Optional prefix for count tables in the original prefixed format")
    parser.add_argument("--num-loci", type=int, default=1260,
                        help="Number of loci (default: 1260)")
    parser.add_argument("--uncapped", action="store_true",
                        help="Use the uncapped summed-log-evidence aggregation. Default is the "
                             "soft-contribution-capped aggregation.")
    parser.add_argument(
        "--aggregation-vote-threshold",
        type=float,
        default=LLR_AGG_VOTING_THRESHOLD,
        help=(
            "Minimum absolute blood LLR for a locus to vote on patient-level "
            f"(p,f) (default: {LLR_AGG_VOTING_THRESHOLD:g})"
        ),
    )
    parser.add_argument("--shard", type=int, default=0, help="Shard index (with --all)")
    parser.add_argument("--nshards", type=int, default=1, help="Number of shards (with --all)")
    return parser.parse_args()


class NoPatientEstimateError(ValueError):
    """Patient-level inference could not estimate ploidy and tumor fraction."""


def _find_global_pf(log_evidence_3d: np.ndarray) -> tuple[int, int]:
    """Find the uncapped global best (p, f) by summing locus log-evidence."""
    finite = np.isfinite(log_evidence_3d)
    keep = finite.any(axis=(1, 2))
    sub = log_evidence_3d[keep]
    summed = np.nansum(np.where(np.isposinf(sub), np.nan, sub), axis=0)
    usable = finite.any(axis=0) & np.isfinite(summed)
    if not usable.any():
        return -1, -1
    best_p_idx, best_f_idx = np.unravel_index(
        np.argmax(np.where(usable, summed, -np.inf)), summed.shape
    )
    return int(best_p_idx), int(best_f_idx)


def point_mass_eps(eps_val: float) -> EpsilonPosterior:
    eps_grid = np.array([eps_val], dtype=float)
    return EpsilonPosterior(
        eps_grid=eps_grid,
        weights=np.array([1.0], dtype=float),
        log_weights=np.array([0.0], dtype=float),
        beta_alpha=1.0,
        beta_beta=1.0,
        eps_lower=eps_val,
        eps_upper=eps_val,
    )


def collapse_homozygous_states(
    tumor_states: np.ndarray,
    posterior: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    germline = tumor_states[:, 0]
    other = tumor_states[:, 1] + tumor_states[:, 2]
    collapsed_key = germline * 100 + other
    unique_keys, inverse_indices = np.unique(collapsed_key, return_inverse=True)

    n_unique = len(unique_keys)
    collapsed_states = np.zeros((n_unique, 3), dtype=int)
    collapsed_posterior = np.zeros(n_unique, dtype=float)

    for i, key in enumerate(unique_keys):
        mask = inverse_indices == i
        g = int(key // 100)
        o = int(key % 100)
        collapsed_states[i] = [g, 0, o]
        collapsed_posterior[i] = posterior[mask].sum()

    return collapsed_states, collapsed_posterior


def compute_expected_tumor_counts(
    tumor_copy_state: np.ndarray,
    blood_copy_state: np.ndarray,
    f_val: float,
    p_val: float,
    epsilon: float,
    fvec_tumor: np.ndarray,
    expected_coverage_tumor: float,
    neff: float = 2.0,
    eps_floor: float = 1e-12,
) -> np.ndarray:
    tumor_copy = np.asarray(tumor_copy_state, dtype=float)
    blood_copy = np.asarray(blood_copy_state, dtype=float)
    fvec = np.asarray(fvec_tumor, dtype=float)

    slip_kernel = make_slippage_kernel(np.array([epsilon]), neff)[0]
    blood_slip = blood_copy @ slip_kernel
    tumor_slip = tumor_copy @ slip_kernel
    tumor_mix = (1.0 - f_val) * blood_slip + f_val * tumor_slip

    weighted_tumor = tumor_mix * fvec
    tumor_mix_total = tumor_mix.sum()
    weighted_sum = weighted_tumor.sum()

    if weighted_sum > eps_floor:
        corrected_tumor = weighted_tumor / weighted_sum * tumor_mix_total
    else:
        corrected_tumor = np.zeros(3)

    return corrected_tumor * (expected_coverage_tumor / p_val)


def _point_log_likelihood(
    inputs: LocusModelInputs,
    eps_posterior: EpsilonPosterior,
    f_val: float,
    p_val: float,
    neff: float = 2.0,
    eps_floor: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return tumor states, blood state and epsilon-integrated log likelihoods."""
    tumor_obs = inputs.obs_tumor
    is_hom = inputs.blood_llr < 0
    blood_copy = np.asarray([2, 0, 0], dtype=int) if is_hom else np.asarray([1, 1, 0], dtype=int)

    bt_space = build_bt_state_space()
    mask = (bt_space.states[:, 0, :] == blood_copy).all(axis=1)
    tumor_states = bt_space.states[mask][:, 1, :].astype(float)
    log_prior_subset = bt_space.log_prior[mask]

    slip_kernels = np.stack(
        [make_slippage_kernel(e, neff) for e in eps_posterior.eps_grid], axis=0
    )
    blood_slip = np.einsum("j,kjl->kl", blood_copy.astype(float), slip_kernels)
    tumor_slip = np.einsum("ij,kjl->kil", tumor_states, slip_kernels)
    tumor_mix = (1.0 - f_val) * blood_slip[:, None, :] + f_val * tumor_slip

    weighted_tumor = tumor_mix * inputs.fvec_tumor[None, None, :]
    tumor_mix_total = tumor_mix.sum(axis=2, keepdims=True)
    weighted_sum = weighted_tumor.sum(axis=2, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        corrected_tumor = np.where(
            weighted_sum > eps_floor,
            weighted_tumor / weighted_sum * tumor_mix_total,
            0.0,
        )

    expected_tumor = corrected_tumor * (inputs.expected_coverage_tumor / p_val)

    if is_hom:
        exp_g = expected_tumor[:, :, 0:1].sum(axis=2)
        exp_r = expected_tumor[:, :, 1:3].sum(axis=2)
        obs_g = tumor_obs[0:1].sum()
        obs_r = tumor_obs[1:3].sum()
        nll = exp_g - obs_g * np.log(exp_g + eps_floor) + exp_r - obs_r * np.log(exp_r + eps_floor)
    else:
        nll = expected_tumor - tumor_obs[None, None, :] * np.log(expected_tumor + eps_floor)
        nll = nll.sum(axis=2)

    nll = nll - log_prior_subset[None, :]

    log_l = -nll
    log_weighted = eps_posterior.log_weights[:, None] + log_l
    log_l_int = logsumexp(log_weighted, axis=0)
    return tumor_states.astype(int), blood_copy, log_l_int


def compute_tumor_copy_state_posterior_point(
    inputs: LocusModelInputs,
    eps_val: float,
    f_val: float,
    p_val: float,
    neff: float = 2.0,
    eps_floor: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tumor_states, blood_copy, log_l_int = _point_log_likelihood(
        inputs, point_mass_eps(eps_val), f_val, p_val, neff, eps_floor)
    log_normalizer = logsumexp(log_l_int)
    posterior = np.exp(log_l_int - log_normalizer)

    if inputs.blood_llr < 0:
        tumor_states, posterior = collapse_homozygous_states(tumor_states, posterior)

    return tumor_states, posterior, blood_copy


def compute_log_evidence_at_point(
    inputs: LocusModelInputs,
    eps_posterior: EpsilonPosterior,
    f_val: float,
    p_val: float,
    neff: float = 2.0,
    eps_floor: float = 1e-12,
) -> float:
    _, _, log_l_int = _point_log_likelihood(inputs, eps_posterior, f_val, p_val, neff, eps_floor)
    return float(logsumexp(log_l_int))


def run_patient(
    patient: str,
    fon: pd.DataFrame,
    exp_blood: pd.DataFrame,
    exp_tumor: pd.DataFrame,
    fon_geno: pd.DataFrame,
    loader: StormLoader,
    f_grid: np.ndarray,
    p_grid: np.ndarray,
    n_loci: int,
    uncapped: bool = False,
    aggregation_vote_threshold: float = LLR_AGG_VOTING_THRESHOLD,
) -> pd.DataFrame:
    """
    Run the two-pass model for a single patient.

    Pass 1: grid search all loci, accumulate log-evidence
    Aggregation: find global MAP (p, f). Default is the soft-contribution-capped
        aggregation (LLR filter + soft floor); ``uncapped=True`` restores the
        plain summed-log-evidence MAP.
    Pass 2: extract per-locus results at global (p, f)
    """
    P = len(p_grid)
    F = len(f_grid)

    # Pre-fetch patient FON rows once
    patient_fon = fon.loc[fon["patient"] == patient].reset_index(drop=True)

    # ---- Pass 1: run all loci, store log-evidence grids ----
    all_log_evidence = np.full((n_loci, P, F), np.nan)
    all_blood_llr = np.full(n_loci, np.nan)  # needed for the capped LLR-filtered aggregation
    locus_results = []

    for locus in range(n_loci):
        print(f"\r  Pass 1 — locus {locus:4d}/{n_loci}", end="", flush=True)
        try:
            inputs = make_locus_model_inputs(
                patient=patient,
                locus_idx=locus,
                fon_table=fon,
                expected_coverage_blood=exp_blood,
                expected_coverage_tumor=exp_tumor,
                fon_geno_table=fon_geno,
            )

            eps_post = compute_epsilon_posterior_from_blood(
                inputs=inputs, neff=2.0, n_grid=100,
            )

            tumor_states, posterior_grid, log_evidence_grid = compute_tumor_posterior_grid(
                inputs=inputs, eps_posterior=eps_post, f_grid=f_grid, p_grid=p_grid)

            all_log_evidence[locus] = log_evidence_grid
            all_blood_llr[locus] = inputs.blood_llr
            locus_results.append({
                "locus": locus,
                "inputs": inputs,
                "eps_post": eps_post,
                "tumor_states": tumor_states,
                "posterior_grid": posterior_grid,
                "fon_row": patient_fon.loc[locus],
                "error": None,
            })

        except Exception as e:
            locus_results.append({
                "locus": locus,
                "error": str(e),
            })

    # ---- Aggregation: capped (soft-floor + LLR filter) by default ----
    if uncapped:
        global_p_idx, global_f_idx = _find_global_pf(all_log_evidence)
        if global_p_idx < 0:
            raise NoPatientEstimateError(
                f"Patient {patient} has no ploidy or tumor fraction estimate. "
                "Uncapped aggregation found no usable finite log evidence."
            )
    else:
        _, global_p_idx, global_f_idx = aggregate_log_evidence(
            all_log_evidence,
            all_blood_llr,
            llr_threshold=aggregation_vote_threshold,
        )
        if global_p_idx < 0:
            raise NoPatientEstimateError(
                f"Patient {patient} has no ploidy or tumor fraction estimate. "
                "Capped aggregation found no voting loci with usable finite log evidence "
                f"at a minimum absolute blood LLR of {aggregation_vote_threshold:g}."
            )
    global_p = float(p_grid[global_p_idx])
    global_f = float(f_grid[global_f_idx])
    label = "Uncapped" if uncapped else "Capped"
    print(f"\n  {label} MAP: p={global_p:.2f}, f={global_f:.2f}")

    # ---- Pass 2: extract per-locus results at global (p, f) ----
    rows = []
    for data in locus_results:
        locus = data["locus"]

        if data["error"] is not None:
            rows.append({
                "patient": patient,
                "locus": locus,
                "error": data["error"],
            })
            continue

        inputs = data["inputs"]
        eps_post = data["eps_post"]
        tumor_states = data["tumor_states"]
        posterior_grid = data["posterior_grid"]
        fon_row = data["fon_row"]

        # Posterior at global (p, f)
        post_at_global = posterior_grid[global_p_idx, global_f_idx, :]
        state_idx = int(np.argmax(post_at_global))
        best_c = tumor_states[state_idx]
        nll = -compute_log_evidence_at_point(
            inputs=inputs,
            eps_posterior=eps_post,
            f_val=global_f,
            p_val=global_p,
        )

        is_hom = inputs.blood_llr < 0
        point_states, point_posterior, blood_copy = compute_tumor_copy_state_posterior_point(
            inputs=inputs,
            eps_val=float(eps_post.map_estimate),
            f_val=global_f,
            p_val=global_p,
        )
        post_new = float(point_posterior[point_states[:, 2] > 0].sum())
        blood_total_copies = blood_copy.sum()
        tumor_total_copies = point_states.sum(axis=1)
        post_cn = float(point_posterior[tumor_total_copies != blood_total_copies].sum())

        tumor_new = int(post_new > 0.5)
        tumor_cn = int(post_cn > 0.5)

        allele_a = fon_row.get("a1", np.nan)
        allele_b = fon_row.get("a2", np.nan)
        try:
            ldist_counter = loader.ldist_df.loc[(patient, "tumor", locus), "counts"]
            raw_counter = loader.raw_counts_df.loc[(patient, "tumor", locus), "counts"]
        except KeyError:
            ldist_counter = Counter()
            raw_counter = Counter()

        avoid_set = {allele_a} if is_hom else {allele_a, allele_b}
        top_r = get_top_r_alleles(ldist_counter, raw_counter, avoid_set, n=2)
        r_t1, r_t1_freq, r_t1_raw = top_r[0]
        r_t2, r_t2_freq, r_t2_raw = top_r[1]
        r2_exists = r_t2 is not None and (4 * r_t2_freq >= r_t1_freq)

        exp_tumor_a, exp_tumor_b, exp_tumor_r = compute_expected_tumor_counts(
            tumor_copy_state=best_c,
            blood_copy_state=blood_copy,
            f_val=global_f,
            p_val=global_p,
            epsilon=float(eps_post.map_estimate),
            fvec_tumor=inputs.fvec_tumor,
            expected_coverage_tumor=inputs.expected_coverage_tumor,
        )

        tumor_a = int(best_c[0])
        tumor_b = int(best_c[1])
        tumor_r = int(best_c[2])
        result = classify_msl_change(
            is_hom=is_hom,
            A_count=tumor_a,
            B_count=tumor_b,
            R_count=tumor_r,
            R2_exists=r2_exists,
        )
        result = override_all_zero_tumor_no_call(
            result,
            tumor_a=tumor_a,
            tumor_b=tumor_b,
            tumor_r=tumor_r,
        )

        from_1 = from_2 = to_1 = to_2 = None
        if result.from_alleles:
            from_1 = map_allele_symbol(result.from_alleles[0], allele_a, allele_b, r_t1, r_t2, is_hom)
            if len(result.from_alleles) > 1:
                from_2 = map_allele_symbol(result.from_alleles[1], allele_a, allele_b, r_t1, r_t2, is_hom)
        if result.to_alleles:
            to_1 = map_allele_symbol(result.to_alleles[0], allele_a, allele_b, r_t1, r_t2, is_hom)
            if len(result.to_alleles) > 1:
                to_2 = map_allele_symbol(result.to_alleles[1], allele_a, allele_b, r_t1, r_t2, is_hom)
        to_1, to_2 = override_hom_mixed_b_r_destinations(
            is_hom=is_hom,
            tumor_a=tumor_a,
            tumor_b=tumor_b,
            tumor_r=tumor_r,
            allele_b=allele_b,
            r_t1=r_t1,
            to_1=to_1,
            to_2=to_2,
        )

        rows.append({
            "patient": patient,
            "locus": locus,
            "p": global_p,
            "f": global_f,
            "obs_blood_A": int(inputs.obs_blood[0]),
            "obs_blood_B": int(inputs.obs_blood[1]),
            "obs_blood_R": int(inputs.obs_blood[2]),
            "obs_tumor_A": int(inputs.obs_tumor[0]),
            "obs_tumor_B": int(inputs.obs_tumor[1]),
            "obs_tumor_R": int(inputs.obs_tumor[2]),
            "exp_tumor_A": float(exp_tumor_a),
            "exp_tumor_B": float(exp_tumor_b),
            "exp_tumor_R": float(exp_tumor_r),
            "allele_a": allele_a,
            "allele_b": np.nan if is_hom else allele_b,
            "tumor_A": tumor_a,
            "tumor_B": tumor_b,
            "tumor_R": tumor_r,
            "eps_mean": float(eps_post.mean_estimate),
            "eps_map": float(eps_post.map_estimate),
            "blood_llr": inputs.blood_llr,
            "is_hom": is_hom,
            "nll": nll,
            "post_new": post_new,
            "post_cn": post_cn,
            "tumor_new": tumor_new,
            "tumor_cn": tumor_cn,
            "R_t1": r_t1,
            "R_t1_freq": r_t1_freq,
            "R_t1_raw": r_t1_raw,
            "R_t2": r_t2,
            "R_t2_freq": r_t2_freq,
            "R_t2_raw": r_t2_raw,
            "R2_exists": r2_exists,
            "msl_case": result.case,
            "num_changes": result.num_changes,
            "ambiguous": result.ambiguous,
            "from_1": from_1,
            "from_2": from_2,
            "to_1": to_1,
            "to_2": to_2,
            "blood_total": int(inputs.obs_blood.sum()),
            "tumor_total": int(inputs.obs_tumor.sum()),
        })

    # Free memory
    del locus_results

    return pd.DataFrame(rows)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print(f"Loading data from {args.data_dir}...")
    fon_path = args.data_dir / CHANNELS_FILE
    geno_path = args.data_dir / "blood_fon_genotype_calls.csv"
    exp_blood_path = args.data_dir / "expected_counts_gc_corrected_blood.csv"
    exp_tumor_path = args.data_dir / "expected_counts_gc_corrected_tumor.csv"

    fon = pd.read_csv(fon_path)
    fon_geno = pd.read_csv(geno_path)
    exp_blood = pd.read_csv(exp_blood_path, index_col=0)
    exp_tumor = pd.read_csv(exp_tumor_path, index_col=0)
    loader = StormLoader(args.data_dir, args.dataset)

    f_grid = np.linspace(0.01, 0.99, 99)                # (0.01, ..., 0.99), 99 points
    p_grid = np.arange(1.8, 4.1 + 0.1 / 2, 0.1)        # (1.8, ..., 4.1), 24 points

    # Determine patient list
    if args.all:
        patients = sorted(fon["patient"].unique())
    else:
        patients = [args.patient]
    patients = patients[args.shard::args.nshards]  # shard for parallelism (with --all)

    for i, patient in enumerate(patients):
        print(f"[{i+1}/{len(patients)}] Processing {patient}...")
        out_path = args.output_dir / f"{patient}_locus_table.csv"

        try:
            df = run_patient(
                patient=patient,
                fon=fon,
                exp_blood=exp_blood,
                exp_tumor=exp_tumor,
                fon_geno=fon_geno,
                loader=loader,
                f_grid=f_grid,
                p_grid=p_grid,
                n_loci=args.num_loci,
                uncapped=args.uncapped,
                aggregation_vote_threshold=args.aggregation_vote_threshold,
            )
        except NoPatientEstimateError as error:
            print(f"\n  {error}", file=sys.stderr)
            return 1

        df.to_csv(out_path, index=False)
        print(f"  Wrote {out_path} ({len(df)} rows)")

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
