"""Provide copy-aware dilution simulation kernels."""

from __future__ import annotations

from functools import lru_cache
from typing import Iterator

import numpy as np
from scipy.stats import hypergeom

from storm.dilution.constants import DEPTHS, DRAW_DTYPE, LOCI_COUNTS, NESTED_DEPTH_INCREMENTS
from storm.dilution.seeds import R2_STREAM_XOR
from storm.classification import zq_variance_term
from storm.paper_constants import FISHER_BUDGET, Q_REFERENCE, RATE_TEST_MIN_CALLS, Z_GATE


# ==============================================================================
# Inputs to the draw
# ==============================================================================

def molecule_weights(fraction: float, f0: float, copies) -> np.ndarray:
    """
    Physical molecule weights w_i for a target cell fraction.

    Parameters
    ----------
    fraction : float
        Target tumor cell fraction f, 0 <= f <= f0.
    f0 : float
        Native tumor fraction, 0 < f0 <= 1.
    copies : array
        Modeled total copies C_i (nonnegative integers).

    Returns
    -------
    array
        w_i in [0, 1]; raises instead of clipping when undefined.
    """
    c = np.asarray(copies, dtype=float)
    if not (np.isfinite(fraction) and np.isfinite(f0) and 0 <= fraction <= f0 <= 1 and f0 > 0):
        raise ValueError(f"require 0 <= target <= positive native f0 <= 1; got {fraction}, {f0}")
    if not np.isfinite(c).all() or (c < 0).any() or (c != np.floor(c)).any():
        raise ValueError("copy totals must be nonnegative integers")
    den = 2 + (c - 2) * fraction
    if (den <= 0).any():
        raise ValueError("physical interpolation undefined: zero total locus copies (C=0, f=1)")
    out = (fraction / f0) * (2 + (c - 2) * f0) / den
    if ((2 + (c - 2) * f0) <= 0).any():
        raise ValueError("physical interpolation undefined: native locus has zero total copies")
    if ((out < -1e-12) | (out > 1 + 1e-12)).any():
        raise ValueError("physical interpolation weight outside [0,1]")
    return out


def check_diluted_probabilities(pb, pt, pb2, pt2, weights) -> None:
    """Raise when a diluted R / R2 probability leaves [0, 1] or R2 exceeds R (never clip)."""
    for x in (pb, pt, pb2, pt2):
        if not np.isfinite(x).all() or ((x < 0) | (x > 1)).any():
            raise ValueError("counted input probabilities outside [0,1]")
    if (pb2 > pb).any() or (pt2 > pt).any():
        raise ValueError("R2 cannot exceed R in counted inputs")
    t = pb + weights * (pt - pb)
    t2 = pb2 + weights * (pt2 - pb2)
    if ((t < 0) | (t > 1) | (t2 < 0) | (t2 > t)).any():
        raise ValueError("physical mixture violates R2 subset or probability bounds")


@lru_cache(maxsize=4)
def fisher_pvalue_table(depth: int) -> np.ndarray:
    """
    One-sided Fisher p-value for every (x_blood, x_biopsy) count pair at D molecules per arm.

    Parameters
    ----------
    depth : int
        Molecules per arm.

    Returns
    -------
    array (depth + 1, depth + 1)
        Read-only table indexed by (x_blood, x_biopsy).
    """
    xb, xt = np.indices((depth + 1, depth + 1))
    tab = hypergeom.sf(xt - 1, 2 * depth, xb + xt, depth)
    tab.setflags(write=False)
    return tab


# ==============================================================================
# Independent-cell kernel
# ==============================================================================

def simulate_cell_chunk(seed: int, draws: int, n_loci: int, depth: int, pb, pt, pb2, pt2, weights,
                        fisher_table: np.ndarray):
    """
    Simulate one 500-draw stream of an independent cell.

    Parameters
    ----------
    seed : int
        Stream seed (`chunk_seed(cell seed, chunk)`).
    draws, n_loci, depth : int
        Draws in the stream, loci per draw and molecules per arm.
    pb, pt, pb2, pt2 : arrays
        Native R / R2 fractions of the biopsy's panel loci.
    weights : array
        Molecule weights w_i.
    fisher_table : array
        `fisher_pvalue_table(depth)`.

    Returns
    -------
    tuple of arrays
        (z, K, z2, K2, Q, Q_defined, z_Q, SE_Q), one value per draw.
    """
    M = len(pb)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, M, size=(draws, n_loci))
    b_p = pb[idx]
    t_p = b_p + weights[idx] * (pt[idx] - b_p)
    xb = rng.binomial(depth, b_p)
    xt = rng.binomial(depth, t_p)
    K = (fisher_table[xb, xt] <= FISHER_BUDGET / n_loci).sum(axis=1)
    diff = (xt - xb) / depth
    pp = (xt + xb) / (2 * depth)
    z = diff.sum(axis=1) / np.sqrt(np.maximum((4 * pp * (1 - pp) / (2 * depth - 1)).sum(axis=1), 1e-300))
    rng2 = np.random.default_rng(seed ^ R2_STREAM_XOR)
    b2 = pb2[idx]
    t2 = b2 + weights[idx] * (pt2[idx] - b2)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho_b = np.where(b_p > 0, np.minimum(b2 / b_p, 1), 0)
        rho_t = np.where(t_p > 0, np.minimum(t2 / t_p, 1), 0)
    xb2 = rng2.binomial(xb, rho_b)
    xt2 = rng2.binomial(xt, rho_t)
    K2 = (fisher_table[xb2, xt2] <= FISHER_BUDGET / n_loci).sum(axis=1)
    diff2 = (xt2 - xb2) / depth
    pp2 = (xt2 + xb2) / (2 * depth)
    z2 = diff2.sum(axis=1) / np.sqrt(np.maximum((4 * pp2 * (1 - pp2) / (2 * depth - 1)).sum(axis=1), 1e-300))
    # exact integer excess totals, so Q is undefined (not ~0) when the R excess cancels exactly
    den_counts = np.sum(xt.astype(np.int64) - xb, axis=1, dtype=np.int64)
    num_counts = np.sum(xt2.astype(np.int64) - xb2, axis=1, dtype=np.int64)
    den, num, ok = den_counts / depth, num_counts / depth, den_counts > 0
    Q = np.where(ok, num / np.where(ok, den, 1), np.nan)
    vp = zq_variance_term((xt2 + xb2) / (2 * depth), ((xt - xt2) + (xb - xb2)) / (2 * depth))
    var_q = (4 * vp / (2 * depth - 1)).sum(axis=1)
    zq = (num - Q_REFERENCE * den) / np.sqrt(np.maximum(var_q, 1e-300))
    se_q = np.where(ok, np.sqrt(var_q) / np.where(ok, den, 1), np.nan)
    return z, K, z2, K2, Q, ok, zq, se_q


# ==============================================================================
# Nested kernel
# ==============================================================================

def _sample_cumulative_counts(seed, draws, pb, pt, pb2, pt2, weights, *, max_loci, loci_by_depth):
    """Yield (depth, (xb, xt, xb2, xt2)) cumulative counts over the nested depth increments."""
    if max_loci not in LOCI_COUNTS or draws <= 0:
        raise ValueError("positive draws and a grid locus count required")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pb), size=(draws, max_loci))
    bp = pb[idx]
    tp = bp + weights[idx] * (pt[idx] - bp)
    b2p = pb2[idx]
    t2p = b2p + weights[idx] * (pt2[idx] - b2p)
    with np.errstate(divide="ignore", invalid="ignore"):
        rb = np.where(bp > 0, np.minimum(b2p / bp, 1), 0)
        rt = np.where(tp > 0, np.minimum(t2p / tp, 1), 0)
    xb = xt = xb2 = xt2 = None
    depth = 0
    for delta in NESTED_DEPTH_INCREMENTS:
        target = loci_by_depth.get(depth + delta, 0)
        if target <= 0:
            break
        if target > idx.shape[1]:
            raise ValueError("active slot count cannot increase with depth")
        bp = bp[:, :target]; tp = tp[:, :target]
        rb = rb[:, :target]; rt = rt[:, :target]
        if xb is not None:
            xb = xb[:, :target]; xt = xt[:, :target]
            xb2 = xb2[:, :target]; xt2 = xt2[:, :target]
        idx = idx[:, :target]
        br = rng.binomial(delta, bp).astype(np.int16)
        tr = rng.binomial(delta, tp).astype(np.int16)
        br2 = rng.binomial(br, rb).astype(np.int16)
        tr2 = rng.binomial(tr, rt).astype(np.int16)
        if xb is None:
            xb, xt, xb2, xt2 = br, tr, br2, tr2
        else:
            xb += br; xt += tr; xb2 += br2; xt2 += tr2
        depth += delta
        yield depth, (xb, xt, xb2, xt2)


def simulate_nested_chunk(seed: int, draws: int, pb, pt, pb2, pt2, weights, settings, emit=None) -> Iterator:
    """
    Simulate one 500-draw stream of a nested parent.

    Parameters
    ----------
    seed : int
        Stream seed (`chunk_seed(parent seed, chunk)`).
    draws : int
        Draws in the stream.
    pb, pt, pb2, pt2, weights : arrays
        As in `simulate_cell_chunk`.
    settings : set of (n_loci, depth)
        The parent's active settings; they fix the sampling.
    emit : set of (n_loci, depth), optional
        Settings to return (default all); the draws are unchanged.

    Yields
    ------
    ((int, int), tuple of arrays)
        (n_loci, depth) and the per-draw arrays (z, K, z2, K2, Q, Q_defined, z_Q, SE_Q) of that setting.
    """
    wanted = set(settings)
    if not wanted or any(n not in LOCI_COUNTS or d not in DEPTHS for n, d in wanted):
        raise ValueError("settings must be a nonempty subset of the 24-setting grid")
    loci_by_depth, running = {}, 0
    for d in reversed(DEPTHS):
        running = max([running] + [n for n, dd in wanted if dd == d])
        loci_by_depth[d] = running
    for depth, counts in _sample_cumulative_counts(seed, draws, pb, pt, pb2, pt2, weights,
                                                   max_loci=loci_by_depth[DEPTHS[0]],
                                                   loci_by_depth=loci_by_depth):
        active = [n for n in LOCI_COUNTS if (n, depth) in wanted and (emit is None or (n, depth) in emit)]
        if not active:
            continue
        xb, xt, xb2, xt2 = counts
        tab = fisher_pvalue_table(depth)
        tails = tab[xb, xt]
        tails2 = tab[xb2, xt2]
        diff = xt.astype(np.int32) - xb
        diff2 = xt2.astype(np.int32) - xb2
        pp = (xt.astype(float) + xb) / (2 * depth)
        pp2 = (xt2.astype(float) + xb2) / (2 * depth)
        p1 = ((xt.astype(float) - xt2) + (xb.astype(float) - xb2)) / (2 * depth)
        vq = zq_variance_term(pp2, p1)
        cden = np.cumsum(diff, axis=1, dtype=np.int64)
        cnum = np.cumsum(diff2, axis=1, dtype=np.int64)
        cv = np.cumsum(4 * pp * (1 - pp) / (2 * depth - 1), axis=1)
        cv2 = np.cumsum(4 * pp2 * (1 - pp2) / (2 * depth - 1), axis=1)
        cvq = np.cumsum(4 * vq / (2 * depth - 1), axis=1)
        for n in active:
            j = n - 1
            den = cden[:, j] / depth
            num = cnum[:, j] / depth
            ok = cden[:, j] > 0
            q = np.where(ok, num / np.where(ok, den, 1), np.nan)
            z = den / np.sqrt(np.maximum(cv[:, j], 1e-300))
            z2 = num / np.sqrt(np.maximum(cv2[:, j], 1e-300))
            k = (tails[:, :n] <= FISHER_BUDGET / n).sum(axis=1)
            k2 = (tails2[:, :n] <= FISHER_BUDGET / n).sum(axis=1)
            zq = (num - Q_REFERENCE * den) / np.sqrt(np.maximum(cvq[:, j], 1e-300))
            seq = np.where(ok, np.sqrt(cvq[:, j]) / np.where(ok, den, 1), np.nan)
            yield (n, depth), (z, k, z2, k2, q, ok, zq, seq)


# ==============================================================================
# Per-draw records and cell summaries
# ==============================================================================

def draws_to_records(arrays) -> np.ndarray:
    """Pack the eight per-draw arrays into a `DRAW_DTYPE` record array."""
    z, k, z2, k2, q, ok, zq, seq = arrays
    out = np.empty(len(z), dtype=DRAW_DTYPE)
    out["z"], out["k"], out["z2"], out["k2"] = z, k, z2, k2
    out["q"], out["zq"], out["seq"] = q, zq, seq
    return out


def summarize_cell_draws(records: np.ndarray) -> dict:
    """
    All-draw shares and medians of one cell.

    Parameters
    ----------
    records : array of `DRAW_DTYPE`
        Every draw of the cell (all segments).

    Returns
    -------
    dict
        n_draws, detection / classification shares (denominator: all draws), Q quantiles,
        z_sum median, median z_Q and SE(Q) among sum-detected draws.
    """
    n = len(records)
    z, k, z2, k2, q, zq, seq = (records[f] for f in ("z", "k", "z2", "k2", "q", "zq", "seq"))
    ok = np.isfinite(q)
    s = z > Z_GATE
    r = k >= RATE_TEST_MIN_CALLS
    h = s & (zq > Z_GATE)
    m = s & (zq < -Z_GATE)
    named = int((s & ok & (q > Q_REFERENCE)).sum())
    # p_name with z and Q compared in float32 (written as the p_name column of dilution_grid)
    named32 = int(((z.astype(np.float32) > Z_GATE) & ok & (q.astype(np.float32) > Q_REFERENCE)).sum())
    quant = np.quantile(q[ok], [.5, .05, .95]) if ok.any() else [np.nan] * 3
    sv = s & np.isfinite(seq)
    return dict(
        n_draws=n,
        p_sum_detect=int(s.sum()) / n, p_count_detect=int(r.sum()) / n, p_detected_or=int((s | r).sum()) / n,
        p_rate_only=int((r & ~s).sum()) / n, p_both_detected=int((s & r).sum()) / n,
        p_sum_only=int((s & ~r).sum()) / n,
        p_sum_detect_r2=int((z2 > Z_GATE).sum()) / n, p_count_detect_r2=int((k2 >= RATE_TEST_MIN_CALLS).sum()) / n,
        share_q_defined=int(ok.sum()) / n,
        q_median=float(quant[0]), q_p05=float(quant[1]), q_p95=float(quant[2]),
        p_name=named / n, p_name_float32=named32 / n,
        z_sum_median=float(np.median(z)),
        p_classified_msih=int(h.sum()) / n, p_classified_mss=int(m.sum()) / n,
        p_unclassified=int((s & ~(h | m)).sum()) / n, p_unclassified_or=int(((s | r) & ~(h | m)).sum()) / n,
        z_q_median_detected=float(np.median(zq[s])) if s.any() else np.nan,
        se_q_median_detected=float(np.median(seq[sv])) if sv.any() else np.nan,
    )
