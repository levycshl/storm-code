"""Blood and tumor copy states and the ploidy-based prior over blood-tumor state pairs."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from itertools import product

import numpy as np

MAX_COPIES_PER_CHANNEL = 6
MAX_TOTAL_COPIES = 6


@dataclass
class BtStateSpace:
    """Blood-tumor copy-state pairs with their log prior.

    Attributes
    ----------
    states : np.ndarray
        Shape (C, 2, 3); ``states[i, 0]`` is the blood and ``states[i, 1]`` the tumor copy state
        (A1, A2, R) of pair i.
    log_prior : np.ndarray
        Shape (C,) log prior of each pair.
    """
    states: np.ndarray
    log_prior: np.ndarray


def default_blood_states() -> np.ndarray:
    """The two blood copy states, het (1, 1, 0) and hom (2, 0, 0), as a (2, 3) array."""
    return np.array([
        [1, 1, 0],  # het
        [2, 0, 0],  # hom
    ], dtype=int)


def enumerate_tumor_copy_states(
    max_copies_per_channel: int,
    max_total_copies: int,
) -> np.ndarray:
    """Enumerate tumor copy states (A1, A2, R) under per-channel and total copy limits.

    Parameters
    ----------
    max_copies_per_channel : int
        Maximum copies in any one channel (inclusive).
    max_total_copies : int
        Maximum total copies A1 + A2 + R.

    Returns
    -------
    np.ndarray
        Shape (T, 3) array of the valid tumor copy states.
    """
    values = range(0, max_copies_per_channel + 1)
    valid_states = []

    for a1, a2, r in product(values, repeat=3):
        total = a1 + a2 + r
        if total <= max_total_copies:
            valid_states.append((a1, a2, r))

    return np.asarray(valid_states, dtype=int)


def summarize_ploidy_change(
    blood_states: np.ndarray,
    tumor_states: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Ploidy change and number of new alleles of each (blood, tumor) state pair.

    Parameters
    ----------
    blood_states : np.ndarray
        Shape (N, 3) blood copy states.
    tumor_states : np.ndarray
        Shape (N, 3) tumor copy states.

    Returns
    -------
    total_ploidy_change : np.ndarray
        Shape (N,) copies lost or gained on the germline channels plus new copies.
    new_alleles : np.ndarray
        Shape (N,) number of channels that gained copies from zero.
    """
    bs = np.asarray(blood_states, dtype=int)
    ts = np.asarray(tumor_states, dtype=int)

    # positions that were 0 in blood and >0 in tumor
    ts_new_mask = (bs == 0) & (ts > 0)
    ts_new = np.where(ts_new_mask, ts, 0)

    # total new tumor copies and number of positions with any new copies
    new_copies = np.sum(ts_new, axis=1)
    new_sites = np.sum(ts_new > 0, axis=1)

    # germline ploidy shifts on the first two channels only
    delta = ts - bs
    gp_shift = np.where(bs[:, :2] > 0, delta[:, :2], 0)

    gp_minus = np.sum(np.where(gp_shift < 0, gp_shift, 0), axis=1)
    gp_plus = np.sum(np.where(gp_shift > 0, gp_shift, 0), axis=1)

    total_ploidy_change = np.abs(gp_minus + new_copies) + gp_plus
    new_alleles = np.minimum(new_sites, new_copies)

    return total_ploidy_change.astype(int), new_alleles.astype(int)


def compute_ploidy_based_log_prior(
    bt_states: np.ndarray,
    one_blood_prob: float = 0.1,
    ploidy_shift_prob: float = 0.1,
    new_allele_prob: float = 0.1,
) -> np.ndarray:
    """Log prior of each blood-tumor state pair.

    ``log_prior = (2 - sum(blood)) * log(one_blood_prob) + total_ploidy_change * log(ploidy_shift_prob)
    + new_alleles * log(new_allele_prob) - log(number of pairs sharing these three values)``.

    Parameters
    ----------
    bt_states : np.ndarray
        Shape (C, 2, 3) blood and tumor copy states of each pair.
    one_blood_prob : float
        Penalty per missing blood copy.
    ploidy_shift_prob : float
        Penalty per unit of ploidy change.
    new_allele_prob : float
        Penalty per new allele.

    Returns
    -------
    np.ndarray
        Shape (C,) log prior.
    """
    bt = np.asarray(bt_states, dtype=int)

    blood = bt[:, 0, :]  # (C, 3)
    tumor = bt[:, 1, :]  # (C, 3)

    total_ploidy_change, new_alleles = summarize_ploidy_change(blood, tumor)
    blood_ploidy_diff = 2 - np.sum(blood, axis=1)

    # group by (blood_ploidy_diff, total_ploidy_change, new_alleles)
    keys = np.vstack([blood_ploidy_diff, total_ploidy_change, new_alleles]).T

    _, inverse, counts = np.unique(
        keys, axis=0, return_inverse=True, return_counts=True
    )
    state_counts = counts[inverse].astype(float)

    log_one_blood = math.log(one_blood_prob)
    log_ploidy_shift = math.log(ploidy_shift_prob)
    log_new_allele = math.log(new_allele_prob)

    raw_log_prior = (
        blood_ploidy_diff * log_one_blood
        + total_ploidy_change * log_ploidy_shift
        + new_alleles * log_new_allele
    )

    log_prior = raw_log_prior - np.log(state_counts)
    return log_prior


@functools.lru_cache(maxsize=1)
def build_bt_state_space() -> BtStateSpace:
    """All blood-tumor copy-state pairs with their ploidy-based log prior.

    Returns
    -------
    BtStateSpace
        Every blood state paired with every tumor state of at most ``MAX_COPIES_PER_CHANNEL`` copies
        per channel and ``MAX_TOTAL_COPIES`` in total.
    """
    blood = default_blood_states()
    tumor = enumerate_tumor_copy_states(MAX_COPIES_PER_CHANNEL, MAX_TOTAL_COPIES)

    states = np.empty((blood.shape[0] * tumor.shape[0], 2, 3), dtype=int)
    idx = 0
    for blood_state in blood:
        for tumor_state in tumor:
            states[idx, 0, :] = blood_state
            states[idx, 1, :] = tumor_state
            idx += 1

    return BtStateSpace(states=states, log_prior=compute_ploidy_based_log_prior(states))
