"""Statistical helpers."""

from __future__ import annotations

import numpy as np


def effective_number(weights) -> float:
    """Return the exponential Shannon entropy of nonnegative weights."""
    weights = np.asarray(weights, dtype=float)
    weights = weights[weights > 0]
    if len(weights) == 0:
        return 0.0
    probabilities = weights / weights.sum()
    return float(np.exp(-np.sum(probabilities * np.log(probabilities))))


def compute_locus_diversity(germline_counts):
    """Compute the Hill diversity of the germline counts at each locus.

    Parameters
    ----------
    germline_counts : pd.DataFrame
        Rows are locus_id, columns are allele lengths, values are counts

    Returns
    -------
    pd.Series
        Hill number indexed by locus_id
    """
    return germline_counts.apply(effective_number, axis=1)


def effective_states(ldist_counter: dict, allele_set: set) -> float:
    """Return the effective number of non-germline allele states.

    Parameters
    ----------
    ldist_counter : dict or Counter
        A dictionary mapping allele lengths to counts.
    allele_set : set
        Set of germline allele lengths to exclude from the calculation.

    Returns
    -------
    float
        Effective number of states (Hill number, exp of Shannon entropy).
        Returns 0.0 if no non-germline alleles are present.
    """
    return effective_number([value for allele, value in ldist_counter.items() if allele not in allele_set])
