"""Classify microsatellite length shifts and map their allele destinations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

# ==============================================================================
# Result dataclass
# ==============================================================================

@dataclass(frozen=True)
class MSLChangeResult:
    """
    Result of MSL change classification.

    Attributes
    ----------
    num_changes : int or None
        Number of allele changes (0, 1, or 2). None if ambiguous.
    ambiguous : bool
        True when the copy state does not resolve an allele shift.
    from_alleles : tuple[str, str]
        What the two original alleles were: ('A', 'A') for HOM, ('A', 'B') for HET.
    to_alleles : tuple[str, str] or None
        What each original allele became. None if ambiguous.
    case : str
        Classification case identifier (H1-H6 for HOM, E1-E9 for HET).
    """
    num_changes: Optional[int]
    ambiguous: bool
    from_alleles: Tuple[str, str]
    to_alleles: Optional[Tuple[str, str]]
    case: str


# ==============================================================================
# Classification tables
# ==============================================================================

_HOM_TABLE = {
    # H1: No new alleles (B=0, R=0)
    (True, False, False):         ('H1', ('A', 'A')),
    (False, False, False):        ('H1', ('lost', 'lost')),
    # H2: A present, R present (B irrelevant)
    (True, True, True):           ('H2', ('A', 'R1')),
    # H5: A present, B appeared, no R
    (True, True, False):          ('H5', ('A', 'B')),
    # H3: A gone, R present, R2 not distinct
    (False, True, True, False):   ('H3', ('R1', 'R1')),
    # H4: A gone, R present, R2 distinct
    (False, True, True, True):    ('H4', ('R1', 'R2')),
    # H6: A gone, B appeared, no R
    (False, True, False):         ('H6', ('B', 'B')),
}

_HET_TABLE = {
    (True, True, False):         ('E1', 0, False, ('A', 'B')),
    (True, True, True):          ('E2', None, True, None),
    (True, False, False):        ('E3', 0, False, ('A', 'lost')),
    (True, False, True):         ('E4', 1, False, ('A', 'R1')),
    (False, True, False):        ('E5', 0, False, ('lost', 'B')),
    (False, True, True):         ('E6', 1, False, ('R1', 'B')),
    (False, False, False):       ('E7', 0, False, ('lost', 'lost')),
    (False, False, True, False): ('E8', 2, False, ('R1', 'R1')),
    (False, False, True, True):  ('E9', 2, True, None),
}


# ==============================================================================
# Main entry point
# ==============================================================================

def classify_msl_change(
    is_hom: bool,
    A_count: int,
    B_count: int,
    R_count: int,
    R2_exists: bool,
) -> MSLChangeResult:
    """
    Determine MSL change inference from observed counts.

    Parameters
    ----------
    is_hom : bool
        True if blood genotype is homozygous (A, A).
    A_count : int
        Tumor copies of germline allele A.
    B_count : int
        Tumor copies of germline allele B.
    R_count : int
        Tumor copies of non-germline alleles.
    R2_exists : bool
        True if a second distinct R allele exists.

    Returns
    -------
    MSLChangeResult
        Classification result.
    """
    if is_hom:
        return _classify_hom(A_count, B_count, R_count, R2_exists)
    else:
        return _classify_het(A_count, B_count, R_count, R2_exists)


# ==============================================================================
# HOM classification
# ==============================================================================

def _classify_hom(A_count: int, B_count: int, R_count: int, R2_exists: bool) -> MSLChangeResult:
    """Classify MSL change for homozygous locus."""
    A_present = A_count > 0
    B_present = B_count > 0
    R_present = R_count > 0
    new_allele = B_present or R_present

    if not A_present and R_present:
        key = (A_present, new_allele, R_present, R2_exists)
    else:
        key = (A_present, new_allele, R_present)

    case, to_alleles = _HOM_TABLE[key]

    if A_present:
        num_changes = int(B_present) + int(R_present)
    else:
        num_changes = min(B_count + R_count, 2)

    return MSLChangeResult(
        num_changes=num_changes,
        ambiguous=False,
        from_alleles=('A', 'A'),
        to_alleles=to_alleles,
        case=case,
    )


# ==============================================================================
# HET classification
# ==============================================================================

def _classify_het(
    A_count: int,
    B_count: int,
    R_count: int,
    R2_exists: bool,
) -> MSLChangeResult:
    """Classify MSL change for heterozygous locus."""
    A_present = A_count > 0
    B_present = B_count > 0
    R_present = R_count > 0

    if not A_present and not B_present and R_present:
        key = (A_present, B_present, R_present, R2_exists)
    else:
        key = (A_present, B_present, R_present)

    case, num_changes, ambiguous, to_alleles = _HET_TABLE[key]

    if not A_present and not B_present and R_present:
        num_changes = min(R_count, 2)

    return MSLChangeResult(
        num_changes=num_changes,
        ambiguous=ambiguous,
        from_alleles=('A', 'B'),
        to_alleles=to_alleles,
        case=case,
    )


# ==============================================================================
# Allele-shift mapping helpers (from/to allele lengths)
# ==============================================================================

def get_top_r_alleles(ldist_counter, raw_counter, avoid_set, n: int = 2):
    """Top-n remainder alleles (by ldist frequency), excluding avoid_set.

    Returns a list of (allele_length, ldist_freq, raw_count), padded with
    (None, 0.0, 0) to length n.
    """
    out = []
    for allele, freq in ldist_counter.most_common():
        if allele in avoid_set:
            continue
        raw = raw_counter.get(allele, 0)
        out.append((allele, float(freq), int(raw)))
        if len(out) == n:
            break
    while len(out) < n:
        out.append((None, 0.0, 0))
    return out


def override_all_zero_tumor_no_call(result: MSLChangeResult, *, tumor_a, tumor_b, tumor_r):
    """All-zero tumor copy state -> ambiguous no-call (no destination)."""
    if tumor_a == 0 and tumor_b == 0 and tumor_r == 0:
        return MSLChangeResult(
            num_changes=0, ambiguous=True, from_alleles=result.from_alleles,
            to_alleles=None, case=result.case,
        )
    return result


def override_hom_mixed_b_r_destinations(*, is_hom, tumor_a, tumor_b, tumor_r,
                                        allele_b, r_t1, to_1, to_2):
    """HOM with mixed B and R destinations -> (allele_b, r_t1)."""
    if is_hom and tumor_a == 0 and tumor_b > 0 and tumor_r > 0:
        return allele_b, r_t1
    return to_1, to_2


def map_allele_symbol(symbol, allele_a, allele_b, r_t1, r_t2, is_hom):
    """Map a classification symbol (A/B/R1/R2/lost) to an allele length."""
    mapping = {
        "A": allele_a,
        "B": allele_b if not is_hom else r_t1,
        "R1": r_t1,
        "R2": r_t2,
        "lost": None,
    }
    return mapping.get(symbol)
