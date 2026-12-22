"""Derive deterministic seeds for dilution simulations."""

from __future__ import annotations

import hashlib


# ==============================================================================
# Constants
# ==============================================================================

CHUNK_STRIDE = 0x9E3779B97F4A7C15
R2_STREAM_XOR = 0x5EED2
SEED_TAG = "storm-dilution"


# ==============================================================================
# Seeds
# ==============================================================================

def cell_seed(base_seed: int, *key) -> int:
    """
    Seed of a cell or nested parent.

    Parameters
    ----------
    base_seed : int
        Base seed of the grid.
    *key
        Values identifying the cell or parent (written with str()).

    Returns
    -------
    int
        Unsigned 64-bit seed: the first 8 bytes (big endian) of SHA-256 of "storm-dilution|<base seed>|<key>|...".
    """
    s = SEED_TAG + "|" + "|".join([str(int(base_seed))] + [str(k) for k in key])
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")


def chunk_seed(seed: int, chunk: int) -> int:
    """Seed of 500-draw stream `chunk` of a cell or nested parent."""
    return (seed + chunk * CHUNK_STRIDE) % (1 << 64)
