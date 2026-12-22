"""Define dilution-grid settings and record layouts."""

from __future__ import annotations

import numpy as np

from storm.tumor_fraction import MEMBERSHIP_STATUS as MEMBERSHIP_STATUS


# ==============================================================================
# Grid design
# ==============================================================================

CHUNK_DRAWS = 500             # draws per independent RNG stream
LADDER = (0.0, 0.001, 0.002, 0.003, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03,
          0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5)
LOCI_COUNTS = (100, 200, 400, 600, 1000, 2000)
DEPTHS = (50, 100, 300, 1000)
PANEL_SETTINGS = tuple((n, d) for n in LOCI_COUNTS for d in DEPTHS)
REFERENCE_SETTING = (600, 300)
NESTED_DEPTH_INCREMENTS = (50, 50, 200, 700)   # cumulative depths 50, 100, 300, 1000
DENSE_COUNTS = (50, 60, 70, 80, 90, 100, 125, 150, 175, 200, 250, 300, 350, 400, 500, 600, 700, 800, 900, 1000,
                1250, 1500, 1750, 2000)   # loci counts and depths of the dense cells
DENSE_SETTINGS = tuple((n, d) for n in DENSE_COUNTS for d in DENSE_COUNTS)

DRAWS_FULL = 157500           # every f = 0 cell and every 600 x 300 cell of the grid
DRAWS_POSITIVE = 70000        # the other positive-fraction cells of the grid
DRAWS_DENSE = 20000           # every dense cell

ZQ_BAND_MIN_DRAWS = 10        # a pooled z_Q band row needs at least this many draws


# ==============================================================================
# Records and labels
# ==============================================================================

DRAW_DTYPE = np.dtype([("z", "<f8"), ("k", "<i2"), ("z2", "<f8"), ("k2", "<i2"),
                       ("q", "<f8"), ("zq", "<f8"), ("seq", "<f8")])

KEPT_JOINT_STATES = ("joint_shift", "joint_no_shift")
