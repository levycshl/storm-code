"""Dataset, locus-panel, analysis-threshold and display constants."""

from __future__ import annotations

import numpy as np


# ==============================================================================
# Dataset and locus panel
# ==============================================================================

#: The supplied tables have no dataset prefix.
DATASET = ""
#: panel size and the first AC locus (loci 0-629 are C, 630-1259 AC).
N_LOCI = 1260
FIRST_AC_LOCUS = 630


# ==============================================================================
# Likelihood-ratio thresholds
# ==============================================================================

#: LLR threshold (nats) of the blood-genotype confidence, shift-certainty and (p, f) voting gates.
LLR_THRESHOLD = 13.8
#: LLR threshold (nats) of the blood HET/HOM genotype calls: ln(10^6).
GENOTYPE_LLR_THRESHOLD = float(np.log(1e6))


# ==============================================================================
# Paired test
# ==============================================================================

#: z gate of detection and classification: norm.isf(0.001).
Z_GATE = 3.090232306167813
#: one-sided Fisher budget: a pair is shifted when p <= FISHER_BUDGET / M.
FISHER_BUDGET = 0.1
#: rate test: detected with at least this many Fisher calls.
RATE_TEST_MIN_CALLS = 3
#: pair eligibility: > 20 molecules in blood and biopsy, |blood LLR| > 13.8, blood R < 0.2.
ELIGIBILITY_MIN_MOLECULES = 20
ELIGIBILITY_BLOOD_LLR_NATS = LLR_THRESHOLD
ELIGIBILITY_MAX_BLOOD_R = 0.2
#: heterozygous binomial probability (equal allele share).
HETEROZYGOUS_ALLELE_SHARE = 0.5
#: epsilon fit mask: corrected B below 10% of A+B and corrected B+R below 20% of the total.
EPSILON_MASK_MAX_MINOR_SHARE = 0.1
EPSILON_MASK_MAX_RESIDUAL_SHARE = 0.2


# ==============================================================================
# Model branch
# ==============================================================================

#: largest blood baseline rate (epsilon) of a locus used by the model branch.
MODEL_MAX_BLOOD_EPSILON = 0.2
#: copies of a locus in a diploid genome.
DIPLOID_COPIES = 2


# ==============================================================================
# Classification and dilution limits
# ==============================================================================

#: classification reference Q (z_Q weights 1 - Q_REFERENCE and -Q_REFERENCE).
Q_REFERENCE = 0.38
#: LoD90 level of the detection and classification limits.
LOD_LEVEL = 0.9
#: group-median scaling fits use limits above this ladder floor.
SCALING_FIT_FLOOR = 0.0003
#: Figure S6 requires at least this many simulations with defined Q per group and fraction.
BAND_ALL_MIN_DRAWS = 10


# ==============================================================================
# Display
# ==============================================================================

#: Repeat length (bp) below which a locus counts as short in the exclusion summary.
SHORT_REPEAT_BP = 14
#: length bins with fewer alleles than this are not plotted.
MIN_ALLELES_PER_LENGTH = 50
#: Figure 3a right block: biopsies with at least this many changed alleles.
RIGHT_BLOCK_MIN_ALLELES = 50
#: highest LRRR of the technical-error table (the error-ceiling bin).
TECHNICAL_ERROR_MAX_LRRR = 5
