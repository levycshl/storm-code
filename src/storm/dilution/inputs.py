"""Load dilution-engine inputs from an analysis directory."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from storm.dilution.constants import KEPT_JOINT_STATES


# ==============================================================================
# Per-biopsy simulation profile
# ==============================================================================

@dataclass
class BiopsyProfile:
    """Native endpoints of one biopsy's panel loci (sorted by locus_id)."""
    biopsy: str
    f0: float                 # native tumor fraction
    loci: np.ndarray          # locus ids
    copies: np.ndarray        # modeled total copies C_i = state_A + state_B + state_R
    pb: np.ndarray            # blood R fraction
    pt: np.ndarray            # biopsy R fraction
    pb2: np.ndarray           # blood R2 fraction
    pt2: np.ndarray           # biopsy R2 fraction


class DilutionInputs:
    """
    Engine input tables of a run directory.

    Parameters
    ----------
    run : path
        Run directory.
    fractions : path, optional
        (biopsy, tf_estimate) table overriding the run's estimates.
    """

    def __init__(self, run, fractions=None):
        run = Path(run)
        inter = run / "intermediate"
        fractions_path = Path(fractions) if fractions else inter / "tumor_fraction_estimates.csv"
        self.fractions = pd.read_csv(fractions_path, usecols=["biopsy", "tf_estimate"])
        self.counts = pd.read_csv(inter / "paired_test_calls.csv.gz",
                                  usecols=["biopsy", "locus_id", "class", "n_blood", "n_biopsy",
                                           "x_blood", "x_biopsy", "x2_blood", "x2_biopsy"])
        self.panel = pd.read_csv(inter / "dilution_panel_loci.csv")
        self.joint = pd.read_csv(inter / "joint_pair_calls.csv.gz", usecols=["biopsy", "locus_id", "joint_state"])
        self.states = pd.read_csv(inter / "locus_model_fit.csv.gz",
                                  usecols=["biopsy", "locus_id", "state_A", "state_B", "state_R"])
        for name, frame, keys in [("fractions", self.fractions, ["biopsy"]),
                                  ("counts", self.counts, ["biopsy", "locus_id"]),
                                  ("panel", self.panel, ["biopsy", "locus_id"]),
                                  ("joint", self.joint, ["biopsy", "locus_id"]),
                                  ("states", self.states, ["biopsy", "locus_id"])]:
            if frame.duplicated(keys).any():
                raise ValueError(f"duplicate {name} keys")
        self.members = pd.read_csv(inter / "dilution_grid_members.csv")
        self._profiles: dict[str, BiopsyProfile] = {}

    def native_fraction(self, biopsy: str) -> float:
        """Native tumor fraction f0 of `biopsy`."""
        return self.biopsy_profile(biopsy).f0

    def biopsy_profile(self, biopsy: str) -> BiopsyProfile:
        """Cached simulation profile of `biopsy`."""
        if biopsy not in self._profiles:
            self._profiles[biopsy] = self._build_profile(biopsy)
        return self._profiles[biopsy]

    def _build_profile(self, biopsy: str) -> BiopsyProfile:
        """Join panel x joint state x counts x copy states, failing on any inconsistency."""
        fr = self.fractions.loc[self.fractions.biopsy.eq(biopsy), "tf_estimate"]
        if len(fr) != 1 or not np.isfinite(fr.iloc[0]) or not 0 < float(fr.iloc[0]) <= 1:
            raise ValueError(f"missing unique native fraction in (0,1] for {biopsy}")
        p = self.panel[self.panel.biopsy.eq(biopsy)].copy()
        if p.empty:
            raise ValueError(f"empty explicit panel for {biopsy}")
        p = p.merge(self.joint, on=["biopsy", "locus_id"], validate="1:1", how="left", suffixes=("_panel", ""))
        if "joint_state_panel" in p and not p.joint_state_panel.eq(p.joint_state).all():
            raise ValueError(f"panel and joint table disagree for {biopsy}")
        if not p.joint_state.isin(KEPT_JOINT_STATES).all():
            raise ValueError(f"explicit panel includes non-kept or missing joint state for {biopsy}")
        p = p.merge(self.counts[self.counts.biopsy.eq(biopsy)], on=["biopsy", "locus_id"], validate="1:1", how="left")
        p = p.merge(self.states[self.states.biopsy.eq(biopsy)], on=["biopsy", "locus_id"], validate="1:1", how="left")
        if p.isna().any().any() or not p["class"].eq("C").all():
            raise ValueError(f"missing count/state or non-C locus in panel for {biopsy}")
        cols = ["n_blood", "n_biopsy", "x_blood", "x_biopsy", "x2_blood", "x2_biopsy"]
        a = p[cols].to_numpy(float)
        if not np.isfinite(a).all() or (a != np.floor(a)).any() or (a < 0).any():
            raise ValueError("counts must be nonnegative finite integers")
        if ((p.n_blood <= 0).any() or (p.n_biopsy <= 0).any() or (p.x2_blood > p.x_blood).any()
                or (p.x2_biopsy > p.x_biopsy).any() or (p.x_blood > p.n_blood).any()
                or (p.x_biopsy > p.n_biopsy).any()):
            raise ValueError("invalid R/R2 counted hierarchy")
        p = p.sort_values("locus_id").reset_index(drop=True)
        return BiopsyProfile(
            biopsy=biopsy, f0=float(fr.iloc[0]), loci=p.locus_id.to_numpy(int),
            copies=p[["state_A", "state_B", "state_R"]].sum(axis=1).to_numpy(int),
            pb=(p.x_blood / p.n_blood).to_numpy(float), pt=(p.x_biopsy / p.n_biopsy).to_numpy(float),
            pb2=(p.x2_blood / p.n_blood).to_numpy(float), pt2=(p.x2_biopsy / p.n_biopsy).to_numpy(float))
