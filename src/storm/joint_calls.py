"""Combine direct and model-based shift calls."""

from __future__ import annotations

import numpy as np
import pandas as pd

from storm.paper_constants import ELIGIBILITY_MIN_MOLECULES, LLR_THRESHOLD, MODEL_MAX_BLOOD_EPSILON


# ==============================================================================
# Constants
# ==============================================================================

PAIR_KEY = ["biopsy", "locus_id"]
MODEL_SHIFT_LLR_NATS = LLR_THRESHOLD
MODEL_FIT_LLR_NATS = LLR_THRESHOLD
MODEL_MIN_MOLECULES = ELIGIBILITY_MIN_MOLECULES
AMBIGUOUS_SHIFT_COUNT = 2
WITHHELD_STATES = ["withheld_direct_pos_model_zero", "withheld_direct_neg_model_pos", "withheld_model_no_call"]
JOINT_CALL_COLUMNS = ["biopsy", "locus_id", "locus_number", "class", "M", "p_R", "direct_call", "shift_count",
                      "num_changes", "ambiguous", "map_call", "llr_min", "is_hom", "model_positive", "model_no_call",
                      "joint_state", "joint_shift_count"]


# ==============================================================================
# Model fit summary
# ==============================================================================

def biopsy_model_fit_summary(model: pd.DataFrame, annotation: pd.DataFrame) -> pd.DataFrame:
    """Per-biopsy model tumor fraction and ploidy, with the loci that contributed to the fit.

    Parameters
    ----------
    model : pd.DataFrame
        intermediate/locus_model_fit.
    annotation : pd.DataFrame
        base/biopsy_annotation.

    Returns
    -------
    pd.DataFrame
        intermediate/biopsy_model_fit.
    """
    annotation_by_biopsy = annotation.set_index("biopsy")
    assert (model.groupby("biopsy")[["tumor_fraction_f", "ploidy_p"]].nunique() == 1).all().all()
    by_biopsy = model.groupby("biopsy")
    summary = pd.DataFrame({
        "tumor_fraction_f": by_biopsy.tumor_fraction_f.first(), "ploidy_p": by_biopsy.ploidy_p.first(),
        "n_loci_total": by_biopsy.size(),
        "n_loci_contributing": by_biopsy.blood_llr.apply(lambda llr: int((llr.abs() >= MODEL_FIT_LLR_NATS).sum()))})
    summary["molecular_group"] = annotation_by_biopsy.molecular_group.reindex(summary.index)
    summary["pole_variant"] = annotation_by_biopsy.pole_variant.reindex(summary.index)
    return summary.sort_index().reset_index()


# ==============================================================================
# Joint calls
# ==============================================================================

def model_shift_count(model: pd.DataFrame) -> pd.Series:
    """Model shift count per pair: num_changes, with ambiguous heterozygous loci carrying tumor R counted as 2."""
    shift_count = pd.to_numeric(model["num_changes"], errors="coerce").fillna(0).astype(int).copy()
    ambiguous = model["ambiguous"].fillna(False).astype(bool) \
        & (pd.to_numeric(model["state_R"], errors="coerce").fillna(0) > 0)
    shift_count.loc[ambiguous] = AMBIGUOUS_SHIFT_COUNT
    return shift_count


def passes_model_base_gate(model: pd.DataFrame) -> pd.Series:
    """Model branch base pass: coverage > 20 in both samples, |blood LLR| >= 13.8 and blood epsilon < 0.2."""
    return (model.blood_total > MODEL_MIN_MOLECULES) & (model.biopsy_total > MODEL_MIN_MOLECULES) \
        & (model.blood_llr.abs() >= MODEL_SHIFT_LLR_NATS) & (model.eps_blood < MODEL_MAX_BLOOD_EPSILON)


def joint_pair_calls(calls: pd.DataFrame, model: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combine the direct calls on the fixed set with the model calls into joint states, and count exclusions.

    Parameters
    ----------
    calls : pd.DataFrame
        intermediate/paired_test_calls.
    model : pd.DataFrame
        intermediate/locus_model_fit.

    Returns
    -------
    (pd.DataFrame, pd.DataFrame)
        intermediate/joint_pair_calls and figures/text_2_3_joint_exclusions.
    """
    direct = calls[calls.in_fixed_set.astype(bool)].copy()
    direct["direct_call"] = direct.shifted_R.astype(bool)
    model_pass = model[passes_model_base_gate(model)].copy()
    assert model_pass.llr_min.notna().all()
    model_pass["shift_count"] = model_shift_count(model_pass)
    ambiguous_override = model_pass.ambiguous.fillna(False).astype(bool) & model_pass.state_R.gt(0)
    model_pass["model_positive"] = model_pass.shift_count.gt(0) & model_pass.llr_min.ge(MODEL_SHIFT_LLR_NATS)
    model_pass["model_no_call"] = (model_pass.shift_count.gt(0) & ~model_pass.llr_min.ge(MODEL_SHIFT_LLR_NATS)) \
        | (model_pass.num_changes.isna() & ~ambiguous_override)
    model_pass = model_pass[PAIR_KEY + ["shift_count", "num_changes", "ambiguous", "map_call", "llr_min", "is_hom",
                                        "model_positive", "model_no_call"]]
    joint = direct[PAIR_KEY + ["locus_number", "class", "M", "p_R", "direct_call"]].merge(
        model_pass, on=PAIR_KEY, how="inner", validate="one_to_one")
    model_zero = joint.shift_count.eq(0) & ~joint.model_no_call
    joint["joint_state"] = np.select(
        [joint.direct_call & joint.model_positive, ~joint.direct_call & model_zero, joint.model_no_call,
         joint.direct_call & model_zero, ~joint.direct_call & joint.model_positive],
        ["joint_shift", "joint_no_shift", "withheld_model_no_call", "withheld_direct_pos_model_zero",
         "withheld_direct_neg_model_pos"], default="ERROR")
    assert not joint.joint_state.eq("ERROR").any()
    joint["joint_shift_count"] = np.where(joint.joint_state.eq("joint_shift"), joint.shift_count,
                                          np.where(joint.joint_state.eq("joint_no_shift"), 0.0, np.nan))
    joint = joint[JOINT_CALL_COLUMNS].sort_values(PAIR_KEY).reset_index(drop=True)
    return joint, _joint_exclusion_counts(direct, model, joint)


def _joint_exclusion_counts(direct: pd.DataFrame, model: pd.DataFrame, joint: pd.DataFrame) -> pd.DataFrame:
    """Per class: eligible fixed-set pairs, pairs outside the model base gate, joint set size and withheld states."""
    direct_with_model = direct.merge(model, on=PAIR_KEY, how="left", suffixes=("", "_m"), indicator=True)
    assert direct_with_model._merge.eq("both").all()
    direct_with_model["pass_base"] = passes_model_base_gate(direct_with_model)
    rows = []
    for repeat_class in ["C", "AC"]:
        eligible = direct_with_model[direct_with_model["class"] == repeat_class]
        class_joint = joint[joint["class"] == repeat_class]
        model_gap = eligible[~eligible.pass_base]
        state_counts = class_joint.joint_state.value_counts()
        withheld = [int(state_counts.get(state, 0)) for state in WITHHELD_STATES]
        rows.append({
            "class": repeat_class, "eligible_pairs": len(eligible), "model_gap_pairs": len(model_gap),
            "gap_only_eps_blood": int(((model_gap.blood_total > MODEL_MIN_MOLECULES)
                                       & (model_gap.biopsy_total > MODEL_MIN_MOLECULES)
                                       & (model_gap.blood_llr.abs() >= MODEL_SHIFT_LLR_NATS)
                                       & (model_gap.eps_blood >= MODEL_MAX_BLOOD_EPSILON)).sum()),
            "joint_set_pairs": len(class_joint), "joint_shift": int(state_counts.get("joint_shift", 0)),
            "joint_no_shift": int(state_counts.get("joint_no_shift", 0)),
            "withheld_direct_pos_model_zero": withheld[0], "withheld_direct_neg_model_pos": withheld[1],
            "withheld_model_no_call": withheld[2], "withheld_total": sum(withheld),
            "withheld_share": sum(withheld) / len(class_joint)})
    return pd.DataFrame(rows)
