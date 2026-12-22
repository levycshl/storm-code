"""Regression checks for the analysis and paper figures."""

import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import pandas as pd

from storm.base_tables import biopsy_annotation, locus_panel_table
from storm.blood_tables import blood_r_histogram, blood_r_per_allele
from storm.classification import q_figure_tables
from storm.dilution.limits import NO_LIMIT_AT_CEILING, NO_LIMIT_ON_LADDER, merge_dense_limits
from storm.direct_test import informative_loci
from storm.direct_test_summaries import fixed_set_length_bins
from storm.format import StormLoader
from storm.gc_correction import make_counts_and_observability_matrices
from storm.io import CHANNELS_FILE, PANEL_FILE, count_files
from storm.paper_constants import DATASET, FIRST_AC_LOCUS, N_LOCI


ROOT = Path(__file__).resolve().parents[1]


class ReproductionTests(TestCase):
    def test_count_table_names(self):
        for name in (*count_files(DATASET), PANEL_FILE, CHANNELS_FILE):
            with self.subTest(name=name):
                self.assertTrue((ROOT / "data" / name).is_file())
        self.assertEqual(count_files("demo"), ("demo_counts.tsv", "demo_corrected.tsv",
                                              "demo_ms_length_count_adjustments_per_sample.tsv"))

    def test_biopsy_order_and_coverage_come_from_counts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = count_files()
            header = "loc_index\tP_2_blood\tP_2_tumor\tP_1_blood\tP_1_tumor\n"
            (root / files.counts).write_text(header + "0\t6,10;7,4\t6,9\tNone\t6,3\n")
            (root / files.corrected).write_text(header + "0\t6,0.7;7,0.3\t6,1\tNone\t6,1\n")
            (root / PANEL_FILE).write_text("loc_index\ttype\n0\tC\n")
            (root / "cohort_annotation.tsv").write_text("biopsy\tloss\nP_1\tnd\nP_2\tnd\n")
            (root / files.factors).write_text(
                "patient_id\tsample_type\tMSL\tmono_norm\tdi_norm\n" +
                "".join(f"{patient}\t{sample}\t{length}\t1\t1\n"
                        for patient in ("P_1", "P_2") for sample in ("blood", "tumor") for length in (6, 7)))
            loader = StormLoader(root, DATASET)
            self.assertEqual(loader.patient_data.index.tolist(), ["P_2", "P_1"])
            for sample, expected in [("blood", [14, 0]), ("tumor", [9, 3])]:
                totals, _, table = make_counts_and_observability_matrices(loader, sample_type=sample)
                self.assertEqual(table.index.tolist(), ["P_2", "P_1"])
                self.assertEqual(totals[:, 0].tolist(), expected)
            (root / files.corrected).write_text(header.replace("P_2_blood", "P_3_blood"))
            with self.assertRaisesRegex(ValueError, "same library columns"):
                StormLoader(root, DATASET)

    def test_cohort_requires_every_biopsy_and_locus_once(self):
        check = runpy.run_path(str(ROOT / "scripts/3_aggregate.py"))["check_cohort"]
        table = pd.DataFrame({"patient_id": "P1", "patient": "P1", "locus": range(N_LOCI)})
        with TemporaryDirectory() as tmp:
            cohort = Path(tmp) / "cohort.tsv"
            cohort.write_text("biopsy\nP1\nP2\n")
            with self.assertRaisesRegex(ValueError, "P2"):
                check(table, cohort)
            cohort.write_text("biopsy\nP1\n")
            check(table, cohort)
            table.loc[0, "locus"] = 1
            with self.assertRaisesRegex(ValueError, "panel loci"):
                check(table, cohort)

    def test_clinical_flags_follow_the_row_when_a_biopsy_code_is_reused(self):
        cohort = pd.read_csv(ROOT / "data/cohort_annotation.tsv", sep="\t", dtype=str)
        sample = cohort.iloc[[0]].copy()
        sample["biopsy"] = cohort.loc[cohort.benign == "True", "biopsy"].iloc[0]
        sample["benign"] = "False"
        self.assertFalse(biopsy_annotation(sample).benign.iloc[0])
        with self.assertRaisesRegex(ValueError, "benign"):
            biopsy_annotation(sample.drop(columns="benign"))

    def test_histogram_includes_the_cutoff_and_tail_before_r_filtering(self):
        pairs = pd.DataFrame({"class": ["C"] * 7 + ["AC"], "blood_r_frac": [0, .02, .2, 1, .4, .5, .6, .8],
                              "pass_blood_cov": True, "pass_biopsy_cov": True, "pass_blood_llr": True})
        for i, gate in enumerate(["pass_blood_cov", "pass_biopsy_cov", "pass_blood_llr"], start=4):
            pairs.loc[i, gate] = False
        counts, median = blood_r_histogram(pairs, "C")
        self.assertEqual(counts.tolist(), [1, 1] + [0] * 8 + [2])
        self.assertAlmostEqual(median, .11)

    def test_first_ac_locus_uses_dinucleotide_factors(self):
        pairs = pd.DataFrame({"biopsy": ["P1"], "locus_id": FIRST_AC_LOCUS, "class": "AC"})
        annotation = pd.DataFrame({"biopsy": ["P1"], "molecular_group": "MSS"})
        lengths = pd.DataFrame({"biopsy": "P1", "sample": "blood", "locus_id": FIRST_AC_LOCUS,
                                "length_bp": [16, 14], "n_molecules": [90, 10], "freq_weighted": [.9, .1]})
        factors = lengths.assign(mono_norm=1, di_norm=[1, 2])
        result = blood_r_per_allele(pairs, pairs.assign(is_hom=True), annotation, lengths, factors)
        self.assertAlmostEqual(result.R1.iloc[0], 5 / 95)

    def test_panel_and_s4_count_each_shifted_locus_once(self):
        panel = pd.read_csv(ROOT / "data" / PANEL_FILE, sep="\t", index_col=0)
        calls = pd.DataFrame({"locus_id": [0, 0, 1, FIRST_AC_LOCUS], "shifted_R": [True, True, False, True]})
        annotated = locus_panel_table(panel, calls, pd.Series(1.0, index=panel.index))
        self.assertEqual(annotated.observed_biopsies.iloc[:3].tolist(), [2, 1, 0])
        self.assertEqual(annotated.shifted_biopsies.iloc[:3].tolist(), [2, 0, 0])
        self.assertEqual(annotated.loc[annotated.in_fixed_set, "locus_id"].tolist(), [0, FIRST_AC_LOCUS])
        bins = fixed_set_length_bins(informative_loci(calls), annotated)
        self.assertEqual(bins.n_loci.sum(), N_LOCI)
        self.assertEqual(bins.groupby("class").n_loci_shifted.sum().to_dict(), {"C": 1, "AC": 1})

    def test_s6_band_includes_defined_q_without_sum_detection(self):
        classification = pd.DataFrame([dict(biopsy="P1", molecular_group="MSS", q=.2, z=0.,
                                             sum_detected=False, rate_detected=False, detected_or=False,
                                             rate_only=False, classification_or="undetected")])
        estimates = pd.DataFrame([dict(biopsy="P1", has_estimate=True, no_estimate_reason="", tf_estimate=.1)])
        thresholds = pd.DataFrame([dict(molecular_group="MSS", tumor_fraction=.1, n_draws_q_defined=100,
                                        q_p10=.1, q_p50=.2, q_p90=.4, n_draws_sum_detected=0)])
        points, band = q_figure_tables(classification, estimates, thresholds)
        self.assertFalse(points.sum_detected.iloc[0])
        self.assertTrue(band.drawn.iloc[0])
        self.assertEqual(band.q_p50.iloc[0], .2)

    def test_dense_limits_refresh_fraction_and_reason_in_both_tables(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "intermediate"
            root.mkdir()
            members = pd.DataFrame({"biopsy": ["P1", "P2", "P3"], "grp": "MSS", "f0": 0.3500008})
            members.to_csv(root / "dilution_grid_members.csv", index=False)
            panel = members[["biopsy"]].assign(n_loci=600, n_molecules=300)
            panel.assign(OR_no_limit_reason=NO_LIMIT_ON_LADDER).to_csv(
                root / "detection_limits_grid_ladder.csv", index=False)
            members.assign(no_limit_reason=NO_LIMIT_ON_LADDER).to_csv(
                root / "detection_limits_600x300_ladder.csv", index=False)
            cells = panel.assign(tumor_fraction=.3, p_detected_or=.8, p_sum_detect_R=.6,
                                 p_count_detect_R=.4, p_classified_msih=0., p_classified_mss=.5)
            cells.to_csv(root / "dilution_grid.csv.gz", index=False)
            dense = cells.iloc[:2].rename(columns={"p_sum_detect_R": "p_sum_detect",
                                                   "p_count_detect_R": "p_count_detect"})
            dense.assign(tumor_fraction=.35, p_detected_or=[.95, .85]).to_csv(
                root / "dilution_grid_dense_cells.csv.gz", index=False)
            outputs = merge_dense_limits(Path(tmp))
            for name, flag, reason in [("grid", "OR_reached", "OR_no_limit_reason"),
                                       ("600x300", "reached_or", "no_limit_reason")]:
                table = outputs[f"intermediate/detection_limits_{name}.csv"][0]
                self.assertEqual(table.max_simulated_fraction.tolist(), [.35, .35, .3])
                self.assertEqual(table.native_ceiling_reached.tolist(), [True, True, False])
                self.assertEqual(table[flag].tolist(), [True, False, False])
                self.assertEqual(table[reason].tolist(), ["", NO_LIMIT_AT_CEILING, NO_LIMIT_ON_LADDER])
