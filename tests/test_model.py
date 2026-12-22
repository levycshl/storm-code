"""Regression checks for patient-level tumor model estimates."""

import importlib.util
import io
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np
import pandas as pd

from storm.inference import aggregate_log_evidence


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "2_run_model.py"
SPEC = importlib.util.spec_from_file_location("run_model", SCRIPT)
run_model = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_model)


class PatientEstimateTests(TestCase):
    def setUp(self):
        self.fon = pd.DataFrame({
            "patient": ["P01", "P01"],
            "a1": [10, 10],
            "a2": [11, 11],
            "blood_obs_a1": [65, 45],
            "blood_obs_a2": [3, 37],
            "blood_obs_r": [2, 3],
            "tumor_obs_a1": [47, 31],
            "tumor_obs_a2": [6, 27],
            "tumor_obs_r": [14, 14],
            "fvec_blood_a1": [1.0, 1.0],
            "fvec_blood_a2": [1.0, 1.0],
            "fvec_blood_r": [1.0, 1.0],
            "fvec_tumor_a1": [1.0, 1.0],
            "fvec_tumor_a2": [1.0, 1.0],
            "fvec_tumor_r": [1.0, 1.0],
        })
        self.coverage = pd.DataFrame([[75.0, 85.0]], index=["P01"])
        self.genotypes = pd.DataFrame({"patient": ["P01", "P01"], "llr": [-12.0, 14.0]})
        counts = pd.DataFrame(
            {"counts": [Counter({10: 47, 11: 6, 12: 14}), Counter({10: 31, 11: 27, 12: 14})]},
            index=pd.MultiIndex.from_tuples([("P01", "tumor", 0), ("P01", "tumor", 1)]),
        )
        self.loader = SimpleNamespace(ldist_df=counts, raw_counts_df=counts)

    def fit(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            return run_model.run_patient(
                patient="P01",
                fon=self.fon,
                exp_blood=self.coverage,
                exp_tumor=self.coverage,
                fon_geno=self.genotypes,
                loader=self.loader,
                f_grid=np.array([0.05, 0.3]),
                p_grid=np.array([1.8, 2.0]),
                n_loci=2,
                **kwargs,
            )

    def test_capped_fails_if_no_locus_passes_the_voting_threshold(self):
        with self.assertRaisesRegex(run_model.NoPatientEstimateError, r"P01.*voting loci.*100"):
            self.fit(aggregation_vote_threshold=100.0)

    def test_both_modes_fail_without_finite_evidence(self):
        invalid_evidence = np.array([[np.nan, -np.inf], [np.inf, np.nan]])
        for uncapped in (False, True):
            mode = "Uncapped" if uncapped else "Capped"
            with self.subTest(mode=mode), mock.patch.object(
                run_model, "compute_tumor_posterior_grid", return_value=(None, None, invalid_evidence)
            ), self.assertRaisesRegex(run_model.NoPatientEstimateError, rf"P01.*{mode}.*finite"):
                self.fit(uncapped=uncapped)

    def test_both_modes_fit_homozygous_and_heterozygous_loci(self):
        for uncapped in (False, True):
            with self.subTest(uncapped=uncapped):
                result = self.fit(uncapped=uncapped, aggregation_vote_threshold=10.0)
                self.assertEqual(result["is_hom"].tolist(), [True, False])
                self.assertEqual(result["p"].tolist(), [2.0, 2.0])
                self.assertEqual(result["f"].tolist(), [0.3, 0.3])
                np.testing.assert_allclose(result["nll"], [-170.141670, -155.279175], atol=1e-6)
                np.testing.assert_allclose(result["post_new"], [0.999997, 0.999944], atol=1e-6)
                np.testing.assert_allclose(result["post_cn"], [0.032537, 0.114512], atol=1e-6)

    def test_unsupported_grid_point_cannot_beat_negative_evidence(self):
        evidence = np.array([[[-4.0, np.nan], [-1.0, -2.0]]])
        surface, p_idx, f_idx = aggregate_log_evidence(evidence, np.array([12.0]), llr_threshold=10.0)
        self.assertTrue(np.isnan(surface[0, 1]))
        self.assertEqual((p_idx, f_idx), (1, 0))
        self.assertEqual(run_model._find_global_pf(evidence), (1, 0))

    def test_cli_reports_failed_fit_without_writing_locus_table(self):
        for uncapped in (False, True):
            mode = "Uncapped" if uncapped else "Capped"
            with self.subTest(mode=mode), TemporaryDirectory() as directory:
                root = Path(directory)
                args = SimpleNamespace(
                    all=False, patient="P01", data_dir=root, output_dir=root / "results",
                    dataset="test", shard=0, nshards=1, num_loci=0, uncapped=uncapped,
                    aggregation_vote_threshold=10.0,
                )
                stderr = io.StringIO()
                with (
                    mock.patch.object(run_model, "parse_args", return_value=args),
                    mock.patch.object(run_model.pd, "read_csv", return_value=self.fon),
                    mock.patch.object(run_model, "StormLoader", return_value=self.loader),
                    redirect_stdout(io.StringIO()),
                    redirect_stderr(stderr),
                ):
                    self.assertEqual(run_model.main(), 1)
                self.assertRegex(stderr.getvalue(), rf"P01.*{mode}.*finite")
                self.assertFalse((args.output_dir / "P01_locus_table.csv").exists())
