#!/usr/bin/env python3
"""Export fitted locus-model results."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from storm.model_export import export_locus_model_fit
from storm.run_dir import RunDirectory, build_run_parser


def main() -> None:
    parser = build_run_parser(__doc__)
    parser.add_argument("--merged", type=Path, required=True, help="locus_model_results.csv (scripts/4_decorate.py)")
    parser.add_argument("--llr", type=Path, required=True, help="locus_llr.csv (scripts/5_filter.py)")
    args = parser.parse_args()
    model_fit, n_without_posterior = export_locus_model_fit(pd.read_csv(args.merged), pd.read_csv(args.llr))
    print(f"{len(model_fit)} rows, {model_fit.biopsy.nunique()} biopsies, has_llr {int(model_fit.has_llr.sum())}; "
          f"{n_without_posterior} rows without a blood epsilon posterior written with empty model state")
    RunDirectory(args.run).write_table(model_fit, "intermediate/locus_model_fit.csv.gz")


if __name__ == "__main__":
    main()
