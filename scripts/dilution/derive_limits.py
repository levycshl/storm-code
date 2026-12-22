#!/usr/bin/env python
"""Derive detection-limit and classification tables."""
import argparse
from pathlib import Path

import pandas as pd

from storm.classification import q_figure_tables
from storm.dilution.io import link_limit_inputs, write_text
from storm.dilution.limits import limit_stages


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory with the grid tables")
    ap.add_argument("--out", help="output directory (default: --run)")
    ap.add_argument("--example-curves", action="store_true",
                    help="also export ladder-only example curves for comparison with Figure 4a and 4b")
    a = ap.parse_args(argv)
    run = Path(a.run)
    out = Path(a.out) if a.out else run
    if out.resolve() != run.resolve():
        link_limit_inputs(run, out)
    for stage, tables in limit_stages(out, include_examples=a.example_curves):
        for rel, (table, float_format) in tables.items():
            text = table.to_csv(index=False, float_format=float_format)
            write_text(out / rel, text)
            print(f"{stage}: wrote {rel} ({len(table)} rows)", flush=True)

    points, all_band = q_figure_tables(
        pd.read_csv(run / "intermediate/undiluted_classification.csv"),
        pd.read_csv(run / "intermediate/tumor_fraction_estimates.csv"),
        pd.read_csv(run / "intermediate/q_threshold_derivation.csv"))
    for relative_path, table, float_format in (
            ("figures/fig4d_q_undiluted.csv", points, "%.12g"),
            ("figures/fig4d_q_band_all.csv", all_band, "%.12g")):
        write_text(out / relative_path, table.to_csv(index=False, float_format=float_format))
        print(f"wrote {relative_path} ({len(table)} rows)")


if __name__ == "__main__":
    main()
