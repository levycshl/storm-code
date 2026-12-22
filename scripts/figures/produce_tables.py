#!/usr/bin/env python3
"""Produce Supplementary Tables S1 and S2."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from figure_common import check_run_dir, output_path

from storm.cohort_tables import PATHOLOGY_NAMES_AND_CODES, TISSUE_CODES

COUNT_COLUMNS = ['n_total', 'n_endometrial', 'n_ovarian', 'n_msi_h', 'n_mss']
PRINTED_ENZYME_LOSS = {'MLH1, PMS2': 'MLH1, PMS2', 'MSH2': 'MSH2', 'MSH6': 'MSH6', 'none': 'None', 'nd': 'ND',
                       'pending': 'ND'}


def pathology_legend_tex(levels: list[str]) -> str:
    """'EAC, endometrioid adenocarcinoma; SC, serous carcinoma; ...' for the given levels, leaving out levels whose
    code is their name."""
    parts = []
    for level in levels:
        name, code = PATHOLOGY_NAMES_AND_CODES[level]
        if code != name:
            parts.append(f'{code}, {name[0].lower() + name[1:]}')
    return '; '.join(parts)


def write_cohort_summary_table(data: Path, path: Path) -> None:
    """Table S1: number of biopsies by tissue type, group, pathology, FIGO stage, IHC status, enzyme loss, re-review
    and POLE variant, for the whole cohort, by tissue type and by group."""
    summary = pd.read_csv(data / 'figures/table_s1_cohort_summary.csv')

    def levels_of(variable):
        return summary[summary.variable == variable].set_index('level')

    def counts(row):
        return [int(row[column]) for column in COUNT_COLUMNS]

    def true_level(table):
        return counts(table.loc['True'] if 'True' in table.index else table.loc[True])

    pathology_label = {level: (name if code == name else f'{name} ({code})')
                       for level, (name, code) in PATHOLOGY_NAMES_AND_CODES.items()}
    blocks = []   # (title, [(label, counts)])
    tissue = levels_of('tissue_type')
    blocks.append(('Tissue type', [('Endometrial', counts(tissue.loc['endometrial'])),
                                   ('Ovarian', counts(tissue.loc['ovarian']))]))
    group = levels_of('molecular_group')
    blocks.append(('Group', [('MSI-H', counts(group.loc['MSI-H'])), ('MSS', counts(group.loc['MSS']))]))
    pathology = levels_of('pathology').reset_index()
    pathology['label'] = pathology.level.map(pathology_label)
    pathology['is_other'] = pathology.level.eq('other')
    pathology = pathology.sort_values(['is_other', 'n_total', 'label'], ascending=[True, False, True])
    blocks.append(('Pathology', [(row.label, [int(getattr(row, column)) for column in COUNT_COLUMNS])
                                 for row in pathology.itertuples()]))
    figo = levels_of('figo_stage_group')
    blocks.append(('FIGO stage', [(level if level != 'nd' else 'ND', counts(figo.loc[level]))
                                  for level in ['I', 'II', 'III', 'IV', 'nd']]))
    ihc_status = levels_of('ihc_status')
    blocks.append(('Mismatch-repair status by IHC, after re-review',
                   [(level, counts(ihc_status.loc[level])) for level in ['dMMR', 'pMMR', 'ND']]))
    enzyme_loss = levels_of('ihc_loss')
    not_determined = [a + b for a, b in zip(counts(enzyme_loss.loc['nd']), counts(enzyme_loss.loc['pending']))]
    blocks.append(('Enzyme loss on IHC', [('MLH1 and PMS2', counts(enzyme_loss.loc['MLH1, PMS2'])),
                                          ('MSH2', counts(enzyme_loss.loc['MSH2'])),
                                          ('MSH6', counts(enzyme_loss.loc['MSH6'])),
                                          ('None', counts(enzyme_loss.loc['none'])), ('ND', not_determined)]))
    blocks.append(('Pathology re-review', [('Re-reviewed', true_level(levels_of('rereviewed')))]))
    blocks.append(('Pathogenic \\emph{POLE} variant', [('Present', true_level(levels_of('pole_variant')))]))

    header_counts = [a + b for a, b in zip(counts(group.loc['MSI-H']), counts(group.loc['MSS']))]

    lines = [
        '\\begin{table}[htbp]',
        '  \\centering',
        '  \\captionsetup{font=footnotesize,skip=4pt}',
        '  \\caption{\\textbf{Clinical and pathological characteristics of the cohort.} Number of biopsies in '
        'the whole cohort, by tissue type and by group. Benign includes mucinous cystadenoma. The group is MSI-H '
        'or MSS, assigned from the C-shift proportion (Figure~\\ref{fig:simple-paired-fisher-ecdfs:b}); the two '
        'biopsies with a pathogenic \\emph{POLE} variant are MSS. Mismatch-repair status by immunohistochemistry '
        '(IHC) is the classification after pathology re-review of four biopsies: two initially pMMR were '
        'reclassified dMMR with MLH1 and PMS2 loss, one pMMR and one dMMR were confirmed. ND, not determined. '
        'Pathology codes in parentheses are used in Supplementary Table~\\ref{tab:simple-patient-details}.} '
        '%#n ts1-rereview_msih ts1-n_rereview ts1-rereview_pmmr_kept ts1-rereview_dmmr_kept',
        '  \\label{tab:simple-cohort-summary}',
        '  \\footnotesize',
        '  \\setlength{\\tabcolsep}{4pt}',
        '  \\begin{tabular}{>{\\raggedright\\arraybackslash}p{2.85in}rrrrr} %#t tab-s1',
        '    \\toprule',
        '    & All & Endometrial & Ovarian & MSI-H & MSS \\\\',
        '    & ' + ' & '.join(f'(n = {v})' for v in header_counts) + ' \\\\',
        '    \\midrule',
    ]
    for block_index, (title, rows) in enumerate(blocks):
        if block_index:
            lines.append('    \\addlinespace')
        lines.append('    \\multicolumn{6}{l}{\\textit{%s}} \\\\' % title)
        for label, values in rows:
            lines.append('    \\quad %s & %s \\\\' % (label, ' & '.join(str(x) for x in values)))
    lines += ['    \\bottomrule', '  \\end{tabular}', '\\end{table}']
    path.write_text('\n'.join(lines) + '\n')
    print('Table S1 rows', sum(len(rows) for _, rows in blocks), 'cohort', header_counts[0])


def write_patient_details_table(data: Path, path: Path) -> None:
    """Table S2: one row per biopsy with tissue, pathology, FIGO stage, IHC status (dagger: re-reviewed), enzyme loss,
    group (*: POLE variant), and for C and AC loci the eligible loci, median molecules in biopsy and blood and the share
    of loci shifted, then the tumor-fraction estimate in percent."""
    details = pd.read_csv(data / 'figures/table_s2_patient_details.csv').sort_values('biopsy').reset_index(drop=True)
    estimates = pd.read_csv(data / 'intermediate/tumor_fraction_estimates.csv')[['biopsy', 'tf_estimate', 'has_estimate']] \
        .set_index('biopsy').reindex(details.biopsy)
    tumor_fraction = estimates.tf_estimate.to_numpy()
    has_estimate = estimates.has_estimate.fillna(False).astype(bool).to_numpy()
    pathology_code = {level: code for level, (_, code) in PATHOLOGY_NAMES_AND_CODES.items()}

    def percent_one_decimal(x):
        return '' if pd.isna(x) else f'{100*x:.1f}'

    def percent_integer(x):
        return '' if pd.isna(x) else f'{100*x:.0f}'

    def rounded_integer(x):
        return '' if pd.isna(x) else str(int(np.rint(x)))

    rows_tex = []
    for row, fraction, estimated in zip(details.itertuples(), tumor_fraction, has_estimate):
        cells = [row.biopsy, TISSUE_CODES[row.tissue_type],
                 'Benign' if row.benign else pathology_code[row.pathology],
                 'ND' if row.figo_stage == 'nd' else row.figo_stage,
                 row.ihc_status + ('$^{\\dagger}$' if row.rereviewed else ''),
                 PRINTED_ENZYME_LOSS[str(row.ihc_loss).strip()],
                 row.molecular_group + ('$^{*}$' if row.pole_variant else ''),
                 str(int(row.n_eligible_loci_c)), rounded_integer(row.median_biopsy_molecules_c),
                 rounded_integer(row.median_blood_molecules_c), percent_one_decimal(row.rate_R_fixed_c),
                 percent_one_decimal(row.rate_R2_fixed_c),
                 str(int(row.n_eligible_loci_ac)), rounded_integer(row.median_biopsy_molecules_ac),
                 rounded_integer(row.median_blood_molecules_ac), percent_one_decimal(row.rate_R_fixed_ac),
                 percent_integer(fraction) if estimated else '']
        rows_tex.append('    ' + ' & '.join(cells) + ' \\\\')
    n_estimates = int(has_estimate.sum())

    display_pathology = details.pathology.mask(details.benign, 'benign')
    legend_order = [level for level in display_pathology.value_counts().index if level != 'other'] + ['other']
    caption = ('\\textbf{Clinical details and repeat measurements for each patient.} One row per biopsy, coded B01 to '
               'B97. Tissue: E, endometrial; O, ovarian. '
               'Pathology: ' + pathology_legend_tex(legend_order) + '. Benign includes mucinous cystadenoma. FIGO, FIGO '
               'stage as recorded; ND, not determined. IHC, mismatch-repair status by immunohistochemistry after '
               'pathology re-review; $\\dagger$ marks the four re-reviewed biopsies '
               '(two reclassified from pMMR to dMMR with MLH1 and PMS2 loss, one pMMR and one dMMR confirmed). Enzyme '
               'loss, mismatch-repair enzymes lost on IHC. '
               'Group, MSI-H or MSS from the C-shift proportion (Figure~\\ref{fig:simple-paired-fisher-ecdfs:b}); $*$ '
               'marks the two biopsies with a pathogenic \\emph{POLE} variant. '
               'The Loci columns count all eligible loci. The C-shift proportion for R and R$_2$ and the '
               'AC-shift proportion for R use only loci that were both eligible in that biopsy and '
               'informative in the cohort. '
               'The Biopsy and Blood columns give median molecules per eligible locus in each sample. '
               'Tumor fraction, the estimate of Results, Section~\\ref{subsec:simple-tumor-detection}, in percent, blank '
               'where no estimate was available.')
    head_classes = '    & & & & & & & \\multicolumn{5}{c}{C repeats} & \\multicolumn{4}{c}{AC repeats} & \\\\'
    head_rules = '    \\cmidrule(lr){8-12}\\cmidrule(lr){13-16}'
    head_columns = ('    Biopsy & Tissue & Pathology & FIGO & IHC & Enzyme loss & Group & Loci & Biopsy & Blood & '
                    '\\shortstack[r]{C loci\\\\shifted (\\%)\\\\R} & \\shortstack[r]{C loci\\\\shifted (\\%)\\\\R$_2$} & '
                    'Loci & Biopsy & Blood & \\shortstack[r]{AC loci\\\\shifted (\\%)\\\\R} & '
                    '\\multicolumn{1}{r}{\\shortstack[r]{Tumor\\\\fraction (\\%)}} \\\\')
    lines = ['% Needs longtable and pdflscape (preamble). Molecule medians rounded to integers; rates and tumor fraction '
             'in percent.',
             '\\begin{landscape}', '\\scriptsize', '\\setlength{\\tabcolsep}{2.5pt}', '\\captionsetup{font=footnotesize}',
             '\\setlength{\\LTcapwidth}{\\linewidth}',
             '\\begin{longtable}{l l l l l l l r r r r r r r r r r} %#t tab-s2',
             '  \\caption[Clinical details and repeat measurements for each patient]{' + caption
             + '}\\label{tab:simple-patient-details} \\\\',
             '    \\toprule', head_classes, head_rules, head_columns, '    \\midrule', '  \\endfirsthead',
             '    \\multicolumn{17}{l}{\\textit{Table~\\thetable, continued}} \\\\', '    \\toprule', head_classes,
             head_rules, head_columns, '    \\midrule', '  \\endhead',
             '    \\midrule', '    \\multicolumn{17}{r}{\\textit{continued on the next page}} \\\\', '  \\endfoot',
             '    \\bottomrule', '  \\endlastfoot'] + rows_tex + ['\\end{longtable}', '\\end{landscape}']
    path.write_text('\n'.join(lines) + '\n')
    print('Table S2 rows', len(rows_tex), 'estimates', n_estimates)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True, type=Path, help='run directory with base/, intermediate/, figures/')
    parser.add_argument('--out', required=True, type=Path, help='output folder')
    args = parser.parse_args()
    data = check_run_dir(args.data)
    write_cohort_summary_table(data, output_path(args.out, 'tables/table_s1_cohort_summary.tex'))
    write_patient_details_table(data, output_path(args.out, 'tables/table_s2_patient_details.tex'))


if __name__ == '__main__':
    main()
