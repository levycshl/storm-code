#!/usr/bin/env python3
"""Produce Figure 1 and Supplementary Figures S1-S3."""
from __future__ import annotations

import argparse
from pathlib import Path

from figure_common import CLASS_COLORS, GRID_COLOR, INK, check_run_dir, fresh_style, output_path  # before pyplot

import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from storm.blood_tables import R_BIN_EDGES, blood_r_histogram  # noqa: E402
from storm.paper_constants import TECHNICAL_ERROR_MAX_LRRR  # noqa: E402

ALLELE_A_COLOR, ALLELE_B_COLOR = '#4d4d4d', '#a6a6a6'
MEDIAN_LINE_COLOR = '#4D4D4D'
R_FILL_ALPHA = .15
R_AXIS_LIMITS = {'C': (.3, [0, .1, .2, .3]), 'AC': (.65, [0, .2, .4, .6])}   # class: (y max, y ticks)
R_CUTOFF = R_BIN_EDGES[-2]
WORKED_AC_LENGTHS = list(range(21, 34, 2))
# Figure 1 is one 6.5 x 1.85 in strip cut into two PDFs: (a) is [0, split), (b) is [split, width)
STRIP_WIDTH, STRIP_HEIGHT = 6.5, 1.85
# class: (worked-locus PDF, R-in-blood PDF, split point left of the histogram axes)
GENOTYPING_OUTPUTS = {'C': ('fig1a_worked_locus', 'fig1b_blood_r_c', .44),
                      'AC': ('figS2a_ac_worked_locus', 'figS2b_blood_r_ac', .50)}
TECHNICAL_ERROR_BAND = '#EFEFEF'
TECHNICAL_ERROR_SIZE_PT = (450.0, 290.0)


def draw_genotyping_panels(data: Path, out: Path) -> None:
    """Figures 1a, 1b, S2a, S2b: an example locus in blood and biopsy, and R in blood across loci.

    R in blood uses pairs that pass both coverage checks and the blood genotype check. The histogram shows
    bins of 2 percentage points below 20% and a detached bar for all observations at or above 20%.
    """
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.labelsize': 7.2,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})

    worked = {}
    worked_c = pd.read_csv(data / 'figures/fig1a_worked_locus.csv', float_precision='round_trip')
    plotted_c = worked_c[worked_c.plotted.astype(bool)]
    worked['C'] = dict(a=int(worked_c.allele_a_bp.iloc[0]), b=int(worked_c.allele_b_bp.iloc[0]),
                       prop={sample: dict(zip(rows.length_bp.astype(int), rows.proportion))
                             for sample, rows in plotted_c.groupby('sample')},
                       lengths=list(range(int(plotted_c.length_bp.min()), int(plotted_c.length_bp.max()) + 1)))
    worked_ac = pd.read_csv(data / 'figures/s2a_worked_ac_locus.csv', float_precision='round_trip')
    worked['AC'] = dict(a=int(worked_ac.allele_a_bp.iloc[0]), b=int(worked_ac.allele_b_bp.iloc[0]),
                        prop={sample: dict(zip(rows.length_bp.astype(int), rows.proportion))
                              for sample, rows in worked_ac.groupby('sample')},
                        lengths=WORKED_AC_LENGTHS)

    eligibility = pd.read_csv(data / 'intermediate/eligibility.csv.gz')
    histograms, counts = {}, {}
    for repeat_class in ('C', 'AC'):
        bin_counts, median = blood_r_histogram(eligibility, repeat_class)
        total = int(bin_counts.sum())
        histograms[repeat_class] = bin_counts / total
        counts[repeat_class] = dict(pairs=total, median_R=median, at_least_20=int(bin_counts[-1]))

    def style_axes(ax):
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=GRID_COLOR, linewidth=.5)
        ax.spines[['top', 'right']].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(INK)
            ax.spines[side].set_linewidth(.6)
        ax.tick_params(axis='both', labelsize=6.8, length=2.5, width=.6, color=INK, labelcolor=INK)

    def worked_locus_panel(ax, repeat_class, sample):
        locus = worked[repeat_class]
        proportion_by_length = locus['prop'][sample]
        values = [proportion_by_length.get(length, 0.) for length in locus['lengths']]
        categories = ['A' if length == locus['a'] else 'B' if length == locus['b'] else 'R' for length in locus['lengths']]
        category_color = {'A': ALLELE_A_COLOR, 'B': ALLELE_B_COLOR, 'R': CLASS_COLORS[repeat_class]}
        ax.bar(range(len(values)), values, width=.82, color=[category_color[c] for c in categories], edgecolor=INK,
               linewidth=.5, zorder=3)
        for position, value in enumerate(values):
            if value >= .02:
                ax.text(position, value + .012, f'{value:.0%}', ha='center', va='bottom', fontsize=6.5, color=INK)
        ax.set_xticks(range(len(values)), [str(length) for length in locus['lengths']])
        ax.set_ylim(0, .60)
        ax.set_yticks([0, .25, .5])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(sample, fontsize=7.2, weight='normal', loc='left', pad=6, color=INK)
        ax.set_xlabel('repeat length (bp)', labelpad=4, color=INK)
        style_axes(ax)

    def blood_r_panel(ax, repeat_class):
        color, (y_max, y_ticks) = CLASS_COLORS[repeat_class], R_AXIS_LIMITS[repeat_class]
        heights, tail = histograms[repeat_class][:-1], histograms[repeat_class][-1]
        tail_center = .245
        ax.stairs(heights, R_BIN_EDGES[:-1], facecolor=to_rgba(color, R_FILL_ALPHA), edgecolor='none',
                  linewidth=0, fill=True, baseline=0, zorder=2)
        ax.stairs(heights, R_BIN_EDGES[:-1], color=color, linewidth=1.2, baseline=None, zorder=3)
        ax.vlines(R_CUTOFF, 0, heights[-1], color=color, linewidth=1.2, zorder=3)
        ax.bar(tail_center, tail, width=.020, color=to_rgba(color, R_FILL_ALPHA), edgecolor=color, linewidth=1.1,
               zorder=3)
        ax.annotate(f'{tail:.2%}', (tail_center, tail), xytext=(0, 2.5), textcoords='offset points', ha='center',
                    va='bottom', fontsize=6.5, color=color)
        median = counts[repeat_class]['median_R']
        ax.axvline(median, color=MEDIAN_LINE_COLOR, linewidth=.6, linestyle=(0, (3, 2)), zorder=4)
        ax.text(median + .02, y_max * .96, f'median {median * 100:.0f}%', ha='left', va='top', fontsize=6.5,
                color=MEDIAN_LINE_COLOR)
        ax.set_xlim(0, .266)
        ax.set_xticks([0, .05, .10, .15, R_CUTOFF, tail_center], ['0%', '5%', '10%', '15%', '20%', f'≥{R_CUTOFF:.0%}'])
        ax.set_ylim(0, y_max)
        ax.set_yticks(y_ticks)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(f'blood, {repeat_class} loci', fontsize=7.2, weight='normal', loc='left', pad=6, color=INK)
        ax.set_xlabel('proportion of molecules in R', labelpad=4, color=INK)
        ax.set_ylabel('loci', labelpad=3, color=INK)
        style_axes(ax)

    left, right, gap_ab, gap_bc = .50, .08, .16, .52
    axes_height, bottom = 1.04, .44
    widths = np.array([1, 1, 1.25])
    widths = widths / widths.sum() * (STRIP_WIDTH - left - right - gap_ab - gap_bc)
    axes_left = [left, left + widths[0] + gap_ab, left + widths[0] + gap_ab + widths[1] + gap_bc]
    for repeat_class, (worked_name, blood_r_name, split_offset) in GENOTYPING_OUTPUTS.items():
        split = axes_left[2] - split_offset
        fig = plt.figure(figsize=(split, STRIP_HEIGHT))
        axes = [fig.add_axes([x / split, bottom / STRIP_HEIGHT, w / split, axes_height / STRIP_HEIGHT])
                for x, w in zip(axes_left[:2], widths[:2])]
        for ax, sample in zip(axes, ('blood', 'biopsy')):
            worked_locus_panel(ax, repeat_class, sample)
        axes[1].tick_params(labelleft=False)
        axes[0].set_ylabel('proportion', labelpad=3, color=INK)
        fig.patch.set_facecolor('white')
        fig.savefig(output_path(out, f'figures/{worked_name}.pdf'), metadata={'Title': worked_name})
        plt.close(fig)

        blood_r_width = STRIP_WIDTH - split
        fig = plt.figure(figsize=(blood_r_width, STRIP_HEIGHT))
        blood_r_panel(fig.add_axes([(axes_left[2] - split) / blood_r_width, bottom / STRIP_HEIGHT,
                                    widths[2] / blood_r_width, axes_height / STRIP_HEIGHT]), repeat_class)
        fig.patch.set_facecolor('white')
        fig.savefig(output_path(out, f'figures/{blood_r_name}.pdf'), metadata={'Title': blood_r_name})
        plt.close(fig)
    print('Figure 1b/S2b pairs', {c: v['pairs'] for c, v in counts.items()},
          f'at or above {R_CUTOFF:.0%}', {c: v['at_least_20'] for c, v in counts.items()})


def draw_technical_error(data: Path, out: Path) -> None:
    """Figure S1: per-branch technical error by longest residual repeat run for C and AC, with the error ceiling (the
    level at the highest retained run) marked."""
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans',
                         'axes.spines.top': False, 'axes.spines.right': False})
    width_pt, height_pt = TECHNICAL_ERROR_SIZE_PT

    def count_label(n):
        return f'{n/1e9:.1f}B' if n >= 1e9 else f'{n/1e6:.1f}M'

    def scientific_label(value):
        exponent = int(np.floor(np.log10(value)))
        return f'${value/10**exponent:.1f}\\times10^{{{exponent}}}$'

    technical_error = pd.read_csv(data / 'figures/s1_technical_error.csv')
    fig, ax = plt.subplots(figsize=(width_pt / 72, height_pt / 72))
    fig.subplots_adjust(left=.135, right=.97, bottom=.15, top=.97)
    ax.axvspan(1.5, 5.5, color=TECHNICAL_ERROR_BAND, lw=0, zorder=0)
    ax.grid(axis='y', which='major', color=GRID_COLOR, lw=.6)
    ax.set_axisbelow(True)
    ceilings = {}
    for repeat_class in ('C', 'AC'):
        rows = technical_error[technical_error['class'] == repeat_class].sort_values('lrrr')
        label = (f'{repeat_class}: {count_label(rows.n_templates.sum())} templates, '
                 f'{count_label(rows.n_cross_pairs.sum())} cross-branch pairs')
        ax.plot(rows.lrrr, rows.branch_error, color=CLASS_COLORS[repeat_class], lw=1.6, zorder=3, label=label)
        ax.plot(rows.lrrr, rows.branch_error, ls='none', marker='o', ms=6.5, color=CLASS_COLORS[repeat_class],
                mec='white', mew=.7, zorder=4)
        ceiling = float(rows.loc[rows.lrrr == TECHNICAL_ERROR_MAX_LRRR, 'branch_error'].iloc[0])
        ceilings[repeat_class] = ceiling
        ax.axhline(ceiling, color=CLASS_COLORS[repeat_class], lw=.8, alpha=.6, zorder=2)
    ax.set_yscale('log')
    ax.set_xlim(1.5, 18.5)
    ax.set_xticks(range(2, 19))
    ax.set_ylim(6e-4, 0.5)
    for repeat_class, vertical_alignment in (('C', 'top'), ('AC', 'bottom')):
        ax.text(18.4, ceilings[repeat_class] * (0.9 if vertical_alignment == 'top' else 1.1),
                scientific_label(ceilings[repeat_class]), color=CLASS_COLORS[repeat_class], fontsize=8, ha='right',
                va=vertical_alignment)
    ax.tick_params(labelsize=8)
    ax.set_xlabel('longest residual repeat run (repeat units)', fontsize=9.5, color=INK)
    ax.set_ylabel('per-branch error rate', fontsize=9.5, color=INK)
    ax.legend(loc='upper left', fontsize=7.5, frameon=False, handlelength=1.6)
    fig.savefig(output_path(out, 'figures/figS1_technical_error.pdf'), dpi=250)
    plt.close(fig)
    print('Figure S1 ceilings', ceilings)


def draw_blood_r_by_length(data: Path, out: Path) -> None:
    """Figure S3: R in blood by germline repeat length (7-29 units); (a) median and IQR, (b) split into R1 and R2."""
    summary = pd.read_csv(data / 'figures/s3_blood_r_by_length.csv')
    summary = summary[summary.group.eq('all') & summary.germline_units.between(7, 29)]

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'font.size': 8,
                         'axes.spines.top': False, 'axes.spines.right': False})

    def style_axes(ax):
        ax.set_xlim(7, 29)
        ax.set_xticks(range(8, 29, 4))
        ax.set_yscale('symlog', linthresh=0.5, linscale=0.4)   # linear below 0.5% so zeros stay visible
        ax.set_ylim(0, 20)
        ax.set_yticks([0, 0.5, 1, 2, 5, 10, 20], ['0', '0.5', '1', '2', '5', '10', '20'])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.grid(axis='y', color=GRID_COLOR, linewidth=.6)
        ax.set_axisbelow(True)
        ax.set_xlabel('germline repeat length (repeat units)', fontsize=8.5, color=INK)
        ax.set_ylabel('non-germline in blood (%)', fontsize=8.5, color=INK)
        ax.tick_params(labelsize=7.5)

    fig, ax = plt.subplots(figsize=(3.1, 2.3))
    fig.subplots_adjust(left=.17, right=.97, bottom=.19, top=.95)
    for repeat_class in ('C', 'AC'):
        rows = summary[summary['class'].eq(repeat_class)].sort_values('germline_units')
        ax.fill_between(rows.germline_units, rows.r_q25 * 100, rows.r_q75 * 100, color=CLASS_COLORS[repeat_class],
                        alpha=.2, linewidth=0)
        ax.plot(rows.germline_units, rows.r_median * 100, color=CLASS_COLORS[repeat_class], marker='o', markersize=4,
                linewidth=1.4, label=repeat_class)
    style_axes(ax)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(matplotlib.patches.Patch(facecolor='#777777', alpha=.25, linewidth=0))
    labels.append('IQR')
    ax.legend(handles, labels, loc='upper left', fontsize=7.5, frameon=False, handlelength=1.6)
    fig.savefig(output_path(out, 'figures/figS3a_blood_r_by_length.pdf'),
                metadata={'Title': 'Blood R by germline repeat length, C and AC'})
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.1, 2.3))
    fig.subplots_adjust(left=.17, right=.97, bottom=.19, top=.84)
    for repeat_class in ('C', 'AC'):
        rows = summary[summary['class'].eq(repeat_class)].sort_values('germline_units')
        ax.plot(rows.germline_units, rows.r1_median * 100, color=CLASS_COLORS[repeat_class], marker='o', markersize=4,
                linewidth=1.4, label=f'{repeat_class}, 1 unit')
        ax.plot(rows.germline_units, rows.r2_median * 100, color=CLASS_COLORS[repeat_class], marker='o',
                markersize=4.5, linewidth=1.2, markerfacecolor='white', label=f'{repeat_class}, > 1 unit')
    style_axes(ax)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.01), ncol=2, fontsize=7, frameon=False, handlelength=1.8,
              columnspacing=1.2, borderaxespad=0)
    fig.savefig(output_path(out, 'figures/figS3b_blood_r_by_distance.pdf'),
                metadata={'Title': 'Blood R by germline repeat length, split by distance from the allele'})
    plt.close(fig)
    print('Figure S3 rows', len(summary))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True, type=Path, help='run directory with base/, intermediate/, figures/')
    parser.add_argument('--out', required=True, type=Path, help='output folder')
    args = parser.parse_args()
    data = check_run_dir(args.data)
    for draw in (draw_genotyping_panels, draw_technical_error, draw_blood_r_by_length):
        with fresh_style():
            draw(data, args.out)


if __name__ == '__main__':
    main()
