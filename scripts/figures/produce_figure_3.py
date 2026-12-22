#!/usr/bin/env python3
"""Produce Figure 3 and Supplementary Figure S5."""
from __future__ import annotations

import argparse
from pathlib import Path

from figure_common import (DOT_SIZE, GROUP_COLORS, INK, MID_GRAY, PANEL_GRID_COLOR,  # before pyplot
                           SCATTER_GRID_COLOR, SCATTER_RCPARAMS, check_run_dir, fresh_style, make_loglin_funcs,
                           output_path, percent_formatter, spread_rows, style_gutter)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

# Figure 3a / S5a tables
SHARE_COLUMNS = ['share_minus3plus', 'share_minus2', 'share_minus1', 'share_plus1', 'share_plus2', 'share_plus3plus']
LOCI_CHANGED_COLUMNS = ('loci_0_frac', 'loci_1_frac', 'loci_2_frac')
TABLE_HEAD = ('\\begin{tabular}{lrrrr!{\\hspace{8pt}}rrrrrrr}\n\\toprule\n & \\multicolumn{4}{c}{Loci} & '
              '\\multicolumn{7}{c}{Changed alleles} \\\\\n'
              '\\cmidrule(lr){2-5}\\cmidrule(lr){6-12}\n & \\multicolumn{1}{c}{\\shortstack{Number of\\\\biopsies}} & '
              '\\multicolumn{3}{c}{\\shortstack{Median \\% of loci\\\\by alleles changed}} & '
              '\\multicolumn{1}{c}{\\shortstack{Number of\\\\biopsies}} & '
              '\\multicolumn{3}{c}{\\shortstack{Median \\% contractions\\\\(units)}} & '
              '\\multicolumn{3}{c}{\\shortstack{Median \\% expansions\\\\(units)}} \\\\\n'
              '\\cmidrule(lr){3-5}\\cmidrule(lr){7-9}\\cmidrule(lr){10-12}\nGroup & & '
              '\\multicolumn{1}{r}{0} & \\multicolumn{1}{r}{1} & \\multicolumn{1}{r}{2} & & '
              '\\multicolumn{1}{r}{$\\leq-3$} & \\multicolumn{1}{r}{$-2$} & '
              '\\multicolumn{1}{r}{$-1$} & \\multicolumn{1}{r}{$+1$} & \\multicolumn{1}{r}{$+2$} & '
              '\\multicolumn{1}{r}{$\\geq+3$} \\\\\n')

# Figures 3b, 3c, 3d, S5b, S5c
SMALL_PANEL_SIZE_PT = (223.2, 165.6)
X_TITLE_BASELINE_PT = 4.1515   # x-axis title baseline above the page bottom in 3c and 3d, level with 3b

# Figure S5d: the Figure 2b layout scaled to this panel's size
R_TO_R2_SCALE = 0.425 / (150.0 / 223.2)
R_TO_R2_PAGE_WIDTH, R_TO_R2_PAGE_HEIGHT = 223.2, 165.6
R_TO_R2_LEFT, R_TO_R2_RIGHT, R_TO_R2_TOP, R_TO_R2_BOTTOM = 38.0, 218.0, 160.0, 30.0   # box of the four axes (pt)
R_TO_R2_PITCH, R_TO_R2_PAD, R_TO_R2_GAP = 9.5 * R_TO_R2_SCALE, 6.5 * R_TO_R2_SCALE, 5.0 * R_TO_R2_SCALE
R_TO_R2_LEFT_COLUMNS, R_TO_R2_BOTTOM_ROWS, R_TO_R2_BOTTOM_PAD = 4, 4, 5.5 * R_TO_R2_SCALE
R_TO_R2_DOT_AREA = DOT_SIZE * R_TO_R2_SCALE ** 2 * 1.256 ** 2
R_TO_R2_LOG_THRESHOLD, R_TO_R2_LOG_FLOOR, R_TO_R2_AXIS_MIN = 0.10, 1e-4, 0.001
R_TO_R2_TICK_LABEL_SIZE = 9.2
R_TO_R2_HIDDEN_TICK_LABELS = (.005, .02, .05, .2, .3, .4, .6, .7, .8, .9)


def write_allele_change_table(summary: pd.DataFrame, repeat_class: str, path: Path, anchor: str) -> None:
    """The allele-change summary table for one repeat class: per group, the median share of loci with 0, 1 or 2
    alleles changed, and the median share of changed alleles by size of contraction or expansion, each with its IQR.

    Parameters
    ----------
    summary : DataFrame
        figures/fig3a_summary.csv.
    repeat_class : str
        'C' or 'AC'.
    path : Path
        Output .tex file.
    anchor : str
        Table tag, written as ``%#t <anchor>`` on the first line.
    """
    head_lines = TABLE_HEAD.rstrip('\n').split('\n')
    lines = [head_lines[0] + f' %#t {anchor}'] + head_lines[1:] + ['\\midrule', '\\addlinespace[2pt]']

    def percent(value):
        return f'{100 * value:.1f}'

    def table_cell(value, small=None, pooled=False):
        if small is not None:
            return '{\\scriptsize\\color{black!55}' + small + '}'
        body = percent(value)
        return '\\textit{' + body + '}' if pooled else body

    def multirow(value):
        return f'\\multirow{{2}}{{*}}[-1pt]{{{value}}}'

    def centered(value):
        return f'\\multicolumn{{1}}{{c}}{{{value}}}'

    for group in ('MSI-H', 'MSS'):
        rows = summary[(summary['class'] == repeat_class) & (summary.molecular_group == group)].set_index('column')
        pooled = bool(rows.loc[SHARE_COLUMNS[0]].pooled)
        n_right = int(rows.loc[SHARE_COLUMNS[0]].n_changed_alleles_pooled) if pooled \
            else int(rows.loc[SHARE_COLUMNS[0]].n_biopsies_right_block)
        n_label = str(n_right) + ('$^{*}$' if pooled else '')
        top = [multirow(group), centered(multirow(str(int(rows.loc['loci_0_frac'].n_biopsies))))]
        bottom = ['', '']
        for column in LOCI_CHANGED_COLUMNS:
            row = rows.loc[column]
            top.append(table_cell(row['median']))
            bottom.append(table_cell(row['median'], f'{percent(row.q25)}--{percent(row.q75)}'))
        top.append(centered(n_label if pooled else multirow(n_label)))
        bottom.append(centered('{\\scriptsize alleles}') if pooled else '')
        for column in SHARE_COLUMNS:
            row = rows.loc[column]
            top.append(table_cell(row['median'], pooled=pooled))
            interval = 'pooled' if pooled else f'{percent(row.q25)}--{percent(row.q75)}'
            bottom.append(table_cell(row['median'], interval))
        lines.append(' & '.join(top) + ' \\pstrut\\\\')
        lines.append(' & '.join(bottom) + ' \\\\[5pt]')
    lines.extend(['\\bottomrule', '\\end{tabular}'])
    path.write_text('\n'.join(lines) + '\n')


def draw_by_length_panel(repeat_class: str, kind: str, source: Path, path: Path, align_x_title: bool = False) -> int:
    """One by-length panel per group: the change rate (``kind='rate'``) or the mean absolute shift (``'shift'``),
    with the table's confidence intervals as error bars. Returns the number of plotted rows."""
    table = pd.read_csv(source)
    plotted = table[(table['class'] == repeat_class) & table.plotted.astype(bool)].copy()
    plotted = plotted.sort_values(['molecular_group', 'length_units'])
    width_pt, height_pt = SMALL_PANEL_SIZE_PT
    fig, ax = plt.subplots(figsize=(width_pt / 72, height_pt / 72))
    fig.subplots_adjust(left=.19, right=.97, bottom=.19, top=.97)
    for group in ('MSI-H', 'MSS'):
        rows = plotted[plotted.molecular_group.eq(group)].sort_values('length_units')
        if rows.empty:
            continue
        if kind == 'rate':
            y = 100 * rows.rate
            lower, upper = 100 * rows.ci_lo, 100 * rows.ci_hi
        else:
            y, lower, upper = rows.mean_abs_shift_units, rows.ci_lo, rows.ci_hi
        ax.errorbar(rows.length_units, y, yerr=[y - lower, upper - y], color=GROUP_COLORS[group],
                    marker='o', markersize=4, linewidth=1.4, elinewidth=.9,
                    capsize=1.6, label=group, clip_on=False)
    ax.set_xlim(*((7, 22) if repeat_class == 'C' else (7, 29)))
    ax.set_xticks(range(8, 22, 2) if repeat_class == 'C' else range(8, 29, 4))
    y_limits = (-5, 100) if kind == 'rate' else (-.4, 8)
    ax.set_ylim(*y_limits)
    ax.set_yticks([0, 25, 50, 75, 100] if kind == 'rate' else [0, 2, 4, 6, 8])
    ax.tick_params(labelsize=9, colors=INK)
    ax.spines['bottom'].set_position(('data', y_limits[0]))
    ax.set_xlabel('germline repeat length (repeat units)', fontsize=9.5, color=INK)
    ax.set_ylabel('germline alleles changed (%)' if kind == 'rate' else 'mean absolute shift\n(repeat units)',
                  fontsize=9.5, color=INK)
    ax.grid(axis='y', color=PANEL_GRID_COLOR, linewidth=.6)
    ax.set_axisbelow(True)
    if kind == 'rate':
        ax.legend(loc='center right', fontsize=7.5, frameon=False, handlelength=1.6)
    if align_x_title:
        ax.xaxis.label.set_va('baseline')
        ax.xaxis.set_label_coords(0.58, X_TITLE_BASELINE_PT / height_pt, transform=fig.transFigure)
    fig.savefig(path, dpi=250)
    plt.close(fig)
    return len(plotted)


def draw_allele_changes(data: Path, out: Path) -> None:
    """Figures 3a and S5a (tables) and the by-length panels 3b, 3c, S5b and S5c."""
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    summary = pd.read_csv(data / 'figures/fig3a_summary.csv')
    write_allele_change_table(summary, 'C', output_path(out, 'tables/fig3a_allele_changes_c.tex'), 'tab-f3a_c')
    write_allele_change_table(summary, 'AC', output_path(out, 'tables/figS5a_allele_changes_ac.tex'),
                              'tab-s6a_ac')
    change_rate = data / 'figures/fig3b_change_rate_by_length.csv'
    mean_shift = data / 'figures/fig3c_mean_shift_by_length.csv'
    rows = {
        '3b': draw_by_length_panel('C', 'rate', change_rate,
                                   output_path(out, 'figures/fig3b_change_rate_by_length.pdf')),
        '3c': draw_by_length_panel('C', 'shift', mean_shift,
                                   output_path(out, 'figures/fig3c_mean_shift_by_length.pdf'),
                                   align_x_title=True),
        'S5b': draw_by_length_panel('AC', 'rate', change_rate,
                                    output_path(out, 'figures/figS5b_ac_change_rate_by_length.pdf')),
        'S5c': draw_by_length_panel('AC', 'shift', mean_shift,
                                    output_path(out, 'figures/figS5c_ac_mean_shift_by_length.pdf')),
    }
    print('Figure 3b/3c/S5b/S5c rows', rows)


def draw_range_bar_endpoints(data: Path, out: Path) -> None:
    """Figure 3d: C loci shifted under R and R2, one gray line per biopsy, with a range bar per group labeled by its
    lowest and highest values."""
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    rates = pd.read_csv(data / 'figures/fig3d_r_vs_r2.csv', float_precision='round_trip')
    rates = rates[rates['class'] == 'C']
    fig, ax = plt.subplots(figsize=(3.1, 2.3))
    fig.subplots_adjust(left=0.19, right=0.97, bottom=0.19, top=0.97)
    ax.set(xlim=(-0.54, 1.54), ylim=(-0.05, 1))
    ax.set_xticks([0, 1], ['R', 'R₂'])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0, symbol=''))
    ax.tick_params(labelsize=9, colors=INK)
    ax.tick_params(axis='x', labelsize=11.5, pad=1.22)
    ax.set_xlabel('Shift criterion', fontsize=9.5, color=INK, va='baseline')
    ax.xaxis.set_label_coords(0.58, X_TITLE_BASELINE_PT / 165.6, transform=fig.transFigure)
    ax.set_ylabel('C loci shifted (%)', fontsize=9.5, color=INK)
    ax.spines[['right', 'top']].set_visible(False)
    ax.spines['bottom'].set_position(('data', -0.05))
    ax.grid(axis='y', color=PANEL_GRID_COLOR, linewidth=0.6)
    ax.set_axisbelow(True)
    for rate_r, rate_r2 in zip(rates.rate_R, rates.rate_R2):
        ax.plot([0, 1], [rate_r, rate_r2], color='#b4b4b4', linewidth=0.45, solid_capstyle='butt', zorder=2)
    for group in ('MSS', 'MSI-H'):
        color = GROUP_COLORS[group]
        group_rates = rates[rates.molecular_group == group]
        columns = [group_rates.rate_R.tolist(), group_rates.rate_R2.tolist()]
        lows = [min(column) for column in columns]
        highs = [max(column) for column in columns]
        ax.bar([0, 1], [high - low for low, high in zip(lows, highs)], bottom=lows,
               width=0.14, color=color, alpha=0.30, linewidth=0, zorder=1)
        for x, values in enumerate(columns):
            ax.scatter([x] * len(values), values, s=9, color=color, linewidths=0, zorder=3)
            for value in (lows[x], highs[x]):
                ax.annotate(f'{value * 100:.0f}', (x, value), xytext=(-8 if x == 0 else 8, 0),
                            textcoords='offset points', ha='right' if x == 0 else 'left',
                            va='center', fontsize=8, color=color)
    fig.savefig(output_path(out, 'figures/fig3d_r_vs_r2.pdf'))
    plt.close(fig)
    print('Figure 3d pairs', len(rates))


def draw_ac_r_to_r2(data: Path, out: Path) -> None:
    """Figure S5d: each biopsy's share of AC loci shifted under R2 against R, on log-linear axes with zero gutters
    (bottom: none shifted under R2, left: none under R, corner: neither)."""
    def draw_dot(ax, x, y, color, z):
        ax.scatter(x, y, marker='o', c=color, edgecolors='white', s=R_TO_R2_DOT_AREA, linewidths=1.0 * R_TO_R2_SCALE,
                   zorder=z + 1)

    plt.rcParams.update(SCATTER_RCPARAMS)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'figure.facecolor': 'white',
                         'savefig.facecolor': 'white',
                         'axes.linewidth': SCATTER_RCPARAMS['axes.linewidth'] * R_TO_R2_SCALE,
                         'xtick.major.width': 0.8 * R_TO_R2_SCALE, 'ytick.major.width': 0.8 * R_TO_R2_SCALE})
    biopsies = pd.read_csv(data / 'figures/fig3d_r_vs_r2.csv').query("`class` == 'AC'").reset_index(drop=True)
    biopsies['x'], biopsies['y'] = biopsies.rate_R, biopsies.rate_R2
    biopsies['color'] = biopsies.molecular_group.map(GROUP_COLORS)
    r_zero, r2_zero = biopsies.x.eq(0).to_numpy(), biopsies.y.eq(0).to_numpy()
    forward, inverse = make_loglin_funcs(thresh=R_TO_R2_LOG_THRESHOLD, floor=R_TO_R2_LOG_FLOOR)
    axis_max = 1.0 * 1.1
    scaled_min, scaled_max = float(forward(np.array([R_TO_R2_AXIS_MIN]))[0]), float(forward(np.array([axis_max]))[0])
    gutter_width = 2 * R_TO_R2_PAD + (R_TO_R2_LEFT_COLUMNS - 1) * R_TO_R2_PITCH
    gutter_height = 2 * R_TO_R2_BOTTOM_PAD + (R_TO_R2_BOTTOM_ROWS - 1) * R_TO_R2_PITCH
    main_width = R_TO_R2_RIGHT - R_TO_R2_LEFT - gutter_width - R_TO_R2_GAP
    main_height = R_TO_R2_TOP - R_TO_R2_BOTTOM - gutter_height - R_TO_R2_GAP

    def to_points(values, length):
        return (forward(np.asarray(values, float)) - scaled_min) / (scaled_max - scaled_min) * length

    fig = plt.figure(figsize=(R_TO_R2_PAGE_WIDTH / 72, R_TO_R2_PAGE_HEIGHT / 72))

    def add_axes(x0, y0, width, height, **kwargs):
        return fig.add_axes([x0 / R_TO_R2_PAGE_WIDTH, y0 / R_TO_R2_PAGE_HEIGHT, width / R_TO_R2_PAGE_WIDTH,
                             height / R_TO_R2_PAGE_HEIGHT], **kwargs)

    ax = add_axes(R_TO_R2_LEFT + gutter_width + R_TO_R2_GAP, R_TO_R2_BOTTOM + gutter_height + R_TO_R2_GAP, main_width,
                  main_height)
    ax.set_xscale('function', functions=(forward, inverse))
    ax.set_yscale('function', functions=(forward, inverse))
    ax.set_xlim(R_TO_R2_AXIS_MIN, axis_max)
    ax.set_ylim(R_TO_R2_AXIS_MIN, axis_max)
    left_axes = add_axes(R_TO_R2_LEFT, R_TO_R2_BOTTOM + gutter_height + R_TO_R2_GAP, gutter_width, main_height,
                         sharey=ax)
    bottom_axes = add_axes(R_TO_R2_LEFT + gutter_width + R_TO_R2_GAP, R_TO_R2_BOTTOM, main_width, gutter_height,
                           sharex=ax)
    corner_axes = add_axes(R_TO_R2_LEFT, R_TO_R2_BOTTOM, gutter_width, gutter_height)
    left_axes.set_xlim(0, gutter_width)
    corner_axes.set_xlim(0, gutter_width)
    bottom_axes.set_ylim(0, gutter_height)
    corner_axes.set_ylim(0, gutter_height)

    ax.set_facecolor('#FFFFFF')
    ax.grid(True, alpha=0.3, color=SCATTER_GRID_COLOR, linewidth=0.8 * R_TO_R2_SCALE)
    main_panel = biopsies[~r_zero & ~r2_zero]
    draw_order = main_panel.sort_values('molecular_group', ascending=False, kind='stable')   # MSI-H on top
    for k, biopsy in enumerate(draw_order.itertuples()):
        draw_dot(ax, biopsy.x, biopsy.y, biopsy.color, 3 + 3 * k)
    ax.plot([R_TO_R2_AXIS_MIN, axis_max], [R_TO_R2_AXIS_MIN, axis_max], ls='--', color='gray', lw=1 * R_TO_R2_SCALE,
            alpha=0.5, zorder=1)
    ax.axvline(R_TO_R2_LOG_THRESHOLD, color='#aaaaaa', lw=.6 * R_TO_R2_SCALE, alpha=.55, zorder=1)
    ax.axhline(R_TO_R2_LOG_THRESHOLD, color='#aaaaaa', lw=.6 * R_TO_R2_SCALE, alpha=.55, zorder=1)
    ax.tick_params(which='both', left=False, bottom=False, labelleft=False, labelbottom=False)

    gutter_grid = dict(alpha=0.3, color=SCATTER_GRID_COLOR, linewidth=0.8 * R_TO_R2_SCALE)
    style_gutter(left_axes, 'y', **gutter_grid)
    style_gutter(bottom_axes, 'x', **gutter_grid)
    style_gutter(corner_axes, None)
    threshold_line = dict(color='k', linewidth=0.8 * R_TO_R2_SCALE, alpha=0.3, zorder=2)
    left_axes.axhline(R_TO_R2_LOG_THRESHOLD, **threshold_line)
    bottom_axes.axvline(R_TO_R2_LOG_THRESHOLD, **threshold_line)
    bottom_gutter = biopsies[r2_zero & ~r_zero].sort_values('x', kind='stable').copy()
    levels = np.linspace(R_TO_R2_BOTTOM_PAD, gutter_height - R_TO_R2_BOTTOM_PAD, R_TO_R2_BOTTOM_ROWS)
    bottom_gutter['y'] = spread_rows(np.asarray(to_points(bottom_gutter.x, main_width)), levels, R_TO_R2_PITCH)
    for k, biopsy in enumerate(bottom_gutter.itertuples()):
        draw_dot(bottom_axes, biopsy.x, biopsy.y, biopsy.color, 3 + 3 * k)
    left_gutter = biopsies[r_zero & ~r2_zero]
    for k, biopsy in enumerate(left_gutter.itertuples()):
        draw_dot(left_axes, R_TO_R2_PAD + (k % R_TO_R2_LEFT_COLUMNS) * R_TO_R2_PITCH, biopsy.y, biopsy.color, 3 + 3 * k)
    corner = biopsies[r_zero & r2_zero].sort_values('biopsy').reset_index(drop=True)
    n_columns = R_TO_R2_LEFT_COLUMNS if len(corner) <= R_TO_R2_LEFT_COLUMNS * R_TO_R2_BOTTOM_ROWS \
        else int(np.ceil(np.sqrt(len(corner))))
    n_rows = int(np.ceil(len(corner) / n_columns))
    pitch_x = min((gutter_width - 2 * R_TO_R2_PAD) / max(n_columns - 1, 1), R_TO_R2_PITCH)
    pitch_y = min((gutter_height - 2 * R_TO_R2_BOTTOM_PAD) / max(n_rows - 1, 1), R_TO_R2_PITCH)
    for k, biopsy in enumerate(corner.itertuples()):
        draw_dot(corner_axes, R_TO_R2_PAD + (k % n_columns) * pitch_x, R_TO_R2_BOTTOM_PAD + (k // n_columns) * pitch_y,
                 biopsy.color, 3 + 3 * k)

    ticks = sorted({0.005, 0.01, 0.02, 0.05, R_TO_R2_LOG_THRESHOLD, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0})
    percent = percent_formatter()
    tick_formatter = FuncFormatter(lambda v, pos: '' if any(abs(v - hide) < 1e-12 for hide in R_TO_R2_HIDDEN_TICK_LABELS)
                                   else percent(v, pos))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.xaxis.set_major_formatter(tick_formatter)
    ax.yaxis.set_major_formatter(tick_formatter)
    bottom_axes.tick_params(axis='x', labelsize=R_TO_R2_TICK_LABEL_SIZE, labelcolor=INK, length=2.5, pad=2)
    bottom_axes.tick_params(axis='y', left=False, labelleft=False)
    left_axes.tick_params(axis='y', labelsize=R_TO_R2_TICK_LABEL_SIZE, labelcolor=INK, length=2.5, pad=2)
    left_axes.tick_params(axis='x', bottom=False, labelbottom=False)
    corner_axes.set_xticks([gutter_width / 2], ['0%'])
    corner_axes.set_yticks([gutter_height / 2], ['0%'])
    corner_axes.tick_params(labelsize=R_TO_R2_TICK_LABEL_SIZE, labelcolor=INK, length=2.5, pad=2)
    bottom_axes.spines['left'].set_visible(False)
    left_axes.spines['bottom'].set_visible(False)
    break_style = dict(markersize=6 * R_TO_R2_SCALE * 1.4, linestyle='none', color=MID_GRAY, mec=MID_GRAY,
                       mew=0.9 * R_TO_R2_SCALE * 1.4, clip_on=False, zorder=20)
    left_axes.plot([0], [0], transform=left_axes.transAxes, marker=[(-1, -0.6), (1, 0.6)], **break_style)
    bottom_axes.plot([0], [0], transform=bottom_axes.transAxes, marker=[(-0.6, -1), (0.6, 1)], **break_style)
    fig.text((R_TO_R2_LEFT + gutter_width + R_TO_R2_GAP + main_width / 2) / R_TO_R2_PAGE_WIDTH, 3 / R_TO_R2_PAGE_HEIGHT,
             'AC loci shifted (%), R', ha='center', va='bottom', fontsize=9.5, color=INK)
    fig.text(2 / R_TO_R2_PAGE_WIDTH, (R_TO_R2_BOTTOM + R_TO_R2_TOP) / (2 * R_TO_R2_PAGE_HEIGHT),
             'AC loci shifted (%), R₂', ha='left', va='center', rotation=90, fontsize=9.5, color=INK)
    handles = [Line2D([0], [0], ls='none', marker='o', markersize=np.sqrt(R_TO_R2_DOT_AREA),
                      markerfacecolor=GROUP_COLORS[group], markeredgecolor='white',
                      markeredgewidth=1.0 * R_TO_R2_SCALE, label=group) for group in ('MSI-H', 'MSS')]
    ax.legend(handles=handles, loc='upper left', frameon=True, framealpha=1, facecolor='white', edgecolor='none',
              prop={'family': 'DejaVu Sans', 'size': 7.5}, handlelength=1.0, handletextpad=.4, borderpad=.3,
              labelspacing=.3)
    fig.savefig(output_path(out, 'figures/figS5d_ac_r_vs_r2.pdf'), dpi=300)
    plt.close(fig)
    print('Figure S5d', dict(main=int((~r_zero & ~r2_zero).sum()), R2_zero_only=int((r2_zero & ~r_zero).sum()),
                             R_zero_only=int((r_zero & ~r2_zero).sum()), both_zero=int((r_zero & r2_zero).sum())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True, type=Path, help='run directory with base/, intermediate/, figures/')
    parser.add_argument('--out', required=True, type=Path, help='output folder')
    args = parser.parse_args()
    data = check_run_dir(args.data)
    for draw in (draw_allele_changes, draw_range_bar_endpoints, draw_ac_r_to_r2):
        with fresh_style():
            draw(data, args.out)


if __name__ == '__main__':
    main()
