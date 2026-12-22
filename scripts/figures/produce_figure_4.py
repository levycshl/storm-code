#!/usr/bin/env python3
"""Produce Figure 4 and its supplementary figures and tables."""
from __future__ import annotations

import argparse
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

from figure_common import (GROUP_COLORS, INK, KEY_GRAY, MID_GRAY, PANEL_GRID_COLOR,  # before pyplot
                           check_run_dir, fresh_style, output_path)

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from storm.dilution.io import read_dense_grid  # noqa: E402
from storm.paper_constants import LOD_LEVEL, Q_REFERENCE, Z_GATE  # noqa: E402

REFERENCE_N_LOCI, REFERENCE_DEPTH = 600, 300   # the reference measurement size: loci and molecules per locus
EXAMPLE_MSS_BIOPSY, EXAMPLE_MSIH_BIOPSY = 'B53', 'B45'
TICK_SIZE, LABEL_SIZE, LEGEND_SIZE = 7.2, 8.4, 7.0
PANEL_SIZE_PT = (223.2, 165.6)
LIMIT_BOX_Y_MIN, LIMIT_BOX_Y_MAX = .1, 60
# Figure 4d boxes: (group, label, limit column, box center in points)
LIMIT_BOX_COLUMNS = [('MSS', 'Detected', 'OR', 20), ('MSS', 'Classified', 'classified_mss', 64),
                     ('MSI-H', 'Detected', 'OR', 111), ('MSI-H', 'Classified', 'classified_msih', 151)]
LIMIT_BOX_HALF_WIDTH = 10.9

# Tables S3 and S4
MEASUREMENT_SIZE_KEY = ['n_loci', 'n_molecules']
LIMIT_COLUMNS = ['OR', 'R', 'R2', 'classified_msih', 'classified_mss']
TEX_DASH = r'\textemdash{}'
NUMBER_WORDS = {0: 'No', 1: 'One', 2: 'Two', 3: 'Three', 4: 'Four', 5: 'Five', 6: 'Six', 7: 'Seven', 8: 'Eight',
                9: 'Nine', 10: 'Ten', 11: 'Eleven', 12: 'Twelve'}


def read_exact(path: Path) -> pd.DataFrame:
    """read_csv with exact (round-trip) float parsing."""
    return pd.read_csv(path, float_precision='round_trip')


def new_panel():
    """A figure at the shared Figure 4 panel size, margins, ticks and grid."""
    fig, ax = plt.subplots(figsize=(PANEL_SIZE_PT[0] / 72, PANEL_SIZE_PT[1] / 72))
    fig.subplots_adjust(left=.19, right=.97, bottom=.19, top=.97)
    ax.tick_params(labelsize=TICK_SIZE, labelcolor=INK)
    ax.grid(axis='y', color=PANEL_GRID_COLOR, linewidth=.6)
    ax.set_axisbelow(True)
    return fig, ax


def example_curves(data: Path) -> pd.DataFrame:
    """Detection probabilities of the two example biopsies at 600 x 300: the ladder cells of the grid plus the dense
    points."""
    examples = [EXAMPLE_MSS_BIOPSY, EXAMPLE_MSIH_BIOPSY]
    grid = read_exact(data / 'intermediate/dilution_grid.csv.gz')
    ladder = grid[(grid.n_loci == REFERENCE_N_LOCI) & (grid.n_molecules == REFERENCE_DEPTH)
                  & (grid.tumor_fraction > 0) & grid.biopsy.isin(examples)]
    ladder = ladder.rename(columns={'p_sum_detect_R': 'p_sum_detect', 'p_count_detect_R': 'p_count_detect'})[
        ['biopsy', 'tumor_fraction', 'p_sum_detect', 'p_count_detect']].assign(source='ladder')
    dense_source = data / 'intermediate/dilution_grid_dense_cells.parts.json'
    if not (dense_source.exists() or dense_source.is_symlink()):
        dense_source = data / 'intermediate/dilution_grid_dense_cells.csv.gz'
    dense = read_dense_grid(source=dense_source, float_precision='round_trip',
                            usecols=['biopsy', 'n_loci', 'n_molecules', 'tumor_fraction', 'p_sum_detect',
                                     'p_count_detect'])
    dense = dense[(dense.n_loci == REFERENCE_N_LOCI) & (dense.n_molecules == REFERENCE_DEPTH)
                  & dense.biopsy.isin(examples)]
    dense = dense[['biopsy', 'tumor_fraction', 'p_sum_detect', 'p_count_detect']].assign(source='dense')
    return pd.concat([ladder, dense], ignore_index=True).sort_values(['biopsy', 'tumor_fraction'], ignore_index=True)


def two_significant_figures(percent: float) -> str:
    """Two significant figures, rounding half to even on the exact binary value."""
    exact = Decimal(float(percent))
    exponent = exact.adjusted()
    rounded = exact.quantize(Decimal(1).scaleb(exponent - 1), rounding=ROUND_HALF_EVEN)
    exponent = max(exponent, rounded.adjusted())
    return f'{rounded:.{max(0, 1 - exponent)}f}'


def draw_dilution_examples(data: Path, out: Path) -> None:
    """Figures 4a and 4b: detection probability against tumor fraction for the two example biopsies (sum test: solid
    line, circles; count test: dashed line, squares), with the 90% detection limits marked."""
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False})
    curves = example_curves(data)
    limits = read_exact(data / 'intermediate/detection_limits_600x300.csv').set_index('biopsy')
    for letter, biopsy, name in [('a', EXAMPLE_MSS_BIOPSY, 'fig4a_dilution_mss'),
                                 ('b', EXAMPLE_MSIH_BIOPSY, 'fig4b_dilution_msih')]:
        curve = curves[curves.biopsy == biopsy].sort_values('tumor_fraction')
        limit_row = limits.loc[biopsy]
        color = GROUP_COLORS[limit_row.molecular_group]
        x = curve.tumor_fraction.to_numpy() * 100
        fig, ax = new_panel()
        ax.axhline(LOD_LEVEL, color=MID_GRAY, lw=.8, ls=':', zorder=1)
        # lines through every point, markers only at the ladder points
        on_ladder = (curve.source == 'ladder').to_numpy()
        ax.plot(x, curve.p_sum_detect, '-', color=color, lw=1.4, label='sum', clip_on=False, zorder=4)
        ax.plot(x, curve.p_count_detect, '--', color=color, lw=1.4, label='rate', clip_on=False, zorder=2.5)
        ax.plot(x[on_ladder], curve.p_sum_detect.to_numpy()[on_ladder], ls='none', marker='o', color=color, ms=4,
                mfc=color, mew=.8, clip_on=False, zorder=4.01)
        ax.plot(x[on_ladder], curve.p_count_detect.to_numpy()[on_ladder], ls='none', marker='s', color=color,
                ms=4, mfc='white', mew=1, clip_on=False, zorder=2.51)
        ax.set_xscale('log')
        ax.set_xlim(0.08, 65)
        ax.set_xticks([0.1, 1, 10])
        ax.set_xticklabels(['0.1', '1', '10'])
        ax.minorticks_off()
        ax.set_ylim(-.04, 1.04)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.set_yticklabels(['0', '0.25', '0.5', '0.75', '1'])
        ax.spines['bottom'].set_position(('data', -.04))
        ax.text(62, .87, '90%', color=KEY_GRAY, fontsize=LEGEND_SIZE, va='top', ha='right')
        ax.set_xlabel('tumor fraction (%)', fontsize=LABEL_SIZE, color=INK)
        ax.set_ylabel('detection probability', fontsize=LABEL_SIZE, color=INK)
        for value, marker, face, edge_width in [(limit_row.limit_sum, 'o', color, .8),
                                                (limit_row.limit_count, 's', 'white', 1)]:
            ax.plot([value * 100], [LOD_LEVEL], linestyle='None', marker=marker, color=color, markersize=7,
                    markerfacecolor=face, markeredgewidth=edge_width, clip_on=False, zorder=5)
        sum_label = two_significant_figures(limit_row.limit_sum * 100) + '%'
        count_label = two_significant_figures(limit_row.limit_count * 100) + '%'
        handles = [Line2D([], [], color=color, ls='-', marker='o', ms=7, lw=1.4, mfc=color, mew=.8,
                          label=f'sum  {sum_label}'),
                   Line2D([], [], color=color, ls='--', marker='s', ms=7, lw=1.4, mfc='white', mew=1,
                          label=f'count  {count_label}')]
        legend = ax.legend(handles=handles, title='detection limit', title_fontsize=LEGEND_SIZE, alignment='left',
                           fontsize=LEGEND_SIZE, frameon=False, handlelength=2, handletextpad=.5, borderpad=.2,
                           labelspacing=.3, loc='center left' if letter == 'a' else 'lower right',
                           bbox_to_anchor=(0, .60) if letter == 'a' else (1.0, .02))
        legend.get_title().set_color(INK)
        fig.savefig(output_path(out, f'figures/{name}.pdf'))
        plt.close(fig)
        print(f'Figure 4{letter}', 'sum', sum_label, 'count', count_label)


def draw_limit_vs_shift(data: Path, out: Path) -> None:
    """Figure 4c: detection limit (count or sum test, whichever is lower) against C loci shifted for every biopsy whose
    limit was reached; circles where the sum test is lower, open squares where the count test is."""
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False})
    limits = read_exact(data / 'intermediate/detection_limits_600x300.csv')
    reached = limits[limits.reached_or]
    fig, ax = new_panel()
    for group in ('MSS', 'MSI-H'):
        subset = reached[(reached.molecular_group == group) & (reached.winner == 'sum')]
        ax.plot(subset.c_shift_rate * 100, subset.limit_or * 100, ls='none', marker='o', ms=4.4,
                color=GROUP_COLORS[group], mec='white', mew=.5, alpha=1., zorder=3, clip_on=False)
        subset = reached[(reached.molecular_group == group) & (reached.winner == 'count')]
        for j in range(len(subset)):
            one = subset.iloc[[j]]
            z = 4 + .001 * j
            ax.plot(one.c_shift_rate * 100, one.limit_or * 100, ls='none', marker='s', ms=4, mfc='white', mec='none',
                    alpha=1., zorder=z, clip_on=False)
            ax.plot(one.c_shift_rate * 100, one.limit_or * 100, ls='none', marker='s', ms=4, color=GROUP_COLORS[group],
                    mfc='none', mew=1., alpha=1., zorder=z + .0005, clip_on=False)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(0.15, 110)
    ax.set_ylim(0.1, 60)
    ax.minorticks_off()
    ax.set_xticks([0.3, 1, 3, 10, 30, 100])
    ax.set_xticklabels(['0.3', '1', '3', '10', '30', '100'])
    ax.set_yticks([0.1, 0.3, 1, 3, 10, 30])
    ax.set_yticklabels(['0.1', '0.3', '1', '3', '10', '30'])
    ax.set_xlabel('C loci shifted (%)', fontsize=LABEL_SIZE, color=INK)
    ax.set_ylabel('detection limit (%)', fontsize=LABEL_SIZE, color=INK)
    handles = [Line2D([], [], ls='none', marker='o', ms=3.6, color=GROUP_COLORS['MSI-H'], label='MSI-H'),
               Line2D([], [], ls='none', marker='o', ms=3.6, color=GROUP_COLORS['MSS'], label='MSS'),
               Line2D([], [], ls='none', marker='o', ms=3.6, color=KEY_GRAY, label='sum lower'),
               Line2D([], [], ls='none', marker='s', ms=3.6, color=KEY_GRAY, mfc='white', mew=1., label='count lower')]
    ax.legend(handles=handles, loc='lower left', fontsize=LEGEND_SIZE * .9, frameon=False, handlelength=1, ncol=2,
              columnspacing=.9, labelspacing=.3, borderpad=.2, handletextpad=.4)
    fig.savefig(output_path(out, 'figures/fig4c_limit_vs_shift.pdf'))
    plt.close(fig)
    print('Figure 4c', len(reached), 'drawn,', int((~limits.reached_or).sum()), 'unreached omitted')


def draw_limit_boxes(data: Path, out: Path) -> None:
    """Figure 4d: each biopsy's detection and classification limits at 600 x 300, as box plots per group (quartiles
    over all limits, unreached counted as infinite) with one marker per reached limit (circle: sum test lower,
    open square: count test lower) and the medians labeled."""
    page_width, page_height = PANEL_SIZE_PT
    plot_width, plot_height = page_width * .78, page_height * .78

    def median_label(percent):
        digits = 0 if percent >= 10 else 1 if percent >= 1 else 2
        return f'{percent:.{digits}f}%'

    def dot_offsets(values, half_box, diameter):
        """Horizontal offsets (points) that keep dots at the same height apart; heights stay exact."""
        heights = plot_height * np.log(values / LIMIT_BOX_Y_MIN) / np.log(LIMIT_BOX_Y_MAX / LIMIT_BOX_Y_MIN)
        extent = half_box - diameter / 2 - .55
        clearance = diameter + .14
        n_lanes = 1 + int(2 * extent / clearance)
        lanes = np.linspace(-extent, extent, n_lanes)
        last_height = np.full(n_lanes, -np.inf)
        offsets = np.empty(len(heights))
        for i, height in enumerate(heights):
            preferred = extent * (2 * ((.17 + .61803398875 * i) % 1) - 1)
            available = np.flatnonzero(height - last_height >= clearance)
            lane = available[np.argmin(abs(lanes[available] - preferred))]
            offsets[i] = lanes[lane]
            last_height[lane] = height
        return offsets

    def draw_points(ax, center, rows, field, color, half_box):
        percent = rows[field].to_numpy() * 100
        winner = rows.winner.to_numpy()
        footprint = 2.25 if 'count' in winner else 1.9
        dot_x = center + dot_offsets(percent, half_box, footprint)
        for test, marker in [('sum', 'o'), ('count', 's')]:
            selected = winner == test
            if not selected.any():
                continue
            square = marker == 's'
            ax.scatter(dot_x[selected], percent[selected], marker=marker, s=1.8**2 if square else 1.9**2,
                       facecolor='white' if square else color, edgecolor=color if square else 'none',
                       linewidth=.45 if square else 0, zorder=2)

    grid = read_exact(data / 'intermediate/detection_limits_grid.csv')
    reference_size = grid.loc[(grid.n_loci == REFERENCE_N_LOCI) & (grid.n_molecules == REFERENCE_DEPTH)]
    winners = read_exact(data / 'intermediate/detection_limits_600x300.csv')[['biopsy', 'winner']]
    joined = reference_size.merge(winners, on='biopsy')

    plt.rcdefaults()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42,
                         'axes.spines.right': False, 'axes.spines.top': False})
    fig, ax = plt.subplots(figsize=(page_width / 72, page_height / 72))
    fig.subplots_adjust(left=.19, right=.97, bottom=.19, top=.97)
    ax.set(xlim=(0, plot_width), yscale='log', ylim=(LIMIT_BOX_Y_MIN, LIMIT_BOX_Y_MAX))
    ticks = [.1, .3, 1, 3, 10, 30]
    ax.set_yticks(ticks, [str(y) for y in ticks])
    ax.minorticks_off()
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=PANEL_GRID_COLOR, linewidth=.6)
    ax.tick_params(labelsize=TICK_SIZE, labelcolor=INK)
    ax.set_ylabel('tumor fraction (%)', fontsize=LABEL_SIZE, color=INK)
    half_box = LIMIT_BOX_HALF_WIDTH
    for group, _, field, x in LIMIT_BOX_COLUMNS:
        rows = joined.loc[joined.grp == group].sort_values(field, kind='stable')
        values = rows[field].to_numpy() * 100
        finite = values[np.isfinite(values)]
        median = np.median(values)
        color = GROUP_COLORS[group]
        draw_points(ax, x, rows.loc[np.isfinite(values)], field, color, half_box)
        q1, q3 = np.quantile(values, [.25, .75])   # unreached limits count as infinite
        ax.vlines(x, finite[0], q1, color=color, lw=.8, zorder=3)
        ax.vlines(x, q3, finite[-1], color=color, lw=.8, zorder=3)
        ax.hlines([finite[0], finite[-1]], x - 3, x + 3, color=color, lw=.8, zorder=3)
        ax.fill_betweenx([q1, q3], x - half_box, x + half_box, facecolor='none', edgecolor=color, linewidth=.8, zorder=3)
        ax.hlines(median, x - half_box, x + half_box, color=color, lw=1.55, zorder=4)
        label_left = group == 'MSI-H'
        gap = half_box + 2
        ax.annotate(median_label(median), (x - gap if label_left else x + gap, median),
                    ha='right' if label_left else 'left', va='center', color=color, fontsize=7.2)
    ax.set_xticks([column[3] for column in LIMIT_BOX_COLUMNS], [column[1] for column in LIMIT_BOX_COLUMNS])
    ax.tick_params(axis='x', length=0, pad=4)
    for group in ('MSS', 'MSI-H'):
        x = np.mean([center for column_group, _, _, center in LIMIT_BOX_COLUMNS if column_group == group])
        ax.annotate(group, (x, 0), xycoords=ax.get_xaxis_transform(), xytext=(0, -15), textcoords='offset points',
                    ha='center', va='top', color=GROUP_COLORS[group], fontsize=8.4)
    fig.savefig(output_path(out, 'figures/fig4d_limits.pdf'))
    plt.close(fig)
    print('Figure 4d', len(joined), 'biopsies')


def draw_q_band(data: Path, out: Path) -> None:
    """Figure S6. Lines and bands show the median and 10th to 90th percentiles across all
    simulations with defined Q. Filled points mark undiluted biopsies detected by the sum test.
    """
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False})
    band = pd.read_csv(data / 'figures/fig4d_q_band_all.csv')
    band = band[band.drawn]
    undiluted = pd.read_csv(data / 'figures/fig4d_q_undiluted.csv')
    undiluted = undiluted[undiluted.has_estimate]
    fig, ax = new_panel()
    ax.axhline(Q_REFERENCE, color=MID_GRAY, lw=.8, ls=':', zorder=1)
    for group in GROUP_COLORS:
        group_band = band[band.group == group].sort_values('tumor_fraction')
        x = group_band.tumor_fraction * 100
        ax.fill_between(x, np.clip(group_band.q_p10, -.3, 1), np.clip(group_band.q_p90, -.3, 1),
                        color=GROUP_COLORS[group], alpha=.18, lw=0, zorder=2)
        ax.plot(x, np.clip(group_band.q_p50, -.3, 1), color=GROUP_COLORS[group], lw=1.4, zorder=3)
        group_points = undiluted[undiluted.group == group]
        detected, undetected = group_points[group_points.sum_detected], group_points[~group_points.sum_detected]
        ax.plot(detected.tf_estimate * 100, detected.q, ls='none', marker='o', ms=4.4, color=GROUP_COLORS[group],
                mec='white', mew=.5, zorder=4, clip_on=False)
        ax.plot(undetected.tf_estimate * 100, undetected.q, ls='none', marker='o', ms=4.4, mfc='white',
                mec=GROUP_COLORS[group], mew=.9, zorder=4, clip_on=False)
    ax.set_xscale('log')
    ax.set_xlim(.15, 110)
    ax.set_xticks([.3, 1, 3, 10, 30, 100])
    ax.set_xticklabels(['0.3', '1', '3', '10', '30', '100'])
    ax.minorticks_off()
    ax.set_ylim(-.3, 1.)
    ax.set_yticks([-.2, 0, .25, Q_REFERENCE, .5, .75, 1])
    ax.set_yticklabels(['−0.2', '0', '0.25', f'{Q_REFERENCE:g}', '0.5', '0.75', '1'])
    ax.set_xlabel('tumor fraction (%)', fontsize=LABEL_SIZE, color=INK)
    ax.set_ylabel('Q, R$_2$-to-R excess ratio', fontsize=LABEL_SIZE, color=INK)
    msi_high_key = Line2D([], [], ls='none', marker='o', ms=3.6, color=GROUP_COLORS['MSI-H'], label='MSI-H')
    mss_key = Line2D([], [], ls='none', marker='o', ms=3.6, color=GROUP_COLORS['MSS'], label='MSS')
    simulated_key = Line2D([], [], color=INK, lw=1.2, label='dilution median')
    undetected_key = Line2D([], [], ls='none', marker='o', ms=3.6, mfc='white', mec=KEY_GRAY, mew=.9,
                            label='undetected by sum')
    ax.legend(handles=[msi_high_key, mss_key, undetected_key, simulated_key], loc='lower left', fontsize=LEGEND_SIZE * .9,
              frameon=False, handlelength=1.0, ncol=2, columnspacing=.8, labelspacing=.3, borderpad=.2, handletextpad=.4)
    fig.savefig(output_path(out, 'figures/figS6_q_band.pdf'))
    plt.close(fig)
    print('Figure S6', len(undiluted), 'undiluted biopsies,', len(band), 'band rows')


def draw_zq_dilution(data: Path, out: Path) -> None:
    """Figure S7: z_Q of sum-detected simulated samples against tumor fraction (10%, 50% and 90% quantiles per
    group), with the unclassified band |z_Q| < 3.09 shaded."""
    band = read_exact(data / 'figures/zq_percentiles.csv')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.labelsize': 8.4, 'xtick.labelsize': 7.2,
                         'ytick.labelsize': 7.2})
    fig, ax = plt.subplots(figsize=(PANEL_SIZE_PT[0] / 72, PANEL_SIZE_PT[1] / 72))
    fig.subplots_adjust(left=.19, right=.97, bottom=.19, top=.97)
    ax.set_xscale('log')
    ax.set_xlim(.07, 110)
    ax.set_xticks([.1, 1, 10, 100], labels=['0.1', '1', '10', '100'])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel('tumor fraction (%)', color=INK)
    ax.set_ylabel('$z_Q$', color=INK)
    ax.grid(axis='y', color=PANEL_GRID_COLOR, linewidth=.6)
    ax.tick_params(colors=INK)
    ax.set_axisbelow(True)
    ax.axhspan(-Z_GATE, Z_GATE, color='#BBBBBB', alpha=.35, lw=0, zorder=1)
    ax.axhline(0, color=MID_GRAY, lw=.8, ls=':', zorder=2)
    for group, color in GROUP_COLORS.items():
        group_band = band[band.grp == group].sort_values('tumor_fraction')
        x = group_band.tumor_fraction.to_numpy() * 100
        median = group_band.p50.to_numpy()
        ax.fill_between(x, group_band.p10.to_numpy(), group_band.p90.to_numpy(), color=color, alpha=.18, lw=0, zorder=2)
        ax.plot(x, median, color=color, lw=1.4, zorder=3)
    ax.set_yscale('symlog', linthresh=10, linscale=1)
    ax.set_ylim(-60, 300)
    ax.set_yticks([-30, -10, -Z_GATE, 0, Z_GATE, 10, 30, 100, 300],
                  labels=['−30', '−10', '−3.1', '0', '3.1', '10', '30', '100', '300'])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    handles = [Line2D([0], [0], color=GROUP_COLORS[group], lw=1.4, label=group) for group in GROUP_COLORS] \
        + [Line2D([0], [0], marker='s', ls='', color='#BBBBBB', ms=6, alpha=.7, label='unclassified')]
    ax.legend(handles=handles, loc='upper left', fontsize=7, frameon=False, handlelength=1.2, labelspacing=.3,
              borderpad=.2, handletextpad=.5)
    fig.savefig(output_path(out, 'figures/figS7_zq_dilution.pdf'))
    plt.close(fig)
    print('Figure S7', len(band), 'rows')


def median_with_unreached(values: np.ndarray) -> float:
    """Median, with unreached limits (inf) counted as infinite."""
    ordered = np.sort(np.asarray(values, float))
    n_values = len(ordered)
    return float(ordered[n_values // 2]) if n_values % 2 \
        else float((ordered[n_values // 2 - 1] + ordered[n_values // 2]) / 2)


def group_median_limits(limits: pd.DataFrame) -> pd.DataFrame:
    """Median limits (fractions) and reached counts for each group and measurement size."""
    rows = []
    for (group, n_loci, depth), cell in limits.groupby(['grp'] + MEASUREMENT_SIZE_KEY, sort=True):
        row = dict(grp=group, n_loci=int(n_loci), n_molecules=int(depth))
        for column in LIMIT_COLUMNS:
            row[column] = median_with_unreached(cell[column])
            row[column + '_reached'] = int(np.isfinite(cell[column]).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def write_measurement_table(data: Path, path: Path) -> None:
    """Table S3: median detection and classification limits per group at every measurement size."""
    grid_limits = read_exact(data / 'intermediate/detection_limits_grid.csv')
    medians = group_median_limits(grid_limits).set_index(['grp'] + MEASUREMENT_SIZE_KEY)

    def cell(group, n_loci, depth, column):
        value = float(medians.loc[(group, n_loci, depth), column]) * 100
        return TEX_DASH if not np.isfinite(value) else two_significant_figures(value)

    lines = [r'\begingroup', r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{rrrrrr} %#t tab-s3', r'\toprule',
             r'& & \multicolumn{2}{c}{MSI-H} & \multicolumn{2}{c}{MSS} \\',
             r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}',
             r'loci & \shortstack{molecules\\per locus} & detection & classification & detection & classification \\',
             r'\midrule']
    previous_n_loci = None
    for n_loci, depth in sorted(set(zip(grid_limits.n_loci, grid_limits.n_molecules))):
        if previous_n_loci is not None and n_loci != previous_n_loci:
            lines += [r'\arrayrulecolor{black!35}', r'\specialrule{0.3pt}{4pt}{4pt}', r'\arrayrulecolor{black}']
        cells = [str(n_loci) if n_loci != previous_n_loci else '', str(depth),
                 cell('MSI-H', n_loci, depth, 'OR'), cell('MSI-H', n_loci, depth, 'classified_msih'),
                 cell('MSS', n_loci, depth, 'OR'), cell('MSS', n_loci, depth, 'classified_mss')]
        lines.append(' & '.join(cells) + r' \\')
        previous_n_loci = n_loci
    lines += [r'\bottomrule', r'\end{tabular}', r'\endgroup']

    members = read_exact(data / 'intermediate/dilution_grid_members.csv')
    members_per_group = members[members.grid_member.astype(bool)].groupby('grp').biopsy.nunique().to_dict()
    head = (
        '\\begin{table}[htbp]\n'
        '  \\centering\n'
        '  \\captionsetup{font=footnotesize}\n'
        '  \\caption{\\textbf{Median detection and classification limits across measurement sizes.} For each '
        'measurement size, medians within the '
        f"{members_per_group['MSI-H']} MSI-H and {members_per_group['MSS']} MSS biopsies, in percent tumor fraction, "
        'to two significant figures. '
        'Detection requires either the count test or the sum test to pass. '
        'Each detection limit is the lowest tumor fraction at which 90\\% of simulated samples '
        'pass the indicated detection rule. Classification requires 90\\% of all simulated samples jointly to pass the '
        'sum test and receive a classification '
        "matching the biopsy's group: $z_Q>3.09$ for MSI-H or $z_Q<-3.09$ for MSS. Unreached biopsy limits were "
        'retained as infinite when computing medians.} '
        '%#n ts3-n_est_msih ts3-n_est_mss ts3-lod_level ts3-lod_level-2 ts3-z_gate ts3-z_gate-2\n'
        '  \\label{tab:simple-measurement-grid}\n'
        '  \\footnotesize\n')
    tail = ('  \\par\\smallskip\n  \\begin{minipage}{\\linewidth}\n  \\footnotesize\\singlespacing\n'
            '  All values are percent tumor fraction.\\par\n  \\smallskip\n'
            '  \\textemdash{} denotes a median limit not reached within the simulated range.\n'
            '  \\end{minipage}\n\\end{table}\n')
    path.write_text(head + '\n'.join(lines) + '\n' + tail)


def write_no_estimate_table(data: Path, path: Path) -> None:
    """Table S4 and its short section: the biopsies without a tumor-fraction estimate, with their supporting loci,
    C loci passing the paired test, summed excess z and which detection test they passed.

    Rows are grouped (passed neither test and no supporting locus; a supporting locus but no test passed; detected
    without a supporting locus) and sorted by z within each group. The counts in the prose come from the same rows.
    """
    def number_word(k):
        return NUMBER_WORDS.get(int(k), str(int(k)))

    estimates = pd.read_csv(data / 'intermediate/tumor_fraction_estimates.csv')
    classification = pd.read_csv(data / 'intermediate/undiluted_classification.csv')
    n_all = len(estimates)
    no_estimate = estimates[~estimates.has_estimate.astype(bool)][['biopsy', 'molecular_group', 'n_supporting_loci']] \
        .merge(classification[['biopsy', 'k_count', 'z', 'rate_detected', 'sum_detected']], on='biopsy')
    count_detected, sum_detected = no_estimate.rate_detected.astype(bool), no_estimate.sum_detected.astype(bool)
    no_estimate['label'] = ['count and sum' if count and summed else 'count' if count else 'sum' if summed else 'no'
                            for count, summed in zip(count_detected, sum_detected)]
    no_estimate['block'] = [0 if not (count or summed) and n == 0 else 1 if not (count or summed) else 2 if n == 0 else 3
                            for count, summed, n in zip(count_detected, sum_detected, no_estimate.n_supporting_loci)]
    no_estimate = no_estimate.sort_values(['block', 'z'], kind='stable').reset_index(drop=True)
    n_rows = len(no_estimate)
    block_sizes = no_estimate.block.value_counts().reindex([0, 1, 2], fill_value=0)
    groups = sorted(set(no_estimate.molecular_group))
    one_group = len(groups) == 1
    rows = ''.join(f'    {row.biopsy} & {int(row.n_supporting_loci)} & {int(row.k_count)} & ${row.z:.2f}$ & '
                   f'{row.label} \\\\\n' for row in no_estimate.itertuples())
    path.write_text(
        '\\clearpage\n\\subsection{Biopsies without a tumor-fraction estimate}\n\\label{sec:simple-dilution-anchors}\n'
        'A biopsy received an estimate when it passed either detection test at native depth and at least one locus '
        'supported a per-locus estimate '
        '(Methods, Section~\\ref{sec:simple-specimen-detection}). '
        f'{number_word(n_rows)} of the {n_all} biopsies{", all " + groups[0] if one_group else ""}, lacked one or both. '
        f'{number_word(block_sizes[0])} had neither. '
        f'{number_word(block_sizes[1])} had one supporting locus each but passed neither detection test. '
        f'{number_word(block_sizes[2])} were detected but had no locus where the model and the '
        f'paired test agreed on a shift. Table~\\ref{{tab:simple-no-estimate}} lists the '
        f'{number_word(n_rows).lower()}. %#n ts4-n_noest ts4-n_patients ts4-tf_nosup_undet ts4-tf_native_undet '
        'ts4-tf_nosup_det\n\n'
        '\\begin{table}[!htbp]\n  \\centering\\footnotesize\n'
        '  \\caption[Biopsies without a tumor-fraction estimate]{\\textbf{Biopsies without a tumor-fraction estimate.} '
        'Supporting loci are C '
        'loci with concordant paired-test and model shift calls and at least one modeled non-germline copy. Detection '
        'at native depth used all eligible '
        'C loci: the count test requires at least three loci passing their individual cutoff, and the sum test '
        'requires $z>3.09$.'
        + (f' All {number_word(n_rows).lower()} biopsies are {groups[0]}.' if one_group else '') + '}'
        ' %#n ts4-rate_test_k ts4-z_gate ts4-n_noest_mss\n'
        '  \\label{tab:simple-no-estimate}\n  \\begin{tabular}{lrrrl} %#t tab-s4\n    \\toprule\n'
        '    Biopsy & Supporting loci & C loci passing the paired test & Summed excess $z$ & Detected \\\\\n'
        '    \\midrule\n' + rows +
        '    \\bottomrule\n  \\end{tabular}\n\\end{table}\n')
    print('Table S4', n_rows, 'rows', block_sizes.to_dict())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True, type=Path, help='run directory with base/, intermediate/, figures/')
    parser.add_argument('--out', required=True, type=Path, help='output folder')
    args = parser.parse_args()
    data, out = check_run_dir(args.data), args.out

    with fresh_style():
        draw_dilution_examples(data, out)
    with fresh_style():
        draw_limit_vs_shift(data, out)
    with fresh_style():
        draw_limit_boxes(data, out)
    with fresh_style():
        draw_q_band(data, out)
    with fresh_style():
        draw_zq_dilution(data, out)
    write_measurement_table(data, output_path(out, 'tables/table_s3_measurement_grid.tex'))
    write_no_estimate_table(data, output_path(out, 'tables/table_s4_no_estimate.tex'))


if __name__ == '__main__':
    main()
