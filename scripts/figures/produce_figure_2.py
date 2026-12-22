#!/usr/bin/env python3
"""Produce Figure 2 and Supplementary Figures S4 and S8."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from figure_common import (CLASS_COLORS, DOT_SIZE, GRID_COLOR, INK, KEY_GRAY, MID_GRAY,  # before pyplot
                           SCATTER_RCPARAMS, check_run_dir, fresh_style, make_loglin_funcs, output_path,
                           percent_formatter, spread_rows, style_gutter)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea, VPacker  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

from storm.paper_constants import FISHER_BUDGET  # noqa: E402

PLOT_GROUP_COLORS = {'dMMR': '#C8102E', 'MSH6 loss': '#F08A1D', 'MSH2 loss': '#E6B800', 'pMMR': '#2E6FB7',
                     'POLE': '#3BC4F0'}
RARE_GROUPS = {'MSH6 loss', 'MSH2 loss', 'POLE'}   # drawn with larger markers
MARKERS = {'circle': 'o', 'square': 's'}

# Figure 2a (sizes in points)
ECDF_FIGURE_WIDTH_PT, ECDF_FIGURE_HEIGHT_PT = 171.66666666666666, 294.3333333333333
ECDF_AXES_BOTTOM_PT, ECDF_AXES_TOP_PT = 40.0, 279.3333333333333
ECDF_LEFT_MARGIN_PT, ECDF_RIGHT_MARGIN_PT = 38, 4
ECDF_ANNOTATION_SIZE, ECDF_TICK_SIZE, ECDF_LABEL_SIZE = 8.0, 7.9, 8.4
ECDF_CUTOFF_MARKER_AREA, ECDF_CUTOFF_MARKER_LINEWIDTH = 30.0, 1.1
ECDF_Y_PAD = .03
ECDF_FLOOR = -8   # log10 p-values below this are drawn at the axis floor
ECDF_GROUPS = [('MSS', 'pMMR'), ('MSI-H', 'dMMR')]   # (group, IHC label)
ECDF_CLASS_STYLES = [('C', '-'), ('AC', '--')]
ECDF_LABEL_OFFSETS = {('MSS', 'AC'): 3.5, ('MSI-H', 'C'): 6}   # points above the cutoff level; others 8

# Figure 2b (sizes in points)
RATES_MARKER_SCALE = 1.5
RATES_PAGE_WIDTH = 578.6666666666666 + 42.0
RATES_PAGE_HEIGHT = 588.6666666666666
RATES_LEFT, RATES_RIGHT, RATES_TOP, RATES_BOTTOM = 94.0, 558.6666666666666, 558.6666666666666, 94.0
RATES_PITCH = 9.5 * RATES_MARKER_SCALE        # center-to-center spacing of gutter markers
RATES_PAD = 6.5 * RATES_MARKER_SCALE          # from a gutter's outer axis to the first row of centers
RATES_GAP = 5.0                               # gap between a gutter and the main panel
RATES_LEFT_COLUMNS = 3                        # columns in the left gutter and the corner cell
RATES_BOTTOM_ROWS = 5                         # rows in the bottom gutter
RATES_BOTTOM_PAD = 5.5 * RATES_MARKER_SCALE
RATES_LOG_THRESHOLD, RATES_LOG_FLOOR = 0.10, 1e-4
RATES_AXIS_MIN = 0.001
RATES_DRAW_RANK = {'pMMR': 0, 'POLE': 1, 'dMMR': 2, 'MSH6 loss': 3, 'MSH2 loss': 3}
RATES_KEY_SCALE = 0.925
RATES_KEY_GRAY_TEXT = '#7a7a7a'
RATES_TICK_SIZE, RATES_AXIS_LABEL_SIZE, RATES_LEGEND_SIZE = 16, 17, 16.0

# Figure S4
DENSITY_NEVER_SHIFTED_COLOR = '#B5B5B5'

# Figure S8
WGS_TICK_SIZE, WGS_LABEL_SIZE, WGS_KEY_SIZE, WGS_TITLE_SIZE = 6.8, 7.2, 6.6, 7.2
# label offsets (points) and alignment for the two IHC-discordant biopsies
WGS_BURDEN_LABEL_OFFSETS = {'initially_pmmr': (-22, 14, 'right'), 'dmmr_and_mss': (16, -10, 'left')}
WGS_MSISENSOR_LABEL_OFFSETS = {'C': {'initially_pmmr': (-22, 12, 'right'), 'dmmr_and_mss': (-4, 24, 'left')},
                               'AC': {'initially_pmmr': (-20, 18, 'right'), 'dmmr_and_mss': (1, 34, 'left')}}
WGS_MARKER_AREA = 16.0
WGS_DRAW_ORDER = ['pMMR', 'POLE', 'dMMR', 'MSH6 loss', 'MSH2 loss']


STANDALONE_TEX = r"""\documentclass[border=0pt]{standalone}
\usepackage{graphicx}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\begin{document}
\setlength{\unitlength}{1bp}%%
\begin{picture}(%(width).9f,%(height).9f)
\put(0,0){\includegraphics[width=%(width).9fbp]{%(panel)s}}
\end{picture}%%
\end{document}
"""


def export_with_pdflatex(fig, destination: Path, width_pt: float, height_pt: float, panel_name: str, tex_name: str,
                         **savefig_options) -> None:
    """Save a figure through a standalone LaTeX page (Helvetica, T1 encoding) built by pdflatex.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure, saved as a PDF and placed on the page.
    destination : Path
        Where the PDF made by pdflatex is copied.
    width_pt, height_pt : float
        Page size in points; the figure is scaled to the page width.
    panel_name, tex_name : str
        File names of the figure PDF and the TeX source in the temporary build folder; they appear in the output.
    **savefig_options
        Passed to ``fig.savefig``.
    """
    with tempfile.TemporaryDirectory(prefix='storm-fig-tex-') as build_folder:
        tex_file = Path(build_folder) / tex_name
        tex_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(tex_file.parent / panel_name, **savefig_options)
        tex_file.write_text(STANDALONE_TEX % dict(width=width_pt, height=height_pt, panel=panel_name))
        subprocess.run(['pdflatex', '-halt-on-error', '-interaction=nonstopmode', tex_file.name],
                       cwd=tex_file.parent, check=True, capture_output=True)
        shutil.copyfile(tex_file.with_suffix('.pdf'), destination)


def draw_fisher_ecdf(data: Path, out: Path) -> None:
    """Figure 2a: ECDFs of the per-locus Fisher p-values of the two example biopsies, with the loci past the cutoff
    0.1 / loci for each curve."""
    points = pd.read_csv(data / 'figures/fig2a_fisher_ecdf_points.csv')
    calls = pd.read_csv(data / 'intermediate/paired_test_calls.csv.gz',
                        usecols=['biopsy', 'class', 'log10_p_R'], float_precision='round_trip')
    group_of = dict(zip(points.biopsy, points.molecular_group))
    example_calls = calls[calls.biopsy.isin(group_of)].copy()
    example_calls['group'] = example_calls.biopsy.map(group_of)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'xtick.labelsize': ECDF_TICK_SIZE,
                         'ytick.labelsize': ECDF_TICK_SIZE, 'text.color': INK, 'axes.labelcolor': INK,
                         'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    figure_width = ECDF_FIGURE_WIDTH_PT / 72
    figure_height = ECDF_FIGURE_HEIGHT_PT / 72
    left_margin, right_margin = ECDF_LEFT_MARGIN_PT / 72, ECDF_RIGHT_MARGIN_PT / 72
    fig, ax = plt.subplots(figsize=(figure_width, figure_height))
    fig.subplots_adjust(left=left_margin / figure_width, right=1 - right_margin / figure_width,
                        bottom=ECDF_AXES_BOTTOM_PT / ECDF_FIGURE_HEIGHT_PT, top=ECDF_AXES_TOP_PT / ECDF_FIGURE_HEIGHT_PT)
    summaries = []
    for group, ihc_label in ECDF_GROUPS:
        color = PLOT_GROUP_COLORS[ihc_label]
        for repeat_class, line_style in ECDF_CLASS_STYLES:
            rows = example_calls[example_calls.group.eq(group) & example_calls['class'].eq(repeat_class)]
            log10_p = rows.log10_p_R.to_numpy()
            n_loci = len(rows)
            log10_cutoff = np.log10(FISHER_BUDGET / n_loci)
            n_shifted = int(np.count_nonzero(log10_p <= log10_cutoff))
            unique, counts = np.unique(log10_p, return_counts=True)
            cumulative = np.cumsum(counts) / n_loci
            x = np.r_[float(ECDF_FLOOR), unique[unique > ECDF_FLOOR]]
            y = np.r_[np.mean(log10_p <= ECDF_FLOOR), cumulative[unique > ECDF_FLOOR]]
            ax.step(x, y, where='post', lw=1.2, color=color, linestyle=line_style, zorder=3, clip_on=False)
            ax.scatter([ECDF_FLOOR], [y[0]], s=7, color=color, zorder=5, clip_on=False)
            ax.hlines(n_shifted / n_loci, ECDF_FLOOR, log10_cutoff, color=color, ls=':', lw=.6, alpha=.5, zorder=1)
            ax.scatter([log10_cutoff], [n_shifted / n_loci], s=ECDF_CUTOFF_MARKER_AREA, facecolors='white',
                       edgecolors=color, linewidths=ECDF_CUTOFF_MARKER_LINEWIDTH, zorder=5, clip_on=False)
            ax.annotate(f'{ihc_label}, {repeat_class}: {n_shifted}/{n_loci}', xy=(ECDF_FLOOR, n_shifted / n_loci),
                        xytext=(3, ECDF_LABEL_OFFSETS.get((group, repeat_class), 8)), textcoords='offset points',
                        ha='left', va='bottom', fontsize=ECDF_ANNOTATION_SIZE, linespacing=1.1, color=color,
                        weight='normal', zorder=6, bbox=dict(facecolor='white', edgecolor='none', pad=.6))
            summaries.append((group, repeat_class, n_shifted, n_loci))
    ax.set_xlim(ECDF_FLOOR, np.log10(1.2))
    ax.set_ylim(-ECDF_Y_PAD, 1.045)
    ax.set_xticks([-8, -6, -4, -2, 0], [r'$\leq10^{-8}$', r'$10^{-6}$', r'$10^{-4}$', r'$10^{-2}$', '1'])
    ax.set_yticks(np.arange(0, 1.01, .2))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel('Fisher exact p-value', labelpad=5, fontsize=ECDF_LABEL_SIZE)
    fig.text(1 / (figure_width * 72), (ECDF_AXES_BOTTOM_PT + ECDF_AXES_TOP_PT) / (2 * figure_height * 72),
             'cumulative fraction of loci', rotation=90, ha='left', va='center', fontsize=ECDF_LABEL_SIZE)
    ax.tick_params(axis='y', pad=2)
    ax.spines[['top', 'right']].set_visible(False)
    for side in ['bottom', 'left']:
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(.6)
    ax.tick_params(width=.6, color=INK)
    ax.grid(axis='y', color=GRID_COLOR, lw=.5, zorder=0)
    export_with_pdflatex(fig, output_path(out, 'figures/fig2a_fisher_ecdf.pdf'), ECDF_FIGURE_WIDTH_PT,
                         ECDF_FIGURE_HEIGHT_PT, 'panel_a_ecdf.pdf', 'figure2a_ecdf.tex')
    plt.close(fig)
    print('Figure 2a', summaries)


def first_free_rows(positions: np.ndarray, pitch: float) -> np.ndarray:
    """Row for each point: the first row whose last marker is at least one pitch away (positions in points)."""
    rows = np.empty(len(positions), int)
    last_in_row = []
    for i in np.argsort(positions, kind='stable'):
        for row in range(len(last_in_row) + 1):
            if row == len(last_in_row):
                last_in_row.append(positions[i])
                rows[i] = row
                break
            if positions[i] - last_in_row[row] >= pitch:
                last_in_row[row] = positions[i]
                rows[i] = row
                break
    return rows


def read_biopsy_rates(data: Path) -> pd.DataFrame:
    """figures/fig2b_biopsy_rates.csv with a marker, fill and color for each biopsy."""
    rates = pd.read_csv(data / 'figures/fig2b_biopsy_rates.csv', float_precision='round_trip')
    return pd.DataFrame({'biopsy': rates.biopsy, 'group': rates.molecular_group, 'c_rate': rates.c_shift_rate,
                         'ac_rate': rates.ac_shift_rate, 'is_discordant': rates.ihc_discordant.astype(bool),
                         'marker': rates.marker.map(MARKERS), 'hollow': rates.unfilled_benign.astype(bool),
                         'color': rates.plot_group.map(PLOT_GROUP_COLORS)})


def draw_shifted_rates(data: Path, out: Path) -> None:
    """Figure 2b: C loci shifted against AC loci shifted for every biopsy.

    Log-linear axes with zero gutters (bottom: no AC loci shifted, left: no C loci shifted, corner: neither), circles
    for endometrial and squares for ovarian, benign biopsies unfilled. The IHC-discordant biopsies are labeled; the two
    MSI-H biopsies that were initially pMMR on IHC are drawn in the pMMR blue, on top.
    """
    def draw_biopsy(ax, x, y, biopsy, z):
        size = DOT_SIZE * RATES_MARKER_SCALE ** 2 * (1.25 ** 2 if biopsy.big else 1.0)
        if biopsy.hollow:
            ax.scatter(x, y, marker=biopsy.marker, facecolors='white', edgecolors=biopsy.color, s=size, linewidths=1.8,
                       zorder=z)
        else:
            ax.scatter(x, y, marker=biopsy.marker, c=biopsy.color, edgecolors='white', s=size, linewidths=1.0, zorder=z)

    plt.rcParams.update(SCATTER_RCPARAMS)
    plt.rcParams.update({'xtick.major.size': 6, 'ytick.major.size': 6, 'xtick.major.width': 1.1, 'ytick.major.width': 1.1})
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.edgecolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                         'text.color': INK, 'axes.labelcolor': INK})
    plt.rcParams.update({'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'savefig.bbox': 'standard'})
    biopsies = read_biopsy_rates(data)
    initially_pmmr = biopsies.is_discordant & biopsies.group.eq('MSI-H')
    biopsies.loc[initially_pmmr, 'color'] = PLOT_GROUP_COLORS['pMMR']
    color_rank = {PLOT_GROUP_COLORS[group]: rank for group, rank in RATES_DRAW_RANK.items()}
    biopsies['rank'] = [color_rank[color] + (5 if discordant else 0)
                        for color, discordant in zip(biopsies.color, biopsies.is_discordant)]
    biopsies.loc[initially_pmmr, 'rank'] = biopsies['rank'].max() + 1
    rare_colors = {PLOT_GROUP_COLORS[group] for group in RARE_GROUPS}
    biopsies['big'] = [color in rare_colors for color in biopsies.color]
    c_zero, ac_zero = biopsies.c_rate.eq(0).to_numpy(), biopsies.ac_rate.eq(0).to_numpy()
    counts = dict(ac_zero_only=int((ac_zero & ~c_zero).sum()), c_zero_only=int((c_zero & ~ac_zero).sum()),
                  both_zero=int((c_zero & ac_zero).sum()), neither=int((~c_zero & ~ac_zero).sum()))

    forward, inverse = make_loglin_funcs(thresh=RATES_LOG_THRESHOLD, floor=RATES_LOG_FLOOR)
    axis_max = max(max(biopsies.c_rate.max(), biopsies.ac_rate.max()) * 1.1, RATES_LOG_THRESHOLD * 1.5)
    scaled_min, scaled_max = float(forward(np.array([RATES_AXIS_MIN]))[0]), float(forward(np.array([axis_max]))[0])

    # the bottom gutter is as high as the left gutter is wide
    gutter_width = 2 * RATES_PAD + (RATES_LEFT_COLUMNS - 1) * RATES_PITCH
    gutter_height = gutter_width
    main_width = RATES_RIGHT - RATES_LEFT - gutter_width - RATES_GAP
    main_height = RATES_TOP - RATES_BOTTOM - gutter_height - RATES_GAP

    def to_points(values, length):
        return (forward(np.asarray(values, float)) - scaled_min) / (scaled_max - scaled_min) * length

    bottom_gutter = biopsies[ac_zero & ~c_zero].copy()
    levels = np.linspace(RATES_BOTTOM_PAD, gutter_height - RATES_BOTTOM_PAD, RATES_BOTTOM_ROWS)
    bottom_gutter = bottom_gutter.sort_values('c_rate', kind='stable')
    bottom_gutter['xpt'] = np.asarray(to_points(bottom_gutter.c_rate, main_width))
    bottom_gutter['y'] = spread_rows(bottom_gutter.xpt.to_numpy(), levels, RATES_PITCH)
    # upper left first, lower right last, so every overlap runs the same way
    bottom_gutter = bottom_gutter.iloc[np.argsort((bottom_gutter.xpt - bottom_gutter.y).to_numpy(), kind='stable')]
    corner = biopsies[ac_zero & c_zero].sort_values(['marker', 'biopsy']).copy()
    corner['col'] = np.arange(len(corner)) % RATES_LEFT_COLUMNS
    corner['row'] = np.arange(len(corner)) // RATES_LEFT_COLUMNS
    left_gutter = biopsies[c_zero & ~ac_zero].copy()
    left_gutter['row'] = first_free_rows(to_points(left_gutter.ac_rate, main_height), RATES_PITCH)

    fig = plt.figure(figsize=(RATES_PAGE_WIDTH / 72, RATES_PAGE_HEIGHT / 72))

    def add_axes(x0, y0, width, height, **kwargs):
        return fig.add_axes([x0 / RATES_PAGE_WIDTH, y0 / RATES_PAGE_HEIGHT, width / RATES_PAGE_WIDTH,
                             height / RATES_PAGE_HEIGHT], **kwargs)

    ax = add_axes(RATES_LEFT + gutter_width + RATES_GAP, RATES_BOTTOM + gutter_height + RATES_GAP, main_width,
                  main_height)
    ax.set_xscale('function', functions=(forward, inverse))
    ax.set_yscale('function', functions=(forward, inverse))
    ax.set_xlim(RATES_AXIS_MIN, axis_max)
    ax.set_ylim(RATES_AXIS_MIN, axis_max)
    left_axes = add_axes(RATES_LEFT, RATES_BOTTOM + gutter_height + RATES_GAP, gutter_width, main_height, sharey=ax)
    bottom_axes = add_axes(RATES_LEFT + gutter_width + RATES_GAP, RATES_BOTTOM, main_width, gutter_height, sharex=ax)
    corner_axes = add_axes(RATES_LEFT, RATES_BOTTOM, gutter_width, gutter_height)
    left_axes.set_xlim(0, gutter_width)   # the free gutter axes are in points
    corner_axes.set_xlim(0, gutter_width)
    bottom_axes.set_ylim(0, gutter_height)
    corner_axes.set_ylim(0, gutter_height)

    # main panel
    ax.set_facecolor('#FFFFFF')
    ax.grid(True, alpha=1.0, color=GRID_COLOR, linestyle='-', linewidth=0.8)
    main_panel = biopsies[~c_zero & ~ac_zero]
    for k, biopsy in enumerate(main_panel.sort_values('rank', kind='stable').itertuples()):
        draw_biopsy(ax, biopsy.c_rate, biopsy.ac_rate, biopsy, z=3 + 2 * k)
    ax.plot([RATES_AXIS_MIN, axis_max], [RATES_AXIS_MIN, axis_max], ls='--', color='gray', lw=1, alpha=0.5, zorder=1)
    ax.axvline(RATES_LOG_THRESHOLD, color='#aaaaaa', lw=.6, alpha=.55, zorder=1)
    ax.axhline(RATES_LOG_THRESHOLD, color='#aaaaaa', lw=.6, alpha=.55, zorder=1)
    ax.tick_params(which='both', left=False, bottom=False, labelleft=False, labelbottom=False)

    # gutters
    gutter_grid = dict(alpha=1.0, color=GRID_COLOR, linestyle='-', linewidth=0.8)
    style_gutter(left_axes, 'y', **gutter_grid)
    style_gutter(bottom_axes, 'x', **gutter_grid)
    style_gutter(corner_axes, None)
    threshold_line = dict(color='k', linewidth=0.8, alpha=0.3, zorder=2)
    left_axes.axhline(RATES_LOG_THRESHOLD, **threshold_line)
    bottom_axes.axvline(RATES_LOG_THRESHOLD, **threshold_line)
    for k, biopsy in enumerate(bottom_gutter.itertuples()):
        draw_biopsy(bottom_axes, biopsy.c_rate, biopsy.y, biopsy, z=3 + 2 * k + 400 * biopsy.rank)
    for k, biopsy in enumerate(left_gutter.itertuples()):
        draw_biopsy(left_axes, RATES_PAD + biopsy.row * RATES_PITCH, biopsy.ac_rate, biopsy,
                    z=3 + 2 * k + 400 * biopsy.rank)
    for k, biopsy in enumerate(corner.itertuples()):
        draw_biopsy(corner_axes, RATES_PAD + biopsy.col * RATES_PITCH, RATES_PAD + biopsy.row * RATES_PITCH, biopsy,
                    z=3 + 2 * k + 400 * biopsy.rank)

    # ticks, with 0% on the corner cell
    log_ticks = [0.005, 0.01, 0.02, 0.05]
    linear_ticks = [v for v in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0) if v <= axis_max]
    y_ticks = sorted(set(log_ticks) | {RATES_LOG_THRESHOLD} | set(linear_ticks))
    x_ticks = [v for v in y_ticks if abs(v - 0.005) > 1e-12]
    percent = percent_formatter()
    percent_x = FuncFormatter(lambda v, pos: '' if any(abs(v - hide) < 1e-12 for hide in (.02, .05, .2, .3, .5, .7, .9))
                              else percent(v, pos))
    percent_y = FuncFormatter(lambda v, pos: '' if any(abs(v - hide) < 1e-12
                                                       for hide in (.005, .02, .05, .2, .3, .5, .7, .9))
                              else percent(v, pos))
    ax.set_xticks(x_ticks)   # shared with the bottom gutter
    ax.set_yticks(y_ticks)   # shared with the left gutter
    ax.xaxis.set_major_formatter(percent_x)
    ax.yaxis.set_major_formatter(percent_y)
    bottom_axes.tick_params(axis='x', labelsize=RATES_TICK_SIZE)
    bottom_axes.tick_params(axis='y', left=False, labelleft=False)
    left_axes.tick_params(axis='y', labelsize=RATES_TICK_SIZE)
    left_axes.tick_params(axis='x', bottom=False, labelbottom=False)
    corner_axes.set_xticks([gutter_width / 2], ['0%'])
    corner_axes.set_yticks([gutter_height / 2], ['0%'])
    corner_axes.tick_params(labelsize=RATES_TICK_SIZE)
    bottom_axes.spines['left'].set_visible(False)
    left_axes.spines['bottom'].set_visible(False)

    # axis breaks between the corner cell and the two gutters
    break_style = dict(markersize=6, linestyle='none', color=MID_GRAY, mec=MID_GRAY, mew=0.9, clip_on=False,
                       zorder=20)
    corner_axes.plot([1], [0], transform=corner_axes.transAxes, marker=[(-1, -1.6), (1, 1.6)], **break_style)
    bottom_axes.plot([0], [0], transform=bottom_axes.transAxes, marker=[(-1, -1.6), (1, 1.6)], **break_style)
    corner_axes.plot([0], [1], transform=corner_axes.transAxes, marker=[(-1.6, -1), (1.6, 1)], **break_style)
    left_axes.plot([0], [0], transform=left_axes.transAxes, marker=[(-1.6, -1), (1.6, 1)], **break_style)

    # axis titles and key
    center_x = (RATES_LEFT + RATES_RIGHT) / 2 / RATES_PAGE_WIDTH
    center_y = (RATES_BOTTOM + RATES_TOP) / 2 / RATES_PAGE_HEIGHT
    fig.text(center_x, 17.4080000000 / RATES_PAGE_HEIGHT, 'C loci shifted (%)', ha='center', va='bottom',
             fontsize=RATES_AXIS_LABEL_SIZE, fontweight='normal')
    fig.text(9.0 / RATES_PAGE_WIDTH, center_y, 'AC loci shifted (%)', ha='left', va='center', rotation=90,
             fontsize=RATES_AXIS_LABEL_SIZE, fontweight='normal')
    key_font_size = RATES_LEGEND_SIZE * RATES_KEY_SCALE
    key_marker_size = np.sqrt(DOT_SIZE) * RATES_MARKER_SCALE * RATES_KEY_SCALE
    key_width = key_marker_size * 1.9

    def key_marker(marker=None, color=None, hollow=False):
        area = DrawingArea(key_width, key_marker_size * 1.25, 0, 0)
        if marker:
            style = dict(marker=marker, markersize=key_marker_size, linestyle='none')
            if hollow:
                style.update(markerfacecolor='white', markeredgecolor=color, markeredgewidth=1.8)
            else:
                style.update(markerfacecolor=color, markeredgecolor='white', markeredgewidth=1.0)
            area.add_artist(Line2D([key_width / 2], [key_marker_size * 0.62], **style))
        return area

    def key_row(label, count=None, **marker_style):
        parts = [key_marker(**marker_style),
                 TextArea(label, textprops=dict(fontsize=key_font_size, color=INK, fontweight='normal',
                                                family='DejaVu Sans'))]
        if count is not None:
            parts.append(TextArea(f'({count})', textprops=dict(fontsize=key_font_size, color=RATES_KEY_GRAY_TEXT,
                                                               family='DejaVu Sans')))
        return HPacker(children=parts, align='center', pad=0, sep=5 * RATES_KEY_SCALE)

    def key_heading(label):
        return HPacker(children=[key_marker(), TextArea(label, textprops=dict(fontsize=key_font_size, color=INK,
                                                                              fontweight='bold', family='DejaVu Sans'))],
                       align='center', pad=0, sep=5)

    def key_gap():
        return DrawingArea(1, key_font_size * 0.55, 0, 0)

    def count(group, marker=None):
        selected = biopsies.color == PLOT_GROUP_COLORS[group]
        if marker:
            selected &= biopsies.marker == marker
        return int(selected.sum())

    key_rows = [key_heading('dMMR'),
                key_row('MLH1/PMS2 loss', count('dMMR'), marker='o', color=PLOT_GROUP_COLORS['dMMR']),
                key_row('MSH6 loss', count('MSH6 loss'), marker='o', color=PLOT_GROUP_COLORS['MSH6 loss']),
                key_row('MSH2 loss', count('MSH2 loss'), marker='o', color=PLOT_GROUP_COLORS['MSH2 loss']), key_gap(),
                key_heading('pMMR'),
                key_row('endometrial', count('pMMR', 'o'), marker='o', color=PLOT_GROUP_COLORS['pMMR']),
                key_row('ovarian', count('pMMR', 's'), marker='s', color=PLOT_GROUP_COLORS['pMMR']),
                key_row('POLE variant', count('POLE'), marker='o', color=PLOT_GROUP_COLORS['POLE']), key_gap(),
                key_row('benign (unfilled)', marker='o', color=KEY_GRAY, hollow=True)]
    key_box = AnchoredOffsetbox(loc='upper left', child=VPacker(children=key_rows, align='left', pad=0,
                                                                sep=6 * RATES_KEY_SCALE),
                                pad=1.0, borderpad=.8, frameon=True)
    key_box.patch.set_facecolor('white')
    key_box.patch.set_edgecolor('#BDBDB8')
    key_box.patch.set_linewidth(1.0)
    key_box.patch.set_boxstyle('round,pad=0.25,rounding_size=0.6')
    ax.add_artist(key_box)

    # labels for the IHC-discordant biopsies
    marker_radius = np.sqrt(DOT_SIZE) * RATES_MARKER_SCALE / 2
    annotation_style = dict(fontsize=key_font_size, color=INK, family='DejaVu Sans', zorder=900, annotation_clip=False,
                            arrowprops=dict(arrowstyle='-', color=INK, lw=1.0, shrinkA=3, shrinkB=marker_radius + 2.5))
    discordant = main_panel[main_panel.is_discordant]
    dmmr_biopsy = discordant[discordant.group == 'MSS'].iloc[0]
    ax.annotate('dMMR and MSS', xy=(dmmr_biopsy.c_rate, dmmr_biopsy.ac_rate), xytext=(0.42, float(dmmr_biopsy.ac_rate)),
                ha='left', va='center', **annotation_style)
    # one two-line label right of the pair, with a leader to each point
    label_x, label_y = (0.985, 0.40)
    leader_x = 0.975
    ax.annotate('initially\npMMR', xy=(label_x, label_y), ha='left', va='center', fontsize=key_font_size, color=INK,
                family='DejaVu Sans', zorder=900, annotation_clip=False)
    leader_style = dict(arrowstyle='-', color=INK, lw=1.0, shrinkA=0, shrinkB=marker_radius + 2.5)
    for biopsy in discordant[discordant.group == 'MSI-H'].sort_values('ac_rate').itertuples():
        ax.annotate('', xy=(biopsy.c_rate, biopsy.ac_rate), xytext=(leader_x, label_y), zorder=900,
                    annotation_clip=False, arrowprops=leader_style)
    export_with_pdflatex(fig, output_path(out, 'figures/fig2b_shifted_rates.pdf'), RATES_PAGE_WIDTH / 2,
                         RATES_PAGE_HEIGHT / 2, '../panel_b_annotated.pdf', 'export/annotated_half.tex', dpi=200)
    plt.close(fig)
    print('Figure 2b', counts)


def draw_locus_density(data: Path, out: Path) -> None:
    """Figure S4: loci by reference repeat length (C in 1 bp bins, AC in 2 bp bins), split by whether any biopsy
    shows a shift there."""
    summary = pd.read_csv(data / 'figures/s5_locus_length_bins.csv')

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.labelsize': 11, 'axes.titlesize': 12, 'axes.linewidth': 0.8,
                         'xtick.labelsize': 9, 'ytick.labelsize': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.65), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.235, top=0.735, wspace=0.14)
    for ax, repeat in zip(axes, ['C', 'AC']):
        bins = summary.loc[summary['class'] == repeat].sort_values('bin_lower_bp')
        width = bins.bin_width_bp
        centers = bins.bin_lower_bp + width / 2
        ax.bar(centers, bins.n_loci_shifted, width=0.96 * width, color=CLASS_COLORS[repeat], linewidth=0, zorder=3)
        ax.bar(centers, bins.n_loci_never_shifted, bottom=bins.n_loci_shifted, width=0.96 * width,
               color=DENSITY_NEVER_SHIFTED_COLOR, linewidth=0, zorder=2)
        ax.set_title(f'{repeat} loci', loc='left', fontweight='normal', fontsize=10.5, color='#333333', pad=5)
        ax.set_xlabel('reference repeat length (bp)', labelpad=7, color=INK)
        ax.set_ylim(0, 250)
        ax.set_yticks([0, 50, 100, 150, 200, 250])
        ax.grid(axis='y', color='#e8e8e8', linewidth=0.65, zorder=0)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(direction='out', length=3, width=0.7)
        if repeat == 'C':
            ax.set_xlim(11.7, 30.3)
            ax.set_xticks([12, 16, 20, 24, 28])
        else:
            ax.set_xlim(11.2, 62.8)
            ax.set_xticks([12, 20, 30, 40, 50, 60])
    axes[0].set_ylabel('loci', labelpad=7, color=INK)
    fig.legend(handles=[(Patch(facecolor=CLASS_COLORS['C']), Patch(facecolor=CLASS_COLORS['AC'])),
                        Patch(facecolor=DENSITY_NEVER_SHIFTED_COLOR)],
               labels=['shifted in at least one biopsy', 'never shifted'],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
               loc='upper center', bbox_to_anchor=(0.535, 0.985), ncol=2, frameon=False, handlelength=2.2,
               columnspacing=2)
    fig.savefig(output_path(out, 'figures/figS4_locus_density.pdf'))
    plt.close(fig)
    print('Figure S4 totals',
          summary.groupby('class')[['n_loci', 'n_loci_shifted']].sum().to_dict(orient='index'))


def draw_wgs_comparison(data: Path, out: Path) -> None:
    """Figure S8: WGS variants per megabase against C loci shifted (a), and C and AC loci shifted against MSIsensor2
    (b), with the Figure 2b colors, shapes and key."""
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.edgecolor': INK, 'xtick.color': INK,
                         'ytick.color': INK, 'text.color': INK, 'axes.labelcolor': INK, 'axes.linewidth': .6,
                         'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.5,
                         'ytick.major.size': 2.5})
    wgs = pd.read_csv(data / 'figures/s9_wgs.csv')
    rate_flags = pd.read_csv(data / 'figures/fig2b_biopsy_rates.csv')[['biopsy', 'plot_group', 'ihc_discordant',
                                                                        'marker', 'unfilled_benign']]
    biopsies = wgs.drop(columns=['plot_group']).merge(rate_flags, on='biopsy')
    initially_pmmr = biopsies.ihc_discordant & biopsies.molecular_group.eq('MSI-H')
    dmmr_and_mss = biopsies.ihc_discordant & biopsies.molecular_group.eq('MSS')

    def draw_points(ax, x_of, y_of, subset):
        for i, group in enumerate(WGS_DRAW_ORDER):
            group_rows = subset[subset.plot_group == group]
            size = WGS_MARKER_AREA * (1.25 if group in RARE_GROUPS else 1.0)
            for marker in ('circle', 'square'):
                marker_rows = group_rows[group_rows.marker == marker]
                filled, hollow = marker_rows[~marker_rows.unfilled_benign], marker_rows[marker_rows.unfilled_benign]
                ax.scatter(x_of(filled), y_of(filled), marker=MARKERS[marker], s=size,
                           color=PLOT_GROUP_COLORS[group], edgecolor='white', linewidth=.4, zorder=3 + i, clip_on=False)
                ax.scatter(x_of(hollow), y_of(hollow), marker=MARKERS[marker], s=size, facecolor='white',
                           edgecolor=PLOT_GROUP_COLORS[group], linewidth=.9, zorder=3 + i, clip_on=False)

    def style_axes(ax):
        ax.tick_params(labelsize=WGS_TICK_SIZE, pad=2)
        ax.grid(True, color=GRID_COLOR, lw=.5)
        ax.set_axisbelow(True)

    def label_discordant(ax, subset, x_of, y_of, offsets):
        for key, mask, text in (('initially_pmmr', initially_pmmr, 'initially\npMMR'),
                                ('dmmr_and_mss', dmmr_and_mss, 'dMMR and MSS')):
            rows = subset[mask.loc[subset.index]]
            if not len(rows):
                continue
            dx, dy, horizontal_alignment = offsets[key]
            ax.annotate(text, xy=(float(x_of(rows).iloc[0]), float(y_of(rows).iloc[0])), xytext=(dx, dy),
                        textcoords='offset points', ha=horizontal_alignment, va='center',
                        fontsize=WGS_KEY_SIZE, color=INK, zorder=20, annotation_clip=False,
                        arrowprops=dict(arrowstyle='-', color=INK, lw=.6, shrinkA=1.5,
                                        shrinkB=np.sqrt(WGS_MARKER_AREA) / 2 + 1.2))

    def draw_key(fig, subset, anchor):
        marker_size = np.sqrt(WGS_MARKER_AREA)

        def key_row(label, color=None, marker='o', hollow=False, heading=False):
            if heading:
                return (Line2D([], [], ls='none'), label, True)
            style = dict(ls='none', marker=marker, markersize=marker_size)
            if hollow:
                style.update(mfc='white', mec=color, mew=.9)
            else:
                style.update(mfc=color, mec='white', mew=.4)
            return (Line2D([], [], **style), label, False)

        def count(mask):
            return int(mask.sum())

        group = subset.plot_group
        rows = [key_row('dMMR', heading=True),
                key_row(f'MLH1/PMS2 loss ({count(group == "dMMR")})', PLOT_GROUP_COLORS['dMMR']),
                key_row(f'MSH6 loss ({count(group == "MSH6 loss")})', PLOT_GROUP_COLORS['MSH6 loss']),
                key_row(f'MSH2 loss ({count(group == "MSH2 loss")})', PLOT_GROUP_COLORS['MSH2 loss']),
                key_row('pMMR', heading=True),
                key_row(f'endometrial ({count((group == "pMMR") & (subset.marker == "circle"))})', PLOT_GROUP_COLORS['pMMR']),
                key_row(f'ovarian ({count((group == "pMMR") & (subset.marker == "square"))})', PLOT_GROUP_COLORS['pMMR'],
                        marker='s'),
                key_row(f'POLE variant ({count(group == "POLE")})', PLOT_GROUP_COLORS['POLE']),
                key_row(' ', heading=True), key_row('benign (unfilled)', KEY_GRAY, hollow=True)]
        legend = fig.legend([row[0] for row in rows], [row[1] for row in rows], loc='upper left', bbox_to_anchor=anchor,
                            frameon=False, fontsize=WGS_KEY_SIZE, handletextpad=.5, labelspacing=.32,
                            handlelength=1.0, borderaxespad=0)
        for text, row in zip(legend.get_texts(), rows):
            if row[2]:
                text.set_fontweight('bold')

    # (a) variants per megabase against C loci shifted, with the key
    with_burden = biopsies[biopsies.has_burden.astype(bool)]
    fig, ax = plt.subplots(figsize=(330 / 72, 175 / 72))
    fig.subplots_adjust(left=.12, right=.66, bottom=.19, top=.97)
    draw_points(ax, lambda rows: 100 * rows.c_shift_rate, lambda rows: rows.variants_per_mb, with_burden)
    ax.set_yscale('log')
    ax.set_ylim(1, 1000)
    ax.set_yticks([1, 10, 100, 1000], ['1', '10', '100', '1000'])
    ax.minorticks_off()
    ax.set_xlim(-3, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel('C loci shifted (%)', fontsize=WGS_LABEL_SIZE)
    ax.set_ylabel('variants per megabase', fontsize=WGS_LABEL_SIZE)
    style_axes(ax)
    draw_key(fig, biopsies, (.70, .97))
    label_discordant(ax, with_burden, lambda rows: 100 * rows.c_shift_rate, lambda rows: rows.variants_per_mb,
                     WGS_BURDEN_LABEL_OFFSETS)
    fig.savefig(output_path(out, 'figures/figS8a_wgs_tmb.pdf'), dpi=300)
    plt.close(fig)

    # (b) C and AC loci shifted against MSIsensor2
    fig, axes = plt.subplots(1, 2, figsize=(400 / 72, 165 / 72))
    fig.subplots_adjust(left=.09, right=.985, bottom=.2, top=.89, wspace=.3)
    correlations = {}
    for ax, repeat_class in zip(axes, ('C', 'AC')):
        rate_column = f'{repeat_class.lower()}_shift_rate'
        correlation = float(np.corrcoef(biopsies[rate_column], biopsies['msisensor2_pct'])[0, 1])
        correlations[f'{repeat_class}/MSIsensor2'] = round(correlation, 3)
        ax.plot([0, 100], [0, 100], ls='--', lw=.5, color=MID_GRAY, zorder=1)
        draw_points(ax, lambda rows: 100 * rows[rate_column], lambda rows: rows['msisensor2_pct'], biopsies)
        axis_limit = 100 if repeat_class == 'C' else 80
        ax.set_xlim(-3, axis_limit)
        ax.set_ylim(-3, axis_limit)
        label_discordant(ax, biopsies, lambda rows: 100 * rows[rate_column], lambda rows: rows['msisensor2_pct'],
                         WGS_MSISENSOR_LABEL_OFFSETS[repeat_class])
        ax.set_title(f'{repeat_class} loci, r = {correlation:.2f}', loc='left', fontsize=WGS_TITLE_SIZE,
                     fontweight='normal', pad=4)
        ax.set_xlabel(f'{repeat_class} loci shifted (%)', fontsize=WGS_LABEL_SIZE)
        ax.set_ylabel('MSIsensor2 score (%)', fontsize=WGS_LABEL_SIZE)
        style_axes(ax)
    fig.savefig(output_path(out, 'figures/figS8b_wgs_msisensor.pdf'), dpi=300)
    plt.close(fig)
    print('Figure S8 Pearson r', correlations)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True, type=Path, help='run directory with base/, intermediate/, figures/')
    parser.add_argument('--out', required=True, type=Path, help='output folder')
    args = parser.parse_args()
    data = check_run_dir(args.data)
    for draw in (draw_fisher_ecdf, draw_shifted_rates, draw_locus_density, draw_wgs_comparison):
        with fresh_style():
            draw(data, args.out)


if __name__ == '__main__':
    main()
