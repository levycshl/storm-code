"""Provide shared figure styles and output helpers."""
from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

# A private config folder, so a user matplotlibrc cannot change the figures.
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'storm-display-mpl'))

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402

INK = '#1a1a1a'
CLASS_COLORS = {'C': '#762A83', 'AC': '#1B7837'}
GROUP_COLORS = {'MSI-H': '#E2483A', 'MSS': '#2E6FB0'}
KEY_GRAY = '#555555'
MID_GRAY = '#8A8F96'               # axis breaks and reference lines
GRID_COLOR = '#ececea'
PANEL_GRID_COLOR = '#E6E6E6'       # grid of the small panels of Figures 3 and 4
SCATTER_GRID_COLOR = '#E7E8EA'
GUTTER_STRIP_COLOR = '#f2f2f0'
DOT_SIZE = 55   # scatter marker area (pt^2) in Figures 2b and S5d

# rcParams of the scatter panels (Figures 2b and S5d)
SCATTER_RCPARAMS = {
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'figure.dpi': 150,
    'savefig.format': 'pdf',
    'savefig.bbox': 'tight',
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans'],
    'mathtext.fontset': 'dejavusans',
    'figure.facecolor': '#FAFAFA',
    'axes.facecolor': '#FFFFFF',
    'axes.edgecolor': '#C2C5CA',
    'axes.linewidth': 0.9,
    'axes.grid': True,
    'axes.axisbelow': True,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.titlesize': 14,
    'axes.titleweight': 'bold',
    'axes.titlepad': 8,
    'axes.labelsize': 12.5,
    'axes.labelweight': 'normal',
    'axes.labelcolor': '#1C1F24',
    'grid.color': SCATTER_GRID_COLOR,
    'grid.linewidth': 0.8,
    'grid.linestyle': '-',
    'xtick.color': '#5A5F66',
    'ytick.color': '#5A5F66',
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'legend.fontsize': 10.5,
    'legend.frameon': False,
    'text.color': '#1C1F24',
}


@contextmanager
def fresh_style():
    """Draw from matplotlib's default settings and restore them afterwards, so panels don't affect each other."""
    plt.close('all')
    with matplotlib.rc_context():
        matplotlib.rc_file_defaults()
        try:
            yield
        finally:
            plt.close('all')


def check_run_dir(path: Path) -> Path:
    """The run directory, which must hold base/, intermediate/ and figures/."""
    missing = [folder for folder in ('base', 'intermediate', 'figures') if not (path / folder).is_dir()]
    if missing:
        raise SystemExit(f'{path} is not a run directory (missing {", ".join(missing)})')
    return path


def style_gutter(ax, grid_axis: str | None, **grid_style) -> None:
    """Shade a zero-gutter axes and draw its grid along ``grid_axis`` (none if None) with ``grid_style``."""
    ax.set_facecolor(GUTTER_STRIP_COLOR)
    ax.grid(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, **grid_style)
    ax.set_axisbelow(True)


def output_path(out_dir: Path, relative_path: str) -> Path:
    """out_dir / relative_path, with its folder created."""
    path = out_dir / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    print('writing', relative_path)
    return path


def make_loglin_funcs(thresh: float = 0.10, floor: float = 1e-4):
    """Forward and inverse transforms of an axis that is logarithmic below ``thresh`` and linear above it."""
    join_log = np.log10(thresh + floor)
    slope_at_join = 1.0 / ((thresh + floor) * np.log(10))

    def forward(values):
        values = np.asarray(values, dtype=float)
        transformed = np.empty_like(values)
        log_part = values <= thresh
        transformed[log_part] = np.log10(np.maximum(values[log_part], 0) + floor)
        transformed[~log_part] = join_log + slope_at_join * (values[~log_part] - thresh)
        return transformed

    def inverse(transformed):
        transformed = np.asarray(transformed, dtype=float)
        values = np.empty_like(transformed)
        log_part = transformed <= join_log
        values[log_part] = 10.0 ** transformed[log_part] - floor
        values[~log_part] = thresh + (transformed[~log_part] - join_log) / slope_at_join
        return values

    return forward, inverse


def percent_formatter() -> mticker.FuncFormatter:
    """Tick labels as percentages, with more decimals below 1%."""
    def label(value, position):
        if value >= 0.01:
            return f'{value:.0%}'
        if value >= 0.001:
            return f'{value:.1%}'
        return f'{value:.2%}'
    return mticker.FuncFormatter(label)


def spread_rows(positions: np.ndarray, levels: np.ndarray, clearance: float) -> np.ndarray:
    """Row level for each point of a zero gutter, taken in order of position: the first level at least ``clearance``
    from every marker already placed, else the farthest one."""
    assigned = np.empty(len(positions))
    placed = []
    for i in np.argsort(positions, kind='stable'):
        nearest = [min([np.hypot(positions[i] - px, level - py) for px, py in placed], default=np.inf)
                   for level in levels]
        free = [k for k, distance in enumerate(nearest) if distance >= clearance]
        chosen = free[0] if free else int(np.argmax(nearest))
        assigned[i] = levels[chosen]
        placed.append((positions[i], levels[chosen]))
    return assigned
