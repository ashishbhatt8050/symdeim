"""Shared publication-quality plotting helpers for SymDEIM examples.

Implements:
1. Colorblind-safe Okabe-Ito color palette.
2. Sentence-case typography and clean axis styling.
3. Automatic axis-limit and tick adjustment ensuring ticks span the full data range.
"""

from __future__ import annotations

import math
from typing import Sequence

from cycler import cycler
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, LogLocator, MaxNLocator, NullLocator
import numpy as np

# Universal colorblind-safe Okabe-Ito palette (excluding low-contrast yellow for lines)
OKABE_ITO_PALETTE = [
    "#0072B2",  # Blue
    "#D55E00",  # Vermilion / Red-Orange
    "#009E73",  # Bluish green
    "#CC79A7",  # Reddish purple
    "#E69F00",  # Orange
    "#56B4E9",  # Sky blue
]


def configure_matplotlib() -> None:
    """Apply clean publication-quality Matplotlib defaults with Okabe-Ito colors."""
    plt.rcParams.update(
        {
            "axes.prop_cycle": (
                cycler(color=OKABE_ITO_PALETTE[:4])
                + cycler(linestyle=["-", "--", "-.", ":"])
            ),
            "font.size": 12,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "legend.fontsize": 10,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _adjust_linear_axis(
    ax: plt.Axes,
    data: np.ndarray,
    axis: str,
    *,
    integer: bool = False,
    nbins: int = 5,
) -> None:
    d_min = float(np.nanmin(data))
    d_max = float(np.nanmax(data))
    if d_min == d_max:
        pad = 0.5 if d_min == 0.0 else 0.1 * abs(d_min)
        d_min -= pad
        d_max += pad

    locator = MaxNLocator(nbins=nbins, integer=integer, min_n_ticks=3)
    ticks = np.asarray(locator.tick_values(d_min, d_max), dtype=float)
    # Expand outer ticks if locator stops slightly inside [d_min, d_max]
    if len(ticks) >= 2:
        step = ticks[1] - ticks[0]
        while ticks[0] > d_min + 1e-12 * step:
            ticks = np.insert(ticks, 0, ticks[0] - step)
        while ticks[-1] < d_max - 1e-12 * step:
            ticks = np.append(ticks, ticks[-1] + step)

    margin = 0.02 * (ticks[-1] - ticks[0])
    if axis == "x":
        ax.set_xticks(ticks)
        ax.set_xlim(ticks[0] - margin, ticks[-1] + margin)
    else:
        ax.set_yticks(ticks)
        ax.set_ylim(ticks[0] - margin, ticks[-1] + margin)


def _adjust_log_axis(
    ax: plt.Axes, data: np.ndarray, axis: str, *, max_ticks: int = 7
) -> None:
    pos = data[np.isfinite(data) & (data > 0)]
    if pos.size == 0:
        return
    p_min = int(math.floor(math.log10(float(np.min(pos)))))
    p_max = int(math.ceil(math.log10(float(np.max(pos)))))
    if p_min == p_max:
        p_min -= 1
        p_max += 1

    span = p_max - p_min
    step = max(1, math.ceil(span / max_ticks))
    # Align p_max so outer ticks cover [p_min, p_max]
    powers = list(range(p_min, p_max + 1, step))
    if powers[-1] < p_max:
        powers.append(powers[-1] + step)
    ticks = [10.0**p for p in powers]

    if axis == "x":
        ax.set_xlim(ticks[0], ticks[-1])
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(LogFormatterMathtext())
        ax.xaxis.set_minor_locator(NullLocator())
    else:
        ax.set_ylim(ticks[0], ticks[-1])
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
        ax.yaxis.set_minor_locator(NullLocator())


def finalize_axes(
    ax: plt.Axes,
    x_data: Sequence[float] | np.ndarray,
    y_data: Sequence[float] | np.ndarray,
    *,
    x_log: bool = False,
    y_log: bool = False,
    integer_x: bool = False,
    explicit_xticks: Sequence[float] | None = None,
) -> None:
    """Style ticks and adjust axis limits so ticks cover the entire plotted data range."""
    ax.tick_params(axis="both", direction="out")
    ax.grid(True, which="major", color="0.88", linestyle="-", linewidth=0.8)

    x_arr = np.asarray(x_data, dtype=float).ravel()
    y_arr = np.asarray(y_data, dtype=float).ravel()

    if explicit_xticks is not None:
        xt = np.asarray(explicit_xticks, dtype=float)
        ax.set_xticks(xt)
        span = xt[-1] - xt[0] if len(xt) > 1 else 1.0
        ax.set_xlim(xt[0] - 0.05 * span, xt[-1] + 0.05 * span)
    elif x_log:
        _adjust_log_axis(ax, x_arr, "x")
    else:
        _adjust_linear_axis(ax, x_arr, "x", integer=integer_x)

    if y_log:
        _adjust_log_axis(ax, y_arr, "y")
    else:
        _adjust_linear_axis(ax, y_arr, "y")
