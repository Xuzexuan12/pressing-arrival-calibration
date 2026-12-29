"""Publication plotting style and colour palette for the analysis figures."""

from __future__ import annotations

import matplotlib as mpl
import numpy as np
from matplotlib.patches import Arc, Circle, Rectangle

SERIES = {
    "physics": "#5b99c5",  # momentum model
    "persistence": "#8e88bd",  # persistence model (base #c2bfd7)
    "persistence_light": "#c2bfd7",  # persistence at the shorter of two horizons
    "ca": "#6db6dd",  # constant acceleration (base #b1ddf0)
    "capability": "#6fb0ad",  # capability model (base #badaba)
    "learned": "#7a7a7a",  # gradient boosting and interaction terms
    "recalibrated": "#e38b8b",  # Pressing Intensity refitted to arrivals (base #f0afaf)
    "default": "#f39237",  # Pressing Intensity with default parameters (base #faa256)
    "baseline": "#a9a9a9",  # distance to the carrier
    "baseline_light": "#d0d0d0",
    "grid": "#E6E6E6",
    "ink": "#2b2b2b",
    "muted": "#6B6B6B",
}
SERIES_FILL = {
    "physics": "#5b99c5",
    "persistence": "#c2bfd7",
    "persistence_light": "#e2e0ee",
    "ca": "#b1ddf0",
    "capability": "#badaba",
    "learned": "#a8a8a8",
    "recalibrated": "#f0afaf",
    "recalibrated_light": "#f7bfbf",
    "default": "#faa256",
    "baseline": "#dcdcdc",
    "baseline_light": "#ececec",
    "ink": "#2b2b2b",
    "muted": "#9a9a9a",
}
# diverging: negative -> orange, zero -> near white, positive -> blue
DIVERGING = ("#faa256", "#fcc893", "#fdebd9", "#f8f8f8", "#dbe9f4", "#a3c6e0", "#5b99c5")
BAND = "#F4F6F9"  # alternating row bands


def apply_publication_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
            "font.size": 7,
            "axes.titlesize": 7.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 7,
            "axes.edgecolor": SERIES["ink"],
            "axes.labelcolor": SERIES["ink"],
            "xtick.color": SERIES["ink"],
            "ytick.color": SERIES["ink"],
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "text.color": SERIES["ink"],
            "legend.frameon": False,
            "legend.fontsize": 6.3,
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.solid_capstyle": "round",
            "axes.linewidth": 0.7,
            "hatch.linewidth": 0.5,
        }
    )


def reliability(df, pcol, ycol, edges, n_boot=2000, seed=0):
    idx = np.clip(np.digitize(df[pcol], edges[1:-1]), 0, len(edges) - 2)
    df = df.assign(_b=idx)
    g = df.groupby("_b")
    mean_p, obs, cnt = g[pcol].mean(), g[ycol].mean(), g.size()
    by_m = df.groupby(["match_id", "_b"]).agg(s=(ycol, "sum"), n=(ycol, "size")).unstack(fill_value=0)
    matches = by_m.index.to_numpy()
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(matches), len(matches))
        s, n = by_m["s"].iloc[pick].sum(0), by_m["n"].iloc[pick].sum(0)
        draws.append((s / n.replace(0, np.nan)).reindex(mean_p.index))
    draws = np.vstack(draws)
    keep = (cnt >= 30) & (obs > 0)
    return (
        mean_p[keep],
        obs[keep],
        np.nanquantile(draws, 0.025, 0)[keep.to_numpy()],
        np.nanquantile(draws, 0.975, 0)[keep.to_numpy()],
    )


def draw_pitch(ax, line="#9A9A9A", lw=0.7, surface="#F6F6F4"):
    """Full 105 x 68 m pitch, centred at the origin."""
    L, W = 52.5, 34.0
    ax.add_patch(Rectangle((-L - 2.5, -W - 2.5), 2 * L + 5, 2 * W + 5, color=surface, lw=0, zorder=0))
    kw = dict(fill=False, edgecolor=line, lw=lw, zorder=6)
    ax.add_patch(Rectangle((-L, -W), 2 * L, 2 * W, **kw))
    ax.plot([0, 0], [-W, W], color=line, lw=lw, zorder=6)
    ax.add_patch(Circle((0, 0), 9.15, **kw))
    ax.add_patch(Circle((0, 0), 0.35, color=line, zorder=6))
    for s in (-1, 1):
        gx = s * L
        ax.add_patch(Rectangle((gx - (16.5 if s > 0 else 0), -20.16), 16.5, 40.32, **kw))
        ax.add_patch(Rectangle((gx - (5.5 if s > 0 else 0), -9.16), 5.5, 18.32, **kw))
        ax.add_patch(Rectangle((gx if s > 0 else gx - 1.8, -3.66), 1.8, 7.32, **kw))
        ax.add_patch(Circle((s * 41.5, 0), 0.35, color=line, zorder=6))
        a0, a1 = (126.87, 233.13) if s > 0 else (-53.13, 53.13)
        ax.add_patch(Arc((s * 41.5, 0), 18.3, 18.3, theta1=a0, theta2=a1, edgecolor=line, lw=lw, zorder=6))
        for cy in (-W, W):  # corner arcs, drawn inside the pitch
            t0 = {(-1, -W): 0, (-1, W): 270, (1, -W): 90, (1, W): 180}[(s, cy)]
            ax.add_patch(Arc((gx, cy), 2, 2, theta1=t0, theta2=t0 + 90, edgecolor=line, lw=lw, zorder=6))
    ax.set_xlim(-L - 3, L + 3)
    ax.set_ylim(-W - 3, W + 3)
    ax.set_aspect("equal")
    ax.axis("off")


def smooth_field(x, y, v, bandwidth=7.0, nx=211, ny=137):
    """Nadaraya-Watson kernel regression of v over the pitch; returns mean field and kernel mass."""
    gx = np.linspace(-52.5, 52.5, nx)
    gy = np.linspace(-34, 34, ny)
    X, Y = np.meshgrid(gx, gy)
    num = np.zeros_like(X)
    den = np.zeros_like(X)
    for xi, yi, vi in zip(x, y, v):
        w = np.exp(-((X - xi) ** 2 + (Y - yi) ** 2) / (2 * bandwidth**2))
        num += w * vi
        den += w
    return gx, gy, num / np.maximum(den, 1e-9), den
