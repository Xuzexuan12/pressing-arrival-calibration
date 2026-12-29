"""Shared figure panels and layout helpers.

Visual conventions for the analysis figures
  model families   orange = Pressing Intensity (default), pink = Pressing Intensity refitted to arrivals,
                   blue = momentum, lavender = persistence, light blue = constant acceleration, sage = capability model,
                   grays = distance and data-driven additions (gradient boosting, interaction terms), ink = observed;
                   markers have a light fill and a slightly deeper edge of the same hue
  datasets         A-League filled circle, DFL open square, Metrica open diamond
  diverging maps   negative -> orange, zero -> near white, positive -> blue; every mapped quantity is oriented so that
                   positive means more arrivals or more information than the reference
  intervals        95% match-bootstrap intervals (descriptive for Metrica)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Circle, Polygon, Rectangle, RegularPolygon
from matplotlib.path import Path as MPath

from . import plotting as plot
from .plotting import BAND, DIVERGING, SERIES, SERIES_FILL, apply_publication_style
from .study import ROOT

MAIN = ROOT / "results/main"
EXT = ROOT / "results/extended"
INT = ROOT / "results/interaction"
CHK = ROOT / "results/checks"
FD = ROOT / "results/figdata"
OUT = ROOT / "results/figures"

INK, MUTED = SERIES["ink"], SERIES["muted"]
C_PI, C_REC, C_MOM, C_PERS = SERIES["default"], SERIES["recalibrated"], SERIES["physics"], SERIES["persistence"]
C_CA, C_CAP, C_GBM, C_DIST = SERIES["ca"], SERIES["capability"], SERIES["learned"], SERIES["baseline"]
LIGHT, C_PERS_L = SERIES["baseline_light"], SERIES["persistence_light"]
FILL = {SERIES[k]: v for k, v in SERIES_FILL.items() if k in SERIES}  # line colour -> fill colour


def fill(c):
    return FILL.get(c, c)


apply_publication_style()
H = [1.0, 1.5, 2.0, 2.5, 3.0]
W = 7.2  # full text width in inches
DS = {"sc": ("A-League", "o", True), "dfl": ("DFL", "s", False), "met": ("Metrica", "D", False)}
# negative -> orange, zero -> near white, positive -> blue
DIV = LinearSegmentedColormap.from_list("div", DIVERGING)
SEQ_GRAY = LinearSegmentedColormap.from_list("seqgray", ("#FCFCFC", "#EDEDED", "#D3D3D3", "#B0B0B0", "#8E8E8E"))


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)


def label(ax, s, x=-0.14, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left", color=INK)


def J(path):
    return json.loads(Path(path).read_text())


def dsmark(ax, x, y, ds, color, ms=4.0, alpha=1.0, zorder=4, **kw):
    _, mk, filled = DS[ds]
    ax.plot(
        x,
        y,
        mk,
        color=color,
        ms=ms,
        mfc=fill(color) if filled else "white",
        mec=color,
        mew=0.9,
        alpha=alpha,
        zorder=zorder,
        ls="none",
        **kw,
    )


def ds_handles(color=INK, ms=3.8, which=("sc", "dfl", "met"), labels=None):
    out = []
    for d in which:
        name, mk, filled = DS[d]
        out.append(
            mpl.lines.Line2D(
                [],
                [],
                color=color,
                lw=0,
                marker=mk,
                ms=ms,
                mfc=fill(color) if filled else "white",
                mec=color,
                label=(labels or {}).get(d, name),
            )
        )
    return out


def boot_ratio(num, den, groups, nboot=2000, seed=0):
    """Ratio of sums with a bootstrap over groups (matches)."""
    d = pd.DataFrame({"n": num, "d": den, "g": groups}).groupby("g").sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (nboot, len(d)))
    n, dd = d.n.to_numpy()[idx].sum(1), d.d.to_numpy()[idx].sum(1)
    return d.n.sum() / d.d.sum(), np.quantile(n / dd, 0.025), np.quantile(n / dd, 0.975)


# --- Figure 3: reception diagram


# football glyphs: jersey (top view, upright), ball, striped pitch
_JERSEY = np.array(
    [
        (-0.30, 0.95),
        (-0.95, 0.78),
        (-1.38, 0.22),
        (-1.02, -0.05),
        (-0.72, 0.22),
        (-0.72, -1.0),
        (0.72, -1.0),
        (0.72, 0.22),
        (1.02, -0.05),
        (1.38, 0.22),
        (0.95, 0.78),
        (0.30, 0.95),
        (0.0, 0.66),
    ]
)
ATT = "#3b4048"  # attacking team (carrier, teammates)
MATE, MATE_EC = "#b9bec5", "#8f959d"  # other attackers in the data example
PITCH = ("#eef5ec", "#e4efe1")  # mowing stripes


def jersey(ax, xy, team="def", s=0.75, alpha=1.0, z=6):
    fc, ec = {"att": (ATT, ATT), "mate": (MATE, MATE_EC), "def": ("white", INK), "def2": ("white", MUTED)}[team]
    ax.add_patch(
        Polygon(
            _JERSEY * s + np.asarray(xy, float),
            closed=True,
            fc=fc,
            ec=ec,
            lw=0.7,
            alpha=alpha,
            joinstyle="round",
            zorder=z,
        )
    )


def ball(ax, xy, r=0.5, alpha=1.0, z=7):
    xy = np.asarray(xy, float)
    ax.add_patch(Circle(xy, r, fc="white", ec=INK, lw=0.55, alpha=alpha, zorder=z))
    ax.add_patch(RegularPolygon(xy, 5, radius=0.42 * r, fc=INK, ec="none", alpha=alpha, zorder=z + 0.1))
    for k in range(5):
        u = np.array([np.cos(np.pi / 2 + 2 * np.pi * k / 5), np.sin(np.pi / 2 + 2 * np.pi * k / 5)])
        ax.plot(
            *zip(xy + 0.42 * r * u, xy + 0.92 * r * u),
            color=INK,
            lw=0.4,
            alpha=alpha,
            zorder=z + 0.1,
            solid_capstyle="butt",
        )


def pitch(ax, xl, yl):
    n = 8
    ax.set_aspect("equal")
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.axis("off")
    w = (xl[1] - xl[0]) / n
    for i in range(n):
        ax.add_patch(Rectangle((xl[0] + i * w, yl[0]), w, yl[1] - yl[0], fc=PITCH[i % 2], ec="none", zorder=0))
    ax.add_patch(
        Rectangle(
            (xl[0] + 0.5, yl[0] + 0.5),
            xl[1] - xl[0] - 1,
            yl[1] - yl[0] - 1,
            fill=False,
            ec="white",
            lw=1.1,
            zorder=0.5,
        )
    )


def jersey_gap(xy, u, s=0.75, margin=0.15):
    """Distance from a jersey centre, along the unit vector u, to just outside its outline (metres)."""
    poly = MPath(_JERSEY * s + np.asarray(xy, float))
    r = np.arange(0.0, 3.0, 0.02)
    inside = poly.contains_points(np.asarray(xy, float) + r[:, None] * np.asarray(u, float))
    return float(r[np.nonzero(inside)[0].max()] + margin) if inside.any() else margin


# Keep line spacing and arrowheads constant in screen units.
DASH_PT, GAP_PT = 2.8, 1.8
DOT_PT, DOT_MS = 2.4, 1.15
HEAD_PT = 4.4


def _ppm(ax):
    """Points per metre on the pitch."""
    ax.apply_aspect()
    x0, x1 = ax.transData.transform([(0.0, 0.0), (1.0, 0.0)])
    return (x1[0] - x0[0]) * 72.0 / ax.figure.dpi


def _arc(pts):
    pts = np.asarray(pts, float)
    return pts, np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])


def _at(pts, s, q):
    return np.column_stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])])


def arrival_circle(ax, radius):
    """Draw evenly spaced dashes around the arrival radius in Figure 3."""
    a = np.linspace(0, 2 * np.pi, 361)
    pts, s = _arc(radius * np.column_stack([np.cos(a), np.sin(a)]))
    ppm = _ppm(ax)
    dash = DASH_PT / ppm
    count = max(2, int(round(s[-1] / (dash + GAP_PT / ppm))))
    starts = np.arange(count) * s[-1] / count
    segments = [_at(pts, s, np.linspace(start, min(start + dash, s[-1]), 6)) for start in starts]
    ax.add_collection(LineCollection(segments, colors=INK, linewidths=0.7, zorder=1.5, capstyle="butt"))


def projection_arrow(ax, start, end, color, gap):
    """Draw a dotted velocity projection from the edge of a player's jersey."""
    ppm = _ppm(ax)
    h = HEAD_PT / ppm
    length = float(np.hypot(*(end - start)))
    if length - gap < 1.2 * h:
        return
    direction = (end - start) / length
    base = end - h * direction
    pts, s = _arc([start + gap * direction, base])
    count = max(1, int(round(s[-1] / (DOT_PT / ppm))))
    dots = _at(pts, s, np.linspace(0.0, s[-1], count + 1))
    ax.plot(*dots.T, "o", ms=DOT_MS, mfc=color, mec="none", zorder=3, ls="none")
    side = 0.42 * h * np.array([-direction[1], direction[0]])
    ax.add_patch(
        Polygon([end, base + side, base - side], fc=color, ec=color, lw=0.3, joinstyle="miter", zorder=3.05)
    )


# --- reliability panel (Figure 2, A1)


def reliability_panel(ax, df, ycol, models, lim=(1e-3, 1.0)):
    ax.plot(lim, lim, color=INK, lw=0.6, ls=(0, (2, 2)))
    for pcol, lab, col, mk in models:
        q = np.unique(np.quantile(df[pcol], np.linspace(0, 1, 9)))
        q[0], q[-1] = 0.0, 1.0
        mp, ob, lo, hi = plot.reliability(df, pcol, ycol, q)
        ob = ob.clip(lower=lim[0] * 1.1)
        ax.vlines(mp, np.clip(lo, lim[0], 1), np.clip(hi, lim[0], 1), color=col, lw=0.8, alpha=0.75)
        ax.plot(
            mp,
            ob,
            color=col,
            lw=1.5,
            ls=(0, (3, 1.5)) if col == C_REC else "-",
            marker=mk,
            markersize=3.6,
            mfc=fill(col),
            mec=col,
            mew=0.8,
            label=lab,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)


def prediction_strip(ax, df, models, lim=(1e-3, 1.0)):
    bins = np.logspace(np.log10(lim[0]), 0, 25)
    for pcol, _, col, _ in models:
        p = np.clip(df[pcol].to_numpy(), lim[0], 1)
        h, e = np.histogram(p, bins=bins)
        ax.stairs(100 * h / len(p), e, color=col, lw=0.9)
    ax.set_xscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(0, None)
    ax.spines["left"].set_bounds(0, 40)
    ax.set_yticks([0, 40])
    ax.set_ylabel("%", rotation=0, labelpad=6, va="center")


# --- Figure 3: one reception and all receptions


def example_reception():
    """A-League reception chosen by a fixed rule: 3-5 relevant defenders, all eligible at 1.5 s, exactly one arrival;
    the defender with the highest official probability did not arrive and the arriving defender has the highest
    momentum probability. Among these, the reception with the largest gap between the official probability of the
    top-ranked defender and that of the arriving defender."""
    df = pd.read_csv(MAIN / "pred15_sc_4.5.csv.gz", dtype={"match_id": str})
    n_rel = pd.read_csv(MAIN / "cache/sc_tab.csv.gz", dtype={"match_id": str}).groupby("row").size()
    best = None
    for r, g in df.groupby("row"):
        if not 3 <= len(g) <= 5 or n_rel[r] != len(g) or g["y_4.5_1.5"].sum() != 1:
            continue
        arr = g[g["y_4.5_1.5"] == 1].iloc[0]
        top_pi = g.loc[g.p_pi_official.idxmax()]
        if top_pi["y_4.5_1.5"] == 1 or g.p_momentum.idxmax() != arr.name:
            continue
        gap = top_pi.p_pi_official - arr.p_pi_official
        if best is None or gap > best[0]:
            best = (gap, r)
    return int(best[1]), df[df.row == best[1]].sort_values("dist0")


def _example_panels(ax, axp):
    r, g = example_reception()
    idx = pd.read_csv(ROOT / "results/cache/skillcorner_index.csv", dtype={"match_id": str})
    def_col = np.load(ROOT / "results/cache/skillcorner.npz")["def_col"]
    ctx = pd.read_csv(MAIN / "cache/sc_context.csv.gz")
    stores = pd.read_csv(ROOT / "results/frames_skillcorner/frame_stores.csv", dtype={"match_id": str})
    eps = pd.read_csv(ROOT / "results/episodes/episodes.csv", dtype={"match_id": str}).set_index("episode_id")
    e = idx.iloc[r]
    st = np.load(ROOT / dict(zip(stores.match_id, stores.npz_path))[e.match_id])
    xy, team = st["player_xy"], st["player_team_ids"]
    col = {int(p): i for i, p in enumerate(st["player_ids"])}
    c = col[int(eps.loc[e.episode_id, "carrier_player_id"])]
    t0 = int(e.t_get_frame)
    o = float(ctx.orient.iloc[r])

    def P(f, j):  # carrier at the origin, attack to the right
        return (xy[f, j] - xy[t0, c]) * o

    xl, yl = (-14, 18), (-13, 13)
    pitch(ax, xl, yl)
    ax.add_patch(Circle((0, 0), 4.5, fc="white", alpha=0.55, ec="none", zorder=1))
    arrival_circle(ax, 4.5)
    fr = np.arange(t0, t0 + 16)
    mates, drawn = [], []
    for j in np.where((team == team[c]) & (np.arange(len(team)) != c))[0]:
        p = P(t0, j)
        if np.isfinite(p).all() and xl[0] + 0.8 < p[0] < xl[1] - 0.8 and yl[0] + 0.8 < p[1] < yl[1] - 0.8:
            jersey(ax, p, "mate", s=0.6)
            mates.append(p)

    def path(j, colr):
        tr = np.array([P(f, j) for f in fr])
        v = (P(t0, j) - P(t0 - 1, j)) * 10.0  # velocity at reception (first difference at 10 Hz)
        path.v = v
        if np.hypot(*v) > 1e-6:
            projection_arrow(ax, tr[0], tr[0] + 1.5 * v, colr, jersey_gap(tr[0], v / np.hypot(*v)))
        ax.plot(tr[:, 0], tr[:, 1], color=colr, lw=1.2, zorder=4)
        drawn.extend(list(tr) + list(tr[0] + np.linspace(0, 1.5, 12)[:, None] * v))
        return tr[0]

    path(c, INK)
    vc = path.v
    jersey(ax, (0, 0), "att")
    ball(ax, 0.95 * vc / max(np.linalg.norm(vc), 1e-6) * 1.3 + np.array([0.0, -0.6]))
    starts = []
    for k, (_, d) in enumerate(g.iterrows(), start=1):
        arrived = int(d["y_4.5_1.5"]) == 1
        p0 = path(int(def_col[r, int(d.slot)]), INK if arrived else C_DIST)
        jersey(ax, p0, "def" if arrived else "def2")
        starts.append((k, p0, arrived))
    # label each defender on the side with the most free space (away from paths, jerseys and the circle)
    avoid = np.array(drawn + mates + [p for _, p, _ in starts] + [np.zeros(2)])
    for k, p0, arrived in starts:
        best = None
        for ang in np.radians(np.arange(0, 360, 30)):
            q = p0 + 2.1 * np.array([np.cos(ang), np.sin(ang)])
            sc = min(np.min(np.hypot(*(avoid - q).T)), 2.0 * abs(np.hypot(*q) - 4.5))
            if best is None or sc > best[0]:
                best = (sc, q)
        ax.text(
            *best[1],
            f"D{k}",
            ha="center",
            va="center",
            fontsize=6.5,
            color=INK if arrived else MUTED,
            fontweight="bold",
            zorder=7,
        )
    ax.annotate(
        "",
        xy=(-7.0, 11.0),
        xytext=(-12.5, 11.0),
        arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=7),
        zorder=8,
    )
    ax.plot([-12.5, -7.5], [-11.2, -11.2], color=INK, lw=1.0, zorder=8)
    ax.text(-10.0, -10.9, "5 m", ha="center", va="bottom", fontsize=6, zorder=8)
    ax.set_title("Example reception", loc="left")
    names = [f"D{k}" + (" (arrived)" if v == 1 else "") for k, v in enumerate(g["y_4.5_1.5"], start=1)]
    yy = np.arange(len(g))
    for pcol, lab, colr, off in (
        ("p_pi_official", "PI (official)", C_PI, -0.16),
        ("p_momentum", "Momentum model", C_MOM, 0.16),
    ):
        axp.hlines(yy + off, 0, g[pcol], color=colr, lw=1.0, alpha=0.6)
        axp.plot(
            g[pcol], yy + off, "o", color=colr, ms=4.6, mfc=fill(colr), mec=colr, mew=0.9, ls="none", label=lab
        )
    axp.set_yticks(yy)
    axp.set_yticklabels(names)
    axp.set_ylim(len(g) - 0.5, -0.6)
    axp.set_xlim(0, 1)
    axp.set_xlabel("Predicted arrival probability")
    axp.legend(loc="lower right", handlelength=1.0)
    axp.set_title("Predictions for D1–D4", loc="left")
    return {
        "row": r,
        "match_id": e.match_id,
        "t_get_frame": t0,
        "defenders": g[["dist0", "y_4.5_1.5", "p_pi_official", "p_momentum", "p_persistence"]]
        .round(3)
        .to_dict("records"),
    }


def phase_map_data(bw=(0.75, 0.55)):
    """Kernel-smoothed arrival rate and mean predictions over distance and closing speed at reception (H = 1.5 s,
    eligible instances of all three datasets; A-League out-of-fold, DFL and Metrica with the A-League models)."""
    parts = []
    for p in (
        MAIN / "pred15_sc_4.5.csv.gz",
        MAIN / "pred15_transfer_4.5.csv.gz",
        EXT / "pred15_met_transfer_4.5.csv.gz",
    ):
        parts.append(pd.read_csv(p, usecols=["dist0", "closing", "y_4.5_1.5", "p_pi_official", "p_momentum"]))
    d = pd.concat(parts, ignore_index=True)
    gx, gy = np.linspace(4.5, 15, 106), np.linspace(-4, 8, 121)
    X, Y = np.meshgrid(gx, gy)
    out = {k: np.zeros_like(X) for k in ("y", "pi", "mom", "w")}
    for x0, c0, yv, pi, mo in d[["dist0", "closing", "y_4.5_1.5", "p_pi_official", "p_momentum"]].to_numpy():
        w = np.exp(-0.5 * (((X - x0) / bw[0]) ** 2 + ((Y - c0) / bw[1]) ** 2))
        out["w"] += w
        out["y"] += w * yv
        out["pi"] += w * pi
        out["mom"] += w * mo
    for k in ("y", "pi", "mom"):
        out[k] = out[k] / np.maximum(out["w"], 1e-9)
    return gx, gy, out, len(d)


def _phase_panel(ax, fig, cax_rect):
    gx, gy, m, n = phase_map_data()
    rgba = SEQ_GRAY(np.clip(m["y"], 0, 1))
    rgba[..., 3] = np.clip((m["w"] - 1.0) / 6.0, 0, 1)
    ax.imshow(rgba, extent=(gx[0], gx[-1], gy[0], gy[-1]), origin="lower", aspect="auto", interpolation="bilinear")
    ok = m["w"] > 2.0
    for key, colr, ls, lw in (
        ("y", INK, "-", 1.4),
        ("mom", C_MOM, (0, (4, 1.5)), 1.3),
        ("pi", C_PI, (0, (4, 1.5)), 1.3),
    ):
        Z = np.where(ok, m[key], np.nan)
        ax.contour(gx, gy, Z, levels=[0.5], colors=[colr], linewidths=lw, linestyles=[ls])
    ax.set_xlim(4.5, 15)
    ax.set_ylim(-4, 8)
    ax.axhline(0, color=LIGHT, lw=0.4, zorder=0)
    ax.set_xlabel("Distance to carrier at reception (m)")
    ax.set_ylabel("Closing speed at reception (m/s)")
    ax.set_title("50% arrival boundary", loc="left")
    handles = [
        mpl.lines.Line2D([], [], color=INK, lw=1.4, label="observed 50%"),
        mpl.lines.Line2D([], [], color=C_MOM, lw=1.3, ls=(0, (4, 1.5)), label="momentum 50%"),
        mpl.lines.Line2D([], [], color=C_PI, lw=1.3, ls=(0, (4, 1.5)), label="PI (official) 50%"),
    ]
    ax.legend(handles=handles, loc="lower right", handlelength=2.2, fontsize=5.9)
    cax = fig.add_axes(cax_rect)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap=SEQ_GRAY), cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, labelsize=5.8)
    cb.set_label("Observed arrival rate", fontsize=6.2)
    # numbers for the text: closing speed at which each 50% boundary is crossed at selected distances
    res = {"n": n}
    for key in ("y", "mom", "pi"):
        row = {}
        for dist in (6.0, 8.0, 10.0, 12.0):
            j = int(np.argmin(np.abs(gx - dist)))
            col = np.where(ok[:, j], m[key][:, j], np.nan)
            above = np.where(col >= 0.5)[0]
            row[str(dist)] = float(gy[above[0]]) if len(above) else None
        res[key] = row
    return res


def _response_panel(ax):
    bins = pd.read_csv(FD / "response_bins.csv")
    cur = J(FD / "response_curves.json")
    s = np.linspace(0, 14, 200)
    a, b = cur["sc"]["a"], cur["sc"]["b"]
    ax.axvline(4.5, color=LIGHT, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.axhline(0.5, color=LIGHT, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.plot(s, 1 / (1 + np.exp(-(a + b * s))), color=C_MOM, lw=1.4, zorder=2, label="A-League fit")
    off = {"sc": -0.12, "dfl": 0.0, "met": 0.12}
    for ds in ("sc", "dfl", "met"):
        q = bins[(bins.dataset == ds) & (bins.x_var == "momentum_sep")]
        ax.vlines(q.x + off[ds], q.lo, q.hi, color=INK, lw=0.7, zorder=3)
        dsmark(ax, q.x + off[ds], q.rate, ds, INK, ms=3.4, zorder=4)
    ax.set_xlim(0, 14)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Momentum separation $s_i(1.5)$ (m)")
    ax.set_ylabel("Observed arrival rate")
    ax.set_title("Response to momentum separation", loc="left")
    h = [mpl.lines.Line2D([], [], color=C_MOM, lw=1.4, label="A-League fit")] + ds_handles(ms=3.4)
    ax.legend(handles=h, loc="center right", handlelength=1.4)
    return cur


def fig3_example_population():
    fig = plt.figure(figsize=(W, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], width_ratios=[1.2, 1], hspace=0.42, wspace=0.34)
    ax, axp = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ex = _example_panels(ax, axp)
    label(ax, "a", x=-0.16)
    label(axp, "b", x=-0.3)
    sub = gs[1, :].subgridspec(1, 2, width_ratios=[1.2, 1], wspace=0.42)
    axc, axd = fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[0, 1])
    fig.canvas.draw()
    bb = axc.get_position()
    ex["phase"] = _phase_panel(axc, fig, [bb.x1 + 0.008, bb.y0 + 0.02, 0.008, bb.height * 0.6])
    label(axc, "c", x=-0.16)
    ex["response"] = _response_panel(axd)
    label(axd, "d", x=-0.3)
    save(fig, "Fig3_mechanism")
    return ex


# --- Figure 4: spatial bias with profiles


def fig4_pitch():
    df = pd.read_csv(MAIN / "pred15_sc_4.5.csv.gz", dtype={"match_id": str})
    ctx = pd.read_csv(MAIN / "cache/sc_context.csv.gz")
    df["x"] = ctx.carrier_x_att.to_numpy()[df.row]
    df["y"] = ctx.carrier_y.to_numpy()[df.row]
    ep = (
        df.groupby("row")
        .agg(
            match_id=("match_id", "first"),
            x=("x", "first"),
            y=("y", "first"),
            obs=("y_4.5_1.5", "sum"),
            e_def=("p_pi_official", "sum"),
            e_mom=("p_momentum", "sum"),
        )
        .dropna()
    )
    mae = {c: float((ep[c] - ep.obs).abs().mean()) for c in ("e_def", "e_mom")}
    mir = pd.concat([ep, ep.assign(y=-ep.y)], ignore_index=True)
    norm = TwoSlopeNorm(vmin=-0.4, vcenter=0, vmax=0.4)
    fig = plt.figure(figsize=(W, 4.1))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.5], hspace=0.3, wspace=0.06)
    edges = np.linspace(-52.5, 52.5, 8)
    prof = {}
    axq = fig.add_subplot(gs[1, :])
    axq.axhline(0, color=INK, lw=0.5)
    for k, (col, title, colr) in enumerate(
        (("e_def", "Pressing Intensity (official)", C_PI), ("e_mom", "Momentum model", C_MOM))
    ):
        ax = fig.add_subplot(gs[0, k])
        gx, gy, Z, mass = plot.smooth_field(mir.x.to_numpy(), mir.y.to_numpy(), (mir.obs - mir[col]).to_numpy())
        rgba = DIV(norm(Z))
        rgba[..., 3] = np.clip((mass - 4) / 16, 0, 1)
        ax.imshow(rgba, extent=(gx[0], gx[-1], gy[0], gy[-1]), origin="lower", interpolation="bilinear", zorder=2)
        plot.draw_pitch(ax, line=INK, lw=0.5, surface="white")
        ax.annotate(
            "",
            xy=(15, 37.0),
            xytext=(-15, 37.0),
            annotation_clip=False,
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.6, mutation_scale=6),
        )
        ax.set_title(title, loc="left", pad=8)
        label(ax, "ab"[k], x=-0.06, y=1.03)
        # profile along the attacking direction, with match-bootstrap intervals
        b = np.clip(np.digitize(ep.x, edges[1:-1]), 0, len(edges) - 2)
        rows = []
        for j in range(len(edges) - 1):
            s = ep[b == j]
            m, lo, hi = boot_ratio((s.obs - s[col]).to_numpy(), np.ones(len(s)), s.match_id.to_numpy(), seed=j)
            rows.append(((edges[j] + edges[j + 1]) / 2, m, lo, hi, len(s)))
        rows = np.array(rows)
        prof[col] = rows.tolist()
        dx = (-1.2, 1.2)[k]
        axq.vlines(rows[:, 0] + dx, rows[:, 2], rows[:, 3], color=colr, lw=1.0)
        axq.plot(rows[:, 0] + dx, rows[:, 1], color=colr, lw=1.2, marker="o", ms=3.4, label=title)
    axq.set_xlim(-52.5, 52.5)
    axq.set_xticks([-50, -25, 0, 25, 50])
    axq.set_xlabel("Position along the attacking direction (m)")
    axq.set_ylabel("Observed − expected\nper reception")
    axq.set_title("Bias along the pitch", loc="left")
    axq.legend(loc="upper left", handlelength=1.6)
    label(axq, "c", x=-0.1, y=1.03)
    cax = fig.add_axes([0.40, 0.95, 0.22, 0.016])
    cb = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=cax, orientation="horizontal", ticks=[-0.4, 0, 0.4]
    )
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, labelsize=5.8)
    cb.ax.xaxis.set_ticks_position("top")
    cb.set_label("Observed − expected arrivals per reception", fontsize=6.2, labelpad=2)
    cb.ax.xaxis.set_label_position("top")
    save(fig, "Fig4_pitch")
    return {"mae": mae, "profile": prof}


# --- Figure 8: roles, phases and outcomes


def _bands(ax, n):
    for i in range(0, n, 2):
        ax.axhspan(i - 0.5, i + 0.5, color=BAND, lw=0, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def fig8_roles_outcomes():
    t = pd.read_csv(EXT / "roles_oe.csv")
    t = t[t.model == "persistence"]
    fig = plt.figure(figsize=(W, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.95], width_ratios=[1.15, 1], hspace=0.5, wspace=0.55, top=0.92)
    order = ["CB", "FB", "DM", "AM", "W", "FW"]
    names = {
        "CB": "Center back",
        "FB": "Full back",
        "DM": "Defensive mid.",
        "AM": "Attacking mid.",
        "W": "Winger",
        "FW": "Forward",
    }
    ticks = [0.5, 0.75, 1, 1.5, 2]

    def logx(ax):
        ax.set_xscale("log")
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{v:g}" for v in ticks])
        ax.minorticks_off()
        ax.axvline(1, color=INK, lw=0.5)

    ax = fig.add_subplot(gs[0, 0])
    logx(ax)
    for ds, off in (("sc", -0.18), ("dfl", 0.18)):
        for hh, colr in ((1.5, C_PERS_L), (3.0, C_PERS)):
            sub = t[(t.dataset == ds) & (t.H == hh) & (t.variable == "role")].set_index("group")
            for i, g in enumerate(order):
                if g not in sub.index:
                    continue
                r = sub.loc[g]
                y = i + off + (0.07 if hh == 3.0 else -0.07)
                ax.hlines(y, r.lo, r.hi, color=colr, lw=1.0)
                dsmark(ax, r.oe, y, ds, colr, ms=3.6)
    _bands(ax, len(order))
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[g] for g in order])
    ax.set_ylim(len(order) - 0.5, -0.6)
    ax.set_xlim(0.38, 2.6)
    ax.set_xlabel("Observed / expected arrivals")
    ax.set_title("Role of the defender", loc="left")
    hnd = ds_handles(ms=3.6, which=("sc", "dfl")) + [
        mpl.lines.Line2D([], [], color=C_PERS_L, lw=1.2, label="1.5 s"),
        mpl.lines.Line2D([], [], color=C_PERS, lw=1.2, label="3 s"),
    ]
    fig.legend(
        handles=hnd, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, columnspacing=1.2, handlelength=1.4
    )
    label(ax, "a", x=-0.45)
    ax = fig.add_subplot(gs[0, 1])
    logx(ax)
    ph = ["high block", "medium block", "low block", "transition", "chaotic"]
    for hh, colr, off in ((1.5, C_PERS_L, -0.1), (3.0, C_PERS, 0.1)):
        sub = t[(t.dataset == "sc") & (t.H == hh) & (t.variable == "phase")].set_index("group")
        for i, g in enumerate(ph):
            if g not in sub.index:
                continue
            r = sub.loc[g]
            ax.hlines(i + off, r.lo, r.hi, color=colr, lw=1.0)
            dsmark(ax, r.oe, i + off, "sc", colr, ms=3.6)
    _bands(ax, len(ph))
    ax.set_yticks(range(len(ph)))
    ax.set_yticklabels([p[0].upper() + p[1:] for p in ph])
    ax.set_ylim(len(ph) - 0.5, -0.6)
    ax.set_xlim(0.38, 2.6)
    ax.set_xlabel("Observed / expected arrivals")
    ax.set_title("Phase of play (A-League)", loc="left")
    label(ax, "b", x=-0.42)
    # (c) possession outcomes
    ax = fig.add_subplot(gs[1, :])
    df = pd.read_csv(MAIN / "outcomes.csv")
    outcomes = [
        "Pressing event",
        "Release within 1 s",
        "Forced backward",
        "Possession loss",
        "Pass failure | xPass",
    ]
    olab = [
        "Provider's pressing\nengagement",
        "Release within 1 s",
        "Backward pass\nforced by pressure",
        "Possession loss",
        "Pass failure\n(beyond xPass)",
    ]
    measures = [
        ("Distance", "Distance", C_DIST, "o"),
        ("Pressing Intensity|any", "PI (official)", C_PI, "o"),
        ("Momentum model|any", "Momentum model", C_MOM, "o"),
        ("Gradient boosting|any", "Gradient boosting", C_GBM, "o"),
    ]
    offs = np.linspace(-0.27, 0.27, len(measures))
    ax.axvline(0, color=INK, lw=0.5)
    for i, o in enumerate(outcomes):
        for (m, lab, col, mk), off in zip(measures, offs):
            r = df[(df.outcome == o) & (df.measure == m)].iloc[0]
            ax.hlines(i + off, r.lo, r.hi, color=col, lw=1.3)
            ax.plot(
                r["mean"],
                i + off,
                mk,
                color=col,
                ms=3.8,
                mfc=fill(col),
                mec=col,
                mew=0.8,
                label=lab if i == 0 else None,
                zorder=4,
            )
    _bands(ax, len(outcomes))
    ax.set_yticks(range(len(outcomes)))
    ax.set_yticklabels(olab, fontsize=6.3)
    ax.set_ylim(len(outcomes) - 0.5, -0.55)
    ax.set_xlabel("Gain in out-of-sample log-likelihood over the baseline (%)")
    ax.set_title("Possession outcomes (A-League)", loc="left")
    ax.legend(loc="lower right", ncol=2, handlelength=1.0, columnspacing=1.0)
    label(ax, "c", x=-0.13)
    save(fig, "Fig8_roles_outcomes")


# --- Appendix: smoothing


def figA4_smoothing():
    variants = [
        ("", "Raw", INK, "o"),
        ("_causal", "Causal smoothing", MUTED, "o"),
        ("_centred", "Centered smoothing", C_DIST, "o"),
    ]
    T = {v: J(ROOT / f"results/main{v}/table1.json")["sc_4.5"]["metrics"] for v, *_ in variants}
    Hz = {v: J(ROOT / f"results/main{v}/horizon.json") for v, *_ in variants}
    auc_rows = [
        ("pi_official", "PI (official)"),
        ("distance", "Distance"),
        ("capability", "Capability model"),
        ("momentum", "Momentum model"),
        ("persistence", "Persistence model"),
    ]
    gain_rows = [
        ("sc", "mom+cap", "Capability, A-League"),
        ("dfl", "mom+cap", "Capability, DFL"),
        ("sc", "persistence", "Persistence, A-League"),
        ("dfl", "persistence", "Persistence, DFL"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.2), gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.9})
    for j, (v, vl, col, mk) in enumerate(variants):
        for i, (k, _) in enumerate(auc_rows):
            r = T[v][k]["auc"]
            y = i + (j - 1) * 0.22
            axes[0].hlines(y, r["lo"], r["hi"], color=col, lw=1.0)
            axes[0].plot(r["mean"], y, mk, color=col, markersize=3.5, label=vl if i == 0 else None)
        for i, (dom, k, _) in enumerate(gain_rows):
            r = Hz[v][f"{dom}_4.5_3.0"]["metrics"][k]["ll_gain_pct_vs_momentum"]
            y = i + (j - 1) * 0.22
            axes[1].hlines(y, r["lo"], r["hi"], color=col, lw=1.0)
            axes[1].plot(r["mean"], y, mk, color=col, markersize=3.5)
    axes[1].axvline(0, color=INK, lw=0.5)
    for ax, rows, xl in ((axes[0], auc_rows, "AUC"), (axes[1], gain_rows, "Gain over momentum at 3 s (%)")):
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[-1] for r in rows])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlabel(xl)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.1), ncol=3, handlelength=1, columnspacing=1.2)
    label(axes[0], "a", x=-0.75)
    label(axes[1], "b", x=-0.85)
    save(fig, "FigA4_smoothing")
