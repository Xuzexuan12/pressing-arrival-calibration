#!/usr/bin/env python3
"""Step 9. Figures 2–8 and A1–A4. Writes PDF and PNG files to results/figures.

Main text
  Fig2_calibration      reliability diagrams; AUC and ECE of all estimates
  Fig3_mechanism        one reception; arrival over distance and closing speed; response curve for three providers
  Fig4_pitch            spatial bias with profiles along the attacking direction
  Fig5_landscape        out-of-sample likelihood over the capability and persistence parameter grids
  Fig6_beyond           gains over momentum by component, horizon and dataset; interaction coefficients
  Fig7_hazard           time-resolved calibration of the competing-risks model; release hazard in transfer
  Fig8_roles_outcomes   observed/expected arrivals by role and phase; possession outcomes
Appendix: FigA1_intercept, FigA2_horizon_auc, FigA3_landscapes, FigA4_smoothing
"""

from __future__ import annotations

import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from pressing import figure_panels as panels
from pressing.figure_panels import (
    C_CA,
    C_CAP,
    C_DIST,
    C_GBM,
    C_MOM,
    C_PERS,
    C_PERS_L,
    C_PI,
    C_REC,
    CHK,
    DIV,
    DS,
    EXT,
    FD,
    INK,
    INT,
    LIGHT,
    MAIN,
    OUT,
    H,
    J,
    W,
    ds_handles,
    dsmark,
    label,
    save,
)

NUMBERS = {}  # values quoted in the text, written to results/figures/figure_numbers.json


# --- Figure 2: calibration and ranking


ROW_MODELS = [
    ("pi_official", "PI (official)", C_PI),
    ("pi_documented", "PI (documented)", C_PI),
    ("pi_recal", "PI recalibrated", C_REC),
    ("tti_refit", "Refitted TTI", C_REC),
    ("distance", "Distance", C_DIST),
    ("capability", "Capability", C_CAP),
    ("momentum", "Momentum", C_MOM),
    ("persistence", "Persistence", C_PERS),
    ("ca", "Constant acceleration", C_CA),
    ("gbm", "Gradient boosting", C_GBM),
]


def _dotplot(ax, sets, metric, rows):
    off = {"sc": 0.24, "dfl": 0.0, "met": -0.24}
    for i, (key, _, col) in enumerate(rows):
        y0 = len(rows) - 1 - i
        if i % 2 == 0:
            ax.axhspan(y0 - 0.5, y0 + 0.5, color=panels.BAND, lw=0, zorder=0)
        for ds, m in sets.items():
            v = m[key][metric]
            ax.plot([v["lo"], v["hi"]], [y0 + off[ds]] * 2, color=col, lw=0.9, zorder=2)
            dsmark(ax, v["mean"], y0 + off[ds], ds, col, ms=3.6, zorder=3)
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.set_yticks(range(len(rows)))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def fig2_calibration():
    models = [
        ("p_pi_official", "PI (official)", C_PI, "o"),
        ("p_pi_recal", "PI recalibrated", C_REC, "o"),
        ("p_momentum", "Momentum model", C_MOM, "o"),
    ]
    datasets = [
        (MAIN / "pred15_sc_4.5.csv.gz", "A-League"),
        (MAIN / "pred15_transfer_4.5.csv.gz", "DFL (transfer)"),
        (EXT / "pred15_met_transfer_4.5.csv.gz", "Metrica (transfer)"),
    ]
    fig = plt.figure(figsize=(W, 5.7))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.86, 1.0], hspace=0.42, top=0.93)
    top = outer[0].subgridspec(1, 3, wspace=0.32)
    share = {}
    for k, (path, title) in enumerate(datasets):
        ax = fig.add_subplot(top[0, k])
        df = pd.read_csv(path, dtype={"match_id": str})
        panels.reliability_panel(ax, df, "y_4.5_1.5", models)
        ax.set_yticks([1e-3, 1e-2, 1e-1, 1])
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Observed frequency" if k == 0 else "")
        ax.set_title(title, loc="left")
        share[title] = float((df.p_pi_official < 0.01).mean())
        label(ax, "abc"[k], x=-0.3 if k == 0 else -0.2)
    NUMBERS["share_pi_below_0.01"] = share
    hnd = [
        mpl.lines.Line2D(
            [],
            [],
            color=c,
            lw=1.5,
            ls=(0, (3, 1.5)) if c == C_REC else "-",
            marker="o",
            ms=3.6,
            mfc=panels.fill(c),
            mec=c,
            mew=0.8,
            label=n,
        )
        for _, n, c, _ in models
    ]
    fig.legend(handles=hnd, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.8)
    t1, ext = J(MAIN / "table1.json"), J(EXT / "external.json")
    sets = {
        "sc": t1["sc_4.5"]["metrics"],
        "dfl": t1["transfer_4.5"]["metrics"],
        "met": ext["transfer_4.5_1.5"]["metrics"],
    }
    bot = outer[1].subgridspec(1, 2, wspace=0.08)
    ax = fig.add_subplot(bot[0, 0])
    _dotplot(ax, sets, "auc", ROW_MODELS)
    ax.set_yticklabels([n for _, n, _ in ROW_MODELS][::-1])
    ax.set_xlim(0.69, 1.0)
    ax.set_xlabel("AUC (ranking of defenders)")
    ax.set_title("Discrimination", loc="left")
    label(ax, "d", x=-0.42)
    ax2 = fig.add_subplot(bot[0, 1], sharey=ax)
    _dotplot(ax2, sets, "ece", ROW_MODELS)
    ax2.tick_params(labelleft=False)
    ax2.set_xlim(0, 0.13)
    ax2.set_xlabel("ECE (calibration error)")
    ax2.set_title("Calibration", loc="left")
    label(ax2, "e", x=-0.06)
    fig.legend(
        handles=ds_handles(ms=3.6, labels={"dfl": "DFL (transfer)", "met": "Metrica (transfer)"}),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.035),
        ncol=3,
        columnspacing=1.6,
        handletextpad=0.3,
    )
    save(fig, "Fig2_calibration")


# --- Figure 5: likelihood landscapes


def _persistence_map(ax, L, ds, h, norm, sel=True, cbar=False):
    q = L[(L.dataset == ds) & (L.H == h) & (L.model == "persistence")].pivot(
        index="p1", columns="p2", values="gain"
    )
    td, tc = q.index.to_numpy(), q.columns.to_numpy()
    e_c = np.r_[tc - 0.1, tc[-1] + 0.1]
    e_d = np.r_[td - 0.1, td[-1] + 0.1]
    im = ax.pcolormesh(e_c, e_d, q.to_numpy(), cmap=DIV, norm=norm, shading="flat", rasterized=True)
    ax.contour(tc, td, q.to_numpy(), levels=[0], colors=[INK], linewidths=0.6)
    ax.set_xlim(-0.1, 3.1)
    ax.set_ylim(-0.1, 3.1)
    ax.set_aspect("equal")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_yticks([0, 1, 2, 3])
    best = q.stack().idxmax()
    if sel:
        ax.plot(best[1], best[0], "o", ms=4.2, mfc="none", mec=INK, mew=1.0, zorder=6)
    return im, (float(best[0]), float(best[1]), float(q.to_numpy().max()))


def fig5_landscape():
    L = pd.read_csv(FD / "landscape.csv")
    hz, ext = J(MAIN / "horizon.json"), J(EXT / "external.json")
    fig = plt.figure(figsize=(W, 4.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1.0], hspace=0.55)
    top = outer[0].subgridspec(1, 2, wspace=0.32)
    # (a) capability: gain over momentum against the damping rate (best v_max), all datasets
    ax = fig.add_subplot(top[0, 0])
    ax.axhline(0, color=INK, lw=0.5)
    prof = {}
    for ds in ("sc", "dfl", "met"):
        for h, ls in ((1.5, "-"), (3.0, (0, (3, 1.5)))):
            c = L[(L.dataset == ds) & (L.H == h) & (L.model == "capability")].groupby("p1").gain.max()
            ax.plot(c.index, c.values, color=C_CAP, lw=1.1, ls=ls, zorder=3)
            dsmark(ax, c.index, c.values, ds, C_CAP, ms=3.2, zorder=4)
            prof[f"{ds}_{h}"] = c.round(2).to_dict()
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 3])
    ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "3"])
    ax.minorticks_off()
    ax.set_ylim(-95, 10)
    ax.set_xlabel("Damping rate $\\alpha$ (s$^{-1}$)")
    ax.set_ylabel("Gain over momentum (%)")
    hnd = ds_handles(color=C_CAP, ms=3.2) + [
        mpl.lines.Line2D([], [], color=C_CAP, lw=1.1, label="1.5 s"),
        mpl.lines.Line2D([], [], color=C_CAP, lw=1.1, ls=(0, (3, 1.5)), label="3 s"),
    ]
    ax.legend(handles=hnd, loc="lower left", ncol=2, handlelength=1.6, columnspacing=0.8)
    ax.set_title("Capability model", loc="left")
    label(ax, "a", x=-0.2)
    NUMBERS["capability_profile"] = prof
    # (b) persistence times selected in the folds, against the horizon
    ax = fig.add_subplot(top[0, 1])
    get = {
        "sc": lambda h: hz[f"sc_4.5_{h}"],
        "dfl": lambda h: hz[f"dfl_4.5_{h}"],
        "met": lambda h: ext[f"hz_lomo_4.5_{h}"],
    }
    ax.plot([1, 3], [1, 3], color=LIGHT, lw=0.8, ls=(0, (2, 2)), zorder=1)
    off = {"sc": -0.04, "dfl": 0.0, "met": 0.04}
    sel = {}
    for ds in ("sc", "dfl", "met"):
        for who, col, ls in (("td", C_PERS, "-"), ("tc", C_PERS_L, (0, (3, 1.5)))):
            med = [float(np.median([kk[who] for kk in get[ds](h)["keys"]])) for h in H]
            x = np.array(H) + off[ds]
            ax.plot(x, med, color=col, lw=1.1, ls=ls, zorder=3)
            dsmark(ax, x, med, ds, col, ms=3.2, zorder=4)
            sel[f"{ds}_{who}"] = med
    NUMBERS["persistence_selected_median"] = sel
    hnd = [
        mpl.lines.Line2D([], [], color=C_PERS, lw=1.2, label="Defender $\\tau_d$"),
        mpl.lines.Line2D([], [], color=C_PERS_L, lw=1.2, ls=(0, (3, 1.5)), label="Carrier $\\tau_c$"),
    ]
    ax.legend(handles=hnd, loc="upper left", handlelength=1.8)
    ax.set_xticks(H)
    ax.set_xticklabels(["1", "1.5", "2", "2.5", "3"])
    ax.set_ylim(0, 3.1)
    ax.set_xlabel("Horizon (s)")
    ax.set_ylabel("Persistence time (s)")
    ax.set_title("Persistence model: selected times", loc="left")
    label(ax, "b", x=-0.2)
    # (c-e) persistence landscapes, A-League
    bot = outer[1].subgridspec(1, 4, width_ratios=[1, 1, 1, 0.05], wspace=0.18)
    normp = TwoSlopeNorm(vmin=-30, vcenter=0, vmax=8)
    best = {}
    for k, h in enumerate((1.0, 2.0, 3.0)):
        ax = fig.add_subplot(bot[0, k])
        im, best[h] = _persistence_map(ax, L, "sc", h, normp)
        ax.set_xlabel("Carrier $\\tau_c$ (s)")
        ax.set_ylabel("Defender $\\tau_d$ (s)" if k == 0 else "")
        if k:
            ax.set_yticklabels([])
        ax.set_title(f"A-League, {h:.0f} s", loc="left")
        label(ax, "cde"[k], x=-0.3 if k == 0 else -0.1)
    NUMBERS["persistence_best_fixed_pair_sc"] = best
    cax = fig.add_subplot(bot[0, 3])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=normp, cmap=DIV), cax=cax, ticks=[-30, -15, 0, 4, 8])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, labelsize=5.8)
    cb.set_label("Gain over momentum (%)", fontsize=6.2)
    save(fig, "Fig5_landscape")


# --- Figure 6: information beyond momentum


def gains_table():
    hz, ext = J(MAIN / "horizon.json"), J(EXT / "external.json")
    gi = {
        "sc": pd.read_csv(INT / "gains_sc.csv"),
        "dfl": pd.read_csv(INT / "gains_bl.csv"),
        "transfer": pd.read_csv(INT / "gains_transfer.csv"),
        "met": pd.read_csv(CHK / "interaction_gains_met.csv"),
    }
    ab = pd.read_csv(MAIN / "interaction_ablation.csv")
    rows = []
    for blk in ("sc", "dfl", "transfer", "met"):
        for h in H:
            m = (ext[f"hz_lomo_4.5_{h}"] if blk == "met" else hz[f"{blk}_4.5_{h}"])["metrics"]
            for comp, key in (("persistence", "persistence"), ("capability", "mom+cap")):
                r = m[key]["ll_gain_pct_vs_momentum"]
                rows.append((blk, h, comp, r["mean"], r["lo"], r["hi"]))
            g = gi[blk]
            r = g[(g.model == "mom+int") & (g.base == "momentum") & (g.R == 4.5) & (g.H == h)].iloc[0]
            rows.append((blk, h, "interaction", r.gain, r.lo, r.hi))
            dom = {"sc": "sc", "dfl": "bl"}.get(blk)
            if dom:
                r = ab[(ab.domain == dom) & (ab.dropped == f"over_persistence_{h}")].iloc[0]
                rows.append((blk, h, "int_over_pers", r["mean"], r.lo, r.hi))
            else:
                rows.append((blk, h, "int_over_pers", np.nan, np.nan, np.nan))
    return pd.DataFrame(rows, columns=["block", "H", "comp", "mean", "lo", "hi"])


def fig6_beyond():
    G = gains_table()
    G.to_csv(OUT / "fig6_gains.csv", index=False)
    fig = plt.figure(figsize=(W, 4.7))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.85, 1.0], hspace=0.5)
    # (a-c) gain over momentum against the horizon, one panel per component
    top = outer[0].subgridspec(1, 3, wspace=0.12)
    comps = [
        ("persistence", "Velocity decay (persistence)", C_PERS),
        ("interaction", "Interaction terms", C_GBM),
        ("capability", "Capability margin", C_CAP),
    ]
    off = {"sc": -0.06, "dfl": 0.0, "met": 0.06}
    for k, (comp, title, col) in enumerate(comps):
        ax = fig.add_subplot(top[0, k], sharey=fig.axes[0] if k else None)
        ax.axhline(0, color=INK, lw=0.5)
        for blk, ds in (("sc", "sc"), ("dfl", "dfl"), ("met", "met")):
            r = G[(G.block == blk) & (G.comp == comp)].sort_values("H")
            x = r.H.to_numpy() + off[ds]
            ax.vlines(x, r.lo, r.hi, color=col, lw=0.8, alpha=0.8, zorder=2)
            ax.plot(x, r["mean"], color=col, lw=0.8, alpha=0.6, zorder=2)
            dsmark(ax, x, r["mean"].to_numpy(), ds, col, ms=3.4, zorder=3)
        ax.set_xticks(H)
        ax.set_xticklabels(["1", "1.5", "2", "2.5", "3"])
        ax.set_xlabel("Horizon (s)")
        if k == 0:
            ax.set_ylabel("Gain over momentum (%)")
        else:
            ax.tick_params(labelleft=False)
        ax.set_title(title, loc="left")
        label(ax, "abc"[k], x=-0.22 if k == 0 else -0.08)
    fig.axes[0].set_ylim(min(-6, G.lo.min() - 0.5), G[G.block != "transfer"].hi.max() + 0.5)
    # (d) interaction coefficients at 3 s
    coef = pd.read_csv(MAIN / "interaction_coef.csv")
    cm = pd.read_csv(CHK / "interaction_coef_met.csv")
    cm = cm[cm.R == 4.5].assign(domain="met", p_holm=np.nan)
    coef = pd.concat([coef, cm], ignore_index=True)
    terms = [
        ("sole_marker", "Sole marker"),
        ("mark_dist", "Marking distance"),
        ("gap_best", "Teammate gap"),
        ("cos_to_mark", "Tracking runner"),
        ("lane_dist", "Lane distance"),
        ("depth_rel", "Goal-side depth"),
    ]
    bot = outer[1].subgridspec(1, 2, width_ratios=[1.0, 0.55], wspace=0.1)
    ax = fig.add_subplot(bot[0, 0])
    ax.axvline(0, color=INK, lw=0.5)
    for i in range(len(terms)):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color=panels.BAND, lw=0, zorder=0)
    for dom, ds, o in (("sc", "sc", -0.22), ("bl", "dfl", 0.0), ("met", "met", 0.22)):
        c = coef[(coef.domain == dom) & (coef.H == 3.0)].set_index("term")
        for i, (t, _) in enumerate(terms):
            sig = dom != "met" and c.loc[t, "p_holm"] < 0.05
            col = C_GBM if sig else LIGHT
            ax.hlines(i + o, c.loc[t, "lo"], c.loc[t, "hi"], color=col, lw=1.0, zorder=2)
            dsmark(ax, c.loc[t, "coef"], i + o, ds, col, ms=3.6, zorder=3)
    ax.set_yticks(range(len(terms)))
    ax.set_yticklabels([t[1] for t in terms])
    ax.set_ylim(len(terms) - 0.5, -0.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Standardized coefficient at 3 s")
    ax.set_title("Interaction terms at 3 s", loc="left")
    hnd = ds_handles(ms=3.6) + [
        mpl.lines.Line2D([], [], color=C_GBM, lw=1.2, label="Holm-adjusted $p<0.05$"),
        mpl.lines.Line2D([], [], color=LIGHT, lw=1.2, label="Other / untested"),
    ]
    ax.legend(handles=hnd, loc="upper left", bbox_to_anchor=(1.03, 1.0), handlelength=1.4)
    label(ax, "d", x=-0.3)
    save(fig, "Fig6_beyond")


# --- Figure 7: time-resolved model


def fig7_hazard():
    ht = pd.read_csv(FD / "hazard_time.csv")
    rt = pd.read_csv(FD / "release_time.csv")
    hzd = J(EXT / "hazard.json")
    fig = plt.figure(figsize=(W, 4.75))
    gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.32, top=0.9)
    sets = [
        ("sc", "within", "A-League"),
        ("dfl", "transfer", "DFL (transfer)"),
        ("met", "transfer", "Metrica (transfer)"),
    ]
    marks = np.round(np.arange(0.5, 3.01, 0.5), 1)
    dashed = (0, (3, 1.5))
    for k, (ds, st, title) in enumerate(sets):
        ax = fig.add_subplot(gs[0, k])
        for gi in range(4):  # risk groups, lowest to highest
            q = ht[(ht.dataset == ds) & (ht.setting == st) & (ht.group == gi)]
            ax.plot(
                np.r_[0, q.t],
                np.r_[0, q.pred],
                color=C_MOM,
                lw=1.3,
                ls="-" if st == "within" else dashed,
                zorder=3,
            )
            o = q[q.t.isin(marks)]
            ax.vlines(o.t, o.lo, o.hi, color=INK, lw=0.7, zorder=4)
            ax.plot(o.t, o.obs, "o", color=INK, ms=3.0, mfc="white", mew=0.9, zorder=5)
        ax.set_xlim(0, 3.0)
        ax.set_ylim(0, 1.0)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xlabel("Time after reception (s)")
        ax.set_ylabel("Arrival before release" if k == 0 else "")
        ax.set_title(title, loc="left")
        label(ax, "abc"[k], x=-0.28 if k == 0 else -0.18)
    rel = {}
    for k, (ds, title) in enumerate((("dfl", "DFL"), ("met", "Metrica"))):
        ax = fig.add_subplot(gs[1, k])
        w = rt[(rt.dataset == ds) & (rt.setting == "within")]
        tr = rt[(rt.dataset == ds) & (rt.setting == "transfer")]
        ax.plot(np.r_[0, tr.t], np.r_[1, tr.pred], color=C_MOM, lw=1.3, ls=dashed)
        ax.plot(np.r_[0, w.t], np.r_[1, w.pred], color=C_MOM, lw=1.3)
        o = w[w.t.isin(np.round(np.arange(0.3, 3.01, 0.3), 1))]
        ax.vlines(o.t, o.lo, o.hi, color=INK, lw=0.7)
        ax.plot(o.t, o.obs, "o", color=INK, ms=3.0, mfc="white", mew=0.9)
        rel[ds] = {
            "observed": 1 - float(w[w.t == 1.5].obs.iloc[0]),
            "transfer": 1 - float(tr[tr.t == 1.5].pred.iloc[0]),
            "refitted": 1 - float(w[w.t == 1.5].pred.iloc[0]),
        }
        ax.set_xlim(0, 3.0)
        ax.set_ylim(0, 1.0)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xlabel("Time after reception (s)")
        ax.set_ylabel("Possession not yet released" if k == 0 else "")
        ax.set_title(f"Release, {title}", loc="left")
        label(ax, "de"[k], x=-0.28 if k == 0 else -0.18)
    NUMBERS["release_by_1.5s"] = rel
    h = [
        mpl.lines.Line2D([], [], color=C_MOM, lw=1.3, label="fitted on the same league"),
        mpl.lines.Line2D([], [], color=C_MOM, lw=1.3, ls=dashed, label="A-League model"),
        mpl.lines.Line2D([], [], color=INK, lw=0, marker="o", ms=3.0, mfc="white", mew=0.9, label="observed"),
    ]
    fig.legend(
        handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=2.0, columnspacing=1.6
    )
    # (f) two definitions of the arrival probability
    ax = fig.add_subplot(gs[1, 2])
    keys = (("sc_within_4.5", "sc", -0.08), ("dfl_transfer_4.5", "dfl", 0.0), ("met_transfer_4.5", "met", 0.08))
    for key, ds, off in keys:
        for h_ in H:
            e_c = hzd[key][str(h_)]["cif"]["ece"]["mean"]
            e_k = hzd[key][str(h_)]["conditional"]["ece"]["mean"]
            ax.plot([h_ + off, h_ + off], [e_c, e_k], color=LIGHT, lw=0.8, zorder=2)
            dsmark(ax, h_ + off, e_k, ds, C_DIST, ms=3.3)
            dsmark(ax, h_ + off, e_c, ds, C_MOM, ms=3.3)
    hnd = [
        mpl.lines.Line2D([], [], color=C_MOM, lw=0, marker="o", ms=3.3, label="before release"),
        mpl.lines.Line2D([], [], color=C_DIST, lw=0, marker="o", ms=3.3, label="if possession continued"),
    ]
    hnd += ds_handles(ms=3.3, which=("dfl", "met"))
    ax.legend(handles=hnd, loc="upper left", handlelength=0.8)
    ax.set_xticks(H)
    ax.set_xticklabels(["1", "1.5", "2", "2.5", "3"])
    ax.set_ylim(0, 0.16)
    ax.set_xlabel("Horizon (s)")
    ax.set_ylabel("ECE")
    ax.set_title("Target definition", loc="left")
    label(ax, "f", x=-0.28)
    save(fig, "Fig7_hazard")


# --- Appendix


def figA1_intercept():
    models = [
        ("p_pi_official", "PI (official)", C_PI, "o"),
        ("p_pi_recal", "PI recalibrated", C_REC, "o"),
        ("p_momentum", "Momentum model", C_MOM, "o"),
    ]
    datasets = [
        (MAIN / "pred15_sc_2.0.csv.gz", "A-League"),
        (MAIN / "pred15_transfer_2.0.csv.gz", "DFL (transfer)"),
        (EXT / "pred15_met_transfer_2.0.csv.gz", "Metrica (transfer)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), gridspec_kw={"wspace": 0.35})
    for k, (p, title) in enumerate(datasets):
        panels.reliability_panel(axes[k], pd.read_csv(p, dtype={"match_id": str}), "y_2.0_1.5", models)
        axes[k].set_title(title, loc="left")
        axes[k].set_xlabel("Predicted probability")
        axes[k].set_ylabel("Observed frequency" if k == 0 else "")
        label(axes[k], "abc"[k], x=-0.3 if k == 0 else -0.18)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3, handlelength=1.8)
    save(fig, "FigA1_intercept")


def figA2_horizon_auc():
    hz, ext = J(MAIN / "horizon.json"), J(EXT / "external.json")
    get = {
        "sc": lambda h: hz[f"sc_4.5_{h}"],
        "dfl": lambda h: hz[f"dfl_4.5_{h}"],
        "met": lambda h: ext[f"hz_lomo_4.5_{h}"],
    }
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw={"wspace": 0.3})
    models = [
        ("momentum", "Momentum", C_MOM, "-"),
        ("persistence", "Persistence", C_PERS, (0, (3, 1.5))),
        ("capability", "Capability", C_CAP, "-"),
        ("pi_official", "PI (official)", C_PI, "-"),
    ]
    for k, ds in enumerate(("sc", "dfl", "met")):
        ax = axes[k]
        for m, lab, col, ls in models:
            st = np.array([[get[ds](h)["metrics"][m]["auc"][q] for q in ("mean", "lo", "hi")] for h in H])
            ax.fill_between(H, st[:, 1], st[:, 2], color=col, alpha=0.12, lw=0)
            ax.plot(H, st[:, 0], color=col, lw=1.2, ls=ls, marker="o", markersize=2.4, label=lab)
        ax.set_ylim(0.5, 1.0)
        ax.set_xticks([1, 2, 3])
        ax.set_xlabel("Horizon (s)")
        ax.set_ylabel("AUC" if k == 0 else "")
        ax.set_title({"sc": "A-League", "dfl": "DFL", "met": "Metrica"}[ds], loc="left")
        label(ax, "abc"[k], x=-0.25 if k == 0 else -0.15)
    axes[0].legend(loc="lower left", handlelength=1.8, fontsize=5.8)
    save(fig, "FigA2_horizon_auc")


def figA3_landscapes():
    L = pd.read_csv(FD / "landscape.csv")
    normc = TwoSlopeNorm(vmin=-90, vcenter=0, vmax=10)
    normp = TwoSlopeNorm(vmin=-30, vcenter=0, vmax=8)
    fig = plt.figure(figsize=(5.8, 7.6))
    gs = fig.add_gridspec(
        4, 4, width_ratios=[1, 1, 1, 0.05], height_ratios=[0.9, 1, 1, 1], hspace=0.5, wspace=0.15
    )
    best = {}
    for c, ds in enumerate(("sc", "dfl", "met")):
        ax = fig.add_subplot(gs[0, c])
        q = L[(L.dataset == ds) & (L.H == 1.5) & (L.model == "capability")].pivot(
            index="p1", columns="p2", values="gain"
        )
        ax.imshow(q.to_numpy(), cmap=DIV, norm=normc, aspect="auto", origin="upper")
        ax.set_xticks(range(q.shape[1]))
        ax.set_xticklabels([f"{v:g}" for v in q.columns], fontsize=5.6)
        ax.set_yticks(range(q.shape[0]))
        ax.set_yticklabels([f"{v:g}" for v in q.index] if c == 0 else [], fontsize=5.6)
        ax.set_xlabel("$v_{\\max}$ (m/s)")
        if c == 0:
            ax.set_ylabel("Damping rate $\\alpha$ (s$^{-1}$)")
        ax.set_title(f"Capability, {DS[ds][0]}, 1.5 s", loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    cax = fig.add_subplot(gs[0, 3])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=normc, cmap=DIV), cax=cax, ticks=[-90, -45, 0, 10])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, labelsize=5.8)
    cb.set_label("Gain (%)", fontsize=6.2)
    for r, ds in enumerate(("sc", "dfl", "met"), start=1):
        for c, h in enumerate((1.0, 2.0, 3.0)):
            ax = fig.add_subplot(gs[r, c])
            _, best[f"{ds}_{h}"] = _persistence_map(ax, L, ds, h, normp)
            ax.set_title(f"Persistence, {DS[ds][0]}, {h:.0f} s", loc="left", fontsize=6.8)
            ax.set_xlabel("Carrier $\\tau_c$ (s)" if r == 3 else "")
            ax.set_ylabel("Defender $\\tau_d$ (s)" if c == 0 else "")
            if c:
                ax.set_yticklabels([])
            if r < 3:
                ax.set_xticklabels([])
    cax = fig.add_subplot(gs[2, 3])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=normp, cmap=DIV), cax=cax, ticks=[-30, -15, 0, 4, 8])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, labelsize=5.8)
    cb.set_label("Gain over momentum (%)", fontsize=6.2)
    NUMBERS["persistence_best_fixed_pair_all"] = best
    save(fig, "FigA3_landscapes")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig2_calibration()
    ex = panels.fig3_example_population()
    (OUT / "example_reception.json").write_text(json.dumps(ex, indent=1, default=float) + "\n")
    NUMBERS["pitch"] = panels.fig4_pitch()
    fig5_landscape()
    fig6_beyond()
    fig7_hazard()
    panels.fig8_roles_outcomes()
    figA1_intercept()
    figA2_horizon_auc()
    figA3_landscapes()
    panels.figA4_smoothing()
    (OUT / "figure_numbers.json").write_text(json.dumps(NUMBERS, indent=1, default=float) + "\n")
    print("Figures written to", OUT)
