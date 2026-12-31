#!/usr/bin/env python3
"""Step 5. Main analyses for the A-League and DFL data.

  table1     unified models at H = 1.5 s (momentum = Eq. 4), extra baselines, calibration slope/intercept,
             quantile-bin ECE, paired differences, cluster-bootstrap and t intervals
  horizon    identifiable capability model (damped motion with bounded speed), joint drift times of
             defender and carrier, gains over momentum, 1-3 s
  censoring  arrival before release (no eligibility filter) and inverse-probability-of-eligibility weights
  subsets    detected-at-reception defenders and receptions that satisfy the tracking possession rule
  outcomes   possession outcomes with three aggregation rules
  interact   enumerated match bootstrap with Holm correction, correlations/VIF, leave-one-term-out ablation
Outputs: results/main/*.json|csv
"""

from __future__ import annotations

import json
import math
from itertools import combinations_with_replacement
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from pressing import calibration as core
from pressing.calibration import HORIZONS, LOGIT_TERMS, RADII
from pressing.episodes import match_group_folds
from pressing.study import ROOT

CACHE = ROOT / "results/main/cache"
OUT = ROOT / "results/main"
NT = 30
TT = np.arange(1, NT + 1) * 0.1
NBOOT = 2000
PERSIST_GRID = np.round(np.arange(0.0, 3.01, 0.2), 2)
CAP_GRID = [
    (a, v)
    for a in (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
    for v in (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0)
]
TTI_GRID = [(round(r, 1), v) for r in np.arange(0.0, 1.51, 0.1) for v in np.arange(1.0, 12.01, 0.5)]
FEATURES = core.FEATURES  # 13 reception-time features


# --- utilities


class Logit:
    """Logistic regression by Newton steps on standardised inputs, with a small ridge penalty by default."""

    def __init__(self, X, y, w=None, l2=1e-4):
        X = np.asarray(X, float).reshape(len(y), -1)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]
        y = np.asarray(y, float)
        w = np.ones(len(y)) if w is None else np.asarray(w, float)
        b = np.zeros(Z.shape[1])
        for _ in range(50):
            p = 1 / (1 + np.exp(-np.clip(Z @ b, -35, 35)))
            g = Z.T @ (w * (y - p)) - l2 * b
            H = (Z * (w * p * (1 - p))[:, None]).T @ Z + l2 * np.eye(len(b))
            step = np.linalg.solve(H, g)
            b += step
            if np.abs(step).max() < 1e-8:
                break
        self.b = b

    def predict(self, X):
        X = np.asarray(X, float).reshape(-1, len(self.mu))
        Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]
        return 1 / (1 + np.exp(-np.clip(Z @ self.b, -35, 35)))


def ll(y, p, w=None):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    v = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(np.average(v, weights=w))


def ece(y, p, bins=10, quantile=False, w=None):
    w = np.ones(len(y)) if w is None else w
    edges = np.quantile(p, np.linspace(0, 1, bins + 1)) if quantile else np.linspace(0, 1, bins + 1)
    idx = np.clip(np.searchsorted(edges[1:-1], p, side="right"), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        s = idx == b
        if s.any():
            tot += w[s].sum() / w.sum() * abs(np.average(y[s], weights=w[s]) - np.average(p[s], weights=w[s]))
    return float(tot)


def cal_slope_int(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    m = Logit(lp, y, l2=0)
    slope = m.b[1] / m.sd[0]
    # calibration-in-the-large: intercept with the logit as offset (one Newton problem in a)
    a = 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(lp + a)))
        step = np.sum(y - q) / np.sum(q * (1 - q))
        a += step
        if abs(step) < 1e-10:
            break
    return float(slope), float(a)


def per_match(df, ycol, pcol, wcol=None):
    rows = {}
    for m, g in df.groupby("match_id"):
        y, p = g[ycol].to_numpy(float), np.clip(g[pcol].to_numpy(float), 1e-6, 1 - 1e-6)
        w = None if wcol is None else g[wcol].to_numpy(float)
        auc = roc_auc_score(y, p, sample_weight=w) if 0 < y.sum() < len(y) else np.nan
        rows[m] = {
            "auc": auc,
            "ll": ll(y, p, w),
            "brier": float(np.average((p - y) ** 2, weights=w)),
            "ece": ece(y, p, w=w),
            "ece_q": ece(y, p, quantile=True, w=w),
            "rate": float(np.average(y, weights=w)),
            "mean_p": float(np.average(p, weights=w)),
        }
    return pd.DataFrame(rows).T


def boot(v, n=NBOOT, seed=0):
    v = pd.Series(v).dropna().to_numpy(float)
    d = v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(1)
    from scipy import stats

    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    return {
        "mean": float(v.mean()),
        "lo": float(np.quantile(d, 0.025)),
        "hi": float(np.quantile(d, 0.975)),
        "t_lo": float(v.mean() - half),
        "t_hi": float(v.mean() + half),
        "n": int(len(v)),
    }


def gbm():
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=0,
    )


# --- data & predictors


def load(tag, radii=RADII, cache_dir=CACHE):
    tab = pd.read_csv(cache_dir / f"{tag}_tab.csv.gz", dtype={"match_id": str})
    arr = dict(np.load(cache_dir / f"{tag}.npz"))
    sep, h, ok = arr["sep"], tab.h_obs.to_numpy(), arr["ok"]
    cm = np.minimum.accumulate(sep, axis=1)
    for H in HORIZONS:
        n = int(round(H * 10))
        tab[f"elig_{H}"] = (h >= n) & ok[:, :n].all(1)
        m = np.minimum(h, n)
        within = np.arange(NT)[None, :] < m[:, None]
        tab[f"obs_{H}"] = m >= 1
        for R in radii:
            tab[f"y_{R}_{H}"] = (cm[:, n - 1] <= R).astype(int)
            tab[f"ys_{R}_{H}"] = ((sep <= R) & within).any(1).astype(int)  # arrival before release or H
    p0, v0, cv = arr["p0"], arr["v0"], arr["cv"]
    t = TT[None, :, None]
    # constant velocity (Eq. 4) and constant acceleration
    D = np.linalg.norm(p0[:, None] + (v0 - cv)[:, None] * t, axis=-1)
    acc = arr["a_def"] - arr["a_car"]
    nrm = np.linalg.norm(acc, axis=1, keepdims=True)
    acc = acc * np.minimum(1.0, 6.0 / np.maximum(nrm, 1e-9))
    Dca = np.linalg.norm(p0[:, None] + (v0 - cv)[:, None] * t + 0.5 * acc[:, None] * t**2, axis=-1)
    for H in HORIZONS:
        n = int(round(H * 10))
        tab[f"cvsep_{H}"] = D[:, :n].min(1)
        tab[f"casep_{H}"] = Dca[:, :n].min(1)
    # persistence: defender keeps velocity for td, carrier for tc, then both stop
    pers = {}
    for td in PERSIST_GRID:
        md = np.minimum(TT, td)[None, :, None]
        for tc in PERSIST_GRID:
            mc = np.minimum(TT, tc)[None, :, None]
            c = np.minimum.accumulate(
                np.linalg.norm(p0[:, None] + v0[:, None] * md - cv[:, None] * mc, axis=-1), axis=1
            )
            pers[(td, tc)] = {H: c[:, int(round(H * 10)) - 1].astype(np.float32) for H in HORIZONS}
    # capability: damped motion (Fujimura-Sugihara type) with bounded speed; reachable disk at time t
    cap = {}
    for a, vm in CAP_GRID:
        g = (1 - np.exp(-a * TT)) / a
        centre = p0[:, None] + v0[:, None] * g[None, :, None]
        car = cv[:, None] * TT[None, :, None]
        marg = np.linalg.norm(car - centre, axis=-1) - vm * (TT - g)[None, :]
        c = np.minimum.accumulate(marg, axis=1)
        cap[(a, vm)] = {H: c[:, int(round(H * 10)) - 1].astype(np.float32) for H in HORIZONS}
    # TTI family (documented form, defender as mover), only needed at 1.5 s
    tti = {k: core.tti(p0[:, None], v0[:, None], cv, k[0], k[1], "documented")[:, 0] for k in TTI_GRID}
    tab["p_pi_doc"] = core.pti(tab.tti_doc, core.DEFAULT["sigma"], core.DEFAULT["T"])
    return tab, {"pers": pers, "cap": cap, "tti": tti}


def grid_fit(train_idx, y, grid_feats, w=None):
    best = None
    for k, x in grid_feats.items():
        m = Logit(x[train_idx], y, w)
        val = ll(y, m.predict(x[train_idx]), w)
        if best is None or val < best[0]:
            best = (val, k, m)
    return best[1], best[2]


def splits_for(setting, sc, dfl):
    if setting == "sc":
        f = match_group_folds(sorted(sc.match_id.unique()))
        return sc, sc, [(x["train"] + x["val"], x["test"]) for x in f]
    if setting == "dfl":
        ms = sorted(dfl.match_id.unique())
        return dfl, dfl, [([m for m in ms if m != t], [t]) for t in ms]
    return sc, dfl, [(sorted(sc.match_id.unique()), sorted(dfl.match_id.unique()))]


def predict_setting(D, H, R, models, subset=None, weight=None, target="y"):
    """Out-of-sample predictions for the requested models. Returns test frame with p_* columns and fitted keys."""
    (tr_tab, tr_g), (te_tab, te_g) = D["train"], D["test"]
    ycol = f"{target}_{R}_{H}"
    sel = f"elig_{H}" if target == "y" else f"obs_{H}"
    tr_mask = tr_tab[sel].to_numpy() & (
        np.ones(len(tr_tab), bool) if subset is None else tr_tab[subset].to_numpy()
    )
    te_mask = te_tab[sel].to_numpy() & (
        np.ones(len(te_tab), bool) if subset is None else te_tab[subset].to_numpy()
    )
    out = te_tab[te_mask].copy()
    for m in models:
        out[f"p_{m}"] = np.nan
    keys = []
    for trm, tem in D["splits"]:
        tri = np.where(tr_mask & tr_tab.match_id.isin(trm).to_numpy())[0]
        tei = np.where(te_mask & te_tab.match_id.isin(tem).to_numpy())[0]
        if len(tei) == 0:
            continue
        y = tr_tab[ycol].to_numpy()[tri]
        w = None if weight is None else tr_tab[weight].to_numpy()[tri]
        loc = out.index.get_indexer(te_tab.index[tei])
        rec = {"test": ",".join(tem)}

        def put(name, p):
            out.iloc[loc, out.columns.get_loc(f"p_{name}")] = p

        for m in models:
            if m == "distance":
                put(m, Logit(tr_tab.dist0.to_numpy()[tri], y, w).predict(te_tab.dist0.to_numpy()[tei]))
            elif m == "pi_official":
                put(m, core.pti(te_tab.tti_impl.to_numpy()[tei], core.DEFAULT["sigma"], H))
            elif m == "pi_documented":
                put(m, core.pti(te_tab.tti_doc.to_numpy()[tei], core.DEFAULT["sigma"], H))
            elif m == "pi_recal":
                put(m, Logit(tr_tab.tti_impl.to_numpy()[tri], y, w).predict(te_tab.tti_impl.to_numpy()[tei]))
            elif m in ("momentum", "ca"):
                c = f"{'cvsep' if m == 'momentum' else 'casep'}_{H}"
                put(m, Logit(tr_tab[c].to_numpy()[tri], y, w).predict(te_tab[c].to_numpy()[tei]))
            elif m == "tti_refit":
                k, mdl = grid_fit(tri, y, tr_g["tti"], w)
                put(m, mdl.predict(te_g["tti"][k][tei]))
                rec["tti_reaction"], rec["tti_vmax"] = k
            elif m == "persistence":
                k, mdl = grid_fit(tri, y, {kk: v[H] for kk, v in tr_g["pers"].items()}, w)
                put(m, mdl.predict(te_g["pers"][k][H][tei]))
                rec["td"], rec["tc"] = k
            elif m in ("capability", "mom+cap"):
                if "cap_key" not in rec:
                    k, mdl = grid_fit(tri, y, {kk: v[H] for kk, v in tr_g["cap"].items()}, w)
                    rec["cap_key"], rec["cap_alpha"], rec["cap_vmax"], cap_m = k, k[0], k[1], mdl
                k = rec["cap_key"]
                if m == "capability":
                    put(m, cap_m.predict(te_g["cap"][k][H][tei]))
                else:
                    Xtr = np.c_[tr_tab[f"cvsep_{H}"].to_numpy()[tri], tr_g["cap"][k][H][tri]]
                    Xte = np.c_[te_tab[f"cvsep_{H}"].to_numpy()[tei], te_g["cap"][k][H][tei]]
                    put(m, Logit(Xtr, y, w).predict(Xte))
            elif m == "gbm":
                cols = FEATURES + [f"cvsep_{H}"]
                put(
                    m,
                    gbm()
                    .fit(tr_tab[cols].to_numpy()[tri], y, sample_weight=w)
                    .predict_proba(te_tab[cols].to_numpy()[tei])[:, 1],
                )
        rec.pop("cap_key", None)
        keys.append(rec)
    return out, keys


def domains(sc, gsc, dfl, gdfl):
    res = {}
    for setting in ("sc", "dfl", "transfer"):
        tr, te, sp = splits_for(setting, sc, dfl)
        g_tr = gsc if tr is sc else gdfl
        g_te = gsc if te is sc else gdfl
        res[setting] = {"train": (tr, g_tr), "test": (te, g_te), "splits": sp}
    return res


def summarise(out, ycol, models, base="momentum", wcol=None):
    pm = {m: per_match(out.dropna(subset=[f"p_{m}"]), ycol, f"p_{m}", wcol) for m in models}
    res = {}
    for m in models:
        y, p = out[ycol].to_numpy(float), out[f"p_{m}"].to_numpy(float)
        slope, cint = cal_slope_int(y, p)
        res[m] = {k: boot(pm[m][k]) for k in ("auc", "ll", "brier", "ece", "ece_q")}
        res[m]["pooled"] = {
            "auc": float(roc_auc_score(y, p)),
            "ece": ece(y, p),
            "ece_q": ece(y, p, quantile=True),
            "cal_slope": slope,
            "cal_intercept": cint,
            "mean_p": float(p.mean()),
            "rate": float(y.mean()),
            "n": int(len(y)),
        }
        if m != base and base in pm:
            res[m]["diff_vs_" + base] = {k: boot(pm[m][k] - pm[base][k]) for k in ("auc", "ece", "brier")}
            res[m]["ll_gain_pct_vs_" + base] = boot(100 * (pm[base]["ll"] - pm[m]["ll"]) / pm[base]["ll"])
    return res, pm


# --- analyses


TABLE_MODELS = [
    "distance",
    "pi_official",
    "pi_documented",
    "pi_recal",
    "tti_refit",
    "momentum",
    "persistence",
    "ca",
    "capability",
    "gbm",
]


def table1(D):
    models = TABLE_MODELS
    res = {}
    preds = {}
    for setting in ("sc", "transfer", "dfl"):
        for R in RADII:
            out, keys = predict_setting(D[setting], 1.5, R, models)
            r, _ = summarise(out, f"y_{R}_1.5", models)
            res[f"{setting}_{R}"] = {"metrics": r, "keys": keys}
            preds[(setting, R)] = out
            print(setting, R, {m: round(r[m]["auc"]["mean"], 3) for m in models})
    return res, preds


def horizon(D):
    models = ["pi_official", "momentum", "persistence", "capability", "mom+cap", "gbm", "distance"]
    res = {}
    for setting in ("sc", "dfl", "transfer"):
        for H in HORIZONS:
            for R in RADII:
                out, keys = predict_setting(D[setting], H, R, models)
                r, _ = summarise(out, f"y_{R}_{H}", models)
                res[f"{setting}_{R}_{H}"] = {"metrics": r, "keys": keys}
        print("horizon", setting, "done")
    return res


def censoring(D):
    res = {}
    for setting in ("sc", "dfl"):
        tab = D[setting]["train"][0]
        for H in (1.5, 3.0):
            n = int(round(H * 10))
            obs = tab[f"obs_{H}"]
            el = tab[f"elig_{H}"]
            released = obs & (tab.h_obs < n)
            desc = {
                "n_all": int(obs.sum()),
                "n_eligible": int(el.sum()),
                "n_released_before_H": int(released.sum()),
                "n_unobserved_frames": int((obs & ~el & ~released).sum()),
            }
            for grp, msk in (("eligible", el), ("excluded", obs & ~el)):
                g = tab[msk]
                desc[grp] = {
                    "dist0": float(g.dist0.mean()),
                    "p_pi": float(g.p_default.mean()),
                    "share_pi_ge_05": float((g.p_default >= 0.5).mean()),
                    "cvsep": float(g[f"cvsep_{H}"].mean()),
                    "ys_4.5": float(g[f"ys_4.5_{H}"].mean()),
                }
            res[f"{setting}_{H}_desc"] = desc
            # (a) arrival before release or H, all observed instances
            out, _ = predict_setting(
                D[setting], H, 4.5, ["distance", "pi_official", "momentum", "capability", "gbm"], target="ys"
            )
            r, _ = summarise(out, f"ys_4.5_{H}", ["distance", "pi_official", "momentum", "capability", "gbm"])
            res[f"{setting}_{H}_arrival_before_release"] = r
            # (b) inverse probability of eligibility weights (cross-fitted)
            feats = [
                "dist0",
                "closing",
                "lateral",
                "def_speed",
                "carrier_speed",
                "n_within8",
                "is_gk",
                "tti_impl",
                f"cvsep_{H}",
            ]
            tab[f"ipw_{H}"] = np.nan
            for trm, tem in D[setting]["splits"]:
                tri = obs & tab.match_id.isin(trm)
                tei = obs & tab.match_id.isin(tem)
                m = Logit(tab.loc[tri, feats], tab.loc[tri, f"elig_{H}"].astype(float))
                tab.loc[tei, f"ipw_{H}"] = 1 / np.clip(m.predict(tab.loc[tei, feats]), 0.05, 1)
            out, _ = predict_setting(
                D[setting],
                H,
                4.5,
                ["distance", "pi_official", "pi_recal", "momentum", "capability"],
                weight=f"ipw_{H}",
            )
            r, _ = summarise(
                out,
                f"y_4.5_{H}",
                ["distance", "pi_official", "pi_recal", "momentum", "capability"],
                wcol=f"ipw_{H}",
            )
            res[f"{setting}_{H}_ipw"] = r
            res[f"{setting}_{H}_ipw_weights"] = {
                "median": float(tab.loc[el, f"ipw_{H}"].median()),
                "p99": float(tab.loc[el, f"ipw_{H}"].quantile(0.99)),
            }
            print("censoring", setting, H, {k: round(v["auc"]["mean"], 3) for k, v in r.items()})
    return res


def subsets(D):
    res = {}
    for sub in ("det0_flag", "track_poss"):
        for R in RADII:
            out, _ = predict_setting(D["sc"], 1.5, R, ["distance", "pi_official", "momentum", "gbm"], subset=sub)
            r, _ = summarise(out, f"y_{R}_1.5", ["distance", "pi_official", "momentum", "gbm"])
            res[f"{sub}_{R}"] = r
            print(sub, R, len(out), {k: round(v["auc"]["mean"], 3) for k, v in r.items()})
    return res


def outcome_features(sc, defenders, folds, train, test, expanded):
    """Generate first-stage predictions entirely within one outer split."""
    probs = pd.DataFrame(index=defenders.index)
    probs["Pressing Intensity"] = defenders.p_default
    for _, held in folds:
        # For an inner pair fit on six matches. For the outer pair use all eight.
        fit_matches = set(train).difference(held)
        fit = sc[sc["elig_1.5"] & sc.match_id.isin(fit_matches)]
        assert not fit.match_id.isin(test + held).any()
        assert fit.match_id.nunique() == (8 if held == test else 6)
        target = defenders[defenders.match_id.isin(held)]
        y = fit["y_4.5_1.5"]
        momentum = Logit(fit["cvsep_1.5"], y)
        probs.loc[target.index, "Momentum model"] = momentum.predict(target["cvsep_1.5"])
        if not expanded:
            cols = FEATURES + ["cvsep_1.5"]
            model = gbm().fit(fit[cols], y)
            probs.loc[target.index, "Gradient boosting"] = model.predict_proba(target[cols])[:, 1]
    assert np.isfinite(probs.to_numpy()).all()

    def logit(p):
        p = p.clip(1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))

    features = pd.DataFrame({"Distance": -defenders.groupby("row").dist0.min()})
    for name, p in probs.items():
        any_arrival = 1 - (1 - p.clip(0, 1 - 1e-6)).groupby(defenders.row).prod()
        features[name if expanded else name + "|any"] = logit(any_arrival)
        if not expanded:
            group = p.groupby(defenders.row)
            features[name + "|sum"] = np.log(group.sum() + 1e-3)
            features[name + "|max"] = logit(group.max())
    return features


def possession_outcomes(sc, defenders, ctx, folds, expanded=False):
    """Evaluate the two stages by match, keeping the outer pair out of both fits."""
    ep = defenders.groupby("row").match_id.first().to_frame().join(ctx, how="inner")
    ep["pass_fail"] = ep.pass_outcome.map({"unsuccessful": 1, "successful": 0})
    ep["quick_release"] = (ep.duration_s <= 1.0).astype(int)
    xp = ep.xpass.clip(1e-3, 1 - 1e-3)
    ep["logit_xpass"] = np.log(xp / (1 - xp))
    outcomes_def = {
        "Pressing event": ("provider_on_ball_engagement", ["carrier_x_att"]),
        "Release within 1 s": ("quick_release", ["carrier_x_att"]),
        "Forced backward": ("provider_force_backward", ["carrier_x_att"]),
        "Possession loss": ("provider_possession_loss", ["carrier_x_att"]),
        "Pass failure | xPass": ("pass_fail", ["logit_xpass", "carrier_x_att"]),
    }
    assert sorted(m for _, test in folds for m in test) == sorted(sc.match_id.unique())
    split_features = []
    for train, test in folds:
        assert set(train).isdisjoint(test) and len(train) == 8 and len(test) == 2
        features = outcome_features(sc, defenders, folds, train, test, expanded)
        split_features.append((train, test, features))

    samples = {"all": ep, "free": ep[~ep.immediate]} if expanded else {"free": ep}
    rows = []
    for sample, receptions in samples.items():
        for oname, (y, base) in outcomes_def.items():
            df = receptions.dropna(subset=[y] + base)
            yy = df[y].to_numpy(float)
            pb = np.full(len(df), np.nan)
            preds = {name: np.full(len(df), np.nan) for name in split_features[0][2].columns}
            for train, test, features in split_features:
                tr = df.match_id.isin(train).to_numpy()
                te = df.match_id.isin(test).to_numpy()
                design = df[base].join(features)
                pb[te] = Logit(design.loc[tr, base], yy[tr]).predict(design.loc[te, base])
                for name, pred in preds.items():
                    cols = base + [name]
                    pred[te] = Logit(design.loc[tr, cols], yy[tr]).predict(design.loc[te, cols])
            for name, pred in preds.items():
                assert np.isfinite(pb).all() and np.isfinite(pred).all()
                gains = []
                for idx in df.groupby("match_id").indices.values():
                    lb, lf = ll(yy[idx], pb[idx]), ll(yy[idx], pred[idx])
                    gains.append(100 * (lb - lf) / lb)
                row = {"outcome": oname, "measure": name, **boot(gains)}
                if expanded:
                    rates = df.groupby("immediate")[y].mean()
                    row = {
                        "sample": sample, **row, "n": len(df), "rate": yy.mean(),
                        "rate_free": rates.get(False, np.nan), "rate_immediate": rates.get(True, np.nan),
                    }
                else:
                    row.update(n_matches=row["n"], n=len(df), rate=yy.mean())
                rows.append(row)
    return pd.DataFrame(rows)


def outcomes(D, cache_dir, out_dir):
    sc = D["sc"]["train"][0]
    ctx = pd.read_csv(cache_dir / "sc_context.csv.gz")
    res = possession_outcomes(sc, sc, ctx, D["sc"]["splits"])
    res.to_csv(out_dir / "outcomes.csv", index=False)
    print(
        res[res.measure.str.contains("any") | (res.measure == "Distance")][
            ["outcome", "measure", "mean", "lo", "hi"]
        ]
        .round(2)
        .to_string()
    )
    return {"n_receptions": int(sc.row.nunique()), "n_receptions_total": int(ctx.shape[0])}


def interaction_coefficients(el, H, dom):
    """Enumerate all match bootstrap samples, weighting each multiset by its multiplicity."""
    cols = core.interaction_columns(H)
    X = ((el[cols] - el[cols].mean()) / el[cols].std()).to_numpy()
    y = el[f"y_4.5_{H}"].to_numpy(float)
    full = Logit(X, y, l2=0).b[1:] / (X.std(0) + 1e-9)
    groups = list(el.groupby("match_id", sort=True).indices.values())
    n = len(groups)
    ndraws = math.comb(2 * n - 1, n)
    weights = np.empty(ndraws, dtype=np.int64)
    draws = np.empty((ndraws, len(cols)))
    factorial = [math.factorial(i) for i in range(n + 1)]
    for r, sample in enumerate(combinations_with_replacement(range(n), n)):
        counts = np.bincount(sample, minlength=n)
        weights[r] = factorial[n] // math.prod(factorial[k] for k in counts)
        idx = np.concatenate([groups[k] for k in sample])
        Xi = X[idx]
        fit = Logit(Xi, y[idx])
        draws[r] = fit.b[1:] / (Xi.std(0) + 1e-9)
    total = n**n
    assert weights.sum() == total and np.isfinite(draws).all()
    rows = []
    for j, term in enumerate(["momentum_sep"] + LOGIT_TERMS):
        d = draws[:, j]
        order = np.argsort(d)
        cum = weights[order].cumsum()
        lo, hi = d[order[np.searchsorted(cum, [0.025 * total, 0.975 * total])]]
        tail = int(min(weights[d <= 0].sum(), weights[d >= 0].sum()))
        # Conservative reporting floor for an empty tail, not a claim of p=0.
        rows.append(dict(domain=dom, H=H, term=term, coef=float(full[j]), lo=float(lo), hi=float(hi),
                         p=min(1., 2 * max(1, tail) / total), empty_tail=tail == 0,
                         tail_count=tail, ordered_draws=total, multisets=ndraws))
    return rows


def interaction(cache_dir, out_dir):
    res = {"coef": [], "corr": {}, "vif": {}, "ablation": []}
    tabs = {
        d: pd.read_csv(ROOT / f"results/interaction/defenders_int_{d}.csv.gz", dtype={"match_id": str})
        for d in ("sc", "bl")
    }
    for dom, tab in tabs.items():
        for H in HORIZONS:
            lt = core.interaction_columns(H)
            el = tab[tab[f"elig_{H}"]]
            res["coef"].extend(interaction_coefficients(el, H, dom))
            X = el[lt].to_numpy()
            if H in (1.5, 3.0):
                C = np.corrcoef(X, rowvar=False)
                res["corr"][f"{dom}_{H}"] = pd.DataFrame(C, index=lt, columns=lt).round(3).to_dict()
                res["vif"][f"{dom}_{H}"] = dict(zip(lt, np.diag(np.linalg.inv(C)).round(2).tolist()))
                res["corr_dist"] = res.get("corr_dist", {})
                res["corr_dist"][f"{dom}_{H}"] = {t: float(np.corrcoef(el[t], el["dist0"])[0, 1]) for t in lt}
        # leave-one-term-out ablation at 3 s (within-domain CV)
        H = 3.0
        el = tab[tab[f"elig_{H}"]]
        lt = core.interaction_columns(H)
        if dom == "sc":
            f = match_group_folds(sorted(tab.match_id.unique()))
            sp = [(x["train"] + x["val"], x["test"]) for x in f]
        else:
            ms = sorted(tab.match_id.unique())
            sp = [([m for m in ms if m != t], [t]) for t in ms]
        y = el["y_4.5_3.0"].to_numpy(float)

        def cv_ll(frame, target, cols, persistence=None):
            p = np.full(len(frame), np.nan)
            for trm, tem in sp:
                tr = frame.match_id.isin(trm).to_numpy()
                te = frame.match_id.isin(tem).to_numpy()
                X = frame[cols].to_numpy()
                if persistence is not None:
                    # The training fold chooses one pair for BOTH training and test predictors.
                    X = np.column_stack([persistence[",".join(tem)], X])
                p[te] = Logit(X[tr], target[tr]).predict(X[te])
            assert np.isfinite(p).all()
            return pd.Series({m: ll(target[i], p[i]) for m, i in frame.groupby("match_id").indices.items()})

        base, fullm = cv_ll(el, y, lt[:1]), cv_ll(el, y, lt)
        res["ablation"].append({"domain": dom, "dropped": "none", **boot(100 * (base - fullm) / base)})
        for term in lt[1:]:
            red = cv_ll(el, y, [c for c in lt if c != term])
            res["ablation"].append({"domain": dom, "dropped": term, **boot(100 * (red - fullm) / red)})
        hz = json.loads((out_dir / "horizon.json").read_text())
        mtag = "sc" if dom == "sc" else "dfl"
        mytab, grids = load(mtag, cache_dir=cache_dir)
        idx = mytab.set_index(["row", "slot"]).index
        for Hh in HORIZONS:
            el = tab[tab[f"elig_{Hh}"]]
            ix = idx.get_indexer(el.set_index(["row", "slot"]).index)
            assert (ix >= 0).all()
            keys = hz[f"{mtag}_4.5_{Hh}"]["keys"]
            pers = {k["test"]: grids["pers"][(k["td"], k["tc"])][Hh][ix] for k in keys}
            y = el[f"y_4.5_{Hh}"].to_numpy(float)
            b0 = cv_ll(el, y, [], pers)
            b1 = cv_ll(el, y, core.interaction_columns(Hh)[1:], pers)
            res["ablation"].append(
                {"domain": dom, "dropped": f"over_persistence_{Hh}", **boot(100 * (b0 - b1) / b0)}
            )
    coef = pd.DataFrame(res["coef"])
    inter = coef[coef.term != "momentum_sep"].copy()
    # Holm correction across all interaction tests (6 terms x 5 horizons x 2 datasets)
    order = inter.p.sort_values().index
    m = len(order)
    assert m == 60 and (inter.p > 0).all()
    adj, run = {}, 0.0
    for i, ix in enumerate(order):
        run = max(run, min(1.0, (m - i) * inter.loc[ix, "p"]))
        adj[ix] = run
    coef["p_holm"] = pd.Series(adj)
    coef.to_csv(out_dir / "interaction_coef.csv", index=False)
    pd.DataFrame(res["ablation"]).to_csv(out_dir / "interaction_ablation.csv", index=False)
    res["coef"] = coef.to_dict(orient="records")
    print(coef[coef.H == 3.0].round(3).to_string())
    print(pd.DataFrame(res["ablation"]).round(2).to_string())
    return res


def run_analysis(which, cache_dir=CACHE, out_dir=OUT):
    """Fit the selected models using raw or smoothed reception velocities."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sc, gsc = load("sc", cache_dir=cache_dir)
    dfl, gdfl = load("dfl", cache_dir=cache_dir)
    sc["det0_flag"] = sc.det0 > 0.5
    dfl["det0_flag"] = True
    D = domains(sc, gsc, dfl, gdfl)
    for name in which:
        if name == "table1":
            result, preds = table1(D)
            for (setting, radius), predictions in preds.items():
                predictions.to_csv(out_dir / f"pred15_{setting}_{radius}.csv.gz", index=False)
        elif name == "horizon":
            result = horizon(D)
        elif name == "censoring":
            result = censoring(D)
        elif name == "subsets":
            result = subsets(D)
        elif name == "outcomes":
            result = outcomes(D, cache_dir, out_dir)
        elif name == "interact":
            result = interaction(cache_dir, out_dir)
        else:
            raise SystemExit(f"Unknown analysis: {name}")
        filename = "interaction" if name == "interact" else name
        (out_dir / f"{filename}.json").write_text(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    run_analysis(sys.argv[1:] or ["table1", "horizon", "censoring", "subsets", "outcomes", "interact"])
