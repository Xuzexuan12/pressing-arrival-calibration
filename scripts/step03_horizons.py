#!/usr/bin/env python3
"""Step 3. Horizon analysis (1.0-3.0 s): when does sprint capability add information beyond momentum?

For each horizon H the target is "defender comes within R of the carrier within H seconds".
Pressure estimates use reception-time information only.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from pressing import calibration as core
from pressing.calibration import HORIZONS, RADII
from pressing.episodes import match_group_folds
from pressing.study import ROOT
from step02_receptions import observed_futures

OUT = ROOT / "results/horizon"


def cv_sep(p0, rel_v, H):
    t = np.arange(1, int(round(H * 10)) + 1) * 0.1
    return np.linalg.norm(p0[:, None, :] + rel_v[:, None, :] * t[None, :, None], axis=-1).min(1)


def build(name):
    cache, index = core.load(name)
    tab = core.defender_table(cache, index)  # relevant defenders, reception-time features
    fut, car, ok, h_obs = observed_futures(name, cache, index)
    r, s = tab.row.to_numpy(), tab.slot.to_numpy()
    sep = np.linalg.norm(fut[r, s] - car[r], axis=-1)
    sep = np.where(ok[r, s], sep, np.inf)
    cvel = core.carrier_velocity(cache)
    p0, v0 = cache["p0"][r, s], cache["v0"][r, s]
    rel_v = v0 - cvel[r]
    tab["h_obs30"] = h_obs[r]
    for H in HORIZONS:
        n = int(round(H * 10))
        tab[f"elig_{H}"] = (h_obs[r] >= n) & ok[r, s, :n].all(-1)
        for R in RADII:
            tab[f"y_{R}_{H}"] = (sep[:, :n].min(-1) <= R).astype(int)
        tab[f"cvsep_{H}"] = cv_sep(p0, rel_v, H)
    tab["fixed_cohort"] = tab["elig_3.0"]
    grid = {}
    for reaction in np.round(np.arange(0.0, 2.01, 0.1), 2):
        for vmax in np.arange(1.0, 12.01, 0.5):
            grid[(reaction, vmax)] = core.tti(cache["p0"], cache["v0"], cvel, reaction, vmax, "documented")[r, s]
    # keys with reaction <= 1.0 s and vmax >= 5 m/s form the physically plausible "sprint capability" family
    tab["tti_cap"] = core.tti(cache["p0"], cache["v0"], cvel, 0.7, 7.0, "documented")[
        r, s
    ]  # classical capability TTI
    return tab, grid


# --- models


def lr(X, y):
    return LogisticRegression(C=1e4, max_iter=2000).fit(X, y)


def is_sprint_capable(key):
    reaction, vmax = key
    return reaction <= 1.0 and vmax >= 5.0


def fit_capability(tab_tr, grid, ycol, family="capability"):
    best = None
    y = tab_tr[ycol].to_numpy()
    idx = tab_tr.index.to_numpy()
    for key, t in grid.items():
        if family == "capability" and not is_sprint_capable(key):
            continue
        x = t[idx].reshape(-1, 1)
        m = lr(x, y)
        p = np.clip(m.predict_proba(x)[:, 1], 1e-6, 1 - 1e-6)
        ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        if best is None or ll < best[0]:
            best = (ll, key, m)
    return best[1], best[2]


def gbm():
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=0,
    )


def per_match(df, ycol, pcol):
    rows = {}
    for m, g in df.groupby("match_id"):
        y, p = g[ycol].to_numpy(), np.clip(g[pcol].to_numpy(), 1e-6, 1 - 1e-6)
        ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        auc = roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
        rows[m] = (ll, auc, np.mean((p - y) ** 2))
    return pd.DataFrame(rows, index=["ll", "auc", "brier"]).T


def boot(v, n=5000, seed=0):
    v = pd.Series(v).dropna().to_numpy()
    d = v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(1)
    return [float(v.mean()), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]


def run_domain(tab, grid, splits, cohort):
    """splits: list of (train_matches, test_matches). Returns per-match metrics and fitted parameters."""
    metrics, params = [], []
    for H in HORIZONS:
        for R in RADII:
            ycol = f"y_{R}_{H}"
            el = tab[tab["fixed_cohort"] if cohort == "fixed" else tab[f"elig_{H}"]].copy()
            preds = {
                k: np.full(len(el), np.nan)
                for k in ["pi_T", "pi_default", "momentum", "free_fit", "capability", "mom+cap", "gbm"]
            }
            pos = {i: j for j, i in enumerate(el.index)}
            for tr_m, te_m in splits:
                tr, te = el[el.match_id.isin(tr_m)], el[el.match_id.isin(te_m)]
                if len(te) == 0 or tr[ycol].nunique() < 2:
                    continue
                fkey, fm = fit_capability(tr, grid, ycol, family="free")
                ti = [pos[i] for i in te.index]
                preds["pi_T"][ti] = core.pti(te.tti_impl, core.DEFAULT["sigma"], H)
                preds["pi_default"][ti] = te.p_default
                cs = f"cvsep_{H}"
                preds["momentum"][ti] = lr(tr[[cs]], tr[ycol]).predict_proba(te[[cs]])[:, 1]
                key, m = fit_capability(tr, grid, ycol)
                preds["capability"][ti] = m.predict_proba(grid[key][te.index.to_numpy()].reshape(-1, 1))[:, 1]
                preds["free_fit"][ti] = fm.predict_proba(grid[fkey][te.index.to_numpy()].reshape(-1, 1))[:, 1]
                params.append(
                    {
                        "H": H,
                        "R": R,
                        "reaction": key[0],
                        "vmax": key[1],
                        "free_reaction": fkey[0],
                        "free_vmax": fkey[1],
                        "n_train": len(tr),
                        "test": ",".join(te_m),
                    }
                )
                Xtr = np.c_[tr[cs], grid[key][tr.index.to_numpy()]]
                Xte = np.c_[te[cs], grid[key][te.index.to_numpy()]]
                preds["mom+cap"][ti] = lr(Xtr, tr[ycol]).predict_proba(Xte)[:, 1]
                feats = core.FEATURES + [cs]
                preds["gbm"][ti] = gbm().fit(tr[feats], tr[ycol]).predict_proba(te[feats])[:, 1]
            for k, p in preds.items():
                if np.isnan(p).all():
                    continue
                el[f"p_{k}"] = p
                pm = per_match(el.dropna(subset=[f"p_{k}"]), ycol, f"p_{k}")
                pm["model"], pm["H"], pm["R"] = k, H, R
                pm["rate"] = el.groupby("match_id")[ycol].mean().reindex(pm.index)
                pm["n"] = el.groupby("match_id").size().reindex(pm.index)
                metrics.append(pm.reset_index(names="match_id"))
    return pd.concat(metrics, ignore_index=True), pd.DataFrame(params)


def transfer(tab_sc, grid_sc, tab_bl, grid_bl, cohort):
    """Fit on all SkillCorner, evaluate on Bundesliga (no refit)."""
    metrics = []
    for H in HORIZONS:
        for R in RADII:
            ycol, cs = f"y_{R}_{H}", f"cvsep_{H}"
            tr = tab_sc[tab_sc["fixed_cohort"] if cohort == "fixed" else tab_sc[f"elig_{H}"]]
            te = tab_bl[tab_bl["fixed_cohort"] if cohort == "fixed" else tab_bl[f"elig_{H}"]].copy()
            if tr[ycol].nunique() < 2 or te[ycol].nunique() < 2:
                continue
            key, m = fit_capability(tr, grid_sc, ycol)
            te["p_pi_T"] = core.pti(te.tti_impl, core.DEFAULT["sigma"], H)
            te["p_momentum"] = lr(tr[[cs]], tr[ycol]).predict_proba(te[[cs]])[:, 1]
            te["p_capability"] = m.predict_proba(grid_bl[key][te.index.to_numpy()].reshape(-1, 1))[:, 1]
            mc = lr(np.c_[tr[cs], grid_sc[key][tr.index.to_numpy()]], tr[ycol])
            te["p_mom+cap"] = mc.predict_proba(np.c_[te[cs], grid_bl[key][te.index.to_numpy()]])[:, 1]
            feats = core.FEATURES + [cs]
            te["p_gbm"] = gbm().fit(tr[feats], tr[ycol]).predict_proba(te[feats])[:, 1]
            for k in ["pi_T", "momentum", "capability", "mom+cap", "gbm"]:
                pm = per_match(te, ycol, f"p_{k}")
                pm["model"], pm["H"], pm["R"] = k, H, R
                metrics.append(pm.reset_index(names="match_id"))
    return pd.concat(metrics, ignore_index=True)


def summarise(mt):
    out = []
    for (H, R), g in mt.groupby(["H", "R"]):
        piv_ll = g.pivot(index="match_id", columns="model", values="ll")
        piv_auc = g.pivot(index="match_id", columns="model", values="auc")
        gain = 100 * (piv_ll["momentum"] - piv_ll["mom+cap"]) / piv_ll["momentum"]
        rec = {
            "H": H,
            "R": R,
            "cap_gain_pct": boot(gain),
            "auc": {m: boot(piv_auc[m]) for m in piv_auc.columns},
            "ll": {m: float(piv_ll[m].mean()) for m in piv_ll.columns},
            "cap_minus_mom_auc": boot(piv_auc["capability"] - piv_auc["momentum"]),
        }
        out.append(rec)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tab_sc, grid_sc = build("skillcorner")
    tab_bl, grid_bl = build("bundesliga")
    tab_sc.to_csv(OUT / "defenders_sc.csv.gz", index=False)
    tab_bl.to_csv(OUT / "defenders_bl.csv.gz", index=False)
    folds = match_group_folds(sorted(tab_sc.match_id.unique()))
    sc_splits = [(f["train"] + f["val"], f["test"]) for f in folds]
    bl_matches = sorted(tab_bl.match_id.unique())
    bl_splits = [([m for m in bl_matches if m != t], [t]) for t in bl_matches]  # leave-one-match-out
    results = {"counts": {}}
    for cohort in ("horizon", "fixed"):
        for dom, tab in (("sc", tab_sc), ("bl", tab_bl)):
            results["counts"][f"{dom}_{cohort}"] = {
                str(H): int((tab["fixed_cohort"] if cohort == "fixed" else tab[f"elig_{H}"]).sum())
                for H in HORIZONS
            }
        mt_sc, par_sc = run_domain(tab_sc, grid_sc, sc_splits, cohort)
        mt_bl, par_bl = run_domain(tab_bl, grid_bl, bl_splits, cohort)
        mt_tr = transfer(tab_sc, grid_sc, tab_bl, grid_bl, cohort)
        for tag, mt in (("sc", mt_sc), ("bl", mt_bl), ("transfer", mt_tr)):
            mt.to_csv(OUT / f"metrics_{tag}_{cohort}.csv", index=False)
            results[f"{tag}_{cohort}"] = summarise(mt)
        par_sc.assign(domain="sc").pipe(lambda d: pd.concat([d, par_bl.assign(domain="bl")])).to_csv(
            OUT / f"capability_params_{cohort}.csv", index=False
        )
    (OUT / "horizon_results.json").write_text(json.dumps(results, indent=1, default=float) + "\n")
    for key in ("sc_horizon", "bl_horizon", "transfer_horizon", "sc_fixed", "bl_fixed"):
        print("\n==", key)
        for r in results[key]:
            if r["R"] == 4.5:
                a = r["auc"]
                print(
                    f"H={r['H']}: capgain={r['cap_gain_pct'][0]:+.2f}% [{r['cap_gain_pct'][1]:+.2f},{r['cap_gain_pct'][2]:+.2f}] "
                    f"AUC mom={a['momentum'][0]:.3f} cap={a['capability'][0]:.3f} both={a['mom+cap'][0]:.3f} gbm={a['gbm'][0]:.3f} piT={a['pi_T'][0]:.3f}"
                )
    print(json.dumps(results["counts"], indent=0))


if __name__ == "__main__":
    main()
