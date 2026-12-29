#!/usr/bin/env python3
"""Step 4. Does player interaction explain who closes down the carrier at 1-3 s, beyond the defender's own motion?

Feature groups (all reception-time, causal):
  IND   the defender alone: distance, kinematics, momentum separation, capability TTI
  TEAM  teammates: distance rank, momentum rank, gap to the best-placed teammate, nearest teammate
  OPP   opponents: marking distance, whether the defender is the sole marker, passing-lane cover,
        whether the defender is moving with the marked attacker, attacker support near the carrier
  GOAL  position relative to own goal: goal-side depth vs the carrier, carrier distance to goal
Models are gradient boosting on IND, IND+one group, IND+all groups, plus a transparent logistic
(momentum + a few interaction terms) whose coefficients are tracked across horizons.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import step03_horizons as horizons
from pressing import calibration as core
from pressing import tracking
from pressing.calibration import HORIZONS, LOGIT_TERMS, RADII
from pressing.episodes import match_group_folds
from pressing.study import ROOT

OUT = ROOT / "results/interaction"

IND = [
    "dist0",
    "closing",
    "lateral",
    "def_speed",
    "cos_head",
    "accel",
    "mean_speed",
    "carrier_speed",
    "is_gk",
    "tti_impl",
    "tti_doc",
]  # + cvsep_H
TEAM = ["rank", "n_within8", "nearest_tm_dist0"]  # + mom_rank_H, gap_best_H, n_closer_H
OPP = [
    "mark_dist",
    "mark_att_to_carrier",
    "sole_marker",
    "lane_dist",
    "cos_to_mark",
    "mark_att_speed",
    "n_att_near_carrier",
    "n_def_near_carrier",
]
GOAL = ["depth_rel", "carrier_goal_dist"]


def groups(H):
    team = TEAM + [f"mom_rank_{H}", f"gap_best_{H}", f"n_closer_{H}"]
    ind = IND + [f"cvsep_{H}"]
    return {
        "IND": ind,
        "IND+TEAM": ind + team,
        "IND+OPP": ind + OPP,
        "IND+GOAL": ind + GOAL,
        "IND+ALL": ind + team + OPP + GOAL,
    }


# --- raw frames


def raw_match(name, mid, index_rows, index):
    if name == "skillcorner":
        stores = pd.read_csv(ROOT / "results/frames_skillcorner/frame_stores.csv", dtype={"match_id": str})
        st = np.load(ROOT / dict(zip(stores.match_id, stores.npz_path))[mid])
        xy, team, half = st["player_xy"], st["player_team_ids"], (st["period"] >= 2).astype(int)
        eps = pd.read_csv(ROOT / "results/episodes/episodes.csv", dtype={"match_id": str}).set_index("episode_id")
        col = {int(p): i for i, p in enumerate(st["player_ids"])}
        cc = np.array([col[int(eps.loc[e, "carrier_player_id"])] for e in index.episode_id.iloc[index_rows]])
    else:
        st = np.load(ROOT / "results/frames_dfl/frames" / f"{mid}_frames.npz")
        frames, xyr, ball = st["frames"], st["player_xy"], st["ball_xy"]
        xs, bs, hs = [], [], []
        for h, sel in enumerate((frames < 100000, frames >= 100000)):
            idx = np.where(sel)[0]
            xs.append(tracking.resample_half(xyr[idx]))
            bs.append(tracking.resample_half(ball[idx]))
            hs.append(np.full(len(xs[-1]), h))
        xy, ball10, half, team = np.concatenate(xs), np.concatenate(bs), np.concatenate(hs), st["player_team_ids"]
        tg = index.t_get_frame.to_numpy()[index_rows]
        dist = np.linalg.norm(xy[tg] - ball10[tg][:, None, :], axis=-1)
        cc = np.nanargmin(np.where(np.isfinite(dist), dist, np.inf), axis=1)
    return xy, team, half, cc, goal_positions(xy, team, half)


def goal_positions(xy, team, half):
    """Use the goalkeeper's side to locate each team's own goal in each half."""
    goals = {}
    for tm in np.unique(team):
        cols = np.where(team == tm)[0]
        for h in (0, 1):
            _, median_x = tracking.goalkeeper(xy[half == h], cols)
            goals[(tm, h)] = float(np.sign(median_x) * 52.5)
    return goals


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def interaction_features(name, cache=None, index=None, raw=None):
    """Interaction terms for every cached defender. ``cache``/``index``/``raw`` allow other datasets (Metrica)."""
    if cache is None:
        cache, index = core.load(name)
    raw = raw or raw_match
    rows = []
    for mid, ir in index.groupby("match_id").groups.items():
        ir = np.asarray(ir)
        xy, team, half, cc, goal = raw(name, mid, ir, index)
        for i, c in zip(ir, cc):
            t = int(index.t_get_frame.iloc[i])
            fin = np.isfinite(xy[t]).all(-1) & np.isfinite(xy[t - 1]).all(-1)
            car = xy[t, c]
            atk_cols = np.where((team == team[c]) & fin & (np.arange(len(team)) != c))[0]
            def_cols_all = np.where((team != team[c]) & fin)[0]
            att, att_v = xy[t, atk_cols], (xy[t, atk_cols] - xy[t - 1, atk_cols]) * 10
            dpos = xy[t, def_cols_all]
            gx = goal[(team[def_cols_all[0]], int(half[t]))] if len(def_cols_all) else 52.5
            g = np.array([gx, 0.0])
            near_att = att[np.linalg.norm(att - car, axis=1) <= 30]
            n_att = int((np.linalg.norm(att - car, axis=1) <= 10).sum())
            n_def = int((np.linalg.norm(dpos - car, axis=1) <= 10).sum())
            for s in range(cache["def_col"].shape[1]):
                col = int(cache["def_col"][i, s])
                if col < 0 or not fin[col]:
                    continue
                p, v = xy[t, col], (xy[t, col] - xy[t - 1, col]) * 10
                rec = {
                    "row": i,
                    "slot": s,
                    "n_att_near_carrier": n_att,
                    "n_def_near_carrier": n_def,
                    "depth_rel": float(np.linalg.norm(car - g) - np.linalg.norm(p - g)),
                    "carrier_goal_dist": float(np.linalg.norm(car - g)),
                }
                if len(att):
                    dd = np.linalg.norm(att - p, axis=1)
                    j = int(np.argmin(dd))
                    to_mark = att[j] - p
                    rec["mark_dist"] = float(dd[j])
                    rec["mark_att_to_carrier"] = float(np.linalg.norm(att[j] - car))
                    rec["sole_marker"] = float(
                        np.argmin(np.linalg.norm(dpos - att[j], axis=1)) == np.where(def_cols_all == col)[0][0]
                    )
                    sp = np.linalg.norm(v)
                    rec["cos_to_mark"] = float(v @ to_mark / (sp * dd[j])) if sp > 0.3 and dd[j] > 0.1 else 0.0
                    rec["mark_att_speed"] = float(np.linalg.norm(att_v[j]))
                    rec["lane_dist"] = min((seg_dist(p, car, a) for a in near_att), default=30.0)
                rows.append(rec)
    f = pd.DataFrame(rows)
    # teammate momentum competition among the cached defenders (8 nearest within 25 m)
    cvel = core.carrier_velocity(cache)
    valid = cache["def_valid"]
    d0 = np.where(valid, cache["dist0"], np.inf)
    others_min = np.array([[np.min(np.delete(d0[i], s)) for s in range(d0.shape[1])] for i in range(len(d0))])
    f["nearest_tm_dist0"] = np.minimum(others_min[f.row, f.slot], 40.0)
    for H in HORIZONS:
        n, k = valid.shape
        tt = np.arange(1, int(round(H * 10)) + 1) * 0.1
        rel = (
            cache["p0"][:, :, None, :] + (cache["v0"] - cvel[:, None, :])[:, :, None, :] * tt[None, None, :, None]
        )
        sep = np.where(valid, np.linalg.norm(rel, axis=-1).min(-1), np.inf)
        rank = sep.argsort(1).argsort(1)
        best_other = np.array([[np.min(np.delete(sep[i], s)) for s in range(k)] for i in range(n)])
        n_closer = (sep[:, None, :] < sep[:, :, None]).sum(-1)
        f[f"mom_rank_{H}"] = rank[f.row, f.slot]
        f[f"gap_best_{H}"] = np.clip(sep[f.row, f.slot] - best_other[f.row, f.slot], -40, 40)
        f[f"n_closer_{H}"] = n_closer[f.row, f.slot]
    return f


# --- models


def run(tab, splits):
    """Per-match log-loss for every model / horizon / radius under the given splits."""
    out = []
    for H in HORIZONS:
        G = groups(H)
        for R in RADII:
            y = f"y_{R}_{H}"
            el = tab[tab[f"elig_{H}"]].copy()
            preds = {k: np.full(len(el), np.nan) for k in list(G) + ["momentum", "mom+int"]}
            lt = core.interaction_columns(H)
            for tr_m, te_m in splits:
                tr, te = el.match_id.isin(tr_m).to_numpy(), el.match_id.isin(te_m).to_numpy()
                if te.sum() == 0 or el.loc[tr, y].nunique() < 2:
                    continue
                for k, cols in G.items():
                    preds[k][te] = (
                        horizons.gbm().fit(el.loc[tr, cols], el.loc[tr, y]).predict_proba(el.loc[te, cols])[:, 1]
                    )
                preds["momentum"][te] = horizons.lr(el.loc[tr, [f"cvsep_{H}"]], el.loc[tr, y]).predict_proba(
                    el.loc[te, [f"cvsep_{H}"]]
                )[:, 1]
                mu, sd = el.loc[tr, lt].mean(), el.loc[tr, lt].std() + 1e-9
                preds["mom+int"][te] = horizons.lr((el.loc[tr, lt] - mu) / sd, el.loc[tr, y]).predict_proba(
                    (el.loc[te, lt] - mu) / sd
                )[:, 1]
            for k, p in preds.items():
                el["_p"] = p
                pm = horizons.per_match(el.dropna(subset=["_p"]), y, "_p")
                pm["model"], pm["H"], pm["R"] = k, H, R
                out.append(pm.reset_index(names="match_id"))
    return pd.concat(out, ignore_index=True)


def run_transfer(sc, bl):
    out = []
    for H in HORIZONS:
        G = groups(H)
        lt = core.interaction_columns(H)
        for R in RADII:
            y = f"y_{R}_{H}"
            tr, te = sc[sc[f"elig_{H}"]], bl[bl[f"elig_{H}"]].copy()
            for k, cols in G.items():
                te[f"p_{k}"] = horizons.gbm().fit(tr[cols], tr[y]).predict_proba(te[cols])[:, 1]
            te["p_momentum"] = horizons.lr(tr[[f"cvsep_{H}"]], tr[y]).predict_proba(te[[f"cvsep_{H}"]])[:, 1]
            mu, sd = tr[lt].mean(), tr[lt].std() + 1e-9
            te["p_mom+int"] = horizons.lr((tr[lt] - mu) / sd, tr[y]).predict_proba((te[lt] - mu) / sd)[:, 1]
            for k in list(G) + ["momentum", "mom+int"]:
                pm = horizons.per_match(te, y, f"p_{k}")
                pm["model"], pm["H"], pm["R"] = k, H, R
                out.append(pm.reset_index(names="match_id"))
    return pd.concat(out, ignore_index=True)


def gains(mt):
    rows = []
    for (H, R), g in mt.groupby(["H", "R"]):
        ll = g.pivot(index="match_id", columns="model", values="ll")
        auc = g.pivot(index="match_id", columns="model", values="auc")
        for k, base in [
            ("IND+TEAM", "IND"),
            ("IND+OPP", "IND"),
            ("IND+GOAL", "IND"),
            ("IND+ALL", "IND"),
            ("mom+int", "momentum"),
            ("IND", "momentum"),
            ("IND+ALL", "momentum"),
        ]:
            m, lo, hi = horizons.boot(100 * (ll[base] - ll[k]) / ll[base])
            a = horizons.boot(auc[k] - auc[base])
            rows.append(
                {
                    "H": H,
                    "R": R,
                    "model": k,
                    "base": base,
                    "gain": m,
                    "lo": lo,
                    "hi": hi,
                    "auc_gain": a[0],
                    "auc_lo": a[1],
                    "auc_hi": a[2],
                    "auc_model": float(auc[k].mean()),
                }
            )
    return pd.DataFrame(rows)


def coefficients(tab, R=4.5, n_boot=300, seed=0):
    """Standardised logistic coefficients (momentum + interaction terms) per horizon, match bootstrap."""
    rng = np.random.default_rng(seed)
    rows = []
    for H in HORIZONS:
        lt = core.interaction_columns(H)
        el = tab[tab[f"elig_{H}"]]
        X = (el[lt] - el[lt].mean()) / el[lt].std()
        y = el[f"y_{R}_{H}"].to_numpy()
        names = ["momentum_sep"] + LOGIT_TERMS
        full = LogisticRegression(C=1e4, max_iter=3000).fit(X, y).coef_[0]
        mids = el.match_id.unique()
        draws = []
        for _ in range(n_boot):
            pick = rng.choice(mids, len(mids))
            idx = np.concatenate([np.where(el.match_id.to_numpy() == m)[0] for m in pick])
            if y[idx].sum() < 5:
                continue
            draws.append(LogisticRegression(C=1e4, max_iter=3000).fit(X.iloc[idx], y[idx]).coef_[0])
        draws = np.array(draws)
        for j, nm in enumerate(names):
            rows.append(
                {
                    "H": H,
                    "R": R,
                    "term": nm,
                    "coef": float(full[j]),
                    "lo": float(np.quantile(draws[:, j], 0.025)),
                    "hi": float(np.quantile(draws[:, j], 0.975)),
                }
            )
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tabs = {}
    for dom, name in (("sc", "skillcorner"), ("bl", "bundesliga")):
        tab = pd.read_csv(horizons.OUT / f"defenders_{dom}.csv.gz", dtype={"match_id": str})
        f = interaction_features(name)
        tab = tab.merge(f, on=["row", "slot"], how="left")
        for c in OPP + GOAL + ["nearest_tm_dist0"]:
            tab[c] = tab[c].fillna(tab[c].median())
        tab.to_csv(OUT / f"defenders_int_{dom}.csv.gz", index=False)
        tabs[dom] = tab
        print(dom, len(tab), tab[OPP + GOAL].describe().loc[["mean", "min", "max"]].round(2).to_string())
    sc, bl = tabs["sc"], tabs["bl"]
    folds = match_group_folds(sorted(sc.match_id.unique()))
    sc_splits = [(f["train"] + f["val"], f["test"]) for f in folds]
    blm = sorted(bl.match_id.unique())
    bl_splits = [([m for m in blm if m != t], [t]) for t in blm]
    res = {}
    for tag, mt in (("sc", run(sc, sc_splits)), ("bl", run(bl, bl_splits)), ("transfer", run_transfer(sc, bl))):
        mt.to_csv(OUT / f"metrics_{tag}.csv", index=False)
        g = gains(mt)
        g.to_csv(OUT / f"gains_{tag}.csv", index=False)
        res[tag] = g.to_dict("records")
        print(f"\n== {tag}")
        print(g.round(3).to_string(index=False))
    for dom, tab in tabs.items():
        for R in RADII:
            c = coefficients(tab, R=R)
            c.to_csv(OUT / f"coef_{dom}_{R}.csv", index=False)
            if R == 4.5:
                print(f"\n== coef {dom}\n", c.round(3).to_string(index=False))
    (OUT / "interaction_results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
