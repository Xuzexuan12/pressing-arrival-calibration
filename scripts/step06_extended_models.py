#!/usr/bin/env python3
"""Step 6. Metrica transfer, time-resolved arrival model, and roles and phases of play.

  external   third provider (Metrica, 3 matches): A-League models applied without refitting, and
             leave-one-match-out fitting within Metrica; H = 1.5 s table and 1-3 s horizons
  hazard     one time-resolved arrival model for all horizons: discrete-time cause-specific hazards of
             arrival (defender level) and of ball release (reception level); conditional arrival
             probabilities and cumulative incidence of arrival before release, evaluated at 1-3 s
  roles      observed / expected arrivals (expected from the out-of-fold momentum and persistence models) by defender role
             (A-League, DFL) and by phase of play (A-League), with match-bootstrap intervals
  parameters  full-data fits for the motion and hazard models in results/parameters/
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

import step05_main_analysis as analysis
from pressing.episodes import match_group_folds
from pressing.study import ROOT, dfl_info

OUT = ROOT / "results/extended"
HORIZONS = analysis.HORIZONS
TT = analysis.TT
NT = analysis.NT


def lomo(tab):
    ms = sorted(tab.match_id.unique())
    return [([m for m in ms if m != t], [t]) for t in ms]


def sc_folds(tab):
    return [(f["train"] + f["val"], f["test"]) for f in match_group_folds(sorted(tab.match_id.unique()))]


# --- 1. external validation (Metrica)


def external(data):
    sc, gsc = data["sc"][:2]
    met, gmet = data["met"][:2]
    settings = {
        "transfer": {
            "train": (sc, gsc),
            "test": (met, gmet),
            "splits": [(sorted(sc.match_id.unique()), sorted(met.match_id.unique()))],
        },
        "lomo": {"train": (met, gmet), "test": (met, gmet), "splits": lomo(met)},
    }
    t1 = analysis.TABLE_MODELS
    res = {}
    for name, D in settings.items():
        for R in analysis.RADII:
            out, keys = analysis.predict_setting(D, 1.5, R, t1)
            r, _ = analysis.summarise(out, f"y_{R}_1.5", t1)
            res[f"{name}_{R}_1.5"] = {"metrics": r, "keys": keys}
            print("external", name, R, {m: round(r[m]["auc"]["mean"], 3) for m in t1})
            if name == "transfer":
                out.to_csv(OUT / f"pred15_met_transfer_{R}.csv.gz", index=False)
        for H in HORIZONS:
            ms = ["pi_official", "momentum", "persistence", "capability", "mom+cap", "distance"]
            out, keys = analysis.predict_setting(D, H, 4.5, ms)
            r, _ = analysis.summarise(out, f"y_4.5_{H}", ms)
            res[f"hz_{name}_4.5_{H}"] = {"metrics": r, "keys": keys}
    return res


# --- 2. time-resolved hazard model


PERS_GRID_HAZ = (0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0)
PERS_HAZ = [(a, b) for a in PERS_GRID_HAZ for b in PERS_GRID_HAZ]


def pers_sep_all(arr, td, tc):
    p0, v0, cv = arr["p0"], arr["v0"], arr["cv"]
    md = np.minimum(TT, td)[None, :, None]
    mc = np.minimum(TT, tc)[None, :, None]
    return np.linalg.norm(p0[:, None] + v0[:, None] * md - cv[:, None] * mc, axis=-1)  # [N, 30]


def arrival_rows(tab, arr, R, idx):
    """Person-period rows (instance, step) for the arrival hazard, for instances idx."""
    sep, ok, h = arr["sep"][idx], arr["ok"][idx], tab.h_obs.to_numpy()[idx]
    k = np.arange(NT)[None, :]
    hit = (sep <= R) & ok
    first = np.where(hit.any(1), hit.argmax(1), NT)
    # at risk at step k (0-based): k < possession frames, not yet arrived before k, observed at k
    obs_until = np.where((~ok).any(1), (~ok).argmax(1), NT)
    last = np.minimum(np.minimum(h, NT), obs_until)
    risk = (k < last[:, None]) & (k <= first[:, None])
    ev = (k == first[:, None]) & risk
    ii, kk = np.where(risk)
    return idx[ii], kk, ev[ii, kk].astype(float)


def haz_X(sepk, kk, dist0):
    t = (kk + 1) * 0.1
    ls = np.log(sepk + 0.5)
    return np.c_[ls, t, ls * t, t**2, np.log1p(dist0)]


def fit_hazard(tab, arr, idx, R):
    """Arrival hazard: pick persistence times by likelihood, return (td, tc, model)."""
    ii, kk, y = arrival_rows(tab, arr, R, idx)
    d0 = tab.dist0.to_numpy()[ii]
    best = None
    for td, tc in PERS_HAZ:
        S = pers_sep_all(arr, td, tc)
        X = haz_X(S[ii, kk], kk, d0)
        m = analysis.Logit(X, y)
        v = analysis.ll(y, m.predict(X))
        if best is None or v < best[0]:
            best = (v, td, tc, m)
    return best[1], best[2], best[3]


def hazard_curves(tab, arr, idx, td, tc, m):
    S = pers_sep_all(arr, td, tc)[idx]
    kk = np.tile(np.arange(NT), len(idx))
    X = haz_X(S.ravel(), kk, np.repeat(tab.dist0.to_numpy()[idx], NT))
    return m.predict(X).reshape(len(idx), NT)


def release_rows(rec, kk_max=NT):
    """Reception-level release hazard rows. rec: DataFrame with h_obs, features."""
    h = rec.h_obs.to_numpy()
    k = np.arange(kk_max)[None, :]
    risk = k < np.minimum(h, kk_max)[:, None] + (h < kk_max)[:, None]
    ev = (k == h[:, None]) & (h[:, None] < kk_max)
    ii, kk = np.where(risk & (k <= h[:, None]))
    return ii, kk, ev[ii, kk].astype(float)


def rel_X(rec, ii, kk):
    t = (kk + 1) * 0.1
    return np.c_[
        t,
        t**2,
        np.log1p(rec.nearest.to_numpy()[ii]),
        rec.n_within8.to_numpy()[ii],
        rec.carrier_speed.to_numpy()[ii],
        np.log(rec.min_cv.to_numpy()[ii] + 0.5),
    ]


def hazard(data):
    res = {}
    for name in ("sc", "dfl", "met"):
        tab, arr = data[name][0], data[name][2]
        splits = sc_folds(tab) if name == "sc" else lomo(tab)
        settings = {"within": (tab, arr, tab, arr, splits)}
        if name != "sc":
            sc, sarr = data["sc"][0], data["sc"][2]
            settings["transfer"] = (
                sc,
                sarr,
                tab,
                arr,
                [(sorted(sc.match_id.unique()), sorted(tab.match_id.unique()))],
            )
        rec_te = reception_table(tab)
        for sname, (trt, tra, tet, tea, sp) in settings.items():
            for R in analysis.RADII:
                hA = np.full((len(tet), NT), np.nan)
                hR = np.full((len(rec_te), NT), np.nan)
                keys = []
                rec_tr_all = reception_table(trt)
                for trm, tem in sp:
                    tri = np.where(trt.match_id.isin(trm).to_numpy() & (trt.h_obs.to_numpy() >= 1))[0]
                    tei = np.where(tet.match_id.isin(tem).to_numpy())[0]
                    td, tc, m = fit_hazard(trt, tra, tri, R)
                    keys.append({"td": td, "tc": tc})
                    hA[tei] = hazard_curves(tet, tea, tei, td, tc, m)
                    rtr = rec_tr_all[rec_tr_all.match_id.isin(trm)]
                    ii, kk, y = release_rows(rtr)
                    mr = analysis.Logit(rel_X(rtr, ii, kk), y)
                    rte = np.where(rec_te.match_id.isin(tem).to_numpy())[0]
                    sub = rec_te.iloc[rte]
                    kk2 = np.tile(np.arange(NT), len(sub))
                    ii2 = np.repeat(np.arange(len(sub)), NT)
                    hR[rte] = mr.predict(rel_X(sub, ii2, kk2)).reshape(len(sub), NT)
                # conditional arrival probability and cumulative incidence before release
                surv_A = np.cumprod(1 - hA, axis=1)
                p_cond = 1 - surv_A
                rmap = rec_te.set_index("row").index.get_indexer(tet.row)
                hRr = hR[rmap]
                # an arrival at step k counts only if the ball is still held at step k, i.e. no release at
                # steps <= k (release at step h means the possession covered steps 0..h-1)
                S_A_prev = np.c_[np.ones(len(tet)), surv_A[:, :-1]]
                S_R = np.cumprod(1 - hRr, axis=1)
                cif = np.cumsum(hA * S_A_prev * S_R, axis=1)
                out = {"keys": keys}
                for H in HORIZONS:
                    n = int(round(H * 10))
                    el = tet[f"elig_{H}"].to_numpy()
                    df = tet.loc[el, ["match_id", f"y_{R}_{H}"]].assign(p=p_cond[el, n - 1])
                    r, _ = analysis.summarise(
                        df.rename(columns={"p": "p_hazard"}), f"y_{R}_{H}", ["hazard"], base="none"
                    )
                    ob = tet[f"obs_{H}"].to_numpy()
                    df2 = tet.loc[ob, ["match_id", f"ys_{R}_{H}"]].assign(p_cif=cif[ob, n - 1])
                    r2, _ = analysis.summarise(df2, f"ys_{R}_{H}", ["cif"], base="none")
                    out[str(H)] = {"conditional": r["hazard"], "cif": r2["cif"]}
                    if name == "sc" and R == 4.5:
                        # Keep predictions fixed. Require detection up to min(H, last frame held).
                        held = np.arange(n)[None, :] < tet.h_obs.to_numpy()[:, None]
                        detected = tea["ok"][:, :n]
                        complete = (detected | ~held).all(1)
                        assert ob.all() and np.array_equal(complete & (tet.h_obs >= n), el)
                        subset = df2.loc[complete]
                        scores = analysis.per_match(subset, f"ys_{R}_{H}", "p_cif")
                        out[str(H)]["detection_check"] = {
                            "n": len(df2), "n_complete": len(subset),
                            "n_missing": int((~complete).sum()),
                            "n_never_detected": int((~(held & detected).any(1)).sum()),
                            "n_released": int((tet.h_obs < n).sum()),
                            "n_detection_only": int(((tet.h_obs >= n) & ~complete).sum()),
                            "n_eligible": int(el.sum()),
                            "auc_all": r2["cif"]["auc"]["mean"], "ece_all": r2["cif"]["ece"]["mean"],
                            "auc_complete": scores.auc.mean(), "ece_complete": scores.ece.mean(),
                        }
                    # binned calibration for figures
                    for lab, d, pc, yc in (("cond", df, "p", f"y_{R}_{H}"), ("cif", df2, "p_cif", f"ys_{R}_{H}")):
                        q = np.unique(np.quantile(d[pc], np.linspace(0, 1, 9)))
                        b = np.clip(np.searchsorted(q[1:-1], d[pc], side="right"), 0, len(q) - 2)
                        g = d.assign(_b=b).groupby("_b")
                        out[str(H)][f"bins_{lab}"] = {
                            "p": g[pc].mean().tolist(),
                            "y": g[yc].mean().tolist(),
                            "n": g.size().tolist(),
                        }
                res[f"{name}_{sname}_{R}"] = out
                print(
                    "hazard",
                    name,
                    sname,
                    R,
                    {
                        H: (
                            round(out[str(H)]["conditional"]["auc"]["mean"], 3),
                            round(out[str(H)]["conditional"]["ece"]["mean"], 3),
                            round(out[str(H)]["cif"]["ece"]["mean"], 3),
                        )
                        for H in (1.0, 1.5, 3.0)
                    },
                    keys[:2],
                )
    return res


def reception_table(tab):
    cvm = (
        tab.groupby("row")
        .agg(
            match_id=("match_id", "first"),
            h_obs=("h_obs", "first"),
            nearest=("dist0", "min"),
            n_within8=("n_within8", "first"),
            carrier_speed=("carrier_speed", "first"),
            min_cv=("cvsep_1.5", "min"),
        )
        .reset_index()
    )
    return cvm


# --- 3. roles and phases


SC_ROLE = {
    "RCB": "CB",
    "LCB": "CB",
    "CB": "CB",
    "RB": "FB",
    "LB": "FB",
    "LWB": "FB",
    "RWB": "FB",
    "RDM": "DM",
    "LDM": "DM",
    "DM": "DM",
    "AM": "AM",
    "LW": "W",
    "RW": "W",
    "LM": "W",
    "RM": "W",
    "CF": "FW",
    "LF": "FW",
    "RF": "FW",
    "GK": "GK",
}
DFL_ROLE = {
    "IVR": "CB",
    "IVL": "CB",
    "IVZ": "CB",
    "LV": "FB",
    "RV": "FB",
    "DML": "DM",
    "DMR": "DM",
    "DMZ": "DM",
    "DLM": "DM",
    "DRM": "DM",
    "ZO": "AM",
    "HL": "AM",
    "HR": "AM",
    "OLM": "W",
    "ORM": "W",
    "LA": "W",
    "RA": "W",
    "LM": "W",
    "RM": "W",
    "STZ": "FW",
    "STL": "FW",
    "STR": "FW",
    "TW": "GK",
}


def attach_roles(sc, dfl):
    cache = np.load(ROOT / "results/cache/skillcorner.npz")
    stores = pd.read_csv(ROOT / "results/frames_skillcorner/frame_stores.csv", dtype={"match_id": str})
    roles = json.loads((ROOT / "results/episodes/player_roles.json").read_text())
    ids = {m: np.load(ROOT / p)["player_ids"] for m, p in zip(stores.match_id, stores.npz_path)}
    dc = cache["def_col"][sc.row, sc.slot]
    sc["role"] = [
        SC_ROLE.get(roles.get(m, {}).get(str(int(ids[m][c])), ""), "other") for m, c in zip(sc.match_id, dc)
    ]
    ctx = pd.read_csv(analysis.CACHE / "sc_context.csv.gz")
    sc["phase"] = ctx.phase.to_numpy()[sc.row]
    bc = np.load(ROOT / "results/cache/bundesliga.npz")["def_col"]
    pos = {}
    for m in dfl.match_id.unique():
        root = ET.parse(dfl_info(m)).getroot()
        p = {str(x.attrib["PersonId"]): str(x.attrib.get("PlayingPosition", "")) for x in root.iter("Player")}
        pos[m] = [p[k] for k in sorted(p)]
    dcol = bc[dfl.row, dfl.slot]
    dfl["role"] = [DFL_ROLE.get(pos[m][c], "other") for m, c in zip(dfl.match_id, dcol)]


def oe(df, group, ycol, pcol, nboot=analysis.NBOOT, seed=0):
    rows = []
    rng = np.random.default_rng(seed)
    for gname, g in df.groupby(group):
        by = g.groupby("match_id").agg(o=(ycol, "sum"), e=(pcol, "sum"), n=(ycol, "size"))
        if len(by) < 2 or by.n.sum() < 40:
            continue
        mids = by.index.to_numpy()
        draws = []
        for _ in range(nboot):
            pick = by.loc[rng.choice(mids, len(mids))]
            draws.append(pick.o.sum() / max(pick.e.sum(), 1e-9))
        rows.append(
            {
                "group": gname,
                "n": int(by.n.sum()),
                "matches": int(len(by)),
                "observed": float(by.o.sum()),
                "expected": float(by.e.sum()),
                "oe": float(by.o.sum() / by.e.sum()),
                "lo": float(np.quantile(draws, 0.025)),
                "hi": float(np.quantile(draws, 0.975)),
            }
        )
    return pd.DataFrame(rows)


def roles(data):
    sc, gsc = data["sc"][:2]
    dfl, gdfl = data["dfl"][:2]
    attach_roles(sc, dfl)
    res = []
    for name, tab, g, sp in (("sc", sc, gsc, sc_folds(sc)), ("dfl", dfl, gdfl, lomo(dfl))):
        D = {"train": (tab, g), "test": (tab, g), "splits": sp}
        for H in (1.5, 3.0):
            out, _ = analysis.predict_setting(D, H, 4.5, ["momentum", "persistence"])
            for var in ["role"] + (["phase"] if name == "sc" else []):
                for model in ("momentum", "persistence"):
                    t = oe(out, var, f"y_4.5_{H}", f"p_{model}")
                    t["dataset"], t["H"], t["variable"], t["model"] = name, H, var, model
                    res.append(t)
    res = pd.concat(res, ignore_index=True)
    res.to_csv(OUT / "roles_oe.csv", index=False)
    print(res[res.model == "persistence"].round(2).to_string())
    return res


# --- 4. Full-data model parameters

PARAMETERS = ROOT / "results/parameters"
HAZ_NAMES = ["intercept", "log_sep", "t", "log_sep_x_t", "t2", "log1p_dist0"]
REL_NAMES = ["intercept", "t", "t2", "log1p_nearest", "n_within8", "carrier_speed", "log_min_sep"]


def raw_coef(m):
    """Coefficients of analysis.Logit on the original scale: intercept first."""
    b = m.b[1:] / m.sd
    return np.r_[m.b[0] - np.sum(b * m.mu), b]


def boot_coef(X_, y, groups, seed=0):
    """Full-data fit and match-bootstrap percentile intervals of the original-scale coefficients."""
    full = raw_coef(analysis.Logit(X_, y))
    um = np.unique(groups)
    pos = {g: np.where(groups == g)[0] for g in um}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(analysis.NBOOT):
        idx = np.concatenate([pos[g] for g in rng.choice(um, len(um))])
        if y[idx].sum() < 5:
            continue
        draws.append(raw_coef(analysis.Logit(X_[idx], y[idx])))
    d = np.array(draws)
    return full, np.quantile(d, 0.025, axis=0), np.quantile(d, 0.975, axis=0)


def rows_for(model, dataset, target, H, names, est, lo, hi, extra=None):
    return [
        {
            "model": model,
            "dataset": dataset,
            "target": target,
            "H": H,
            "term": n,
            "estimate": float(e),
            "lo": float(a),
            "hi": float(b),
            **(extra or {}),
        }
        for n, e, a, b in zip(names, est, lo, hi)
    ]


def parameters(data):
    """Fit all matches per dataset and bootstrap the original-scale coefficients by match."""
    PARAMETERS.mkdir(parents=True, exist_ok=True)
    out = []
    for tag, name in (("sc", "A-League"), ("dfl", "DFL")):
        tab, grids, arr = data[tag]
        mids = tab.match_id.to_numpy()
        # momentum and persistence models
        for H in analysis.HORIZONS:
            el = tab[f"elig_{H}"].to_numpy()
            for R, target in ((4.5, "pressure"), (2.0, "intercept")):
                if target == "intercept" and H != 1.5:
                    continue
                y = tab[f"y_{R}_{H}"].to_numpy(float)[el]
                s = tab[f"cvsep_{H}"].to_numpy(float)[el]
                out += rows_for(
                    "momentum",
                    name,
                    target,
                    H,
                    ["a", "b"],
                    *boot_coef(s[:, None], y, mids[el]),
                    {"n": int(el.sum()), "events": int(y.sum())},
                )
                if target == "pressure":
                    feats = {k: v[H] for k, v in grids["pers"].items()}
                    (td, tc), _ = analysis.grid_fit(np.where(el)[0], y, feats)
                    sp = feats[(td, tc)][el].astype(float)
                    out += rows_for(
                        "persistence",
                        name,
                        target,
                        H,
                        ["a", "b"],
                        *boot_coef(sp[:, None], y, mids[el]),
                        {"n": int(el.sum()), "events": int(y.sum()), "td": float(td), "tc": float(tc)},
                    )
        # time-resolved model: arrival hazard (persistence times selected on all matches) and release hazard
        idx = np.where(tab.h_obs.to_numpy() >= 1)[0]
        td, tc, _ = fit_hazard(tab, arr, idx, 4.5)
        ii, kk, y = arrival_rows(tab, arr, 4.5, idx)
        Sp = pers_sep_all(arr, td, tc)
        Xa = haz_X(Sp[ii, kk], kk, tab.dist0.to_numpy()[ii])
        out += rows_for(
            "arrival hazard",
            name,
            "pressure",
            np.nan,
            HAZ_NAMES,
            *boot_coef(Xa, y, mids[ii]),
            {
                "n": int(len(idx)),
                "events": int(y.sum()),
                "td": float(td),
                "tc": float(tc),
                "person_steps": int(len(y)),
            },
        )
        rec = reception_table(tab)
        ri, rk, ry = release_rows(rec)
        Xr = rel_X(rec, ri, rk)
        out += rows_for(
            "release hazard",
            name,
            "pressure",
            np.nan,
            REL_NAMES,
            *boot_coef(Xr, ry, rec.match_id.to_numpy()[ri]),
            {"n": int(len(rec)), "events": int(ry.sum()), "person_steps": int(len(ry))},
        )
        print(name, "done")
    df = pd.DataFrame(out)
    df.to_csv(PARAMETERS / "parameters.csv", index=False)
    # worked example: momentum model for pressure at 1.5 s
    ex = {}
    for name in ("A-League", "DFL"):
        m = (
            df[(df.model == "momentum") & (df.dataset == name) & (df.target == "pressure") & (df.H == 1.5)]
            .set_index("term")
            .estimate
        )
        ex[name] = {
            str(s): float(1 / (1 + np.exp(-(m["a"] + m["b"] * s)))) for s in (0.0, 1.0, 2.0, 3.0, 4.5, 6.0, 8.0)
        }
    (PARAMETERS / "parameters.json").write_text(
        json.dumps({"rows": df.to_dict("records"), "momentum_examples_1.5s": ex}, indent=1, default=float) + "\n"
    )
    with pd.option_context("display.width", 200):
        print(df.round(3).to_string())
    print(json.dumps(ex, indent=1))


def load_datasets():
    """Load the three datasets for the extended models and figure calculations."""
    data = {}
    for tag in ("sc", "dfl", "met"):
        tab, grids = analysis.load(tag)
        with np.load(analysis.CACHE / f"{tag}.npz") as arrays:
            data[tag] = (tab, grids, dict(arrays))
    return data


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_datasets()
    for name in sys.argv[1:] or ["external", "hazard", "roles", "parameters"]:
        if name == "external":
            (OUT / "external.json").write_text(json.dumps(external(data), indent=1, default=float))
        elif name == "hazard":
            (OUT / "hazard.json").write_text(json.dumps(hazard(data), indent=1, default=float))
        elif name == "roles":
            roles(data)
        elif name == "parameters":
            parameters(data)
        else:
            raise SystemExit(f"Unknown analysis: {name}")


if __name__ == "__main__":
    main()
