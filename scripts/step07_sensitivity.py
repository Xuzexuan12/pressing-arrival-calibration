#!/usr/bin/env python3
"""Step 7. Sensitivity analyses.

  smoothing    causal and centred velocity estimates
  radius       pressure radii of 3, 4.5 and 6 m
  exclusions   receptions removed because an opponent was within 4.5 m at reception, per dataset
  carrier_pi   PI (official) in the A-League without the ball term (carrier term only, as in DFL/Metrica)
  kinematics   smoothness of the 10 Hz trajectories of each provider (acceleration and jerk)
  leagues      DFL results separately for the Bundesliga and the 2. Bundesliga matches
  teams        team appearances, and observed/expected arrivals with defending teams as bootstrap clusters
  metrica_int  interaction terms for the Metrica data (leave-one-match-out and transfer from the A-League)
  outcomes_all possession outcomes for all A-League receptions, including those with an opponent within 4.5 m
"""

from __future__ import annotations

import json
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import step03_horizons as horizons
import step04_interactions as interactions
import step05_main_analysis as analysis
import step06_extended_models as external
from pressing import calibration as core
from pressing import tracking
from pressing.episodes import load_match_metadata
from pressing.study import DFL_MATCHES, ROOT, dfl_info
from step02_receptions import build_receptions

OUT = ROOT / "results/checks"
CFG = tracking.ReachConfig()
WINDOW = 7


# --- Velocity smoothing


def weights(variant):
    """Use a centred seven-frame mean or a linear fit over the last seven frames."""
    if variant == "centred":
        return np.full(WINDOW, 1 / WINDOW), WINDOW // 2  # offset of the evaluated frame from the window end
    x = np.arange(WINDOW) - (WINDOW - 1)  # -6..0, evaluate the linear fit at 0
    xb = x.mean()
    return 1 / WINDOW + (x - xb) * (0 - xb) / np.sum((x - xb) ** 2), 0


def smooth(V, variant):
    """V: (T, P, 2) raw velocities. Returns smoothed array; NaN windows fall back to raw."""
    w, lead = weights(variant)
    T = len(V)
    out = np.zeros_like(V)
    ok = np.ones(V.shape, bool)
    for j in range(WINDOW):
        shift = j - (WINDOW - 1) + lead  # frame offset of tap j relative to the evaluated frame
        src = np.full_like(V, np.nan)
        if shift < 0:
            src[-shift:] = V[: T + shift]
        elif shift > 0:
            src[:-shift] = V[shift:]
        else:
            src[:] = V
        out += w[j] * np.nan_to_num(src)
        ok &= np.isfinite(src)
    out[~ok] = np.nan
    return np.where(np.isfinite(out), out, V)


def smooth_cache(name, variant, out):
    with np.load(core.CACHE / f"{name}.npz") as cache:
        data = dict(cache)
    original_v0 = data["v0"].copy()
    index = pd.read_csv(core.CACHE / f"{name}_index.csv", dtype={"match_id": str})
    hist, v0 = data["hist"], data["v0"]
    k, nh = hist.shape[1], hist.shape[2]
    check = []
    for mid, ir in index.groupby("match_id").groups.items():
        ir = np.asarray(ir)
        xy, _, _, cc, _ = interactions.raw_match(name, mid, ir, index)
        V = np.full(xy.shape, np.nan, np.float64)
        V[1:] = (xy[1:] - xy[:-1]) * 10.0
        Vs = smooth(V, variant)
        for i, c in zip(ir, cc):
            t = int(index.t_get_frame.iloc[i])
            for s in range(k):
                col = int(data["def_col"][i, s])
                if col < 0:
                    continue
                check.append(np.abs(V[t, col] - original_v0[i, s]).max())
                if np.isfinite(Vs[t, col]).all():
                    v0[i, s] = Vs[t, col]
                for hh in range(nh):
                    f = t - nh + 1 + hh
                    if not np.any(hist[i, s, hh]):
                        continue
                    if np.isfinite(V[f, col]).all():
                        hist[i, s, hh, 2:4] = Vs[f, col] / 10
                    hist[i, s, hh, 6:8] = Vs[f, c] / 10 if np.isfinite(Vs[f, c]).all() else 0.0
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{name}.npz", **data)
    shutil.copy(core.CACHE / f"{name}_index.csv", out / f"{name}_index.csv")
    chk = np.array(check)
    print(
        f"{name} {variant}: raw-velocity reconstruction max err {np.nanmax(chk):.4f}, "
        f"median |v0| change {np.nanmedian(np.linalg.norm(v0 - original_v0, axis=-1)):.3f} m/s"
    )


def smoothing():
    """Repeat the main comparisons for each velocity estimate, keeping the same targets."""
    for variant in ("causal", "centred"):
        tracking_dir = ROOT / f"results/cache_{variant}"
        reception_dir = ROOT / f"results/main/cache_{variant}"
        out_dir = ROOT / f"results/main_{variant}"
        for name in ("skillcorner", "bundesliga"):
            smooth_cache(name, variant, tracking_dir)
            build_receptions(name, tracking_dir, reception_dir)
        analysis.run_analysis(["table1", "horizon"], reception_dir, out_dir)


# --- Pressure radius


def radius():
    """Compare three pressure radii at 1.5 s, excluding defenders already within the radius."""
    radii = (3.0, 4.5, 6.0)
    models = ["distance", "pi_official", "momentum"]
    external.OUT.mkdir(parents=True, exist_ok=True)
    data = {t: analysis.load(t, radii=radii) for t in ("sc", "dfl", "met")}
    for tab, _ in data.values():
        for R in radii:
            tab[f"far_{R}"] = tab.dist0.to_numpy() > R
    sc = data["sc"]
    settings = {"A-League (cross-validated)": {"train": sc, "test": sc, "splits": external.sc_folds(sc[0])}}
    for t, lab in (("dfl", "DFL (transfer)"), ("met", "Metrica (transfer)")):
        settings[lab] = {
            "train": sc,
            "test": data[t],
            "splits": [(sorted(sc[0].match_id.unique()), sorted(data[t][0].match_id.unique()))],
        }
    res = {}
    for name, D in settings.items():
        for R in radii:
            out, _ = analysis.predict_setting(D, 1.5, R, models, subset=f"far_{R}")
            r, _ = analysis.summarise(out, f"y_{R}_1.5", models)
            res[f"{name}|{R}"] = {
                "n": int(len(out)),
                "rate": float(out[f"y_{R}_1.5"].mean()),
                **{m: {"auc": r[m]["auc"]["mean"], "ece": r[m]["ece"]["mean"]} for m in models},
            }
            print(name, R, res[f"{name}|{R}"])
    (external.OUT / "radius.json").write_text(json.dumps(res, indent=1, default=float))


def dump(name, obj):
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float) + "\n")


def dfl_competition(match_id):
    return "Bundesliga" if DFL_MATCHES[match_id] == "DFL-COM-000001" else "2. Bundesliga"


# --- exclusions


def exclusions():
    eps = pd.read_csv(ROOT / "results/episodes/episodes.csv", dtype={"match_id": str})
    el = eps[eps.eligible]
    bl = pd.read_csv(ROOT / "results/cache/bundesliga_possession_profile.csv")
    bl = bl[~bl.is_goalkeeper & (bl.duration_s >= 0.3 - 1e-9) & bl.history_ok]
    met = pd.read_csv(ROOT / "results/main/cache/met_reception_profile.csv")
    met = met[~met.is_goalkeeper & (met.duration >= 0.3 - 1e-9) & met.history_ok]
    res = {}
    for name, n_all, n_ex in (
        ("A-League", len(el), int(el.immediate_pressure.sum())),
        ("DFL", len(bl), int(bl.initial_pressure.sum())),
        ("Metrica", len(met), int(met.initial_pressure.sum())),
    ):
        res[name] = {
            "otherwise_eligible": int(n_all),
            "excluded": n_ex,
            "kept": int(n_all - n_ex),
            "share": n_ex / n_all,
        }
    print(json.dumps(res, indent=1))
    dump("exclusions", res)


# --- PI (official) without the ball term


def carrier_pi():
    sc, _ = analysis.load("sc")
    arr = dict(np.load(analysis.CACHE / "sc.npz"))
    t_car = core.tti(
        arr["p0"][:, None],
        arr["v0"][:, None],
        arr["cv"],
        core.DEFAULT["reaction"],
        core.DEFAULT["vmax"],
        "implemented",
    )[:, 0]
    sc["tti_carrier"] = t_car
    res = {"share_ball_term_binding": float((sc.tti_impl < sc.tti_carrier - 1e-9).mean())}
    for R in analysis.RADII:
        el = sc[sc["elig_1.5"]].copy()
        el["p_pi_official"] = core.pti(el.tti_impl.to_numpy(), core.DEFAULT["sigma"], 1.5)
        el["p_pi_carrier"] = core.pti(el.tti_carrier.to_numpy(), core.DEFAULT["sigma"], 1.5)
        r, _ = analysis.summarise(el, f"y_{R}_1.5", ["pi_official", "pi_carrier"], base="none")
        res[str(R)] = {
            m: {"auc": r[m]["auc"], "ece": r[m]["ece"], "brier": r[m]["brier"], "pooled": r[m]["pooled"]}
            for m in r
        }
        res[str(R)]["share_binding_eligible"] = float((el.tti_impl < el.tti_carrier - 1e-9).mean())
        print(
            "carrier PI",
            R,
            {
                m: (
                    round(r[m]["auc"]["mean"], 3),
                    round(r[m]["ece"]["mean"], 3),
                    round(r[m]["pooled"]["cal_slope"], 2),
                )
                for m in r
            },
        )
    dump("carrier_pi", res)


# --- trajectory smoothness


def _kin_stats(xy, valid, period):
    """xy [F, P, 2] at 10 Hz. Acceleration and jerk from consecutive valid frames inside one period, and the
    autocorrelation of acceleration at lags of 0.1 and 0.3 s (high values indicate smooth trajectories)."""
    xy = np.where(valid[..., None], xy, np.nan)
    same = period[:-1] == period[1:]
    v = np.diff(xy, axis=0) * 10.0
    v[~same] = np.nan
    a = np.diff(v, axis=0) * 10.0
    j = np.diff(a, axis=0) * 10.0
    ok_a = np.isfinite(a).all(-1)
    out = {
        "n": int(ok_a.sum()),
        "acc_sd": float(np.sqrt(np.nanmean(np.sum(a[ok_a] ** 2, -1)) / 2)),
        "jerk_rms": float(np.sqrt(np.mean(np.sum(j[np.isfinite(j).all(-1)] ** 2, -1)) / 2)),
    }
    for lag in (1, 3):
        a0, a1 = a[:-lag], a[lag:]
        m = np.isfinite(a0).all(-1) & np.isfinite(a1).all(-1)
        out[f"acc_autocorr_lag{lag}"] = float(
            np.mean([np.corrcoef(a0[m][:, d], a1[m][:, d])[0, 1] for d in (0, 1)])
        )
    return out


def kinematics():
    res = {}
    stores = pd.read_csv(ROOT / "results/frames_skillcorner/frame_stores.csv", dtype={"match_id": str})
    parts = []
    for p in stores.npz_path:
        st = np.load(ROOT / p)
        xy = st["player_xy"].astype(float)
        valid = np.isfinite(xy).all(-1) & st["player_detected"].astype(bool)
        parts.append(_kin_stats(xy, valid, st["period"]))
    res["A-League"] = parts
    parts = []
    for match_id in DFL_MATCHES:
        st = np.load(ROOT / f"results/frames_dfl/frames/{match_id}_frames.npz")
        frames, xy = st["frames"], st["player_xy"]
        xs, ps = [], []
        for h, sel in enumerate((frames < 100000, frames >= 100000)):
            idx = np.where(sel)[0]
            xs.append(tracking.resample_half(xy[idx]))
            ps.append(np.full(len(xs[-1]), h))
        xy10, per = np.concatenate(xs), np.concatenate(ps)
        parts.append(_kin_stats(xy10, np.isfinite(xy10).all(-1), per))
    res["DFL"] = parts
    parts = []
    for g in (1, 2, 3):
        st = np.load(ROOT / f"results/main/cache/met{g}_frames.npz")
        parts.append(_kin_stats(st["xy"], np.isfinite(st["xy"]).all(-1), st["period"]))
    res["Metrica"] = parts
    summary = {}
    for k, v in res.items():
        w = np.array([p["n"] for p in v], float)
        summary[k] = {m: float(np.average([p[m] for p in v], weights=w)) for m in v[0] if m != "n"}
        summary[k]["n_samples"] = int(w.sum())
    print(json.dumps(summary, indent=1))
    dump("kinematics", {"summary": summary, "per_match": res})


# --- Bundesliga vs 2. Bundesliga


def leagues():
    res = {}
    for setting, path in (
        ("dfl", analysis.OUT / "pred15_dfl_4.5.csv.gz"),
        ("transfer", analysis.OUT / "pred15_transfer_4.5.csv.gz"),
    ):
        df = pd.read_csv(path, dtype={"match_id": str})
        df["league"] = df.match_id.map(dfl_competition)
        for lg, g in df.groupby("league"):
            y = g["y_4.5_1.5"].to_numpy(float)
            row = {"matches": int(g.match_id.nunique()), "n": int(len(g)), "rate": float(y.mean())}
            for m in ("pi_official", "distance", "momentum", "persistence", "ca"):
                p = g[f"p_{m}"].to_numpy(float)
                row[m] = {"auc": float(roc_auc_score(y, p)), "ece": analysis.ece(y, p), "mean_p": float(p.mean())}
            res[f"{setting}|{lg}"] = row
    tab, _ = analysis.load("dfl")
    rec = tab.groupby("row").agg(match_id=("match_id", "first"), h=("h_obs", "first"))
    rec["league"] = rec.match_id.map(dfl_competition)
    res["release_within_1.5s"] = rec.groupby("league").h.apply(lambda h: float((h < 15).mean())).to_dict()
    print(json.dumps(res, indent=1))
    dump("leagues", res)


# --- teams


def team_ids():
    """Defending team of every defender instance in the A-League and DFL tables."""
    sc, _ = analysis.load("sc")
    dfl, _ = analysis.load("dfl")
    stores = pd.read_csv(ROOT / "results/frames_skillcorner/frame_stores.csv", dtype={"match_id": str})
    sc_cache = np.load(ROOT / "results/cache/skillcorner.npz")["def_col"]
    tid = {m: np.load(ROOT / p)["player_team_ids"] for m, p in zip(stores.match_id, stores.npz_path)}
    sc["team"] = [f"SC{int(tid[m][c])}" for m, c in zip(sc.match_id, sc_cache[sc.row, sc.slot])]
    bc = np.load(ROOT / "results/cache/bundesliga.npz")["def_col"]
    btid = {}
    for m in dfl.match_id.unique():
        # frame columns follow the sorted person ids of the match information (as in step 1);
        # the frame stores only label home and guest, so the club id is taken from the match information
        root = ET.parse(dfl_info(m)).getroot()
        club = {str(p.attrib["PersonId"]): t.attrib["TeamId"] for t in root.iter("Team") for p in t.iter("Player")}
        ids = [club[pid] for pid in sorted(club)]
        side = np.load(ROOT / "results/frames_dfl/frames" / f"{m}_frames.npz")["player_team_ids"]
        assert len(ids) == len(side) and all(
            len({c for c, s in zip(ids, side) if s == v}) == 1 for v in np.unique(side)
        )
        btid[m] = ids
    dfl["team"] = [btid[m][c] for m, c in zip(dfl.match_id, bc[dfl.row, dfl.slot])]
    return sc, dfl


def teams():
    sc, dfl = team_ids()
    res = {}
    for name, tab in (("A-League", sc), ("DFL", dfl)):
        per = tab.groupby("team").match_id.nunique()
        res[name] = {
            "matches": int(tab.match_id.nunique()),
            "teams": int(len(per)),
            "matches_per_team": {str(k): int(v) for k, v in per.items()},
            "teams_in_more_than_one_match": int((per > 1).sum()),
        }
    # observed / expected arrivals, bootstrap over defending teams instead of matches
    data = {t: (*analysis.load(t),) for t in ("sc", "dfl")}
    s2, _ = data["sc"]
    d2, _ = data["dfl"]
    external.attach_roles(s2, d2)
    s2["team"], d2["team"] = sc.team.to_numpy(), dfl.team.to_numpy()
    rows = []
    rng_seed = 0
    for name, tab, g, sp in (
        ("sc", s2, data["sc"][1], external.sc_folds(s2)),
        ("dfl", d2, data["dfl"][1], external.lomo(d2)),
    ):
        D = {"train": (tab, g), "test": (tab, g), "splits": sp}
        for H in (1.5, 3.0):
            out, _ = analysis.predict_setting(D, H, 4.5, ["persistence"])
            for var in ["role"] + (["phase"] if name == "sc" else []):
                for gname, gg in out.groupby(var):
                    by = gg.groupby("team").agg(
                        o=(f"y_4.5_{H}", "sum"), e=("p_persistence", "sum"), n=(f"y_4.5_{H}", "size")
                    )
                    if gg.match_id.nunique() < 2 or by.n.sum() < 40:
                        continue
                    rng = np.random.default_rng(rng_seed)
                    ids = by.index.to_numpy()
                    draws = [
                        by.loc[rng.choice(ids, len(ids))].pipe(lambda b: b.o.sum() / max(b.e.sum(), 1e-9))
                        for _ in range(analysis.NBOOT)
                    ]
                    rows.append(
                        {
                            "dataset": name,
                            "H": H,
                            "variable": var,
                            "group": gname,
                            "n": int(by.n.sum()),
                            "teams": int(len(by)),
                            "oe": float(by.o.sum() / by.e.sum()),
                            "lo": float(np.quantile(draws, 0.025)),
                            "hi": float(np.quantile(draws, 0.975)),
                        }
                    )
    oe = pd.DataFrame(rows)
    oe.to_csv(OUT / "roles_oe_team_bootstrap.csv", index=False)
    print(json.dumps(res, indent=1))
    print(oe.round(2).to_string())
    dump("teams", res)


# --- Metrica interaction terms


def metrica_tensors():
    """Rebuild the Metrica defender tensors from the frame stores generated in step 2."""
    index = pd.read_csv(ROOT / "results/main/cache/met_index.csv")
    parts, frames = [], {}
    for g in (1, 2, 3):
        st = np.load(ROOT / f"results/main/cache/met{g}_frames.npz")
        xy, team, gk, per = st["xy"], st["team"], set(int(c) for c in st["gk"]), st["period"]
        sub = index[index.match_id == f"MET{g}"]
        eps = list(zip(sub.t_get_frame, sub.t_rel_frame, sub.carrier_col))
        parts.append(tracking.build_episode_tensors(xy, np.isfinite(xy).all(-1), team, gk, eps, CFG))
        frames[f"MET{g}"] = (xy, team, per)
    return tracking.concat_tensors(parts), index, frames


def metrica_int():
    cache, index, frames = metrica_tensors()

    def raw(name, mid, ir, idx):
        xy, team, per = frames[mid]
        half = (per >= 2).astype(int)
        goal = interactions.goal_positions(xy, team, half)
        return xy, team, half, idx.carrier_col.to_numpy()[ir], goal

    f = interactions.interaction_features("metrica", cache=cache, index=index, raw=raw)
    met, _ = analysis.load("met")
    tab = met.merge(f, on=["row", "slot"], how="left")
    assert len(tab) == len(met)
    for c in interactions.OPP + interactions.GOAL + ["nearest_tm_dist0"]:
        tab[c] = tab[c].fillna(tab[c].median())
    sc = pd.read_csv(ROOT / "results/interaction/defenders_int_sc.csv.gz", dtype={"match_id": str})
    tab.to_csv(OUT / "defenders_int_met.csv.gz", index=False)
    res = {}
    for tag, mt in (
        ("met", interactions.run(tab, external.lomo(tab))),
        ("met_transfer", interactions.run_transfer(sc, tab)),
    ):
        mt.to_csv(OUT / f"interaction_metrics_{tag}.csv", index=False)
        g = interactions.gains(mt)
        g.to_csv(OUT / f"interaction_gains_{tag}.csv", index=False)
        res[tag] = g[(g.model == "mom+int") & (g.R == 4.5)][["H", "gain", "lo", "hi", "auc_gain"]].to_dict(
            "records"
        )
        print(tag, "\n", g[(g.model == "mom+int")].round(3).to_string(index=False))
    c = interactions.coefficients(tab)
    c.to_csv(OUT / "interaction_coef_met.csv", index=False)
    print(c[c.H.isin([1.5, 3.0])].round(3).to_string(index=False))
    res["coef"] = c.to_dict("records")
    dump("metrica_interaction", res)


# --- outcomes for all receptions


def outcomes_all():
    """Possession outcomes when the receptions with an opponent already within 4.5 m are kept."""
    eps = pd.read_csv(ROOT / "results/episodes/episodes.csv", dtype={"match_id": str})
    extra = eps[eps.eligible & eps.immediate_pressure].reset_index(drop=True)
    goalkeepers, _ = load_match_metadata(ROOT / "data/skillcorner")
    stores = pd.read_csv(ROOT / "results/frames_skillcorner/frame_stores.csv", dtype={"match_id": str})
    parts, idx_rows = [], []
    for row in stores.itertuples():
        st = np.load(ROOT / row.npz_path)
        col = {int(p): i for i, p in enumerate(st["player_ids"])}
        gk_cols = {col[p] for p in goalkeepers.get(row.match_id, set()) if p in col}
        sub = extra[extra.match_id == row.match_id]
        ep = [(int(e.t_get_frame), int(e.t_rel_frame), col[int(e.carrier_player_id)]) for e in sub.itertuples()]
        parts.append(
            tracking.build_episode_tensors(
                st["player_xy"], st["player_detected"], st["player_team_ids"], gk_cols, ep, CFG
            )
        )
        idx_rows.append(sub[["episode_id", "match_id", "t_get_frame", "t_rel_frame", "event_type"]])
    data = tracking.concat_tensors(parts)
    index = pd.concat(idx_rows, ignore_index=True)
    ctx_x, ball = core.skillcorner_context(index)
    tab_x = core.defender_table(data, index, ball=ball)
    cv = core.carrier_velocity(data)
    tab_x["cvsep_1.5"] = horizons.cv_sep(
        data["p0"][tab_x.row, tab_x.slot], data["v0"][tab_x.row, tab_x.slot] - cv[tab_x.row], 1.5
    )
    sc, _ = analysis.load("sc")
    ctx = pd.read_csv(analysis.CACHE / "sc_context.csv.gz")
    n_main = len(ctx)
    tab_x["row"] = tab_x.row + n_main
    ctx_all = pd.concat([ctx, ctx_x], ignore_index=True)
    ctx_all["immediate"] = np.r_[np.zeros(n_main, bool), np.ones(len(ctx_x), bool)]
    ctx_all["row"] = np.arange(len(ctx_all))
    cols = ["row", "match_id", "dist0", "p_default", "cvsep_1.5"]
    both = pd.concat([sc[cols], tab_x[cols]], ignore_index=True)
    both["q_momentum"] = np.nan
    folds = external.sc_folds(sc)
    for trm, tem in folds:
        tri = sc["elig_1.5"] & sc.match_id.isin(trm)
        m = analysis.Logit(sc.loc[tri, "cvsep_1.5"], sc.loc[tri, "y_4.5_1.5"])
        tei = both.match_id.isin(tem)
        both.loc[tei, "q_momentum"] = m.predict(both.loc[tei, "cvsep_1.5"])
    agg = {"match_id": ("match_id", "first"), "nearest": ("dist0", "min")}
    for q in ("p_default", "q_momentum"):
        agg[f"any_{q}"] = (q, lambda p: 1 - np.prod(1 - np.clip(p, 0, 1 - 1e-6)))
    ep = both.groupby("row").agg(**agg).join(ctx_all.set_index("row"), how="inner")
    ep["pass_fail"] = np.where(
        ep.pass_outcome == "unsuccessful", 1, np.where(ep.pass_outcome == "successful", 0, np.nan)
    )
    ep["quick_release"] = (ep.duration_s <= 1.0).astype(int)
    xp = np.clip(ep.xpass, 1e-3, 1 - 1e-3)
    ep["logit_xpass"] = np.log(xp / (1 - xp))
    lg = lambda c: lambda e: np.log(
        np.clip(e[c], 1e-4, 1 - 1e-4) / (1 - np.clip(e[c], 1e-4, 1 - 1e-4))
    )  # noqa: E731
    feats = {
        "Distance": lambda e: -e.nearest,
        "Pressing Intensity": lg("any_p_default"),
        "Momentum model": lg("any_q_momentum"),
    }
    outcomes_def = {
        "Pressing event": ("provider_on_ball_engagement", ["carrier_x_att"]),
        "Release within 1 s": ("quick_release", ["carrier_x_att"]),
        "Forced backward": ("provider_force_backward", ["carrier_x_att"]),
        "Possession loss": ("provider_possession_loss", ["carrier_x_att"]),
        "Pass failure | xPass": ("pass_fail", ["logit_xpass", "carrier_x_att"]),
    }
    rows = []
    for sample, sel in (("all", np.ones(len(ep), bool)), ("free", ~ep.immediate.to_numpy())):
        e = ep[sel]
        for oname, (y, base) in outcomes_def.items():
            df = e.dropna(subset=[y] + base).copy()
            yy = df[y].astype(float).to_numpy()
            rates = df.groupby("immediate")[y].mean().to_dict()
            for fname, fn in feats.items():
                df["_f"] = fn(df)
                pb, pf = np.full(len(df), np.nan), np.full(len(df), np.nan)
                for trm, tem in folds:
                    tr, te = df.match_id.isin(trm).to_numpy(), df.match_id.isin(tem).to_numpy()
                    pb[te] = analysis.Logit(df.loc[tr, base], yy[tr]).predict(df.loc[te, base])
                    pf[te] = analysis.Logit(df.loc[tr, base + ["_f"]], yy[tr]).predict(df.loc[te, base + ["_f"]])
                gm = {}
                for mm, ix in df.groupby("match_id").indices.items():
                    lb, lf = analysis.ll(yy[ix], pb[ix]), analysis.ll(yy[ix], pf[ix])
                    gm[mm] = 100 * (lb - lf) / lb
                b = analysis.boot(pd.Series(gm))
                rows.append(
                    {
                        "sample": sample,
                        "outcome": oname,
                        "measure": fname,
                        **b,
                        "n": len(df),
                        "rate": float(yy.mean()),
                        "rate_free": float(rates.get(False, np.nan)),
                        "rate_immediate": float(rates.get(True, np.nan)),
                    }
                )
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "outcomes_all_receptions.csv", index=False)
    print(
        res[["sample", "outcome", "measure", "mean", "lo", "hi", "n", "rate_free", "rate_immediate"]]
        .round(3)
        .to_string()
    )
    dump(
        "outcomes_all_receptions",
        {
            "n_added_receptions": int(len(ctx_x)),
            "n_added_with_defender": int(tab_x.row.nunique()),
            "n_total_with_defender": int(ep.shape[0]),
        },
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    checks = (smoothing, radius, exclusions, carrier_pi, kinematics, leagues, teams, metrica_int, outcomes_all)
    by_name = {check.__name__: check for check in checks}
    for name in sys.argv[1:] or by_name:
        if name not in by_name:
            raise SystemExit(f"Unknown check {name}. Choose from {', '.join(by_name)}.")
        by_name[name]()


if __name__ == "__main__":
    main()
