#!/usr/bin/env python3
"""Step 8. Compute the remaining data for the figures.

  landscape  out-of-sample gain in log-likelihood over the momentum model on the full parameter grids of the
             persistence model (tau_d x tau_c) and of the capability model (alpha x v_max), 1-3 s, pressure target;
             A-League match-grouped 5-fold CV, DFL and Metrica leave-one-match-out (same splits as the paper)
  response   observed arrival rate against the momentum separation s_i(1.5) and against the official
             time-to-intercept, with match-bootstrap intervals, and the fitted logistic curves (all matches)
  hazard     time-resolved calibration of the competing-risks model: observed and predicted cumulative incidence
             of arrival before release at every 0.1 s up to 3 s by predicted-risk group, and observed and
             predicted share of possessions not yet released (A-League CV; DFL and Metrica, A-League model)
Outputs: results/figdata/*.csv|json
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import step05_main_analysis as analysis
import step06_extended_models as external
from pressing.study import ROOT

OUT = ROOT / "results/figdata"
H_ALL = analysis.HORIZONS
NBOOT = analysis.NBOOT


def splits(tag, tab):
    return external.sc_folds(tab) if tag == "sc" else external.lomo(tab)


def per_match_ll(tab, idx, y, p):
    d = pd.DataFrame({"m": tab.match_id.to_numpy()[idx], "y": y, "p": np.clip(p, 1e-6, 1 - 1e-6)})
    d["l"] = -(d.y * np.log(d.p) + (1 - d.y) * np.log(1 - d.p))
    return d.groupby("m").l.mean()


# --- 1. likelihood landscapes


def landscape(data):
    rows = []
    for tag in ("sc", "dfl", "met"):
        tab, g = data[tag][:2]
        sp = splits(tag, tab)
        for H in H_ALL:
            el = tab[f"elig_{H}"].to_numpy()
            yall = tab[f"y_4.5_{H}"].to_numpy(float)
            feats = {("momentum", 0.0, 0.0): tab[f"cvsep_{H}"].to_numpy()}
            feats.update({("persistence", a, b): v[H] for (a, b), v in g["pers"].items()})
            feats.update({("capability", a, b): v[H] for (a, b), v in g["cap"].items()})
            pred = {k: np.full(len(tab), np.nan) for k in feats}
            for trm, tem in sp:
                tri = np.where(el & tab.match_id.isin(trm).to_numpy())[0]
                tei = np.where(el & tab.match_id.isin(tem).to_numpy())[0]
                for k, x in feats.items():
                    pred[k][tei] = analysis.Logit(x[tri], yall[tri]).predict(x[tei])
            idx = np.where(el)[0]
            l_mom = per_match_ll(tab, idx, yall[idx], pred[("momentum", 0.0, 0.0)][idx])
            for k in feats:
                if k[0] == "momentum":
                    continue
                lk = per_match_ll(tab, idx, yall[idx], pred[k][idx])
                gain = 100 * (l_mom - lk) / l_mom
                rows.append(
                    {
                        "dataset": tag,
                        "H": H,
                        "model": k[0],
                        "p1": k[1],
                        "p2": k[2],
                        "gain": float(gain.mean()),
                        "gain_sd": float(gain.std(ddof=1)),
                        "n_matches": int(len(gain)),
                    }
                )
            print("landscape", tag, H, flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "landscape.csv", index=False)
    return res


# --- 2. response curves at 1.5 s


def binned(df, xcol, ycol, edges, seed=0):
    b = np.clip(np.digitize(df[xcol], edges[1:-1]), 0, len(edges) - 2)
    d = df.assign(_b=b)
    by = (
        d.groupby(["match_id", "_b"]).agg(s=(ycol, "sum"), n=(ycol, "size"), x=(xcol, "sum")).unstack(fill_value=0)
    )
    tot_s, tot_n, tot_x = by["s"].sum(0), by["n"].sum(0), by["x"].sum(0)
    rng = np.random.default_rng(seed)
    mids = np.arange(len(by))
    draws = []
    for _ in range(NBOOT):
        pick = rng.integers(0, len(mids), len(mids))
        s, n = by["s"].iloc[pick].sum(0), by["n"].iloc[pick].sum(0)
        draws.append((s / n.replace(0, np.nan)).to_numpy())
    draws = np.vstack(draws)
    out = pd.DataFrame(
        {
            "bin": tot_n.index,
            "x": (tot_x / tot_n).to_numpy(),
            "n": tot_n.to_numpy(),
            "rate": (tot_s / tot_n).to_numpy(),
            "lo": np.nanquantile(draws, 0.025, 0),
            "hi": np.nanquantile(draws, 0.975, 0),
        }
    )
    return out[out.n >= 25]


def response(data):
    rows, curves = [], {}
    s_edges = np.r_[0, np.arange(1.0, 12.01, 1.0), 16]
    t_edges = np.r_[0, np.arange(0.6, 3.61, 0.3), 9]
    for tag in ("sc", "dfl", "met"):
        tab = data[tag][0]
        el = tab[tab["elig_1.5"]].copy()
        for xcol, edges, lab in (("cvsep_1.5", s_edges, "momentum_sep"), ("tti_impl", t_edges, "tti_official")):
            b = binned(el, xcol, "y_4.5_1.5", edges)
            b["dataset"], b["x_var"] = tag, lab
            rows.append(b)
        m = analysis.Logit(el["cvsep_1.5"].to_numpy(), el["y_4.5_1.5"].to_numpy(float), l2=0)
        a = m.b[0] - m.b[1] * m.mu[0] / m.sd[0]
        bb = m.b[1] / m.sd[0]
        curves[tag] = {
            "a": float(a),
            "b": float(bb),
            "s50": float(-a / bb),
            "rate": float(el["y_4.5_1.5"].mean()),
            "n": int(len(el)),
        }
    pd.concat(rows, ignore_index=True).to_csv(OUT / "response_bins.csv", index=False)
    (OUT / "response_curves.json").write_text(json.dumps(curves, indent=1) + "\n")
    print("response", curves)


# --- 3. time-resolved calibration of the hazard model


def hazard_time(data, R=4.5):
    out_curves, out_rel = [], []
    settings = [("sc", "within"), ("dfl", "transfer"), ("met", "transfer"), ("dfl", "within"), ("met", "within")]
    for name, sname in settings:
        tet, tea = data[name][0], data[name][2]
        if sname == "within":
            trt, tra, sp = tet, tea, splits(name, tet)
        else:
            trt, tra = data["sc"][0], data["sc"][2]
            sp = [(sorted(trt.match_id.unique()), sorted(tet.match_id.unique()))]
        rec_te = external.reception_table(tet)
        rec_tr_all = external.reception_table(trt)
        hA = np.full((len(tet), analysis.NT), np.nan)
        hR = np.full((len(rec_te), analysis.NT), np.nan)
        for trm, tem in sp:
            tri = np.where(trt.match_id.isin(trm).to_numpy() & (trt.h_obs.to_numpy() >= 1))[0]
            tei = np.where(tet.match_id.isin(tem).to_numpy())[0]
            td, tc, m = external.fit_hazard(trt, tra, tri, R)
            hA[tei] = external.hazard_curves(tet, tea, tei, td, tc, m)
            rtr = rec_tr_all[rec_tr_all.match_id.isin(trm)]
            ii, kk, y = external.release_rows(rtr)
            mr = analysis.Logit(external.rel_X(rtr, ii, kk), y)
            rte = np.where(rec_te.match_id.isin(tem).to_numpy())[0]
            sub = rec_te.iloc[rte]
            kk2 = np.tile(np.arange(analysis.NT), len(sub))
            ii2 = np.repeat(np.arange(len(sub)), analysis.NT)
            hR[rte] = mr.predict(external.rel_X(sub, ii2, kk2)).reshape(len(sub), analysis.NT)
        surv_A = np.cumprod(1 - hA, axis=1)
        rmap = rec_te.set_index("row").index.get_indexer(tet.row)
        S_A_prev = np.c_[np.ones(len(tet)), surv_A[:, :-1]]
        S_R = np.cumprod(1 - hR[rmap], axis=1)
        cif = np.cumsum(hA * S_A_prev * S_R, axis=1)
        # observed arrival before release (or t), same definition as ys_{R}_{H} in main_analysis.load
        sep, h = tea["sep"], tet.h_obs.to_numpy()
        k = np.arange(analysis.NT)[None, :]
        hit = (sep <= R) & (k < h[:, None])
        obs_cif = np.maximum.accumulate(hit, axis=1).astype(float)
        keep = h >= 1
        # risk groups by predicted cumulative incidence at 3 s
        q = cif[keep, -1]
        cuts = np.quantile(q, [0.5, 0.8, 0.95])
        grp = np.digitize(cif[:, -1], cuts)
        mids = tet.match_id.to_numpy()
        rng = np.random.default_rng(0)
        for gi in range(4):
            sel = keep & (grp == gi)
            um = np.unique(mids[sel])
            pos = {m_: np.where(sel & (mids == m_))[0] for m_ in um}
            boots = []
            for _ in range(NBOOT):
                ix = np.concatenate([pos[m_] for m_ in rng.choice(um, len(um))])
                boots.append(obs_cif[ix].mean(0))
            boots = np.array(boots)
            for kk_ in range(analysis.NT):
                out_curves.append(
                    {
                        "dataset": name,
                        "setting": sname,
                        "group": gi,
                        "n": int(sel.sum()),
                        "t": round((kk_ + 1) * 0.1, 1),
                        "pred": float(cif[sel, kk_].mean()),
                        "obs": float(obs_cif[sel, kk_].mean()),
                        "lo": float(np.quantile(boots[:, kk_], 0.025)),
                        "hi": float(np.quantile(boots[:, kk_], 0.975)),
                    }
                )
        # possession not yet released: observed P(h > k) and predicted S_R(k), reception level
        hr = rec_te.h_obs.to_numpy()
        S_pred = np.cumprod(1 - hR, axis=1)
        rm = rec_te.match_id.to_numpy()
        um = np.unique(rm)
        pos = {m_: np.where(rm == m_)[0] for m_ in um}
        obs_S = (hr[:, None] > np.arange(analysis.NT)[None, :]).astype(float)
        boots = np.array(
            [obs_S[np.concatenate([pos[m_] for m_ in rng.choice(um, len(um))])].mean(0) for _ in range(NBOOT)]
        )
        for kk_ in range(analysis.NT):
            out_rel.append(
                {
                    "dataset": name,
                    "setting": sname,
                    "t": round((kk_ + 1) * 0.1, 1),
                    "pred": float(S_pred[:, kk_].mean()),
                    "obs": float(obs_S[:, kk_].mean()),
                    "lo": float(np.quantile(boots[:, kk_], 0.025)),
                    "hi": float(np.quantile(boots[:, kk_], 0.975)),
                    "n": int(len(hr)),
                }
            )
        print(
            "hazard_time",
            name,
            sname,
            "pred/obs CIF at 3 s:",
            round(float(cif[keep, -1].mean()), 3),
            round(float(obs_cif[keep, -1].mean()), 3),
            "| released by 1.5 s pred/obs:",
            round(1 - float(S_pred[:, 14].mean()), 3),
            round(1 - float(obs_S[:, 14].mean()), 3),
            flush=True,
        )
    pd.DataFrame(out_curves).to_csv(OUT / "hazard_time.csv", index=False)
    pd.DataFrame(out_rel).to_csv(OUT / "release_time.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1:] or ["landscape", "response", "hazard"]
    data = external.load_datasets()
    for w in which:
        {"landscape": landscape, "response": response, "hazard": hazard_time}[w](data)


if __name__ == "__main__":
    main()
