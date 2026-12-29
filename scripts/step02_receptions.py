#!/usr/bin/env python3
"""Step 2. Build one table of defenders at reception per dataset in results/main/cache."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from pressing import calibration as core
from pressing import tracking
from pressing.study import ROOT

OUT = ROOT / "results/main/cache"
HMAX = 30  # Three seconds at 10 Hz.
METRICA = ROOT / "data/metrica"
PITCH_LENGTH, PITCH_WIDTH = 105.0, 68.0
CFG = tracking.ReachConfig()


# --- Defender and carrier positions after reception


def futures_from_arrays(xy, detected, carrier_cols, t_get, t_rel, def_cols):
    n, k = def_cols.shape
    fut = np.full((n, k, HMAX, 2), np.nan, np.float32)
    car = np.full((n, HMAX, 2), np.nan, np.float32)
    ok = np.zeros((n, k, HMAX), bool)
    h_obs = np.zeros(n, int)
    for i in range(n):
        o = xy[t_get[i], carrier_cols[i]]
        h = int(min(t_rel[i] - t_get[i] - 1, HMAX, len(xy) - 1 - t_get[i]))
        h_obs[i] = h
        fr = np.arange(t_get[i] + 1, t_get[i] + 1 + h)
        car[i, :h] = xy[fr, carrier_cols[i]] - o
        for s in range(k):
            c = def_cols[i, s]
            if c < 0:
                continue
            fut[i, s, :h] = xy[fr, c] - o
            ok[i, s, :h] = (
                np.isfinite(xy[fr, c]).all(-1) & detected[fr, c] & np.isfinite(xy[fr, carrier_cols[i]]).all(-1)
            )
    return fut, car, ok, h_obs


def skillcorner_futures(cache, index):
    stores = pd.read_csv(ROOT / "results/frames_skillcorner/frame_stores.csv", dtype={"match_id": str})
    paths = dict(zip(stores.match_id, stores.npz_path))
    eps = pd.read_csv(ROOT / "results/episodes/episodes.csv", dtype={"match_id": str}).set_index("episode_id")
    parts = {}
    for mid, rows in index.groupby("match_id").groups.items():
        rows = np.asarray(rows)
        st = np.load(ROOT / paths[mid])
        col = {int(p): i for i, p in enumerate(st["player_ids"])}
        cc = np.array([col[int(eps.loc[e, "carrier_player_id"])] for e in index.episode_id.iloc[rows]])
        parts[mid] = (
            rows,
            futures_from_arrays(
                st["player_xy"],
                st["player_detected"],
                cc,
                index.t_get_frame.to_numpy()[rows],
                index.t_rel_frame.to_numpy()[rows],
                cache["def_col"][rows],
            ),
        )
    return assemble(parts, len(index), cache["def_col"].shape[1])


def bundesliga_futures(cache, index):
    frames_dir = ROOT / "results/frames_dfl/frames"
    parts = {}
    for mid, rows in index.groupby("match_id").groups.items():
        rows = np.asarray(rows)
        st = np.load(frames_dir / f"{mid}_frames.npz")
        frames, xy, ball = st["frames"], st["player_xy"], st["ball_xy"]
        xs, bs = [], []
        for sel in (frames < 100000, frames >= 100000):
            idx = np.where(sel)[0]
            xs.append(tracking.resample_half(xy[idx]))
            bs.append(tracking.resample_half(ball[idx]))
        xy10, ball10 = np.concatenate(xs), np.concatenate(bs)
        tg = index.t_get_frame.to_numpy()[rows]
        dist = np.linalg.norm(xy10[tg] - ball10[tg][:, None, :], axis=-1)
        cc = np.nanargmin(np.where(np.isfinite(dist), dist, np.inf), axis=1)
        parts[mid] = (
            rows,
            futures_from_arrays(
                xy10, np.isfinite(xy10).all(-1), cc, tg, index.t_rel_frame.to_numpy()[rows], cache["def_col"][rows]
            ),
        )
    return assemble(parts, len(index), cache["def_col"].shape[1])


def assemble(parts, n, k):
    fut = np.full((n, k, HMAX, 2), np.nan, np.float32)
    car = np.full((n, HMAX, 2), np.nan, np.float32)
    ok = np.zeros((n, k, HMAX), bool)
    h = np.zeros(n, int)
    for rows, (f, c, o, hh) in parts.values():
        fut[rows], car[rows], ok[rows], h[rows] = f, c, o, hh
    return fut, car, ok, h


def observed_futures(name, cache, index):
    if name == "skillcorner":
        return skillcorner_futures(cache, index)
    return bundesliga_futures(cache, index)


# --- SkillCorner and DFL receptions


def tracking_possession_flag(index):
    """SkillCorner receptions that also satisfy the tracking-only rule used for the DFL data."""
    stores = pd.read_csv(ROOT / "results/frames_skillcorner/frame_stores.csv", dtype={"match_id": str})
    paths = dict(zip(stores.match_id, stores.npz_path))
    eps = pd.read_csv(ROOT / "results/episodes/episodes.csv", dtype={"match_id": str}).set_index("episode_id")
    flag = np.zeros(len(index), bool)
    for mid, rows in index.groupby("match_id").groups.items():
        st = np.load(ROOT / paths[mid])
        col = {int(p): i for i, p in enumerate(st["player_ids"])}
        xy, ball = st["player_xy"], st["ball_xy"]
        for r in rows:
            t = int(index.t_get_frame.iloc[r])
            c = col[int(eps.loc[index.episode_id.iloc[r], "carrier_player_id"])]
            for f in range(t - 2, t + 4):  # provider possession starts can precede ball contact by a few frames
                if not np.isfinite(ball[f]).all():
                    continue
                d = np.linalg.norm(xy[f] - ball[f], axis=1)
                d = np.where(np.isfinite(d), d, np.inf)
                if np.argmin(d) == c and d[c] <= 1.5:
                    flag[r] = True
                    break
    return flag


def build_receptions(name, cache_dir=core.CACHE, out_dir=OUT):
    """Save reception-time features and observed separation for up to three seconds."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cache, index = core.load(name, cache_dir)
    if name == "skillcorner":
        ctx, ball = core.skillcorner_context(index)
        ctx.to_csv(out_dir / "sc_context.csv.gz", index=False)
        track_ok = tracking_possession_flag(index)
    else:
        ball, track_ok = None, np.ones(len(index), bool)
    tab = core.defender_table(cache, index, ball=ball)
    fut, car, ok, h_obs = observed_futures(name, cache, index)
    arrays = core.reception_arrays(cache, tab, fut, car, ok, h_obs)
    tab["track_poss"] = track_ok[tab.row.to_numpy()]
    tag = "sc" if name == "skillcorner" else "dfl"
    np.savez_compressed(out_dir / f"{tag}.npz", **arrays)
    tab.to_csv(out_dir / f"{tag}_tab.csv.gz", index=False)
    print(
        tag,
        len(tab),
        "receptions",
        tab.row.nunique(),
        "det0",
        tab.det0.mean().round(3),
        "track_poss",
        tab.track_poss.mean().round(3),
    )


# --- Metrica sample games


def to_m(xy):
    out = np.empty_like(xy)
    out[..., 0] = (xy[..., 0] - 0.5) * PITCH_LENGTH
    out[..., 1] = (0.5 - xy[..., 1]) * PITCH_WIDTH
    return out


def read_csv_game(g):
    """Games 1-2: separate home/away CSVs, 3 header rows; returns frames, period, xy[f, p, 2], team[p], ids[p], ball."""
    parts, teams, ids = [], [], []
    for side in ("Home", "Away"):
        f = METRICA / f"Sample_Game_{g}" / f"Sample_Game_{g}_RawTrackingData_{side}_Team.csv"
        hdr = pd.read_csv(f, skiprows=2, nrows=0).columns.tolist()
        df = pd.read_csv(f, skiprows=2)
        pcols = [c for c in hdr if c.startswith("Player")]
        arr = np.stack([df[[c, hdr[hdr.index(c) + 1]]].to_numpy(float) for c in pcols], axis=1)
        parts.append(arr)
        teams += [side] * len(pcols)
        ids += [f"{side}_{c}" for c in pcols]
        if side == "Home":
            frames, period = df["Frame"].to_numpy(int), df["Period"].to_numpy(int)
            ball = df[["Ball", hdr[hdr.index("Ball") + 1]]].to_numpy(float)
    return frames, period, to_m(np.concatenate(parts, axis=1)), np.array(teams), ids, to_m(ball)


def read_epts_game():
    d = METRICA / "Sample_Game_3"
    root = ET.parse(d / "Sample_Game_3_metadata.xml").getroot()
    team_of = {p.attrib["id"]: p.attrib["teamId"] for p in root.iter("Player")}
    chan = {c.attrib["id"]: c.attrib["playerId"] for c in root.iter("PlayerChannel")}
    specs = []
    for ds in root.iter("DataFormatSpecification"):
        refs = [
            chan[r.attrib["playerChannelId"]]
            for r in ds.iter("PlayerChannelRef")
            if r.attrib["playerChannelId"].endswith("_x")
        ]
        specs.append((int(ds.attrib["startFrame"]), int(ds.attrib["endFrame"]), refs))
    params = {
        p.find("Name").text: (p.find("Value").text or "")
        for p in root.iter("ProviderParameter")
        if p.find("Name") is not None
    }
    h2 = int(params["second_half_start"])
    ids = sorted(team_of)
    col = {p: i for i, p in enumerate(ids)}
    lines = (d / "Sample_Game_3_tracking.txt").read_text().splitlines()
    n = len(lines)
    frames = np.zeros(n, int)
    xy = np.full((n, len(ids), 2), np.nan)
    ball = np.full((n, 2), np.nan)
    for k, line in enumerate(lines):
        fr, rest = line.split(":", 1)
        players, b = rest.split(":")[0], rest.split(":")[1]
        f = int(fr)
        frames[k] = f
        refs = next(s[2] for s in specs if s[0] <= f <= s[1])
        for pid, tok in zip(refs, players.split(";")):
            a, c = tok.split(",")
            xy[k, col[pid]] = (float(a), float(c))
        bb = b.split(",")
        ball[k] = (float(bb[0]), float(bb[1]))
    period = np.where(frames >= h2, 2, 1)
    return frames, period, to_m(xy), np.array([team_of[p] for p in ids]), ids, to_m(ball)


def events_game(g, ids):
    """Reception events: (period, frame25, receiver id). Possession ends at the next event that starts later."""
    if g in (1, 2):
        ev = pd.read_csv(METRICA / f"Sample_Game_{g}" / f"Sample_Game_{g}_RawEventsData.csv")
        ev = ev.rename(columns={"Start Frame": "start", "End Frame": "end", "Period": "period"})
        ev["from_id"] = ev.Team + "_" + ev.From.astype(str)
        ev["to_id"] = ev.Team + "_" + ev.To.astype(str)
    else:
        raw = json.loads((METRICA / "Sample_Game_3" / "Sample_Game_3_events.json").read_text())["data"]
        ev = pd.DataFrame(
            [
                {
                    "Type": e["type"]["name"],
                    "period": e["period"],
                    "start": e["start"]["frame"],
                    "end": e["end"]["frame"],
                    "from_id": (e.get("from") or {}).get("id"),
                    "to_id": (e.get("to") or {}).get("id"),
                }
                for e in raw
            ]
        )
    ev = ev.sort_values("start").reset_index(drop=True)
    rec = []
    starts = ev.start.to_numpy()
    for e in ev.itertuples():
        if e.Type == "PASS" and isinstance(e.to_id, str) and e.to_id in ids:
            r_id, r_fr = e.to_id, int(e.end)
        elif e.Type == "RECOVERY" and isinstance(e.from_id, str) and e.from_id in ids:
            r_id, r_fr = e.from_id, int(e.start)
        else:
            continue
        nxt = starts[starts > r_fr]
        if len(nxt) == 0:
            continue
        rec.append((int(e.period), r_fr, int(nxt[0]), r_id))
    return rec


def resample(frames, period, xy, ball):
    xs, bs, ps, f25 = [], [], [], []
    for h in (1, 2):
        idx = np.where(period == h)[0]
        xs.append(tracking.resample_half(xy[idx]))
        bs.append(tracking.resample_half(ball[idx]))
        ps.append(np.full(len(xs[-1]), h))
        f25.append(frames[idx][0] + np.arange(len(xs[-1])) * 2.5)
    return np.concatenate(xs), np.concatenate(bs), np.concatenate(ps), np.concatenate(f25)


def build_metrica():
    """Resample Metrica games at 10 Hz and use event times to identify receptions."""
    OUT.mkdir(parents=True, exist_ok=True)
    idx_rows, tabs, fut_parts = [], [], []
    profile = []
    for g in (1, 2, 3):
        frames, period, xy, team, ids, ball = read_csv_game(g) if g < 3 else read_epts_game()
        xy10, ball10, per10, f25 = resample(frames, period, xy, ball)
        det10 = np.isfinite(xy10).all(-1)
        # goalkeepers: per team, the player with the most extreme median x in the first half
        gk = set()
        for tm in np.unique(team):
            cols = np.where(team == tm)[0]
            keeper, _ = tracking.goalkeeper(xy10[per10 == 1], cols)
            gk.add(keeper)
        col = {p: i for i, p in enumerate(ids)}
        eps, rows = [], []
        for per, r25, e25, rid in events_game(g, ids):
            j = int(np.argmin(np.abs(f25 - r25)))
            end = int(np.argmin(np.abs(f25 - e25)))
            c = col[rid]
            half_start = int(np.argmax(per10 == per))
            if per10[j] != per or not np.isfinite(xy10[j, c]).all():
                continue
            opp = np.where(team != team[c])[0]
            opp = opp[np.isfinite(xy10[j, opp]).all(-1)]
            d0 = np.linalg.norm(xy10[j, opp] - xy10[j, c], axis=1).min() if opp.size else np.inf
            ok = (c not in gk) and (end - j >= 3) and (j - tracking.HISTORY >= half_start) and d0 > CFG.radius
            profile.append(
                {
                    "game": g,
                    "duration": (end - j) / 10,
                    "is_goalkeeper": c in gk,
                    "history_ok": j - tracking.HISTORY >= half_start,
                    "initial_pressure": d0 <= CFG.radius,
                    "kept": ok,
                }
            )
            if ok:
                eps.append((j, end, c))
                rows.append(
                    {
                        "episode_id": f"MET{g}_{j:06d}",
                        "match_id": f"MET{g}",
                        "t_get_frame": j,
                        "t_rel_frame": end,
                        "event_type": "na",
                        "carrier_col": c,
                    }
                )
        data = tracking.build_episode_tensors(xy10, det10, team, gk, eps, CFG)
        index = pd.DataFrame(rows)
        tab = core.defender_table(data, index)
        fut, car, okm, h_obs = futures_from_arrays(
            xy10,
            det10,
            index.carrier_col.to_numpy(),
            index.t_get_frame.to_numpy(),
            index.t_rel_frame.to_numpy(),
            data["def_col"],
        )
        fut_parts.append(core.reception_arrays(data, tab, fut, car, okm, h_obs))
        tab["track_poss"] = True
        off = sum(len(x) for x in idx_rows)
        tab["row"] = tab["row"] + off
        tabs.append(tab)
        idx_rows.append(index)
        np.savez_compressed(
            OUT / f"met{g}_frames.npz", xy=xy10, ball=ball10, period=per10, team=team, gk=np.array(sorted(gk))
        )
        print(f"game {g}: receptions {len(index)}, defender instances {len(tab)}")
    tab = pd.concat(tabs, ignore_index=True)
    arrays = {k: np.concatenate([p[k] for p in fut_parts]) for k in fut_parts[0]}
    np.savez_compressed(OUT / "met.npz", **arrays)
    tab.to_csv(OUT / "met_tab.csv.gz", index=False)
    pd.concat(idx_rows, ignore_index=True).to_csv(OUT / "met_index.csv", index=False)
    pf = pd.DataFrame(profile)
    pf.to_csv(OUT / "met_reception_profile.csv", index=False)
    print(
        "total",
        len(tab),
        "receptions",
        tab.row.nunique(),
        "| share initial pressure",
        pf.initial_pressure.mean().round(3),
        "| kept",
        pf.kept.sum(),
        "of",
        len(pf),
    )


def main():
    build_receptions("skillcorner")
    build_receptions("bundesliga")
    build_metrica()


if __name__ == "__main__":
    main()
