"""Shared definitions: the Pressing Intensity formula (unravelsports 1.2.1), defender tables and match context.

Main models use information available at reception. The centred smoothing check also uses future frames.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import tracking
from .study import ROOT

CACHE = ROOT / "results/cache"
MATCH_DIR = ROOT / "data/skillcorner"
WINDOW = 15  # 1.5 s, the Pressing Intensity time threshold
RELEVANT = 15.0
TARGET_RADII = {"T1_intercept_2m": 2.0, "T2_pressure_4p5m": 4.5}
HORIZONS = (1.0, 1.5, 2.0, 2.5, 3.0)
RADII = (4.5, 2.0)
LOGIT_TERMS = ["gap_best", "sole_marker", "mark_dist", "cos_to_mark", "depth_rel", "lane_dist"]
DEFAULT = dict(reaction=0.7, vmax=12.0, sigma=0.45, T=1.5)
PHASE_GROUP = {
    "high_block": "high block",
    "medium_block": "medium block",
    "low_block": "low block",
    "chaotic": "chaotic",
    "defending_transition": "transition",
    "defending_quick_break": "transition",
    "defending_direct": "direct",
    "defending_set_play": "set play",
}


# --- TTI (official formula)


def tti(p_def, v_def, c_v, reaction, vmax, roles="documented", ball=None):
    """unravelsports 1.2.1 time_to_intercept, vectorised for one carrier per row.

    p_def, v_def: [N,K,2] relative to the carrier; c_v: [N,2] carrier velocity.
    roles="implemented": as PressingIntensity(method="teams") calls it (mover = ball-owning object);
    roles="documented": defender is the mover.  ``ball`` = (pos [N,2], vel [N,2]) applies ball_method="max".
    """

    def one(p_att, v_att):
        if roles == "implemented":
            u = np.broadcast_to(v_att[:, None, :], p_def.shape)
            d2 = p_def + v_def
            vec = d2 - p_att[:, None, :]
            r_reac = p_att[:, None, :] + u * reaction
        else:
            u = v_def
            d2 = (p_att + v_att)[:, None, :]
            vec = d2 - p_def
            r_reac = p_def + v_def * reaction
        u_mag = np.linalg.norm(u, axis=-1)
        cosang = np.sum(u * vec, -1) / (u_mag * np.linalg.norm(vec, axis=-1) + 1e-10)
        angle = np.arccos(np.clip(cosang, -1.0, 1.0))
        return u_mag * angle / np.pi + reaction + np.linalg.norm(d2 - r_reac, axis=-1) / vmax

    t = one(np.zeros_like(c_v), c_v)
    if ball is not None:
        bp, bv = ball
        ok = np.isfinite(bp).all(-1) & np.isfinite(bv).all(-1)
        tb = one(np.where(ok[:, None], bp, 0.0), np.where(ok[:, None], bv, 0.0))
        t = np.where(ok[:, None], np.minimum(t, tb), t)
    return t


def pti(t, sigma, T):
    return 1.0 / (1.0 + np.exp(np.clip(-np.pi / np.sqrt(3.0) / sigma * (T - t), -700, 700)))


# --- data


def interaction_columns(horizon, baseline="cvsep"):
    """The teammate gap is measured at the same horizon as the baseline separation."""
    terms = [f"gap_best_{horizon}" if term == "gap_best" else term for term in LOGIT_TERMS]
    return [f"{baseline}_{horizon}", *terms]


def load(name, cache_dir=CACHE):
    d = np.load(cache_dir / f"{name}.npz")
    return {k: d[k] for k in d.files}, pd.read_csv(cache_dir / f"{name}_index.csv", dtype={"match_id": str})


def carrier_velocity(data):
    valid = data["def_valid"].astype(float)
    cv = (data["hist"][:, :, -1, 6:8] * 10.0 * valid[..., None]).sum(1) / np.maximum(
        valid.sum(1, keepdims=True), 1
    )
    return cv


def skillcorner_context(index):
    """Ball state, orientation, phase of play, third, possession outcome (SkillCorner)."""
    stores = pd.read_csv(ROOT / "results/frames_skillcorner/frame_stores.csv", dtype={"match_id": str})
    paths = dict(zip(stores.match_id, stores.npz_path))
    eps = pd.read_csv(ROOT / "results/episodes/episodes.csv", dtype={"match_id": str}).set_index("episode_id")
    n = len(index)
    ctx = pd.DataFrame(index=range(n))
    ball_p, ball_v = np.full((n, 2), np.nan), np.full((n, 2), np.nan)
    for col in ["phase", "third", "end_type", "pass_outcome", "xpass", "orient"]:
        ctx[col] = np.nan if col in ("xpass", "orient") else ""
    for mid, rows in index.groupby("match_id").groups.items():
        st = np.load(ROOT / paths[mid])
        ball, xy, ids = st["ball_xy"], st["player_xy"], st["player_ids"]
        meta = json.loads((MATCH_DIR / mid / f"{mid}_match.json").read_text())
        home, sides = meta["home_team"]["id"], meta["home_team_side"]
        phases = pd.read_csv(MATCH_DIR / mid / f"{mid}_phases_of_play.csv")
        dyn = pd.read_csv(MATCH_DIR / mid / f"{mid}_dynamic_events.csv", low_memory=False)
        pp = dyn[dyn.event_type == "player_possession"][
            [
                "frame_start",
                "player_id",
                "end_type",
                "pass_outcome",
                "third_start",
                "targeted_passing_option_event_id",
            ]
        ]
        xmap = dyn[dyn.event_type == "passing_option"].set_index("event_id")["xpass_completion"]
        col = {int(p): i for i, p in enumerate(ids)}
        for r in rows:
            e = index.iloc[r]
            ep = eps.loc[e.episode_id]
            t, c = int(e.t_get_frame), col[int(ep.carrier_player_id)]
            if np.isfinite(ball[t]).all() and np.isfinite(ball[t - 1]).all():
                ball_p[r], ball_v[r] = ball[t] - xy[t, c], (ball[t] - ball[t - 1]) * tracking.FPS
            per = int(ep.period)
            home_side = sides[per - 1] if 1 <= per <= len(sides) else sides[0]
            ltr = (home_side == "left_to_right") == (int(ep.carrier_team_id) == int(home))
            ctx.loc[r, "orient"] = 1.0 if ltr else -1.0
            ph = phases[(phases.frame_start <= t) & (phases.frame_end >= t)]
            if len(ph):
                ctx.loc[r, "phase"] = PHASE_GROUP.get(str(ph.iloc[0].team_out_of_possession_phase_type), "other")
            m = pp[(pp.player_id == int(ep.carrier_player_id)) & (pp.frame_start - t).between(-5, 10)]
            if len(m):
                m = m.iloc[(m.frame_start - t).abs().argsort()[:1]].iloc[0]
                ctx.loc[r, ["end_type", "pass_outcome", "third"]] = [m.end_type, m.pass_outcome, m.third_start]
                ctx.loc[r, "xpass"] = xmap.get(m.targeted_passing_option_event_id, np.nan)
    ctx["carrier_x_att"] = eps.loc[index.episode_id, "carrier_x_m"].to_numpy() * ctx["orient"].to_numpy()
    ctx["carrier_y"] = eps.loc[index.episode_id, "carrier_y_m"].to_numpy()
    for k in [
        "provider_possession_loss",
        "provider_force_backward",
        "provider_on_ball_engagement",
        "provider_failed_pass",
        "duration_s",
        "period",
        "t_get_frame",
    ]:
        ctx[k] = eps.loc[index.episode_id, k].to_numpy()
    return ctx, (ball_p, ball_v)


def defender_table(data, index, ball=None):
    """One row per (episode, defender slot) with reception-time features and 1.5 s reach targets."""
    n, k = data["def_valid"].shape
    cv = carrier_velocity(data)
    p0, v0 = data["p0"], data["v0"]
    rows = np.repeat(np.arange(n), k)
    slots = np.tile(np.arange(k), n)
    dist = np.linalg.norm(p0, axis=-1)
    rel_v = v0 - cv[:, None, :]
    unit = -p0 / np.maximum(dist[..., None], 1e-6)
    closing = np.sum(rel_v * unit, -1)
    lateral = np.abs(rel_v[..., 0] * unit[..., 1] - rel_v[..., 1] * unit[..., 0])
    def_speed = np.linalg.norm(v0, axis=-1)
    cos_head = np.sum(v0 * unit, -1) / np.maximum(def_speed, 1e-6)
    prev_v = data["hist"][:, :, -2, 2:4] * 10
    accel = np.linalg.norm(v0 - prev_v, axis=-1) * tracking.FPS
    mean_speed = np.linalg.norm(data["hist"][:, :, :, 2:4] * 10, axis=-1).mean(-1)
    n_within8 = ((dist <= 8.0) & data["def_valid"]).sum(1)
    t_impl = tti(p0, v0, cv, DEFAULT["reaction"], DEFAULT["vmax"], "implemented", ball)
    t_doc = tti(p0, v0, cv, DEFAULT["reaction"], DEFAULT["vmax"], "documented", ball)
    sep = np.linalg.norm(data["def_future"][:, :, :WINDOW] - data["carrier_future"][:, None, :WINDOW], axis=-1)
    sep = np.where(data["target_mask"][:, :, :WINDOW], sep, np.inf)
    min_sep = sep.min(-1)
    eligible = (data["h_obs"] >= WINDOW)[:, None] & data["target_mask"][:, :, :WINDOW].all(-1)
    tab = pd.DataFrame(
        {
            "row": rows,
            "slot": slots,
            "match_id": index.match_id.to_numpy()[rows],
            "episode_id": index.episode_id.to_numpy()[rows],
            "valid": data["def_valid"].ravel(),
            "dist0": dist.ravel(),
            "closing": closing.ravel(),
            "lateral": lateral.ravel(),
            "def_speed": def_speed.ravel(),
            "cos_head": cos_head.ravel(),
            "accel": accel.ravel(),
            "mean_speed": mean_speed.ravel(),
            "carrier_speed": np.repeat(np.linalg.norm(cv, axis=-1), k),
            "rank": slots,
            "n_within8": np.repeat(n_within8, k),
            "is_gk": data["hist"][:, :, -1, 9].ravel(),
            "tti_impl": t_impl.ravel(),
            "tti_doc": t_doc.ravel(),
            "eligible": eligible.ravel(),
            "min_sep": min_sep.ravel(),
        }
    )
    for name, r in TARGET_RADII.items():
        tab[name] = (tab.min_sep <= r).astype(int)
    tab["p_default"] = pti(tab.tti_impl, DEFAULT["sigma"], DEFAULT["T"])
    return tab[tab.valid & (tab.dist0 <= RELEVANT)].reset_index(drop=True)


def reception_arrays(cache, tab, fut, car, ok, h_obs):
    """Align the observed trajectory and reception kinematics with each defender row."""
    r, s = tab.row.to_numpy(), tab.slot.to_numpy()
    sep = np.linalg.norm(fut[r, s] - car[r], axis=-1)
    sep = np.where(ok[r, s], sep, np.inf).astype(np.float32)
    cvel = carrier_velocity(cache)
    hist = cache["hist"][r, s]
    vdef = hist[:, :, 2:4] * 10.0
    vcar = hist[:, :, 6:8] * 10.0
    tab["h_obs"] = h_obs[r]
    tab["det0"] = hist[:, -1, 8]
    return dict(
        p0=cache["p0"][r, s],
        v0=cache["v0"][r, s],
        cv=cvel[r],
        a_def=(vdef[:, -1] - vdef[:, -4]) / 0.3,
        a_car=(vcar[:, -1] - vcar[:, -4]) / 0.3,
        sep=sep,
        ok=ok[r, s],
    )


FEATURES = [
    "dist0",
    "closing",
    "lateral",
    "def_speed",
    "cos_head",
    "accel",
    "mean_speed",
    "carrier_speed",
    "rank",
    "n_within8",
    "is_gk",
    "tti_impl",
    "tti_doc",
]
