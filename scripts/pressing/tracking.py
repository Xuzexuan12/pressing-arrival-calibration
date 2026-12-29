"""Defender tensors at ball reception for the arrival-probability analysis.

Only frames up to the reception enter the inputs; later frames define the targets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FPS = 10.0
HORIZON = 20
HISTORY = 10
N_HIST_FEATURES = 10


@dataclass(frozen=True)
class ReachConfig:
    k_defenders: int = 8
    max_def_dist: float = 25.0
    relevant_dist: float = 15.0
    radius: float = 4.5
    radii: tuple[float, ...] = (3.0, 4.5, 6.0)


def resample_half(arr: np.ndarray) -> np.ndarray:
    """Linear 25 Hz -> 10 Hz interpolation along axis 0 (NaN if either neighbour is NaN)."""
    n_out = int((len(arr) - 1) // 2.5) + 1
    src = np.arange(n_out) * 2.5
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, len(arr) - 1)
    w = (src - lo).reshape((-1,) + (1,) * (arr.ndim - 1))
    return (1 - w) * arr[lo] + w * arr[hi]


def goalkeeper(xy, columns):
    """Return the team member with the most extreme median x and their median x (one half)."""
    # Substitutes may have no observations during this half.
    x = xy[:, columns, 0]
    active = np.isfinite(x).any(axis=0)
    if not active.any():
        raise ValueError("No tracked players for this team in the selected half")
    medians = np.nanmedian(x[:, active], axis=0)
    i = np.argmax(np.abs(medians))
    return int(columns[active][i]), medians[i]


def _finite(a: np.ndarray) -> np.ndarray:
    return np.isfinite(a).all(axis=-1)


def build_episode_tensors(
    xy: np.ndarray,
    detected: np.ndarray,
    team_ids: np.ndarray,
    goalkeeper_cols: set[int],
    episodes: list[tuple[int, int, int]],
    config: ReachConfig = ReachConfig(),
) -> dict[str, np.ndarray]:
    """Build model tensors for episodes ``(t_get, t_rel, carrier_col)`` of one match.

    Only frames ``<= t_get`` enter the inputs; future frames enter targets only.
    """
    n = len(episodes)
    k = config.k_defenders
    hist = np.zeros((n, k, HISTORY, N_HIST_FEATURES), np.float32)
    p0 = np.zeros((n, k, 2), np.float32)
    v0 = np.zeros((n, k, 2), np.float32)
    def_valid = np.zeros((n, k), bool)
    def_col = np.full((n, k), -1, np.int64)
    dist0 = np.full((n, k), np.nan, np.float32)
    carrier_future = np.zeros((n, HORIZON, 2), np.float32)
    def_future = np.zeros((n, k, HORIZON, 2), np.float32)
    target_mask = np.zeros((n, k, HORIZON), bool)
    h_obs = np.zeros(n, np.int64)
    reach = {r: np.zeros((n, k), bool) for r in config.radii}
    n_frames = len(xy)
    for i, (t_get, t_rel, c) in enumerate(episodes):
        origin = xy[t_get, c]
        h = int(min(t_rel - t_get - 1, HORIZON, n_frames - 1 - t_get))
        h_obs[i] = h
        # carrier future (observed); hold last valid position after gaps/window end
        last = np.zeros(2, np.float32)
        for j in range(HORIZON):
            f = t_get + 1 + j
            if j < h and f < n_frames and _finite(xy[f, c]):
                last = xy[f, c] - origin
            carrier_future[i, j] = last
        opp = np.where(team_ids != team_ids[c])[0]
        opp = opp[_finite(xy[t_get, opp]) & _finite(xy[t_get - 1, opp])]
        d = np.linalg.norm(xy[t_get, opp] - origin, axis=1)
        keep = d <= config.max_def_dist
        opp, d = opp[keep], d[keep]
        order = np.argsort(d, kind="stable")[:k]
        carrier_v_hist = np.zeros((HISTORY, 2), np.float32)
        carrier_p_hist = np.zeros((HISTORY, 2), np.float32)
        for hh in range(HISTORY):
            f = t_get - HISTORY + 1 + hh
            if _finite(xy[f, c]):
                carrier_p_hist[hh] = xy[f, c] - origin
                if _finite(xy[f - 1, c]):
                    carrier_v_hist[hh] = (xy[f, c] - xy[f - 1, c]) * FPS
        for s, oi in enumerate(order):
            col = int(opp[oi])
            def_valid[i, s] = True
            def_col[i, s] = col
            dist0[i, s] = d[oi]
            p0[i, s] = xy[t_get, col] - origin
            v0[i, s] = (xy[t_get, col] - xy[t_get - 1, col]) * FPS
            for hh in range(HISTORY):
                f = t_get - HISTORY + 1 + hh
                if not (_finite(xy[f, col]) and _finite(xy[f - 1, col])):
                    continue
                pos = xy[f, col] - origin
                vel = (xy[f, col] - xy[f - 1, col]) * FPS
                rel = pos - carrier_p_hist[hh]
                hist[i, s, hh] = [
                    pos[0] / 10,
                    pos[1] / 10,
                    vel[0] / 10,
                    vel[1] / 10,
                    rel[0] / 10,
                    rel[1] / 10,
                    carrier_v_hist[hh, 0] / 10,
                    carrier_v_hist[hh, 1] / 10,
                    float(detected[f, col]),
                    1.0 if col in goalkeeper_cols else 0.0,
                ]
            for j in range(h):
                f = t_get + 1 + j
                if _finite(xy[f, col]) and bool(detected[f, col]):
                    def_future[i, s, j] = xy[f, col] - origin
                    target_mask[i, s, j] = True
                    if _finite(xy[f, c]):
                        sep = float(np.linalg.norm(xy[f, col] - xy[f, c]))
                        for r in config.radii:
                            if sep <= r:
                                reach[r][i, s] = True
    out = {
        "hist": hist,
        "p0": p0,
        "v0": v0,
        "def_valid": def_valid,
        "def_col": def_col,
        "dist0": dist0,
        "carrier_future": carrier_future,
        "def_future": def_future,
        "target_mask": target_mask,
        "h_obs": h_obs,
    }
    for r in config.radii:
        out[f"reach_{r:.1f}"] = reach[r]
    return out


def concat_tensors(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {key: np.concatenate([p[key] for p in parts], axis=0) for key in parts[0]}
