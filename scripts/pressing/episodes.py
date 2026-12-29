"""Possessions at ball reception in the SkillCorner tracking data.

Each possession is labelled from tracking data only; provider events are kept as covariates.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PressureOnsetConfig:
    fps: float = 10.0
    history_frames: int = 10
    horizon_s: float = 2.0
    pressure_radius_m: float = 4.5
    approach_speed_mps: float = 0.5
    persistence_frames: int = 3
    min_episode_s: float = 0.3
    max_players_per_team: int = 11
    local_context_radius_m: float = 8.0

    @property
    def horizon_frames(self) -> int:
        return int(round(self.horizon_s * self.fps))

    @property
    def min_episode_frames(self) -> int:
        return int(math.ceil(self.min_episode_s * self.fps - 1e-9))


def _truthy(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def _safe_int(value: object, default: int = -1) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def load_match_metadata(matches_dir: Path) -> tuple[dict[str, set[int]], dict[str, dict[int, str]]]:
    """Read goalkeeper ids and player roles from the SkillCorner match files."""
    goalkeepers: dict[str, set[int]] = {}
    roles: dict[str, dict[int, str]] = {}
    for path in sorted(Path(matches_dir).glob("*/*_match.json")):
        match_id = path.stem.replace("_match", "")
        meta = json.loads(path.read_text())
        role_map: dict[int, str] = {}
        keeper_ids: set[int] = set()
        for player in meta.get("players", []):
            player_id = int(player["id"])
            role = str((player.get("player_role") or {}).get("acronym", ""))
            role_map[player_id] = role
            if (
                role.upper() in {"GK", "G"}
                or "goalkeeper" in str((player.get("player_role") or {}).get("name", "")).lower()
            ):
                keeper_ids.add(player_id)
        goalkeepers[match_id] = keeper_ids
        roles[match_id] = role_map
    return goalkeepers, roles


def load_validation_signals(
    matches_dir: Path,
    match_id: str,
    n_frames: int,
) -> dict[str, np.ndarray]:
    """Provider event flags per frame, used as possession-outcome covariates."""
    names = [
        "provider_on_ball_engagement",
        "provider_pressing_chain",
        "provider_force_backward",
        "provider_backward_pass",
        "provider_failed_pass",
        "provider_possession_loss",
        "provider_fully_extrapolated",
    ]
    signals = {name: np.zeros(n_frames, dtype=np.bool_) for name in names}
    path = Path(matches_dir) / match_id / f"{match_id}_dynamic_events.csv"
    with path.open(encoding="utf-8", newline="") as text:
        for row in csv.DictReader(text):
            start = max(0, _safe_int(row.get("frame_start"), 0))
            end = min(n_frames - 1, _safe_int(row.get("frame_end"), start))
            if end < start:
                continue
            sl = slice(start, end + 1)
            event_type = str(row.get("event_type", ""))
            if event_type == "on_ball_engagement":
                signals["provider_on_ball_engagement"][sl] = True
            if _truthy(row.get("pressing_chain")):
                signals["provider_pressing_chain"][sl] = True
            if _truthy(row.get("force_backward")):
                signals["provider_force_backward"][sl] = True
            pass_direction = str(row.get("pass_direction") or row.get("pass_direction_received") or "").lower()
            if "backward" in pass_direction:
                signals["provider_backward_pass"][sl] = True
            pass_outcome = str(row.get("pass_outcome", "")).strip().lower()
            if pass_outcome and pass_outcome not in {"successful", "success", "complete", "completed"}:
                signals["provider_failed_pass"][sl] = True
            if _truthy(row.get("team_possession_loss_in_phase")):
                signals["provider_possession_loss"][sl] = True
            if _truthy(row.get("fully_extrapolated")):
                signals["provider_fully_extrapolated"][sl] = True
    return signals


def _continuous_possession_segments(possession: np.ndarray, period: np.ndarray) -> Iterable[tuple[int, int, int]]:
    n_frames = len(possession)
    start = 0
    while start < n_frames:
        carrier = int(possession[start])
        current_period = int(period[start])
        end = start + 1
        while end < n_frames and int(possession[end]) == carrier and int(period[end]) == current_period:
            end += 1
        if carrier >= 0:
            yield start, end, carrier
        start = end


def _defender_state(
    xy: np.ndarray,
    frame: int,
    carrier_col: int,
    defender_cols: np.ndarray,
    fps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    carrier_xy = xy[frame, carrier_col]
    if frame <= 0 or not np.isfinite(carrier_xy).all():
        return np.asarray([], dtype=int), np.asarray([], dtype=float), np.asarray([], dtype=float)
    finite = np.isfinite(xy[frame, defender_cols]).all(axis=1) & np.isfinite(xy[frame - 1, defender_cols]).all(
        axis=1
    )
    valid = defender_cols[finite]
    if valid.size == 0:
        return valid, np.asarray([], dtype=float), np.asarray([], dtype=float)
    rel = carrier_xy[None, :] - xy[frame, valid]
    distance = np.linalg.norm(rel, axis=1)
    unit = rel / np.maximum(distance[:, None], 1e-6)
    defender_velocity = (xy[frame, valid] - xy[frame - 1, valid]) * fps
    approach = np.sum(defender_velocity * unit, axis=1)
    return valid, distance, approach


def label_pressure_event(
    xy: np.ndarray,
    possession: np.ndarray,
    period: np.ndarray,
    player_ids: np.ndarray,
    player_team_ids: np.ndarray,
    t_get: int,
    t_rel: int,
    carrier_col: int,
    config: PressureOnsetConfig,
) -> dict[str, object]:
    """Label one possession without using provider pressure events or model outputs."""
    carrier_team = player_team_ids[carrier_col]
    defender_cols = np.where(player_team_ids != carrier_team)[0]
    valid_now = defender_cols[np.isfinite(xy[t_get, defender_cols]).all(axis=1)]
    carrier_now = xy[t_get, carrier_col]
    if not np.isfinite(carrier_now).all() or valid_now.size == 0:
        return {
            "immediate_pressure": False,
            "event_type": "tracking_censor",
            "event_time_s": 0.0,
            "presser_ids": [],
            "initial_min_defender_distance_m": float("nan"),
            "initial_defenders_within_8m": 0,
            "initial_top2_distance_gap_m": float("nan"),
        }
    distance_now = np.linalg.norm(xy[t_get, valid_now] - carrier_now[None, :], axis=1)
    order = np.argsort(distance_now)
    nearest = float(distance_now[order[0]])
    top2_gap = float(distance_now[order[1]] - distance_now[order[0]]) if order.size > 1 else float("nan")
    immediate_cols = valid_now[distance_now <= config.pressure_radius_m]
    if immediate_cols.size:
        return {
            "immediate_pressure": True,
            "event_type": "immediate_pressure",
            "event_time_s": 0.0,
            "presser_ids": [int(player_ids[col]) for col in immediate_cols],
            "initial_min_defender_distance_m": nearest,
            "initial_defenders_within_8m": int(np.sum(distance_now <= config.local_context_radius_m)),
            "initial_top2_distance_gap_m": top2_gap,
        }

    key_defender_cols = valid_now[distance_now <= config.local_context_radius_m]
    run_lengths = np.zeros(len(player_ids), dtype=np.int16)
    horizon_end = min(len(xy), t_get + config.horizon_frames + 1)
    search_end = min(t_rel, horizon_end)
    tracking_censor_frame: int | None = None
    for frame in range(t_get + 1, search_end):
        if not np.isfinite(xy[frame, carrier_col]).all():
            tracking_censor_frame = frame
            break
        if key_defender_cols.size and not np.isfinite(xy[frame, key_defender_cols]).all(axis=1).all():
            tracking_censor_frame = frame
            break
        valid, distance, approach = _defender_state(xy, frame, carrier_col, defender_cols, config.fps)
        if valid.size == 0:
            tracking_censor_frame = frame
            break
        active = (distance <= config.pressure_radius_m) & (approach >= config.approach_speed_mps)
        active_cols = set(int(col) for col in valid[active])
        for col in defender_cols:
            run_lengths[col] = run_lengths[col] + 1 if int(col) in active_cols else 0
        completed = defender_cols[run_lengths[defender_cols] >= config.persistence_frames]
        if completed.size:
            onset_frame = frame - config.persistence_frames + 1
            return {
                "immediate_pressure": False,
                "event_type": "emergent_pressure",
                "event_time_s": float((onset_frame - t_get) / config.fps),
                "presser_ids": [int(player_ids[col]) for col in completed],
                "initial_min_defender_distance_m": nearest,
                "initial_defenders_within_8m": int(np.sum(distance_now <= config.local_context_radius_m)),
                "initial_top2_distance_gap_m": top2_gap,
            }
    if tracking_censor_frame is not None:
        event_type = "tracking_censor"
        event_time = max(0.0, (tracking_censor_frame - t_get) / config.fps)
    elif t_rel < horizon_end:
        event_type = "release_first"
        event_time = max(0.0, (t_rel - t_get) / config.fps)
    else:
        event_type = "horizon_censor"
        event_time = config.horizon_s
    return {
        "immediate_pressure": False,
        "event_type": event_type,
        "event_time_s": float(event_time),
        "presser_ids": [],
        "initial_min_defender_distance_m": nearest,
        "initial_defenders_within_8m": int(np.sum(distance_now <= config.local_context_radius_m)),
        "initial_top2_distance_gap_m": top2_gap,
    }


def build_pressure_episodes(
    processed_dir: Path,
    matches_dir: Path,
    out_csv: Path,
    config: PressureOnsetConfig = PressureOnsetConfig(),
    include_validation_signals: bool = True,
) -> pd.DataFrame:
    """Build the possession-level table and save it as CSV."""
    goalkeepers, roles = load_match_metadata(matches_dir)
    store_table = pd.read_csv(processed_dir / "frame_stores.csv", dtype={"match_id": str})
    rows: list[dict[str, object]] = []
    for store_row in store_table.itertuples(index=False):
        match_id = str(store_row.match_id)
        npz_path = Path(str(store_row.npz_path))
        if not npz_path.is_absolute():
            candidate = processed_dir.parent.parent / npz_path
            npz_path = candidate if candidate.exists() else Path(str(store_row.npz_path))
        store = np.load(npz_path)
        xy = store["player_xy"]
        possession = store["possession_player_id"]
        period = store["period"]
        player_ids = store["player_ids"]
        player_team_ids = store["player_team_ids"]
        player_detected = store["player_detected"]
        pid_to_col = {int(pid): idx for idx, pid in enumerate(player_ids)}
        signals = load_validation_signals(matches_dir, match_id, len(xy)) if include_validation_signals else {}
        episode_index = 0
        for t_get, t_rel, carrier_id in _continuous_possession_segments(possession, period):
            carrier_col = pid_to_col.get(carrier_id)
            if carrier_col is None:
                continue
            episode_index += 1
            duration_s = float((t_rel - t_get) / config.fps)
            history_start = t_get - config.history_frames + 1
            history_valid = history_start >= 0 and bool(np.all(period[history_start : t_get + 1] == period[t_get]))
            carrier_valid = bool(np.isfinite(xy[t_get, carrier_col]).all())
            event = label_pressure_event(
                xy,
                possession,
                period,
                player_ids,
                player_team_ids,
                t_get,
                t_rel,
                carrier_col,
                config,
            )
            is_goalkeeper = carrier_id in goalkeepers.get(match_id, set())
            is_direct_play = (t_rel - t_get) < config.min_episode_frames
            eligible = history_valid and carrier_valid and not is_goalkeeper and not is_direct_play
            if history_valid:
                history_finite = np.isfinite(xy[history_start : t_get + 1]).all(axis=2)
                observation_ratio = float(
                    np.sum(player_detected[history_start : t_get + 1] & history_finite)
                    / np.maximum(np.sum(history_finite), 1)
                )
            else:
                observation_ratio = float("nan")
            if t_get > 0 and np.isfinite(xy[t_get - 1, carrier_col]).all() and carrier_valid:
                carrier_speed = float(
                    np.linalg.norm(xy[t_get, carrier_col] - xy[t_get - 1, carrier_col]) * config.fps
                )
            else:
                carrier_speed = float("nan")
            carrier_team = player_team_ids[carrier_col]
            teammate_cols = np.where(
                (player_team_ids == carrier_team) & (np.arange(len(player_ids)) != carrier_col)
            )[0]
            teammate_cols = teammate_cols[np.isfinite(xy[t_get, teammate_cols]).all(axis=1)]
            teammate_min = (
                float(np.min(np.linalg.norm(xy[t_get, teammate_cols] - xy[t_get, carrier_col], axis=1)))
                if teammate_cols.size and carrier_valid
                else float("nan")
            )
            window_end = min(t_rel, t_get + config.horizon_frames + 1, len(xy))
            row: dict[str, object] = {
                "episode_id": f"{match_id}_{episode_index:05d}",
                "match_id": match_id,
                "period": int(period[t_get]),
                "t_get_frame": int(t_get),
                "t_rel_frame": int(t_rel),
                "carrier_player_id": int(carrier_id),
                "carrier_team_id": int(carrier_team),
                "carrier_role": roles.get(match_id, {}).get(carrier_id, ""),
                "duration_s": duration_s,
                "is_goalkeeper": bool(is_goalkeeper),
                "is_direct_play": bool(is_direct_play),
                "history_valid": bool(history_valid),
                "carrier_valid": bool(carrier_valid),
                "eligible": bool(eligible),
                "observation_ratio_history": observation_ratio,
                "carrier_speed_mps": carrier_speed,
                "carrier_x_m": float(xy[t_get, carrier_col, 0]) if carrier_valid else float("nan"),
                "carrier_y_m": float(xy[t_get, carrier_col, 1]) if carrier_valid else float("nan"),
                "sideline_distance_m": float(34.0 - min(abs(float(xy[t_get, carrier_col, 1])), 34.0))
                if carrier_valid
                else float("nan"),
                "teammate_min_distance_m": teammate_min,
                **event,
                "presser_ids": json.dumps(event["presser_ids"]),
            }
            for name, values in signals.items():
                row[name] = bool(np.any(values[t_get:window_end])) if window_end > t_get else bool(values[t_get])
            rows.append(row)
    episodes = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    episodes.to_csv(out_csv, index=False)
    metadata = {
        "config": asdict(config),
        "n_episodes": int(len(episodes)),
        "n_eligible": int(episodes["eligible"].sum()) if len(episodes) else 0,
        "event_counts": episodes["event_type"].value_counts().to_dict() if len(episodes) else {},
        "label_source": "tracking only; provider events are validation covariates",
    }
    out_csv.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    role_payload = {
        str(match_id): {str(player_id): role for player_id, role in role_map.items()}
        for match_id, role_map in roles.items()
    }
    (out_csv.parent / "player_roles.json").write_text(json.dumps(role_payload, indent=2) + "\n")
    return episodes


def match_group_folds(match_ids: Sequence[str]) -> list[dict[str, list[str]]]:
    matches = sorted(str(match_id) for match_id in match_ids)
    if len(matches) != 10:
        raise ValueError(f"Five-fold design expects 10 matches, got {len(matches)}")
    folds = []
    for fold in range(5):
        test = matches[2 * fold : 2 * fold + 2]
        validation = [matches[(2 * fold + 2) % len(matches)]]
        train = [match for match in matches if match not in set(test + validation)]
        folds.append({"train": train, "val": validation, "test": test})
    return folds
