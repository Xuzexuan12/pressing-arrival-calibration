#!/usr/bin/env python3
"""Step 1. Check inputs, convert SkillCorner and DFL tracking data, and extract possessions."""

from __future__ import annotations

import csv
import json
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from pressing import tracking
from pressing.episodes import PressureOnsetConfig, build_pressure_episodes, load_match_metadata
from pressing.study import DFL_MATCHES, ROOT, SKILLCORNER_IDS, check_data, dfl_info, dfl_positions

SC_DATA = ROOT / "data/skillcorner"
SC_FRAMES = ROOT / "results/frames_skillcorner"
DFL_FRAMES = ROOT / "results/frames_dfl"
CACHE = ROOT / "results/cache"
CFG = tracking.ReachConfig()


# --- SkillCorner tracking frames


def read_match_metadata(match_dir: Path) -> dict[str, object]:
    match_id = match_dir.name
    meta = json.loads((match_dir / f"{match_id}_match.json").read_text())
    home_id = int(meta["home_team"]["id"])
    away_id = int(meta["away_team"]["id"])
    player_team: dict[int, int] = {}
    player_side: dict[int, int] = {}
    player_position: dict[int, str] = {}
    for player in meta.get("players", []):
        pid = int(player["id"])
        team_id = int(player["team_id"])
        player_team[pid] = team_id
        player_side[pid] = 1 if team_id == home_id else -1
        player_position[pid] = player.get("player_role", {}).get("acronym", "")
    return {
        "match_id": match_id,
        "home_team_id": home_id,
        "away_team_id": away_id,
        "periods": meta.get("match_periods", []),
        "player_team": player_team,
        "player_side": player_side,
        "player_position": player_position,
    }


def build_match_frame_store(match_dir: Path, out_dir: Path) -> dict[str, object]:
    meta = read_match_metadata(match_dir)
    match_id = str(meta["match_id"])
    player_ids = sorted(meta["player_team"])
    pid_to_col = {pid: i for i, pid in enumerate(player_ids)}

    tracking_path = match_dir / f"{match_id}_tracking_extrapolated.jsonl"
    records: list[dict[str, object]] = []
    with tracking_path.open() as fh:
        for line in fh:
            records.append(json.loads(line))
    n_frames = len(records)
    n_players = len(player_ids)
    frames = np.array([int(row["frame"]) for row in records], dtype=np.int32)
    period = np.array([int(row["period"] or 0) for row in records], dtype=np.int8)
    ball_xy = np.full((n_frames, 2), np.nan, dtype=np.float32)
    ball_detected = np.zeros(n_frames, dtype=np.bool_)
    possession_player_id = np.full(n_frames, -1, dtype=np.int64)
    player_xy = np.full((n_frames, n_players, 2), np.nan, dtype=np.float32)
    player_detected = np.zeros((n_frames, n_players), dtype=np.bool_)

    for idx, row in enumerate(records):
        ball = row.get("ball_data") or {}
        if ball.get("x") is not None and ball.get("y") is not None:
            ball_xy[idx] = (float(ball["x"]), float(ball["y"]))
            ball_detected[idx] = bool(ball.get("is_detected"))
        possession = row.get("possession") or {}
        if possession.get("player_id") is not None:
            possession_player_id[idx] = int(possession["player_id"])
        for player in row.get("player_data") or []:
            pid = int(player["player_id"])
            col = pid_to_col.get(pid)
            if col is None:
                continue
            player_xy[idx, col] = (float(player["x"]), float(player["y"]))
            player_detected[idx, col] = bool(player.get("is_detected"))

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{match_id}_frames.npz"
    np.savez_compressed(
        npz_path,
        frames=frames,
        period=period,
        ball_xy=ball_xy,
        ball_detected=ball_detected,
        possession_player_id=possession_player_id,
        player_ids=np.asarray(player_ids, dtype=np.int64),
        player_team_ids=np.asarray([meta["player_team"][pid] for pid in player_ids], dtype=np.int64),
        player_side=np.asarray([meta["player_side"][pid] for pid in player_ids], dtype=np.int8),
        player_xy=player_xy,
        player_detected=player_detected,
    )
    return {
        "match_id": match_id,
        "npz_path": str(npz_path.relative_to(ROOT)),
        "n_frames": n_frames,
        "n_players": n_players,
    }


def skillcorner_frames() -> None:
    rows = [build_match_frame_store(SC_DATA / mid, SC_FRAMES / "frames") for mid in SKILLCORNER_IDS]
    with (SC_FRAMES / "frame_stores.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["match_id", "npz_path", "n_frames", "n_players"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} SkillCorner matches written to {SC_FRAMES}")


# --- DFL tracking frames


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def parse_match_information(path: Path) -> dict[str, object]:
    root = ET.parse(path).getroot()
    general = root.find(".//General")
    if general is None:
        raise ValueError(f"Missing General element in {path}")
    home_team = str(general.attrib["HomeTeamId"])
    guest_team = str(general.attrib["GuestTeamId"])
    player_team: dict[str, str] = {}
    player_side: dict[str, int] = {}
    player_position: dict[str, str] = {}
    for team in root.findall(".//Team"):
        team_id = str(team.attrib["TeamId"])
        side = 1 if team_id == home_team else -1
        for player in team.findall(".//Player"):
            person_id = str(player.attrib["PersonId"])
            player_team[person_id] = team_id
            player_side[person_id] = side
            player_position[person_id] = str(player.attrib.get("PlayingPosition", ""))
    return {
        "match_id": str(general.attrib["MatchId"]),
        "home_team_id": home_team,
        "away_team_id": guest_team,
        "home_team_name": str(general.attrib.get("HomeTeamName", "")),
        "away_team_name": str(general.attrib.get("GuestTeamName", "")),
        "player_team": player_team,
        "player_side": player_side,
        "player_position": player_position,
    }


def parse_positions(path: Path, meta: dict[str, object], out_dir: Path) -> dict[str, object]:
    player_team = meta["player_team"]
    player_side = meta["player_side"]
    assert isinstance(player_team, dict)
    assert isinstance(player_side, dict)
    person_ids = sorted(player_team)
    person_to_col = {pid: idx for idx, pid in enumerate(person_ids)}
    frame_records: dict[int, dict[str, object]] = {}
    player_tracks: dict[int, dict[int, tuple[float, float, bool]]] = {idx: {} for idx in range(len(person_ids))}
    current: dict[str, str] | None = None

    for event, elem in ET.iterparse(path, events=("start", "end")):
        if event == "start" and elem.tag == "FrameSet":
            current = dict(elem.attrib)
        elif event == "end" and elem.tag == "Frame" and current is not None:
            try:
                frame = int(elem.attrib["N"])
                xy = (float(elem.attrib["X"]), float(elem.attrib["Y"]))
                detected = str(elem.attrib.get("M", "1")) == "1"
            except (KeyError, ValueError):
                elem.clear()
                continue
            team_id = current.get("TeamId", "")
            person_id = current.get("PersonId", "")
            if team_id == "BALL":
                frame_records[frame] = {
                    "time": parse_time(elem.attrib["T"]),
                    "ball_xy": xy,
                    "ball_detected": detected,
                }
            elif person_id in person_to_col:
                player_tracks[person_to_col[person_id]][frame] = xy + (detected,)
            elem.clear()
        elif event == "end" and elem.tag == "FrameSet":
            current = None
            elem.clear()

    frames = np.asarray(sorted(frame_records), dtype=np.int32)
    n_frames = len(frames)
    n_players = len(person_ids)
    frame_to_idx = {int(frame): idx for idx, frame in enumerate(frames)}
    ball_xy = np.full((n_frames, 2), np.nan, dtype=np.float32)
    ball_detected = np.zeros(n_frames, dtype=np.bool_)
    player_xy = np.full((n_frames, n_players, 2), np.nan, dtype=np.float32)
    player_detected = np.zeros((n_frames, n_players), dtype=np.bool_)
    for idx, frame in enumerate(frames):
        record = frame_records[int(frame)]
        ball_xy[idx] = record["ball_xy"]  # type: ignore[assignment]
        ball_detected[idx] = bool(record["ball_detected"])
    for col, track in player_tracks.items():
        for frame, (x, y, detected) in track.items():
            idx = frame_to_idx.get(int(frame))
            if idx is None:
                continue
            player_xy[idx, col] = (x, y)
            player_detected[idx, col] = detected

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{meta['match_id']}_frames.npz"
    np.savez_compressed(
        npz_path,
        frames=frames,
        period=np.ones(n_frames, dtype=np.int8),
        ball_xy=ball_xy,
        ball_detected=ball_detected,
        # Possession is inferred from ball distance at 10 Hz in dfl_tensors().
        possession_player_id=np.full(n_frames, -1, dtype=np.int64),
        player_ids=np.arange(1, n_players + 1, dtype=np.int64),
        player_team_ids=np.asarray([1 if player_side[pid] == 1 else 2 for pid in person_ids], dtype=np.int64),
        player_side=np.asarray([player_side[pid] for pid in person_ids], dtype=np.int8),
        player_xy=player_xy,
        player_detected=player_detected,
    )
    return {
        "match_id": str(meta["match_id"]),
        "npz_path": str(npz_path.relative_to(ROOT)),
        "n_frames": n_frames,
        "n_players": n_players,
    }


def dfl_frames() -> None:
    for match_id in DFL_MATCHES:
        meta = parse_match_information(dfl_info(match_id))
        if meta["match_id"] != match_id:
            raise ValueError(f"Unexpected match ID in {dfl_info(match_id)}")
        print(parse_positions(dfl_positions(match_id), meta, DFL_FRAMES / "frames"))


# --- Possessions and defender trajectories


def skillcorner_episodes() -> None:
    out = ROOT / "results/episodes"
    out.mkdir(parents=True, exist_ok=True)
    episodes = build_pressure_episodes(SC_FRAMES, SC_DATA, out / "episodes.csv", PressureOnsetConfig())
    print(f"{len(episodes)} possessions, {int(episodes.eligible.sum())} eligible")


def skillcorner_tensors() -> pd.DataFrame:
    episodes = pd.read_csv(ROOT / "results/episodes/episodes.csv", dtype={"match_id": str})
    main = episodes[episodes.eligible & ~episodes.immediate_pressure].reset_index(drop=True)
    goalkeepers, _ = load_match_metadata(SC_DATA)
    stores = pd.read_csv(SC_FRAMES / "frame_stores.csv", dtype={"match_id": str})
    parts, index_rows = [], []
    for row in stores.itertuples():
        st = np.load(ROOT / row.npz_path)
        ids = st["player_ids"]
        col = {int(p): i for i, p in enumerate(ids)}
        gk_cols = {col[p] for p in goalkeepers.get(row.match_id, set()) if p in col}
        sub = main[main.match_id == row.match_id]
        eps = [(int(e.t_get_frame), int(e.t_rel_frame), col[int(e.carrier_player_id)]) for e in sub.itertuples()]
        parts.append(
            tracking.build_episode_tensors(
                st["player_xy"], st["player_detected"], st["player_team_ids"], gk_cols, eps, CFG
            )
        )
        index_rows.append(sub[["episode_id", "match_id", "t_get_frame", "t_rel_frame", "event_type"]])
    data = tracking.concat_tensors(parts)
    index = pd.concat(index_rows, ignore_index=True)
    np.savez_compressed(CACHE / "skillcorner.npz", **data)
    index.to_csv(CACHE / "skillcorner_index.csv", index=False)
    return index


def dfl_tensors() -> pd.DataFrame:
    frames_dir = DFL_FRAMES / "frames"
    parts, index_rows, profile = [], [], []
    for match_id in DFL_MATCHES:
        npz_path = frames_dir / f"{match_id}_frames.npz"
        root = ET.parse(dfl_info(match_id)).getroot()
        positions = {
            str(p.attrib["PersonId"]): str(p.attrib.get("PlayingPosition", "")) for p in root.iter("Player")
        }
        person_ids = sorted(positions)
        st = np.load(npz_path)
        frames, xy, ball = st["frames"], st["player_xy"], st["ball_xy"]
        team = st["player_team_ids"]
        gk_cols = {i for i, pid in enumerate(person_ids) if positions[pid] == "TW"}
        xs, bs, per = [], [], []
        for half, sel in ((1, frames < 100000), (2, frames >= 100000)):
            idx = np.where(sel)[0]
            if not np.all(np.diff(frames[idx]) == 1):
                raise ValueError(f"{match_id}: non-contiguous frames inside half {half}")
            hx = tracking.resample_half(xy[idx])
            hb = tracking.resample_half(ball[idx])
            xs.append(hx)
            bs.append(hb)
            per.append(np.full(len(hx), half))
        xy10, ball10, period10 = np.concatenate(xs), np.concatenate(bs), np.concatenate(per)
        detected10 = np.isfinite(xy10).all(-1)
        # controlled possession from tracking only: nearest player within 1.5 m of the ball
        ctrl = np.full(len(xy10), -1, int)
        dist_ball = np.linalg.norm(xy10 - ball10[:, None, :], axis=-1)
        dist_ball = np.where(np.isfinite(dist_ball), dist_ball, np.inf)
        nearest = dist_ball.argmin(axis=1)
        ok = dist_ball[np.arange(len(xy10)), nearest] <= 1.5
        ctrl[ok] = nearest[ok]
        eps, rows = [], []
        j = 0
        n = len(ctrl)
        while j < n:
            c = ctrl[j]
            end = j + 1
            while end < n and ctrl[end] == c and period10[end] == period10[j]:
                end += 1
            if c >= 0:
                half_start = int(np.argmax(period10 == period10[j]))
                dur = end - j
                opp = np.where(team != team[c])[0]
                opp = opp[np.isfinite(xy10[j, opp]).all(-1)]
                d0 = np.linalg.norm(xy10[j, opp] - xy10[j, c], axis=1) if opp.size else np.array([np.inf])
                rec = {
                    "match_id": match_id,
                    "t_get_frame": j,
                    "t_rel_frame": end,
                    "duration_s": dur / 10,
                    "is_goalkeeper": c in gk_cols,
                    "history_ok": j - tracking.HISTORY >= half_start,
                    "initial_pressure": bool(np.min(d0) <= CFG.radius),
                }
                profile.append(rec)
                if (not rec["is_goalkeeper"]) and dur >= 3 and rec["history_ok"] and not rec["initial_pressure"]:
                    eps.append((j, end, int(c)))
                    rows.append(
                        {
                            "episode_id": f"{match_id}_{j:06d}",
                            "match_id": match_id,
                            "t_get_frame": j,
                            "t_rel_frame": end,
                            "event_type": "na",
                        }
                    )
            j = end
        parts.append(tracking.build_episode_tensors(xy10, detected10, team, gk_cols, eps, CFG))
        index_rows.append(pd.DataFrame(rows))
    data = tracking.concat_tensors(parts)
    index = pd.concat(index_rows, ignore_index=True)
    np.savez_compressed(CACHE / "bundesliga.npz", **data)
    index.to_csv(CACHE / "bundesliga_index.csv", index=False)
    pd.DataFrame(profile).to_csv(CACHE / "bundesliga_possession_profile.csv", index=False)
    return index


def build_tracking_cache() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    sc = skillcorner_tensors()
    bl = dfl_tensors()
    sc_dur = (sc.t_rel_frame - sc.t_get_frame) / 10
    bl_dur = (bl.t_rel_frame - bl.t_get_frame) / 10
    summary = {
        "skillcorner_episodes": int(len(sc)),
        "bundesliga_episodes": int(len(bl)),
        "skillcorner_duration_quantiles": sc_dur.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(2).to_dict(),
        "bundesliga_duration_quantiles": bl_dur.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(2).to_dict(),
        "skillcorner_release_within_2s": float(((sc.t_rel_frame - sc.t_get_frame - 1) < 20).mean()),
        "bundesliga_release_within_2s": float(((bl.t_rel_frame - bl.t_get_frame - 1) < 20).mean()),
        "bundesliga_episodes_per_match": bl.groupby("match_id").size().to_dict(),
    }
    for name in ("skillcorner", "bundesliga"):
        d = np.load(CACHE / f"{name}.npz")
        valid = d["def_valid"] & d["target_mask"].any(-1)
        summary[f"{name}_defenders_scored"] = int(valid.sum())
        summary[f"{name}_reach_rate_4.5"] = float(d["reach_4.5"][valid].mean())
    (CACHE / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    check_data()
    skillcorner_frames()
    dfl_frames()
    skillcorner_episodes()
    build_tracking_cache()


if __name__ == "__main__":
    main()
