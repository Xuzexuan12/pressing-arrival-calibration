"""Input files and match IDs for the three datasets."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SKILLCORNER_IDS = (
    "1886347",
    "1899585",
    "1925299",
    "1953632",
    "1996435",
    "2006229",
    "2011166",
    "2013725",
    "2015213",
    "2017461",
)
DFL_MATCHES = {
    "DFL-MAT-J03WMX": "DFL-COM-000001",
    "DFL-MAT-J03WN1": "DFL-COM-000001",
    "DFL-MAT-J03WOH": "DFL-COM-000002",
    "DFL-MAT-J03WOY": "DFL-COM-000002",
    "DFL-MAT-J03WPY": "DFL-COM-000002",
    "DFL-MAT-J03WQQ": "DFL-COM-000002",
    "DFL-MAT-J03WR9": "DFL-COM-000002",
}


def dfl_info(match_id):
    return ROOT / "data/dfl" / f"DFL_02_01_matchinformation_{DFL_MATCHES[match_id]}_{match_id}.xml"


def dfl_positions(match_id):
    return ROOT / "data/dfl" / f"DFL_04_03_positions_raw_observed_{DFL_MATCHES[match_id]}_{match_id}.xml"


def input_files():
    for match_id in SKILLCORNER_IDS:
        for suffix in ("match.json", "tracking_extrapolated.jsonl", "dynamic_events.csv", "phases_of_play.csv"):
            yield ROOT / "data/skillcorner" / match_id / f"{match_id}_{suffix}"
    for match_id in DFL_MATCHES:
        yield dfl_info(match_id)
        yield dfl_positions(match_id)
    for game in ("Sample_Game_1", "Sample_Game_2"):
        for suffix in ("RawEventsData.csv", "RawTrackingData_Home_Team.csv", "RawTrackingData_Away_Team.csv"):
            yield ROOT / "data/metrica" / game / f"{game}_{suffix}"
    for suffix in ("metadata.xml", "tracking.txt", "events.json"):
        yield ROOT / "data/metrica/Sample_Game_3" / f"Sample_Game_3_{suffix}"


def check_data():
    missing = [name for name in ("skillcorner", "dfl", "metrica") if not (ROOT / "data" / name).is_dir()]
    if missing:
        raise SystemExit(f"Missing folders under data/: {', '.join(missing)}. See the Data section of README.md.")
    problems = []
    for path in input_files():
        relative = path.relative_to(ROOT)
        if not path.is_file() or path.stat().st_size == 0:
            problems.append(f"Missing or empty: {relative}")
        elif path.suffix == ".jsonl":
            with path.open("rb") as file:
                if file.readline().startswith(b"version https://git-lfs.github.com/spec/"):
                    problems.append(f"Git LFS pointer: {relative} (run git lfs pull in the SkillCorner clone)")
    if problems:
        raise SystemExit(
            "Check the Data section of README.md before running the analysis.\n" + "\n".join(problems)
        )
    print("Found the input files for 10 SkillCorner, 7 DFL and 3 Metrica matches.")
