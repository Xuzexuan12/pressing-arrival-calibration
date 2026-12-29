# Calibration and Predictors of Defender Arrival Probabilities in Football Pressing

## Data

Download the datasets below and keep the original file names.

- [SkillCorner](https://github.com/SkillCorner/opendata) — Run `git lfs pull` in the cloned repository, then copy the 10 match folders from `data/matches/`.
- [DFL](https://doi.org/10.6084/m9.figshare.28196177) — Extract the match information and observed position XML files for all 7 matches.
- [Metrica Sports](https://github.com/metrica-sports/sample-data) — Copy the three sample game folders from `data/`.

Use the [match IDs](scripts/pressing/study.py) and arrange the files as follows.

```text
data/
├── skillcorner/
│   ├── 1886347/         # Match JSON, tracking JSONL, events and phases CSVs
│   └── ...              # One folder per match
├── dfl/
│   ├── DFL_02_01_matchinformation_*.xml
│   └── DFL_04_03_positions_raw_observed_*.xml
└── metrica/
    ├── Sample_Game_1/
    ├── Sample_Game_2/
    └── Sample_Game_3/
```

## Requirements

Use Python 3.11 and Bash. From the project root, run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the analysis

Run steps 01–10 in [scripts/](scripts/) with one command.

```bash
bash run_all.sh
```

## Results

- `results/tables/` contains the generated CSV tables.
- `results/figures/` contains Figures 2–8 and A1–A4 in PDF and PNG formats.
- [reference/](reference/) contains the manuscript tables and figures, including Figure 1 as a PDF.
