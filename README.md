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

## Revision checks

Run the steps in order. Step 09 writes the Figure 6 data used in Step 10.
The latter checks the shared 3 s estimates and confidence limits in Tables A1 and A4
before rounding. All performance intervals use 2,000 match resamples (seed 0).
The interaction comparison with persistence uses the time pair chosen on the training
matches in each fold for both the training and held-out predictions.

- [Interaction_tests.csv](reference/tables/Interaction_tests.csv) reports the 60
  coefficient comparisons used for Holm adjustment. Step 05 fits each distinct match
  resample (92,378 for the A-League and 1,716 for DFL per horizon). This can take
  several minutes. Each multiset has weight n! divided by the product of its count
  factorials. The two-sided bootstrap sign-tail measure doubles the smaller inclusive
  tail, using one ordered draw when that tail is empty. The table records the raw
  counts, empty tails, denominators and adjusted values. These are exploratory
  measures with few matches. Enumeration removes Monte Carlo variation only.
- [Detection_sensitivity.csv](reference/tables/Detection_sensitivity.csv) compares
  fixed out-of-fold cumulative-incidence predictions for A-League pressure using
  all instances and complete detection through the last frame held or the horizon.
  Missing detection can overlap early release. The mutually exclusive counts are
  n_released, n_detection_only and n_eligible.
- In intermediate files, "Pressing event" denotes any on-ball engagement,
  "Forced backward" the provider flag and "Possession loss" team loss in the phase.
  Only pass failure uses xPass as a baseline covariate.

### Optional Pressing Intensity formula check

After creating the caches, compare both role conventions with the NumPy functions
from the published unravelsports 1.2.1 wheel. From the project root run

```bash
python -m pip download --no-deps --only-binary=:all: unravelsports==1.2.1 -d results/
unzip -p results/unravelsports-1.2.1-py3-none-any.whl unravel/soccer/models/utils.py > results/utils.py
python scripts/check_pi.py results/utils.py
```

This compares the probability functions on identical states for 25,803 instances
and also reports the discrepancy with the cached mixed-precision estimates. It does
not test the package's tracking preprocessing. The wheel and tracking data are
not distributed here.
