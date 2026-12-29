"""Step 10. Export the manuscript tables from the analysis results, without refitting models."""

import json

import pandas as pd

from pressing.study import ROOT

RESULTS = ROOT / "results"
OUT = RESULTS / "tables"
DS = {"sc": "A-League", "dfl": "DFL", "transfer": "DFL (transfer)", "bl": "DFL"}
MODELS = {
    "distance": "Distance",
    "pi_official": "PI (official)",
    "pi_documented": "PI (documented)",
    "pi_recal": "PI recalibrated",
    "tti_refit": "Refitted time-to-intercept",
    "capability": "Capability model",
    "momentum": "Momentum model",
    "persistence": "Persistence model",
    "ca": "Constant acceleration",
    "gbm": "Gradient boosting",
}


def read_json(path):
    return json.loads((RESULTS / path).read_text())


def save(name, table):
    table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")


def comparison_intervals(t1):
    """Compare match-bootstrap and t intervals for Table A1."""
    hz = read_json("main/horizon.json")
    ia = read_json("main/interaction.json")
    rows = []

    def add(comp, ds, b, scale=1.0):
        lo, hi = sorted((scale * b["lo"], scale * b["hi"]))
        tlo, thi = sorted((scale * b["t_lo"], scale * b["t_hi"]))
        rows.append(
            {
                "comparison": comp,
                "dataset": DS[ds],
                "n": b["n"],
                "mean": scale * b["mean"],
                "lo": lo,
                "hi": hi,
                "t_lo": tlo,
                "t_hi": thi,
            }
        )

    datasets = ("sc", "dfl", "transfer")
    for model, label, sign in [
        ("distance", "momentum $-$ distance", -1),
        ("gbm", "gradient boosting $-$ momentum", 1),
        ("ca", "constant acceleration $-$ momentum", 1),
    ]:
        for ds in datasets:
            metric = t1[f"{ds}_4.5"]["metrics"][model]
            add(f"AUC, {label} (1.5 s)", ds, metric["diff_vs_momentum"]["auc"], sign)

    for ds in datasets:
        metric = hz[f"{ds}_4.5_3.0"]["metrics"]["capability"]
        add("AUC, capability $-$ momentum (3 s)", ds, metric["diff_vs_momentum"]["auc"])

    for model, label in [
        ("mom+cap", "capability margin added"),
        ("persistence", "persistence instead of momentum"),
    ]:
        for ds in datasets:
            metric = hz[f"{ds}_4.5_3.0"]["metrics"][model]
            add(f"Gain (\\%), {label} (3 s)", ds, metric["ll_gain_pct_vs_momentum"])

    for dropped, label in [
        ("none", "Gain (\\%), interaction terms over momentum (3 s)"),
        ("over_persistence_3.0", "Gain (\\%), interaction terms over persistence (3 s)"),
        ("sole_marker", "Loss (\\%), sole marker removed (3 s)"),
    ]:
        for row in ia["ablation"]:
            if row["dropped"] == dropped:
                add(label, row["domain"], row)

    df = pd.DataFrame(rows)
    df["boot_excl0"] = (df.lo > 0) | (df.hi < 0)
    df["t_excl0"] = (df.t_lo > 0) | (df.t_hi < 0)
    df["agree"] = df.boot_excl0 == df.t_excl0
    df.to_csv(RESULTS / "extended/tintervals.csv", index=False)
    return df


def calibration(main, external):
    """Tables 1, A2 and A3 use transfer predictions for both external providers."""
    extra = []
    for radius, name in [(4.5, "Table1_pressure"), (2.0, "TableA2_intercept")]:
        rows = []
        for key, label in MODELS.items():
            sc = main[f"sc_{radius}"]["metrics"][key]
            dfl = main[f"transfer_{radius}"]["metrics"][key]
            met = external[f"transfer_{radius}_1.5"]["metrics"][key]
            rows.append(
                {
                    "model": label,
                    "a_league_auc": sc["auc"]["mean"],
                    "a_league_auc_lo": sc["auc"]["lo"],
                    "a_league_auc_hi": sc["auc"]["hi"],
                    "a_league_brier": sc["brier"]["mean"],
                    "a_league_ece": sc["ece"]["mean"],
                    "a_league_slope": sc["pooled"]["cal_slope"],
                    "dfl_auc": dfl["auc"]["mean"],
                    "dfl_ece": dfl["ece"]["mean"],
                    "metrica_auc": met["auc"]["mean"],
                    "metrica_ece": met["ece"]["mean"],
                }
            )
            extra.append(
                {
                    "radius_m": radius,
                    "model": label,
                    "a_league_ece_equal_count": sc["ece_q"]["mean"],
                    "dfl_brier": dfl["brier"]["mean"],
                    "dfl_slope": dfl["pooled"]["cal_slope"],
                    "dfl_ece_equal_count": dfl["ece_q"]["mean"],
                    "metrica_brier": met["brier"]["mean"],
                    "metrica_slope": met["pooled"]["cal_slope"],
                    "metrica_ece_equal_count": met["ece_q"]["mean"],
                }
            )
        save(name, pd.DataFrame(rows))
    save("TableA3_calibration", pd.DataFrame(extra))


def gains_and_coefficients():
    """Table A4 uses the same estimates as Figure 6, at the three reported horizons."""
    gains = pd.read_csv(RESULTS / "figures/fig6_gains.csv")
    gains = gains[gains.H.isin([1, 2, 3]) & (gains.comp != "int_over_pers")].copy()
    gains.loc[gains.block == "met", ["lo", "hi"]] = float("nan")  # Only three matches.
    gains["block"] = gains.block.map(
        {"sc": "A-League", "dfl": "DFL", "transfer": "DFL (transfer)", "met": "Metrica"}
    )
    gains = gains.rename(columns={"block": "dataset", "H": "horizon_s", "comp": "component", "mean": "gain_pct"})
    # These comparisons are also in Table A1. Check agreement before rounding.
    comparisons = pd.read_csv(OUT / "TableA1_intervals.csv")
    for r in gains[gains.horizon_s == 3].itertuples():
        match = comparisons[(comparisons.dataset == r.dataset) &
                            comparisons.comparison.str.startswith(f"Gain (%), {r.component} ")]
        if r.component == "interaction":
            match = match[match.comparison.str.contains("over momentum")]
        if len(match):
            assert len(match) == 1
            for col, value in [("mean", r.gain_pct), ("lo", r.lo), ("hi", r.hi)]:
                assert abs(match.iloc[0][col] - value) < 1e-7, (r, col)
    save("TableA4_gains", gains)

    interaction = read_json("main/interaction.json")
    coef = pd.DataFrame(interaction["coef"])
    tests = coef[coef.term != "momentum_sep"].copy()
    tests["domain"] = tests.domain.map(DS)
    save("Interaction_tests", tests.rename(columns={"domain": "dataset", "H": "horizon_s"}))
    coef = coef[coef.H.isin([1.5, 3.0]) & (coef.term != "momentum_sep")].copy()
    coef["vif"] = [
        interaction["vif"][f"{r.domain}_{r.H}"][f"gap_best_{r.H}" if r.term == "gap_best" else r.term]
        for r in coef.itertuples()
    ]
    coef["max_vif"] = coef.groupby("term").vif.transform("max")
    coef["domain"] = coef.domain.map({"sc": "A-League", "bl": "DFL"})
    save("TableA5_interactions", coef.rename(columns={"domain": "dataset", "H": "horizon_s"}))


def hazard():
    results = read_json("extended/hazard.json")
    sc = results["sc_within_4.5"]
    save("Detection_sensitivity", pd.DataFrame([
        {"horizon_s": h, **sc[str(h)]["detection_check"]} for h in (1.0, 1.5, 2.0, 2.5, 3.0)
    ]))
    rows = []
    for key, label in [
        ("sc_within", "A-League (cross-validated)"),
        ("dfl_within", "DFL (leave-one-match-out)"),
        ("dfl_transfer", "DFL (transfer)"),
        ("met_within", "Metrica (leave-one-match-out)"),
        ("met_transfer", "Metrica (transfer)"),
    ]:
        for h in (1.0, 1.5, 2.0, 3.0):
            cif = results[f"{key}_4.5"][str(h)]["cif"]
            rows.append([label, h, cif["auc"]["mean"], cif["ece"]["mean"]])
    save("TableA6_hazard", pd.DataFrame(rows, columns=["setting", "horizon_s", "auc", "ece"]))


def robustness(main):
    censored = read_json("main/censoring.json")
    subsets = read_json("main/subsets.json")
    rows = []
    models = ["pi_official", "distance", "momentum"]

    def add(dataset, test, metrics):
        row = [dataset, test, 4.5, metrics["distance"]["pooled"]["n"]]
        rows.append(row + [metrics[m][k]["mean"] for m in models for k in ("auc", "ece")])

    for key, label in [("sc", "A-League"), ("dfl", "DFL")]:
        add(label, "Main", main[f"{key}_4.5"]["metrics"])
        add(label, "Arrival before release", censored[f"{key}_1.5_arrival_before_release"])
        add(label, "IPW", censored[f"{key}_1.5_ipw"])
    carrier = read_json("checks/carrier_pi.json")["4.5"]["pi_carrier"]
    add("A-League", "PI without ball term", {**main["sc_4.5"]["metrics"], "pi_official": carrier})
    add("A-League", "Detected at reception", subsets["det0_flag_4.5"])
    add("A-League", "Tracking possession rule", subsets["track_poss_4.5"])
    for key, metrics in read_json("extended/radius.json").items():
        dataset, radius = key.split("|")
        if float(radius) in (3.0, 6.0):
            row = [dataset, "Radius", float(radius), metrics["n"]]
            rows.append(row + [metrics[m][k] for m in models for k in ("auc", "ece")])
    save(
        "TableA7_robustness",
        pd.DataFrame(
            rows,
            columns=[
                "dataset",
                "analysis",
                "radius_m",
                "n",
                "pi_auc",
                "pi_ece",
                "distance_auc",
                "distance_ece",
                "momentum_auc",
                "momentum_ece",
            ],
        ),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = read_json("main/table1.json")
    calibration(metrics, read_json("extended/external.json"))
    intervals = comparison_intervals(metrics)
    intervals["comparison"] = intervals.comparison.str.replace("$-$", "-", regex=False).str.replace(
        r"\%", "%", regex=False
    )
    save("TableA1_intervals", intervals)
    gains_and_coefficients()
    hazard()
    robustness(metrics)
    params = pd.read_csv(RESULTS / "parameters/parameters.csv").rename(columns={"H": "horizon_s"})
    motion = params.model.isin(["momentum", "persistence"])
    save("TableA8_motion_parameters", params[motion].drop(columns="person_steps"))
    save("TableA9_hazard_parameters", params[~motion].drop(columns="horizon_s"))
    print("Tables written to", OUT)


if __name__ == "__main__":
    main()
