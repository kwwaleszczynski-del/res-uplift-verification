"""Numbers quoted in the README that are not read directly off the summary tables.

Every number in the README comes from a table in ``results/`` or from ``results/key_numbers.json``, which this
module writes from the trial results, the case studies and the PV fleet:

* PV roof drift: monthly share of each roof in the five-roof energy (records where all roofs are valid), its
  seasonal profile and its change between the same months of 2017 and 2018 (``pv_roof_drift.csv``);
* the loss of PV inverter D1 before it failed, against the other roofs and against its sibling D2;
* partial-load effects: realised energy effect of a nominal +3 % and the largest bias;
* soiling then wash: estimate, truth and coverage per method and window (``soiling_wash.csv``);
* wake spillover: correlation of the added bias with the wake exposure, its size, the days the sector filter
  removes and the interval-width price;
* the GBM interval half-width by window (it stops shrinking at the calibration cap);
* case-study ranges and the number of placebo trials behind each grey band;
* the fresh-seed holdout check of the wind validation (``holdout_check.csv``), if it was run.

Usage:
    facts.build(Path("data"), Path("results"))
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from res_uplift.validation import summarise, with_zero

log = logging.getLogger(__name__)
PV_TZ = "Etc/GMT+8"
PRECISE = ["ml", "binned"]
NO_CHANGE = ["T6-2021", "T3-2020", "T1-2021", "T5-2021"]


def pv_roof_drift(fleet) -> pd.DataFrame:
    """Monthly share of each roof in the total energy of all roofs, relative to the roof's mean share."""
    ok = fleet.valid.all(axis=1)
    e = pd.DataFrame(fleet.power[ok], columns=fleet.units, index=fleet.time[ok].tz_convert(PV_TZ))
    month = e.resample("MS")
    e, n = month.sum(), month.size()
    e = e[n > 200]  # months with at least about two full days of joint-valid records
    share = e.div(e.sum(axis=1), axis=0)
    rel = share / share.mean() - 1
    rows = []
    for u in fleet.units:
        seasonal = rel[u].groupby(rel.index.month).mean()
        by_year = {y: rel[u][rel.index.year == y].set_axis(rel.index.month[rel.index.year == y]) for y in (2017, 2018)}
        yoy = ((1 + by_year[2018]) / (1 + by_year[2017]) - 1).dropna()
        for m in range(1, 13):
            rows.append({"unit": u, "month": m, "seasonal": seasonal.get(m, np.nan),
                         "yoy_2017_2018": yoy.get(m, np.nan)})
    return pd.DataFrame(rows)


def d1_before_failure(fleet, start: str = "2017-10-17", days: int = 14) -> dict:
    """Energy ratio of inverter D1 to the other roofs (and to D2) in the last days before its failure, relative
    to the rest of the pre-year."""
    from res_uplift.core import build_panel

    t0 = pd.Timestamp(start).tz_localize(PV_TZ).tz_convert("UTC")
    controls = [u for u in fleet.units if u != "D1"]
    p = build_panel(fleet, "D1", controls, (t0 - pd.Timedelta(days=365), t0), (t0, t0 + pd.Timedelta(days=1)))
    pre = ~p.post
    out = {}
    for name, x in (("others", p.X.sum(axis=1)), ("d2", p.X[:, controls.index("D2")])):
        for n in (days, 30):
            last, base = pre & (p.day >= -n), pre & (p.day < -n)
            out[f"d1_last{n}d_vs_{name}"] = (p.y[last].sum() / x[last].sum()) / (p.y[base].sum() / x[base].sum()) - 1
    return out


def partial_load(summary: pd.DataFrame, n_controls: int) -> dict:
    s = summary[(summary["kind"] == "partial_load") & (summary["n_controls"] == n_controls)]
    s3 = s[np.isclose(s["size"], 0.03)]
    bias = s[s["size"] > 0].groupby("method")["bias"].agg(lambda b: b.abs().max())
    return {"partial_load_3pct_energy_min": s3["true_mean"].min(),
            "partial_load_3pct_energy_max": s3["true_mean"].max(),
            "partial_load_3pct_energy_13wk": s3[s3["weeks"] == 13]["true_mean"].iloc[0],
            **{f"partial_load_max_abs_bias_{m}": float(bias[m]) for m in bias.index}}


def soiling(summary: pd.DataFrame, n_controls: int) -> pd.DataFrame:
    """Effect-size-weighted estimate, truth and coverage of the wash gain (sizes 0.5-5 % pooled)."""
    s = summary[(summary["kind"] == "soiling_wash") & (summary["n_controls"] == n_controls) & (summary["size"] > 0)]

    def pooled(x):
        w = x["n"]
        return pd.Series({"estimate": np.average(x["true_mean"] + x["bias"], weights=w),
                          "true": np.average(x["true_mean"], weights=w),
                          "cover90": np.average(x["cover90"], weights=w)})

    return s.groupby(["method", "weeks"]).apply(pooled, include_groups=False).reset_index()


def spillover(spill: pd.DataFrame, weeks: int = 26) -> dict:
    """Paired spillover bias against wake exposure (single controls, the two precise methods), its size, the
    days removed by the IEC sector filter and the width price of the filter."""
    from res_uplift.validation import spill_summary

    key = ["trial", "controls", "method", "weeks", "size"]
    d = spill[spill["size"] > 0]
    a = d[d["variant"] == "all_records|no_spill"].set_index(key)
    b = d[d["variant"] == "all_records|spill"].set_index(key)
    f = d[d["variant"] == "sector_filter|no_spill"].set_index(key)
    x = pd.DataFrame({"added": (b["effect"] - a["effect"]) / a["true"], "exposure": a["wake_exposure"],
                      "J": a["n_controls"], "post_lost": 1 - f["n_post_days"] / a["n_post_days"],
                      "pre_lost": 1 - f["n_pre_days"] / a["n_pre_days"]}).reset_index()
    single = x[(x["J"] == 1) & (x["weeks"] == weeks) & x["method"].isin(PRECISE)]
    g = single.groupby(["trial", "controls"]).agg(e=("exposure", "mean"), a=("added", "median"))
    all5 = x[(x["J"] == x["J"].max()) & (x["weeks"] == weeks)]
    summ = spill_summary(spill)
    summ = summ[summ["weeks"] == weeks]
    j_max = summ["n_controls"].max()
    return {"spill_weeks": weeks, "spill_corr_single": float(np.corrcoef(g["e"], g["a"])[0, 1]),
            "spill_single_mean": float(g["a"].mean()), "spill_single_max": float(g["a"].max()),
            "spill_single_max_exposure": float(g["e"][g["a"].idxmax()]),
            "spill_all_min": float(summ[summ["n_controls"] == j_max]["added_bias"].min()),
            "spill_all_max": float(summ[summ["n_controls"] == j_max]["added_bias"].max()),
            "spill_filter_post_days_lost": float(all5["post_lost"].median()),
            "spill_filter_pre_days_lost": float(all5["pre_lost"].median()),
            **{f"spill_width_ratio_all_{m}": float(summ[(summ["n_controls"] == j_max)
                                                       & (summ["method"] == m)]["width_ratio"].iloc[0])
               for m in PRECISE}}


def gbm_width(summary: pd.DataFrame, n_controls: int) -> dict:
    s = summary[(summary["kind"] == "uniform") & (summary["n_controls"] == n_controls) & (summary["method"] == "ml")
                & (summary["size"] == 0)]
    return {f"ml_half90_{int(w)}wk": float(h) for w, h in zip(s["weeks"], s["half90_median"])}


def case_numbers(cases: pd.DataFrame) -> dict:
    last = cases[cases.groupby("case")["weeks"].transform("max") == cases["weeks"]]
    nc = last[last["case"].isin(NO_CHANGE)]
    ml, bins, naive = (nc[nc["method"] == m] for m in ("ml", "binned", "naive"))
    return {"cases_ml_effect_min": ml["effect"].min(), "cases_ml_effect_max": ml["effect"].max(),
            "cases_ml_lo90_min": ml["lo90"].min(), "cases_ml_lo90_max": ml["lo90"].max(),
            "cases_binned_lo90_min": bins["lo90"].min(), "cases_binned_lo90_max": bins["lo90"].max(),
            "cases_naive_min": naive["effect"].min(), "cases_naive_max": naive["effect"].max(),
            "placebo_n_min": int(last["placebo_n"].min()), "placebo_n_max": int(last["placebo_n"].max())}


def pooled_uniform(trials: pd.DataFrame, n_controls: int) -> pd.DataFrame:
    """Bias, RMSE and coverage with injected uniform effects of 0-5 % pooled, false-success rate at zero."""
    d = with_zero(trials)
    d = d[(d["kind"] == "uniform") & (d["n_controls"] == n_controls)]
    s = summarise(d, by=("tech", "method", "weeks"))
    fsr = summarise(d[d["size"] == 0], by=("tech", "method", "weeks"))[["method", "weeks", "success"]]
    return s.merge(fsr.rename(columns={"success": "fsr"}), on=["method", "weeks"])


def holdout_check(validation_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Primary trials against a fresh draw of trials (other dates and control sets, same data), all controls:
    metrics per method and window, and the required weeks per method."""
    from res_uplift import planner

    metrics, weeks = [], []
    for path in sorted(Path(validation_dir).glob("holdout_*_seed*.parquet")):
        tech = path.stem.split("_")[1]
        primary = pd.read_parquet(Path(validation_dir) / f"trials_{tech}.parquet")
        for run, trials in (("primary", primary), (path.stem.split("_")[-1], pd.read_parquet(path))):
            j = int(trials["n_controls"].max())
            metrics.append(pooled_uniform(trials, j).assign(run=run, n_controls=j))
            cs = planner.cells(trials)
            cs = cs[(cs["tech"] == tech) & (cs["n_controls"] == j)]
            weeks += [{"tech": tech, "run": run, "n_controls": j, "method": m, "delta": d, "target": t,
                       "weeks": planner.required_weeks(g, d, t)}
                      for m, g in cs.groupby("method") for d in planner.DELTAS for t in planner.TARGETS]
    return (pd.concat(metrics, ignore_index=True), pd.DataFrame(weeks)) if metrics else None


def _weeks(w: float) -> str:
    return ">52" if not np.isfinite(w) else f"{w:.0f}"


def weeks_markdown(wk: pd.DataFrame, labels: dict) -> str:
    """README table: required weeks at all controls, full sample with the 5-95 % range of the unit bootstrap;
    where the target is not reached, the power at the longest window with its range."""
    cols = [(0.01, 0.9), (0.02, 0.8), (0.02, 0.9), (0.03, 0.9), (0.05, 0.9)]
    head = "| Site, controls | Method | " + " | ".join(f"+{d:.0%} at {t:.0%}" for d, t in cols) + " |"
    lines = [head.replace("%", " %"), "|---|---|" + "---|" * len(cols)]
    for tech, site in (("wind", "Wind"), ("pv", "PV")):
        t = wk[wk["tech"] == tech]
        if t.empty:
            continue
        j = int(t["n_controls"].max())
        for m in ("ml", "binned", "synth", "bsts", "did"):
            cells = []
            for d, tg in cols:
                r = t[(t["n_controls"] == j) & (t["method"] == m) & np.isclose(t["delta"], d)
                      & np.isclose(t["target"], tg)].iloc[0]
                if np.isfinite(r["weeks"]):
                    lo, hi = _weeks(r["weeks_p05"]), _weeks(r["weeks_p95"])
                    cells.append(_weeks(r["weeks"]) + ("" if lo == hi == _weeks(r["weeks"]) else f" ({lo} to {hi})"))
                else:
                    p, lo, hi = (f"{100 * r[k]:.0f}" for k in ("power_last", "power_last_p05", "power_last_p95"))
                    cells.append(f"- ({p} %)" if lo == hi == p else f"- ({p} %; {lo}-{hi})")
            lines.append(f"| {site}, {j} | {labels[m]} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def build(data_dir: Path, results_dir: Path) -> dict:
    from res_uplift.data import get_fleet

    data_dir, results_dir = Path(data_dir), Path(results_dir)
    out: dict = {}
    wind_path, pv_path = results_dir / "validation_wind.csv", results_dir / "validation_pv.csv"
    if wind_path.exists():
        wind = pd.read_csv(wind_path)
        j = int(wind["n_controls"].max())
        out |= partial_load(wind, j) | gbm_width(wind, j)
    if pv_path.exists():
        pv = pd.read_csv(pv_path)
        soiling(pv, int(pv["n_controls"].max())).to_csv(results_dir / "soiling_wash.csv", index=False,
                                                         float_format="%.5g")
    trials_path = data_dir / "validation" / "trials_wind.parquet"
    if trials_path.exists():  # GBM calibration cap: a quarter of the valid pre-period days
        t = pd.read_parquet(trials_path, columns=["method", "n_controls", "n_pre_days"])
        pre = t[(t["method"] == "ml") & (t["n_controls"] == t["n_controls"].max())]["n_pre_days"]
        out |= {"wind_pre_days_median": float(pre.median()), "ml_cap_days_median": float((pre // 4).median())}
    spill_path = data_dir / "validation" / "spillover_wind.parquet"
    if spill_path.exists():
        out |= spillover(pd.read_parquet(spill_path))
    if (results_dir / "case_studies.csv").exists():
        out |= case_numbers(pd.read_csv(results_dir / "case_studies.csv"))
    hold = holdout_check(data_dir / "validation")
    if hold is not None:
        hold[0].to_csv(results_dir / "holdout_check.csv", index=False, float_format="%.5g")
        hold[1].to_csv(results_dir / "holdout_weeks.csv", index=False, float_format="%.4g")
    if (results_dir / "weeks_needed.csv").exists():
        from res_uplift.report import SHORT

        md = weeks_markdown(pd.read_csv(results_dir / "weeks_needed.csv"), SHORT)
        (results_dir / "weeks_needed.md").write_text(md, encoding="utf-8")
    try:
        fleet = get_fleet("pv", data_dir)
    except FileNotFoundError:
        log.warning("no PV data, skipping the roof drift and inverter D1 numbers")
    else:
        drift = pv_roof_drift(fleet)
        drift.to_csv(results_dir / "pv_roof_drift.csv", index=False, float_format="%.5g")
        out |= {"pv_seasonal_max_abs": drift["seasonal"].abs().max(),
                "pv_seasonal_peak_to_peak_max": drift.groupby("unit")["seasonal"].agg(np.ptp).max(),
                "pv_yoy_2017_2018_max_abs": drift["yoy_2017_2018"].abs().max()}
        out |= d1_before_failure(fleet)
    out = {k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}
    (results_dir / "key_numbers.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out
