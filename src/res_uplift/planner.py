"""Test-plan calculator: how long a post-period is needed to show an expected uplift, and with which method.

For a uniform (multiplicative) effect every method here is scale-equivariant: multiplying the test unit's
post-period output by ``1 + delta`` multiplies the estimate and both interval bounds by the same factor
(``1 + bound`` -> ``(1 + bound)(1 + delta)``), because the counterfactual does not use post-period outcomes (or,
for the synthetic-control test inversion, transforms with them). The success rate for any ``delta`` can
therefore be read off the zero-effect trials, without assuming a distribution:

    power(delta, L) = share of zero-effect trials with  (1 + lo90) (1 + delta) > 1,

which reproduces the simulated success rates of the injected sizes exactly (checked in ``build``). A
variability multiplier ``v`` (the site's weekly test/control ratio scatter divided by the reference value of the
trials) scales the lower bounds. Only *trustworthy* windows count: false-success rate at zero effect <= 10 % and
90 % coverage >= 80 % (from the injected uniform effects). The required length is the shortest such window with
power >= target, interpolated log-linearly between the simulated windows; the recommended method is the
trustworthy one needing the shortest window. Partial-load and soiling effects are not multiplicative; their
simulated success rates are reported separately (``power_empirical.csv``).

The trials are not independent: those of one test unit share its control sets, and their long windows overlap
(52-week windows of trials a few months apart cover mostly the same days); with all controls a site has only
as many test/control configurations as units. ``unit_bootstrap`` therefore resamples whole test units and
recomputes false-success rate, coverage, trustworthiness, power and the required weeks in every resample; the
5-95 % ranges it reports are rough (six wind and five PV units) but do not assume independent trials.

Usage:
    planner.build(Path("data/validation"), Path("results"))
    weeks = required_weeks(cells_of_one_method, delta=0.01, target=0.9)
"""
from __future__ import annotations

import json
import logging
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from res_uplift.validation import with_zero

log = logging.getLogger(__name__)
MAX_FSR, MIN_COVER = 0.10, 0.80
KEYS = ["tech", "method", "n_controls", "weeks"]
DELTAS, TARGETS = (0.01, 0.02, 0.03, 0.05), (0.8, 0.9)
N_BOOT = 2000


def cells(trials: pd.DataFrame) -> pd.DataFrame:
    """Per (tech, method, controls, window): zero-effect lower bounds, false-success rate, coverage, noise."""
    d = trials[np.isfinite(trials["effect"])]
    zero = d[d["kind"].eq("none")]
    uni = d[d["kind"].isin(["none", "uniform"])]
    sides = uni.assign(c=(uni["lo90"] <= uni["true"]) & (uni["true"] <= uni["hi90"]),
                       above=uni["lo90"] > uni["true"], below=uni["hi90"] < uni["true"]).groupby(KEYS)
    cover, above, below = sides["c"].mean(), sides["above"].mean(), sides["below"].mean()
    out = []
    for key, g in zero.groupby(KEYS):
        # an infinite lower bound never succeeds, and neither does -100 %
        lo = np.sort(np.clip(g["lo90"].to_numpy(), -1.0, None))
        out.append({**dict(zip(KEYS, key)), "fsr": float((lo > 0).mean()), "cover90": float(cover.get(key, np.nan)),
                    # one-sided misses of the 90 % interval, nominal 5 % each; "above" is the side of false claims
                    "miss_above": float(above.get(key, np.nan)), "miss_below": float(below.get(key, np.nan)),
                    "noise_ref": float(g["noise_pct"].median()), "n": len(lo), "lo": lo})
    return pd.DataFrame(out)


def power(cell, delta: float, v: float = 1.0) -> float:
    lo = np.asarray(cell["lo"], dtype=float) * v
    return float(np.mean((1 + lo) * (1 + delta) > 1)) if len(lo) else np.nan


def trustworthy(cell, min_cover: float = MIN_COVER) -> bool:
    return cell["fsr"] <= MAX_FSR and cell["cover90"] >= min_cover


def required_weeks(cs: pd.DataFrame, delta: float, target: float = 0.9, v: float = 1.0,
                   trustworthy_only: bool = True, min_cover: float = MIN_COVER) -> float:
    """Shortest window (weeks) with power >= target for the cells of one (tech, method, n_controls)."""
    cs = cs.sort_values("weeks")
    if trustworthy_only:
        cs = cs[[trustworthy(r, min_cover) for _, r in cs.iterrows()]]
    if cs.empty:
        return np.inf
    p = np.array([power(r, delta, v) for _, r in cs.iterrows()])
    return first_reaching(cs["weeks"].to_numpy(float), p, target)


def first_reaching(w: np.ndarray, p: np.ndarray, target: float) -> float:
    """First window with power >= target, interpolated log-linearly from the previous window (inf if none)."""
    above = np.flatnonzero(p >= target)
    if len(above) == 0:
        return np.inf
    k = above[0]
    if k == 0 or p[k] <= p[k - 1]:
        return float(w[k])
    f = (target - p[k - 1]) / (p[k] - p[k - 1])
    return float(np.exp(np.log(w[k - 1]) + f * (np.log(w[k]) - np.log(w[k - 1]))))


def recommend(cs: pd.DataFrame, tech: str, n_controls: int, delta: float, target: float = 0.9,
              v: float = 1.0) -> tuple[str | None, dict]:
    """Method needing the shortest trustworthy window, and the required weeks of every method."""
    g = cs[(cs["tech"] == tech) & (cs["n_controls"] == n_controls)]
    need = {m: required_weeks(gm, delta, target, v) for m, gm in g.groupby("method")}
    finite = {m: w for m, w in need.items() if np.isfinite(w) and m != "naive"}
    return (min(finite, key=finite.get) if finite else None), need


def empirical_power(trials: pd.DataFrame) -> pd.DataFrame:
    """Share of successes (lower 90 % bound > 0) and mean true effect per cell and injected size.

    Trials without a single valid day in the window (no estimate) are left out, as in ``cells``.
    """
    d = with_zero(trials[np.isfinite(trials["effect"])])
    d = d.assign(success=d["lo90"] > 0)
    g = d.groupby(["tech", "kind", "method", "n_controls", "weeks", "size"])
    return g.agg(success=("success", "mean"), true_mean=("true", "mean"), n=("success", "size")).reset_index()


def _tally(g: pd.DataFrame, values: np.ndarray, ui: dict, wi: dict) -> np.ndarray:
    """Unit x window sums of a per-row quantity."""
    out = np.zeros((len(ui), len(wi)))
    np.add.at(out, (g["test"].map(ui).to_numpy(), g["weeks"].map(wi).to_numpy()), values)
    return out


def unit_bootstrap(trials: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster bootstrap over test units: all trials of a unit are resampled together.

    Returns (cells, weeks): per cell the 5 and 95 % percentiles of false-success rate, 90 % coverage and power for
    +2 %, and the share of resamples in which the cell is trustworthy; per (tech, method, n_controls, delta,
    target) the 5/50/95 % percentiles of the required weeks (inf: not reached with trustworthy intervals), the
    share of resamples that reach the target at all, and the 5/95 % percentiles of power in the longest window.
    """
    d = trials[np.isfinite(trials["effect"])]
    zero = d[d["kind"].eq("none")]
    uni = d[d["kind"].isin(["none", "uniform"])]
    uni = uni.assign(c=(uni["lo90"] <= uni["true"]) & (uni["true"] <= uni["hi90"]))
    rng = np.random.default_rng(seed)
    cell_rows, week_rows = [], []
    for (tech, method, n_ctrl), gz in zero.groupby(["tech", "method", "n_controls"]):
        weeks = np.array(sorted(gz["weeks"].unique()))
        gu = uni[(uni["tech"] == tech) & (uni["method"] == method) & (uni["n_controls"] == n_ctrl)
                 & uni["weeks"].isin(weeks)]
        units = sorted(set(gz["test"]) | set(gu["test"]))
        ui, wi = {u: i for i, u in enumerate(units)}, {w: k for k, w in enumerate(weeks)}
        tally = partial(_tally, ui=ui, wi=wi)
        lo = np.clip(gz["lo90"].to_numpy(), -1.0, None)
        n_zero, n_succ = tally(gz, np.ones(len(lo))), tally(gz, (lo > 0).astype(float))
        n_cov, n_uni = tally(gu, gu["c"].to_numpy(float)), tally(gu, np.ones(len(gu)))
        n_pow = {dl: tally(gz, ((1 + lo) * (1 + dl) > 1).astype(float)) for dl in DELTAS}
        counts = rng.multinomial(len(units), np.full(len(units), 1 / len(units)), size=n_boot).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            nz = counts @ n_zero
            fsr, cov = counts @ n_succ / nz, counts @ n_cov / (counts @ n_uni)
            pw = {dl: counts @ n_pow[dl] / nz for dl in DELTAS}
        ok = (fsr <= MAX_FSR) & (cov >= MIN_COVER)
        for k, w in enumerate(weeks):
            q = {name: np.nanquantile(x[:, k], [0.05, 0.95]) for name, x in
                 (("fsr", fsr), ("cover90", cov), ("power2", pw[0.02]))}
            cell_rows.append({"tech": tech, "method": method, "n_controls": n_ctrl, "weeks": w,
                              **{f"{name}_{p}": float(v[i]) for name, v in q.items()
                                 for i, p in enumerate(("p05", "p95"))},
                              "trust_share": float(ok[:, k].mean())})
        wf = weeks.astype(float)
        for dl in DELTAS:
            for tg in TARGETS:
                req = np.array([first_reaching(wf[ok[b]], pw[dl][b, ok[b]], tg) for b in range(n_boot)])
                p05, p50, p95 = np.quantile(req, [0.05, 0.5, 0.95], method="inverted_cdf")
                last = np.nanquantile(pw[dl][:, -1], [0.05, 0.95])
                week_rows.append({"tech": tech, "method": method, "n_controls": n_ctrl, "delta": dl, "target": tg,
                                  "weeks_p05": p05, "weeks_median": p50, "weeks_p95": p95,
                                  "reached_share": float(np.isfinite(req).mean()),
                                  "power_last_p05": last[0], "power_last_p95": last[1]})
    return pd.DataFrame(cell_rows), pd.DataFrame(week_rows)


def weeks_table(cs: pd.DataFrame, boot: pd.DataFrame | None = None) -> pd.DataFrame:
    """Required weeks per (tech, method, controls, effect, target power); with cluster-bootstrap ranges if given.

    ``weeks_cover85`` repeats the calculation with a stricter trust rule (90 % coverage at least 85 %).
    """
    rows = []
    for key, g in cs.groupby(["tech", "method", "n_controls"]):
        last = g.sort_values("weeks").iloc[-1]
        for d in DELTAS:
            for t in TARGETS:
                rows.append({**dict(zip(["tech", "method", "n_controls"], key)), "delta": d, "target": t,
                             "weeks": required_weeks(g, d, t), "weeks_cover85": required_weeks(g, d, t, min_cover=0.85),
                             "last_weeks": last["weeks"], "power_last": power(last, d)})
    out = pd.DataFrame(rows)
    if boot is not None and len(boot):
        out = out.merge(boot, on=["tech", "method", "n_controls", "delta", "target"], how="left")
    return out


def build(validation_dir: Path, results_dir: Path) -> None:
    parts = [pd.read_parquet(p) for p in sorted(Path(validation_dir).glob("trials_*.parquet"))]
    if not parts:
        raise FileNotFoundError(f"no trial results in {validation_dir}; run 'validate' first")
    trials = pd.concat(parts, ignore_index=True)
    cs = cells(trials)
    boot_cells, boot_weeks = unit_bootstrap(trials)
    results_dir.mkdir(parents=True, exist_ok=True)
    cs.drop(columns="lo").merge(boot_cells, on=KEYS, how="left").to_csv(results_dir / "plan_cells.csv", index=False,
                                                                       float_format="%.5g")
    with open(results_dir / "plan_bounds.json", "w", encoding="utf-8") as fh:
        json.dump([{**{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items() if k != "lo"},
                    "lo": np.round(r["lo"], 5).tolist()} for r in cs.to_dict("records")], fh)
    emp = empirical_power(trials)
    emp.to_csv(results_dir / "power_empirical.csv", index=False, float_format="%.5g")
    weeks_table(cs, boot_weeks).to_csv(results_dir / "weeks_needed.csv", index=False, float_format="%.4g")
    # check: the equivariance argument reproduces the simulated success rates of the uniform effects
    chk = emp[(emp["kind"] == "uniform") & (emp["size"] > 0)].merge(cs, on=KEYS)
    pred = np.array([power(r, r["size"]) for _, r in chk.iterrows()])
    log.info("placebo-based power vs simulated success (uniform effects): max |difference| %.3f",
             float(np.max(np.abs(pred - chk["success"].to_numpy()))) if len(chk) else np.nan)
