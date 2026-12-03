"""The README quotes the committed results, not hand-copied numbers."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from res_uplift import facts
from res_uplift.report import SHORT

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


@pytest.mark.skipif(not (RESULTS / "weeks_needed.csv").exists(), reason="no committed results")
def test_weeks_table_in_readme_is_the_generated_one():
    md = facts.weeks_markdown(pd.read_csv(RESULTS / "weeks_needed.csv"), SHORT)
    assert md == (RESULTS / "weeks_needed.md").read_text(encoding="utf-8")
    assert md.strip() in (ROOT / "README.md").read_text(encoding="utf-8")


@pytest.mark.skipif(not (RESULTS / "key_numbers.json").exists(), reason="no committed results")
def test_key_numbers_quoted_in_readme():
    k = json.loads((RESULTS / "key_numbers.json").read_text(encoding="utf-8"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    quoted = [f"{100 * k['ml_half90_52wk']:.2f} %", f"correlation {k['spill_corr_single']:.2f}",
              f"at most {100 * k['spill_single_max']:.1f} %", f"{100 * abs(k['d1_last14d_vs_others']):.0f} % less",
              f"{100 * k['spill_filter_post_days_lost']:.0f} % of the post-period",
              f"{k['placebo_n_max']} trials per turbine and {k['placebo_n_min']}-"]
    missing = [q for q in quoted if q not in readme]
    assert not missing, missing


def test_weeks_markdown_formats_reached_and_missed_targets():
    rows = []
    for tech, j in (("wind", 5), ("pv", 4)):
        for m in ("ml", "binned", "synth", "bsts", "did"):
            for d in (0.01, 0.02, 0.03, 0.05):
                for t in (0.8, 0.9):
                    reached = d >= 0.03
                    rows.append({"tech": tech, "method": m, "n_controls": j, "delta": d, "target": t,
                                 "weeks": 9.0 if reached else np.inf, "weeks_p05": 6.0, "weeks_p95": np.inf,
                                 "power_last": 0.81, "power_last_p05": 0.71, "power_last_p95": 0.92})
    md = facts.weeks_markdown(pd.DataFrame(rows), SHORT)
    assert "| Wind, 5 | GBM + conformal | - (81 %; 71-92) |" in md and "9 (6 to >52)" in md
    assert md.count("\n") == 2 + 10
