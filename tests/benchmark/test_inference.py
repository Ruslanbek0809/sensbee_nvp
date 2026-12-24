# The equal-weighted cosine (EWC) inference on paired per-origin losses, against an explicit textbook calculation.
import math

import numpy as np
import pandas as pd
import pytest

from benchmark.inference import _critical_value, _two_sided_tail, ewc, verdict

stats = pytest.importorskip("scipy.stats")


# Losses of two models at 6-hour origins, with the given grid positions kept.
def losses(values: np.ndarray, keep: list[int] | None = None) -> tuple[pd.Series, pd.Series]:
    origins = pd.date_range("2026-08-06", periods=len(values), freq="6h")
    a = pd.Series(1. + values, index=origins)
    b = pd.Series(1., index=origins)
    return (a, b) if keep is None else (a.iloc[keep], b.iloc[keep])


# Loop over cosines and calendar slots. A missing origin keeps its slot and contributes nothing.
def test_ewc_matches_the_explicit_sum_with_gaps() -> None:
    values = np.sin(np.arange(80) / 5) / 10 + np.arange(80) % 3 / 50 + .02
    keep = [i for i in range(80) if not 20 <= i < 37 and i != 60]
    result = ewc(*losses(values, keep))
    n, slots = len(keep), 80
    mean = sum(values[i] for i in keep) / n
    terms = int(0.4 * slots ** (2 / 3))
    long_run = 0.
    for j in range(1, terms + 1):
        projection = sum(math.sqrt(2 / slots) * math.cos(math.pi * j * (i + .5) / slots) * (values[i] - mean)
                         for i in keep)
        long_run += projection ** 2 / terms
    error = math.sqrt(long_run * slots) / n
    assert terms == 7 and result["terms"] == terms and result["note"] == ""
    assert result["mean"] == pytest.approx(mean)
    assert result["statistic"] == pytest.approx(mean / error)
    assert result["pvalue"] == pytest.approx(2 * stats.t.sf(abs(mean / error), terms))
    margin = stats.t.ppf(.975, terms) * error
    assert (result["low"], result["high"]) == pytest.approx((mean - margin, mean + margin))


# Relative accuracy over the terms a report can have, down to p-values far below any Holm threshold.
@pytest.mark.parametrize("df", [1, 4, 5, 7, 14, 21, 40])
def test_student_t_matches_scipy(df: int) -> None:
    for x in (0., .3, 1., 2.5, 8., 40., 300.):
        assert _two_sided_tail(-x, df) == pytest.approx(2 * stats.t.sf(x, df), rel=1e-10, abs=0)
    for level in (.5, .95, .999):
        assert _critical_value(level, df) == pytest.approx(stats.t.ppf((1 + level) / 2, df), rel=1e-10)


# The verdict and the interval come from one estimate, so they can never disagree. Row order is irrelevant.
def test_ewc_interval_agrees_with_the_test() -> None:
    noise = np.random.default_rng(3).normal(size=(40, 100))
    outcomes = set()
    for row in noise:
        a, b = losses(row + .12)
        result = ewc(a, b)
        assert (result["pvalue"] < .05) == (result["low"] > 0 or result["high"] < 0)
        assert ewc(a.sample(frac=1, random_state=1), b) == result
        swapped = ewc(b, a)
        assert swapped["pvalue"] == result["pvalue"] and swapped["low"] == -result["high"]
        outcomes.add(result["pvalue"] < .05)
    assert outcomes == {True, False}


# Equal models with day-to-day dependence. The former lag rule calls far more of these differences real.
def test_ewc_gives_fewer_false_alarms_than_the_former_rule() -> None:
    pytest.importorskip("statsmodels")
    from benchmark.report import _dm_row
    rng, old, new, samples = np.random.default_rng(5), 0, 0, 400
    for _ in range(samples):
        days = rng.normal(size=86)
        for i in range(1, len(days)):
            days[i] += .45 * days[i - 1]
        a, b = losses(np.repeat(days[30:], 4) + rng.normal(size=224))
        old += _dm_row(a, b, {})["pvalue"] < .05
        new += ewc(a, b)["pvalue"] < .05
    assert new / samples < .12 and old - new > .03 * samples


# Every unusable input names its reason and gives neither a p-value nor limits.
@pytest.mark.parametrize("case, note", [
    ("identical", "identical losses"), ("offset", "constant difference"), ("failed", "missing losses"),
    ("unpaired", "unpaired origins"), ("short", "shorter than 14 days"), ("sparse", "too few origins")])
def test_ewc_withholds_a_verdict(case: str, note: str) -> None:
    a, b = losses(np.sin(np.arange(80)))
    if case == "identical":
        a = b.copy()
    elif case == "offset":
        b = pd.Series(np.linspace(.1, 3, 80), index=b.index)
        a = b + .1
    elif case == "failed":
        a.iloc[4] = np.nan
    elif case == "unpaired":
        b = b.iloc[1:]
    elif case == "short":
        a, b = a.iloc[:52], b.iloc[:52]
    elif case == "sparse":
        a, b = a.iloc[::13], b.iloc[::13]
    result = ewc(a, b)
    assert result["note"] == note
    assert np.isnan([result["pvalue"], result["low"], result["high"], result["statistic"]]).all()


# Thirteen and a half days can touch fourteen Berlin dates. Dates count, as in the protocol.
def test_ewc_counts_berlin_dates() -> None:
    a, b = losses(np.sin(np.arange(80)))
    assert ewc(a.iloc[3:56], b.iloc[3:56])["note"] == "" and ewc(a.iloc[:52], b.iloc[:52])["note"]
    with pytest.raises(ValueError, match="6-HOUR"):
        ewc(a.set_axis(a.index + pd.Timedelta("1h") * (np.arange(80) % 2)), b.set_axis(
            b.index + pd.Timedelta("1h") * (np.arange(80) % 2)))


def test_verdict_uses_direction_and_keeps_missing_evidence_apart() -> None:
    assert verdict(True, -.1, True) == "robust favorable" and verdict(True, .1, True) == "robust contrary"
    assert verdict(False, -.1, True) == "inconclusive"
    assert verdict(False, -.1, False) == "incomplete" and verdict(True, np.nan, True) == "incomplete"


# A zero mean with nonconstant losses must yield a valid probability even under the strict seasonal check.
def test_zero_mean_tail_is_a_probability():
    result = ewc(*losses(np.repeat([-1., 1.], 30)))
    assert result["statistic"] == 0 and result["pvalue"] == 1.


# At 1000 slots the fortieth cosine belongs in the variance.
def test_includes_the_last_cosine_at_an_exact_boundary():
    i = np.arange(1000)
    values = .05 + .3 * np.cos(40 * np.pi * (i + .5) / 1000)
    result = ewc(*losses(values))
    assert result["terms"] == 40
    assert result["statistic"] == pytest.approx(.05 * math.sqrt(80) / .3)
