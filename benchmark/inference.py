# Inference on the paired per-origin losses of two models.
#
# 24-hour forecasts issued every 6 hours overlap, and weather or visitor errors also last for days. So neighbouring
# loss differences are dependent, and a plain standard error is too small.
# ewc() estimates the long-run variance with the equal-weighted cosine estimator of Lazarus, Lewis, Stock and Watson
# (2018), "HAR Inference: Recommendations for Practice", JBES 36(4), equations 4 and 10:
# - the differences are projected on the first floor(0.4 * T^(2/3)) type II cosines of the calendar grid;
# - the mean squared projection is the long-run variance;
# - the t statistic has as many degrees of freedom as there are cosines.
# T counts every 6-hour slot from the first to the last origin. A slot without an origin has weight 0, so a gap keeps
# its length. The p-value and the interval come from the same estimate and need no random draws.
#
# This is the primary inference of the protocol entry of 2026-12-23. The Diebold-Mariano columns with two lag settings
# and the block bootstrap (benchmark/report.py) are sensitivity checks.

import math

import numpy as np
import pandas as pd

from benchmark.tasks import ORIGIN_FREQ

EWC_SCALE = 0.4       # cosines = floor(EWC_SCALE * T^(2/3))
EWC_LEVEL = 0.95
MIN_DATES = 14        # Berlin dates from the first to the last origin, both included
EQUIVALENCE_MARGIN = 0.02  # MASE
BERLIN = "Europe/Berlin"
NODES, WEIGHTS = np.polynomial.legendre.leggauss(100)  # for _two_sided_tail


# True if one common difference explains every pair. A fixed offset can differ by a few last bits after subtraction,
# so each pair gets its roundoff interval, from the original loss scales.
def constant_difference(a: np.ndarray, b: np.ndarray) -> bool:
    diff = a - b
    error = np.finfo(float).eps * (np.abs(a) + np.abs(b))
    return bool(np.max(diff - error) <= np.min(diff + error))


# Why the paired losses can't support a verdict, or "" if they can.
def _problem(a: pd.Series, b: pd.Series) -> str:
    if len(a) != len(b) or set(a.index) != set(b.index):
        return "unpaired origins"
    b = b.loc[a.index]
    if not len(a) or not np.isfinite([a.to_numpy(float), b.to_numpy(float)]).all():
        return "missing losses"
    if np.allclose(a, b):
        return "identical losses"
    if constant_difference(a.to_numpy(float), b.to_numpy(float)):
        return "constant difference"
    dates = pd.DatetimeIndex(a.index).tz_localize("UTC").tz_convert(BERLIN).tz_localize(None).normalize()
    if (dates.max() - dates.min()).days + 1 < MIN_DATES:
        return f"shorter than {MIN_DATES} days"
    return ""


# P(|t| > x) for Student's t with df degrees of freedom. With x = sqrt(df) / tan(angle) the tail is an integral of
# sin^(df - 1) over [0, angle]: smooth and positive, so Gauss-Legendre stays exact also for tiny p-values.
# NumPy only, because the service environment has no SciPy; tests/benchmark/test_inference.py compares the two.
def _two_sided_tail(x: float, df: int) -> float:
    angle = math.atan2(math.sqrt(df), abs(x))
    integral = angle / 2 * float(WEIGHTS @ np.sin(angle / 2 * (NODES + 1)) ** (df - 1))
    tail = 2 * integral * math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(math.pi)
    return 1.0 if x == 0 else min(tail, 1.0)


# The x with P(|t| > x) = 1 - level, by bisection on the decreasing tail.
def _critical_value(level: float, df: int) -> float:
    low, high = 0.0, 1.0
    while _two_sided_tail(high, df) > 1 - level:
        high *= 2
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if _two_sided_tail(middle, df) > 1 - level else (low, middle)
    return (low + high) / 2


# Two-sided EWC test of mean(a - b) = 0 and its interval, for losses indexed by origin (naive UTC).
# Returns mean, statistic, pvalue, terms, low, high and a note. A note means no verdict: all but the mean are NaN.
def ewc(a: pd.Series, b: pd.Series) -> dict:
    note = _problem(a, b)
    paired = note != "unpaired origins"
    empty = dict(mean=float((a - b.loc[a.index]).mean(skipna=False)) if paired and len(a) else np.nan,
                 statistic=np.nan, pvalue=np.nan, terms=np.nan, low=np.nan, high=np.nan, note=note)
    if note:
        return empty
    diff = (a - b.loc[a.index]).sort_index()
    offset = (diff.index - diff.index[0]) / pd.Timedelta(ORIGIN_FREQ)
    if (offset != np.round(offset)).any() or not diff.index.is_unique:
        raise ValueError("ORIGINS ARE NOT ON ONE 6-HOUR GRID")
    slots = int(offset[-1]) + 1
    # Floor exactly at integer boundaries, e.g. 1000 slots. B^3 <= (2/5)^3 T^2.
    terms = int(EWC_SCALE * slots ** (2 / 3))
    if 125 * (terms + 1) ** 3 <= 8 * slots ** 2:
        terms += 1
    if len(diff) <= terms:
        return {**empty, "note": "too few origins"}
    mean = float(diff.mean())
    waves = np.cos(np.pi * np.arange(1, terms + 1)[:, None] * (offset.to_numpy()[None, :] + .5) / slots)
    projections = math.sqrt(2 / slots) * waves @ (diff.to_numpy() - mean)
    error = math.sqrt(float(np.mean(projections ** 2)) * slots) / len(diff)
    if not np.isfinite(error) or error <= np.finfo(float).eps * float(diff.abs().max()):
        return {**empty, "note": "degenerate variance"}
    margin = _critical_value(EWC_LEVEL, terms) * error
    return dict(mean=mean, statistic=mean / error, pvalue=_two_sided_tail(mean / error, terms), terms=terms,
                low=mean - margin, high=mean + margin, note="")


# The primary wording of a corrected directional test. Negative differences favour the first model.
def verdict(significant: bool, mean_difference: float, available: bool) -> str:
    if not available or not np.isfinite(mean_difference):
        return "incomplete"
    if not significant:
        return "inconclusive"
    return "robust favorable" if mean_difference < 0 else "robust contrary"


# Practical equivalence needs the whole interval inside the margin. None without an interval.
def equivalent(low: float, high: float) -> bool | None:
    if not np.isfinite([low, high]).all():
        return None
    return bool(low >= -EQUIVALENCE_MARGIN and high <= EQUIVALENCE_MARGIN)
