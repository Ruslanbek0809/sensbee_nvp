# Hand calculations for seasonal support, skill and inference.
import numpy as np
import pandas as pd
import pytest

from benchmark import seasons as c


# A compact prefix with one covered step per four, and known absolute losses.
def losses(n, loss=1.):
    idx = pd.date_range("2025-11-01", periods=n, freq="6h")
    return pd.DataFrame(dict(status="ok", scale=1., MAE=loss, RMSE=loss, MASE=loss, QL=loss, SQL=loss,
                             eligible_steps=4, hits=1, crossings=0, negative_low=1, negative_median=0,
                             negative_deciles=1), index=idx)


# The 30-pair threshold precedes failures. Coverage pools steps within a sensor only.
def test_season_month():
    for n in (0, 29, 30):
        a, b = losses(n), losses(n, 2.)
        row = c.score(a, b, 4)
        assert row["paired"] == n and row["eligible_steps"] == n*4
        if n < 30:
            assert np.isnan(row["skill_daily"])
    assert row["skill_daily"] == .5 and row["COV80"] == .25
    a["eligible_steps"] = 1
    other = c.score(a, b, 4)
    combined = c.aggregate(pd.DataFrame([dict(row, sensor="A", dates={1, 2}),
                                         dict(other, sensor="B", dates={2, 3}, ratio_daily=2.)]))
    assert combined["COV80"] == .625 and combined["skill_daily"] == 0
    assert (combined["shared_days"], combined["distinct_days"], combined["roster"]) == (1, 3, "A|B")
    a["eligible_steps"] = a["hits"] = 0
    a["SQL"] = a["QL"] = np.nan
    assert np.isnan(c.score(a, b, 4)["COV80"]) and np.isnan(c.score(a, b, 4)["skill_SQL_daily"])
    a.loc[a.index[0], "status"] = "failed"
    bad = c.score(a, b, 4)
    assert bad["paired"] == 30 and bad["usable"] == 29 and np.isnan(bad["skill_daily"])
    assert np.isnan(c.score(b, losses(30, 0.), 4)["skill_daily"])
    b.loc[b.index[0], "MASE"] = np.nan
    assert np.isnan(c.score(b, losses(30), 4)["skill_daily"])


# A sparse extra origin cannot enter the map. A late dip resets the entire winning suffix.
def test_season_map():
    from benchmark import onboarding

    a, b = losses(60), losses(60, 2.)
    a["MASE"] += np.arange(60)/100
    row = c.score(a, b, 4, b)
    assert row["better"] == onboarding._better(b.MASE, b.MASE) == c.DAILY and row["simple_tie"]
    assert row["delta_MASE"] == pytest.approx((a.MASE-b.MASE).mean())
    assert row["skill_better"] == pytest.approx(1-a.MASE.mean()/2)
    assert c.score(a, b, 4, losses(60, 1.5))["better"] == c.LAST
    plan, cells = {}, {}
    idx = a.index
    for model in (*c.GRID, c.LAST, c.DAILY, c.STATIONS):
        for d in c.t.SEASON_GRID if model in c.GRID else (28,):
            key = "S", model, d
            plan[key] = idx[1:] if model == c.SUN and d == 3 else idx
            frame = (b if model in (c.LAST, c.DAILY) else a).loc[plan[key]]
            data = pd.concat([frame.assign(horizon_steps=h) for h in c.t.REPORT_STEPS])
            data.index.name = "origin"
            cells[key] = data.set_index("horizon_steps", append=True), np.tile(np.arange(96), (len(frame), 1))
    frame, types, curves = c.summaries(plan, cells, {("S", False): pd.DataFrame(dict(origin=idx))},
                                      {"S": "external"}, True)
    assert set(frame.paired) == {59} and frame[frame.model == c.STATIONS].lost.eq(1).all()
    assert c.crossings(frame, types).crossover.eq("1").all()
    assert c.lead_types(curves)[96].eq(95).all()
    types.loc[types.days == 14, "skill_better"] = 0.
    assert c.crossings(frame.iloc[:0], types).crossover.eq("28").all()
    types.loc[types.days == 28, "skill_better"] = -.1
    assert c.crossings(frame.iloc[:0], types).crossover.eq("never").all()
    assert c.crossings(frame.iloc[:0], types[types.days != 3]).crossover.eq("unavailable").all()
    subset = frame.iloc[:1]
    result = c.matched(pd.concat([subset, subset.assign(window="FMA"),
                                  subset.assign(window="FMA", sensor="B", ratio_better=50)]))
    assert result.iloc[0].roster == "S" and result.iloc[0].difference_skill_better == 0


# All three columns retain all sixty positions, including a non-estimable long lag. The verdict follows EWC alone.
def test_season_family():
    pytest.importorskip("statsmodels")
    from statsmodels.tsa.api import diebold_mariano_test

    keys = c.family({str(i): "halls" if i >= 6 else "weather" for i in range(8)})
    assert len(keys) == 60 and sum(k[1] == c.STATIONS for k in keys) == 12
    a = np.arange(60.) % 4
    b = np.ones(60)*3
    for lag in (4, 28):
        actual = c.dm(a, b, lag)
        check = diebold_mariano_test(np.zeros(60), a, b, criterion="mae", horizon=4, harvey_adj=True, lags=lag)
        assert actual["pvalue"] == pytest.approx(check.pvalue)
        assert c.dm(b, a, lag)["statistic"] == pytest.approx(-check.statistic)
    assert c.dm(a[:28], b[:28], 28)["reason"] and not c.dm(a[:28], b[:28], 4)["reason"]
    for x in (a, a+1, a*np.nan):
        assert np.isnan(c.dm(x, a, 4)["pvalue"])
    assert c.dm(a*1e-200+1., b, 4)["reason"]
    observations = [(keys[i], dict(pvalue=p, pvalue_28=q, pvalue_ewc=e, mean_MAE_difference=sign))
                    for i, (p, q, e, sign) in enumerate([(.0001, .0002, .3, -1), (.0003, np.nan, .0001, -1),
                                                        (.0004, .0001, np.nan, 1), (.0005, .5, .0002, 1),
                                                        (.3, .2, .002, 1)])]
    result = c.correct(keys, observations[::-1])
    assert len(result) == 60 and result.holm.iloc[:3].tolist() == pytest.approx([.006, .0177, .0232])
    assert result.verdict_bandwidth[:5].tolist() == ["robust favorable", "incomplete", "robust contrary",
                                                     "bandwidth-sensitive", "inconclusive"]
    assert result.verdict[:5].tolist() == ["inconclusive", "robust favorable", "incomplete", "robust contrary",
                                           "inconclusive"]
    assert result.verdict[5:].eq("incomplete").all()
    assert np.isnan(result.holm_28[1]) and result.holm.iloc[5:].isna().all()
    # The daily reference has an extra issue. Its hits cannot enter this grid comparison.
    key = keys[0]
    plan, cells = {}, {}
    for model, n in zip(key[1:3], (60, 61)):
        sample = losses(n, np.arange(n) % 4 + 1.)
        sample.index.name = "origin"
        item = key[0], model, 28
        plan[item] = sample.index
        cells[item] = sample.assign(horizon_steps=96).set_index("horizon_steps", append=True), None
    pair = c.inference([key], plan, cells).iloc[0]
    assert pair.paired == pair.second_hits == 60 and pair.first_COV80 == .25
    assert pair.second_eligible_steps == 240 and pair.second_original == 61
    for extra in [observations[0], (("0", c.DAILY, "chronos2", 28), {})]:
        with pytest.raises(ValueError):
            c.correct(keys, observations+[extra])


# Independent circular draws retain the intervening empty day and wrap across the boundary.
def test_season_blocks():
    idx = pd.date_range("2026-03-20", periods=14, freq="D").delete(5)
    delta = pd.Series(np.arange(len(idx))/1000, index=idx)
    row = c.interval(delta)
    days = dict(zip((idx-idx[0]).days, delta))
    rng = np.random.default_rng(0)
    means = []
    for starts in rng.integers(14, size=(2000, 2)):
        sample = [(start+j) % 14 for start in starts for j in range(7)]
        means.append(np.mean([days[i] for i in sample if i in days]))
    assert [row["low"], row["high"]] == pytest.approx(np.percentile(means, [2.5, 97.5]))
    assert not row["interval_note"] and c.interval(delta[:-1])["interval_note"] == "short span"
    assert c.interval(delta*0)["interval_note"] and c.interval(delta.iloc[[0, -1]])["interval_note"] == "empty draw"
    for sign in (-1, 1):
        assert c.interval(pd.Series([sign*.02], index=idx[:1]))["small"]


# Closed hits cannot inflate coverage. Clipping is an independent sensitivity with the same open slots.
def test_season_bands():
    y = np.zeros(96)
    q = np.zeros((96, 9))
    q[0] = -1
    frame = pd.DataFrame(q, columns=c.src.replay.QUANTILES).assign(y=y)
    m = pd.DataFrame(dict(origin=pd.Timestamp("2025-11-08"), horizon_steps=[4, 24, 96], scale=1., status="ok"))
    opened = np.zeros((1, 96), bool)
    opened[0, [0, 4]] = True
    result, lead = c.src.compact(m, frame, opened, False, opened, 2, 2, hall=True)
    assert result.hits.tolist() == [0, 1, 1] and result.eligible_steps.tolist() == [1, 2, 2]
    assert result.COV80.tolist() == [0., .5, .5] and lead[0, 0] == 1
    assert result.clipped_COV80.tolist() == [1, 1, 1] and result.clipped_MAE.eq(0).all()
    assert result.negative_deciles.tolist() == [9]*3


# Decimal subtraction can leave different last bits even for a fixed unit offset.
@pytest.mark.parametrize("lag", [7, 28])
def test_season_dm_precision(lag):
    pytest.importorskip("statsmodels")
    b = np.tile([1.1, 1.2, 1.3], 75)
    a = b + 1
    assert np.ptp(a-b) > 0
    for first, second in ((a, b), (b, a), (a*1024, b*1024)):
        result = c.dm(first, second, lag)
        assert result["reason"] == "constant difference" and np.isnan(result["pvalue"])
    a[::2] += 1e-10
    assert not c.dm(a, b, lag)["reason"]


# Finite, distinct losses can overflow the HAC sum of squares. Stop before fitting.
def test_season_dm_invalid_variance():
    pytest.importorskip("statsmodels")
    a = np.tile([1., 3.], 30)*1e160
    with np.errstate(over="ignore", invalid="ignore"):
        result = c.dm(a, np.full_like(a, 2e160), 4)
    assert result["reason"] == "invalid variance"
    assert not np.isfinite(result["variance"]) and np.isnan(result["pvalue"])


# Both reference means are scores, even on rows with withheld skill.
def test_season_sparse_references():
    for n in (29, 30):
        row = c.score(losses(n), losses(n, 2.), 4)
        assert row["paired"] == n and row["hits"] == n
        for field in ("daily_reference", "SQL_daily_reference"):
            assert np.isnan(row[field]) if n < 30 else row[field] == 2.


# Every whole day has the same mean, even the final day with just one origin.
@pytest.mark.parametrize("effect,offset", [(.01, False), (.1, False), (.01, True)])
def test_season_degenerate_intervals(effect, offset):
    pytest.importorskip("statsmodels")
    idx = pd.date_range("2025-11-08", periods=225, freq="6h")
    if offset:
        b = np.resize([1., 100., 200.], len(idx))
        a = b + effect
    else:
        delta = np.resize([0., 2*effect], len(idx))
        delta[-1] = effect
        b = np.where(delta == 0, 1., delta)
        a = b + delta
        daily = pd.Series(a-b, index=idx).groupby(c.local(idx).date).mean()
        assert len(daily) == 57 and daily.eq(effect).all()
    assert np.ptp(a-b) > 0
    key = ("S", "chronos2", c.DAILY, 28)
    plan = {("S", model, 28): idx for model in key[1:3]}

    def compare(first):
        x, y = [losses(len(idx), values).set_axis(idx.rename("origin")) for values in (first, b)]
        cells = {k: (frame.assign(horizon_steps=96).set_index("horizon_steps", append=True), None)
                 for k, frame in zip(plan, (x, y))}
        return c.inference([key], plan, cells).iloc[0], c.score(x, y, 96, y)

    formal, seasonal = compare(a)
    assert pd.isna(formal.get("equivalence_block7")), formal.to_dict()
    for row in (formal, seasonal):
        assert row["delta_MASE"] == pytest.approx(effect)
        assert row["small"] == (effect < .02)
        for size, suffix in ((7, ""), (1, "_day")):
            _, lo, hi = c.report.block_bootstrap(pd.Series(a-b, index=idx), block_days=size)
            assert (row["low"+suffix], row["high"+suffix]) == (lo, hi)
            assert row["interval_note"+suffix] == "degenerate limits"
            assert not row["direction"+suffix] and pd.isna(row["excludes_zero"+suffix])

    # A small but resolvable trend must still support both decisions.
    formal, seasonal = compare(a + np.linspace(-1e-10, 1e-10, len(idx)))
    assert formal.equivalence_block7 == ("supported" if effect < .02 else "contrary")
    for row in (formal, seasonal):
        assert not row["interval_note"] and not row["interval_note_day"]
        assert row["direction"] == row["direction_day"] == "higher"


# Seven-day draws always span whole weeks here. Individual days still vary.
def test_season_weekly_degeneracy():
    idx = pd.date_range("2025-11-08", periods=56, freq="D")
    row = c.interval(pd.Series(np.tile([.01, .02, .03, .04, .05, .06, .07], 8), index=idx))
    assert row["interval_note"] == "degenerate limits" and not row["direction"]
    assert not row["interval_note_day"] and row["direction_day"] == "higher"
