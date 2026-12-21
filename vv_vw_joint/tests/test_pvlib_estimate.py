"""The pvlib estimate from BoM irradiance (notebook 06), without data or Athena."""

import numpy
import pandas
import pytest

pytest.importorskip("pvlib")

from vv_vw_joint.lib import orientation, pvlib_estimate  # noqa: E402

SYDNEY = (-33.87, 151.21)


def _bom_point(times_aest, ghi=800.0, dni=700.0, dhi=150.0):
    return pandas.DataFrame(
        {
            "t_aest": pandas.to_datetime(times_aest),
            "latitude": SYDNEY[0],
            "longitude": SYDNEY[1],
            "surface_global_irradiance": ghi,
            "direct_normal_irradiance": dni,
            "surface_diffuse_irradiance": dhi,
        }
    )


def test_repeat_fills_the_next_five_minutes():
    times = ["2025-01-07 10:00", "2025-01-07 10:10", "2025-01-07 10:30"]
    bom = _bom_point(times, ghi=[100.0, 200.0, 300.0])
    filled = pvlib_estimate.five_minute_irradiance(bom, "repeat")
    assert filled["ghi"].to_dict() == {
        pandas.Timestamp("2025-01-07 10:00"): 100.0,
        pandas.Timestamp("2025-01-07 10:05"): 100.0,
        pandas.Timestamp("2025-01-07 10:10"): 200.0,
        pandas.Timestamp("2025-01-07 10:15"): 200.0,
        pandas.Timestamp("2025-01-07 10:30"): 300.0,
        pandas.Timestamp("2025-01-07 10:35"): 300.0,
    }


def test_interpolate_fills_only_between_readings_ten_minutes_apart():
    times = ["2025-01-07 10:00", "2025-01-07 10:10", "2025-01-07 10:30"]
    bom = _bom_point(times, ghi=[100.0, 200.0, 300.0])
    filled = pvlib_estimate.five_minute_irradiance(bom, "interpolate")["ghi"]
    assert filled[pandas.Timestamp("2025-01-07 10:05")] == pytest.approx(150.0)
    assert pandas.Timestamp("2025-01-07 10:20") not in filled.index  # 20-minute gap
    with pytest.raises(ValueError):
        pvlib_estimate.five_minute_irradiance(bom, "nearest")


def test_site_estimate_is_transposed_bom_irradiance_times_capacity():
    times = pandas.date_range("2025-01-07 09:00", "2025-01-07 15:00", freq="10min")
    bom = _bom_point(times)
    fit = {"site_id": 7, "tilt": 20.0, "azimuth": 10.0, "effective_capacity_kw": 4.0}
    site = {"site_latitude": SYDNEY[0], "site_longitude": SYDNEY[1]}
    result = pvlib_estimate.site_estimate(fit, site, bom)
    assert len(result) == 2 * len(times)
    assert (result["site_id"] == 7).all()
    # reference: pvlib's own transposition of the same irradiance
    import pvlib

    index = pandas.DatetimeIndex(result["t_aest"]).tz_localize(
        orientation.AEST_TIMEZONE
    )
    position = pvlib.solarposition.get_solarposition(
        index, *SYDNEY, altitude=pvlib.location.lookup_altitude(*SYDNEY)
    )
    reference = pvlib.irradiance.get_total_irradiance(
        20.0,
        10.0,
        position["apparent_zenith"],
        position["azimuth"],
        pandas.Series(700.0, index=index),
        pandas.Series(800.0, index=index),
        pandas.Series(150.0, index=index),
        dni_extra=pvlib.irradiance.get_extra_radiation(index),
        model="perez-driesse",
    )["poa_global"]
    numpy.testing.assert_allclose(
        result["available_power_estimate"], reference.to_numpy() / 1000 * 4.0, rtol=1e-6
    )


def _intervals():
    stamps = pandas.date_range("2025-01-07 10:00", periods=4, freq="5min")
    return pandas.DataFrame(
        {
            "site_id": 1,
            "t_aest": stamps,
            "voltage": [240.0, 240.0, 254.0, 240.0],
            "active_power": [2.0, 3.0, 2.0, 4.5],
            "rating": 5.0,
            "all_circuits_present": [True, True, True, False],
        }
    )


def test_floor_raises_only_where_measured_power_is_valid_and_higher():
    intervals = _intervals()
    raw = intervals[["site_id", "t_aest"]].assign(
        available_power_estimate=[2.5, 2.5, 2.5, 2.5]
    )
    floored = pvlib_estimate.floor_at_measured(raw, intervals)
    # 3.0 > 2.5 raised; the invalid interval (4.5) is not used
    assert floored["available_power_estimate"].tolist() == [2.5, 3.0, 2.5, 2.5]


def test_accuracy_on_unconstrained_intervals_only():
    intervals = _intervals()
    raw = intervals[["site_id", "t_aest"]].assign(
        available_power_estimate=[2.5, 2.5, 2.5, 2.5]
    )
    table = pvlib_estimate.accuracy_table(intervals, {"model": raw})
    row = table.loc["model"]
    # kept: the first two (third is at 254 V, fourth is invalid)
    assert row["unconstrained intervals"] == 2
    assert row["estimated / measured energy"] == pytest.approx(5.0 / 5.0)
    assert row["error, mean absolute (% of rating)"] == pytest.approx(10.0)
    assert row["estimate below measured (share)"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Filters 1, 3a, 3b (headline) and the sensitivities
# ---------------------------------------------------------------------------
def _detail_and_intervals():
    """Two sites, five intervals each; site 2 is badly estimated."""
    stamps = pandas.date_range("2025-01-07 10:00", periods=5, freq="5min")
    detail = pandas.DataFrame(
        {
            "site_id": [1] * 5 + [2] * 5,
            "t_aest": list(stamps) * 2,
            "available_power_estimate": [2.0, 2.0, 2.0, 2.0, 0.5] + [4.0] * 5,
            "clear_sky_estimate": [3.0, 3.0, 3.0, 0.5, 3.0] + [3.0] * 5,
            "ghi": [600.0, 600.0, 40.0, 600.0, 600.0] + [600.0] * 5,
            "direct_fraction": [0.9, 0.3, 0.9, 0.9, 0.9] + [0.9] * 5,
        }
    )
    intervals = pandas.DataFrame(
        {
            "site_id": [1] * 5 + [2] * 5,
            "t_aest": list(stamps) * 2,
            "active_power": [2.0, 2.0, 2.0, 2.0, 0.1] + [2.0] * 5,
            "voltage": 240.0,
            "rating": 5.0,
            "all_circuits_present": True,
        }
    )
    return detail, intervals


def test_site_gate_uses_mape_on_its_population():
    detail, intervals = _detail_and_intervals()
    filters = pvlib_estimate.HEADLINE.with_changes(mape_minimum_intervals=1)
    gate = pvlib_estimate.site_quality_gate(detail, intervals, filters).set_index(
        "site_id"
    )
    # site 1: intervals 1, 2 (and 4 has P below 20% of the rating; 3 fails GHI,
    # 4 fails the clear-sky share) -> exact; site 2: 100% error
    assert gate.loc[1, "mape_percent"] == pytest.approx(0.0)
    assert gate.loc[2, "mape_percent"] == pytest.approx(100.0)
    assert gate["passes_gate"].tolist() == [True, False]
    strict = pvlib_estimate.site_quality_gate(detail, intervals).set_index("site_id")
    assert (strict["gate_reason"] == "too few intervals for the MAPE").all()


def test_headline_filters_drop_low_light_rows_and_failed_sites():
    detail, intervals = _detail_and_intervals()
    filters = pvlib_estimate.HEADLINE.with_changes(mape_minimum_intervals=1)
    gate = pvlib_estimate.site_quality_gate(detail, intervals, filters)
    table = pvlib_estimate.eligible_intervals(detail, intervals, gate, filters)
    kept = table.loc[table["eligible"]]
    assert kept["site_id"].unique().tolist() == [1]
    # GHI 40 (row 3) and clear-sky share 0.1 (row 4) are removed; the low P of
    # row 5 is NOT a reason to remove it in the headline
    assert kept["available_power_estimate"].tolist() == [2.0, 2.0, 0.5]


def test_stage1_rules_and_clear_intervals_are_sensitivities():
    detail, intervals = _detail_and_intervals()
    for filters, expected in (
        # 3c drops the row with P at 2% of the rating
        (pvlib_estimate.STAGE1_RULES, [2.0, 2.0]),
        # direct fraction 0.3 is dropped
        (pvlib_estimate.CLEAR_INTERVALS, [2.0, 0.5]),
    ):
        filters = filters.with_changes(mape_minimum_intervals=1)
        gate = pvlib_estimate.site_quality_gate(detail, intervals, filters)
        table = pvlib_estimate.eligible_intervals(detail, intervals, gate, filters)
        kept = table.loc[table["eligible"] & table["site_id"].eq(1)]
        assert kept["available_power_estimate"].tolist() == expected
    summary = pvlib_estimate.filter_summary(table)
    assert summary.loc["all together", "intervals removed"] == len(table) - 2


def test_register_adds_sites_and_replaces_rebuilt_ones(tmp_path, monkeypatch):
    from vv_vw_joint.lib import _paths, estimate

    monkeypatch.setattr(
        estimate,
        "cache_path",
        lambda month, source: tmp_path / f"{source}_{month}.parquet",
    )
    monkeypatch.setattr(_paths, "output_directory", lambda *a, **k: tmp_path)
    stamps = pandas.date_range("2025-01-07 10:00", periods=2, freq="5min")

    def frame(site, value):
        return pandas.DataFrame(
            {"site_id": site, "t_aest": stamps, "available_power_estimate": value}
        )

    pvlib_estimate.register(
        "2025-01", pandas.concat([frame(1, 1.0), frame(2, 2.0)]), "x"
    )
    # a second pilot: site 2 rebuilt (now filtered out entirely), site 3 new
    pvlib_estimate.register("2025-01", frame(3, 3.0), "x", replace_sites={2, 3})
    saved = pandas.read_parquet(tmp_path / "x_2025-01.parquet")
    assert saved.groupby("site_id")["available_power_estimate"].first().to_dict() == {
        1: 1.0,
        3: 3.0,
    }
