"""The pvlib pilot's orientation fit and BoM handling, without Athena or site data."""

import numpy
import pandas
import pytest

pvlib = pytest.importorskip("pvlib")

from vv_vw_joint.lib import irradiance, orientation  # noqa: E402

SYDNEY = (-33.87, 151.21)


def _clear_days(start="2025-01-06", days=12, first_hour=8, last_hour=16):
    """5-minute AEST timestamps on a run of days, inside the daytime hours."""
    stamps = pandas.date_range(start, periods=days * 288, freq="5min")
    return stamps[(stamps.hour >= first_hour) & (stamps.hour < last_hour)]


# ---------------------------------------------------------------------------
# Transposition
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "tilt, azimuth", [(0, 0), (10, 0), (18, 35), (30, 270), (25, 180)]
)
def test_fast_transposition_matches_pvlib(tilt, azimuth):
    times = _clear_days(days=3)
    inputs = orientation.clear_sky_inputs(times, *SYDNEY)
    fast = orientation.plane_of_array(inputs, tilt, azimuth)
    index = orientation._aest_index(times)
    location = pvlib.location.Location(
        *SYDNEY,
        tz=orientation.AEST_TIMEZONE,
        altitude=pvlib.location.lookup_altitude(*SYDNEY),
    )
    position = location.get_solarposition(index)
    clear = location.get_clearsky(index, model="ineichen", solar_position=position)
    reference = pvlib.irradiance.get_total_irradiance(
        tilt,
        azimuth,
        position["apparent_zenith"],
        position["azimuth"],
        clear["dni"],
        clear["ghi"],
        clear["dhi"],
        dni_extra=pvlib.irradiance.get_extra_radiation(index),
        model="perez-driesse",
    )["poa_global"]
    numpy.testing.assert_allclose(fast, reference.to_numpy(), rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# Loss and angles
# ---------------------------------------------------------------------------
def test_huber_loss_on_relative_residuals():
    # residual 0.05 -> 0.5 x 0.05^2; residual 0.5 -> 0.1 x (0.5 - 0.05)
    loss = orientation.huber_loss([1.05, 1.5], [1.0, 1.0], delta=0.1)
    assert loss == pytest.approx((0.5 * 0.05**2 + 0.1 * 0.45) / 2)


def test_circular_angles():
    assert orientation.circular_difference(350, 10) == pytest.approx(20)
    assert orientation.circular_difference(90, 270) == pytest.approx(180)
    assert orientation.circular_spread([355, 5]) == pytest.approx(5)


# ---------------------------------------------------------------------------
# Recovering a known orientation
# ---------------------------------------------------------------------------
def test_fit_recovers_a_known_orientation():
    times = _clear_days(days=10)
    inputs = orientation.clear_sky_inputs(times, *SYDNEY)
    true_tilt, true_azimuth, true_capacity = 18.0, 35.0, 5.6
    generator = numpy.random.default_rng(0)
    power = (
        orientation.plane_of_array(inputs, true_tilt, true_azimuth)
        / 1000.0
        * true_capacity
        * (1 + generator.normal(0, 0.01, len(times)))
    )
    keep = inputs["solar_zenith"].to_numpy() <= 75
    fitted = orientation.fit_orientation(
        power[keep], inputs.loc[keep].reset_index(drop=True), dc_capacity_kw=7.0
    )
    assert abs(fitted["tilt"] - true_tilt) <= 1
    assert orientation.circular_difference(fitted["azimuth"], true_azimuth) <= 3
    assert fitted["effective_capacity_kw"] == pytest.approx(true_capacity, rel=0.02)
    assert fitted["r_squared"] > 0.99


# ---------------------------------------------------------------------------
# Hour and day selection
# ---------------------------------------------------------------------------
def _bom_for(times_utc, ghi, direct_fraction):
    """BoM-like rows at one grid point: GHI and DNI set to give the direct fraction."""
    elevation = 50.0
    direct_horizontal = ghi * direct_fraction
    return pandas.DataFrame(
        {
            "time": times_utc,
            "latitude": SYDNEY[0],
            "longitude": SYDNEY[1],
            "surface_global_irradiance": ghi,
            "direct_normal_irradiance": direct_horizontal
            / numpy.sin(numpy.radians(elevation)),
            "surface_diffuse_irradiance": ghi - direct_horizontal,
            "quality_mask": 1,
            "solar_elevation": elevation,
            "t_aest": pandas.to_datetime(times_utc) + pandas.Timedelta(hours=10),
            "direct_horizontal_irradiance": direct_horizontal,
        }
    )


def test_hour_filters_follow_the_paper():
    day = pandas.date_range("2025-01-07 05:00", "2025-01-07 18:50", freq="10min")
    utc = day - pandas.Timedelta(hours=10)
    bom = pandas.concat(
        [
            _bom_for(utc[day.hour == 10], 800.0, 0.8),  # selected
            _bom_for(utc[day.hour == 11], 800.0, 0.5),  # direct fraction too low
            _bom_for(utc[day.hour == 12], 200.0, 0.9),  # GHI below 250
            _bom_for(
                utc[day.hour == 5], 400.0, 0.9
            ),  # zenith above 75 deg at 05:30 AEST
            _bom_for(utc[day.hour == 13][:3], 800.0, 0.9),  # only 3 BoM readings
        ]
    )
    hours = orientation.hourly_irradiance(bom).set_index("hour")
    selected = hours["hour_selected"]
    assert selected[pandas.Timestamp("2025-01-07 10:00")]
    assert not selected[pandas.Timestamp("2025-01-07 11:00")]
    assert not selected[pandas.Timestamp("2025-01-07 12:00")]
    assert not selected[pandas.Timestamp("2025-01-07 05:00")]
    assert hours.loc[pandas.Timestamp("2025-01-07 05:00"), "solar_zenith"] > 75
    assert not selected[pandas.Timestamp("2025-01-07 13:00")]
    assert hours.loc[
        pandas.Timestamp("2025-01-07 10:00"), "direct_fraction"
    ] == pytest.approx(0.8)
    assert hours.loc[pandas.Timestamp("2025-01-07 10:00"), "before_solar_noon"]


def _hours_table(day, selected_hours, noon_hour=12):
    return pandas.DataFrame(
        {
            "hour": [
                pandas.Timestamp(f"{day} {hour:02d}:00") for hour in selected_hours
            ],
            "before_solar_noon": [hour < noon_hour for hour in selected_hours],
            "hour_selected": True,
        }
    )


def _intervals(day, voltage=240.0, power=3.0):
    stamps = pandas.date_range(f"{day} 06:00", f"{day} 18:55", freq="5min")
    return pandas.DataFrame(
        {
            "site_id": 1,
            "t_aest": stamps,
            "day": day,
            "voltage": voltage,
            "active_power": power,
            "rating": 5.0,
            "all_circuits_present": True,
        }
    )


def test_days_need_hours_on_both_sides_of_noon():
    good = orientation.site_observations(
        _intervals("2025-01-07"), _hours_table("2025-01-07", [9, 10, 13, 14])
    )
    assert len(good) == 4 * 12
    one_sided = orientation.site_observations(
        _intervals("2025-01-07"), _hours_table("2025-01-07", [8, 9, 10, 13])
    )
    assert one_sided.empty
    too_few = orientation.site_observations(
        _intervals("2025-01-07"), _hours_table("2025-01-07", [10, 13, 14])
    )
    assert too_few.empty


def test_high_voltage_readings_are_left_out():
    intervals = _intervals("2025-01-07")
    in_hour_ten = intervals["t_aest"].dt.hour == 10
    intervals.loc[in_hour_ten & (intervals["t_aest"].dt.minute < 35), "voltage"] = 254.0
    kept = orientation.site_observations(
        intervals, _hours_table("2025-01-07", [9, 10, 13, 14])
    )
    # hour 10 keeps 5 of 12 readings (< 6): the hour drops, then the day has 3 hours
    assert kept.empty


# ---------------------------------------------------------------------------
# Site rows and flags
# ---------------------------------------------------------------------------
def test_site_without_capacity_or_data_is_not_fitted():
    site = {
        "site_id": 1,
        "site_latitude": SYDNEY[0],
        "site_longitude": SYDNEY[1],
        "dc_capacity_kw": numpy.nan,
        "ac_capacity_kw": 5.0,
    }
    empty = pandas.DataFrame(columns=["site_id", "t_aest", "day", "active_power"])
    row, _ = orientation.fit_site(site, empty)
    assert row["fit_status"] == "no_dc_capacity" and row["fit_quality"] == "not fitted"
    row, _ = orientation.fit_site({**site, "dc_capacity_kw": 6.0}, empty)
    assert row["fit_status"] == "too_few_observations"


def test_flags():
    row = {
        "fit_status": "fitted",
        "tilt": 3.0,
        "azimuth": 10.0,
        "capacity_share_of_dc": 1.0,
        "capacity_share_bounds": (0.6, 1.0),
        "tilt_bounds": (0.0, 30.0),
        "r_squared": 0.1,
        "pvanalytics_tilt": 20.0,
        "pvanalytics_azimuth": 10.0,
        "seasons_compared_across_years": 2,
        "same_season_tilt_change": 2.0,
        "same_season_azimuth_change": 90.0,
        "same_season_capacity_share_change": 0.05,
    }
    flags = orientation.fit_flags(row)
    assert set(flags) == {
        "low_tilt_azimuth_unreliable",
        "capacity_at_bound",
        "weak_fit",
        "cross_check_disagrees",
    }  # azimuth spread ignored below 5 deg tilt


# ---------------------------------------------------------------------------
# BoM query, cache and checks
# ---------------------------------------------------------------------------
def test_bom_sql_reads_one_partition_and_named_columns():
    sql = irradiance.bom_sql(2025, 1, [(-33.86, 151.2), (-34.0, 151.0)])
    assert sql.startswith(
        "SELECT CAST(time AS timestamp(3)) AS time, latitude, longitude,"
    )
    assert "WHERE year = 2025 AND month = 1" in sql
    assert "(latitude = -33.86000000 AND longitude = 151.20000000)" in sql
    assert "SELECT *" not in sql
    assert irradiance.utc_partitions(["2025-01", "2025-02"]) == [
        (2024, 12),
        (2025, 1),
        (2025, 2),
    ]
    long_sql = irradiance.bom_sql(2025, 1, [(-30.0 - i, 150.0) for i in range(10)])
    assert "... 10 grid points)" in irradiance.bom_sql_preview(long_sql)


@pytest.fixture
def temporary_bom_cache(tmp_path, monkeypatch):
    def cache_directory(year, month):
        return tmp_path / f"{year}-{month:02d}_utc"

    monkeypatch.setattr(irradiance, "cache_directory", cache_directory)
    return cache_directory


def test_pull_refuses_without_permission(temporary_bom_cache):
    with pytest.raises(PermissionError):
        irradiance.pull_bom(["2025-01"], [(-33.86, 151.2)])


def test_cache_round_trip_in_aest(temporary_bom_cache):
    folder = temporary_bom_cache(2025, 1)
    folder.mkdir(parents=True)
    times = pandas.to_datetime(["2025-01-01 00:00", "2025-01-01 00:10"])
    frame = _bom_for(times, numpy.array([600.0, 700.0]), 0.8)[
        list(irradiance.BOM_COLUMNS)
    ]
    frame.to_parquet(folder / "part_test.parquet")
    # cached points are skipped; nothing to pull, so no permission needed
    assert irradiance.missing_points(2025, 1, [SYDNEY]) == []
    back = irradiance.read_bom(
        [SYDNEY], pandas.Timestamp("2025-01-01"), pandas.Timestamp("2025-01-02")
    )
    assert back["t_aest"].tolist() == list(times + pandas.Timedelta(hours=10))
    numpy.testing.assert_allclose(
        back["direct_horizontal_irradiance"], [480.0, 560.0], rtol=1e-9
    )
    check = irradiance.closure_check(back)
    assert check["median_absolute_difference"].iloc[0] == pytest.approx(0.0, abs=1e-9)


def test_bom_scan_preview_from_listed_files(monkeypatch):
    monkeypatch.setattr(
        irradiance,
        "bom_table_description",
        lambda: {"table": "solar", "location": "s3://bucket/bom/solar/"},
    )
    files = [
        ("bucket", "bom/solar/year=2024/month=12/a.parquet", 3e9),
        ("bucket", "bom/solar/year=2025/month=1/b.parquet", 4e9),
        ("bucket", "bom/solar/year=2025/month=10/c.parquet", 9e9),
    ]
    monkeypatch.setattr(irradiance, "_list_objects", lambda location: iter(files))
    monkeypatch.setattr(
        irradiance.estimate, "_column_share", lambda bucket, keys, columns: 0.5
    )
    preview = irradiance.bom_scan_preview(["2025-01"])
    total = preview.loc[preview["partition_utc"] == "total"].iloc[0]
    assert total["files"] == 2
    assert total["gigabytes_all_columns"] == pytest.approx(7.0)
    assert total["gigabytes_columns_read"] == pytest.approx(3.5)


def test_bom_scan_preview_stops_on_an_unexpected_layout(monkeypatch):
    monkeypatch.setattr(
        irradiance,
        "bom_table_description",
        lambda: {"table": "solar", "location": "s3://bucket/bom/solar/"},
    )
    monkeypatch.setattr(
        irradiance,
        "_list_objects",
        lambda location: iter([("bucket", "bom/solar/data/x.parquet", 1.0)]),
    )
    with pytest.raises(RuntimeError, match="Stop and ask"):
        irradiance.bom_scan_preview(["2025-01"])


def test_site_table_keeps_its_columns_when_nothing_is_fitted():
    grid = pandas.DataFrame(
        {
            "site_id": [1],
            "site_latitude": [SYDNEY[0]],
            "site_longitude": [SYDNEY[1]],
            "dc_capacity_kw": [6.0],
            "ac_capacity_kw": [5.0],
        }
    )
    empty = pandas.DataFrame(columns=["site_id", "t_aest", "day", "active_power"])
    sites = orientation.fit_sites(grid, empty)["sites"]
    assert (
        list(sites.columns[: len(orientation.SITE_FIT_COLUMNS)])
        == orientation.SITE_FIT_COLUMNS
    )
    assert sites["fit_status"].tolist() == ["too_few_observations"]
    assert sites["tilt"].isna().all()


def test_an_empty_first_query_stops_the_pull(temporary_bom_cache, monkeypatch):
    class EmptyDataFrame(Exception):
        pass

    calls = []

    def unload_chunks(sql, database, label, rows):
        calls.append(label)
        raise EmptyDataFrame("Query would return untyped, empty dataframe.")
        yield  # pragma: no cover

    monkeypatch.setattr(irradiance.estimate, "unload_chunks", unload_chunks)
    monkeypatch.setattr(irradiance, "any_rows_cached", lambda: False)
    with pytest.raises(RuntimeError, match="returned no rows"):
        irradiance.pull_bom(["2025-01"], [SYDNEY], allow_athena=True)
    assert len(calls) == 1  # stopped after the first partition
    # the empty partition is recorded and not queried again
    assert irradiance.missing_points(2024, 12, [SYDNEY]) == []
    assert irradiance.missing_points(2025, 1, [SYDNEY]) == [SYDNEY]


def test_an_empty_partition_after_data_is_recorded_and_skipped(
    temporary_bom_cache, monkeypatch
):
    class EmptyDataFrame(Exception):
        pass

    def unload_chunks(sql, database, label, rows):
        raise EmptyDataFrame("empty")
        yield  # pragma: no cover

    monkeypatch.setattr(irradiance.estimate, "unload_chunks", unload_chunks)
    monkeypatch.setattr(irradiance, "any_rows_cached", lambda: True)
    done = irradiance.pull_bom(["2025-01"], [SYDNEY], allow_athena=True)
    assert done["rows"].tolist() == [0, 0]
    assert irradiance.missing_points(2025, 1, [SYDNEY]) == []


def test_seasons_put_december_with_the_next_summer():
    labels = orientation.season_labels(
        pandas.to_datetime(["2024-12-15", "2025-01-15", "2025-07-01", "2025-12-01"])
    )
    assert labels["season"].tolist() == ["summer", "summer", "winter", "summer"]
    assert labels["season_year"].tolist() == [2025, 2025, 2025, 2026]


def test_same_season_changes_compare_years_not_seasons():
    seasonal = pandas.DataFrame(
        {
            "season": ["summer", "summer", "winter", "winter", "spring"],
            "season_year": [2024, 2025, 2024, 2025, 2024],
            "tilt": [20.0, 22.0, 10.0, 11.0, 30.0],
            "azimuth": [355.0, 5.0, 0.0, 2.0, 90.0],
            "capacity_share_of_dc": [0.74, 0.75, 0.80, 0.78, 0.7],
        }
    )
    changes = orientation.same_season_changes(seasonal)
    # summer and winter are compared across years; spring has one year only
    assert changes["seasons_compared_across_years"] == 2
    assert changes["same_season_tilt_change"] == pytest.approx(2.0)
    assert changes["same_season_azimuth_change"] == pytest.approx(10.0)
    assert changes["same_season_capacity_share_change"] == pytest.approx(0.02)
    # across seasons the tilt moves 20 deg, which is information, not a flag
    assert changes["tilt_range_across_seasons"] == pytest.approx(20.0)
    row = {
        "fit_status": "fitted",
        "tilt": 20.0,
        "azimuth": 0.0,
        "capacity_share_of_dc": 0.75,
        "r_squared": 0.8,
        **changes,
    }
    assert "unstable_over_time" not in orientation.fit_flags(
        row, include_stability=True
    )
    row["same_season_tilt_change"] = 12.0
    assert "unstable_over_time" in orientation.fit_flags(row, include_stability=True)
    # not raised by default (decided 21 Dec 2026)
    assert "unstable_over_time" not in orientation.fit_flags(row)
