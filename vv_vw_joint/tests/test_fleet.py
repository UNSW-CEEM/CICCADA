"""The fleet scale-up's resumable steps, without data or Athena."""

import pandas
import pytest

from vv_vw_joint.lib import _paths, estimate, fleet, orientation, pvlib_estimate


@pytest.fixture
def outputs(tmp_path, monkeypatch):
    """Every output folder under a temporary directory."""

    def output_directory(subfolder=None, create=False):
        path = tmp_path / (subfolder or "")
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path

    monkeypatch.setattr(_paths, "output_directory", output_directory)
    monkeypatch.setattr(
        estimate,
        "cache_path",
        lambda month, source="stage1_ghi": tmp_path
        / "cache"
        / f"estimate_{source}_{month}.parquet",
    )
    return tmp_path


def _sites():
    return pandas.DataFrame({"site_id": [1, 2, 3], "chunk": [0, 0, 1]})


def test_observations_resume_where_they_stopped(outputs, monkeypatch):
    from vv_vw_joint.lib import irradiance

    calls = []
    monkeypatch.setattr(
        irradiance, "site_grid_points", lambda ids: pandas.DataFrame({"site_id": ids})
    )

    def collect(months, grid, settings, fit_settings):
        calls.append((months[0], tuple(grid["site_id"])))
        return pandas.DataFrame(
            {"site_id": [grid["site_id"].iloc[0]], "active_power": [1.0]}
        )

    monkeypatch.setattr(orientation, "collect_observations", collect)
    fleet.collect_observations("t", _sites(), ["2025-01", "2025-02"], None)
    assert len(calls) == 4  # 2 chunks x 2 months
    fleet.observations_path("t", 1, "2025-02").unlink()  # as if it had stopped there
    calls.clear()
    fleet.collect_observations("t", _sites(), ["2025-01", "2025-02"], None)
    assert calls == [("2025-02", (3,))]
    assert len(fleet.read_observations("t", 0)) == 2


def test_half_written_files_do_not_count(outputs):
    path = fleet.observations_path("t", 0, "2025-01")
    fleet._write_parquet(pandas.DataFrame({"a": [1]}), path)
    assert path.exists()
    assert not path.with_name(path.name + ".writing").exists()


def _stage(month, chunk, rows, gate):
    fleet._write_parquet(pandas.DataFrame(rows), fleet.staged_path("t", month, chunk))
    fleet._write_parquet(
        pandas.DataFrame(gate), fleet.staged_path("t", month, chunk, "gate")
    )


def test_gate_is_pooled_over_months_and_registration_floors(outputs):
    stamp = pandas.Timestamp("2025-01-07 12:00")
    for month, error_sum in (("2025-01", 10.0), ("2025-02", 50.0)):
        _stage(
            month,
            0,
            {
                "site_id": [1, 2],
                "t_aest": [stamp, stamp],
                "available_power_estimate": [2.0, 2.0],
                "measured_power": [3.0, None],
            },
            {
                "site_id": [1, 2],
                "relative_error_sum": [error_sum, 100.0],
                "mape_intervals": [100, 100],
            },
        )
    filters = pvlib_estimate.HEADLINE
    gate = fleet.pooled_gate("t", _sites(), ["2025-01", "2025-02"], filters).set_index(
        "site_id"
    )
    # site 1: (10 + 50) / 200 = 30% over both months (one month alone would be 50%)
    assert gate.loc[1, "mape_percent"] == pytest.approx(30.0)
    assert gate.loc[1, "passes_gate"] and not gate.loc[2, "passes_gate"]
    summary = fleet.register_estimates("t", _sites(), ["2025-01"], gate.reset_index())
    assert summary["sites"].tolist() == [1]
    raw = pandas.read_parquet(estimate.cache_path("2025-01", "pvlib_bom_raw"))
    floored = pandas.read_parquet(estimate.cache_path("2025-01", "pvlib_bom"))
    assert raw["available_power_estimate"].tolist() == [2.0]
    assert floored["available_power_estimate"].tolist() == [
        3.0
    ]  # floored at measured P


def test_bom_pull_in_batches_resumes_after_a_failed_batch(outputs, monkeypatch):
    from vv_vw_joint.lib import irradiance

    monkeypatch.setattr(
        irradiance,
        "cache_directory",
        lambda year, month: outputs / f"bom_{year}_{month}",
    )
    monkeypatch.setattr(irradiance, "utc_partitions", lambda months: [(2025, 1)])
    points = [(-33.0 - index / 10, 151.0) for index in range(5)]
    queried, fail_on = [], {2}

    def unload(sql, database, folder_label, chunk_rows):
        queried.append(sql.count("latitude ="))
        if len(queried) in fail_on:
            raise RuntimeError("INTERNAL_ERROR_QUERY_ENGINE")
        latitudes = [
            float(part.split("latitude = ")[1].split(" ")[0])
            for part in sql.split(") OR (")
        ]
        yield pandas.DataFrame(
            {
                "time": pandas.Timestamp("2025-01-01 02:00"),
                "latitude": latitudes,
                "longitude": 151.0,
                **{column: 1.0 for column in irradiance.BOM_COLUMNS[3:]},
            }
        )

    monkeypatch.setattr(estimate, "unload_chunks", unload)
    assert [len(batch) for batch in irradiance.point_batches(points, 2)] == [2, 2, 1]
    with pytest.raises(RuntimeError):
        irradiance.pull_bom(["2025-01"], points, allow_athena=True, points_per_query=2)
    assert len(irradiance.missing_points(2025, 1, points)) == 3  # first batch kept
    assert not list((outputs / "bom_2025_1").glob("*.partial"))
    fail_on.clear()
    queried.clear()
    done = irradiance.pull_bom(
        ["2025-01"], points, allow_athena=True, points_per_query=2
    )
    assert queried == [2, 1] and done["rows"].sum() == 3
    assert irradiance.missing_points(2025, 1, points) == []


def test_extend_adds_new_sites_as_new_chunks(outputs, monkeypatch):
    from vv_vw_joint.lib import data
    from vv_vw_joint.lib.settings import SOLAR_ANALYTICS

    listing = {"2024-01": [1, 2, 3], "2024-02": [2, 3], "2026-01": [3, 4, 5, 6]}
    monkeypatch.setattr(data, "local_site_list", lambda month, settings: listing[month])
    first = fleet.fleet_sites(
        ["2024-01", "2024-02"], SOLAR_ANALYTICS, "t", chunk_size=2
    )
    assert first["chunk"].tolist() == [0, 0, 1]
    again = fleet.fleet_sites(["2024-01", "2024-02", "2026-01"], SOLAR_ANALYTICS, "t")
    assert again.equals(first)  # without extend=True nothing changes
    extended = fleet.fleet_sites(
        ["2024-01", "2024-02", "2026-01"], SOLAR_ANALYTICS, "t", extend=True
    )
    assert extended.iloc[:3].equals(first)  # existing chunks untouched
    assert extended.iloc[3:]["site_id"].tolist() == [4, 5, 6]
    assert extended.iloc[3:]["chunk"].tolist() == [2, 2, 3]  # same chunk size (2)
    description = fleet.run_description("t")
    assert description["months"][-1] == "2026-01"
    assert description["extensions"][0]["added_sites"] == 3


def test_refit_only_chunks_whose_months_changed(outputs, monkeypatch):
    sites = _sites()
    for chunk in (0, 1):
        for path in (
            fleet.observations_path("t", chunk, "2025-01"),
            fleet.staged_path("t", "2025-01", chunk),
        ):
            fleet._write_parquet(pandas.DataFrame({"a": [1]}), path)
        fleet._write_parquet(
            pandas.DataFrame({"site_id": [chunk]}), fleet.fits_path("t", chunk)
        )
        fleet.fits_months_path("t", chunk).write_text('["2025-01"]')
    # a new month of observations for chunk 1 only
    fleet._write_parquet(
        pandas.DataFrame({"a": [1]}), fleet.observations_path("t", 1, "2026-01")
    )
    fitted = []
    monkeypatch.setattr(
        fleet,
        "fit_chunk",
        lambda tag, chunk, *rest: fitted.append(chunk) or (chunk, 0, 0.0),
    )
    monkeypatch.setattr(fleet, "combine_fits", lambda tag, sites: None)
    fleet.fit_fleet("t", sites, refit=True)
    assert fitted == [1]
    assert fleet.staged_path("t", "2025-01", 0).exists()
    assert not fleet.staged_path("t", "2025-01", 1).exists()


def test_gate_changes(outputs):
    first = pandas.DataFrame({"site_id": [1, 2], "passes_gate": [True, True]})
    assert fleet.gate_changes("t", first).empty
    second = pandas.DataFrame(
        {"site_id": [1, 2, 3], "passes_gate": [True, False, True]}
    )
    changed = fleet.gate_changes("t", second)
    assert changed["site_id"].tolist() == [2, 3]
