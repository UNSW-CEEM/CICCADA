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
