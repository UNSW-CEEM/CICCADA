"""The estimate pull's SQL, guard and cache, without Athena or data."""

import pandas
import pytest

from vv_vw_joint.lib import estimate


@pytest.fixture
def temporary_cache(tmp_path, monkeypatch):
    """Point the cache at a temporary folder."""

    def cache_path(month, source=estimate.DEFAULT_SOURCE):
        return tmp_path / f"estimate_{source}_{month}.parquet"

    monkeypatch.setattr(estimate, "cache_path", cache_path)
    return cache_path


def test_aest_month_in_utc():
    start, end = estimate.utc_bounds("2025-01")
    assert start == pandas.Timestamp("2024-12-31 14:00")
    assert end == pandas.Timestamp("2025-01-31 14:00")
    assert estimate.partitions("2025-01") == [(2024, 12), (2025, 1)]


def test_sql_is_partition_pruned_with_three_columns():
    sql = estimate.estimate_sql("2025-01", site_ids=[3, 1, 2, 2])
    assert sql.startswith(
        "SELECT site_id, CAST(t_stamp AS timestamp(3)) AS t_stamp, uncurtailed_P\n"
    )
    assert "(year_p = 2024 AND month_p = 12) OR (year_p = 2025 AND month_p = 1)" in sql
    assert "t_stamp >= TIMESTAMP '2024-12-31 14:00:00'" in sql
    assert "t_stamp < TIMESTAMP '2025-01-31 14:00:00'" in sql
    assert "site_id IN (1, 2, 3)" in sql
    assert "SELECT *" not in sql


def test_sql_preview_shortens_the_site_list():
    sql = estimate.estimate_sql("2025-01", site_ids=range(100, 120))
    shown = estimate.sql_preview(sql)
    assert "... 20 sites)" in shown and "119" not in shown


def test_pull_refuses_without_permission(temporary_cache):
    with pytest.raises(PermissionError):
        estimate.pull_estimate("2025-01", site_ids=[1])


def test_cached_month_is_not_pulled_again(temporary_cache):
    path = temporary_cache("2025-01")
    pandas.DataFrame(
        {
            "site_id": [1],
            "t_aest": [pandas.Timestamp("2025-01-02")],
            "available_power_estimate": [1.0],
        }
    ).to_parquet(path)
    assert estimate.pull_estimate("2025-01", allow_athena=False) == path


def test_utc_to_aest_conversion():
    raw = pandas.DataFrame(
        {
            "site_id": [7, 7],
            "t_stamp": pandas.to_datetime(
                ["2025-01-01 02:00", "2025-01-01 02:05"]
            ).tz_localize("UTC"),
            "uncurtailed_P": ["1.5", 2.0],
        }
    )
    frame = estimate._to_estimate_frame(raw)
    assert list(frame.columns) == estimate.ESTIMATE_COLUMNS
    assert frame["t_aest"].iloc[0] == pandas.Timestamp("2025-01-01 12:00")
    assert frame["available_power_estimate"].tolist() == [1.5, 2.0]
    naive = estimate._to_estimate_frame(
        raw.assign(t_stamp=raw["t_stamp"].dt.tz_localize(None))
    )
    assert naive["t_aest"].equals(frame["t_aest"])


def test_read_estimate_filters_month_and_sites(temporary_cache):
    pandas.DataFrame(
        {
            "site_id": [1, 1, 2, 1],
            "t_aest": pandas.to_datetime(
                [
                    "2025-01-01 00:00",
                    "2025-01-31 23:55",
                    "2025-01-10 12:00",
                    "2025-02-01 00:00",
                ]
            ),
            "available_power_estimate": [0.1, 0.2, 0.3, 0.4],
        }
    ).to_parquet(temporary_cache("2025-01"))
    every_site = estimate.read_estimate("2025-01")
    assert len(every_site) == 3  # the February row is outside the AEST month
    site_one = estimate.read_estimate("2025-01", site_ids=[1])
    assert sorted(site_one["available_power_estimate"]) == [0.1, 0.2]
    assert estimate.read_estimate("2025-01", site_ids=[]).empty


def test_read_estimate_needs_the_cache(temporary_cache):
    with pytest.raises(FileNotFoundError):
        estimate.read_estimate("2025-02")


def test_register_another_estimate(tmp_path, temporary_cache):
    good = tmp_path / "other.parquet"
    pandas.DataFrame(
        {
            "site_id": [1],
            "t_aest": [pandas.Timestamp("2025-01-05")],
            "available_power_estimate": [2.0],
            "extra": [0],
        }
    ).to_parquet(good)
    estimate.register_estimate_file("2025-01", good, source="other_model")
    assert estimate.is_cached("2025-01", "other_model")
    assert (
        list(estimate.read_estimate("2025-01", source="other_model").columns)
        == estimate.ESTIMATE_COLUMNS
    )
    bad = tmp_path / "bad.parquet"
    pandas.DataFrame({"site_id": [1]}).to_parquet(bad)
    with pytest.raises(ValueError):
        estimate.register_estimate_file("2025-01", bad, source="bad")


def test_scan_preview_from_listed_files(monkeypatch):
    """Iceberg layout: data files under data/[hash/]year_p=Y/month_p=M/ (AWS calls faked)."""
    monkeypatch.setattr(
        estimate,
        "estimate_table_description",
        lambda: {
            "table": "t",
            "location": "s3://bucket/warehouse/t/",
            "metadata_location": "s3://bucket/warehouse/t/metadata/x.json",
        },
    )
    files = [
        ("bucket", "warehouse/t/data/ab12/year_p=2024/month_p=12/f1.parquet", 2e9),
        ("bucket", "warehouse/t/data/cd34/year_p=2025/month_p=1/f2.parquet", 6e9),
        ("bucket", "warehouse/t/data/ef56/year_p=2025/month_p=2/f3.parquet", 9e9),
        ("bucket", "warehouse/t/data/year_p=2025/month_p=10/f4.parquet", 1e9),
    ]
    monkeypatch.setattr(estimate, "_list_data_files", lambda location: iter(files))
    monkeypatch.setattr(
        estimate,
        "_iceberg_snapshot_summary",
        lambda location: {"total-files-size": "18000000000", "total-data-files": "4"},
    )
    monkeypatch.setattr(estimate, "_column_share", lambda bucket, keys: 0.25)
    preview = estimate.estimate_scan_preview("2025-01")
    total = preview.loc[preview["partition"] == "total"].iloc[0]
    assert total["files"] == 2  # month_p=10 is not month_p=1
    assert total["gigabytes_all_columns"] == pytest.approx(8.0)
    assert total["gigabytes_three_columns"] == pytest.approx(2.0)
    assert total["expected_cost_aud"] == pytest.approx(
        2.0 / 1000 * estimate.ATHENA_AUD_PER_TB
    )
    assert preview.attrs["listed_gigabytes"] == pytest.approx(18.0)
    assert preview.attrs["snapshot_gigabytes"] == pytest.approx(18.0)


def test_scan_preview_stops_on_an_unexpected_layout(monkeypatch):
    monkeypatch.setattr(
        estimate,
        "estimate_table_description",
        lambda: {"table": "t", "location": "s3://bucket/t/", "metadata_location": None},
    )
    monkeypatch.setattr(
        estimate,
        "_list_data_files",
        lambda location: iter([("bucket", "t/data/other/f.parquet", 1.0)]),
    )
    with pytest.raises(RuntimeError, match="Stop and ask"):
        estimate.estimate_scan_preview("2025-01")


def test_lower_case_column_names_from_athena():
    raw = pandas.DataFrame(
        {
            "site_id": [7],
            "t_stamp": pandas.to_datetime(["2025-01-01 02:00"]),
            "uncurtailed_p": [1.5],
        }
    )
    frame = estimate._to_estimate_frame(raw)
    assert frame["available_power_estimate"].tolist() == [1.5]
    assert frame["t_aest"].iloc[0] == pandas.Timestamp("2025-01-01 12:00")
