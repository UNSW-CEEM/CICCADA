"""The Stage 1 sensitivity without rules 3c and 3d, without Athena or data."""

import pandas
import pytest

from vv_vw_joint.lib import estimate, stage1_variant


def test_query_keeps_3a_3b_and_only_reports_3c_3d(monkeypatch):
    monkeypatch.setattr(stage1_variant, "mape_sites", lambda: [1, 2])
    sql = stage1_variant.variant_sql("2025-01", [1, 2, 3])
    where = sql.split("FROM structured_data_v2_flex_included sd")[1].split("),")[0]
    assert "sd.P_kw_norm_cs > 0.2 AND sd.GHI > 50" in where  # 3a, 3b kept
    assert "P_kw_norm > 0.05" not in where  # 3c not a filter
    assert "<= sd.P_kw_norm_cs" not in where  # 3d not a filter
    assert "AS passes_outcome_rules" in sql  # ... only reported
    assert "sd.site_id IN (1, 2)" in sql  # site 3 is not in the MAPE list
    assert (
        "(sd.year = 2024 AND sd.month = 12) OR (sd.year = 2025 AND sd.month = 1)" in sql
    )
    assert "INSERT" not in sql.upper() and "CREATE" not in sql.upper()
    with pytest.raises(ValueError):
        stage1_variant.variant_sql("2025-01", [3])


def test_pull_refuses_without_permission():
    with pytest.raises(PermissionError):
        stage1_variant.pull("2025-01", [1])


def test_rows_to_sources_and_parity(tmp_path, monkeypatch):
    from vv_vw_joint.lib import _paths

    monkeypatch.setattr(
        estimate,
        "cache_path",
        lambda month, source="stage1_ghi": tmp_path / f"{source}_{month}.parquet",
    )
    monkeypatch.setattr(_paths, "output_directory", lambda *a, **k: tmp_path)
    raw = pandas.DataFrame(
        {
            "SITE_ID": [1, 1, 1],
            "T_STAMP": pandas.to_datetime(
                ["2025-01-01 00:00", "2025-01-01 00:05", "2025-01-01 00:10"]
            ),
            "MODEL_PREDICTION_RAW": [2.0, 2.0, 2.0],
            "UNCURTAILED_P": [2.0, 3.0, 2.0],
            "PASSES_OUTCOME_RULES": [True, False, True],
        }
    )
    rows = stage1_variant._to_frame(raw)
    assert rows["t_aest"].iloc[0] == pandas.Timestamp("2025-01-01 10:00")
    # the cached Stage 1 estimate: the rows passing 3c and 3d
    rows.loc[
        rows["passes_outcome_rules"], ["site_id", "t_aest", "uncurtailed_p"]
    ].rename(columns={"uncurtailed_p": "available_power_estimate"}).to_parquet(
        tmp_path / "stage1_ghi_2025-01.parquet"
    )
    parity = stage1_variant.parity_with_cached("2025-01", rows)
    assert parity["rows in both"] == 2
    assert parity["only in the cached stage1_ghi"] == 0
    assert parity["largest difference (kW)"] == pytest.approx(0.0)
    assert parity["rows added by dropping 3c and 3d"] == 1
    stage1_variant.register("2025-01", rows, [1])
    floored = pandas.read_parquet(tmp_path / f"{stage1_variant.SOURCE}_2025-01.parquet")
    raw_saved = pandas.read_parquet(
        tmp_path / f"{stage1_variant.RAW_SOURCE}_2025-01.parquet"
    )
    assert floored["available_power_estimate"].tolist() == [2.0, 3.0, 2.0]
    assert raw_saved["available_power_estimate"].tolist() == [2.0, 2.0, 2.0]
