"""Breakdowns by site group (notebook 10), on invented sites and key files."""

import pandas
import pytest

from vv_vw_joint.lib import breakdowns, data


@pytest.fixture
def metadata(tmp_path, monkeypatch):
    (tmp_path / "OEM.csv").write_text(
        "manufacturer,m_id\nAlpha Inverters,M1\nBeta Power,M2\n"
    )
    (tmp_path / "DNSP.csv").write_text("dnsp,dnsp_id\nNorth Grid,DNSP_1\n")
    frame = pandas.DataFrame(
        {
            "site_id": [1, 2, 3, 4],
            "manufacturer": [
                "Alpha Inverters",
                "Beta Power",
                "Gamma Solar",
                "Alpha Inverters",
            ],
            "dnsp_name": ["North Grid", None, "North Grid", "South Wires"],
            "pv_install_date": ["2020-05-01", "2022-03-01", "2021-12-18", None],
            "state": ["NSW", "NSW", "VIC", None],
            "inverter_count": [1, 1, 2, 1],
            "dc_capacity_kw": [6.6, 5.0, 13.0, 8.0],
            "ac_capacity_kw": [5.0, 5.0, 10.0, 40.0],
        }
    )
    monkeypatch.setattr(data, "site_metadata", lambda: frame)
    return tmp_path


def test_attributes_are_de_identified(metadata):
    attributes = breakdowns.site_attributes(key_directory=metadata).set_index("site_id")
    assert attributes["manufacturer"].tolist() == ["M1", "M2", "unmapped", "M1"]
    assert attributes["dnsp"].tolist() == [
        "DNSP_1",
        "DNSP unknown",
        "DNSP_1",
        "unmapped",
    ]
    names = {
        "Alpha Inverters",
        "Beta Power",
        "Gamma Solar",
        "North Grid",
        "South Wires",
    }
    assert not names & set(attributes.astype(str).to_numpy().ravel())
    assert attributes["install_period"].tolist() == [
        "before 2021-12-18",
        "from 2021-12-18",
        "from 2021-12-18",  # the cut date itself counts as "from"
        "install date unknown",
    ]
    assert attributes.loc[4, "residential"] == "above 30 kW"
    assert attributes.loc[1, "dc_ac_ratio"] == "[1.3, inf)"


def test_conformance_and_curtailment_by_group(metadata):
    attributes = breakdowns.site_attributes(key_directory=metadata)
    verdicts = {
        "volt_var_required_response_rate_verdict": [
            "conformant",
            "non-conformant",
            "conformant",
            "not assessable",
        ],
        "volt_watt_required_response_rate_verdict": ["not assessable"] * 4,
    }
    results = pandas.DataFrame({"site_id": [1, 2, 3, 4], **verdicts})
    table = breakdowns.conformance_by(
        results, attributes, "manufacturer", minimum_assessable=2
    )
    name = "Volt-VAr, required response rate"
    assert table.loc["M1", f"{name}: assessable"] == 1
    assert table.loc["M1", f"{name}: note"] == "(few)"
    assert table.loc["all sites", f"{name}: conformant"] == 2
    assert table.loc["all sites", f"{name}: conformant share"] == pytest.approx(
        0.667, abs=1e-3
    )
    assert table.loc["all sites", "Volt-Watt, required response rate: assessable"] == 0
    curtailment = pandas.DataFrame(
        {
            "site_id": [1, 2, 3, 4],
            "n_with_estimate": [10, 0, 5, 5],
            "available_energy": [1000.0, 0.0, 500.0, 500.0],
            "measured_energy": [900.0, 0.0, 450.0, 450.0],
            "joint_loss": [10.0, 0.0, 5.0, 5.0],
            "binding_limit_volt_var_loss": [4.0, 0.0, 1.0, 1.0],
            "binding_limit_volt_watt_loss": [6.0, 0.0, 4.0, 4.0],
            "should_have_curtailed_but_did_not": [0.0, 0.0, 1.0, 0.0],
        }
    )
    energy = breakdowns.curtailment_by(curtailment, attributes, "install_period")
    assert energy.loc["all sites", "sites with an estimate"] == 3
    assert energy.loc["all sites", "required curtailment (MWh)"] == pytest.approx(0.02)
    assert energy.loc["before 2021-12-18", "required / available (%)"] == pytest.approx(
        1.0
    )


def test_group_column_also_in_the_results(metadata):
    results = pandas.DataFrame(
        {
            "site_id": [1, 2],
            "cohort": ["1P", "3P"],
            "volt_var_required_response_rate_verdict": ["conformant"] * 2,
            "volt_watt_required_response_rate_verdict": ["not assessable"] * 2,
        }
    )
    attributes = breakdowns.site_attributes(
        [1, 2], key_directory=metadata, cohorts=results
    )
    table = breakdowns.conformance_by(results, attributes, "cohort")
    assert list(table.index) == ["1P", "3P", "all sites"]


def test_frames_for_the_standard_plots(metadata):
    attributes = breakdowns.site_attributes(key_directory=metadata)
    results = pandas.DataFrame(
        {
            "site_id": [1, 2, 3, 4],
            "volt_var_required_response_rate_verdict": [
                "conformant",
                "non-conformant",
                "not assessable",
                "conformant",
            ],
            "volt_watt_required_response_rate_verdict": ["not assessable"] * 4,
        }
    )
    frame, labels = breakdowns.rate_frame({"pvlib_bom": results}, attributes)
    column = "volt_var_required_response_rate_verdict__pvlib_bom"
    assert frame[column].tolist()[:2] == [True, False]
    assert pandas.isna(frame[column].iloc[2])
    assert labels[column] == "Volt-VAr"
    assert frame["install_year"].iloc[0] == 2020
    curtailment = pandas.DataFrame(
        {
            "site_id": [1],
            "binding_limit_volt_var_loss": [2.0],
            "binding_limit_volt_watt_loss": [3.0],
            "measured_energy": [100.0],
        }
    )
    energy = breakdowns.curtailment_frame(curtailment, attributes)
    assert energy.loc[
        0, ["voltvar_kwh", "voltwatt_kwh", "generation_kwh"]
    ].tolist() == [2.0, 3.0, 100.0]
    assert energy.loc[0, "manufacturer"] == "M1"


def test_normalised_curtailment(metadata):
    attributes = breakdowns.site_attributes(key_directory=metadata)
    curtailment = pandas.DataFrame(
        {
            "site_id": [1, 2, 3],
            "n_with_estimate": [100, 100, 0],
            "available_energy": [10000.0, 5000.0, 0.0],
            "joint_loss": [100.0, 0.0, 0.0],
            "binding_limit_volt_var_loss": [25.0, 0.0, 0.0],
            "binding_limit_volt_watt_loss": [75.0, 0.0, 0.0],
            "months_with_data": [24, 12, 6],
        }
    )
    sites = breakdowns.site_normalised_curtailment(curtailment, attributes).set_index(
        "site_id"
    )
    assert sites.loc[1, "share_of_available"] == pytest.approx(1.0)
    assert sites.loc[1, "kwh_per_site_year"] == pytest.approx(
        50.0
    )  # 100 kWh over 2 years
    assert sites.loc[1, "kwh_per_kw_year"] == pytest.approx(10.0)  # 5 kW AC
    assert pandas.isna(sites.loc[3, "required_kwh"])  # no estimate
    table = breakdowns.normalised_curtailment_by(sites.reset_index(), "state")
    row = table.loc["all sites"]
    assert row["sites with an estimate"] == 2
    assert row["sites affected (%)"] == pytest.approx(50.0)
    assert row["required / available (%), pooled"] == pytest.approx(
        100 * 100 / 15000, abs=1e-3
    )
    assert row["  Volt-VAr share of it (%)"] == pytest.approx(25.0)
