"""
Curtailment attribution (no data needed).

1. The worked examples (hand values rounded to 0.1 point).
2. Properties that must hold for any interval: every split adds up to the
   joint loss, nothing is negative, the over/under identity, ties.
3. Clipping and measured vs required reactive power.
"""

import math

import numpy
import pytest

from vv_vw_joint.lib.attribution import (
    ATTRIBUTION_METHODS,
    attribute_curtailment,
    attribute_from_requirement,
    energy_totals_kwh,
)
from vv_vw_joint.lib.joint_requirement import joint_requirement
from vv_vw_joint.lib.reference_cases import attribution_example_table
from vv_vw_joint.lib.settings import NO_TOLERANCE

HAND_ROUNDING = 0.05 + 1e-6  # percentage points
EXAMPLES = attribution_example_table()


# ---------------------------------------------------------------------------
# 1. Worked examples
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "row",
    EXAMPLES.to_dict("records"),
    ids=lambda row: f"{row['voltage']}V-{row['available_percent']}",
)
def test_worked_example(row):
    pairs = {
        "binding_limit_volt_var_percent": "model_binding_limit_volt_var_percent",
        "binding_limit_volt_watt_percent": "model_binding_limit_volt_watt_percent",
        "volt_var_alone_percent": "model_volt_var_alone_percent",
        "volt_watt_alone_percent": "model_volt_watt_alone_percent",
        "joint_loss_percent": "model_joint_percent",
    }
    for hand, model in pairs.items():
        assert abs(row[model] - row[hand]) <= HAND_ROUNDING, (
            hand,
            row[model],
            row[hand],
        )


def test_sensitivities_at_254_4_volts():
    """A = 100%: circle 87.7, cap 84.0."""
    row = EXAMPLES.loc[
        (EXAMPLES["voltage"] == 254.4) & (EXAMPLES["available_percent"] == 100)
    ].iloc[0]
    circle = 100 * math.sqrt(1 - 0.48**2)
    cap = 100 * (1 - (0.8 / 7) * 1.4)
    assert row["model_volt_var_first_volt_var_percent"] == pytest.approx(100 - circle)
    assert row["model_volt_var_first_volt_watt_percent"] == pytest.approx(circle - cap)
    assert row["model_volt_watt_first_volt_watt_percent"] == pytest.approx(100 - cap)
    assert row["model_volt_watt_first_volt_var_percent"] == pytest.approx(0.0, abs=1e-9)
    assert row["model_equal_sharing_volt_var_percent"] == pytest.approx(
        (100 - circle) / 2
    )
    assert row["model_equal_sharing_volt_watt_percent"] == pytest.approx(
        (100 - cap) - (100 - circle) / 2
    )
    assert row["model_alone_overlap_percent"] == pytest.approx(100 - circle)


# ---------------------------------------------------------------------------
# 2. Properties on a grid of intervals
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def grid():
    random = numpy.random.default_rng(4777)
    count = 5000
    available = random.uniform(0.0, 1.0, count)
    circle = random.uniform(0.5, 1.0, count)
    volt_watt = random.uniform(0.2, 1.0, count)
    measured = random.uniform(0.0, 1.1, count)
    frame = attribute_curtailment(
        available, circle, volt_watt, measured_active_power=measured
    )
    return frame


@pytest.mark.parametrize("method", ATTRIBUTION_METHODS)
def test_every_split_adds_up_to_the_joint_loss(grid, method):
    total = grid[f"{method}_volt_var_loss"] + grid[f"{method}_volt_watt_loss"]
    numpy.testing.assert_allclose(total, grid["joint_loss"], atol=1e-12)


def test_no_negative_values(grid):
    loss_columns = [
        column
        for column in grid.columns
        if column.endswith("_loss")
        or column
        in (
            "joint_loss",
            "alone_overlap",
            "over_curtailment",
            "should_have_curtailed_but_did_not",
            "measured_above_available",
        )
    ]
    assert (grid[loss_columns] >= -1e-12).all().all()


def test_over_and_under_curtailment_identity(grid):
    left = grid["available_power"] - grid["measured_active_power"]
    right = (
        grid["joint_loss"]
        + grid["over_curtailment"]
        - grid["should_have_curtailed_but_did_not"]
        - grid["measured_above_available"]
    )
    numpy.testing.assert_allclose(left, right, atol=1e-12)


def test_binding_limit_gives_everything_to_the_lower_limit():
    frame = attribute_curtailment([1.0, 1.0], [0.8, 0.9], [0.9, 0.8])
    numpy.testing.assert_allclose(frame["binding_limit_volt_var_loss"], [0.2, 0.0])
    numpy.testing.assert_allclose(frame["binding_limit_volt_watt_loss"], [0.0, 0.2])


def test_tie_is_split_half_and_half():
    frame = attribute_curtailment(1.0, 0.8, 0.8).iloc[0]
    assert frame["binding_limit_volt_var_loss"] == pytest.approx(0.1)
    assert frame["binding_limit_volt_watt_loss"] == pytest.approx(0.1)


def test_missing_estimate_gives_missing_losses():
    frame = attribute_curtailment(numpy.nan, 0.8, 0.9, measured_active_power=0.7).iloc[
        0
    ]
    assert math.isnan(frame["joint_loss"])
    assert math.isnan(frame["binding_limit_volt_var_loss"])
    assert math.isnan(frame["over_curtailment"])


# ---------------------------------------------------------------------------
# 3. Clipping and the choice of reactive power
# ---------------------------------------------------------------------------
def test_clipping_is_not_counted_as_curtailment():
    """5 kW inverter, 5.5 kW estimate, 250.8 V, absorbing the curve (36%)."""
    requirement = joint_requirement(250.8, 4.6, -0.36 * 5.0, 5.0, NO_TOLERANCE, 5.5)
    attribution = attribute_from_requirement(
        requirement, 4.6, NO_TOLERANCE, rating=5.0
    ).iloc[0]
    circle = 5.0 * math.sqrt(1 - 0.36**2)
    assert attribution["clipped_power"] == pytest.approx(0.5)
    assert attribution["binding_limit_volt_var_loss"] == pytest.approx(5.0 - circle)
    assert attribution["binding_limit_volt_watt_loss"] == pytest.approx(0.0)


def test_measured_reactive_power_includes_over_response():
    """250.8 V, inverter absorbing 50% instead of 36%: 13.4 points as operated, 6.7 required."""
    settings = NO_TOLERANCE.with_changes(circle_reactive_power="both")
    requirement = joint_requirement(250.8, 0.85, -0.5, 1.0, settings, 1.0)
    attribution = attribute_from_requirement(requirement, 0.85, settings).iloc[0]
    assert attribution["binding_limit_volt_var_loss"] == pytest.approx(
        1 - math.sqrt(1 - 0.25)
    )
    assert attribution[
        "binding_limit_volt_var_loss_required_reactive_power"
    ] == pytest.approx(1 - math.sqrt(1 - 0.36**2))
    # "Each alone" always uses the curve Q.
    assert attribution["volt_var_alone_loss"] == pytest.approx(
        1 - math.sqrt(1 - 0.36**2)
    )


def test_energy_totals():
    requirement = joint_requirement(
        [254.4, 250.8],
        [0.84, 0.93],
        [-0.48, -0.36],
        5.0 / 5.0,
        NO_TOLERANCE,
        [1.0, 1.0],
    )
    attribution = attribute_from_requirement(requirement, [0.84, 0.93], NO_TOLERANCE)
    totals = energy_totals_kwh(attribution, NO_TOLERANCE)
    assert totals["joint_loss"] == pytest.approx(
        (attribution["joint_loss"].sum()) * 5 / 60
    )
    assert totals["intervals_with_estimate"] == 2
