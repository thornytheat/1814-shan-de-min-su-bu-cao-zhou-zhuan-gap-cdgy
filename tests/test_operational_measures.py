from linenround.stay_signals.derivations import linen_derive,linen_scaled_inputs
from linenround.linen_transfer.service import linen_demand_and_limits

import pytest

linen_READINGS = (18.0, 16.5, 11.5, 7.0)


def test_peak_checkout_at_working_midpoint():
    linen_actual = linen_derive(linen_READINGS)[4]
    assert linen_actual == pytest.approx(0.25)
    assert linen_scaled_inputs(linen_READINGS)[0] == pytest.approx(0.5)
    assert linen_derive(linen_READINGS)[0] == pytest.approx(0.5)

def test_clean_reserve_at_working_midpoint():
    linen_actual = linen_derive(linen_READINGS)[5]
    assert linen_actual == pytest.approx(0.25)
    assert linen_scaled_inputs(linen_READINGS)[1] == pytest.approx(0.5)
    assert linen_derive(linen_READINGS)[1] == pytest.approx(0.5)

def test_van_delay_at_working_midpoint():
    linen_actual = linen_derive(linen_READINGS)[6]
    assert linen_actual == pytest.approx(0.25)
    assert linen_scaled_inputs(linen_READINGS)[2] == pytest.approx(0.5)
    assert linen_derive(linen_READINGS)[2] == pytest.approx(0.5)

def test_bedding_multiplier_at_working_midpoint():
    linen_actual = linen_derive(linen_READINGS)[7]
    assert linen_actual == pytest.approx(0.25)
    assert linen_scaled_inputs(linen_READINGS)[3] == pytest.approx(0.5)
    assert linen_derive(linen_READINGS)[3] == pytest.approx(0.5)


def test_linen_transfer_independent_dimension_capacity():
    linen_required, linen_minutes, threshold, linen_rank, linen_flags = linen_demand_and_limits(linen_READINGS,11.,(4.,16.))
    assert linen_required == pytest.approx(6.779999999999999)
    assert linen_minutes == 35
    assert linen_required > 0 and linen_minutes > 0
    assert not linen_flags and linen_rank > 0

def test_stay_signals_source_boundaries():
    linen_floor, linen_ceiling = (2.0, 2.0, 2.0, 1.0), (34.0, 31.0, 21.0, 13.0)
    assert linen_scaled_inputs(linen_floor) == (0.,0.,0.,0.)
    assert linen_scaled_inputs(linen_ceiling) == (1.,1.,1.,1.)
    assert len(linen_derive(linen_floor)) == len(linen_derive(linen_ceiling)) == 8
