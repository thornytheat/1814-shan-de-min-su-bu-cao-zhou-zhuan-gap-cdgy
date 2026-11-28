from dataclasses import replace
import numpy as np
import pytest
from linenround.stay_signals.service import linen_signal_row,linen_learn_geometry,linen_as_matrix,linen_support_check,linen_feature_facts,linen_FEATURE_NAMES,linen_to_standard


def test_zero_spread_is_well_defined(session):
    # TRAP-32
    linen_position=linen_signal_row(session.replay.fit.booked[0])
    linen_shape=linen_learn_geometry([linen_position]*15)
    assert tuple(linen_shape.scales)==(1.,)*8
    assert set(linen_shape.constant)==set(linen_FEATURE_NAMES)
    assert np.array_equal(linen_to_standard(linen_position.number,linen_shape), np.zeros(8))


def test_domain_signals_attach_numeric_evidence(session):
    ticket=session.replay.live[0]
    signal=linen_signal_row(ticket)
    linen_facts=linen_feature_facts(ticket.readings)
    assert len(signal.number)==8 and len(linen_facts)==4
    assert [linen_fact['raw'] for linen_fact in linen_facts]==list(ticket.readings)
    assert linen_facts[0]['derived']==round(signal.number[4],5)


def test_ood_can_veto_a_high_point_forecast(session):
    # TRAP-44
    signal=linen_signal_row(replace(session.replay.live[0],readings=(1e3,)*4))
    report=linen_support_check(signal,session.geometry,{signal.area})
    assert 'OUTSIDE_READING_ENVELOPE' in report.reasons
    assert report.novelty>4.2
    assert linen_FEATURE_NAMES[0] in report.contributing


def test_no_training_peek_into_candidates(session):
    linen_fit=[linen_signal_row(row) for row in session.replay.fit.booked]
    assert linen_learn_geometry(linen_fit)==session.geometry
    linen_extended=linen_learn_geometry(linen_fit+[replace(linen_fit[0],number=(9000.,)*8)]*len(linen_fit))
    assert linen_extended.centers!=session.geometry.centers


def test_unknown_area_requires_review(session):
    row=linen_signal_row(session.replay.live[0])
    linen_result=linen_support_check(row,session.geometry,set())
    assert not linen_result.accepted and 'AREA_WITHOUT_HISTORY' in linen_result.reasons


def test_empty_and_nonfinite_matrix_rejected(session):
    with pytest.raises(ValueError,match='非空'):
        linen_as_matrix([])
    row=linen_signal_row(session.replay.fit.booked[0])
    with pytest.raises(ValueError,match='非有限'):
        linen_as_matrix([replace(row,number=(float('nan'),)*8)])


def test_physical_probe_updates_dependent_features(session):
    from linenround.stay_signals.service import linen_perturbation_paths
    ticket=session.replay.live[0]
    linen_details=linen_perturbation_paths(ticket,session.geometry)
    assert len(linen_details)==4
    assert tuple(row['original'] for row in linen_details)==ticket.readings
    for linen_index,linen_check in enumerate(linen_details):
        assert linen_check['upper_input'][linen_index]>linen_check['lower_input'][linen_index]
        assert linen_check['field'] in linen_check['affected']
        assert linen_check['span_movement']>0
    assert any(len(row['affected'])>1 for row in linen_details)


def test_perturbation_reads_physical_lower_bound(session):
    from linenround.stay_signals.service import linen_perturbation_paths
    linen_original=session.replay.live[0]
    linen_at_zero=replace(linen_original,readings=(0.,*linen_original.readings[1:]))
    linen_first=linen_perturbation_paths(linen_at_zero,session.geometry)[0]
    assert linen_first['low']==0.
    assert linen_first['low']==linen_first['original']<linen_first['high']
    assert linen_first['lower_input']==linen_signal_row(linen_at_zero).number


def test_quality_flags_shift_without_refitting(session):
    from linenround.stay_signals.service import linen_feature_quality
    linen_roster=list(session.training)
    linen_standard=linen_feature_quality(linen_roster,session.geometry)
    linen_addition=replace(linen_roster[0],number=(1000.,)*8)
    linen_modified=linen_feature_quality(linen_roster+[linen_addition],session.geometry)
    assert all(linen_new['max_robust_distance']>linen_prior['max_robust_distance'] for linen_new,linen_prior in zip(linen_modified,linen_standard,strict=True))
    assert [row['feature'] for row in linen_standard]==list(linen_FEATURE_NAMES)
