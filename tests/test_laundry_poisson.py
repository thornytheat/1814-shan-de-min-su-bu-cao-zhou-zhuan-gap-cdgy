from dataclasses import replace
import numpy as np
import pytest
from linenround.laundry_poisson.service import linen_fit,linen_paired,linen_local_sensitivity
from linenround.laundry_poisson.diagnosis import linen_stable_slice,linen_error_band
from linenround.stay_signals.service import linen_signal_row


def test_batch_and_singleton_agree(session):
    # TRAP-53
    linen_result=linen_stable_slice(session.model,list(session.live_signals.values())[::2])
    assert linen_result['passed'] and linen_result['samples']>=10


def test_shape_validation_rejects_ragged_projection(session):
    with pytest.raises(ValueError,match='列数'):
        session.model.batch(np.ones((7,4)))
    with pytest.raises(ValueError,match='非有限'):
        session.model.batch(np.full((7,8), np.inf))
    assert session.model.batch(np.empty((0,8))).shape==(0,)


def test_model_parameter_signature_has_no_holdout(session):
    linen_matured=tuple(linen_signal_row(row) for row in session.replay.fit.booked)
    assert linen_fit(linen_matured).describe()==session.model.describe()
    linen_modified=replace(linen_matured[0],target=1.-linen_matured[0].target if session.model.classification else linen_matured[0].target+4)
    assert linen_fit((linen_modified,)+linen_matured[1:]).parameters['fit_sha256']!=session.model.parameters['fit_sha256']


def test_duplicate_fit_cannot_silently_change_weight(session):
    row=linen_signal_row(session.replay.fit.booked[0])
    with pytest.raises(ValueError,match='重复'):
        linen_fit([row]*13)


def test_sensitivity_matches_independent_probe(session):
    ticket=next(iter(session.live_signals.values()))
    linen_base=session.model.predict(ticket.number)
    linen_facts=linen_local_sensitivity(session.model,ticket)
    linen_revised=list(ticket.number)
    linen_revised[0]+=.04
    assert linen_facts[0]['difference']==pytest.approx(session.model.predict(linen_revised)-linen_base,abs=1e-8)
    assert len(linen_facts)==8


def test_training_error_summary_matches_paired_projection(session):
    rows=tuple(linen_signal_row(row) for row in session.replay.fit.booked)
    linen_actual=linen_error_band(session.model,rows)
    linen_comparison=[abs(linen_estimate-row.target) for linen_estimate,row in linen_paired(session.model,rows) if not row.censored]
    assert linen_actual['count']==len(linen_comparison)
    assert linen_actual['maximum']==max(linen_comparison)


def test_grouped_effects_match_raw_training(session):
    from linenround.laundry_poisson.service import linen_grouped_fit_effects
    linen_groups=linen_grouped_fit_effects(session.model,session.training)
    expected=sum(not linen_record.censored for linen_record in session.training)
    assert sum(linen_group['votes'] for linen_group in linen_groups)==expected
    for linen_group in linen_groups:
        assert linen_group['prediction_min']<=linen_group['prediction_max']
        assert linen_group['underestimate_count']+linen_group['overestimate_count']<=linen_group['votes']


def test_physical_bounds_equal_direct_scoring(session):
    from linenround.laundry_poisson.service import linen_measurement_uncertainty
    from linenround.stay_signals.service import linen_perturbation_paths
    linen_paths=linen_perturbation_paths(session.replay.live[0],session.geometry)
    linen_reported=linen_measurement_uncertainty(session.model,linen_paths)
    for linen_item,expected in zip(linen_reported,linen_paths,strict=True):
        linen_estimate=session.model.predict(expected['upper_input'])
        assert linen_item['forecast_at_high']==pytest.approx(linen_estimate,abs=1e-8)
        assert linen_item['forecast_at_high']-linen_item['forecast_at_low']==linen_item['marginal_difference']
    assert not linen_measurement_uncertainty(session.model,[])


def test_attribution_shares_reconcile(session):
    from linenround.laundry_poisson.service import linen_attribution_breakdown
    row=next(iter(session.live_signals.values()))
    linen_facts=linen_attribution_breakdown(session.model,row)
    linen_magnitudes=[abs(linen_item['difference']) for linen_item in linen_facts]
    assert linen_magnitudes==sorted(linen_magnitudes,reverse=True)
    expected=1 if any(linen_magnitudes) else 0
    assert sum(row['share'] for row in linen_facts)==pytest.approx(expected)
