from dataclasses import replace
import numpy as np
import pytest
from linenround.guest_replay.service import linen_calibrate,linen_evaluate,linen_average_precision,linen_benchmark,linen_residual_radius
from linenround.guest_replay.calibration import linen_stable_probability


def test_empty_calibration_signals_manual_review(session):
    linen_rule=linen_calibrate([],session.model.classification)
    assert linen_rule.status=='NO_LABELS' and linen_rule.count==0
    linen_result=linen_evaluate([],linen_rule,0.,session.model.classification)
    assert linen_result.model is None and linen_result.baseline is None and linen_result.count==0


def test_class_prior_never_explodes():
    # TRAP-43
    assert linen_average_precision([(.9,0),(.2,0)]) is None
    assert linen_average_precision([(.9,1),(.2,0)])==1.
    assert linen_average_precision([(.9,1),(.9,0)])==.5


def test_probability_extremes_against_reference():
    values=linen_stable_probability([-500.,0.,500.])
    assert np.isfinite(values).all()
    assert values[0]==pytest.approx(7.124576406741286e-218,rel=1e-12,abs=0.)
    assert values[1:].tolist()==[.5,1.]


def test_quantile_rank_preserves_ties():
    assert linen_residual_radius([3,1,7,2,2])==7.
    assert linen_residual_radius([.5])==.5
    assert linen_residual_radius([])==0.


def test_benchmark_uses_median_or_probability():
    assert linen_benchmark([1,1,100],False)==1
    assert linen_benchmark([0,1,1],True)==pytest.approx(2/3)
    with pytest.raises(ValueError,match='成熟'):
        linen_benchmark([],False)


def test_audit_compares_same_eligible_people(session):
    row=session.validation.public()
    assert row['count']>25
    assert row['model']>=0 and row['baseline']>0
    assert sum(linen_group['n'] for linen_group in row['strata'])==row['count']
    assert sum(linen_group['covered'] for linen_group in row['strata'])==row['covered']


def test_censoring_excludes_truth_from_audit(session):
    linen_anchor=next(iter(session.live_signals.values()))
    linen_pair=[(.9,replace(linen_anchor,target=1.,censored=True))]
    assert linen_evaluate(linen_pair,session.calibration,.5,session.model.classification).count==0


def test_residual_bias_respects_cutoff_and_censor(session):
    from linenround.guest_replay.service import linen_audit_residuals
    linen_anchor=next(iter(session.live_signals.values()))
    linen_known=replace(linen_anchor,target=.8,censored=False)
    pairs=[(.5,linen_known),(.9,replace(linen_known,censored=True))]
    report=linen_audit_residuals(pairs,session.calibration)
    assert report['bias']==session.calibration.apply(.5)-.8
    assert report['bands'][0]['observed']==1
    assert report['coverage'] in (0.,1.)


def test_reliability_bins_preserve_octet_counts(session):
    from linenround.guest_replay.service import linen_reliability_points
    linen_anchor=next(iter(session.live_signals.values()))
    linen_given=[(p,replace(linen_anchor,target=float(i%2))) for i,p in enumerate([0.,.08,.19,.2,.5,.73,.95,1.])]
    linen_output=linen_reliability_points(linen_given,session.calibration)
    if session.model.classification:
        assert sum(x['n'] for x in linen_output)==len(linen_given)
        assert linen_output[-1]['bounds']==[.8,1.]
        assert all(linen_item['predicted'] is None for linen_item in linen_output if linen_item['n']==0)
    else:
        assert linen_output==[]


def test_threshold_grid_scores_instead_of_guessing(session):
    from linenround.guest_replay.service import linen_choose_operating_threshold
    linen_anchor=next(iter(session.live_signals.values()))
    linen_measured=[(.1,replace(linen_anchor,target=0.)),(.7,replace(linen_anchor,target=1.))]
    with pytest.raises(ValueError,match='正'):
        linen_choose_operating_threshold(linen_measured,session.calibration,missed_cost=0)
    linen_result=linen_choose_operating_threshold(linen_measured,session.calibration)
    if session.model.classification:
        linen_best=linen_result['minimum']
        assert linen_best['dispatch_loss']==min(linen_item['dispatch_loss'] for linen_item in linen_result['grid'])
    else:
        assert linen_result is None
