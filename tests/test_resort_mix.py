import math
from linenround.resort_mix.service import linen_fit_breaks,linen_hist_counts,linen_psi,linen_watch,linen_largest_contributors
from linenround.stay_signals.service import linen_signal_row


def test_constant_baseline_keeps_off_center_buckets():
    reference=[12.]*20
    cuts=linen_fit_breaks(reference)
    assert len(cuts)==2
    assert linen_hist_counts(reference,cuts).tolist()==[0,20,0]
    assert linen_hist_counts([11.,12.,15.],cuts).tolist()==[1,1,1]


def test_psi_empty_live_is_defined():
    assert linen_psi([0,15,5],[0,0,0])==0
    assert linen_psi([0,15,5],[0,15,5])==0


def test_psi_compares_known_distribution():
    expected=(8.5/10-1.5/10)*math.log(8.5/1.5)+(1.5/10-8.5/10)*math.log(1.5/8.5)
    assert math.isclose(linen_psi([1,8],[8,1]),expected)


def test_area_totals_are_reconciled(session):
    report=session.shift.public()
    assert sum(row['current'] for row in report['areas'])==report['live_count']
    assert sum(row['outside'] for row in report['areas'])==report['outside']
    assert all(sum(linen_entry['current_buckets'])==report['live_count'] for linen_entry in report['features'])


def test_missing_live_batch_does_not_raise_alarm(session):
    reference=[linen_signal_row(row) for row in session.replay.fit.booked]
    linen_empty=linen_watch(reference,(),session.geometry)
    assert linen_empty.level=='EMPTY' and linen_empty.reviewed==0
    assert all(value.divergence==0 for value in linen_empty.features)


def test_report_preserves_training_fences(session):
    reference=[linen_signal_row(row) for row in session.replay.fit.booked]
    linen_empty=linen_watch(reference,(),session.geometry)
    linen_full=linen_largest_contributors(session.shift,take=8)
    linen_limits={linen_entry.column:linen_entry.cuts for linen_entry in linen_empty.features}
    assert all(tuple(linen_entry['cuts'])==linen_limits[linen_entry['feature']] for linen_entry in linen_full)


def test_area_drill_down_preserves_only_same_work_area(session):
    from linenround.resort_mix.service import linen_conditional_population
    reference=session.training
    live=tuple(session.live_signals.values())
    report=linen_conditional_population(session.shift,reference,live)
    assert sum(row['source'] for row in report)==len(reference)
    assert sum(row['present'] for row in report)==len(live)
    for linen_subset in report:
        assert len(linen_subset['variables'])==8
        for linen_variable in linen_subset['variables']:
            assert linen_variable['excess']==linen_variable['conditional_psi']-linen_variable['global_psi']


def test_composition_variation_has_exact_limit(session):
    from linenround.resort_mix.service import linen_isolate_mix
    linen_full=session.training
    linen_left=linen_full[0].area
    linen_first=[linen_part for linen_part in linen_full if linen_part.area==linen_left]
    linen_rest=[linen_part for linen_part in linen_full if linen_part.area!=linen_left]
    assert linen_isolate_mix(linen_first,linen_rest)['balance']>0.999
    assert linen_isolate_mix(linen_first,linen_first)['balance']==0.
    assert linen_isolate_mix(linen_first,[])['focus'] is None


def test_reason_counters_match_ood_gate(session):
    from linenround.resort_mix.service import linen_paired_historical_reasons
    live=tuple(session.live_signals.values())
    values=linen_paired_historical_reasons(live,session.geometry,session.training)
    expected=session.shift.abnormal
    assert values['items']==len(live) and values['review']==expected
    assert values['furthest']>1
    assert sum(values['reasons'].values())>=expected
