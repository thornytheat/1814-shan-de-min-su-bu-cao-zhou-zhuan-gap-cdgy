from dataclasses import replace
from datetime import timedelta
from linenround.room_status.service import linen_for_decision, linen_revision_chain,linen_embargo_audit
from linenround.room_status.timeline import linen_visible_versions


def test_future_correction_cannot_reach_training(session):
    # TRAP-42
    linen_original=session.replay.fit.booked[0]
    linen_future=replace(linen_original,revision=99,received=session.clock.scored+timedelta(days=1),outcome=999.)
    linen_second=linen_for_decision(session.source.rows+(linen_future,),session.clock)
    assert linen_second.fit.booked==session.replay.fit.booked
    assert linen_second.calibration.booked==session.replay.calibration.booked
    assert linen_second.audit.booked==session.replay.audit.booked


def test_windows_never_share_an_identity(session):
    linen_groups=[session.replay.fit.row_keys(),session.replay.calibration.row_keys(),session.replay.audit.row_keys()]
    assert all(linen_groups[i].isdisjoint(linen_groups[j]) for i in range(len(linen_groups)) for j in range(i+1,len(linen_groups)))
    assert sum(map(len,linen_groups))==linen_embargo_audit(session.replay)['eligible']


def test_late_delivery_retained_in_report(session):
    linen_delays=[linen_reason for window in (session.replay.fit,session.replay.calibration,session.replay.audit) for _,linen_reason in window.excluded]
    assert 'LATE_DELIVERY' in linen_delays
    assert 'EMBARGO' in linen_delays
    assert 'LABEL_NOT_MATURE' in linen_delays


def test_revision_chain_marks_future_unavailable(session):
    linen_original=next(row for row in session.replay.live if row.revision>1)
    linen_history=linen_revision_chain(session.source.rows,linen_original.reference,session.clock.scored)
    assert [row['state'] for row in linen_history]==['已替代','使用中','未到达']
    assert linen_history[1]['revision']==linen_original.revision


def test_order_of_delivery_does_not_change_replay(session):
    linen_reversed_replay=linen_for_decision(reversed(session.source.rows),session.clock)
    assert linen_reversed_replay.fit.booked==session.replay.fit.booked
    assert linen_reversed_replay.live==session.replay.live


def test_event_and_receipt_must_both_be_visible(session):
    # TRAP-23
    linen_record=session.replay.live[0]
    linen_later=replace(linen_record,received=session.clock.scored+timedelta(minutes=1))
    assert not linen_visible_versions([linen_later],session.clock.scored)
    assert linen_visible_versions([linen_record],session.clock.scored)==(linen_record,)


def test_clock_reconciles_every_stored_revision(session):
    from linenround.room_status.service import linen_clock_diagnostics
    linen_total=linen_clock_diagnostics(session.source.rows,session.replay,session.clock)
    assert linen_total['total']==len(session.source.rows)
    assert linen_total['by_status']['FUTURE']>=1
    assert linen_total['by_status']['SUPERSEDED']>=1
    assert linen_total['queued']==len(session.replay.live)
    assert linen_total['changes'][0]['excluded_revision']==3


def test_comparison_replays_selected_document(session):
    from linenround.room_status.service import linen_cutoff_comparison
    ticket=next(linen_item for linen_item in session.replay.live if linen_item.revision==2)
    linen_result=linen_cutoff_comparison(session.source.rows,ticket.reference,session.clock.fit_end,session.clock.scored)
    assert linen_result['before'] is None
    assert linen_result['after']['revision']==2
    assert linen_result['changed']
    linen_same=linen_cutoff_comparison(session.source.rows,ticket.reference,session.clock.scored,session.clock.scored)
    assert linen_same['before']==linen_same['after']
    assert not linen_same['changed']


def test_overlapping_identity_removed_even_when_event_is_revised(session):
    from linenround.room_status.contracts import linen_Window
    from linenround.room_status.timeline import linen_drop_overlaps
    linen_record=session.replay.calibration.booked[0]
    window=linen_Window('later',(session.clock.fit_end,session.clock.calibration_end),(linen_record,),())
    after=linen_drop_overlaps(window,{linen_record.reference})
    assert after.count()==0
    assert after.excluded==((linen_record.reference,'ALREADY_SEEN'),)
