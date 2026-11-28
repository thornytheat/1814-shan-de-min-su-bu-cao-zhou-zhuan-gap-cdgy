from dataclasses import replace
import pytest
from linenround.linen_transfer.service import linen_build_plan,linen_affected,linen_demand_and_limits
from linenround.profile import linen_BASE_CAPACITY,linen_AREA_NAMES


def test_default_reservation_reconciles(session):
    # TRAP-24
    plan=linen_build_plan(session.candidates,linen_BASE_CAPACITY)
    linen_used=sum(linen_entry.units for linen_entry in plan.queue)
    assert linen_used>0
    assert linen_used+plan.remaining==linen_BASE_CAPACITY
    assert linen_used==sum(value for _,value in plan.area_usage)
    assert all(linen_entry.units in (0,linen_entry.candidate.request) for linen_entry in plan.queue)


def test_zero_capacity_has_no_phantom_reservations(session):
    linen_result=linen_build_plan(session.candidates,0)
    assert linen_result.remaining==0 and linen_result.summary()['used']==0
    assert 'scheduled' not in linen_result.summary()['states']
    assert linen_result.summary()['total']==len(session.candidates)


def test_rule_order_is_explicit_when_failures_overlap(session):
    # TRAP-19
    linen_force=replace(session.candidates[0],reasons=('HARD_REVIEW','SECOND_REASON'),prediction=0.)
    linen_item=linen_build_plan([linen_force],0,[linen_force.area]).queue[0]
    assert linen_item.state=='manual'
    assert linen_item.resolution==('HARD_REVIEW','SECOND_REASON')


def test_scope_changes_preserve_other_singletons(session):
    area=linen_AREA_NAMES[0]
    linen_narrow=linen_build_plan(session.candidates,linen_BASE_CAPACITY,[area])
    assert 'held' in linen_narrow.summary()['states']
    assert all(linen_entry.candidate.area!=area for linen_entry in linen_narrow.queue if linen_entry.state=='scheduled')


def test_reordering_does_not_reassign_capacity(session):
    linen_standard=linen_build_plan(session.candidates,linen_BASE_CAPACITY)
    linen_reversed_result=linen_build_plan(reversed(session.candidates),linen_BASE_CAPACITY)
    assert linen_standard==linen_reversed_result
    assert linen_affected(linen_standard,linen_reversed_result)==[]


def test_invalid_capacity_or_zone_fails_closed(session):
    for linen_bad in (-1,True,5001,3.5):
        with pytest.raises(ValueError,match='容量'):
            linen_build_plan(session.candidates,linen_bad)
    with pytest.raises(ValueError,match='分区'):
        linen_build_plan(session.candidates,0,['不存在'])


def test_domain_fixture_crosses_hold_rule(session):
    linen_checked=[linen_demand_and_limits(linen_item.readings,10.,(3.,18.)) for linen_item in session.replay.live]
    assert all(request>0 and linen_deadline>0 for request,linen_deadline,_,_,_ in linen_checked)
    assert any(linen_reasons for _,_,_,_,linen_reasons in linen_checked)


def test_capacity_sensitivity_matches_exact_counterfactual(session):
    from linenround.linen_transfer.service import linen_reserve_sensitivity
    linen_checkpoints=linen_reserve_sensitivity(session.candidates,linen_BASE_CAPACITY,())
    assert linen_checkpoints[0]['capacity']==0 and linen_checkpoints[0]['routed']==[]
    for before,after in zip(linen_checkpoints,linen_checkpoints[1:]):
        assert before['capacity']<after['capacity']
        assert after['used']+after['remaining']==after['capacity']
        assert len(set(after['routed']))==len(after['routed'])
        assert set(after['gained'])==set(after['routed'])-set(before['routed'])
        assert set(after['lost'])==set(before['routed'])-set(after['routed'])


def test_area_impact_accounts_for_reallocation(session):
    from linenround.linen_transfer.service import linen_availability_impact
    linen_default=linen_build_plan(session.candidates,linen_BASE_CAPACITY)
    for linen_result in linen_availability_impact(session.candidates,linen_BASE_CAPACITY):
        assert linen_result['released_from_area']==dict(linen_default.area_usage)[linen_result['area']]
        after=linen_build_plan(session.candidates,linen_BASE_CAPACITY,[linen_result['area']])
        assert linen_result['released']==linen_default.remaining-after.remaining
        assert linen_result['affected']==len(linen_affected(linen_default,after))
