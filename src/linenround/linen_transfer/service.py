from collections import Counter
from .contracts import linen_Placement
from .rules import linen_judge, linen_demand_and_limits
from .solver import linen_ranking, linen_reconcile
from ..profile import linen_AREA_NAMES


def linen_build_plan(candidates, budget, excluded=()):
    if not isinstance(budget, int) or isinstance(budget,bool) or not 0 <= budget <= 5000:
        raise ValueError('可用容量须为 0 至 5000 的整数')
    scope = set(excluded)
    if scope.difference(linen_AREA_NAMES):
        raise ValueError('不可用分区不存在')
    linen_remaining = budget
    quantities = Counter()
    placements = []
    linen_sequence = 0
    for linen_item in linen_ranking(candidates):
        if linen_item.reasons:
            linen_placement = linen_Placement(linen_item,'manual',0,None,linen_item.reasons)
        elif linen_item.area in scope:
            linen_placement = linen_Placement(linen_item,'held',0,None,('AREA_UNAVAILABLE',))
        elif linen_item.prediction < linen_item.cutoff:
            linen_placement = linen_Placement(linen_item,'monitor',0,None,('BELOW_ACTION_THRESHOLD',))
        elif linen_item.request > linen_remaining:
            linen_placement = linen_Placement(linen_item,'waiting',0,None,('CAPACITY_SHORTFALL',))
        else:
            linen_sequence += 1
            linen_remaining -= linen_item.request
            quantities[linen_item.area] += linen_item.request
            linen_placement = linen_Placement(linen_item,'scheduled',linen_item.request,linen_sequence,('CAPACITY_RESERVED',))
        placements.append(linen_placement)
    return linen_reconcile(placements,budget,quantities)


def linen_affected(before, after):
    linen_previous = {linen_item.candidate.reference: linen_item for linen_item in before.queue}
    if set(linen_previous) != {linen_item.candidate.reference for linen_item in after.queue}:
        raise ValueError('待比较方案不属于同一批单据')
    return [{'reference': linen_item.candidate.reference,'from': linen_previous[linen_item.candidate.reference].state,
             'to': linen_item.state, 'units_delta': linen_item.units-linen_previous[linen_item.candidate.reference].units}
            for linen_item in after.queue if linen_item.state != linen_previous[linen_item.candidate.reference].state or linen_item.units != linen_previous[linen_item.candidate.reference].units]


def linen_reserve_sensitivity(candidates, budget, scope):
    linen_pool = tuple(candidates)
    linen_scenarios = sorted({0, max(0,budget//2), budget, min(5000,budget+max(1,budget//4))})
    linen_previous = None
    linen_output = []
    for linen_tests in linen_scenarios:
        linen_projected = linen_build_plan(linen_pool,linen_tests,scope)
        linen_totals = linen_projected.summary()
        linen_winner = {linen_job.candidate.reference for linen_job in linen_projected.queue if linen_job.state=='scheduled'}
        linen_output.append({'capacity':linen_tests,'used':linen_totals['used'],'remaining':linen_totals['remaining'],
                       'routed':sorted(linen_winner),'gained':sorted(linen_winner-linen_previous) if linen_previous is not None else [],
                       'lost':sorted(linen_previous-linen_winner) if linen_previous is not None else []})
        linen_previous = linen_winner
    return linen_output


def linen_availability_impact(candidates, budget):
    linen_frozen = tuple(candidates)
    linen_actual = linen_build_plan(linen_frozen,budget)
    linen_studies = []
    for area in linen_AREA_NAMES:
        linen_withheld = linen_build_plan(linen_frozen,budget,[area])
        linen_changes = linen_affected(linen_actual,linen_withheld)
        linen_studies.append({'area':area,'released':linen_actual.remaining-linen_withheld.remaining,
                        'affected':len(linen_changes),'released_from_area':dict(linen_actual.area_usage)[area],
                        'newly_scheduled':sum(row['to']=='scheduled' and row['from']!='scheduled' for row in linen_changes)})
    return linen_studies
