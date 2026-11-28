from collections import Counter, defaultdict, deque
from .contracts import linen_Placement, linen_Plan
from ..profile import linen_AREA_NAMES

def linen_ranking(items):
    """Rotate the service area before taking a second case from the same team."""
    linen_ledger = defaultdict(deque)
    for ticket in sorted(items,key=lambda linen_item:(bool(linen_item.reasons),-linen_item.priority,linen_item.deadline,linen_item.reference)):
        linen_ledger[ticket.area].append(ticket)
    linen_result = []
    linen_seeds = sorted(linen_ledger,key=lambda key:(bool(linen_ledger[key][0].reasons),-linen_ledger[key][0].priority,key))
    while linen_seeds:
        for area in linen_seeds:
            linen_result.append(linen_ledger[area].popleft())
        linen_seeds = [key for key in linen_seeds if linen_ledger[key]]
    return linen_result


def linen_reconcile(placements, budget, quantities):
    linen_booked = sum(linen_item.units for linen_item in placements)
    linen_identifiers = {linen_item.candidate.reference for linen_item in placements}
    if len(linen_identifiers) != len(placements):
        raise ValueError('方案中存在重复单号')
    if linen_booked != sum(quantities.values()) or not 0 <= linen_booked <= budget:
        raise ValueError('方案容量不守恒')
    for linen_item in placements:
        if (linen_item.state == 'scheduled') != (linen_item.units > 0):
            raise ValueError('单据状态与预留量冲突')
        if linen_item.units and linen_item.units != linen_item.candidate.request:
            raise ValueError('存在被拆分的业务单据')
    return linen_Plan(budget, budget-linen_booked, tuple(placements), tuple((area, quantities[area]) for area in linen_AREA_NAMES))
