from math import ceil, isfinite
from .contracts import linen_Candidate
from ..stay_signals.service import linen_feature_facts, linen_scaled_inputs


def linen_demand_and_limits(readings, prediction, band):
    linen_checkout, linen_linen_stock, linen_van_gap, linen_room_mix = linen_scaled_inputs(readings)
    linen_expected_linenround = prediction
    linen_requested_linenround = max(1,linen_expected_linenround*.48+3*linen_room_mix)
    linen_deadline_linenround = ceil(15+18*linen_checkout+21*linen_van_gap)
    linen_cutoff_linenround = 15.00 + .06 * linen_linen_stock
    linen_priority_linenround = linen_expected_linenround * (1 + .25*linen_linen_stock)

    linen_reasons = []
    if linen_van_gap>.83 and linen_linen_stock>.66:
        linen_reasons.append('WET_BUNDLE_QUARANTINE')
    if linen_room_mix>.83 and linen_linen_stock<.18:
        linen_reasons.append('ACCESSIBLE_ROOM_RESERVE')
    if linen_checkout>.88 and linen_van_gap>.72:
        linen_reasons.append('VAN_ROUTE_REVIEW')

    return (linen_requested_linenround, linen_deadline_linenround, linen_cutoff_linenround,
            linen_priority_linenround, tuple(linen_reasons))


def linen_judge(ticket, signal, mapping, support, model):
    raw = model.predict(signal.number)
    prediction = mapping.apply(raw)
    band = mapping.band(raw)
    if not isfinite(prediction):
        raise ValueError('预测应为有限值')
    request, linen_deadline, threshold, linen_priority, linen_errors = linen_demand_and_limits(ticket.readings, prediction, band)
    linen_reasons = linen_errors + support.reasons
    if mapping.status in {'NO_LABELS', 'SINGLE_CLASS', 'LOW_SUPPORT'}:
        linen_reasons += ('CALIBRATION_REVIEW',)
    return linen_Candidate(ticket.reference, ticket.area, round(prediction,6), tuple(round(v,6) for v in band),
                     max(1,ceil(request)), round(linen_priority,8), linen_reasons, threshold,
                     tuple(linen_feature_facts(ticket.readings)), linen_deadline, ticket.revision)
