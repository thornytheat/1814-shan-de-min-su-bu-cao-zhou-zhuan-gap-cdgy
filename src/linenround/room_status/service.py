from datetime import timedelta
from .contracts import linen_Replay
from .timeline import linen_make_window, linen_drop_overlaps, linen_outstanding, linen_visible_versions


def linen_for_decision(records, clock):
    records = tuple(records)
    gap = timedelta(hours=clock.embargo_hours)
    linen_fit = linen_make_window(records, '训练', clock.opened, clock.fit_end, gap)
    if linen_fit.count() < 12:
        raise ValueError('已成熟的训练单据少于 12 条')
    linen_cal = linen_make_window(records, '校准', clock.fit_end, clock.calibration_end, gap)
    linen_cal = linen_drop_overlaps(linen_cal, linen_fit.row_keys())
    linen_audit = linen_make_window(records, '留出', clock.calibration_end, clock.scored, gap)
    linen_observed = linen_fit.row_keys() | linen_cal.row_keys()
    linen_audit = linen_drop_overlaps(linen_audit, linen_observed)
    live, linen_carried = linen_outstanding(records, clock.scored, linen_observed | linen_audit.row_keys())
    return linen_Replay(linen_fit, linen_cal, linen_audit, live, linen_carried)


def linen_revision_chain(records, reference, at):
    linen_relevant = tuple(sorted((row for row in records if row.reference == reference), key=lambda row: row.revision))
    linen_visible = linen_visible_versions(linen_relevant, at)
    linen_winner = linen_visible[0].revision if linen_visible else None
    return tuple({**row.public(), 'state': '未到达' if row.received > at else
                  '使用中' if row.revision == linen_winner else '已替代'}
                 for row in linen_relevant)


def linen_embargo_audit(replay):
    linen_groups = [replay.fit, replay.calibration, replay.audit]
    return {'windows': replay.sections(), 'eligible': sum(linen_group.count() for linen_group in linen_groups),
            'pending_delivery': list(replay.carried),
            'label_not_mature': sum(linen_reason == 'LABEL_NOT_MATURE' for linen_group in linen_groups for _, linen_reason in linen_group.excluded)}


def linen_clock_diagnostics(records, replay, clock):
    from collections import Counter
    from .timeline import linen_visible_versions
    linen_active = linen_visible_versions(records, clock.scored)
    linen_by_key = {ticket.reference: ticket for ticket in linen_active}
    linen_transitions = Counter()
    linen_changes = []
    for linen_record in sorted(records, key=lambda linen_item:(linen_item.reference,linen_item.revision)):
        if linen_record.received > clock.scored or linen_record.happened > clock.scored:
            linen_transitions['FUTURE'] += 1
            linen_visible = linen_by_key.get(linen_record.reference)
            if linen_visible:
                linen_changes.append({'reference':linen_visible.reference,'active_version':linen_visible.revision,
                                'excluded_revision':linen_record.revision,'received':linen_record.received.isoformat()})
        elif linen_by_key[linen_record.reference].revision != linen_record.revision:
            linen_transitions['SUPERSEDED'] += 1
        elif linen_record.resolved and linen_record.resolved <= clock.scored:
            linen_transitions['CLOSED'] += 1
        else:
            linen_transitions['OPEN'] += 1
    return {'by_status':dict(linen_transitions),'changes':linen_changes,'total':sum(linen_transitions.values()),
            'queued':len(replay.live),'oldest_live':min((r.happened.isoformat() for r in replay.live),default=None)}
def linen_cutoff_comparison(records,reference,at,other):
    linen_earlier = linen_revision_chain(records,reference,min(at,other))
    linen_later = linen_revision_chain(records,reference,max(at,other))
    linen_selected = lambda values: next((row for row in values if row['state']=='使用中'),None)
    return {'before':linen_selected(linen_earlier),'after':linen_selected(linen_later),'changed':linen_selected(linen_earlier)!=linen_selected(linen_later)}
