from collections import defaultdict
from datetime import timedelta
from .contracts import linen_Window


def linen_visible_versions(records, at):
    linen_active = {}
    for linen_record in records:
        if linen_record.happened > at or linen_record.received > at:
            continue
        current = linen_active.get(linen_record.reference)
        if current is None or (linen_record.revision, linen_record.received) > (current.revision, current.received):
            linen_active[linen_record.reference] = linen_record
    return tuple(sorted(linen_active.values(), key=lambda ticket: (ticket.happened, ticket.reference)))


def linen_classify_interval(records, low, high, gap):
    linen_visible = linen_visible_versions(records, high)
    candidates = [linen_record for linen_record in linen_visible if low <= linen_record.happened < high]
    linen_exclusions = []
    linen_available = []
    for linen_item in candidates:
        linen_resolved = linen_item.resolved
        if linen_item.happened >= high - gap:
            linen_exclusions.append((linen_item.reference, 'EMBARGO'))
        elif linen_resolved is None or linen_resolved >= high:
            linen_exclusions.append((linen_item.reference, 'LABEL_NOT_MATURE'))
        else:
            linen_available.append(linen_item)
    linen_seen = {linen_item.reference for linen_item in candidates}
    linen_delayed = defaultdict(list)
    for linen_record in records:
        if linen_record.reference not in linen_seen and low <= linen_record.happened < high and linen_record.received > high:
            linen_delayed[linen_record.reference].append(linen_record)
    linen_exclusions.extend((key, 'LATE_DELIVERY') for key in sorted(linen_delayed))
    return tuple(linen_available), tuple(linen_exclusions)


def linen_make_window(records, name, low, high, gap):
    linen_staged, linen_exclusions = linen_classify_interval(records, low, high, gap)
    return linen_Window(name, (low, high), linen_staged, linen_exclusions)


def linen_drop_overlaps(window, keys):
    linen_flagged = tuple((linen_record.reference, 'ALREADY_SEEN') for linen_record in window.booked if linen_record.reference in keys)
    linen_remaining = tuple(linen_record for linen_record in window.booked if linen_record.reference not in keys)
    return linen_Window(window.position, window.dates, linen_remaining, window.excluded + linen_flagged)


def linen_outstanding(records, at, trained):
    keys = {linen_record.reference for linen_record in records if linen_record.happened <= at}
    linen_visible = linen_visible_versions(records, at)
    live = tuple(ticket for ticket in linen_visible if ticket.reference not in trained
                 and (ticket.resolved is None or ticket.resolved > at))
    linen_carried = tuple(sorted(keys.difference(ticket.reference for ticket in linen_visible)))
    return live, linen_carried
