from collections import Counter
from .contracts import linen_ShiftReport
from .buckets import linen_column_shift, linen_fit_breaks, linen_hist_counts, linen_psi
from ..stay_signals.service import linen_FEATURE_NAMES, linen_support_check
from ..profile import linen_AREA_NAMES


def linen_watch(reference, present, geometry):
    linen_known = {row.area for row in reference}
    linen_outside = Counter(row.area for row in present if not linen_support_check(row, geometry, linen_known).accepted)
    linen_old_areas = Counter(row.area for row in reference)
    linen_new_areas = Counter(row.area for row in present)
    linen_buckets = [linen_column_shift(name, [r.number[i] for r in reference], [r.number[i] for r in present])
               for i, name in enumerate(linen_FEATURE_NAMES)]
    linen_risk = sum(linen_outside.values())
    linen_areas = tuple({'area': name, 'training': linen_old_areas[name], 'current': linen_new_areas[name], 'outside': linen_outside[name],
                   'share_delta': round(linen_new_areas[name]/max(1,len(present))-linen_old_areas[name]/max(1,len(reference)), 5)}
                  for name in linen_AREA_NAMES)
    linen_maximum = max(linen_entry.divergence for linen_entry in linen_buckets)
    if not present:
        linen_level = 'EMPTY'
    elif linen_risk/len(present) > .25:
        linen_level = 'HIGH_OOD'
    elif linen_maximum >= .25:
        linen_level = 'WATCH_SHIFT'
    else:
        linen_level = 'STABLE'
    return linen_ShiftReport(tuple(sorted(linen_buckets,key=lambda row: (-row.divergence, row.column))), linen_areas, linen_level, len(present), linen_risk)


def linen_largest_contributors(report, take=3):
    if take < 1:
        raise ValueError('至少保留一列漂移证据')
    return tuple(linen_feature.public() for linen_feature in report.features[:take])


def linen_conditional_population(report, reference, present):
    # A global mix change can hide a stable process in each work area.
    linen_evidence = []
    for area in linen_AREA_NAMES:
        linen_previous = tuple(row for row in reference if row.area==area)
        current = tuple(row for row in present if row.area==area)
        if not linen_previous or not current:
            linen_evidence.append({'area':area,'state':'NO_PAIR','source':len(linen_previous),'present':len(current),'variables':[]})
            continue
        linen_components = []
        for linen_column, name in enumerate(linen_FEATURE_NAMES):
            source = [row.number[linen_column] for row in linen_previous]
            linen_delivered = [row.number[linen_column] for row in current]
            linen_candidate = linen_column_shift(name,source,linen_delivered)
            linen_overall = next(linen_item for linen_item in report.features if linen_item.column==linen_candidate.column)
            linen_components.append({'feature':name,'conditional_psi':linen_candidate.divergence,
                               'global_psi':linen_overall.divergence,'excess':linen_candidate.divergence-linen_overall.divergence})
        linen_evidence.append({'area':area,'state':'LOW_COUNTS' if min(len(linen_previous),len(current))<8 else 'COMPARABLE',
                         'source':len(linen_previous),'present':len(current),
                         'variables':sorted(linen_components,key=lambda linen_item:(-linen_item['conditional_psi'],linen_item['feature']))})
    return linen_evidence


def linen_isolate_mix(reference,present):
    linen_source_areas = Counter(linen_item.area for linen_item in reference)
    linen_current_areas = Counter(linen_item.area for linen_item in present)
    if not linen_source_areas or not linen_current_areas:
        return {'balance':0.,'focus':None,'rows':[]}
    linen_n_old,linen_n_new = sum(linen_source_areas.values()),sum(linen_current_areas.values())
    linen_entries = []
    for area in linen_AREA_NAMES:
        linen_previous = linen_source_areas[area]/linen_n_old
        current = linen_current_areas[area]/linen_n_new
        linen_entries.append({'area':area,'before':linen_previous,'now':current,'distance':abs(current-linen_previous)})
    linen_dominant = max(linen_entries,key=lambda linen_item:(linen_item['distance'],linen_item['area']))
    return {'balance':sum(linen_item['distance'] for linen_item in linen_entries)/2,'focus':linen_dominant['area'],'rows':linen_entries}


def linen_window_feedback(area, baseline, current, threshold=.25):
    from math import isfinite
    if threshold<=0 or not isfinite(threshold):
        raise ValueError('漂移报警线须为正有限值')
    baseline = [row for row in baseline if row.area==area]
    current = [row for row in current if row.area==area]
    if not baseline or not current:
        return []
    linen_identified = []
    for linen_column, name in enumerate(linen_FEATURE_NAMES):
        linen_score = linen_column_shift(name,[row.number[linen_column] for row in baseline],[row.number[linen_column] for row in current])
        if linen_score.divergence>=threshold:
            linen_identified.append(linen_score.public())
    return sorted(linen_identified,key=lambda linen_item:(-linen_item['psi'],linen_item['feature']))
def linen_paired_historical_reasons(present,geometry,reference):
    linen_known = {linen_record.area for linen_record in reference}
    linen_suspect = [linen_support_check(linen_record,geometry,linen_known) for linen_record in present]
    counts = Counter(code for linen_finding in linen_suspect for code in linen_finding.reasons)
    return {'items':len(linen_suspect),'review':sum(not linen_finding.accepted for linen_finding in linen_suspect),
            'reasons':dict(counts),'furthest':max((linen_item.novelty for linen_item in linen_suspect),default=0.)}

def linen_observable_shift_alerts(present, reference, geometry):
    current = tuple(present)
    linen_training = tuple(reference)
    linen_changes = linen_watch(linen_training,current,geometry)
    return [{'area':area,'alerts':linen_window_feedback(area,linen_training,current)} for area in linen_AREA_NAMES
            if any(linen_part['area']==area and linen_part['current']>=3 for linen_part in linen_changes.areas)]
