from collections import defaultdict
from statistics import mean, median
from .calibration import linen_calibrate, linen_residual_radius
from .contracts import linen_Validation


def linen_benchmark(labels, classification):
    linen_settled = [linen_label for linen_label in labels if linen_label is not None]
    if not linen_settled:
        raise ValueError('参考线缺少成熟结果')
    return mean(linen_settled) if classification else median(linen_settled)


def linen_average_precision(points):
    linen_total = sum(linen_actual == 1 for _, linen_actual in points)
    if not linen_total:
        return None
    linen_buckets = defaultdict(list)
    for linen_estimate, linen_actual in points:
        linen_buckets[linen_estimate].append(linen_actual)
    linen_considered = linen_retrieved = 0
    linen_result = 0.0
    for linen_score in sorted(linen_buckets, reverse=True):
        linen_group = linen_buckets[linen_score]
        linen_hits = int(sum(linen_group))
        linen_retrieved += linen_hits
        linen_considered += len(linen_group)
        linen_result += linen_hits / linen_total * linen_retrieved / linen_considered
    return linen_result


def linen_evaluate(pairs, mapping, baseline, classification):
    linen_by_area = defaultdict(list)
    for raw, row in pairs:
        if row.target is None or row.censored:
            continue
        linen_estimate = mapping.apply(raw)
        low, high = mapping.band(raw)
        linen_by_area[row.area].append((linen_estimate, row.target, low <= row.target <= high))
    rows = [linen_record for linen_group in linen_by_area.values() for linen_record in linen_group]
    linen_loss = lambda guess, linen_actual: (guess-linen_actual)**2 if classification else abs(guess-linen_actual)
    linen_strata = tuple({'area': area, 'n': len(records), 'loss': round(mean(linen_loss(e, y) for e, y, _ in records), 6),
                    'covered': sum(linen_covered for _, _, linen_covered in records)} for area, records in sorted(linen_by_area.items()))
    return linen_Validation('Brier' if classification else 'MAE',
                      mean(linen_loss(linen_estimate, linen_actual) for linen_estimate, linen_actual, _ in rows) if rows else None,
                      mean(linen_loss(baseline, linen_actual) for _, linen_actual, _ in rows) if rows else None,
                      len(rows), sum(y == 1 for _, y, _ in rows) if classification else 0,
                      sum(linen_overlap for _, _, linen_overlap in rows),
                      linen_average_precision([(e,y) for e,y,_ in rows]) if classification else None, linen_strata)


def linen_audit_residuals(pairs,calibration):
    from statistics import median
    residuals = [(calibration.apply(linen_score)-row.target,row.area) for linen_score,row in pairs
                 if row.target is not None and not row.censored]
    if not residuals:
        return {'median':None,'bias':None,'coverage':None,'bands':[]}
    linen_buckets = []
    for area in sorted({name for _,name in residuals}):
        linen_signed = [linen_error for linen_error,name in residuals if name==area]
        linen_inside = sum(abs(linen_error)<=calibration.radius+1e-12 for linen_error in linen_signed)
        linen_buckets.append({'area':area,'observed':len(linen_signed),'bias':mean(linen_signed),
                        'covered':linen_inside,'overestimate':sum(linen_error>0 for linen_error in linen_signed),
                        'underestimate':sum(linen_error<0 for linen_error in linen_signed)})
    linen_global_error = [linen_error for linen_error,_ in residuals]
    return {'median':median(linen_global_error),'bias':mean(linen_global_error),'bands':linen_buckets,
            'coverage':sum(row['covered'] for row in linen_buckets)/len(linen_global_error)}


def linen_reliability_points(pairs,mapping):
    linen_effective = [(mapping.apply(linen_score),row.target) for linen_score,row in pairs if row.target is not None and not row.censored]
    if not mapping.classification:
        return []
    linen_bins = [[] for _ in range(5)]
    for linen_projection,linen_actual in linen_effective:
        linen_bins[min(4,int(linen_projection*5))].append((linen_projection,linen_actual))
    linen_reliability = []
    for linen_index,points in enumerate(linen_bins):
        if points:
            linen_avg_pred = mean(prediction for prediction,_ in points)
            linen_rate = mean(linen_actual for _,linen_actual in points)
        else:
            linen_avg_pred = linen_rate = None
        linen_reliability.append({'bin':linen_index,'bounds':[linen_index/5,(linen_index+1)/5],'n':len(points),
                            'predicted':linen_avg_pred,'observed':linen_rate,
                            'gap':abs(linen_avg_pred-linen_rate) if points else None})
    return linen_reliability
def linen_choose_operating_threshold(pairs,mapping,missed_cost=3.,false_cost=1.):
    if min(missed_cost,false_cost)<=0:
        raise ValueError('复核成本须为正')
    if not mapping.classification:
        return None
    labels = [(mapping.apply(linen_score),linen_point.target) for linen_score,linen_point in pairs if not linen_point.censored and linen_point.target is not None]
    if len({linen_label for _,linen_label in labels})<2:
        return None
    linen_cases = []
    for linen_level in (.15,.25,.35,.45,.55,.65,.75,.85):
        linen_missed = sum(linen_score<linen_level and linen_observed==1 for linen_score,linen_observed in labels)
        linen_unnecessary = sum(linen_score>=linen_level and linen_observed==0 for linen_score,linen_observed in labels)
        linen_cases.append({'threshold':linen_level,'missed':linen_missed,'unnecessary':linen_unnecessary,
                      'dispatch_loss':missed_cost*linen_missed+false_cost*linen_unnecessary})
    return {'minimum':min(linen_cases,key=lambda linen_item:(linen_item['dispatch_loss'],linen_item['missed'],linen_item['threshold'])),'grid':linen_cases}
