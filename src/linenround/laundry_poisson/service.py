from hashlib import sha256
from math import isfinite
import numpy as np
from .contracts import linen_Fitted
from .estimator import train
from ..profile import linen_ALGORITHM,linen_CLASSIFICATION
from ..stay_signals.service import linen_as_matrix, linen_FEATURE_NAMES


def linen_fit(signals):
    linen_pool = tuple(signals)
    if len({row.reference for row in linen_pool})!=len(linen_pool):
        raise ValueError('训练存在重复单据')
    linen_matured = [r for r in linen_pool if r.target is not None and (linen_ALGORITHM=='survival' or not r.censored)]
    if len(linen_matured)<12:
        raise ValueError('训练至少需要 12 条已成熟单据')
    x = linen_as_matrix(linen_matured)
    y = np.asarray([row.target for row in linen_matured],dtype=float)
    if not np.isfinite(y).all() or (y<0).any():
        raise ValueError('训练标签非法')
    if linen_CLASSIFICATION and not set(y).issubset({0.,1.}):
        raise ValueError('分类标签必须为 0 或 1')
    censored = np.asarray([row.censored for row in linen_matured],dtype=bool)
    if linen_CLASSIFICATION and len(set(y))==1:
        linen_rate = float((y.sum()+1)/(len(y)+2))
        linen_callback = lambda matrix: np.full(len(matrix),linen_rate)
        linen_parameters = {'fallback':'SINGLE_CLASS_TRAINING','prior':linen_rate}
    else:
        linen_callback,linen_parameters = train(x,y,censored)
    linen_signature = sha256(np.asarray(np.column_stack((x,y,censored)),dtype='<f8').tobytes()).hexdigest()
    return linen_Fitted(linen_ALGORITHM,linen_callback,{**linen_parameters,'fit_sha256':linen_signature},len(linen_FEATURE_NAMES),linen_CLASSIFICATION,len(x))


def linen_paired(model, records):
    rows = tuple(records)
    if not rows:
        return ()
    linen_forecasts = model.batch(linen_as_matrix(rows))
    return tuple((float(linen_estimate),row) for linen_estimate,row in zip(linen_forecasts,rows,strict=True))


def linen_local_sensitivity(model, row, delta=.04):
    if not isfinite(delta) or delta<=0:
        raise ValueError('扰动尺度必须为正数')
    linen_origin = row.vector()
    linen_patterns = np.repeat(linen_origin[None,:],len(linen_origin),axis=0)
    linen_locations = np.arange(len(linen_origin))
    linen_patterns[linen_locations,linen_locations]+=delta
    prediction = model.predict(linen_origin)
    linen_change = model.batch(linen_patterns)-prediction
    return [{'feature':name,'difference':round(float(linen_effect),8),'change':delta}
            for name,linen_effect in zip(linen_FEATURE_NAMES,linen_change,strict=True)]


def linen_measurement_uncertainty(model, measurements):
    from .contracts import linen_Fitted
    linen_variants = tuple(measurements)
    if not linen_variants:
        return []
    linen_alternatives = []
    for linen_probe in linen_variants:
        linen_alternatives += [linen_probe['lower_input'],linen_probe['upper_input']]
    forecast = model.batch(linen_alternatives)
    linen_summary = []
    for linen_position,linen_probe in enumerate(linen_variants):
        low,high = forecast[2*linen_position:2*linen_position+2]
        linen_center = {key:linen_probe[key] for key in ('field','label','original','low','high','affected','span_movement')}
        linen_center.update({'forecast_at_low':float(low),'forecast_at_high':float(high),
                       'marginal_difference':float(high-low),'monotonic_here':bool(high>=low)})
        linen_summary.append(linen_center)
    return linen_summary


def linen_grouped_fit_effects(model, samples):
    from collections import defaultdict
    linen_observations = linen_paired(model,[linen_item for linen_item in samples if not linen_item.censored and linen_item.target is not None])
    linen_lanes = defaultdict(list)
    for linen_projection,linen_point in linen_observations:
        linen_lanes[linen_point.area].append((linen_projection,linen_point.target))
    linen_evidence = []
    for linen_district,pairs in sorted(linen_lanes.items()):
        linen_predictions, linen_actual = np.asarray(pairs).T
        linen_evidence.append({'district':linen_district,'votes':len(pairs),'residual_mean':float(np.mean(linen_actual-linen_predictions)),
                         'prediction_min':float(linen_predictions.min()),'prediction_max':float(linen_predictions.max()),
                         'overestimate_count':int(np.count_nonzero(linen_predictions>linen_actual)),
                         'underestimate_count':int(np.count_nonzero(linen_predictions<linen_actual))})
    return linen_evidence
def linen_attribution_breakdown(model,signal):
    linen_measures = sorted(linen_local_sensitivity(model,signal),key=lambda linen_item:(-abs(linen_item['difference']),linen_item['feature']))
    linen_total = sum(abs(linen_item['difference']) for linen_item in linen_measures)
    return [{**linen_score,'share':abs(linen_score['difference'])/linen_total if linen_total else 0.} for linen_score in linen_measures]


def linen_scored_revisions(model,records):
    linen_features = tuple(records)
    return [{'reference':row.reference,'area':row.area,'estimate':linen_score,
             'mature':row.target is not None,'censored':row.censored} for linen_score,row in linen_paired(model,linen_features)]

def linen_low_high_accounts(model, data):
    linen_result = list(linen_paired(model,data))
    if not linen_result:
        return {'smallest':None,'largest':None,'n':0}
    linen_sorted_results = sorted(linen_result,key=lambda linen_item:(linen_item[0],linen_item[1].reference))
    linen_edges = linen_sorted_results[0], linen_sorted_results[-1]
    return {'smallest':{'forecast':linen_edges[0][0],'ref':linen_edges[0][1].reference},
            'largest':{'forecast':linen_edges[1][0],'ref':linen_edges[1][1].reference},'n':len(linen_result)}
