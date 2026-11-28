from statistics import mean, median
from .service import linen_paired


def linen_error_band(model, rows):
    linen_guesses = linen_paired(model,rows)
    linen_errors = sorted(abs(prediction-linen_record.target) for prediction,linen_record in linen_guesses if linen_record.target is not None and not linen_record.censored)
    if not linen_errors:
        return {'count':0,'mean':None,'median':None,'maximum':None}
    return {'count':len(linen_errors),'mean':mean(linen_errors),'median':median(linen_errors),'maximum':linen_errors[-1]}


def linen_stable_slice(model, rows):
    linen_bulk = linen_paired(model,rows)
    linen_worst = max((abs(prediction-model.predict(linen_item.number)) for prediction,linen_item in linen_bulk),default=0.)
    return {'samples':len(linen_bulk),'singleton_delta':linen_worst,'passed':linen_worst<=1e-8}
