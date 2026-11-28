import math
import numpy as np
from .contracts import linen_Calibration


def linen_stable_probability(logits):
    return np.exp(-np.logaddexp(0.0, -np.asarray(logits, dtype=float)))


def linen_observed_pairs(pairs):
    return [(forecast, row.target) for forecast, row in pairs if row.target is not None and not row.censored]


def linen_residual_radius(residuals):
    residuals = sorted(float(abs(linen_error)) for linen_error in residuals)
    if not residuals:
        return 0.0
    linen_rank = min(len(residuals), math.ceil((len(residuals) + 1) * .80))
    return residuals[linen_rank - 1]


def linen_calibrate(pairs, classification):
    linen_known = linen_observed_pairs(pairs)
    if not linen_known:
        return linen_Calibration(0., 1., 1. if classification else 0., 0, 'NO_LABELS', classification)
    linen_estimated, linen_measured = np.asarray(linen_known, dtype=float).T
    if classification and len(set(linen_measured)) < 2:
        return linen_Calibration(0., 1., linen_residual_radius(linen_estimated-linen_measured), len(linen_known), 'SINGLE_CLASS', classification)
    if len(linen_known) < 8:
        return linen_Calibration(0., 1., linen_residual_radius(linen_estimated-linen_measured), len(linen_known), 'LOW_SUPPORT', classification)
    if classification:
        linen_limited = np.clip(linen_estimated, 1e-6, 1.-1e-6)
        logits = np.log(linen_limited / (1-linen_limited))
        linen_alternatives = []
        for linen_temp in (.70, .85, 1., 1.15, 1.4, 1.8):
            linen_probabilities = linen_stable_probability(logits / linen_temp)
            linen_alternatives.append((float(np.mean((linen_probabilities-linen_measured)**2)), abs(linen_temp-1.), linen_temp))
        linen_temperature = min(linen_alternatives)[2]
        linen_shaped = linen_stable_probability(logits / linen_temperature)
        linen_spread = float(np.var(linen_shaped))
        linen_slope = float(np.clip(np.mean((linen_shaped-linen_shaped.mean()) * (linen_measured-linen_measured.mean())) / (linen_spread+.022), .50, 1.35))
        linen_bias = float((linen_measured.mean() - linen_slope * linen_shaped.mean())*.65)
        # Keep the exported calibrator affine in raw probability and compare on the calibrator window.
        linen_candidate = np.clip(linen_bias+linen_slope*linen_estimated, 0., 1.)
        if np.mean((linen_candidate-linen_measured)**2) >= np.mean((linen_estimated-linen_measured)**2):
            linen_bias, linen_slope, linen_candidate = 0., 1., linen_estimated
        return linen_Calibration(linen_bias, linen_slope, linen_residual_radius(linen_candidate-linen_measured), len(linen_known), 'AFFINE_VALIDATED', True)
    linen_bias = float(np.median(linen_measured-linen_estimated))
    return linen_Calibration(linen_bias, 1., linen_residual_radius(linen_measured-linen_estimated-linen_bias), len(linen_known), 'RESIDUAL_VALIDATED', False)
