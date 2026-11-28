import numpy as np
from .contracts import linen_FeatureShift


def linen_hist_counts(values, cuts):
    linen_assignments = np.searchsorted(cuts, values, side='right')
    return np.bincount(linen_assignments, minlength=len(cuts)+1)


def linen_fit_breaks(values):
    if not len(values):
        raise ValueError('漂移参考窗为空')
    source = np.asarray(values, dtype=float)
    raw = np.quantile(source, [.10,.25,.5,.75,.90])
    if np.ptp(source)<1e-9:
        linen_center = float(source[0])
        return (linen_center-max(1e-8, abs(linen_center)*1e-7), linen_center+max(1e-8, abs(linen_center)*1e-7))
    return tuple(float(linen_bound) for linen_bound in np.unique(raw) if source.min() < linen_bound < source.max())


def linen_stabilized_distribution(counts):
    linen_padded = np.asarray(counts, dtype=float) + .5
    return linen_padded / linen_padded.sum()


def linen_psi(reference_counts, live_counts):
    if not sum(live_counts):
        return 0.0
    linen_ref = linen_stabilized_distribution(reference_counts)
    linen_new = linen_stabilized_distribution(live_counts)
    return float(np.sum((linen_new-linen_ref)*np.log(linen_new/linen_ref)))


def linen_column_shift(name, train, live):
    cuts = linen_fit_breaks(train)
    linen_old = linen_hist_counts(train, cuts)
    linen_new = linen_hist_counts(live, cuts)
    return linen_FeatureShift(name, linen_psi(linen_old,linen_new), len(train), len(live),
                        tuple(int(v) for v in linen_old), tuple(int(v) for v in linen_new), cuts)
