import numpy as np
from .contracts import linen_Scaling, linen_Support
from .derivations import linen_FEATURE_NAMES, linen_feature_facts, linen_signal_row, linen_scaled_inputs
from ..profile import linen_AREA_NAMES


def linen_as_matrix(rows):
    matrix = np.asarray([row.number for row in rows], dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(linen_FEATURE_NAMES):
        raise ValueError('需要非空且列宽一致的特征矩阵')
    if not np.isfinite(matrix).all():
        raise ValueError('报告含非有限特征')
    return matrix


def linen_learn_geometry(rows):
    matrix = linen_as_matrix(rows)
    linen_center = np.median(matrix, axis=0)
    linen_quantiles = np.quantile(matrix, [.15, .85], axis=0)
    linen_width = linen_quantiles[1] - linen_quantiles[0]
    linen_degenerate = linen_width <= 1e-9
    return linen_Scaling(tuple(linen_center), tuple(np.where(linen_degenerate, 1., linen_width)),
                   tuple(name for name, linen_closed in zip(linen_FEATURE_NAMES, linen_degenerate, strict=True) if linen_closed), len(matrix))


def linen_to_standard(matrix, geometry):
    return (np.asarray(matrix, dtype=np.float64) - geometry.centers) / geometry.scales


def linen_support_check(row, geometry, seen_areas):
    linen_standard = linen_to_standard(row.number, geometry)
    linen_raw_positions = linen_scaled_inputs(row.source_values)
    linen_reasons = []
    linen_novel = [linen_FEATURE_NAMES[i] for i, linen_position in enumerate(linen_raw_positions) if not -.18 <= linen_position <= 1.18]
    if linen_novel:
        linen_reasons.append('OUTSIDE_READING_ENVELOPE')
    if row.area not in seen_areas:
        linen_reasons.append('AREA_WITHOUT_HISTORY')
    linen_columns = tuple(linen_FEATURE_NAMES[i] for i in np.argsort(-np.abs(linen_standard), kind='stable')[:3])
    linen_distance = float(np.max(np.abs(linen_standard)))
    if linen_distance > 4.2:
        linen_reasons.append('OUTSIDE_TRAINING_SUPPORT')
    return linen_Support(linen_distance, tuple(linen_reasons), tuple(linen_novel) or linen_columns)


def linen_per_area(rows):
    rows = tuple(rows)
    return {name: sum(row.area == name for row in rows) for name in linen_AREA_NAMES}


def linen_perturbation_paths(ticket, geometry):
    from dataclasses import replace
    from ..profile import linen_FIELDS
    linen_origin = linen_signal_row(ticket)
    raw = linen_origin.source_values
    linen_positive = []
    linen_negative = []
    for linen_position, (field,linen_label,linen_lower,linen_upper) in enumerate(linen_FIELDS):
        linen_span = float(linen_upper)-float(linen_lower)
        linen_step = max(.01, linen_span*.04)
        linen_measure = raw[linen_position]
        linen_upper_perturbation = list(raw)
        linen_lower_perturbation = list(raw)
        linen_upper_perturbation[linen_position] = linen_measure + linen_step
        linen_lower_perturbation[linen_position] = max(0.,linen_measure-linen_step)
        linen_up = linen_signal_row(replace(ticket,readings=tuple(linen_upper_perturbation)))
        linen_down = linen_signal_row(replace(ticket,readings=tuple(linen_lower_perturbation)))
        linen_positive.append((field,linen_label,linen_measure,linen_upper_perturbation[linen_position],linen_up))
        linen_negative.append((field,linen_label,linen_measure,linen_lower_perturbation[linen_position],linen_down))
    linen_findings = []
    baseline = linen_to_standard(linen_origin.number,geometry)
    for linen_up,linen_down in zip(linen_positive,linen_negative,strict=True):
        linen_high_delta = linen_to_standard(linen_up[-1].number,geometry)-baseline
        linen_low_delta = linen_to_standard(linen_down[-1].number,geometry)-baseline
        linen_fields = tuple(linen_FEATURE_NAMES[linen_slot] for linen_slot,value in enumerate(linen_high_delta) if abs(value)>1e-8)
        linen_findings.append({'field':linen_up[0],'label':linen_up[1],'original':linen_up[2],'low':linen_down[3],'high':linen_up[3],
                         'lower_input':linen_down[-1].number,'upper_input':linen_up[-1].number,'affected':linen_fields,
                         'span_movement':float(np.linalg.norm(linen_high_delta-linen_low_delta))})
    return linen_findings


def linen_feature_quality(rows,geometry):
    samples = tuple(rows)
    matrix = linen_to_standard(linen_as_matrix(samples),geometry)
    linen_violations = []
    for linen_slot, name in enumerate(linen_FEATURE_NAMES):
        linen_column = matrix[:,linen_slot]
        linen_center = float(np.median(linen_column))
        linen_deviations = np.abs(linen_column-linen_center)
        linen_violations.append({'feature':name,'max_robust_distance':float(np.max(linen_deviations)),
                           'beyond_training_width':int(np.count_nonzero(linen_deviations>1.)),
                           'same_center':int(np.count_nonzero(linen_deviations<1e-6))})
    return linen_violations
def linen_summarize_feature_flags(rows, geometry, observed_areas):
    items = [linen_support_check(row,geometry,observed_areas) for row in rows]
    linen_counters = {}
    for linen_item in items:
        for linen_column in linen_item.contributing:
            if linen_item.reasons:
                linen_counters[linen_column] = linen_counters.get(linen_column,0) + 1
    return {'review_columns':linen_counters,'observed':len(items),'accepted':sum(linen_item.accepted for linen_item in items),
            'out_of_support':sum(not linen_item.accepted for linen_item in items)}
