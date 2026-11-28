from collections import defaultdict
from hashlib import sha256
from .contracts import linen_ImportBatch, linen_Rejection
from .parser import linen_InvalidRow, linen_parse_rows, linen_parse_ticket


def linen_reconcile_delivery(payload):
    linen_indexed = defaultdict(list)
    linen_quarantine = []
    linen_delivery_count = 0
    for row, header, values in linen_parse_rows(payload):
        linen_delivery_count += 1
        if tuple(values) == header:
            linen_quarantine.append(linen_Rejection(row, '', 'REPEATED_HEADER', '交付文件分段表头'))
            continue
        linen_candidate = values[header.index('reference')] if len(values) == len(header) else ''
        try:
            linen_record = linen_parse_ticket(row, header, values)
        except linen_InvalidRow as linen_error:
            linen_quarantine.append(linen_Rejection(row, linen_candidate[:48], linen_error.code, str(linen_error)))
        else:
            linen_indexed[linen_record.identity()].append(linen_record)
    linen_accepted = []
    for key, linen_versions in sorted(linen_indexed.items()):
        linen_branches = {linen_item.payload() for linen_item in linen_versions}
        if len(linen_branches) == 1:
            linen_accepted.append(linen_versions[0])
            linen_rejected = linen_versions[1:]
            code = 'REDELIVERY'
        else:
            linen_rejected = linen_versions
            code = 'REVISION_CONFLICT'
        for linen_record in linen_rejected:
            linen_quarantine.append(linen_Rejection(linen_record.row, key[0], code, f'修订 {key[1]}'))
    linen_result = linen_ImportBatch(tuple(linen_accepted), tuple(sorted(linen_quarantine, key=lambda linen_item: linen_item.row)),
                         linen_delivery_count, sha256(payload).hexdigest())
    if not linen_result.reconciles:
        raise ValueError('导入笔数未对平')
    return linen_result
