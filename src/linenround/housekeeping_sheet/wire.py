import csv
import io
import json
from hashlib import sha256
from .contracts import linen_Export


def linen_canonical_json(payload):
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',',':'), allow_nan=False)


def linen_fingerprint(payload):
    return sha256(linen_canonical_json(payload).encode()).hexdigest()


def linen_cell(value):
    if isinstance(value, str) and value.startswith(('=', '+', '-', '@', '\t', '\r')):
        return "'"+value
    return value


def linen_export_plan(plan, reference):
    linen_buffer = io.StringIO(newline='')
    linen_writer = csv.writer(linen_buffer,lineterminator='\r\n')
    linen_writer.writerow(['reference','area','prediction','lower','upper','revision','state','units','resolution'])
    for linen_entry in plan.queue:
        linen_item = linen_entry.candidate
        linen_writer.writerow([linen_cell(linen_item.reference),linen_cell(linen_item.area),linen_item.prediction,*linen_item.band,linen_item.source_revision,
                         linen_entry.state,linen_entry.units,'|'.join(linen_entry.resolution)])
    linen_contents = linen_buffer.getvalue().encode('utf-8-sig')
    return linen_Export(linen_contents,'linenround-'+reference[:12]+'.csv',sha256(linen_contents).hexdigest(),len(plan.queue))
