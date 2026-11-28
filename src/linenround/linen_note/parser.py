import csv
import io
import math
import unicodedata
from datetime import datetime, timezone
from .contracts import linen_Record
from ..profile import linen_FIELDS, linen_AREA_NAMES, linen_CLASSIFICATION

linen_BASE_COLUMNS = ('reference', 'area', 'happened', 'received', 'revision', 'resolved', 'outcome', 'censored')
linen_SCHEMA = linen_BASE_COLUMNS + tuple(field[0] for field in linen_FIELDS)

class linen_InvalidRow(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def linen_timestamp(value, field):
    try:
        linen_result = datetime.fromisoformat(value.strip().replace('Z', '+00:00'))
        if linen_result.utcoffset() is None:
            raise ValueError('offset missing')
    except ValueError as linen_error:
        raise linen_InvalidRow('BAD_TIMESTAMP', field) from linen_error
    return linen_result.astimezone(timezone.utc)


def number(value, field):
    linen_normalized = unicodedata.normalize('NFKC', value).strip()
    if ',' in linen_normalized:
        linen_groups = linen_normalized.partition('.')[0].split(',')
        if not (1 <= len(linen_groups[0].lstrip('-+')) <= 3 and all(len(g) == 3 for g in linen_groups[1:])):
            raise linen_InvalidRow('BAD_NUMBER', field)
    try:
        linen_result = float(linen_normalized.replace(',', ''))
    except ValueError as linen_error:
        raise linen_InvalidRow('BAD_NUMBER', field) from linen_error
    if not math.isfinite(linen_result):
        raise linen_InvalidRow('NONFINITE_READING', field)
    return linen_result


def linen_decode(payload):
    for linen_encoding in ('utf-8-sig', 'gb18030'):
        try:
            return payload.decode(linen_encoding)
        except UnicodeDecodeError:
            pass
    raise ValueError('无法读取交付文件编码')


def linen_parse_rows(payload):
    rows = csv.reader(io.StringIO(linen_decode(payload), newline=''), strict=True)
    try:
        header = tuple(next(rows, ()))
        if len(set(header)) != len(header) or set(header) != set(linen_SCHEMA):
            raise ValueError('交付文件列缺失、重复或未知')
        for row, values in enumerate(rows, 2):
            yield row, header, values
    except csv.Error as linen_error:
        raise ValueError(f'CSV 格式错误，物理行 {rows.line_num}') from linen_error


def linen_parse_ticket(row, header, values):
    if len(values) != len(header):
        raise linen_InvalidRow('COLUMN_COUNT', str(len(values)))
    raw = dict(zip(header, values, strict=True))
    reference = raw['reference'].strip()
    if not reference or len(reference) > 48 or not all(c.isascii() and (c.isalnum() or c in '_-') for c in reference):
        raise linen_InvalidRow('BAD_REFERENCE', reference[:48])
    area = raw['area'].strip()
    if area not in linen_AREA_NAMES:
        raise linen_InvalidRow('UNKNOWN_AREA', area)
    linen_happened = linen_timestamp(raw['happened'], 'happened')
    linen_received = linen_timestamp(raw['received'], 'received')
    if linen_received < linen_happened:
        raise linen_InvalidRow('RECEIVED_BEFORE_EVENT', reference)
    linen_rev = raw['revision'].strip()
    if not linen_rev.isascii() or not linen_rev.isdecimal() or not 1 <= int(linen_rev) <= 9999:
        raise linen_InvalidRow('BAD_REVISION', reference)
    linen_resolved = linen_timestamp(raw['resolved'], 'resolved') if raw['resolved'].strip() else None
    linen_outcome = number(raw['outcome'], 'outcome') if raw['outcome'].strip() else None
    if linen_resolved is not None and linen_resolved < linen_happened:
        raise linen_InvalidRow('OUTCOME_BEFORE_EVENT', reference)
    if (linen_resolved is None) != (linen_outcome is None):
        raise linen_InvalidRow('UNPAIRED_OUTCOME', reference)
    if raw['censored'] not in ('0', '1') or (raw['censored'] == '1' and (linen_CLASSIFICATION or linen_outcome is None)):
        raise linen_InvalidRow('BAD_CENSORING', reference)
    if linen_outcome is not None and (linen_outcome < 0 or (linen_CLASSIFICATION and linen_outcome not in (0., 1.))):
        raise linen_InvalidRow('OUTCOME_RANGE', reference)
    readings = linen_parse_readings(raw)
    return linen_Record(reference, area, linen_happened, linen_received, int(linen_rev), linen_resolved, linen_outcome, readings, row, raw['censored']=='1')


def linen_parse_readings(raw):
    linen_checkout = number(raw['checkout'], 'checkout')
    if not 0 <= linen_checkout <= 272:
        raise linen_InvalidRow("READING_RANGE", '集中退房数')
    linen_linen_stock = number(raw['linen_stock'], 'linen_stock')
    if not 0 <= linen_linen_stock <= 248:
        raise linen_InvalidRow("READING_RANGE", '库内周转套')
    linen_van_gap = number(raw['van_gap'], 'van_gap')
    if not 0 <= linen_van_gap <= 168:
        raise linen_InvalidRow("READING_RANGE", '送回间隔')
    linen_room_mix = number(raw['room_mix'], 'room_mix')
    if not 0 <= linen_room_mix <= 133:
        raise linen_InvalidRow("READING_RANGE", '加床与套房档')
    return linen_checkout, linen_linen_stock, linen_van_gap, linen_room_mix
