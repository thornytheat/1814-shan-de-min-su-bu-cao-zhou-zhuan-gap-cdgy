from io import StringIO
import csv
import pytest
from linenround.workflow import linen_DEFAULT_INPUT
from linenround.linen_note.service import linen_reconcile_delivery
from linenround.linen_note.parser import number,linen_timestamp,linen_InvalidRow


def test_delivery_conservation():
    linen_result = linen_reconcile_delivery(linen_DEFAULT_INPUT.read_bytes())
    assert linen_result.reconciles
    assert linen_result.delivery_count > 220
    assert len(linen_result.digest) == 64
    assert len({linen_entry.identity() for linen_entry in linen_result.rows}) == len(linen_result.rows)


def test_revision_collision_quarantines_both():
    # TRAP-14
    linen_batch = linen_reconcile_delivery(linen_DEFAULT_INPUT.read_bytes())
    linen_conflicts = [row for row in linen_batch.rejected if row.reason=='REVISION_CONFLICT']
    assert len(linen_conflicts)==2
    assert linen_conflicts[0].reference==linen_conflicts[1].reference
    assert all(linen_entry.reference!=linen_conflicts[0].reference for linen_entry in linen_batch.rows)


def test_duplicate_is_not_a_conflict():
    linen_batch = linen_reconcile_delivery(linen_DEFAULT_INPUT.read_bytes())
    linen_duplicate = next(row for row in linen_batch.rejected if row.reason=='REDELIVERY')
    linen_winning = [row for row in linen_batch.rows if row.reference==linen_duplicate.reference]
    assert len(linen_winning)==1 and linen_winning[0].row<linen_duplicate.row


def test_flexible_number_with_strict_groups():
    assert number('１,２３０.５','reading')==1230.5
    with pytest.raises(linen_InvalidRow,match='reading'):
        number('1,2','reading')
    with pytest.raises(linen_InvalidRow) as linen_error:
        number('NaN','outcome')
    assert linen_error.value.code=='NONFINITE_READING'


def test_explicit_offset_and_clock_order():
    assert linen_timestamp('2025-04-08T08:00+08:00','received')==linen_timestamp('2025-04-08T00:00Z','received')
    with pytest.raises(linen_InvalidRow) as linen_error:
        linen_timestamp('2025-04-08T08:00','received')
    assert linen_error.value.code=='BAD_TIMESTAMP'


def test_empty_schema_is_a_delivery_error():
    with pytest.raises(ValueError,match='列缺失'):
        linen_reconcile_delivery(b'unknown\n')


def test_reordered_header_preserves_payloads():
    source=list(csv.reader(StringIO(linen_DEFAULT_INPUT.read_text(encoding='utf-8-sig'))))[:9]
    linen_stream=StringIO(newline='')
    csv.writer(linen_stream).writerows([linen_entry[::-1] for linen_entry in source])
    linen_reversed_batch=linen_reconcile_delivery(linen_stream.getvalue().encode())
    linen_compare=StringIO(newline='')
    csv.writer(linen_compare).writerows(source)
    linen_original=linen_reconcile_delivery(linen_compare.getvalue().encode())
    assert [linen_entry.payload() for linen_entry in linen_reversed_batch.rows]==[linen_entry.payload() for linen_entry in linen_original.rows]


def test_utf8_bom_repeated_header_has_own_reason():
    linen_delivery = linen_reconcile_delivery(linen_DEFAULT_INPUT.read_bytes())
    linen_repeated = [linen_entry for linen_entry in linen_delivery.rejected if linen_entry.reason=='REPEATED_HEADER']
    assert len(linen_repeated)==1
    assert linen_repeated[0].row==linen_delivery.delivery_count+1
    assert linen_repeated[0].reference==''


def test_legacy_export_is_readable():
    linen_original = linen_DEFAULT_INPUT.read_text(encoding='utf-8-sig')
    expected = linen_reconcile_delivery(linen_original.encode('utf-8'))
    linen_legacy = linen_reconcile_delivery(linen_original.encode('gb18030'))
    assert linen_legacy.rows==expected.rows
    assert linen_legacy.rejected==expected.rejected
    assert linen_legacy.digest!=expected.digest


def test_event_receipt_protection():
    with linen_DEFAULT_INPUT.open(encoding='utf-8-sig',newline='') as source:
        linen_cols,linen_entry = [next(linen_feed) for linen_feed in [csv.reader(source),csv.reader(source)]]
    linen_entry[3]='2020-04-08T00:00Z'
    linen_output=StringIO(newline='')
    csv.writer(linen_output).writerows([linen_cols,linen_entry])
    linen_result=linen_reconcile_delivery(linen_output.getvalue().encode())
    assert linen_result.rejected[0].reason=='RECEIVED_BEFORE_EVENT'
    assert linen_result.reconciles and not linen_result.rows
