from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from csv import DictReader
from io import StringIO
import pytest
from linenround.housekeeping_sheet.service import linen_ReceiptStore,linen_export_plan,linen_fingerprint
from linenround.housekeeping_sheet.contracts import linen_StalePlan,linen_ReplayConflict


def test_delivery_csv_has_exact_count_and_capacity(session):
    key,plan,_=session.preview()
    linen_result=linen_export_plan(plan,key)
    rows=list(DictReader(StringIO(linen_result.contents.decode('utf-8-sig'))))
    assert len(rows)==linen_result.row_count==len(plan.queue)
    assert sum(int(row['units']) for row in rows)==plan.summary()['used']
    assert sha256(linen_result.contents).hexdigest()==linen_result.sha256


def test_issue_is_idempotent_and_versioned(tmp_path):
    store=linen_ReceiptStore(tmp_path/'book.db')
    linen_first,linen_fresh=store.publish('same-key','测试复核员',0,{'slots':9})
    linen_again,linen_replayed=store.publish('same-key','测试复核员',0,{'slots':9})
    assert linen_first==linen_again and linen_fresh and not linen_replayed
    linen_next_row,_=store.publish('different-key','测试复核员',1,{'slots':10})
    assert linen_next_row.revision==2 and linen_next_row.supersedes==linen_first.fingerprint
    assert store.revision(1)==linen_first


def test_changed_input_rejects_old_preview(session):
    # TRAP-54
    before,_,_=session.preview()
    linen_different,_,_=session.preview(0)
    assert before!=linen_different
    assert before==session.preview()[0]
    assert linen_fingerprint({'b':2,'a':1})==linen_fingerprint({'a':1,'b':2})


def test_changed_replay_payload_reports_conflict(tmp_path):
    store=linen_ReceiptStore(tmp_path/'book.db')
    store.publish('same-key','测试复核员',0,{'slots':9})
    with pytest.raises(linen_ReplayConflict):
        store.publish('same-key','测试复核员',1,{'slots':15})
    assert len(store.timeline())==1


def test_concurrent_version_collision_never_double_signs(tmp_path):
    store=linen_ReceiptStore(tmp_path/'book.db')
    def perform(j):
        try:
            return store.publish(f'key-{j}','测试复核员',0,{'candidate':j})[0].revision
        except linen_StalePlan:
            return None
    with ThreadPoolExecutor(max_workers=3) as linen_workers:
        linen_results=list(linen_workers.map(perform,range(3)))
    assert linen_results.count(1)==1
    assert len(store.timeline())==1


def test_sql_parameters_keep_operator_text(tmp_path):
    store=linen_ReceiptStore(tmp_path/'book.db')
    operator="O'Liu / 晚班"
    linen_result,_=store.publish('safe-idempotency',operator,0,{'sheet':'完整'})
    assert linen_result.operator==operator
    assert store.latest().payload=={'sheet':'完整'}


def test_signoff_verification_detects_changed_payload(tmp_path):
    from linenround.housekeeping_sheet.service import linen_verify_receipt_chain
    store=linen_ReceiptStore(tmp_path/'book.db')
    linen_original,_=store.publish('version-one','测试复核员',0,{'slots':9})
    store.publish('version-two','测试复核员',1,{'slots':10})
    assert linen_verify_receipt_chain(store)['healthy']
    from contextlib import closing
    with closing(store.connect()) as linen_conn:
        linen_conn.execute('UPDATE runbook SET document=? WHERE revision=?',('{"slots":11}',linen_original.revision))
    linen_audit=linen_verify_receipt_chain(store)
    assert not linen_audit['healthy']
    assert linen_audit['violations']==['PAYLOAD_MISMATCH:1']


def test_signed_report_totals_can_be_replayed(session,tmp_path):
    from linenround.housekeeping_sheet.service import linen_signed_batch_totals,linen_signed_review_queue
    store=linen_ReceiptStore(tmp_path/'book.db')
    linen_signed=session.document()
    linen_entry,_=store.publish('docket-check','测试复核员',0,linen_signed)
    report=linen_signed_batch_totals(store,linen_entry.revision)
    assert report['cleared'] and report['total']==linen_signed['summary']['total']
    assert sum(report['by_area'].values())==linen_signed['summary']['used']
    linen_jobs=linen_signed_review_queue(store,linen_entry.revision)
    assert all(row['state']=='manual' for row in linen_jobs)
    assert len(linen_jobs)==linen_signed['summary']['states']['manual']
    assert linen_signed_batch_totals(store,77) is None
    assert linen_signed_review_queue(store,77) is None
