from contextlib import closing
from datetime import datetime, timezone
import json
import sqlite3
from .contracts import linen_Receipt, linen_ReplayConflict, linen_StalePlan
from .wire import linen_canonical_json, linen_fingerprint, linen_export_plan


class linen_ReceiptStore:
    def __init__(self,path):
        self.path = str(path)
        with closing(self.connect()) as connection:
            connection.execute('''CREATE TABLE IF NOT EXISTS runbook(
                revision INTEGER PRIMARY KEY, key TEXT UNIQUE NOT NULL, fingerprint TEXT NOT NULL,
                operator TEXT NOT NULL, issued_at TEXT NOT NULL, document TEXT NOT NULL, supersedes TEXT)''')

    def connect(self):
        connection = sqlite3.connect(self.path,timeout=12,isolation_level=None)
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def hydrate(row):
        if row is None:
            return None
        return linen_Receipt(row['revision'],row['fingerprint'],row['operator'],row['issued_at'],
                       json.loads(row['document']),row['supersedes'])

    def latest(self):
        with closing(self.connect()) as connection:
            return self.hydrate(connection.execute('SELECT * FROM runbook ORDER BY revision DESC LIMIT 1').fetchone())

    def revision(self, number):
        with closing(self.connect()) as connection:
            return self.hydrate(connection.execute('SELECT * FROM runbook WHERE revision=?',(number,)).fetchone())

    def timeline(self):
        with closing(self.connect()) as connection:
            return [dict(row) for row in connection.execute(
                'SELECT revision, fingerprint,operator,issued_at,supersedes FROM runbook ORDER BY revision DESC')]

    def publish(self,key,operator,expected,content):
        operator = operator.strip()
        if not 4 <= len(key) <= 96 or not 1 <= len(operator) <= 64:
            raise ValueError('签发人或重放标识格式错误')
        identity = linen_fingerprint(content)
        with closing(self.connect()) as connection, connection:
            connection.execute('BEGIN IMMEDIATE')
            existing = self.hydrate(connection.execute('SELECT * FROM runbook WHERE key=?',(key,)).fetchone())
            if existing:
                if existing.fingerprint != identity or existing.operator != operator:
                    raise linen_ReplayConflict('重放标识已绑定其他内容')
                return existing, False
            current = self.hydrate(connection.execute('SELECT * FROM runbook ORDER BY revision DESC LIMIT 1').fetchone())
            version = current.revision if current else 0
            if expected != version:
                raise linen_StalePlan(f'当前签发版本为 {version}')
            issued = datetime.now(timezone.utc).isoformat()
            supersedes = current.fingerprint if current else None
            receipt = linen_Receipt(version+1,identity,operator,issued,content,supersedes)
            connection.execute('INSERT INTO runbook VALUES (?,?,?,?,?,?,?)',
                               (receipt.revision,key,identity,operator,issued,linen_canonical_json(content),supersedes))
            return receipt, True


def linen_verify_receipt_chain(store):
    linen_index = list(reversed(store.timeline()))
    linen_previous = None
    linen_issues = []
    for linen_counter, linen_descriptor in enumerate(linen_index,1):
        row = store.revision(linen_descriptor['revision'])
        if row.revision!=linen_counter:
            linen_issues.append(f'REVISION_GAP:{row.revision}')
        if row.supersedes!=linen_previous:
            linen_issues.append(f'SUPERSEDES_MISMATCH:{row.revision}')
        if row.fingerprint!=linen_fingerprint(row.payload):
            linen_issues.append(f'PAYLOAD_MISMATCH:{row.revision}')
        linen_previous = row.fingerprint
    return {'healthy':len(linen_issues)==0,'versions':len(linen_index),'last':linen_previous,'violations':linen_issues}


def linen_signed_batch_totals(store,revision):
    from collections import defaultdict
    row = store.revision(revision)
    if row is None:
        return None
    if not {'queue','summary'} <= row.payload.keys():
        raise ValueError('签发回执没有方案清单')
    linen_numbers = defaultdict(int)
    linen_state_count = defaultdict(int)
    linen_references = set()
    for linen_item in row.payload['queue']:
        if linen_item['reference'] in linen_references:
            raise ValueError('签发快照含同号单据')
        linen_references.add(linen_item['reference'])
        linen_numbers[linen_item['area']] += linen_item['units']
        linen_state_count[linen_item['state']] += 1
    source = row.payload['summary']
    linen_cons = source['used']==sum(linen_numbers.values()) and len(linen_references)==source['total']
    return {'revision':revision,'fingerprint':row.fingerprint,'cleared':linen_cons,
            'by_area':dict(linen_numbers),'states':dict(linen_state_count),'total':len(linen_references),
            'capacity':source['capacity'],'remaining':source['remaining']}


def linen_signed_review_queue(store,revision):
    linen_signed = store.revision(revision)
    if linen_signed is None:
        return None
    return sorted((linen_entry for linen_entry in linen_signed.payload['queue'] if linen_entry['state']=='manual'),
                  key=lambda linen_item:(linen_item['deadline'],linen_item['area'],linen_item['reference']))
