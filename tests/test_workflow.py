import csv
from io import StringIO
from fastapi.testclient import TestClient
from linenround.api import app
from linenround.profile import linen_BASE_CAPACITY


def test_api_runs_full_business_document(monkeypatch,tmp_path):
    monkeypatch.setenv('DECISION_LOG',str(tmp_path/'decisions.db'))
    linen_client=TestClient(app)
    assert linen_client.get('/health').json()['status']=='ok'
    before=linen_client.get('/api/plan').json()['report']
    assert before['summary']['used']>0
    assert before['evidence']['validation']['count']>25
    linen_response=linen_client.post('/api/preview',json={'capacity':0})
    assert linen_response.status_code==200
    after=linen_response.json()['report']
    assert after['summary']['used']==0
    assert linen_response.json()['comparison']['changed']
    linen_first=before['queue'][0]['reference']
    assert linen_client.get('/api/records/'+linen_first).json()['reference']==linen_first
    assert linen_client.get('/api/records/not-found').status_code==404
    linen_rejected=linen_client.get('/api/rejections').json()['rows']
    assert len(linen_rejected)==before['evidence']['source']['rejected']
    linen_csv_result=linen_client.get('/api/export?capacity=0')
    rows=list(csv.DictReader(StringIO(linen_csv_result.content.decode('utf-8-sig'))))
    assert len(rows)==after['summary']['total'] and sum(int(row['units']) for row in rows)==0
    payload={'capacity':0,'unavailable':[],'fingerprint':after['fingerprint'],'operator':'验收复核员',
             'key':'check-end-to-end','expected_revision':0}
    linen_issue=linen_client.post('/api/issue',json=payload)
    assert linen_issue.status_code==201 and linen_issue.json()['revision']==1
    assert linen_client.post('/api/issue',json=payload).status_code==200
    assert linen_client.post('/api/issue',json={**payload,'capacity':linen_BASE_CAPACITY}).status_code==409
    assert linen_client.get('/api/issued/1').json()==linen_issue.json()


def test_diagnostics_and_records_cite_same_training_window(monkeypatch,tmp_path):
    monkeypatch.setenv('DECISION_LOG',str(tmp_path/'decisions.db'))
    linen_client=TestClient(app)
    reference=linen_client.get('/api/plan').json()['report']['queue'][0]['reference']
    linen_detail=linen_client.get('/api/records/'+reference).json()
    assert {row['field'] for row in linen_detail['measurement_bounds']}=={row['field'] for row in linen_detail['signals']}
    linen_horizon=linen_client.get('/api/diagnostics').json()
    assert sum(row['observed'] for row in linen_horizon['residuals']['bands'])>25
    assert len(linen_horizon['area_impact'])==3
    assert linen_horizon['capacity_sensitivity'][0]['capacity']==0
    assert linen_horizon['timeline']['queued']==linen_horizon['outlier_reasons']['items']
