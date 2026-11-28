from functools import lru_cache
from pathlib import Path
import os
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .workflow import Session,linen_DEFAULT_INPUT,linen_DEFAULT_CLOCK
from .profile import linen_TITLE,linen_ROLE,linen_DOCUMENT,linen_OUTCOME,linen_UNIT,linen_ACTION,linen_HOLD,linen_BASE_CAPACITY,linen_CAPACITY_LABEL,linen_AREA_NAMES,linen_BRIEF
from .housekeeping_sheet.service import linen_ReceiptStore, linen_export_plan, linen_verify_receipt_chain, linen_signed_batch_totals, linen_signed_review_queue
from .housekeeping_sheet.contracts import linen_ReplayConflict, linen_StalePlan

app = FastAPI(title=linen_TITLE,description=linen_BRIEF,version='1.0.0')
linen_WEB = Path(__file__).with_name('web')
app.mount('/assets',StaticFiles(directory=linen_WEB),name='assets')

class linen_Scenario(BaseModel):
    capacity: int = Field(default=linen_BASE_CAPACITY, strict=True, ge=0, le=5000)
    unavailable: list[str] = Field(default_factory=list, max_length=3)

class linen_Issue(linen_Scenario):
    fingerprint: str = Field(min_length=64,max_length=64)
    key: str = Field(min_length=4,max_length=96)
    operator: str = Field(min_length=1,max_length=64)
    expected_revision: int = Field(ge=0)

@lru_cache(maxsize=3)
def linen_from_disk(source,clock,source_mtime,clock_mtime):
    return Session(source,clock)


def current():
    try:
        source = Path(os.environ.get('BATCH_SOURCE',linen_DEFAULT_INPUT))
        clock = Path(os.environ.get('BATCH_CLOCK',linen_DEFAULT_CLOCK))
        return linen_from_disk(source,clock,source.stat().st_mtime_ns,clock.stat().st_mtime_ns)
    except (OSError,ValueError) as linen_error:
        raise HTTPException(status_code=422,detail=str(linen_error)) from linen_error


def linen_storage():
    linen_destination = Path(os.environ.get('DECISION_LOG','state/receipts.db'))
    linen_destination.parent.mkdir(parents=True,exist_ok=True)
    return linen_ReceiptStore(linen_destination)


def linen_preview(session,scenario):
    try:
        return session.document(scenario.capacity,scenario.unavailable)
    except ValueError as linen_error:
        raise HTTPException(status_code=422,detail=str(linen_error)) from linen_error

@app.get('/',response_class=HTMLResponse,include_in_schema=False)
def linen_workbench():
    return (linen_WEB/'index.html').read_text(encoding='utf-8')

@app.get('/health')
def linen_health():
    return {'status':'ok','project':'linenround'}

@app.get('/api/catalog')
def linen_catalog():
    return {'title':linen_TITLE,'role':linen_ROLE,'document':linen_DOCUMENT,'outcome':linen_OUTCOME,'unit':linen_UNIT,'action':linen_ACTION,
            'hold':linen_HOLD,'capacity':linen_BASE_CAPACITY,'capacity_label':linen_CAPACITY_LABEL,'areas':linen_AREA_NAMES,'brief':linen_BRIEF}

@app.get('/api/plan')
def linen_active_plan():
    report = current().document()
    linen_latest = linen_storage().latest()
    return {'report':report,'revision':linen_latest.revision if linen_latest else 0}

@app.post('/api/preview')
def scenario(request:linen_Scenario):
    session = current()
    return {'report':linen_preview(session,request),'comparison':session.difference(request.capacity,request.unavailable)}

@app.get('/api/records/{reference}')
def linen_record(reference:str):
    try:
        return current().explain(reference)
    except KeyError as linen_error:
        raise HTTPException(status_code=404,detail='本批没有该单据') from linen_error

@app.get('/api/evidence')
def linen_evidence():
    return current().evidence()

@app.get('/api/diagnostics')
def linen_diagnostics():
    return current().diagnostics()

@app.get('/api/rejections')
def linen_rejections():
    return {'rows':current().rejection_manifest()}

@app.get('/api/export')
def linen_file_export(capacity:Annotated[int,Query(ge=0,le=5000)]=linen_BASE_CAPACITY,
                unavailable:Annotated[list[str] | None,Query()]=None):
    try:
        key,plan,_ = current().preview(capacity,unavailable or ())
    except ValueError as linen_error:
        raise HTTPException(status_code=422,detail=str(linen_error)) from linen_error
    linen_file = linen_export_plan(plan,key)
    return Response(linen_file.contents,media_type='text/csv; charset=utf-8',headers={
        'Content-Disposition':f'attachment; filename="{linen_file.filename}"','X-Content-SHA256':linen_file.sha256})

@app.post('/api/issue')
def linen_issue(request:linen_Issue):
    report = linen_preview(current(),request)
    if report['fingerprint']!=request.fingerprint:
        raise HTTPException(status_code=409,detail='预览已变更，请重算后签发')
    try:
        linen_entry,linen_created = linen_storage().publish(request.key,request.operator,request.expected_revision,report)
    except (linen_StalePlan,linen_ReplayConflict) as linen_error:
        raise HTTPException(status_code=409,detail=str(linen_error)) from linen_error
    except ValueError as linen_error:
        raise HTTPException(status_code=422,detail=str(linen_error)) from linen_error
    return JSONResponse(linen_entry.public(),status_code=201 if linen_created else 200)

@app.get('/api/issued')
def linen_signed_index():
    linen_book = linen_storage()
    return {'history':linen_book.timeline(),'integrity':linen_verify_receipt_chain(linen_book)}

@app.get('/api/issued/{revision}/review')
def linen_signed_review(revision:int):
    linen_tasks=linen_signed_review_queue(linen_storage(),revision)
    if linen_tasks is None:
        raise HTTPException(status_code=404,detail='签发版本不存在')
    return {'review':linen_tasks}

@app.get('/api/issued/{revision}/totals')
def linen_signed_totals(revision:int):
    linen_result=linen_signed_batch_totals(linen_storage(),revision)
    if linen_result is None:
        raise HTTPException(status_code=404,detail='签发版本不存在')
    return linen_result

@app.get('/api/issued/{revision}')
def linen_signed_revision(revision:int):
    linen_result=linen_storage().revision(revision)
    if linen_result is None:
        raise HTTPException(status_code=404,detail='签发版本不存在')
    return linen_result.public()
