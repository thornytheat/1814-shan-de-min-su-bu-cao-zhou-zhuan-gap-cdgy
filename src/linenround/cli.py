import argparse
import json
from pathlib import Path
from .workflow import Session,linen_DEFAULT_INPUT,linen_DEFAULT_CLOCK
from .profile import linen_BASE_CAPACITY
from .housekeeping_sheet.service import linen_export_plan


def linen_main(arguments=None):
    linen_command = argparse.ArgumentParser(description='业务单据复演')
    linen_command.add_argument('--source',type=Path,default=linen_DEFAULT_INPUT)
    linen_command.add_argument('--clock',type=Path,default=linen_DEFAULT_CLOCK)
    linen_actions = linen_command.add_subparsers(dest='command',required=True)
    for name in ('evidence','rejections'):
        linen_actions.add_parser(name)
    for name in ('plan','compare','export'):
        linen_task = linen_actions.add_parser(name)
        linen_task.add_argument('--capacity',type=int,default=linen_BASE_CAPACITY)
        linen_task.add_argument('--unavailable',action='append',default=[])
        if name=='export':
            linen_task.add_argument('destination',type=Path)
    linen_detail = linen_actions.add_parser('record')
    linen_detail.add_argument('reference')
    linen_config = linen_command.parse_args(arguments)
    try:
        session = Session(linen_config.source,linen_config.clock)
        if linen_config.command=='evidence':
            report=session.evidence()
        elif linen_config.command=='rejections':
            report=session.rejection_manifest()
        elif linen_config.command=='record':
            report=session.explain(linen_config.reference)
        elif linen_config.command=='plan':
            report=session.document(linen_config.capacity,linen_config.unavailable)
        elif linen_config.command=='compare':
            report=session.difference(linen_config.capacity,linen_config.unavailable)
        else:
            key,plan,_=session.preview(linen_config.capacity,linen_config.unavailable)
            linen_export=linen_export_plan(plan,key)
            linen_config.destination.write_bytes(linen_export.contents)
            report={'sha256':linen_export.sha256,'rows':linen_export.row_count,'file':str(linen_config.destination)}
    except (ValueError,KeyError,OSError) as linen_error:
        linen_command.exit(2,f'{linen_error}\n')
    print(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2))

if __name__=='__main__':
    linen_main()
