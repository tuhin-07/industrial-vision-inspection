import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from inspection.data import counts, fixtures, prepare, read
from inspection.evaluation import evaluate
from inspection.models import train
from inspection.runtime import Station

def parser():
    p=argparse.ArgumentParser(prog='inspectctl',description='Local visual inspection station')
    p.add_argument('--home',type=Path,default=Path('.inspection'),help='isolated station directory')
    sub=p.add_subparsers(dest='cmd',required=True)
    prep=sub.add_parser('prepare')
    prep.add_argument('dataset',type=Path)
    tr=sub.add_parser('train')
    tr.add_argument('method',choices=['baseline','patchcore'])
    tr.add_argument('--weights',type=Path)
    ev=sub.add_parser('evaluate')
    ev.add_argument('bundles',nargs='*')
    rep=sub.add_parser('replay')
    rep.add_argument('--run',default='walkthrough')
    rep.add_argument('--limit',type=int)
    rep.add_argument('--hz',type=float,default=0)
    release=sub.add_parser('release')
    release.add_argument('action',choices=['set','promote','rollback','status'])
    release.add_argument('--active')
    release.add_argument('--shadow')
    d=sub.add_parser('demo')
    d.add_argument('--dataset',type=Path)
    d.add_argument('--weights',type=Path)
    d.add_argument('--headless',action='store_true',help='replay and report without a server')
    d.add_argument('--ui',choices=['auto','streamlit','local'],default='auto')
    d.add_argument('--port',type=int,default=8501)
    return p

def initialize(home,root,kind):
    dest=home/'manifest.json'
    if dest.exists():
        old=read(dest)
        candidate=root/'sheet_metal' if (root/'sheet_metal').is_dir() else root
        if old['root']!=str(candidate.resolve()) or old['kind']!=kind:
            raise ValueError('Choose a new --home for a different dataset.')
        # Validate input again without replacing an in-use station manifest.
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            m=prepare(Path(tmp)/'manifest.json',root,kind)
        if old['hash']!=m['hash']: raise ValueError('Dataset changed. Prepare it in a new --home.')
        return old
    return prepare(dest,root,kind)

def demo(home,args):
    if args.dataset:
        m=initialize(home,args.dataset,'mvtec')
    elif (home/'manifest.json').exists():
        m=read(home/'manifest.json')
    else:
        root=home/'fixtures'
        fixtures(root)
        m=initialize(home,root,'synthetic')
    s=Station(home)
    try:
        if not s.release():
            available={}
            for f in sorted((home/'bundles').glob('*/bundle.json')):
                meta=read(f)
                if meta['manifest']==m['hash']: available[meta['method']]=f.parent.name
            active=available.get('baseline') or train(home,m,'baseline')
            shadow=available.get('patchcore')
            if not shadow and (args.weights or m['kind']=='synthetic'):
                shadow=train(home,m,'patchcore',args.weights)
            s.configure('set',active,shadow)
        rel=s.release()
        if args.headless:
            s.replay('walkthrough')
            report=evaluate(home,[k for k in (rel['active'],rel['shadow']) if k])
            print(report['recommendation'])
            print(home/'reports'/'benchmark.md')
            return
    finally: s.db.close()
    if args.ui!='local':
        import importlib.util
        if importlib.util.find_spec('streamlit'):
            env=dict(os.environ,INSPECTION_HOME=str(home),PYTHONPATH=str(Path(__file__).resolve().parent))
            subprocess.run([sys.executable,'-m','streamlit','run',str(Path(__file__).with_name('streamlit_app.py')),
                '--server.address=127.0.0.1',f'--server.port={args.port}','--browser.gatherUsageStats=false'],env=env,check=True)
            return
        if args.ui=='streamlit': raise ValueError('Install requirements-ui.txt to use Streamlit.')
    from inspection.browser import serve
    serve(home,args.port)

def main():
    args=parser().parse_args()
    home=args.home.resolve()
    home.mkdir(parents=True,exist_ok=True)
    if args.cmd=='demo': return demo(home,args)
    if args.cmd=='prepare':
        print(json.dumps(counts(initialize(home,args.dataset,'mvtec')),indent=2))
        return
    if not (home/'manifest.json').exists(): raise ValueError('Prepare the dataset or run demo first.')
    if args.cmd=='train':
        print(train(home,read(home/'manifest.json'),args.method,args.weights))
        return
    s=Station(home)
    try:
        if args.cmd=='release':
            if args.action!='status': s.configure(args.action,args.active,args.shadow)
            print(json.dumps(s.release(),indent=2))
        if args.cmd=='replay':
            if args.hz<0 or args.limit is not None and args.limit<0: raise ValueError('Use nonnegative pacing and limit.')
            print(f"New inspections: {s.replay(args.run,args.limit,args.hz)}")
        if args.cmd=='evaluate':
            rel=s.release()
            keys=args.bundles or [k for k in (rel.get('active'),rel.get('shadow')) if k]
            if not (1<=len(keys)<=2) or len(set(keys))!=len(keys): raise ValueError('Evaluate one or two distinct bundles.')
            result=evaluate(home,keys)
            print(result['recommendation'])
            print(home/'reports'/'benchmark.md')
    finally: s.db.close()

if __name__=='__main__':
    try: main()
    except (ValueError,OSError,RuntimeError) as e: sys.exit(str(e))
