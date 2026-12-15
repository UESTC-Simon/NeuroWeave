"""Restrict train-time project data and all project writes, including worker processes."""
import sys,os,re
from pathlib import Path
R=Path('/202608/202608/haojiang/NISB')
O=R/'runs/nisb_breakthrough_explore_20261212/train100_backbone'
TRAIN=R/'data/train_100/train'
def guard(event,args):
    if event not in ('open','os.scandir','os.listdir','os.remove','os.rename','os.mkdir','os.rmdir') or not args or not isinstance(args[0],(bytes,str)): return
    for f in args[:2 if event=='os.rename' else 1]:
        p=os.path.abspath(os.fsdecode(f))
        if not p.startswith(str(R)+'/'): continue
        if '/test/' in p+'/' or 'seed101' in p or '_test_' in p: raise PermissionError(p)
        if p.startswith(str(R/'data')+'/'):
            if not re.fullmatch(re.escape(str(TRAIN))+r'(?:/seed(?:[0-9]|[1-9][0-9])(?:/.*)?)?/?',p) and p!=str(TRAIN):raise PermissionError(p)
            if not Path(p).resolve().is_relative_to(TRAIN):raise PermissionError(p)
        write=event not in ('open','os.scandir','os.listdir') or event=='open' and args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
        if write and not Path(p).resolve().is_relative_to(O):raise PermissionError(p)
sys.addaudithook(guard)
