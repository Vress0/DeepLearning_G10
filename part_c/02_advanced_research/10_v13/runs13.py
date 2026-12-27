"""Resolve a re-mounted job by its accepted version. A rejected request has no version."""
from pathlib import Path
import json
def version(name):
    if name not in ('exact-scale','exact-confirm'):return 1
    f=Path('private')/(name+'-v2')/'push.json'
    if not f.is_file() or not f.stat().st_size:return 1
    meta=json.loads(f.read_text())['response']
    if meta.get('error'):return 1
    assert int(meta['versionNumber'])==2 and meta['url'].endswith('/g10-v13-'+name)
    return 2
def cause(folder):
    f=Path(folder)/'validation.json'
    if not f.is_file():return ''
    val=json.loads(f.read_text())
    issues=[]
    for key in ('G','F','contrast'):
        item=val.get(key,{})
        if item.get('status') in ['failure','fallback','error']:
            issues.append(('Kimi' if key=='contrast' else 'GLM')+' '+str(item.get('type') or item.get('error') or item.get('status'))[:55])
    return '、'.join(issues)
if __name__=='__main__':
    import sys
    name=sys.argv[1]
    v=version(name)
    print(0 if cause(Path('private')/f'{name}-v{v}') else v)
