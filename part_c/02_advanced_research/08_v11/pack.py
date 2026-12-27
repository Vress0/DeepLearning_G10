from pathlib import Path
import json,os,nbformat
V=Path(__file__).resolve().parent
R=V.parent/'07_private_validation'
P=V/'private'
extra='alisheryusufov/name-that-llm-13k-api-responses-with-provenance'
base=json.loads((R/'package/kernel-metadata.json').read_text())
orig=nbformat.read(R/'package/g10_v10.ipynb',as_version=4)
remote=nbformat.read(P/'remoteV10/g10-v10-multidepth.ipynb',as_version=4)
core=(R/'inference.py').read_text()
assert remote.cells[1].source.strip()==orig.cells[1].source.strip()==core.strip()
assert all(set(vals)==set(json.loads((P/'remoteV10/kernel-metadata.json').read_text())[k]) for k,vals in base.items() if k.endswith('_sources'))
ext_note=f'Private diagnostics on a balanced subset from [alisheryusufov](https://www.kaggle.com/datasets/{extra}) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only responses used for model inputs. Original WordNet notice in source. Not an official fold.'
def pack(name,cells,note='',datasets=(),models=(),meta=None):
    dst=V/('package-'+name.lower().replace(' ','-'));dst.mkdir(exist_ok=True)
    title='G10 V11 '+name
    code='v11.ipynb'
    m=dict(base if meta is None else meta,id='shenryan/'+title.lower().replace(' ','-'),title=title,code_file=code)
    m['dataset_sources']=m['dataset_sources']+list(datasets);m['model_sources']=m['model_sources']+list(models)
    assert m['is_private'] and m['enable_internet']==False
    msg='# '+title+'\n\n'+note+'\n\n'+orig.cells[0].source.split('**Attribution.**')[-1]
    book=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(msg)]+[nbformat.v4.new_code_cell(c) for c in cells],metadata=orig.metadata)
    for i,c in enumerate(book.cells):c.id='g10-v11-'+str(i)
    for c in cells:compile(c,code,'exec')
    nbformat.validate(book);nbformat.write(book,dst/code)
    (dst/'kernel-metadata.json').write_text(json.dumps(m,indent=2))
    return dst
if __name__=='__main__':
    pack('Reader Audit',[core,(V/'audit_gpu.py').read_text(),'probe()'],ext_note,[extra])
