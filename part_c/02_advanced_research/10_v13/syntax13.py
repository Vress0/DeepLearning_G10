"""Freeze one orthogonal syntax intervention before the confirmation results are opened."""
from packed13 import *
from local_style import features
def syntax13(text):
    from sklearn.preprocessing import normalize
    import io,base64
    with np.load(io.BytesIO(base64.b64decode(SYNTAX13))) as a:
        tok=TfidfVectorizer(analyzer=features,lowercase=False,vocabulary=a['vocab'].tolist(),use_idf=False,norm=None,sublinear_tf=True)
        X=tok.fit_transform(text)
        X.data*=a['idf'][X.indices]
        return normalize(X)@a['coef']-a['off']
def build_syntax():
 buf=io.BytesIO()
 with np.load(P/'flash-syntax.npz') as a:
    np.savez_compressed(buf,**{k:a[k] for k in ['vocab','idf','coef','off']})
 addition='import re\nfrom sklearn.feature_extraction.text import ENGLISH_STOP_WORDS\nSYNTAX13='+repr(base64.b64encode(buf.getvalue()).decode())+'\n'+inspect.getsource(features)+inspect.getsource(syntax13)
 for src,name in [('flash-context','flash-syntax'),('scale-fixed','scale-joint'),('confirm-fixed','confirm-joint'),('audit-smoke-fixed','smoke-joint')]:
    root=Path('.') if src=='flash-context' else P
    old_dir=root/('package-'+src);new=root/('package-'+name);new.mkdir(exist_ok=True)
    meta=json.loads((old_dir/'kernel-metadata.json').read_text())
    meta.update(id='shenryan/g10-v13-'+name,title='G10 V13 '+name.replace('-',' ').title())
    nb=json.loads((old_dir/'v13.ipynb').read_text())
    nb['cells'][0]['source'].insert(0,'G10 V13 Flash Syntax. Adds a fixed function-word contrast head trained on the same public pairs, with identical credit and terms.\n\n')
    def replace(j,a,b):
        obj=nb['cells'][j];t=''.join(obj['source']);assert t.count(a)==1
        t=t.replace(a,b);compile(t,name,'exec');obj.update(source=t.splitlines(True),id=h(t)[:10])
    replace(-3,'v[use]=axis_score(d[\'features\'])',"v[use]=axis_score(d['features'])+.5*syntax13([texts[i] for i in use])")
    replace(-3,'def prepare_rows',addition+'\ndef prepare_rows')
    if src in ['scale-fixed','confirm-fixed']:
        replace(-1,'        np.savez(\'/kaggle/working/replay.npz\',',"""        assert args[-1]['flash13']['state']=='applied'
        use=prepare_rows(p,g,l)
        with np.load(args[2]/'depth.npz') as tmpdata:
            v=np.zeros(len(p))
            v[use]=axis_score(tmpdata['features'])
        original=stacked(p,l,g,np.asarray(args[0]),v,np.zeros(len(p),int))['confirmed']
        np.savez('/kaggle/working/replay.npz',axis_pre=original,axis=blend_batch(original,g,.15),""")
    for f,data in [('kernel-metadata.json',meta),('v13.ipynb',nb)]:
        content=json.dumps(data,ensure_ascii=False,indent=1);path=new/f
        if (P/(name+'-v1/push.json')).exists():assert path.read_text()==content
        else:path.write_text(content)
    assert cells(new/'v13.ipynb')[:-1]==cells('package-flash-syntax/v13.ipynb')[:-1]
    print(name,sha(new/'v13.ipynb'))
if __name__=='__main__':build_syntax()
