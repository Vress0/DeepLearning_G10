from sources import *
def take(args):
 ref,fn=args; d=p/'assets'/ref.split('/')[-1]; d.mkdir(exist_ok=True)
 try:
  if not (d/fn).is_file():
   api.dataset_download_file(ref,fn,path=str(d),unzip=False)
   for f in list(d.glob(Path(fn).name+'.zip')):
    with zipfile.ZipFile(f) as z:
     for item in z.infolist():
      if Path(item.filename).name==Path(fn).name:
       (d/fn).parent.mkdir(exist_ok=True,parents=True);(d/fn).write_bytes(z.read(item))
  print(fn,flush=True)
 except Exception as e:print(fn,str(e)[:110],flush=True)
if __name__=='__main__':
 with ThreadPoolExecutor(3) as ex:list(ex.map(take,[(refs[1],s) for s in ['folds_v1.json','oof_predictions.csv','oof/oof_probs__seedavg.npy','README.md','adapters/lora_cls.py','adapters/MANIFEST.json','training/recipe.json']]+[(refs[0],s) for s in ['q14v5/adapter_config.json','q14v5/heads.pt','q8v5/adapter_config.json','q8v5/heads.pt']]+[(refs[10],s) for s in ['modernbert/config.json','desklib/config.json','fusion.json']]))
