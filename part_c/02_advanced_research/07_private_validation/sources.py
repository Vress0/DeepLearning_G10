from collect import *
import zipfile
refs=['dhruvtibarewal/nlm-l24-adapters-v5','prvsiyan/ntl-qwen3-8b-lora24-two-stage-adapters','prvsiyan/ntl-two-stage-lora-adapters-v3','nuridudak/ntl-130k-clean-passages','teddybrown414/glm53-user-prefix-likelihood-ntl-train','teddybrown414/kimi-k3-likelihood-name-that-llm','amanatar/ntl-pb115-depth512-and-multifamily-oof-bank','gougou1/ntl-4b-oof5-adapters','prvsiyan/ntl-modernbert-large-residual-reader','nishantdahal/ntl-two-stage-lora','nuridudak/ntl-two-stage-encoders','prvsiyan/ntl-public-in-style-pool-v1','zhurunda/name-that-llm-5fold-midlayer-qlora-oofs','dhruvtibarewal/nlm-matched-clean','emmanuelocheme/ntl-oof-mistral-olmo-lora','liuyihuileo/ntl-qwen8-external-oof-inputs','prvsiyan/prvsiyans-extended-name-that-llm-dataset','tbn12321/bk-kaushikkaush-ntl-honest-oof-l24-readers','yuna5577/ntl-reference-lm-likelihood-features','valter/ntl-merge-oof-v1','nuridudak/ntl-svc-prefit-pool-v4n','suntree0801/ntl-native-qwen3-embedding-8b-own-stage2-public']
def source(ref):
 try:
  d=p/'assets'/ref.split('/')[-1];d.mkdir(parents=True,exist_ok=True)
  if not (d/'dataset-metadata.json').exists():api.dataset_metadata(ref,str(d))
  files=api.dataset_list_files(ref,page_size=150).to_dict()
  (d/'files.json').write_text(json.dumps(files,default=str,ensure_ascii=False))
  print(ref, len(files.get('datasetFiles',[])),flush=True)
 except Exception as e:print(ref,type(e).__name__,str(e)[:160],flush=True)
def download(ref):
 d=p/'assets'/ref.split('/')[-1];d.mkdir(parents=True,exist_ok=True)
 try:
  api.dataset_download_files(ref,path=str(d),quiet=True,unzip=False)
  for f in d.glob('*.zip'):
   with zipfile.ZipFile(f) as z:
    for item in z.infolist():
     if "submission" not in item.filename.lower() and Path(item.filename).suffix in ('.csv','.json','.npy','.npz','.parquet','.safetensors','.md','.txt','.jsonl') and (d/item.filename).resolve().is_relative_to(d):
      z.extract(item,d)
  print('done',ref,flush=True)
 except Exception as e:print(ref,type(e).__name__,str(e)[:120])
if __name__=='__main__':
 with ThreadPoolExecutor(3) as ex:
  list(ex.map(source,refs))
  list(ex.map(download,[refs[k] for k in [4,5,6,12,14,17,18,3]]))
