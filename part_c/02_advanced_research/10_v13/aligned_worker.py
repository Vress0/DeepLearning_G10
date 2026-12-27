def execute():
    import json,sys,time,torch
    from transformers import AutoModel
    from tokenizers import Tokenizer
    from pathlib import Path
    t=time.monotonic()
    root=Path('/kaggle/input')
    paths=[p for p in root.rglob('tokenizer.json') if '4b-base' in str(p)]
    assert len(paths)==1 and torch.cuda.device_count()==2
    modeldir=paths[0].parent
    txt=json.loads(Path(sys.argv[1]).read_text())
    tok=Tokenizer.from_file(str(paths[0]));seq=[a.ids[:192] for a in tok.encode_batch(txt,add_special_tokens=False)]
    assert min(map(len,seq))>0
    order=np.argsort(list(map(len,seq)),kind='stable')
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    net=AutoModel.from_pretrained(modeldir,dtype=torch.float16,local_files_only=True,attn_implementation='sdpa').eval().to('cuda:0')
    values=np.empty((len(seq),7680),dtype='f2')
    for j in range(0,len(order),8):
        i=order[j:j+8];values[i]=hidden(net,[seq[z] for z in i],'cuda:0')[:,::2].reshape(len(i),-1)
    assert np.isfinite(values).all()
    np.savez(sys.argv[2],features=values,peak=torch.cuda.max_memory_allocated(0)//2**20,elapsed=time.monotonic()-t)
if __name__=='__main__':execute()
