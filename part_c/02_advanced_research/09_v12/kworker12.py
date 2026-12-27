def neutral(root,texts):
    from transformers import AutoModelForCausalLM
    from tokenizers import Tokenizer
    import gc
    repo,=[p.parent for p in root.rglob('tokenizer.json') if '4b-base' in str(p)]
    tok=Tokenizer.from_file(str(repo/'tokenizer.json'))
    seq=[x.ids[:192] for x in tok.encode_batch(list(texts),add_special_tokens=False)]
    assert min(map(len,seq))>=1
    order=np.argsort(list(map(len,seq)),kind='stable')
    pred=np.zeros((len(seq),192,4),dtype='f')
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    model=AutoModelForCausalLM.from_pretrained(str(repo),dtype=torch.float16,local_files_only=True,attn_implementation='sdpa').eval().to('cuda:0')
    for lo in range(0,len(seq),6):
        i=order[lo:lo+6]
        pred[i]=reader(model,[seq[j] for j in i],'cuda:0')
    del model;gc.collect();torch.cuda.empty_cache()
    return pred
def contrast_worker():
    import sys
    started=time.monotonic()
    root=Path('/kaggle/input')
    cfg=json.loads(Path(sys.argv[1]).read_text());texts=cfg['texts']
    a=neutral(root,texts);clock=time.monotonic()
    print('Qwen reference',len(a),round(clock-started,2),flush=True)
    idx,t=kimi(root,texts,None,80000,K3_FILES)
    dur=time.monotonic()-clock
    assert np.isfinite(t).all() and len(idx)
    np.savez(sys.argv[2],idx=idx,k=t,r=a[idx],seconds=[clock-started,dur],peak=[torch.cuda.max_memory_allocated(d)//2**20 for d in range(torch.cuda.device_count())])
if __name__=='__main__':contrast_worker()
