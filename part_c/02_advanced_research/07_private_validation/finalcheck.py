"""Matched-panel sensitivity to calibration with and without D. Train prompts used to fit IDF only."""
import time
import numpy as np
from study import record,log,fit_v9_views,transform_v9,v9_evidence
from v9_study import matched_batches
from round2 import cached
import study as s

def run():
    s.setup()
    if (s.O/'W24.npz').exists():return
    z=log(cached('W16'));y=log(cached('W20'));start=time.monotonic()
    for k in [1,2,3,6,18]:
        out=np.zeros_like(z);minus=out.copy()
        for t,v in s.split:
            word,_=transform_v9(fit_v9_views(s.txt[t],s.groups[t],False),s.txt[v])
            inv=np.full(len(s.y),-1);inv[v]=np.arange(len(v))
            batches=[v] if k==18 else matched_batches(s.data.iloc[v],k,42)
            for r in batches:
                _,mapping,_,g=v9_evidence(s.txt[r],word[inv[r]],None,None,18)
                out[r]=s.adjust(z[r],g[mapping],'strict')
                minus[r]=s.adjust(y[r],g[mapping],'strict')
        key='W3'+str(k) if k!=18 else 'W21'
        control='K'+str(k)+'b' if k!=18 else 'D20'
        record(key,'calibrated matched '+str(k),lambda:out,control,'G10 panel',cost=time.monotonic()-start)
        record(key+'x','calibrated no D '+str(k),lambda:minus,key,'G10 panel',cost=time.monotonic()-start)
        if k==18:
            record('W22','calibrated matched + V9',lambda:.5*(out+s.baseline),'D23','G10 full panel')
            record('W23','uncalibrated no D matched',lambda:s.sets(log(cached('W12')),'strict'),'W18','G10 full panel')
            record('W24','uncalibrated no D + V9',lambda:.5*(cached('W23')+s.baseline),'W19','G10 full panel')
if __name__=='__main__':run()
