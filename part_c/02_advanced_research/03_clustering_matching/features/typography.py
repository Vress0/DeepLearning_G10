"""Compact punctuation and sentence rhythm features for the relative style branch."""
import re
import numpy as np


def typography(texts):
    rows = []
    for text in texts:
        words = max(1,len(text.split()))
        segments = [len(s.split()) for s in re.split(r'[.!?]+\s+',text) if s.strip()] or [0]
        n = len(segments)
        # Preserve original Unicode. Absolute counts and rates carry distinct signals.
        marks = [text.count(c) for c in (',',':',';','-','—','’',"'")]
        marks += [text.count('“')+text.count('”'),text.count('"'),text.count(' — ')]
        flags = [int('—' in text),int(' — ' in text),int(any(c in text for c in '‘’“”')),
                 int("'" in text or '"' in text)]
        rows.append([*flags,*np.log1p(marks),*(m*100/words for m in marks),
                     np.std(segments),min(segments),max(segments),
                     sum(s<=10 for s in segments)/n,sum(s>=35 for s in segments)/n])
    return np.asarray(rows,dtype=np.float64).reshape(len(rows),29)
