"""Part A CP3: adopt the exact Part D fixed five-fold assignments.
No changes to CP2 or other parts. All fit steps are inside training folds.
Run: python unified_validation.py --repo PATH --data PATH_TO_TRAIN_CSV
"""
import argparse, json
from pathlib import Path
import pandas as pd
import numpy as np
import sklearn
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix

def build_model():
    # Same features and LR parameters as Part A CP2
    return Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1,2), min_df=2, lowercase=False, max_features=20000)),
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(3,5), min_df=2, lowercase=False, max_features=30000))
        ])),
        ("lr", LogisticRegression(C=1.0, solver="saga", max_iter=500, tol=1e-3, random_state=42))
    ])

def read_d(repo, model):
    # D fold directory names are 1–5; D evaluation fold IDs are 0–4.
    frames=[]
    for i in range(5):
        p=repo/f"partD/outputs/phase3/{model}/fold_{i+1}/validation_predictions.csv"
        f=pd.read_csv(p,dtype={"id":str,"prompt_id":str})
        frames.append(f[["id","prompt_id","true_model"]].rename(columns={"true_model":"model"}).assign(fold=i))
    d=pd.concat(frames,ignore_index=True)
    assert d.id.is_unique and len(d)==2699
    assert d.groupby("prompt_id").fold.nunique().max()==1
    return d.sort_values("id").reset_index(drop=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",required=True,type=Path);p.add_argument("--data",required=True,type=Path)
    p.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"results")
    x=p.parse_args();x.out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(x.data,dtype={"id":str,"prompt_id":str}).sort_values("id").reset_index(drop=True)
    assert len(df)==2699 and df.id.is_unique and df.prompt_id.nunique()==150 and df.model.nunique()==18
    assert df[["id","prompt_id","text","model"]].notna().all().all()
    a=pd.read_csv(x.repo/"part_a/checkpoint2/results/fold_assignments.csv",dtype={"id":str,"prompt_id":str}).sort_values("id").reset_index(drop=True)
    d=read_d(x.repo,"full_finetuning"); l=read_d(x.repo,"lora_final")
    assert d.equals(l), "D Full Fine-tuning and LoRA use inconsistent folds"
    assert df[["id","prompt_id","model"]].equals(d[["id","prompt_id","model"]])
    assert a[["id","prompt_id","model"]].equals(d[["id","prompt_id","model"]])
    folds=d.fold.to_numpy(); y=df.model; labels=sorted(y.unique())
    # Save compact canonical prompt table; avoids distributing raw texts or labels.
    d[["prompt_id","fold"]].drop_duplicates().sort_values("prompt_id").to_csv(x.out/"shared_prompt_folds.csv",index=False)
    checks=[]; scores=[]; pred_all=np.empty(len(df),dtype=object)
    for fold in range(5):
        tr=np.flatnonzero(folds!=fold);va=np.flatnonzero(folds==fold)
        overlap=set(df.prompt_id.iloc[tr]) & set(df.prompt_id.iloc[va])
        assert not overlap and y.iloc[tr].nunique()==y.iloc[va].nunique()==18
        checks.append(dict(fold=fold,train_rows=len(tr),val_rows=len(va),train_prompts=df.prompt_id.iloc[tr].nunique(),val_prompts=df.prompt_id.iloc[va].nunique(),prompt_overlap=len(overlap),train_classes=y.iloc[tr].nunique(),val_classes=y.iloc[va].nunique()))
        model=build_model();model.fit(df.text.iloc[tr],y.iloc[tr])
        pred=model.predict(df.text.iloc[va]); pred_all[va]=pred
        row=dict(fold=fold,balanced_accuracy=balanced_accuracy_score(y.iloc[va],pred),macro_f1=f1_score(y.iloc[va],pred,average="macro",zero_division=0))
        scores.append(row); print(row,flush=True)
    s=pd.DataFrame(scores);s.to_csv(x.out/"fold_scores.csv",index=False)
    pd.DataFrame(checks).to_csv(x.out/"split_checks.csv",index=False)
    summary=dict(mean_BA=s.balanced_accuracy.mean(),std_BA_population=s.balanced_accuracy.std(ddof=0),std_BA_sample=s.balanced_accuracy.std(ddof=1),mean_macro_F1=s.macro_f1.mean(),OOF_BA=balanced_accuracy_score(y,pred_all),OOF_macro_F1=f1_score(y,pred_all,average="macro",zero_division=0))
    pd.DataFrame([summary]).to_csv(x.out/"summary.csv",index=False)
    pd.DataFrame(confusion_matrix(y,pred_all,labels=labels),index=labels,columns=labels).to_csv(x.out/"confusion.csv")
    (x.out/"audit.json").write_text(json.dumps(dict(source="Part D actual validation_predictions.csv; Full Fine-tuning and LoRA final",fold_ids="0–4",samples=len(df),prompts=150,classes=18,matched_ids=2699,matched_d_fold_ids=2699,prompt_overlap_per_fold=[0]*5,sklearn_version=sklearn.__version__,seed=42,cp2_original_preserved=True,c_status="not_verified",model="Part A CP2 TF-IDF + LR"),indent=2,ensure_ascii=False))
    print(summary,flush=True)

if __name__=="__main__": main()
