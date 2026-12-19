import json, ast, re, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
import os
B=os.path.join(os.environ.get('BIOCODE_DIR', r'C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode'),'processed_data','functional_scores','')
d={s:pd.read_csv(B+f'{s}_functional_scores.csv') for s in ['train','validation','test']}
T=["Auditory Rehabilitation","Behavioral Therapy","Cognitive Stimulation Therapy","Daily Living Skills Training","Neurological Rehabilitation","Physiotherapy","Sensory Integration Therapy","Speech Therapy","Visual Rehabilitation"]
def P(v):
    try: return json.loads(v)
    except Exception: return ast.literal_eval(v)
Y={s:np.array([[int(t in P(v)) for t in T] for v in x.therapy_plan]) for s,x in d.items()}
KW=["deafness","deaf","hearing","auditory","cochlear","autism","autistic","behavioral","behavioural","behavior","behaviour","intellectual","cognitive","learning","developmental","mental retardation","delay","disability","executive","sensory","speech","language","verbal","visual","vision","blindness","blind","daily living","independence","epileptic","epilepsy","encephalopathy","seizures","seizure","neurodevelopmental","neurological","hypotonia","motor","gait","mobility",
    # broader stems seen in the leftover-word check
    "epilep\\w*","seizure\\w*","hypoton\\w*","ataxi\\w*","dysarthri\\w*","aggress\\w*","hyperactiv\\w*","behavio\\w*","autis\\w*","visual\\w*","blind\\w*","deaf\\w*","hearing\\w*","intellectual\\w*","cognitiv\\w*","weakness"]
kw=re.compile(r"\b("+"|".join(sorted(KW,key=len,reverse=True))+r")\b",re.I)
sm=lambda s:"" if pd.isna(s) else re.sub(r"\s+"," ",kw.sub(" ",str(s)))
views={
 'Current input (gene + condition + masked phenotype)': lambda x:(x.gene.fillna('')+' '+x.condition.fillna('')+' '+x.masked_phenotype_text.fillna('')),
 'Strict masking (label words removed from condition and phenotype)': lambda x:(x.gene.fillna('')+' '+x.condition.map(sm)+' '+x.masked_phenotype_text.map(sm)),
 'Masked phenotype only (no gene, no condition)': lambda x:x.masked_phenotype_text.fillna(''),
 'Strictly masked phenotype only': lambda x:x.masked_phenotype_text.map(sm),
 'Condition name only': lambda x:x.condition.fillna(''),
 'Unmasked phenotype (upper bound, labels visible)': lambda x:x.phenotype_text.fillna(''),
}
grid=np.arange(0.05,0.96,0.02)
rows=[]
for name,f in views.items():
    vec=TfidfVectorizer(token_pattern=r"[a-z0-9]+",ngram_range=(1,2),min_df=2,sublinear_tf=True)
    Xtr=vec.fit_transform(f(d['train']).str.lower()); Xva=vec.transform(f(d['validation']).str.lower()); Xte=vec.transform(f(d['test']).str.lower())
    pv=np.zeros(Y['validation'].shape); pt=np.zeros(Y['test'].shape)
    for j in range(9):
        y=Y['train'][:,j]
        if y.min()==y.max(): pv[:,j]=pt[:,j]=y.mean(); continue
        m=LogisticRegression(max_iter=2000,class_weight='balanced',solver='liblinear').fit(Xtr,y)
        pv[:,j]=m.predict_proba(Xva)[:,1]; pt[:,j]=m.predict_proba(Xte)[:,1]
    th=np.array([grid[np.argmax([f1_score(Y['validation'][:,j],(pv[:,j]>=g).astype(int),zero_division=0) for g in grid])] for j in range(9)])
    pr=(pt>=th).astype(int)
    rows.append({'Input':name,'Micro_F1':round(100*f1_score(Y['test'],pr,average='micro',zero_division=0),2)})
    print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv(os.path.join(B,'..','..','results','reviewer_experiments','H_tfidf_leakage_check.csv'),index=False)
