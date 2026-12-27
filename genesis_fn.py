"""CONSTRAINT 2021 (official split 6420/2140/2140). Linear SVM + ONE GA layer.
Chromosome: [w_word, w_char, w_stats] in [0,3], log10 C in [-1.5,2], threshold shift in [-0.5,0.5]. Fitness = macro-F1 on the official validation set.
Final model refit on train+val with the GA's best chromosome; test set scored exactly once. Baselines: default SVM, C-grid SVM (chosen on val)."""
import re, json, time, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
tr,va,te=[pd.read_csv(f'data/constraint_{s}.csv') for s in ('train','val','test')]
yb=lambda d:(d.label=='fake').astype(int).values; ytr,yva,yte=yb(tr),yb(va),yb(te)
norm=lambda t: re.sub(r'\s+',' ',re.sub(r'http\S+',' URL ',str(t))).strip().lower()
T=lambda d:[norm(t) for t in d.tweet]
def st(d): return np.array([[len(t),len(t.split()),'http' in t,t.count('#'),sum(c.isdigit() for c in t)/max(1,len(t)),sum(c.isupper() for c in t)/max(1,len(t)),t.count('!'),t.count('?'),t.count('@')] for t in d.tweet],float)
def build(fit_d, others):
    vw=TfidfVectorizer(ngram_range=(1,3),min_df=2,sublinear_tf=True,max_features=200000).fit(T(fit_d))
    vc=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,6),min_df=3,sublinear_tf=True,max_features=300000).fit(T(fit_d))
    sc=StandardScaler().fit(st(fit_d))
    f=lambda d:{'w':vw.transform(T(d)),'c':vc.transform(T(d)),'s':csr_matrix(sc.transform(st(d))/3)}
    return f(fit_d),[f(o) for o in others]
K=['w','c','s']; stack=lambda D,w: hstack([D[k]*w[i] for i,k in enumerate(K) if w[i]>1e-3]).tocsr()
LO=np.array([0,0,0,-1.5,-0.5]); HI=np.array([3,3,3,2,0.5])
A,(B,Cc)=build(tr,[va,te]); mf=lambda y,s: f1_score(y,(s>0).astype(int),average='macro')
def fit(c,X,y,Xt): return LinearSVC(C=10**c[3],max_iter=5000).fit(X,y).decision_function(Xt)-c[4]
def fitness(c):
    if c[:3].max()<1e-3: return 0
    return mf(yva,fit(c,stack(A,c[:3]),ytr,stack(B,c[:3])))
import sys
import os
QUICK=os.environ.get('QUICK')=='1'
SEEDS=[0] if QUICK else [0,1,2]
def run_ga(seed):
    rng=np.random.default_rng(seed); pop,gens=(6,2) if QUICK else (24,15)
    P=[np.array([1,1,0.5,0,0.0])]+[LO+(HI-LO)*rng.random(5) for _ in range(pop-1)]
    ev=lambda P:np.array(Parallel(n_jobs=4,max_nbytes=None)(delayed(fitness)(c) for c in P)); F=ev(P); hist=[float(F.max())]
    for g in range(gens):
        o=np.argsort(F)[::-1]; P=[P[i] for i in o]; F=F[o]; new=[P[0].copy(),P[1].copy()]
        while len(new)<pop:
            a=P[min(rng.integers(0,pop,3))]; b=P[min(rng.integers(0,pop,3))]
            c=np.where(rng.random(5)<0.5,a,b)+rng.normal(0,0.1,5)*(HI-LO)*(rng.random(5)<0.4); new.append(np.clip(c,LO,HI))
        P=new; F=ev(P); hist.append(float(F.max())); print(f'seed {seed} gen {g+1}: best val macro-F1={F.max():.4f}',flush=True)
    return P[int(np.argmax(F))],hist,float(F.max())

def met(y,s):
    p=(s>0).astype(int); return dict(acc=accuracy_score(y,p),f1_macro=f1_score(y,p,average='macro'),prec=precision_score(y,p),rec=recall_score(y,p),f1_fake=f1_score(y,p),auc=roc_auc_score(y,s),cm=confusion_matrix(y,p).tolist(),errors=int((p!=y).sum()))
from scipy.stats import binomtest
def mcnemar(y,s1,s2):
    e1=((s1>0).astype(int)!=y); e2=((s2>0).astype(int)!=y); b=int((e1&~e2).sum()); c=int((~e1&e2).sum())
    return dict(only_first_wrong=b,only_second_wrong=c,p_value=float(binomtest(min(b,c),b+c,0.5).pvalue) if b+c>0 else 1.0)
res={}; scores={}
trva=pd.concat([tr,va]); ytv=np.concatenate([ytr,yva]); A2,(C2,)=build(trva,[te]); one=np.ones(3)
s_def=LinearSVC(C=1,max_iter=5000).fit(stack(A2,one),ytv).decision_function(stack(C2,one)); scores['default']=s_def; res['default SVM (C=1)']=met(yte,s_def)
bg=max((mf(yva,fit([1,1,1,np.log10(C),0],stack(A,one),ytr,stack(B,one))),C) for C in (0.03,0.1,0.3,1,3,10,30))[1]
s_grid=LinearSVC(C=bg,max_iter=5000).fit(stack(A2,one),ytv).decision_function(stack(C2,one)); scores['grid']=s_grid; res[f'grid SVM (C={bg})']=met(yte,s_grid)
for sd in SEEDS:
    best,hist,vb=run_ga(sd); w=best[:3]; s_ga=fit(best,stack(A2,w),ytv,stack(C2,w)); scores[f'ga{sd}']=s_ga
    res[f'SVM + GA seed {sd}']=met(yte,s_ga); res[f'SVM + GA seed {sd}']['chromosome']=best.tolist(); res[f'SVM + GA seed {sd}']['val_macro_f1']=vb
    print(f'GA seed {sd}: TEST acc={res[f"SVM + GA seed {sd}"]["acc"]:.4f} F1={res[f"SVM + GA seed {sd}"]["f1_macro"]:.4f} errors={res[f"SVM + GA seed {sd}"]["errors"]} chrom={best.round(3).tolist()}',flush=True)
accs=[res[f'SVM + GA seed {sd}']['acc'] for sd in SEEDS]; res['_ga_mean_std']=dict(mean=float(np.mean(accs)),std=float(np.std(accs)))
res['_mcnemar']={f'ga{sd} vs default':mcnemar(yte,scores[f'ga{sd}'],s_def) for sd in SEEDS}; res['_mcnemar'].update({f'ga{sd} vs grid':mcnemar(yte,scores[f'ga{sd}'],s_grid) for sd in SEEDS})
json.dump(res,open('cons_results_kaggle.json','w'),indent=1); np.savez('cons_test_scores.npz',y=yte,**scores)
for k,v in res.items():
    if not k.startswith('_'): print(f"{k:28s} TEST acc={v['acc']:.4f} F1(macro)={v['f1_macro']:.4f} AUC={v['auc']:.4f} errors={v['errors']}")
print('GA over seeds acc mean/std',res['_ga_mean_std']); print('McNemar',json.dumps(res['_mcnemar'],indent=1)); print('DONE')
