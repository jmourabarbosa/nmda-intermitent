"""error predictions of the models compared: R2 and likelihood of the monkeys' errors (session 240221, index 23, left out)"""
import os, itertools, numpy as np, pandas as pd, sbi_model as S
from scipy.special import logsumexp
from nmdaint import paths
_,names,_=S.observed(); t=S.B.select(pd.read_csv(paths.results('recordings','per_trial.csv'),dtype={'session':str})); b=S.B.bins(t.longest_off.values)
N=np.array([np.bincount(b[t.session==s],minlength=S.B.NB) for s in names]); K=np.array([np.bincount(b[t.session==s],weights=t.correct[t.session==s],minlength=S.B.NB) for s in names])
u=np.arange(25)!=23; N,K=N[u],K[u]; n=N.sum(0); y=1-K.sum(0)/n; p0=np.linspace(.6,1,401)[:,None]
R=lambda e:1-(n*(y-e)**2).sum(-1)/(n*(y-np.average(y,weights=n))**2).sum()
def ev(H):
    P,L=[],0
    for h,k,l in zip(H,K,N):
        q=np.clip(p0*(h+(1-h)/8),1e-9,1-1e-9); a=(k*np.log(q)+(l-k)*np.log(1-q)).sum(1); P.append(q[a.argmax()]); L+=a.max()
    return 1-(np.array(P)*N).sum(0)/n,L
flat=ev(np.ones((24,10)))[1]; rng=np.random.default_rng(0); o={}
for m,f in (('nmda','groupheld_nmda'),('stp','groupheldwide_stp'),('stpd','groupheldwide_stpd')):
    if not os.path.exists(f'cache/sbi/{f}.npz'): continue
    d=np.load(f'cache/sbi/{f}.npz'); r=[ev(h[u]) for h in d['H']]; e=np.array([a for a,_ in r]); L=np.array([a for _,a in r])-flat; w=d['count']/d['count'].sum(); ne=int(1/(w**2).sum())
    i=rng.choice(len(e),20000,p=w); bm=np.array([R(e[rng.choice(len(e),ne,p=w)].mean(0)) for _ in range(4000)])
    bl=np.array([logsumexp(L[rng.choice(len(e),ne,p=w)])-np.log(ne) for _ in range(4000)])
    o[m]=(R(e)[i],L[i],bm,bl); print(m,'R2 mean',R(w@e).round(2),np.percentile(bm,(2.5,97.5)).round(2),'| log-lik gain over flat, samples',np.percentile(L[i],(50,2.5,97.5)).round(1),'better than flat',w[L>0].sum().round(2),'max',L.max().round(1),'| log mean likelihood',(logsumexp(L,b=w)).round(1),np.percentile(bl,(2.5,97.5)).round(1))
for m1,m2 in itertools.combinations(o,2):
    a,c=o[m1],o[m2]; print(f'P({m1} sample beats {m2}) R2',(a[0]>c[0]).mean().round(2),'likelihood',(a[1]>c[1]).mean().round(2),'| R2 of mean difference',np.percentile(a[2]-c[2],(2.5,50,97.5)).round(2),'| log Bayes factor',np.percentile(a[3]-c[3],(2.5,50,97.5)).round(1))
for m in o: r=o[m][0]; print(m,'average of single R2',r.mean().round(2),'median',np.median(r).round(2),'quartiles',np.percentile(r,(25,75)).round(2))
