import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, os
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':200,'legend.frameon':False})
import sys; sys.argv=['x']; import sbi_group as G, sbi_model as S
fig,ax=plt.subplots(1,2,figsize=(11,4)); 
for a,m,tag,c,name in ((ax[0],'nmda','','#2a78d6','NMDA'),(ax[1],'stp','wide','#eb6834','STP')):
    G.TAG=tag; q,y,w=G.combined(m); t=q[:,0]; lim=np.log(list(S.PRIOR[m].values())[0]); rng=np.random.default_rng(0)
    e=np.linspace(*lim,31 if m=='nmda' else 19); d=np.diff(e)[0]
    h=np.histogram(t,e,weights=w)[0]; n=int(1/(w**2).sum())
    B=np.array([np.histogram(t[rng.choice(len(t),n,p=w)],e)[0]/n for _ in range(2000)]); L,U=np.percentile(B,(2.5,97.5),axis=0)
    x=np.exp((e[1:]+e[:-1])/2); a.bar(np.exp(e[:-1]),h,np.diff(np.exp(e)),align='edge',color=c,alpha=.5,lw=0,label='posterior')
    a.vlines(x,L,U,color=c,lw=1,label='sampling uncertainty, 95%')
    a.axhline(1/len(h),color='#999999',ls='--',lw=1,label='prior')
    k=rng.choice(len(t),40000,p=w); md,lo,hi=np.exp(np.percentile(t[k],(50,2.5,97.5))); l5=np.exp(np.percentile(t[k],5))
    a.axvline(md,color='#333333',lw=1.5,label='median'); a.axvspan(lo,hi,color='#999999',alpha=.15,lw=0,label='95% interval',zorder=0)
    a.set(xscale='log',xlim=np.exp(lim),title=f'{name}: {md:.0f} ms ({lo:.0f}–{hi:.0f})',xlabel=('NMDA' if m=='nmda' else 'facilitation')+' time constant (ms)',ylabel='posterior probability per bin')
    tk=[v for v in (20,50,100,200,500,1000,3000) if np.exp(lim[0])-1<=v<=np.exp(lim[1])+1]; a.set_xticks(tk,tk); a.minorticks_off(); a.legend(fontsize=8,loc='upper right' if m=='nmda' else 'upper left')
    pr=lambda f:w[f].sum().round(3); T=np.exp(t); print(name,'ess',n,'median/CI',md.round(),lo.round(),hi.round(),'5%',l5.round(),'mode',x[h.argmax()].round())
    print('  P(100-200)',pr((T>100)&(T<200)),'P(>300)',pr(T>300),'P(<500)',pr(T<500),'P(>1000)',pr(T>1000),'P(>2000)',pr(T>2000),'prior P(<500)',((np.log(500)-lim[0])/(lim[1]-lim[0])).round(2),'prior >1000',((lim[1]-np.log(1000))/(lim[1]-lim[0])).round(2))
fig.tight_layout(); fig.savefig('cache/sbi/tau_posterior.png')
