"""On/Off fits, time constants, misfit and effective samples of the three models (finished batches only), cache/sbi/three_models.png"""
import os, sys; sys.argv=['x']
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sbi_model as S, sbi_group as G
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':200,'legend.frameon':False})
x,se=20*S.EDGES,np.sqrt(np.diag(G.COV)); rng=np.random.default_rng(0)
fig,ax=plt.subplots(2,3,figsize=(14,8)); ax=ax.ravel()
lab=('Off states\nper trial','mean Off\nlength','fraction\nOff','On states\nper trial','mean On\nlength','fraction\nOn')
ax[0].axhline(1,color='#999999',lw=1); ax[0].errorbar(range(6),np.ones(6),yerr=1.96*se[:6]/G.obs[:6],fmt='o',color='#333333',ms=5,lw=1.2,label='data, 95%')
done=lambda b:(lambda f:os.path.exists(f) and len(np.load(f)['y'])==len(np.load(f)['q']))(f'cache/sbi/groupmore{b}wide_stpd.npz')
G.BATCHES=[b for b in (1,2,3) if done(b)]
for i,(m,tag,c,name) in enumerate((('nmda','','#2a78d6','NMDA'),('stp','wide','#eb6834','STP'),('stpd','wide','#1baf7a','STP + depression'))):
    G.TAG=tag; q,y,w=G.combined(m); k=rng.choice(len(w),20000,p=w); s=y[k]; f=G.misfit(s); o=(i-1)*.22+0
    md,lo,hi=np.percentile(s,(50,2.5,97.5),axis=0); print(name,'ess',round(1/(w**2).sum()),'misfit',np.percentile(f,(50,2.5,97.5)).round(2),'tau',np.exp(np.percentile(q[k,0],(50,2.5,97.5))).round())
    ax[0].vlines(np.arange(6)+o,lo[:6]/G.obs[:6],hi[:6]/G.obs[:6],color=c,alpha=.35,lw=6); ax[0].plot(np.arange(6)+o,md[:6]/G.obs[:6],'o',color=c,ms=5)
    for a,b in zip(ax[1:3],(6,17)):
        a.fill_between(x,lo[b:b+11],hi[b:b+11],color=c,alpha=.18,lw=0); a.plot(x,md[b:b+11],color=c,lw=2,label=name)
    e=np.linspace(*np.log((20,3000)),36); ax[3].hist(q[k,0],e,weights=np.full(len(k),1/len(k)),histtype='step',color=c,lw=2,label=name)
    ax[4].hist(np.minimum(f,3),np.linspace(.5,3,26),weights=np.full(len(k),1/len(k)),histtype='step',color=c,lw=2,label=name)
    ax[5].bar(i,1/(w**2).sum(),color=c,width=.6); ax[5].text(i,1/(w**2).sum()+4,f'{1/(w**2).sum():.0f}\nof {len(w):,}',ha='center')
for a,b,t in zip(ax[1:3],(6,17),('On lengths','Off lengths')):
    a.errorbar(x,G.obs[b:b+11],1.96*se[b:b+11],fmt='o',color='#333333',ms=4,lw=1,label='data, 95%',zorder=5)
    a.set(title=t,xlabel='length from (ms)',ylabel='sqrt(fraction of states)',xscale='log',ylim=(0,.55)); a.set_xticks((40,100,200,600),(40,100,200,600)); a.minorticks_off()
ax[0].set_xticks(range(6),lab,fontsize=8); ax[0].set(title='Summary statistics (median, 95%)',ylabel='model / data'); ax[1].legend(fontsize=8)
t=np.log((20,50,100,200,500,1000,3000)); ax[3].set_xticks(t,(20,50,100,200,500,1000,3000)); ax[3].set(title='Time constant (NMDA, or facilitation)',xlabel='ms',ylabel='posterior probability per bin'); ax[3].legend(fontsize=8,loc='upper left')
ax[4].set(title='Misfit of the posterior samples (last bin: 3 or more)',xlabel='misfit (low is better)',ylabel='probability per bin')
ax[5].set_xticks(range(3),('NMDA','STP','STP +\ndepression')); ax[5].set(title='Effective samples',ylim=(0,285))
fig.tight_layout(); fig.savefig('cache/sbi/three_models.png')
