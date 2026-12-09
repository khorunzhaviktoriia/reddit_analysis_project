"""Paired comparison of the retrained model and Claude on the 2,656 representative comments (report Section 2.4).
Run from the project root: python scripts/report_model_vs_claude.py"""
import pandas as pd, numpy as np
s=pd.read_csv('data/top_comments/claude_sample.csv',usecols=['id','subreddit','period'],dtype=str)
cl=pd.read_csv('data/top_comments/claude_labels.csv',dtype=str).set_index('id')['label']
tl=pd.read_parquet('data/stance/student/top_comments_labels.parquet',columns=['id','top_label']).set_index('id')['top_label']
s['claude']=s.id.map(cl); s['model']=s.id.map(tl)
print('missing model',s.model.isna().sum(), 'claude',s.claude.isna().sum())
s=s.dropna()
C=['against','neutral','pro']
ct=pd.crosstab(s.claude,s.model).reindex(index=C,columns=C,fill_value=0); print(ct)
m=ct.to_numpy(); po=np.trace(m)/m.sum(); pe=(m.sum(0)*m.sum(1)).sum()/m.sum()**2
print('agreement %.3f kappa %.3f opposite %.3f'%(po,(po-pe)/(1-pe),(m[0,2]+m[2,0])/m.sum()))
W={'T1':{'T1_Y1':.5301,'T1_Y2':.4699},'T2':{'T2_Y1':.5817,'T2_Y2':.4183}}
P=['T1_Y1','T1_Y2','T2_Y1','T2_Y2']
idx={p:np.flatnonzero(s.period.to_numpy()==p) for p in P}
A={k:np.stack([(s[k]==c).to_numpy(float) for c in C],1) for k in ['claude','model']}
for p in P: print(p,len(idx[p]),'claude',(A['claude'][idx[p]].mean(0)*100).round(1),'model',(A['model'][idx[p]].mean(0)*100).round(1))
rng=np.random.default_rng(7);B=4000
draws={p:idx[p][rng.integers(0,len(idx[p]),(B,len(idx[p])))] for p in P}
def est(k,d=None):
    sh={p:(A[k][idx[p]].mean(0) if d is None else A[k][d[p]].mean(1)) for p in P}
    out={'17-26':sh['T2_Y2']-sh['T1_Y1']}
    T={t:sum(w*sh[p] for p,w in W[t].items()) for t in W}; out['term']=T['T2']-T['T1']
    return out
pc=est('claude');pm=est('model');bc=est('claude',draws);bm=est('model',draws)
for key in ['17-26','term']:
  for j,c in enumerate(C):
    d=bm[key][...,j]-bc[key][...,j]
    q=lambda x:np.quantile(x,[.005,.995])*100
    print(key,c,'claude %+.1f %s'%(pc[key][j]*100,q(bc[key][...,j]).round(1)),'model %+.1f %s'%(pm[key][j]*100,q(bm[key][...,j]).round(1)),'model-claude %+.1f %s'%((pm[key][j]-pc[key][j])*100,q(d).round(1)))
# benchmark: retrained model vs manual change already in other nb. Cohen h for claude
h=lambda a,b:2*np.arcsin(np.sqrt(b/100))-2*np.arcsin(np.sqrt(a/100))
print('h against 17-26',round(h(69.9,82.1),3),'pro',round(h(9.0,3.9),3),'term against',round(h(72.4,79.1),3),'term pro',round(h(8.4,5.8),3))
