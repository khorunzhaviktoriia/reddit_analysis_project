"""Thread-bootstrap intervals and Cohen's h for the report (Section 8, Table 3 and Appendix Table 4).
Run from the project root: python scripts/report_bootstrap.py"""
import pandas as pd, numpy as np
df=pd.read_parquet('data/stance/student/top_comments_labels.parquet',columns=['submission_id','subreddit','period','top_label'])
print('null labels',df.top_label.isna().sum())
df=df.dropna(subset=['top_label'])
df['a']=(df.top_label=='against').astype(np.int32); df['p']=(df.top_label=='pro').astype(np.int32)
sh=df.groupby('period')[['a','p']].mean()*100; print(sh.round(2)); print(df.groupby('period').size())
rng=np.random.default_rng(2026)
B=1000
def thread_arrays(g):
    t=g.groupby('submission_id')[['a','p']].agg(['sum','size'])
    return t[('a','sum')].to_numpy(),t[('p','sum')].to_numpy(),t[('a','size')].to_numpy()
def boot(g):
    a,p,n=thread_arrays(g); k=len(n); out=np.empty((B,2))
    for b in range(B):
        w=np.bincount(rng.integers(0,k,k),minlength=k)
        N=(w*n).sum(); out[b]=[(w*a).sum()/N*100,(w*p).sum()/N*100]
    return out, len(n)
res={}
for per in ['T1_Y1','T1_Y2','T2_Y1','T2_Y2']:
    res[per],k=boot(df[df.period==per]); print(per,'threads',k)
def h(p1,p2): return 2*np.arcsin(np.sqrt(p2/100))-2*np.arcsin(np.sqrt(p1/100))
for (x,y) in [('T1_Y1','T2_Y2'),('T1_Y1','T1_Y2'),('T2_Y1','T2_Y2')]:
    for j,m in enumerate(['against','pro']):
        d=res[y][:,j]-res[x][:,j]; pt=sh.loc[y].iloc[j]-sh.loc[x].iloc[j]
        print(x,y,m,f'diff {pt:+.2f} CI [{np.percentile(d,2.5):+.2f},{np.percentile(d,97.5):+.2f}] h={h(sh.loc[x].iloc[j],sh.loc[y].iloc[j]):+.3f}')
# term level
df['term']=df.period.str[:2]
tsh=df.groupby('term')[['a','p']].mean()*100; print(tsh.round(2))
rt={t:boot(df[df.term==t])[0] for t in ['T1','T2']}
for j,m in enumerate(['against','pro']):
    d=rt['T2'][:,j]-rt['T1'][:,j]; pt=tsh.loc['T2'].iloc[j]-tsh.loc['T1'].iloc[j]
    print('term',m,f'diff {pt:+.2f} CI [{np.percentile(d,2.5):+.2f},{np.percentile(d,97.5):+.2f}] h={h(tsh.loc["T1"].iloc[j],tsh.loc["T2"].iloc[j]):+.3f}')
# per-subreddit 2017 vs 2026 against
for s,g in df.groupby('subreddit'):
    g1=g[g.period=='T1_Y1']; g2=g[g.period=='T2_Y2']
    b1,_=boot(g1); b2,_=boot(g2)
    for j,m in enumerate(['against','pro']):
        col='a' if j==0 else 'p'
        p1=g1[col].mean()*100;p2=g2[col].mean()*100; d=b2[:,j]-b1[:,j]
        print(s,m,f'{p1:.1f}->{p2:.1f} diff {p2-p1:+.1f} CI [{np.percentile(d,2.5):+.1f},{np.percentile(d,97.5):+.1f}] h={h(p1,p2):+.2f} n={len(g1)},{len(g2)}')
