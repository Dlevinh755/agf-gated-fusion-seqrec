import numpy as np, pandas as pd, json, sys
from scipy.stats import wilcoxon
import miniparquet as mp
R='/mnt/user-data/uploads/experiment/results/runs'
CFG={'scientific':{'SASRec':'d0.2','SASRecF':'d0.2','FDSA':'d0.5','AGF-SASRec':'d0.2'},
     'games':{'SASRec':'d0.5','SASRecF':'d0.5','FDSA':'d0.5','AGF-SASRec':'d0.2'}}
def load(ds,m):
    fr=[]
    for s in (2023,2024,2025):
        d=mp.read(f'{R}/{ds}/{m}/{CFG[ds][m]}/seed{s}/per_user.parquet')
        o=np.argsort(d['user_id']); fr.append({k:v[o] for k,v in d.items()})
    for f in fr[1:]:
        assert (f['user_id']==fr[0]['user_id']).all() and (f['item_id']==fr[0]['item_id']).all()
    return fr
def holm(p):
    p=np.asarray(p);o=np.argsort(p);m=len(p);adj=np.empty(m);run=0
    for r,i in enumerate(o): run=max(run,(m-r)*p[i]);adj[i]=min(run,1)
    return adj
out={}; rows=[]
data={ds:{m:load(ds,m) for m in CFG[ds]} for ds in CFG}
for ds in CFG:
    for m,fr in data[ds].items():   # kiểm tra khớp summary
        print(ds,m,'N@10 mean over seeds',round(float(np.mean([f['ndcg@10'].mean() for f in fr])),5))
for ds in CFG:
    a=np.mean([f['ndcg@10'] for f in data[ds]['AGF-SASRec']],0); b=np.mean([f['ndcg@10'] for f in data[ds]['SASRecF']],0)
    d=a-b; p=wilcoxon(a,b,alternative='two-sided').pvalue
    rows.append(dict(dataset=ds,a='AGF-SASRec',b='SASRecF',n_users=len(a),mean_a=a.mean(),mean_b=b.mean(),diff=d.mean(),rel_diff=d.mean()/b.mean(),wins_a=int((d>0).sum()),wins_b=int((d<0).sum()),p=p))
df=pd.DataFrame(rows); df['p_holm']=holm(df.p); df['significant']=df.p_holm<0.05
print(df.to_string()); df.to_csv('/home/claude/out/stats_extra.csv',index=False)
# cold-start
cold=[]
for ds in CFG:
    g=mp.read(f'{R}/{ds}/AGF-SASRec/d0.2/seed2023/gates.parquet')
    tc=dict(zip(g['item_id'],g['train_count']))
    n_items=len(tc); n0=sum(1 for v in tc.values() if v==0)
    ref=data[ds]['AGF-SASRec'][0]
    cnt=np.array([tc.get(i,-1) for i in ref['item_id']])
    print(ds,'items in gates',n_items,'items with train_count==0',n0,'users missing item',int((cnt==-1).sum()))
    mask=cnt==0
    for m,fr in data[ds].items():
        rk=np.mean([ (f['rank']<=10)[mask].mean() if mask.any() else np.nan for f in fr]) if mask.any() else np.nan
        nd=np.mean([f['ndcg@10'][mask].mean() for f in fr]) if mask.any() else np.nan
        cold.append(dict(dataset=ds,model=m,n_users_cold=int(mask.sum()),share=mask.mean(),recall10=rk,ndcg10=nd,
             ranks_median=float(np.median(np.mean([f['rank'][mask] for f in fr],0))) if mask.any() else np.nan))
    print(ds,'rank column min',ref['rank'].min(),'max',ref['rank'].max())
c=pd.DataFrame(cold); print(c.to_string()); c.to_csv('/home/claude/out/cold_start_n0.csv',index=False)
print('--- thêm R@100, R@1000, median rank (trung bình 3 seed)')
ext=[]
for ds in CFG:
    g=mp.read(f'{R}/{ds}/AGF-SASRec/d0.2/seed2023/gates.parquet'); tc=dict(zip(g['item_id'],g['train_count']))
    ref=data[ds]['AGF-SASRec'][0]; mask=np.array([tc[i]==0 for i in ref['item_id']])
    for m,fr in data[ds].items():
        r=[f['rank'][mask] for f in fr]
        ext.append(dict(dataset=ds,model=m,n=int(mask.sum()),R10=np.mean([(x<=10).mean() for x in r]),R100=np.mean([(x<=100).mean() for x in r]),R1000=np.mean([(x<=1000).mean() for x in r]),med_rank=np.mean([np.median(x) for x in r]),n_items=len(tc)))
e=pd.DataFrame(ext);print(e.round(4).to_string());e.to_csv('/home/claude/out/cold_start_n0_ext.csv',index=False)
