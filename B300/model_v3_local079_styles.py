"""Independent 58-layer V3 no-replica DataFore-style and MoETuner-style controls."""
import argparse, hashlib, time
from pathlib import Path
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix
import run
from model_v3_local079 import check_profile,stream_path

def greedy(load):
    groups=[[] for _ in range(8)];totals=[0]*8
    for e in sorted(range(256),key=lambda i:(-int(load[i]),i)):
        r=min((i for i in range(8) if len(groups[i])<32),key=lambda i:(totals[i],i));groups[r].append(e);totals[r]+=int(load[e])
    return groups

def cluster(load):
    n=256;count=n*8;cols=np.arange(count).reshape(n,8);a=lil_matrix((n+16,count+1))
    for e in range(n):a[e,cols[e]]=1
    for r in range(8):a[n+r,cols[:,r]]=1;a[n+8+r,cols[:,r]]=load;a[n+8+r,-1]=-1
    lo=np.r_[np.ones(n),np.full(8,32),np.full(8,-np.inf)];hi=np.r_[lo[:n+8],np.zeros(8)]
    lower=np.zeros(count+1);upper=np.ones(count+1);lower[-1]=max(load.max(),np.ceil(load.sum()/8));upper[-1]=max(load[g].sum() for g in greedy(load));lower[8*int(load.argmax())]=1
    c=np.zeros(count+1);c[-1]=1
    fit=milp(c,integrality=np.ones(count+1),bounds=Bounds(lower,upper),constraints=LinearConstraint(a.tocsr(),lo,hi),options={'mip_rel_gap':.002,'time_limit':3})
    if fit.x is None or not np.allclose(fit.x,np.rint(fit.x),atol=1e-5,rtol=0):raise RuntimeError(f'No feasible ILP incumbent: {fit.message}')
    x=np.rint(fit.x[:-1]).reshape(n,8);assert (x.sum(0)==32).all() and (x.sum(1)==1).all()
    groups=[np.flatnonzero(x[:,r]).tolist() for r in range(8)];assert max(load[g].sum() for g in groups)<=fit.x[-1]+1e-4
    return groups,dict(status=int(fit.status),gap=float(fit.mip_gap),bound=float(fit.mip_dual_bound))

def make(root,flow):
    private=(root/'private').resolve();folder=private/f'v3-local079-{flow}-styles';folder.mkdir(exist_ok=True)
    domain='book' if flow=='book' else 'prover';profile,proof=check_profile(private,domain,stream_path(private,flow));load=np.asarray(run.read(profile)['logical_count']);assert load.shape[-2:]==(61,256);load=load.reshape(-1,61,256).sum(axis=0);assert np.all(load[3:].sum(axis=1)>0)
    for method in ('datafore','moetuner'):
        start=time.monotonic();maps=[list(range(256)) for _ in range(3)];stats=[]
        for row in load[3:]:
            groups,meta=(greedy(row),{}) if method=='datafore' else cluster(row)
            clusters=sorted([sorted(g) for g in groups],key=lambda g:g[0]);table=sum(clusters,[]);assert sorted(table)==list(range(256)) and all(len(g)==32 for g in clusters)
            maps.append(table);stats.append(dict(meta,peak_ratio=float(max(row[g].sum() for g in clusters)*8/row.sum())))
        run.write(folder/f'{method}.json',dict(physical_to_logical_map=maps));run.write(folder/f'{method}.stats.json',dict(proof,actual_layers=58,seconds=time.monotonic()-start,method=method,map_sha256=run.sha(folder/f'{method}.json'),layers=stats))
        print(method,'ready',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--flow',required=True);a=p.parse_args();make(a.root,a.flow)
