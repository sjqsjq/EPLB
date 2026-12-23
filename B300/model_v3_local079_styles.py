"""Independent 58-layer V3 no-replica DataFore-style and MoETuner-style controls."""
import argparse, hashlib, time
from pathlib import Path
import numpy as np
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
    # Supply the known feasible greedy assignment to the actual HiGHS MILP
    # solver. The previous cold solve timed out before finding an incumbent.
    from scipy.optimize._highspy import _core as highs
    matrix=a.tocsc();lp=highs.HighsLp();lp.num_col_=count+1;lp.num_row_=n+16
    lp.col_cost_=c;lp.col_lower_=lower;lp.col_upper_=upper;lp.row_lower_=lo;lp.row_upper_=hi
    lp.integrality_=[highs.HighsVarType.kInteger]*(count+1)
    lp.a_matrix_.num_col_=count+1;lp.a_matrix_.num_row_=n+16;lp.a_matrix_.format_=highs.MatrixFormat.kColwise
    lp.a_matrix_.start_=matrix.indptr;lp.a_matrix_.index_=matrix.indices;lp.a_matrix_.value_=matrix.data
    solver=highs._Highs();solver.setOptionValue('output_flag',False);solver.setOptionValue('threads',1);solver.setOptionValue('time_limit',3.0);solver.setOptionValue('mip_rel_gap',.002)
    if solver.passModel(lp)!=highs.HighsStatus.kOk:raise RuntimeError('HiGHS model rejected')
    incumbent=np.zeros(count+1);groups=greedy(load)
    for r,g in enumerate(groups):incumbent[cols[g,r]]=1
    incumbent[-1]=max(load[g].sum() for g in groups)
    if solver.setSolution(count+1,np.arange(count+1,dtype=np.int32),incumbent)!=highs.HighsStatus.kOk:raise RuntimeError('HiGHS incumbent rejected')
    solver.run();solution=solver.getSolution();info=solver.getInfo();values=np.asarray(solution.col_value)
    if not solution.value_valid or not np.allclose(values,np.rint(values),atol=1e-5,rtol=0):raise RuntimeError('No feasible integer solution')
    x=np.rint(values[:-1]).reshape(n,8);assert (x.sum(0)==32).all() and (x.sum(1)==1).all()
    groups=[np.flatnonzero(x[:,r]).tolist() for r in range(8)];assert max(load[g].sum() for g in groups)<=values[-1]+1e-4
    return groups,dict(status=str(solver.getModelStatus()),gap=float(info.mip_gap),bound=float(info.mip_dual_bound),incumbent_peak=int(incumbent[-1]),solver_peak=int(values[-1]))

def make(root,flow):
    private=(root/'private').resolve();folder=private/f'v3-local079-{flow}-styles';folder.mkdir(exist_ok=True)
    domain='book' if flow=='book' else 'prover';profile,proof=check_profile(private,domain,stream_path(private,flow));load=np.asarray(run.read(profile)['logical_count'])
    if flow=='dual':
        second,second_proof=check_profile(private,'book',stream_path(private,flow));load=load+np.asarray(run.read(second)['logical_count']);proof=dict(prover=proof,book=second_proof)
    assert load.shape[-2:]==(61,256);load=load.reshape(-1,61,256).sum(axis=0);assert np.all(load[3:].sum(axis=1)>0)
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
