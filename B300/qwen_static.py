"""Two capacity-16 static controls from one independent Prefill calibration."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


def greedy(load):
    groups = [[] for _ in range(8)]
    totals = [0]*8
    for e in sorted(range(128), key=lambda i:(-int(load[i]),i)):
        r = min((i for i in range(8) if len(groups[i])<16),key=lambda i:(totals[i],i))
        totals[r] += int(load[e])
        groups[r].append(e)
    return groups


def cluster(load):
    from scipy.optimize import milp,LinearConstraint,Bounds
    from scipy.sparse import csr_matrix
    # x[e,r] in {0,1}, exactly one rank per expert, sixteen experts per rank.
    # The last variable upper bounds the per-rank sum of Prefill route counts.
    a = np.zeros((144,1025))
    cols = np.arange(1024).reshape(128,8)
    for e in range(128):
        a[e,cols[e]] = 1
    for r in range(8):
        a[128+r,cols[:,r]] = 1
        a[136+r,cols[:,r]] = load
        a[136+r,-1] = -1
    lo = np.r_[np.ones(128),np.full(8,16),np.full(8,-np.inf)]
    hi = np.r_[lo[:136],np.zeros(8)]
    lb,ub = np.zeros(1025),np.ones(1025)
    lb[-1],ub[-1] = max(load.max(),np.ceil(load.sum()/8)),np.inf
    lb[8*int(load.argmax())] = 1  # rank labels are interchangeable
    goal = np.zeros(1025)
    goal[-1] = 1
    fit = milp(goal,integrality=np.ones(1025),bounds=Bounds(lb,ub),
               constraints=LinearConstraint(csr_matrix(a),lo,hi),
               options={"mip_rel_gap":0.002,"time_limit":3})
    if fit.x is None or not np.allclose(fit.x,np.rint(fit.x),atol=1e-5,rtol=0):
        raise RuntimeError(f"No feasible integer clustering: {fit.message}")
    x = np.rint(fit.x[:-1]).reshape(128,8)
    if not (x.sum(0)==16).all() or not (x.sum(1)==1).all():
        raise ValueError("Invalid cluster sizes")
    groups = [np.flatnonzero(x[:,r]).tolist() for r in range(8)]
    if max(load[g].sum() for g in groups)>fit.x[-1]+1e-4:
        raise ValueError("Invalid peak bound")
    return groups,dict(status=int(fit.status),gap=float(fit.mip_gap),bound=float(fit.mip_dual_bound))


def construct(profile,method):
    if profile.shape!=(94,128) or profile.dtype.kind not in "iu" or (profile<0).any() or (profile.sum(1)==0).any():
        raise ValueError("Expected 94 nonempty Qwen layers")
    maps,stats = [],[]
    for load in profile:
        if method=="datafore":
            groups,meta = greedy(load),{}
        elif method=="moetuner":
            groups,meta = cluster(load)
        else:
            raise ValueError(method)
        clusters = sorted([sorted(g) for g in groups],key=lambda g:g[0])
        table = sum(clusters,[])
        if sorted(table)!=list(range(128)) or any(len(g)!=16 for g in clusters):
            raise ValueError("Invalid static assignment")
        maps.append(table)
        stats.append(dict(meta, peak_ratio=float(max(load[g].sum() for g in clusters)*8/load.sum())))
    return maps,stats


def main(folder,method):
    import scipy
    profile = np.load(folder/"profile.npy",allow_pickle=False)
    start = time.monotonic()
    maps,stats = construct(profile,method)
    path = folder/(method+".json")
    path.write_text(json.dumps(dict(physical_to_logical_map=maps),separators=(",",":")))
    record = dict(seconds=time.monotonic()-start,scipy=scipy.__version__,numpy=np.__version__,
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  profile_sha256=hashlib.sha256(profile.tobytes()).hexdigest(),
                  max_peak_ratio=max(s["peak_ratio"] for s in stats),
                  max_gap=max(s.get("gap",0) for s in stats),
                  limited=sum(s.get("status",0)!=0 for s in stats))
    print(record)
    (folder/(method+".stats.json")).write_text(json.dumps(dict(record,layers=stats)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("method",choices=("datafore","moetuner"))
    args=p.parse_args()
    main(args.folder,args.method)
