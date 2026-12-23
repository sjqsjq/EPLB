"""Actual FP8 contiguous grouped-GEMM timings for the paired independent Flash row shapes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

import torch
import torch.distributed as dist


def fp8_constant(shape):
    # Fixed, nonzero synthetic operands. Both placements execute identical
    # dense precision and arithmetic; only expert group row lengths differ.
    try:return torch.full(shape,0.125,device='cuda',dtype=torch.float8_e4m3fn)
    except RuntimeError:return torch.full(shape,0.125,device='cuda',dtype=torch.bfloat16).to(torch.float8_e4m3fn)


def scale(rows,k,groups=None):
    from sglang.srt.layers.deep_gemm_wrapper.configurer import DEEPGEMM_SCALE_UE8M0,DEEPGEMM_NEED_TMA_ALIGNED_SCALES
    if DEEPGEMM_SCALE_UE8M0:
        # Native normal DeepEP scatter and requantized block-FP8 weights use
        # MN-major packed UE8M0. Four scale bytes encode exponent 127 (1.0).
        shape=(((k+511)//512),rows) if groups is None else (groups,(k+511)//512,rows)
        return torch.full(shape,0x7f7f7f7f,device='cuda',dtype=torch.int32).transpose(-1,-2)
    if groups is None:
        s=torch.ones((rows,(k+127)//128),device='cuda',dtype=torch.float32)
        if DEEPGEMM_NEED_TMA_ALIGNED_SCALES:
            from sglang.kernels.ops.moe.ep_moe_kernels import tma_align_input_scale
            s=tma_align_input_scale(s)
        return s
    return torch.ones((groups,(rows+127)//128,(k+127)//128),device='cuda',dtype=torch.float32)


def worker(shapes_path,out,fp4=False):
    import deep_gemm
    rank,world,device=(int(os.environ[k]) for k in ('RANK','WORLD_SIZE','LOCAL_RANK'))
    if world!=8:raise ValueError('Expected eight ranks')
    torch.cuda.set_device(device);dist.init_process_group('nccl',device_id=torch.device('cuda',device))
    from sglang.srt.layers.deep_gemm_wrapper.configurer import ENABLE_JIT_DEEPGEMM,DEEPGEMM_SCALE_UE8M0,DEEPGEMM_NEED_TMA_ALIGNED_SCALES
    if not ENABLE_JIT_DEEPGEMM:raise ValueError('Actual warmed runtime FP8 backend unavailable')
    data=json.loads(shapes_path.read_text());shapes=data['shapes'];modes=('identity','static')
    max_m=max(sum(rows[rank]) for mode in modes for rows in shapes[mode])
    dims=((4608,5120),(5120,2304));weights=[];inputs=[];outputs=[]
    def activation_scale(m,k):
        if not fp4:return scale(m,k)
        raw=torch.ones((m,k//128),device='cuda',dtype=torch.float32)
        return deep_gemm.transform_sf_into_required_layout(raw,mn=m,k=k,recipe=(1,128),disable_ue8m0_cast=False)
    for n,k in dims:
        if fp4:
            # Two E2M1 values of +1 per packed byte, UE8M0 unit weight scales.
            packed=torch.full((48,n,k//2),0x22,device='cuda',dtype=torch.int8)
            raw=torch.ones((48,n,k//32),device='cuda',dtype=torch.float32)
            weight_scale=deep_gemm.transform_sf_into_required_layout(raw,mn=n,k=k,recipe=(1,32),num_groups=48,disable_ue8m0_cast=False)
            weights.append((packed,weight_scale))
        else:
            weights.append((fp8_constant((48,n,k)),scale(n,k,48)))
        inputs.append(fp8_constant((max_m,k)));outputs.append(torch.empty((max_m,n),device='cuda',dtype=torch.bfloat16))
    rank_rows=[]
    # Each layer under each placement consumes the same synthetic FP8 weight
    # geometry and the real aligned expert-cardinality list for this rank.
    for layer in range(40):
        prepared={}
        for mode in modes:
            counts=shapes[mode][layer][rank]
            if len(counts)!=48 or any(c<0 or c%128 for c in counts):raise ValueError('Invalid real aligned shape')
            m=sum(counts);idx=torch.repeat_interleave(torch.arange(48,device='cuda',dtype=torch.int32),torch.tensor(counts,device='cuda'),output_size=m)
            if idx.numel()!=m:raise ValueError('Actual grouping length differs')
            prepared[mode]=(m,idx,[activation_scale(m,k) for _,k in dims] if m else [])
        def pair(mode,timed=False):
            m,idx,scales=prepared[mode]
            if not m:return (0.0,0.0,0.0) if timed else None
            if timed:
                e=[torch.cuda.Event(enable_timing=True) for _ in range(3)];e[0].record()
            for i in range(2):
                kwargs=dict(recipe_a=(1,128),recipe_b=(1,32)) if fp4 else {}
                deep_gemm.m_grouped_fp8_gemm_nt_contiguous((inputs[i][:m],scales[i]),weights[i],outputs[i][:m],idx,**kwargs)
                if timed:e[i+1].record()
            if timed:
                e[2].synchronize();return e[0].elapsed_time(e[1]),e[1].elapsed_time(e[2]),e[0].elapsed_time(e[2])
        for mode in modes:
            pair(mode);torch.cuda.synchronize()
            m,_,_=prepared[mode]
            if m and any(not bool(torch.isfinite(output[:m: max(1,m//16),::128]).all()) for output in outputs):
                raise ValueError('Synthetic grouped GEMM output is nonfinite')
            if fp4 and m and any(not bool((output[:m:max(1,m//16),::128]==k*0.125).all()) for output,(_,k) in zip(outputs,dims)):
                raise ValueError('Packed FP4 synthetic arithmetic differs from expected')
        for iteration in range(3):
            for mode in (modes if iteration%2==0 else tuple(reversed(modes))):
                dist.barrier();torch.cuda.synchronize();g,u,total=pair(mode,True)
                rank_rows.append(dict(rank=rank,physical_layer=layer,mode=mode,iteration=iteration,actual_aligned_rows=prepared[mode][0],
                    actual_active_experts=sum(c>0 for c in shapes[mode][layer][rank]),gateup_gpu_ms=g,down_gpu_ms=u,paired_gemms_gpu_ms=total))
    out.mkdir(parents=True,exist_ok=True)
    (out/f'rank-{rank}.json').write_text(json.dumps(rank_rows)+'\n')
    if rank==0:
        (out/'backend.json').write_text(json.dumps(dict(backend='deep_gemm.m_grouped_fp8_gemm_nt_contiguous',actual_fp8=True,weight_dtype='packed_fp4_e2m1' if fp4 else 'fp8_e4m3',
             actual_fp4_weight=fp4,activation_recipe=[1,128] if fp4 else None,weight_recipe=[1,32] if fp4 else None,
             synthetic_arithmetic_checked=fp4,ue8m0_scales=fp4 or DEEPGEMM_SCALE_UE8M0,
             actual_weight_scale_dtype=str(weights[0][1].dtype),actual_weight_scale_stride=list(weights[0][1].stride()),
             tma_aligned_scales=fp4 or DEEPGEMM_NEED_TMA_ALIGNED_SCALES,
             groups=48,dimensions=dims,actual_forward_ordinal=data['proof']['actual_holdout_forward_ordinal'],synthetic_operands=True),indent=2)+'\n')
    dist.barrier();dist.destroy_process_group()


def spawn(root,fp4=False):
    private=(root/'private').resolve();folder=private/'v41flash-group-shape-replay-01';source=private/'v41flash-fixed-cohort-13/prover-identity'
    launch=json.loads((source/'launch.json').read_text());flags=launch['flags'];flags['PYTHONPATH']=str(private/('v41flash-static-fit-no-replica-01/runtime' if fp4 else 'v41flash-native-phase-audit-01/runtime'))
    subprocess.run([launch['argv'][0],'-m','torch.distributed.run','--standalone','--nproc-per-node=8',str(Path(__file__).resolve()),
                    '--shapes',str(folder/'shapes.json'),'--out',str(folder/('kernel-fp4' if fp4 else 'kernel'))]+(['--fp4'] if fp4 else []),env=dict(os.environ,**flags),check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path);p.add_argument('--shapes',type=Path);p.add_argument('--out',type=Path);p.add_argument('--fp4',action='store_true');a=p.parse_args()
    try:
        if a.root:spawn(a.root,a.fp4)
        else:worker(a.shapes,a.out,a.fp4)
    except BaseException:
        traceback.print_exc();raise
