"""Install a single run-time tolerance control and an untimed route capture switch."""
import argparse
from pathlib import Path
import shutil


def one(text,old,new):
    if text.count(old)!=1:
        raise ValueError(f'Unexpected threshold patch anchor: {old[:80]}')
    return text.replace(old,new)


def patch(code,package):
    source=code/'OEPLB/src'
    config=source/'config.py';text=config.read_text()
    text=one(text,'    experiment_variant: str = ""\n','    experiment_variant: str = ""\n    stop_tolerance: int = 1\n    near_capture: bool = False\n')
    text=one(text,'    def __post_init__(self):\n','    def __post_init__(self):\n        if self.stop_tolerance not in (0,1,2):\n            raise ValueError("Unsupported stopping tolerance")\n')
    anchor="            experiment_variant=os.environ.get('AERO_EXPERIMENT_VARIANT', ''),\n"
    text=one(text,anchor,anchor+"            stop_tolerance=int(os.environ.get('AERO_STOP_TOLERANCE','1')),\n            near_capture=os.environ.get('AERO_NEAR_CAPTURE')=='1',\n")
    compile(text,str(config),'exec');config.write_text(text)
    planner=source/'paper_planner.py';text=planner.read_text()
    text=one(text,'    checks: int\n','    checks: int\n    stop_reason: str = ""\n    residual_eligible: int = 0\n')
    text=one(text,'def compute_headroom(padded_rows, num_ranks, block_size) -> Headroom:',
                  'def compute_headroom(padded_rows, num_ranks, block_size, tolerance=1) -> Headroom:')
    text=one(text,'remaining > 1)','remaining > tolerance)')
    text=one(text,'budget=300) -> SwapPlan:','budget=300, tolerance=1) -> SwapPlan:')
    text=one(text,'stats = compute_headroom(padded_rows, num_ranks, block_size)','stats = compute_headroom(padded_rows, num_ranks, block_size,tolerance)')
    text=one(text,'peak - stats.lower_bounds[layer] >= 2 * block','peak - stats.lower_bounds[layer] >= (tolerance + 1) * block')
    text=one(text,'    return SwapPlan(placement, swaps, steps, checks)',
             '''    residual=compute_headroom(np.asarray(rows,dtype=np.int64),num_ranks,block_size,tolerance)
    eligible=int(residual.eligible.sum())
    reason="budget" if steps==budget and queue else "no_candidate" if eligible else "threshold"
    return SwapPlan(placement,swaps,steps,checks,reason,eligible)''')
    compile(text,str(planner),'exec');planner.write_text(text)
    controller=source/'controller.py';text=controller.read_text()
    anchor='        if cfg.async_migration:\n'
    text=one(text,anchor,'        logger.info("[B300-NEAR-CONFIG] tolerance=%d capture=%d",cfg.stop_tolerance,int(cfg.near_capture))\n'+anchor)
    start=text.index('    def _evaluate_aero_window(');end=text.index('    def _update_sensitivity_calibration(',start)
    block=text[start:end]
    block=one(block,'stats = compute_headroom(work, self.ep_size, blocks)',
                   'stats = compute_headroom(work, self.ep_size, blocks,self.cfg.stop_tolerance)')
    anchor='            plan = build_swap_plan(work, mapping, self.ep_size, blocks, self.cfg.max_total_ops)'
    block=one(block,anchor,'''            plan = build_swap_plan(work,mapping,self.ep_size,blocks,self.cfg.max_total_ops,self.cfg.stop_tolerance)
            if self._rank==0:
                logger.info("[B300-NEAR-STOP] window=%d tolerance=%d reason=%s residual_eligible=%d steps=%d",
                            self.window_count,self.cfg.stop_tolerance,plan.stop_reason,plan.residual_eligible,plan.steps)''')
    anchor='        self._clear_loads()\n'
    block=one(block,anchor,'''        if self.cfg.near_capture and self._rank==0 and samples:
            import numpy as np
            import os
            np.savez(os.path.join(os.environ["B300_NEAR_WINDOWS"],f"{self.window_count:04d}.npz"),
                     raw=raw.cpu().numpy(),padded=work,mapping=mapping,blocks=blocks,samples=samples)
'''+anchor)
    block=one(block,'        if plan and len(plan.swaps) >= self.cfg.min_swap_ops:',
                    '        if not self.cfg.near_capture and plan and len(plan.swaps) >= self.cfg.min_swap_ops:')
    text=text[:start]+block+text[end:]
    compile(text,str(controller),'exec');controller.write_text(text)
    for f in (config,planner,controller):
        shutil.copyfile(f,package/'srt/managers/pb_oeplb'/f.name)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('code',type=Path);p.add_argument('package',type=Path)
    a=p.parse_args();patch(a.code,a.package)
