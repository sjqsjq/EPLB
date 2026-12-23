"""CPU screen of historical Qwen route windows on independently frozen placements."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from qwen_near_evolving import windows, digest, build_swap_plan, RANKS, paper_planner


def main(private, out):
    calibration = private/'q235-calibration-01'
    capture = private/'q235-near-capture-01'
    history = windows(capture)
    rows, scores = [], []
    for name in ('datafore', 'moetuner'):
        path = calibration/f'{name}.json'
        stats = json.loads(path.with_suffix('.stats.json').read_text())
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != stats['sha256']:
            raise ValueError('Independent historical placement changed')
        start = np.array(json.loads(path.read_text())['physical_to_logical_map'])
        if start.shape != (94, 128) or not np.all(np.sort(start, axis=1)==np.arange(128)):
            raise ValueError('Invalid initial placement')
        for setting, records in history.items():
            if setting == (128, 4):
                continue
            separate = any_separate = 0
            first = None
            for idx, raw, padded, blocks, sample_count in records:
                work = np.take_along_axis(padded, start, axis=1)
                plans = [build_swap_plan(work, start, RANKS, blocks, 300, t) for t in (0,1,2)]
                plan_sha = [hashlib.sha256(repr(plan.swaps).encode()).hexdigest() for plan in plans]
                # Minimum accepted size is one pair for LOCAL-083.
                final_sha = [digest(plan.placement if plan.swaps else start) for plan in plans]
                distinct = len(set(plan_sha))
                distinct_final = len(set(final_sha))
                if distinct == distinct_final == 3:
                    separate += 1
                    if first is None:
                        first = idx
                any_separate += distinct > 1 and distinct_final > 1
                for t, plan in enumerate(plans):
                    rows.append(dict(mapping=name, length=setting[0], concurrency=setting[1], window=idx,
                                     samples=sample_count, tolerance=t, budget=300, minimum_accepted_pairs=1,
                                     steps=plan.steps, candidate_checks=plan.checks, planned_pairs=len(plan.swaps),
                                     stop_reason=plan.stop_reason, distinct_plans=distinct, distinct_final_layouts=distinct_final,
                                     placement_sha256=sha, ordered_plan_sha256=plan_sha[t], final_layout_sha256=final_sha[t]))
            scores.append(dict(mapping=name, length=setting[0], concurrency=setting[1], windows=len(records),
                               fully_separated=separate, any_separated=any_separate, first_full_divergence=first,
                               fully_separated_fraction=separate/len(records), any_separated_fraction=any_separate/len(records),
                               placement_sha256=sha))
    choice = max(scores, key=lambda row: (row['fully_separated_fraction'], row['any_separated_fraction']))
    out.mkdir(parents=True, exist_ok=False)
    for filename, data in (('windows.csv',rows),('screen.csv',scores)):
        with (out/filename).open('w', newline='') as fp:
            writer=csv.DictWriter(fp,fieldnames=list(data[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    (out/'choice.json').write_text(json.dumps(choice, indent=2)+'\n')
    planner_sha=hashlib.sha256(Path(paper_planner.__file__).read_bytes()).hexdigest()
    (out/'provenance.md').write_text(
        'CPU counterfactual from verified historical 94-layer real padded route windows and frozen DataFore/MoETuner placements generated on independent historical calibration corpus. '
        'The placements are loaded unchanged and no measurement inputs are fitted. Each tolerance searches exactly the same placement and window with common 300-step budget, minimum one accepted pair, and the production planner. '
        'Previously nonseparating 128-token/C4 live condition excluded. Selection uses only separation in ordered plans and final maps, not service speed. '
        'No online migration or throughput is established by these results. Raw routing and individual input records stay private. Planner SHA256 '+planner_sha+'.\n')
    print(json.dumps(choice),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--private',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    main(a.private,a.out)
