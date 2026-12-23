"""CPU-only closeout of the saved P/D and drained 32-output records."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import spearmanr

import qwen_local084_pd as pd
from qwen_local087_window_audit import read_arm, kv_tokens


def read(path):
    return json.loads(path.read_text())


def load_pd_case(path, length):
    inputs = read(path / 'input.json')
    responses = read(path / 'response.json')
    if len(inputs) != 32 or len(responses) != len(inputs):
        raise ValueError('Incomplete ordered batch')
    for ids, response in zip(inputs, responses):
        meta = response['meta_info']
        if (meta['prompt_tokens'] != len(ids) or meta['completion_tokens'] != length
                or meta.get('cached_tokens', 0) or len(response['output_ids']) != length):
            raise ValueError('Actual response length or cache differs')
    paths = sorted(path.glob('*.pt'))
    if len(paths) != 8:
        raise ValueError('Eight rank records required')
    matrices, meta = pd.counts(paths, sum(map(len, inputs)), len(inputs), length,
                               include_first64=True)
    with np.load(path / 'counts.npz') as saved:
        for key in saved.files:
            stage = 'decode_all' if key == 'decode' else key
            if not np.array_equal(saved[key], matrices[stage]):
                raise ValueError('Reconstructed counts differ from saved aggregate')
    return inputs, [r['output_ids'] for r in responses], matrices, meta


def correlations(left, right):
    values = np.array([spearmanr(x, y).statistic for x, y in zip(left, right)])
    if len(values) != 94 or not np.isfinite(values).all():
        raise ValueError('Missing or undefined layer correlations')
    return values


def pd_report(private):
    summary, layers = [], []
    for task in pd.TASKS:
        current = private / 'q235-local084-pd-01'
        old = current / 'arc-e-64' if task == 'arc-e' else private / 'q235-pd-short-01' / task
        short_in, short_out, short, short_meta = load_pd_case(old, 64)
        long_in, long_out, long, long_meta = load_pd_case(current / f'{task}-256', 256)
        if short_in != long_in:
            raise ValueError('Input IDs or order changed')
        same_prefix = sum(a == b[:64] for a, b in zip(short_out, long_out))
        same_positions = sum(x == y for a, b in zip(short_out, long_out)
                             for x, y in zip(a, b[:64]))
        short_rho = correlations(short['prefill'], short['decode_all'])
        prefix_rho = correlations(long['prefill'], long['decode_first64'])
        early_rho = correlations(long['prefill'], long['decode_first128'])
        late_rho = correlations(long['prefill'], long['decode_last128'])
        summary.append(dict(task=task, requests=len(short_in), ordered_inputs_equal=True,
            matching_first64_requests=same_prefix, first64_token_positions_equal=same_positions,
            first64_token_positions_total=len(short_in)*64,
            short_prefill_forwards=short_meta['prefill']['forwards'],
            long_prefill_forwards=long_meta['prefill']['forwards'],
            prefill_tokens=short_meta['prefill']['tokens'],
            short_decode_forwards=short_meta['decode_all']['forwards'],
            long_prefix_decode_forwards=long_meta['decode_first64']['forwards'],
            prefix_decode_tokens=long_meta['decode_first64']['tokens'],
            layers=94, equal_prefill_count_layers=int(np.all(short['prefill']==long['prefill'],axis=1).sum()),
            equal_prefix_decode_count_layers=int(np.all(short['decode_all']==long['decode_first64'],axis=1).sum()),
            short64_mean_rho=mean(short_rho), long_first64_mean_rho=mean(prefix_rho),
            first64_mean_difference=mean(prefix_rho-short_rho),
            long_prefix_lower_layers=int((prefix_rho<short_rho).sum()),
            long_first128_mean_rho=mean(early_rho), long_last128_mean_rho=mean(late_rho),
            last_minus_first128_mean=mean(late_rho-early_rho),
            last128_lower_layers=int((late_rho<early_rho).sum())))
        for layer, (a,b,c,d) in enumerate(zip(short_rho,prefix_rho,early_rho,late_rho)):
            layers.append(dict(task=task,layer=layer,short64_rho=a,long_first64_rho=b,
                               long_first128_rho=c,long_last128_rho=d))
    return summary, layers


def dual_report(private):
    rows_by_mode, metrics, timing = {}, [], []
    manifests, capacities = [], []
    for mode in ('fixed16', 'aero'):
        label = f'q235-local084-prover_book-{mode}-32'
        path, record, _ = read_arm(private, label)
        manifests.append(read(path.parent.parent / 'manifest.json'))
        capacities.append(kv_tokens(path))
        summary = read(path / 'summary.json')
        rows = [json.loads(line) for line in (path / 'requests.jsonl').open()]
        if len(rows) != 8192:
            raise ValueError('Incomplete dual stream')
        for i, row in enumerate(rows):
            if (row['index'], row['phase'], row['domain'], row['input_tokens'], row['output_tokens']) != (
                    i, i//4096, 'prover' if i<4096 else 'book', 1024, 32):
                raise ValueError('Ordered workload differs')
            if not (0 <= row['start_s'] <= row['end_s'] <= summary['duration_s']
                    and row['first_chunk_tokens'] == 1
                    and math.isfinite(row['ttft_ms']) and math.isfinite(row['tpot_ms'])):
                raise ValueError('Invalid actual client timing')
        rows_by_mode[mode] = rows
        spans = []
        for domain, segment in (('prover', rows[:4096]), ('book', rows[4096:]), ('full', rows)):
            start = min(r['start_s'] for r in segment)
            end = max(r['end_s'] for r in segment)
            duration = end-start if domain != 'full' else summary['duration_s']
            if domain != 'full':
                spans.append((start,end))
            result = dict(mode=mode,domain=domain,requests=len(segment),input_tokens=1024,output_tokens=32,
                first_send_s=start,last_completion_s=end,duration_s=duration,
                requests_per_s=len(segment)/duration,output_tokens_per_s=len(segment)*32/duration,
                mean_ttft_ms=mean(r['ttft_ms'] for r in segment),mean_tpot_ms=mean(r['tpot_ms'] for r in segment))
            if domain == 'full':
                for key in ('requests_per_s','output_tokens_per_s','mean_ttft_ms','mean_tpot_ms'):
                    if not math.isclose(result[key],summary[key],rel_tol=1e-10):
                        raise ValueError('Full metric differs from recorded summary')
            metrics.append(result)
        (start,p_end),(b_start,end) = spans
        gap = b_start-p_end
        if gap < 0:
            raise ValueError('Prover was not drained')
        reconstructed = (p_end-start)+gap+(end-b_start)
        full = summary['duration_s']
        timing.append(dict(mode=mode,prover_duration_s=p_end-start,drain_gap_s=gap,
            book_duration_s=end-b_start,segment_sum_with_gap_s=reconstructed,
            initial_client_overhead_s=start,final_client_overhead_s=full-end,
            full_client_duration_s=full,residual_s=full-reconstructed,
            closure_error_s=full-(reconstructed+start+(full-end)),
            committed_pairs=record[0]['committed_pairs']))
    if len(set(capacities)) != 1 or any(manifests[0][key]!=manifests[1][key]
            for key in ('runtime_code_sha','strict_source_sha256','config')):
        raise ValueError('Dual runtime or realized capacity differs')
    matches = []
    for domain, lo, hi in (('prover',0,4096),('book',4096,8192),('full',0,8192)):
        fixed, aero = (rows_by_mode[mode][lo:hi] for mode in ('fixed16','aero'))
        keys = ('index','phase','domain','input_sha256','input_tokens','output_tokens')
        if any(any(a[k]!=b[k] for k in keys) for a,b in zip(fixed,aero)):
            raise ValueError('Paired index, input or length differs')
        exact = sum(a['output_sha256']==b['output_sha256'] for a,b in zip(fixed,aero))
        matches.append(dict(domain=domain,requests=len(fixed),input_tokens=1024,output_tokens=32,
                            matching_requests=exact,agreement_pct=100*exact/len(fixed),
                            matched_kv_tokens=capacities[0]))
    gains = []
    for domain in ('prover','book','full'):
        fixed,aero = [next(r for r in metrics if r['mode']==mode and r['domain']==domain)
                      for mode in ('fixed16','aero')]
        gains.append(dict(domain=domain,**{k+'_change_pct':100*(aero[k]/fixed[k]-1)
            for k in ('duration_s','requests_per_s','output_tokens_per_s','mean_ttft_ms','mean_tpot_ms')}))
    return metrics,timing,matches,gains


def report(private,out):
    pd_summary,pd_layers = pd_report(private)
    metrics,timing,matches,gains = dual_report(private)
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in (('pd-summary',pd_summary),('pd-layers',pd_layers),('dual-phases',metrics),
                      ('dual-time-closure',timing),('dual-output-agreement',matches),('dual-changes',gains)):
        pd.pd.write_csv(out / (name+'.csv'),rows)
    (out/'provenance.md').write_text(
        'LOCAL-088 CPU-only closeout. Re-read all eight original rank tensors for each 64/256 '
        'case (ARC-E short from q235-local084-pd-01, other short tasks from q235-pd-short-01). '
        'Validated ordered input IDs, actual response lengths, no cached prompt tokens, Identity '
        'maps, ordered rank forward IDs, per-layer top-k totals, global stage/token counts, '
        'and exact equality to saved stage histograms. Compared short output IDs to the long '
        'response first 64 IDs. First 64 generated tokens use Prefill plus 63 Decode forwards; '
        'same-long-trajectory comparisons use first 127 and final 128 Decode forwards. Spearman '
        'uses 128 expert counts per layer, equally weighted across 94 layers. '
        'Dual records are the completed q235-local084-prover_book-fixed16-32 and '
        'q235-local084-prover_book-aero-32 arms. Validated actual done/audit, ordered workload '
        'and output digest integrity, runtime/config and eight-rank KV equality. Phase spans '
        'use earliest send through latest completion; full throughput uses recorded client wall '
        'duration including initial/final overhead. All TPOT values require single-token first '
        'chunks. Output comparison uses whole-output digest, same index/input digest/input and '
        'output lengths; no per-token divergence position or reason is available for dual arms. '
        'No GPU work. Raw IDs, tensors, responses and per-request digests remain private.\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    report(args.private,args.out)
