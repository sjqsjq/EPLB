"""Check the reported aggregates against the available figure tables, offline."""
from collections import Counter
import csv
from decimal import Decimal as D, ROUND_HALF_UP
import hashlib
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
SOURCE_SHA = 'b27ce7e2d88d378ad052017401e6b300aa9f7113ac543516fa5f41318b79159f'


def rows(file):
    with (ROOT / (file + '.csv')).open(encoding='utf-8-sig', newline='') as src:
        data = list(csv.DictReader(src))
    if not data or any(None in r or None in r.values() for r in data):
        raise ValueError(file)
    return data


def check(x, expected):
    y = D(expected)
    if D(x).quantize(y, rounding=ROUND_HALF_UP) != y:
        raise ValueError(f'{x} does not round to {y}')


def reduction(value, baseline):
    return (1 - D(value) / D(baseline)) * 100


def verify():
    if len(sys.argv) == 2:
        src = Path(sys.argv[1]).read_bytes()
        if hashlib.sha256(src).hexdigest() != SOURCE_SHA:
            raise ValueError('Different manuscript revision')
        print('Source manuscript SHA-256 matches.')
    with (ROOT / 'support_sources.tsv').open(encoding='utf-8') as table:
        for record in csv.DictReader(table, delimiter='\t'):
            if hashlib.sha256((ROOT / record['file']).read_bytes()).hexdigest() != record['sha256']:
                raise ValueError(f"Support table changed: {record['file']}")
    for path in ROOT.rglob('*.csv'):
        rows(str(path.relative_to(ROOT).with_suffix('')))
    obs = rows('observations')
    savings = [r for r in obs if r['metric'] == 'execution time saving']
    src = rows('support/obs2_marginal_savings')
    assert len(src) == len(savings) == 8
    for r, s in zip(savings, src):
        assert r['scope'] == s['resulting_imbalance_region'].replace('–', '-')
        check(s['mean_execution_time_saving_us'], r['value'])
    freq = Counter((r['domain'], r['hotspot_gpu_id']) for r in rows('support/obs4_hotspots_digitized'))
    for r in obs:
        if r['metric'] == 'hotspot frequency':
            task, gpu = r['scope'].split(' GPU ')
            assert sum(v for (k, _), v in freq.items() if k == task) == 200
            check(D(freq[task, gpu]) / 2, r['value'])
    pd = rows('prefill_decode')
    assert len({r['task'] for r in pd}) == 7
    assert all(-1 <= D(r['mean_spearman_rho']) <= 1 and
               0 <= int(r['layers_rho_ge_0_7']) <= int(r['total_layers']) == 94 for r in pd)
    print('Observations: savings, digitized hotspot shares and correlation-table bounds OK.')

    source = rows('support/s54_transcribed_blocks')
    original = rows('support/original/s54_transcribed_blocks')
    # The author corrected only these four transcriptions on 2026-12-22.
    # Reconstruct the expected table from the archived, hash-checked source.
    corrected = {f'G3_PROV_PF_b{i}' for i in range(1, 5)}
    assert sum(r['label'] in corrected for r in original) == 4
    for row in original:
        if row['label'] in corrected:
            row['ttft_ms'] = str(D(row['ttft_ms']) - D('300.00'))
    assert source == original, 'Unexpected change to the author-corrected 5.4 table'
    changes = []
    for r in rows('s54_recording'):
        task = {'Prover': 'PROV', 'ARC-C': 'ARC'}[r['task']]
        subset = [x for x in source if x['task'] == task]
        data = {(x['arm'], x['block']): x for x in subset}
        assert len(data) == len(subset) == 2 * int(r['paired_blocks']) == 8
        def avg(arm, key):
            return mean(D(data[arm, b][key]) for b in '1234')
        for field, col in [('total_s', 'mean_service_time'), ('tpot_ms', 'mean_tpot'),
                           ('recorded_steps', 'recording_steps'), ('issued_swap_pairs_dedup', 'issued_swap_pairs')]:
            check(reduction(avg('PF', field), avg('ALL', field)), r[col + '_reduction_pct'])
        for field in ('total_s', 'tpot_ms'):
            assert all(D(data['PF', b][field]) < D(data['ALL', b][field]) for b in '1234')
        # Figure 11 records signed change, unlike the positive reduction columns.
        check(-reduction(avg('PF', 'ttft_ms'), avg('ALL', 'ttft_ms')), r['mean_ttft_change_pct'])
        changes.append(-reduction(avg('PF', 'tps'), avg('ALL', 'tps')))
    bounds = [r['reported_value'] for r in rows('headline') if r['scope'] == 'phase recording']
    assert len(bounds) == len(changes) == 2
    for v, expected in zip(sorted(changes), bounds):
        check(v, expected)
    print('5.4: four author corrections, signed TTFT changes, eight pairs and throughput range OK.')

    fixed = {(r['snapshot'], r['rule']): r for r in rows('support/s55_fixed_input_cost_quality')}
    gains = {(r['reported_gpu_padded_row_imbalance_ratio'], r['comparator']): r['aero_gain_pct']
             for r in rows('support/s55_service_throughput_gains')}
    swaps = {(r['reported_gpu_padded_row_imbalance_ratio'], r['method']): r['mean_committed_swap_pairs']
             for r in rows('support/s55_service_swap_counts')}
    cpu = {r['method']: r['mean_total_cpu_planning_ms'] for r in rows('support/s55_service_cpu_costs')}
    for r in rows('s55_planner'):
        c = r['comparator']
        if r['scope'] == 'C1-C4':
            key = {'Max-delta': 'maxdelta', 'BI': 'BI'}[c]
            pairs = [(fixed['C' + i, 'gap'], fixed['C' + i, key]) for i in '1234']
            costs = [reduction(a['cpu_ms_control'], b['cpu_ms_control']) for a, b in pairs]
            check(min(costs), r['cpu_reduction_min_pct'])
            check(max(costs), r['cpu_reduction_max_pct'])
            if key == 'maxdelta':
                check(max(D(b['trials']) / D(a['trials']) for a, b in pairs),
                      r['max_candidate_reduction_factor'])
                assert all(D(a['fin_max_padded']) < D(b['fin_max_padded']) for a, b in pairs)
        elif r['scope'] == 'both conditions':
            check(reduction(cpu['AERO'], cpu[c]), r['pooled_cpu_reduction_pct'])
        else:
            skew = r['scope'].split('=')[1]
            check(gains[skew, c], r['throughput_gain_pct'])
            check(reduction(swaps[skew, 'AERO'], swaps[skew, c]), r['committed_swap_pair_reduction_pct'])
    print('5.5: fixed-input costs, author gain table, swap counts and pooled CPU OK.')

    starts = rows('support/s56_all_displayed_runs')
    assert len(starts) == 24
    retained = {}
    for r in rows('s56_adaptive'):
        entries = [a for a in starts if a['policy_key'] == r['policy_key']]
        kept = [D(a['throughput_output_tokens_s_display']) for a in entries if a['throughput_status'] == 'retained']
        assert len(entries) == 8 and len(kept) == int(r['throughput_runs_per_policy']) == 7
        retained[r['policy_key']] = mean(kept)
    for r in rows('s56_adaptive'):
        if r['policy_key'] != 'P':
            check(-reduction(retained['P'], retained[r['policy_key']]), r['aero_throughput_gain_vs_policy_pct'])
    occupancy = {r['state']: r for r in rows('support/s56_state_occupancy')}
    assert sum(int(s['pooled_forward_count']) for s in occupancy.values()) == 2048
    for r in rows('s56_occupancy'):
        s = occupancy[r['state']]
        assert s['pooled_starts'] == '8' and s['total_forward_count'] == r['recorded_forwards']
        check(100 * D(s['pooled_forward_count']) / D(s['total_forward_count']), r['share_pct'])
    print('5.6: seven retained runs per policy, occupancy pooled separately over eight starts OK.')
    print('Checks concern transcription and arithmetic only. No raw runs reconstructed.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O to enable all checks')
    verify()
