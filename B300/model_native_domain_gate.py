"""Verify domain-specific actual fixed outputs without overriding a failed whole-group gate."""
import argparse
import csv
from pathlib import Path

import run
from model_fixed_cohort import traces
from model_native_budget_flash import effective_budget
from model_native_budget_other import paths
from model_formal_arm_report import write_csv


def report(root, mid, out, late=False):
    _, original, folder, _, _ = paths(root, mid, late)
    target = folder / 'aero'
    config = run.read(folder / 'cohorts.json')
    records = run.read(target / 'outputs.json')
    memberships = traces(target)[3]
    original_gate = run.read(folder / 'gate.json')
    rank_rows = list(csv.DictReader((folder / 'fixed-rank-evidence.csv').open()))
    windows = list(csv.DictReader((folder / 'fixed-policy-windows.csv').open()))
    commits = list(csv.DictReader((folder / 'fixed-commit-cohorts.csv').open()))
    structural = bool((target / 'done.json').exists() and effective_budget(target)
                      and original_gate['actual_commits'] == len(commits) and original_gate['route_samples']
                      and original_gate['planner_searches'] and not original_gate['staging_skips']
                      and len(rank_rows) == 8 and {int(r['rank']) for r in rank_rows} == set(range(8))
                      and all(r['ordered_issue_commit_equal'] == 'True' and
                              int(r['committed']) == int(r['issued']) == len(commits) and
                              int(r['committed_pairs']) == original_gate['committed_pairs'] and
                              int(r['byte_audits']) == int(r['map_audits']) == len(commits)
                              for r in rank_rows)
                      and windows and all(r['within_cap'] == 'True' for r in windows))
    references = {arm: (run.read(original / arm / 'outputs.json'), traces(original / arm)[3])
                  for arm in ('identity', 'repeat', 'blocked')}
    rows = []
    for domain in ('prover', 'book'):
        cohorts = [c for c in config['cohorts'] if (c < 128) == (domain == 'prover')]
        tags = {('trace-' if c in config['traced'] else 'batch-') + str(c) for c in cohorts}
        output = [r for r in records if r['cohort'] in cohorts]
        counts, global_counts = {}, {}
        for arm, (ref, membership) in references.items():
            baseline = [r for r in ref if r['cohort'] in cohorts]
            counts[arm] = sum((a['index'], a['input_sha256'], a['output_sha256']) ==
                              (b['index'], b['input_sha256'], b['output_sha256'])
                              for a,b in zip(output, baseline))
            global_counts[arm] = sum(tag in memberships and tag in membership
                                     and memberships[tag] == membership[tag]
                                     and all(all(v is not None for v in step) for step in memberships[tag])
                                     for tag in tags)
        domain_commits = [row for row in commits if int(row['cohort']) in cohorts]
        post_commit = sum(c > int(domain_commits[0]['cohort']) for c in cohorts) if domain_commits else 0
        passed = bool(structural and cohorts and len(output) == len(cohorts)*8
                      and all(c == len(output) for c in counts.values())
                      and all(c == len(cohorts) for c in global_counts.values())
                      and domain_commits and post_commit)
        rows.append(dict(model=mid, domain=domain, actual_outputs=len(output), expected_cohorts=len(cohorts),
                         identity_exact=counts['identity'], repeat_exact=counts['repeat'],
                         blocked_exact=counts['blocked'], identity_global_cohorts=global_counts['identity'],
                         repeat_global_cohorts=global_counts['repeat'], blocked_global_cohorts=global_counts['blocked'],
                         actual_domain_commits=len(domain_commits), domain_committed_pairs=sum(int(c['pairs']) for c in domain_commits),
                         cohort_count_after_first_domain_commit=post_commit,
                         global_issue_byte_map_and_policy_evidence=structural,
                         full_fixed_gate=original_gate['passed'], domain_fixed_gate=passed))
    write_csv(out, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--model', choices=('v3','glm53'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--late', action='store_true')
    args = parser.parse_args()
    report(args.root, args.model, args.out, args.late)
