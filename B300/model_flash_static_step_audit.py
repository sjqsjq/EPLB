"""Check realized independent routing counts per forward against the frozen Flash static map."""
import argparse
from pathlib import Path

import numpy as np

from model_formal_arm_report import write_csv
from model_replay_costs import FIT, actual_counts
import run


def per_forward(counts, placement):
    # Sum exact raw sender counts before per-expert DeepEP alignment.
    slots = np.take_along_axis(counts, placement[None, None, :, :], axis=3)
    forward_count, rank_count, layers, experts = slots.shape
    raw = slots.reshape(forward_count, rank_count, layers, rank_count, experts // rank_count)
    origin_dest = raw.sum(axis=-1)
    receiver = origin_dest.sum(axis=1)
    padded = ((slots.sum(axis=1) + 127) // 128 * 128).reshape(
        forward_count, layers, rank_count, experts // rank_count).sum(axis=-1)
    remote = origin_dest.copy()
    for rank in range(rank_count):
        remote[:, rank, :, rank] = 0
    return dict(raw_peak=receiver.max(axis=-1), padded_peak=padded.max(axis=-1),
                remote_total=remote.sum(axis=(1, 3)), remote_receive_peak=remote.sum(axis=1).max(axis=-1),
                remote_send_peak=remote.sum(axis=-1).max(axis=1))


def report(root, out):
    private = (root / 'private').resolve()
    capture = private / 'v41flash-independent-calibration-01/prover'
    counts, identity, active, _ = actual_counts(capture, 'v41flash')
    plan = private / 'v41flash-static-fit-no-replica-01/frozen-fit-layout.json'
    frozen = np.asarray(run.read(plan)['physical_to_logical_map'])
    if identity.shape != (40, 384) or frozen.shape != identity.shape or len(active) != 40:
        raise ValueError('Missing actual capture or frozen map geometry')
    if not np.array_equal(np.sort(frozen, axis=1), identity):
        raise ValueError('Frozen map does not retain one copy of each expert')
    base = per_forward(counts, identity)
    mapped = per_forward(counts, frozen)
    rows = []
    forward_rows = []
    for partition, start, end in (('fit', 0, FIT), ('holdout', FIT, len(counts))):
        for name in base:
            old, new = base[name][start:end], mapped[name][start:end]
            rows.append(dict(partition=partition, metric=name, forwards=end-start,
                identity_sum=int(old.sum()), frozen_sum=int(new.sum()), change_pct=100*(new.sum()/old.sum()-1),
                layer_forward_cells=int(old.size), cells_improved=int((new<old).sum()),
                cells_unchanged=int((new==old).sum()), cells_worsened=int((new>old).sum()),
                actual_migration=False))
            for forward, (a, b) in enumerate(zip(old, new), start):
                forward_rows.append(dict(partition=partition,forward_ordinal=forward,metric=name,
                    identity_sum=int(a.sum()),frozen_sum=int(b.sum()),change_pct=100*(b.sum()/a.sum()-1) if a.sum() else None))
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out/'summary.csv', rows)
    write_csv(out/'forward.csv', forward_rows)
    run.write(out/'proof.json', dict(actual_capture_sha256=run.sha(capture/'routes.jsonl'),
        frozen_map_sha256=run.sha(plan), actual_forward_count=len(counts), fit_count=FIT, layers=40, ranks=8))
    (out/'provenance.md').write_text('Offline application of the previously frozen independent fit no-replica map to the actual '
        'eight-origin native per-forward counts, with the original chronological fit/holdout cut. Unlike max across '
        'the time-aggregated load, metrics take each actual forward and layer maximum before summation. '
        'Padded receiver peak sums the global raw per-expert counts after alignment128. Remote sums and send/receive '
        'peaks count logical expert assignments between different ranks; they do not estimate deduplicated DeepEP '
        'payloads or measured transfer time. No online migration, service timing, or new fit selection occurs.\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args=parser.parse_args()
    report(args.root, args.out)
