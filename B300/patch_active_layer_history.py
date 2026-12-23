"""Record and independently audit live CPU placement at each migration publication."""
import base64
import hashlib
import re
import zlib

import numpy as np

import engine
from model_formal_arm_report import write_csv

MARK = '[AERO-LOCAL071-ACTIVE]'
EVENT = re.compile(r'\[AERO-LOCAL071-ACTIVE\] total=(\d+) local=(\d+) shape=(\d+)x(\d+) '
                   r'layers=([\d,]*) cross=(\d+) sha=([a-f0-9]{64})(?: map=([A-Za-z0-9+/=]+))?$')


def patch(controller):
    source = controller.read_text()
    if MARK in source:
        return
    anchor = '        self.total_swaps += len(plan)\n'
    if source.count(anchor) != 1:
        raise ValueError('Unexpected migration publication boundary')
    addition = '''        # The CPU map is already published. No new GPU kernel or synchronization.
        import base64
        import numpy as np
        import zlib
        placement = self._meta.physical_to_logical_map_cpu.numpy().astype("<i4", copy=False)
        cross = placement // self.num_local != np.arange(placement.shape[1]) // self.num_local
        changed = np.flatnonzero(cross.any(axis=1))
        payload = placement.tobytes()
        digest = hashlib.sha256(payload).hexdigest()
        snapshot = ""
        if self._rank == 0:
            snapshot = " map=" + base64.b64encode(zlib.compress(payload, 1)).decode("ascii")
        logger.info("[AERO-LOCAL071-ACTIVE] total=%d local=%d shape=%dx%d layers=%s cross=%d sha=%s%s",
                    self.total_swaps, self.num_local, *placement.shape,
                    ",".join(map(str, changed)), int(cross.sum()), digest, snapshot)
'''
    source = source.replace(anchor, anchor + addition)
    compile(source, str(controller), 'exec')
    controller.write_text(source)


def audit(path, pool):
    events, commits = {}, {}
    for line in (path/'server.log').open(errors='replace'):
        rank_match = engine._RANK.search(line)
        if not rank_match:
            continue
        rank = int(rank_match[1])
        if match := engine._COMMIT.search(line):
            commits.setdefault(int(match[3]), set()).add(rank)
        if match := EVENT.search(line.rstrip()):
            total, local, h, w, layers, cross, digest, payload = match.groups()
            entry = dict(local=int(local), h=int(h), w=int(w),
                         layers=tuple(map(int, layers.split(','))) if layers else (),
                         cross=int(cross), digest=digest, payload=payload)
            group = events.setdefault(int(total), {})
            if rank in group:
                raise ValueError('Repeated live map publication on one rank')
            group[rank] = entry
    rows = []
    for total, group in sorted(events.items()):
        root = group.get(0)
        if root is None or not root['payload']:
            continue
        data = zlib.decompress(base64.b64decode(root['payload']))
        placement = np.frombuffer(data, dtype='<i4').reshape(root['h'], root['w'])
        expected = np.arange(root['w'])
        cross = placement // root['local'] != expected // root['local']
        layers = tuple(np.flatnonzero(cross.any(axis=1)))
        same = all(all(v[k] == root[k] for k in ('local','h','w','layers','cross','digest'))
                   for v in group.values())
        verified = (set(group) == set(commits.get(total, ())) == set(range(8)) and same
                    and hashlib.sha256(data).hexdigest() == root['digest']
                    and np.all(np.sort(placement, axis=1) == expected)
                    and int(cross.sum()) == root['cross'] and layers == root['layers']
                    and set(layers).issubset(pool))
        rows.append(dict(cumulative_pairs=total, actual_ranks=len(group), active_layers=len(layers),
                         active_layer_ids=' '.join(map(str,layers)), cross_rank_slots=int(cross.sum()),
                         map_sha256=root['digest'], verified=bool(verified)))
    if rows:
        write_csv(path/'active-layer-history.csv',rows)
    return bool(rows and set(events)==set(commits)=={r['cumulative_pairs'] for r in rows}
                and all(r['verified'] for r in rows)), rows
