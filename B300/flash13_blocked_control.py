"""Run the Flash13 cadence-matched migration-blocked experiment."""
import argparse
import os
from pathlib import Path
import signal

import model_blocked_formal as blocked
import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'report'))
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--until')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == 'report':
        blocked.report(args.root, 'v41flash13', args.out)
        return

    def interrupted(*_):
        raise TimeoutError('Blocked arm interrupted')

    signal.signal(signal.SIGTERM, interrupted)
    try:
        blocked.execute(args.root, 'v41flash13', run.deadline(args.until))
    except Exception as exc:
        folder = blocked.paths(args.root, 'v41flash13')[1]
        if folder.exists():
            run.event(folder, 'failed', trial='blocked', reason=type(exc).__name__)
        raise


if __name__ == '__main__':
    main()
