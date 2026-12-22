"""Use the existing pinned normal-service variant entry point at C512."""
import argparse
import os
from pathlib import Path
import signal
import sys


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--code',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--preflight',type=Path,required=True);p.add_argument('--until',required=True)
    p.add_argument('--confirmed',action='store_true',required=True)
    p.add_argument('--variant',choices=('round-late-prepare-control','round-late-prepare-8'),required=True)
    p.add_argument('--port',type=int,default=31080);args=p.parse_args()
    sys.path.insert(0,str(args.code/'B300'))
    import qwen_extended_variant as variant
    args.concurrency=512;args.root=args.root.resolve()
    args.patch=args.code/'B300/variants/reader_event_and_round_cache.patch'
    os.umask(0o077);signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    variant.launch(args)
