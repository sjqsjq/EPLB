"""Admission checks for the independent LOCAL-090 short runs, in UTC."""
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import time

HARD_END = datetime(2026, 12, 24, 3, 8, 21, tzinfo=timezone.utc).timestamp()
RESERVE = 15 * 60
MIN_FREE = 1024 ** 3


def guard(private, end, seconds):
    """Require time for the whole arm and final export on the actual writable volume."""
    work = Path(private).resolve(strict=True)
    if not math.isfinite(end) or end > HARD_END or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('Invalid allocation end or runtime estimate')
    if end - time.time() < seconds + RESERVE:
        raise TimeoutError('Insufficient time for this arm and 15 min release reserve')
    if not work.is_dir() or not os.access(work, os.W_OK | os.X_OK):
        raise PermissionError('Use an authorized writable private work directory')
    usage = os.statvfs(work)
    # f_bavail deliberately excludes reserved blocks even when running as root.
    if usage.f_bavail * usage.f_frsize < MIN_FREE:
        raise OSError('Less than 1 GiB non-reserved space on the output volume')
    if (work/'STOP').exists():
        raise RuntimeError('Current short queue is stopped')
