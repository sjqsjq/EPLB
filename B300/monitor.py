"""Report live progress and estimate cost from this allocation, without touching GPUs."""
import argparse
import json
import time
from pathlib import Path
from statistics import median

if __package__:
    from .run import available, trials, read
else:
    from run import available, trials, read


def status(root, now):
    manifest = read(root/"manifest.json")
    current = read(root/"status.json") if (root/"status.json").exists() else {}
    horizon = max(0, manifest["end"] - now)
    print(f"Remaining allocation {horizon/3600:.2f} h. Stop new launches in {max(0,horizon-5400)/3600:.2f} h.")
    print(json.dumps(current, ensure_ascii=False))
    mid = manifest["config"]["index"].get("model_id", "q235")
    for name in available(mid):
        jobs = list(trials([name], mid, baselines=manifest["config"].get("baselines", "default")))
        times = []
        for job in jobs:
            done = root/"runs"/job.key/"done.json"
            if done.is_file():
                times.append(read(done)["elapsed_s"])
        prediction = "no local timing yet"
        if times:
            prediction = f"median {median(times)/60:.1f} min/start, about {(len(jobs)-len(times))*median(times)/3600:.2f} h left"
        print(f"{name:<14} {len(times):2d}/{len(jobs):2d}   {prediction}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, required=True)
    status(cli.parse_args().run_dir, time.time())
