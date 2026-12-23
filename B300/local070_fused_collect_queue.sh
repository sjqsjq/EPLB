#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end=$(date -d "${1:?authorized cutoff required}" +%s)
end_utc=$(date -u -d "@$end" +%Y-%m-%dT%H:%M:%SZ)
steps="$P/route-local070-fused-collect-steps"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh"
if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
git fetch origin B300 || { status 'git fetch failed';exit 1; }
if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-070 '* ]];then status 'new LOCAL handoff';exit 0;fi
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';exit 1;fi
status 'starting real Flash13 fused route count collect-only 4096 after exact CUDA proof'
(source "$P/modern-env.sh";export END_UTC="$end_utc";timeout --kill-after=60s 600s python3 -u -B B300/model_flash13_collect.py run --fused-counter --proof B300/results/v41flash-route-count-cuda-01/summary.csv --root "$AERO_ROOT" --until "$end_utc") > "$steps/collect.log" 2>&1
rc=$?
if ((rc==0));then touch "$steps/collect.ok";status 'fused collect completed'
else printf '%s\n' "$rc" > "$steps/collect.failed";status "fused collect failed rc=$rc; preserve";fi
