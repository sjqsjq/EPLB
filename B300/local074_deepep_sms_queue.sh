#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end=$(date -d "${1:?authorized cutoff required}" +%s)
steps="$P/route-local074-deepep-sms-steps"
raw="$P/deepep-sms-01"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh";source "$P/env.sh"
if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
git fetch origin B300 || exit 1
if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-074 '* ]];then status 'new LOCAL handoff';exit 0;fi
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';exit 1;fi
if [[ -e "$steps/micro.ok" || -e "$steps/micro.failed" ]];then exit 0;fi
mkdir -p "$raw"
status 'starting actual eight-rank DeepEP configuration screen'
timeout --kill-after=60s 360s torchrun --standalone --nproc-per-node=8 B300/model_deepep_sms_cuda.py --out "$raw" > "$steps/micro.log" 2>&1
rc=$?;if ((rc==0));then touch "$steps/micro.ok";status 'DeepEP configuration screen completed';else printf '%s\n' "$rc" > "$steps/micro.failed";status "DeepEP configuration screen failed rc=$rc; preserve";fi
