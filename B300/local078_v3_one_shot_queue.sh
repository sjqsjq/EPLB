#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end=$(date -d "${1:?authorized cutoff required}" +%s)
budget=${2:?budget required}
attempt=${3:-1}
domain=${4:-prover}
arm=${5:-aero}
count=${6:-4096}
suffix=
if [[ "$domain" != prover ]];then suffix="-$domain-$arm";fi
if [[ "$count" != 4096 ]];then suffix="-$domain-$count-$arm";fi
steps="$P/route-local078-v3-one-shot-$budget-$attempt$suffix-steps"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh";source "$P/env.sh"
if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
git fetch origin B300 || exit 1
if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-078 '* ]];then status 'new LOCAL handoff';exit 0;fi
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';exit 1;fi
status "starting actual V3 $domain $arm native-combine budget $budget"
timeout --kill-after=60s 590s python3 -B -u B300/model_v3_one_shot_throughput.py run --root "$AERO_ROOT" --budget "$budget" --attempt "$attempt" --domain "$domain" --arm "$arm" --count "$count" --until "$(date -u -d "@$end" +%Y-%m-%dT%H:%M:%SZ)" > "$steps/$arm.log" 2>&1
rc=$?;if ((rc==0));then touch "$steps/$arm.ok";status 'actual run completed; qualification pending';else printf '%s\n' "$rc" > "$steps/$arm.failed";status "failed rc=$rc; preserve";fi
