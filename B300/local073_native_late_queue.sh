#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end=$(date -d "${1:?authorized cutoff required}" +%s)
end_utc=$(date -u -d "@$end" +%Y-%m-%dT%H:%M:%SZ)
steps="$P/route-local073-native-late-steps"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
while tmux has-session -t =aero-route-local072-v3-persistent 2>/dev/null;do
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 sleep 5
done
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh"; source "$P/env.sh"
export END_UTC="$end_utc"
if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
git fetch origin B300 || exit 1
if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-073 '* ]];then status 'new LOCAL handoff';exit 0;fi
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';exit 1;fi
if [[ -e "$steps/prover.ok" || -e "$steps/prover.failed" ]];then status 'preserve measured arm';exit 0;fi
status 'starting actual V311 native DeepEP late-layer Prover only'
timeout --kill-after=60s 600s python3 -u -B B300/model_v3_native_late_formal.py run --root "$AERO_ROOT" --until "$end_utc" > "$steps/prover.log" 2>&1
rc=$?;if ((rc==0));then touch "$steps/prover.ok";status 'Prover completed strict gate';else printf '%s\n' "$rc" > "$steps/prover.failed";status "Prover failed rc=$rc; preserve";fi
