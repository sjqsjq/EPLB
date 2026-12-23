#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end=$(date -d "${1:?authorized cutoff required}" +%s)
end_utc=$(date -u -d "@$end" +%Y-%m-%dT%H:%M:%SZ)
steps="$P/route-local068-sparse-dual-steps"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
status 'conditional drained dual Flash comparison queued after cross-model diagnostics'
while tmux has-session -t =aero-route-local068-sparse-service 2>/dev/null || tmux has-session -t =aero-route-local068-sparse-probe 2>/dev/null || tmux has-session -t =aero-route-local068-single-source 2>/dev/null || tmux has-session -t =aero-route-local068-sparse-counts 2>/dev/null;do
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 sleep 5
done
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh"
source "$P/modern-env.sh"
export END_UTC="$end_utc"
check_start(){
 if ((end-$(date +%s)<8100));then status 'startup reserve';return 1;fi
 git fetch origin B300 || return 1
 if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-068 '* ]];then status 'new LOCAL handoff';return 1;fi
 if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';return 1;fi
}
check_start || exit 0
if [[ ! -e "$P/route-local067-sparse-service-steps/v41flash-formal-book.ok" || ! -e "$P/route-local067-sparse-service-steps/v41flash-formal-prover.ok" ]];then status 'one or both single-domain actual measurements absent';exit 0;fi
if [[ ! -e "$steps/prepare.ok" ]];then
 python3 -u -B B300/model_sparse_dual_service.py prepare --root "$AERO_ROOT" --model v41flash > "$steps/prepare.log" 2>&1
 rc=$?
 if ((rc));then printf '%s\n' "$rc" > "$steps/prepare.failed";status 'dual single-domain correctness gate failed; preserve';exit 0;fi
 touch "$steps/prepare.ok"
fi
for arm in identity repeat aero static eplb;do
 check_start || exit 0
 if [[ -e "$steps/$arm.ok" || -e "$steps/$arm.failed" ]];then status "preserve $arm";continue;fi
 if [[ "$arm" != identity && ! -e "$steps/identity.ok" ]];then status 'native Identity missing';exit 0;fi
 if [[ "$arm" != identity && "$arm" != repeat && ! -e "$steps/repeat.ok" ]];then status 'native Repeat missing';exit 0;fi
 status "starting actual drained dual Flash $arm"
 timeout --kill-after=60s 1200s python3 -u -B B300/model_sparse_dual_service.py run --root "$AERO_ROOT" --model v41flash --arm "$arm" --until "$end_utc" > "$steps/$arm.log" 2>&1
 rc=$?
 if ((rc==0));then touch "$steps/$arm.ok";status "$arm completed"
 else printf '%s\n' "$rc" > "$steps/$arm.failed";status "$arm failed rc=$rc; preserve";fi
done
