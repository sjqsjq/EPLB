#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end_utc=${1:?authorized cutoff required}
end=$(date -d "$end_utc" +%s)
end_utc=$(date -u -d "@$end" +%Y-%m-%dT%H:%M:%SZ)
steps="$P/route-local067-sparse-service-steps"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh"
check_start(){
 if ((end-$(date +%s)<8100));then status 'startup reserve';return 1;fi
 git fetch origin B300 || return 1
 if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-068 '* ]];then status 'new LOCAL handoff';return 1;fi
 if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';return 1;fi
}
run_arm(){
 local mid=$1 arm=$2 domain=${3:-} control=${4:-aero}
 local label="$mid-$arm${domain:+-$domain}"
 if [[ "$control" != aero ]];then label="$label-$control";fi
 check_start || return 2
 if [[ -e "$steps/$label.ok" || -e "$steps/$label.failed" ]];then status "preserve $label";return 0;fi
 status "starting actual sparse handle model $label"
 (if [[ "$mid" == v3 ]];then source "$P/env.sh";else source "$P/modern-env.sh";fi
 export END_UTC="$end_utc"
 args=(--root "$AERO_ROOT" --model "$mid" --until "$end_utc")
 if [[ -n "$domain" ]];then args+=(--domain "$domain" --arm "$control");fi
 timeout --kill-after=60s 600s python3 -u -B B300/model_sparse_handle_service.py "$arm" "${args[@]}") > "$steps/$label.log" 2>&1
 rc=$?
 if ((rc==0));then touch "$steps/$label.ok";status "$label completed"
 else printf '%s\n' "$rc" > "$steps/$label.failed";status "$label failed rc=$rc; preserve";fi
 return 0
}
run_arm v3 fixed || exit 0
run_arm glm53 fixed || exit 0
if [[ -e "$steps/v3-fixed.ok" ]];then run_arm v3 formal book || exit 0;fi
if [[ -e "$steps/glm53-fixed.ok" ]];then run_arm glm53 formal prover || exit 0;fi
check_start || exit 0
if [[ ! -e "$steps/v41flash-13-blocked.ok" && ! -e "$steps/v41flash-13-blocked.failed" ]];then
 status 'starting Flash13 actual sampling/cadence-matched blocked control'
 (source "$P/modern-env.sh";export END_UTC="$end_utc";timeout --kill-after=60s 600s python3 -u -B B300/flash13_blocked_control.py run --root "$AERO_ROOT" --until "$end_utc") > "$steps/v41flash-13-blocked.log" 2>&1
 rc=$?
 if ((rc==0));then touch "$steps/v41flash-13-blocked.ok";status 'v41flash-13-blocked completed'
 else printf '%s\n' "$rc" > "$steps/v41flash-13-blocked.failed";status "v41flash-13-blocked failed rc=$rc; preserve";fi
fi
run_arm v41flash fixed || exit 0
if [[ -e "$steps/v41flash-fixed.ok" ]];then run_arm v41flash formal book || exit 0;fi
if [[ -e "$steps/v3-fixed.ok" ]];then run_arm v3 formal prover || exit 0;fi
if [[ -e "$steps/glm53-fixed.ok" ]];then run_arm glm53 formal book || exit 0;fi
if [[ -e "$steps/v41flash-fixed.ok" ]];then
 run_arm v41flash formal prover identity || exit 0
 if [[ -e "$steps/v41flash-formal-prover-identity.ok" ]];then run_arm v41flash formal prover repeat || exit 0;fi
 if [[ -e "$steps/v41flash-formal-prover-repeat.ok" ]];then run_arm v41flash formal prover || exit 0;fi
fi
