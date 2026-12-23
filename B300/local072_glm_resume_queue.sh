#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end=$(date -d "${1:?authorized cutoff required}" +%s)
end_utc=$(date -u -d "@$end" +%Y-%m-%dT%H:%M:%SZ)
steps="$P/route-local071-persistent-followup-steps"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
status 'LOCAL072 resume unrun GLM09 arms after existing fixed arm'
while tmux has-session -t =aero-route-local071-persistent-followup 2>/dev/null;do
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
 if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-072 '* ]];then status 'new LOCAL handoff';return 1;fi
 if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';return 1;fi
}
for arm in fixed prover book;do
 check_start || exit 0
 name=glm09-$arm
 if [[ -e "$steps/$name.ok" || -e "$steps/$name.failed" ]];then continue;fi
 if [[ "$arm" != fixed && ! -e "$steps/glm09-fixed.ok" ]];then status 'GLM09 fixed gate failed';break;fi
 args=(--model glm53 --root "$AERO_ROOT" --until "$end_utc")
 if [[ "$arm" == fixed ]];then action=fixed;else action=formal;args+=(--domain "$arm");fi
 status "starting actual $name"
 timeout --kill-after=60s 600s python3 -u -B B300/model_persistent_sparse_policy.py "$action" "${args[@]}" > "$steps/$name.log" 2>&1
 rc=$?;if ((rc==0));then touch "$steps/$name.ok";status "$name completed";else printf '%s\n' "$rc" > "$steps/$name.failed";status "$name failed rc=$rc; preserve";fi
done
