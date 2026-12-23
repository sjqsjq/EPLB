#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end_utc=${1:?authorized cutoff required}
end=$(date -d "$end_utc" +%s)
steps="$P/route-local067-book-steps"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
status 'Book native continuation queued after cross-model and synthetic pilots'
while tmux has-session -t =aero-route-local067-native-late 2>/dev/null || tmux has-session -t =aero-route-local067-native-handle 2>/dev/null || tmux has-session -t =aero-route-local067-sampling-corrected 2>/dev/null;do
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 sleep 5
done
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh"
check_start(){
 if ((end-$(date +%s)<8100));then status 'startup reserve';return 1;fi
 git fetch origin B300 || return 1
 if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-067 '* ]];then status 'new LOCAL handoff';return 1;fi
 if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';return 1;fi
}
check_start || exit 0
if [[ ! -d "$P/v41flash-fixed-cohort-14" ]];then
 (source "$P/modern-env.sh";export CUDA_VISIBLE_DEVICES='';python3 -B B300/model_native_book_flash.py prepare --root "$AERO_ROOT" --repo "$repo") > "$steps/prepare.log" 2>&1 || { status 'Book preparation failed; preserve';exit 1; }
fi
for arm in fixed formal;do
 check_start || exit 0
 if [[ -e "$steps/$arm.ok" || -e "$steps/$arm.failed" ]];then status "preserve $arm";exit 0;fi
 if [[ "$arm" == formal && ! -e "$steps/fixed.ok" ]];then status 'Book fixed gate failed';exit 0;fi
 status "starting Book native $arm"
 (source "$P/modern-env.sh";export END_UTC="$end_utc";timeout --kill-after=60s 600s python3 -u -B B300/model_native_book_flash.py "$arm" --root "$AERO_ROOT" --until "$end_utc") > "$steps/$arm.log" 2>&1
 rc=$?
 if ((rc==0));then touch "$steps/$arm.ok";status "$arm completed"
 else printf '%s\n' "$rc" > "$steps/$arm.failed";status "$arm failed rc=$rc; preserve records";break;fi
done
