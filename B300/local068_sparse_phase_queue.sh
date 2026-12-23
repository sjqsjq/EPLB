#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end=$(date -d "${1:?authorized cutoff required}" +%s)
end_utc=$(date -u -d "@$end" +%Y-%m-%dT%H:%M:%SZ)
steps="$P/route-local068-sparse-phase-steps"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
status 'phase-local actual V3 reproduction queued after conditional dual'
while tmux has-session -t =aero-route-local068-sparse-service 2>/dev/null || tmux has-session -t =aero-route-local068-sparse-probe 2>/dev/null || tmux has-session -t =aero-route-local068-single-source 2>/dev/null || tmux has-session -t =aero-route-local068-sparse-counts 2>/dev/null || tmux has-session -t =aero-route-local068-sparse-dual 2>/dev/null;do
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 sleep 5
done
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh"
for mid_domain in 'v3 book';do
 read -r mid domain <<< "$mid_domain"
 case "$mid" in v3) session=08;;glm53) session=07;;v41flash) session=15;;esac
 failed="$P/$mid-fixed-cohort-$session/$domain-aero"
 if [[ -e "$failed/done.json" || ! -e "$failed/server.log" ]];then continue;fi
 if ! rg -q 'CUDA error: invalid configuration argument' "$failed/server.log";then continue;fi
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 git fetch origin B300 || exit 1
 if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-068 '* ]];then status 'new LOCAL handoff';exit 0;fi
 if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';exit 1;fi
 label="$mid-$domain"
 if [[ -e "$steps/$label.ok" || -e "$steps/$label.failed" ]];then continue;fi
 status "starting short real CUDA explicit phase probe $label"
 (if [[ "$mid" == v3 ]];then source "$P/env.sh";else source "$P/modern-env.sh";fi
 export END_UTC="$end_utc"
 timeout --kill-after=60s 480s python3 -u -B B300/model_sparse_probe_diagnostic.py run --phase-sync --root "$AERO_ROOT" --model "$mid" --domain "$domain" --until "$end_utc") > "$steps/$label.log" 2>&1
 rc=$?
 if ((rc==0));then touch "$steps/$label.ok";status "$label diagnostic completed"
 else printf '%s\n' "$rc" > "$steps/$label.failed";status "$label diagnostic failed rc=$rc; preserve";fi
done
