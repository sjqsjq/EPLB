#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end=$(date -d "${1:?authorized cutoff required}" +%s)
steps="$P/route-local075-flash-shape-kernel-steps"
phase_steps="$P/route-local075-flash-phase-retry-steps"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
while tmux has-session -t =aero-route-local075-flash-phase 2>/dev/null;do
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 sleep 5
done
if [[ -e "$phase_steps/identity.ok" && -e "$phase_steps/static.ok" ]];then status 'actual service phase pair completed; conditional fallback not needed';exit 0;fi
if [[ ! -e "$phase_steps/identity.failed" && ! -e "$phase_steps/static.failed" ]];then status 'phase handoff; no failure to trigger fallback';exit 0;fi
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh";source "$P/env.sh"
if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
git fetch origin B300 || exit 1
if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-075 '* ]];then status 'new LOCAL handoff';exit 0;fi
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';exit 1;fi
if [[ -e "$steps/kernel.ok" || -e "$steps/kernel.failed" ]];then exit 0;fi
status 'starting actual paired Flash FP8 grouped-GEMM shape fallback'
timeout --kill-after=60s 360s python3 -B -u B300/model_flash_group_shape_kernel.py --root "$AERO_ROOT" > "$steps/kernel.log" 2>&1
rc=$?;if ((rc==0));then touch "$steps/kernel.ok";status 'kernel completed';else printf '%s\n' "$rc" > "$steps/kernel.failed";status "kernel failed rc=$rc; preserve";fi
