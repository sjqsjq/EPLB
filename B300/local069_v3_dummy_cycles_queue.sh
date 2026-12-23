#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end=$(date -d "${1:?authorized cutoff required}" +%s)
end_utc=$(date -u -d "@$end" +%Y-%m-%dT%H:%M:%SZ)
steps="$P/route-local069-v3-dummy-cycles-steps"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
status 'V3 initialized dummy repeated short serial/fixed/formal conditional queue'
while tmux has-session -t =aero-route-local069-v3-probe 2>/dev/null || tmux has-session -t =aero-route-local069-flash-collect 2>/dev/null || tmux has-session -t =aero-route-local069-sparse-phase 2>/dev/null || tmux has-session -t =aero-route-local069-bounded-sparse-flash 2>/dev/null;do
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 sleep 5
done
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh"
source "$P/env.sh"
export END_UTC="$end_utc"
check_start(){
 if ((end-$(date +%s)<8100));then status 'startup reserve';return 1;fi
 git fetch origin B300 || { status 'git fetch failed';return 1; }
 if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-069 '* ]];then status 'new LOCAL handoff';return 1;fi
 if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';return 1;fi
}
check_start || exit 0
if [[ ! -e "$steps/serial.ok" && ! -e "$steps/serial.failed" ]];then
 status 'starting actual V3 24 ordered probes with initialized weight dummy'
 timeout --kill-after=60s 480s python3 -u -B B300/model_sparse_probe_diagnostic.py run --skip-virtual --weight-dummy --cycles 6 --root "$AERO_ROOT" --model v3 --domain book --until "$end_utc" > "$steps/serial.log" 2>&1
 rc=$?
 if ((rc==0));then touch "$steps/serial.ok";status 'serial completed, checking exact real proof'
 else printf '%s\n' "$rc" > "$steps/serial.failed";status "serial failed rc=$rc; preserve";fi
fi
if [[ ! -e "$steps/serial.ok" ]];then exit 0;fi
if [[ ! -e "$steps/prepare.ok" && ! -e "$steps/prepare.failed" ]];then
 python3 -u -B B300/model_v3_dummy_repair.py prepare --root "$AERO_ROOT" > "$steps/prepare.log" 2>&1
 rc=$?
 if ((rc==0));then touch "$steps/prepare.ok";status 'exact serial actual migration gate passed, fixed runtime prepared'
 else printf '%s\n' "$rc" > "$steps/prepare.failed";status 'serial output/actual migration gate failed; preserve';fi
fi
if [[ ! -e "$steps/prepare.ok" ]];then exit 0;fi
for arm in fixed book prover;do
 check_start || exit 0
 if [[ -e "$steps/$arm.ok" || -e "$steps/$arm.failed" ]];then status "preserve $arm";continue;fi
 if [[ "$arm" != fixed && ! -e "$steps/fixed.ok" ]];then status 'actual fixed correctness gate failed';exit 0;fi
 args=(--root "$AERO_ROOT" --until "$end_utc")
 if [[ "$arm" == fixed ]];then action=fixed;else action=formal;args+=(--domain "$arm");fi
 status "starting actual V3 initialized dummy $arm"
 timeout --kill-after=60s 600s python3 -u -B B300/model_v3_dummy_repair.py "$action" "${args[@]}" > "$steps/$arm.log" 2>&1
 rc=$?
 if ((rc==0));then touch "$steps/$arm.ok";status "$arm completed"
 else printf '%s\n' "$rc" > "$steps/$arm.failed";status "$arm failed rc=$rc; preserve";fi
done
