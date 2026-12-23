#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end=$(date -d "${1:?authorized cutoff required}" +%s)
end_utc=$(date -u -d "@$end" +%Y-%m-%dT%H:%M:%SZ)
steps="$P/route-local072-v3-persistent-steps"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
status 'V310 persistent 300-step policy and conditional matched control; Flash18 cross-domain follow-up queued'
while tmux has-session -t =aero-route-local071-persistent-followup 2>/dev/null || tmux has-session -t =aero-route-local072-glm-resume 2>/dev/null;do
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 sleep 5
done
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh"
export END_UTC="$end_utc"
check_start(){
 if ((end-$(date +%s)<8100));then status 'startup reserve';return 1;fi
 git fetch origin B300 || return 1
 if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-072 '* ]];then status 'new LOCAL handoff';return 1;fi
 if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';return 1;fi
}
source "$P/env.sh"
for arm in fixed formal matched-native;do
 check_start || exit 0
 if [[ -e "$steps/$arm.ok" || -e "$steps/$arm.failed" ]];then continue;fi
 if [[ "$arm" != fixed && ! -e "$steps/fixed.ok" ]];then status 'V310 fixed gate failed';break;fi
 if [[ "$arm" == matched-native && ! -e "$steps/formal.ok" ]];then status 'V310 formal gate failed; no matched control';break;fi
 status "starting actual V310 $arm"
 timeout --kill-after=60s 600s python3 -u -B B300/model_v3_persistent_policy.py "$arm" --root "$AERO_ROOT" --until "$end_utc" > "$steps/$arm.log" 2>&1
 rc=$?;if ((rc==0));then touch "$steps/$arm.ok";status "$arm completed";else printf '%s\n' "$rc" > "$steps/$arm.failed";status "$arm failed rc=$rc; preserve";fi
done
check_start || exit 0
source "$P/modern-env.sh"
if [[ -e "$P/route-local071-persistent-followup-steps/flash18-book.ok" && ! -e "$steps/flash18-prover.ok" && ! -e "$steps/flash18-prover.failed" ]];then
 if python3 - <<'PY'
import json
from pathlib import Path
p=Path('/sgl-workspace/dct/aero-b300-private')
a=p/'v41flash-fixed-cohort-18/book-aero';b=p/'v41flash-fixed-cohort-17/book-aero'
assert json.loads((a/'persistent-formal-gate.json').read_text())['passed']
assert json.loads((a/'summary.json').read_text())['requests_per_s']>json.loads((b/'summary.json').read_text())['requests_per_s']
PY
 then
  status 'starting actual Flash18 Prover cross-domain confirmation'
  timeout --kill-after=60s 600s python3 -u -B B300/model_persistent_sparse_policy.py formal --model v41flash --cap 4 --domain prover --root "$AERO_ROOT" --until "$end_utc" > "$steps/flash18-prover.log" 2>&1
  rc=$?;if ((rc==0));then touch "$steps/flash18-prover.ok";status 'Flash18 Prover completed';else printf '%s\n' "$rc" > "$steps/flash18-prover.failed";status "Flash18 Prover failed rc=$rc; preserve";fi
 fi
fi
