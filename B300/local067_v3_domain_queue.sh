#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end_utc=${1:?authorized cutoff required}
end=$(date -d "$end_utc" +%s)
steps="$P/route-local067-v3-domain-steps"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
status 'V3 native Prover domain-only formal controls queued after Flash sampling'
while tmux has-session -t =aero-route-local067-sampling 2>/dev/null;do
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 sleep 5
done
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh"
for arm in repeat blocked aero;do
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 git fetch origin B300 || exit 1
 if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-067 '* ]];then status 'new LOCAL handoff';exit 0;fi
 if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';exit 1;fi
 if [[ -e "$steps/$arm.ok" || -e "$steps/$arm.failed" ]];then status "preserve $arm";continue;fi
 if [[ "$arm" != repeat && ! -e "$steps/repeat.ok" ]];then status 'native Repeat gate blocked new formal arms';exit 0;fi
 status "starting V3 Prover native $arm"
 (source "$P/env.sh";export END_UTC="$end_utc";timeout --kill-after=60s 600s python3 -u -B B300/model_native_domain_formal.py run --arm "$arm" --root "$AERO_ROOT" --until "$end_utc") > "$steps/$arm.log" 2>&1
 rc=$?
 if ((rc==0));then touch "$steps/$arm.ok";status "$arm passed"
 else printf '%s\n' "$rc" > "$steps/$arm.failed";status "$arm failed rc=$rc; preserve";fi
done
