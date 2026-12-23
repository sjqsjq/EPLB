#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end=$(date -d "${1:?authorized cutoff required}" +%s)
steps="$P/route-local075-flash-topk-precompile-steps"
paired="$P/route-local075-flash-deepep64-steps"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
while tmux has-session -t =aero-route-local075-flash-deepep64 2>/dev/null;do
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 sleep 5
done
if [[ ! -e "$paired/identity.failed" ]] || ! rg -q 'Native server did not become ready' "$paired/identity.log";then status 'no actual identity startup timeout; fallback not needed';exit 0;fi
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh";source "$P/env.sh"
if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
git fetch origin B300 || exit 1
if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-075 '* ]];then status 'new LOCAL handoff';exit 0;fi
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';exit 1;fi
if [[ -e "$steps/build.ok" || -e "$steps/build.failed" ]];then exit 0;fi
status 'starting exact FlashInfer topk precompile without model load'
timeout --kill-after=30s 600s python3 -B -u - "$AERO_ROOT" > "$steps/build.log" 2>&1 <<'PY'
import json,os,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);source=root/'private/v41flash-native-deepep64-c128-01/identity/launch.json'
launch=json.loads(source.read_text());env=dict(os.environ,**launch['flags']);env.update(FLASHINFER_WORKSPACE_BASE='/root/.cache/sglang',CUDA_HOME='/usr/local/cuda')
code='''from pathlib import Path
import flashinfer
from flashinfer.jit import env
from flashinfer.topk import get_topk_module
print("actual backend",flashinfer.__version__,"workspace",env.FLASHINFER_JIT_DIR.name,flush=True)
module=get_topk_module()
p=Path(env.FLASHINFER_JIT_DIR)/"topk"/"topk.so"
assert p.is_file() and p.stat().st_size>0
print("actual topk module loaded",p.stat().st_size, p.stat().st_mtime,flush=True)
'''
subprocess.run([launch['argv'][0],'-u','-c',code],env=env,check=True)
PY
rc=$?;if ((rc==0));then touch "$steps/build.ok";status 'topk actual precompile completed';else printf '%s\n' "$rc" > "$steps/build.failed";status "topk precompile failed rc=$rc; preserve";fi
