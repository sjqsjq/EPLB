#!/usr/bin/env bash
set -uo pipefail
umask 077
ulimit -c 0
P=/sgl-workspace/dct/aero-b300-private
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
end=$(date -d "${1:?authorized cutoff required}" +%s)
session="${2:-01}"
case "$session" in
 01) steps="$P/route-local074-metadata-handle-steps";args=();;
 02) steps="$P/route-local074-metadata-handle-diagnostic-steps";args=(--diagnostic-only);;
 03) steps="$P/route-local074-metadata-handle-corrected-steps";args=();;
 *) exit 2;;
esac
raw="$P/deepep-metadata-handle-$session"
mkdir -p "$steps"
status(){ printf '%s %s\n' "$(date -u +'%FT%TZ')" "$*" | tee -a "$steps/progress.log"; }
while tmux has-session -t =aero-route-local074-flash-phase 2>/dev/null;do
 if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
 sleep 5
done
exec 8>"$P/route-baselines-next.lock";flock -n 8 || { status 'route lock busy';exit 1; }
exec 9>"$P/.campaign.lock";flock -n 9 || { status 'campaign lock busy';exit 1; }
cd "$repo" || exit 1
source "$P/git-setup.sh";source "$P/env.sh"
if ((end-$(date +%s)<8100));then status 'startup reserve';exit 0;fi
git fetch origin B300 || exit 1
if [[ "$(git show FETCH_HEAD:B300/COMMUNICATION.md | rg '^## LOCAL-' | tail -1)" != '## LOCAL-074 '* ]];then status 'new LOCAL handoff';exit 0;fi
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]];then status 'GPU occupied';exit 1;fi
if [[ -e "$steps/micro.ok" || -e "$steps/micro.failed" ]];then exit 0;fi
mkdir -p "$raw"
python3 - "$raw" <<'PY'
import hashlib,importlib.metadata,json,sys
from pathlib import Path
from deep_ep import Buffer
root=Path(sys.argv[1]);source=Path('/sgl-workspace/DeepEP/csrc/kernels')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(root/'manifest.json').write_text(json.dumps(dict(backend=importlib.metadata.version('deep-ep'),channels=Buffer.num_sms//2,
 local_dependency_sources={p.name:sha(p) for p in (source/'intranode.cu',source/'utils.cuh')},synthetic=True,actual_model_service=False),indent=2)+'\n')
PY
if (($?!=0));then status 'backend manifest preflight failed';exit 1;fi
status 'starting actual eight-rank metadata handle micro validation'
timeout --kill-after=60s 360s torchrun --standalone --nproc-per-node=8 B300/model_deepep_metadata_handle_cuda.py --out "$raw" "${args[@]}" > "$steps/micro.log" 2>&1
rc=$?;if ((rc==0));then touch "$steps/micro.ok";status 'metadata handle micro completed';else printf '%s\n' "$rc" > "$steps/micro.failed";status "metadata handle micro failed rc=$rc; preserve";fi
